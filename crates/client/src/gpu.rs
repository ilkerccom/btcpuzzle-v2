//! Shared host logic for the GPU backends (OpenCL and CUDA): work layout,
//! launch loop, hit verification and progress accounting. A backend only
//! provides buffer handling and kernel launches through [`GpuOps`].

use crate::engine::ScanResult;
use crate::log;
use btcpuzzle_core::field::Fe;
use btcpuzzle_core::scan::{CpuScanner, Hit, KeyRange, Targets};
use btcpuzzle_core::secp::{mul_g, Affine, GTable};
use btcpuzzle_core::U256;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::time::{Duration, Instant};

/// Half of the keys handled per step and work item (a step covers 2*HALF
/// keys). Must match the kernel's HALF. On an RTX 3090, HALF 128/256/512/1024 gave
/// 1.79/1.90/1.93/2.03 Gkey/s (CUDA). 1024 needs 32 KB of local memory per work item,
/// too much for small cards, so 512 (16 KB).
pub const HALF: usize = 512;
pub const KEYS_PER_STEP: u64 = 2 * HALF as u64;
/// Capacity of the hit buffer per launch.
pub const OUT_MAX: usize = 1024;
/// Aim for launches of about this length (keeps the UI and Ctrl+C responsive).
const TARGET_LAUNCH: Duration = Duration::from_millis(150);

/// What a GPU backend must provide.
pub trait GpuOps {
    /// Number of work items per launch (a multiple of the group size).
    fn work_items(&self) -> usize;
    /// Uploads the start points of every work item and the target hashes.
    fn prepare(&mut self, cx: &[u32], cy: &[u32], targets: &[u32]) -> Result<(), String>;
    /// Runs `steps` steps from `step0` and waits for completion.
    fn launch(&mut self, ntargets: u32, slice: u64, step0: u64, steps: u32) -> Result<(), String>;
    /// Returns the hit offsets of the last launch (and clears the buffer).
    fn take_hits(&mut self) -> Result<Vec<u64>, String>;
    /// Steps per launch learned so far.
    fn steps_hint(&mut self) -> &mut u32;
}

pub fn fe_words(f: &Fe) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..4 {
        w[2 * i] = f.0[i] as u32;
        w[2 * i + 1] = (f.0[i] >> 32) as u32;
    }
    w
}

fn hash_words(h: &[u8; 20]) -> [u32; 5] {
    let mut w = [0u32; 5];
    for (i, word) in w.iter_mut().enumerate() {
        *word = u32::from_le_bytes(h[4 * i..4 * i + 4].try_into().unwrap());
    }
    w
}

/// The constant tables of the kernel: i*G for i = 1..HALF (x and y), and 2*HALF*G.
pub fn table_words() -> (Vec<u32>, Vec<u32>, Vec<u32>) {
    let table = GTable::new(2 * HALF);
    let mut gx = Vec::with_capacity(HALF * 8);
    let mut gy = Vec::with_capacity(HALF * 8);
    for p in &table.pts[..HALF] {
        gx.extend_from_slice(&fe_words(&p.x));
        gy.extend_from_slice(&fe_words(&p.y));
    }
    let p2 = table.pts[2 * HALF - 1];
    let mut g2 = fe_words(&p2.x).to_vec();
    g2.extend_from_slice(&fe_words(&p2.y));
    (gx, gy, g2)
}

/// Scans `range` on a GPU backend.
pub fn scan<G: GpuOps>(
    gpu: &mut G,
    name: &str,
    range: &KeyRange,
    targets: &Targets,
    stop: &AtomicBool,
    progress: &AtomicU64,
    on_hit: &(dyn Fn(Hit) + Sync),
) -> ScanResult {
    // Tiny keys or ranges: not worth a launch, and the batch formulas need
    // keys above 2*HALF.
    if range.start < U256::from_u128(4 * HALF as u128) || range.count < KEYS_PER_STEP as u128 * 64 {
        return Ok(CpuScanner::new(1).scan(range, targets, stop, progress, on_hit));
    }
    let items = gpu.work_items() as u64;
    // Keys per work item: a whole number of steps.
    let slice = (range.count.div_ceil(items as u128) as u64)
        .div_ceil(KEYS_PER_STEP)
        .max(1)
        * KEYS_PER_STEP;
    let total_steps = slice / KEYS_PER_STEP;

    // Start centers: start + t*slice + HALF, computed on all CPU cores.
    let n = items as usize;
    let mut cx = vec![0u32; n * 8];
    let mut cy = vec![0u32; n * 8];
    let threads = std::thread::available_parallelism()
        .map(|v| v.get())
        .unwrap_or(4);
    let per = n.div_ceil(threads);
    std::thread::scope(|s| {
        for (ci, (xs, ys)) in cx
            .chunks_mut(per * 8)
            .zip(cy.chunks_mut(per * 8))
            .enumerate()
        {
            s.spawn(move || {
                for j in 0..xs.len() / 8 {
                    let t = (ci * per + j) as u128;
                    let (k, _) = range.start.add_u128(t * slice as u128 + HALF as u128);
                    let p = mul_g(&k).unwrap_or(Affine {
                        x: Fe::ZERO,
                        y: Fe::ZERO,
                    });
                    xs[j * 8..j * 8 + 8].copy_from_slice(&fe_words(&p.x));
                    ys[j * 8..j * 8 + 8].copy_from_slice(&fe_words(&p.y));
                }
            });
        }
    });
    let mut tw: Vec<u32> = targets.hashes().iter().flat_map(hash_words).collect();
    if tw.is_empty() {
        tw = vec![0; 5];
    }
    let ntargets = (tw.len() / 5) as u32;
    gpu.prepare(&cx, &cy, &tw)?;

    let mut step0: u64 = 0;
    let mut reported: u64 = 0;
    let mut steps = (*gpu.steps_hint()).max(1);
    while step0 < total_steps {
        if stop.load(Ordering::Relaxed) {
            *gpu.steps_hint() = steps;
            return Ok(false);
        }
        let s = (steps as u64).min(total_steps - step0) as u32;
        let t0 = Instant::now();
        gpu.launch(ntargets, slice, step0, s)?;
        let elapsed = t0.elapsed();
        for off in gpu.take_hits()? {
            if (off as u128) >= range.count {
                continue; // beyond the end of the range (padding of the last slice)
            }
            let (key, _) = range.start.add_u128(off as u128);
            match mul_g(&key).map(|p| p.hash160_compressed()) {
                Some(h) if targets.matches(&h) => on_hit(Hit { key, hash160: h }),
                _ => log::warn(&format!(
                    "{name} reported a match that does not verify (offset {off}); the GPU may be unstable."
                )),
            }
        }
        step0 += s as u64;
        let covered = covered_keys(range.count, slice, step0 * KEYS_PER_STEP, items) as u64;
        progress.fetch_add(covered - reported, Ordering::Relaxed);
        reported = covered;
        // Adapt the launch length.
        if elapsed < TARGET_LAUNCH / 2 && steps < 4096 {
            steps *= 2;
        } else if elapsed > TARGET_LAUNCH * 2 && steps > 1 {
            steps /= 2;
        }
    }
    *gpu.steps_hint() = steps;
    Ok(true)
}

/// Number of range keys covered when every work item has done `done` keys of its slice.
fn covered_keys(count: u128, slice: u64, done: u64, items: u64) -> u128 {
    let slice = slice as u128;
    let done = (done as u128).min(slice);
    let full = (count / slice).min(items as u128); // items whose slice lies fully inside
    let mut total = full * done;
    if full < items as u128 {
        let rest = count - full * slice; // the partial slice
        total += rest.min(done);
    }
    total
}

#[cfg(test)]
mod tests {
    use super::covered_keys;

    #[test]
    fn coverage_counting() {
        // 10 items, slice 100, range 950 keys: 9 full slices and one of 50.
        assert_eq!(covered_keys(950, 100, 0, 10), 0);
        assert_eq!(covered_keys(950, 100, 40, 10), 9 * 40 + 40);
        assert_eq!(covered_keys(950, 100, 60, 10), 9 * 60 + 50);
        assert_eq!(covered_keys(950, 100, 100, 10), 950);
        assert_eq!(covered_keys(1000, 100, 100, 10), 1000);
    }
}
