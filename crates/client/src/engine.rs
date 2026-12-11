//! Search devices. Every backend (CPU, OpenCL; CUDA later) exposes the same
//! `Searcher` interface to the pool loops. `MultiSearcher` lets several
//! devices work on one range together (gpu_mode=shared).

use btcpuzzle_core::scan::{CpuScanner, Hit, KeyRange, Targets};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// `Ok(true)`: range finished. `Ok(false)`: interrupted by `stop`.
/// `Err`: the device failed (other devices keep working).
pub type ScanResult = Result<bool, String>;

pub trait Searcher: Send + Sync {
    /// Model name, sent as the `GPUName` header.
    fn name(&self) -> String;
    /// Number of physical devices behind this searcher (`GPUCount` header).
    fn device_count(&self) -> u32 {
        1
    }
    fn scan(
        &self,
        range: &KeyRange,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
    ) -> ScanResult;
}

pub struct CpuSearcher {
    scanner: CpuScanner,
    name: String,
}

impl CpuSearcher {
    pub fn new(threads: usize) -> CpuSearcher {
        let threads = if threads == 0 {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
        } else {
            threads
        };
        CpuSearcher {
            scanner: CpuScanner::new(threads),
            name: format!("CPU {}", cpu_model()),
        }
    }

    pub fn threads(&self) -> usize {
        self.scanner.threads()
    }
}

impl Searcher for CpuSearcher {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn scan(
        &self,
        range: &KeyRange,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
    ) -> ScanResult {
        Ok(self.scanner.scan(range, targets, stop, progress, on_hit))
    }
}

/// Several devices scanning one range together (gpu_mode=shared).
///
/// Each device repeatedly takes the next piece of the range, sized to about
/// `CHUNK_SECS` of its own measured speed. Fast devices therefore do more of
/// the work, and a slow device never holds up the end of the range for long.
/// The piece of a device that fails is scanned again by the healthy ones.
pub struct MultiSearcher {
    devices: Vec<Box<dyn Searcher>>,
}

/// First piece for a device whose speed is not known yet.
const FIRST_CHUNK: u128 = 1 << 26;
/// Smallest piece (keeps the per-piece setup cost negligible).
const MIN_CHUNK: u128 = 1 << 24;
/// Target duration of one piece.
const CHUNK_SECS: f64 = 10.0;

struct Work {
    /// Offset of the first key not handed out yet.
    next: u128,
    /// Pieces (offset, count) given back by failed devices.
    retry: Vec<(u128, u128)>,
}

impl MultiSearcher {
    pub fn new(devices: Vec<Box<dyn Searcher>>) -> MultiSearcher {
        MultiSearcher { devices }
    }
}

impl Searcher for MultiSearcher {
    fn name(&self) -> String {
        let names: Vec<String> = self.devices.iter().map(|d| d.name()).collect();
        if names.windows(2).all(|w| w[0] == w[1]) {
            format!("{} x{}", names[0], names.len())
        } else {
            names.join(" + ")
        }
    }

    fn device_count(&self) -> u32 {
        self.devices.iter().map(|d| d.device_count()).sum()
    }

    fn scan(
        &self,
        range: &KeyRange,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
    ) -> ScanResult {
        if self.devices.len() == 1 {
            return self.devices[0].scan(range, targets, stop, progress, on_hit);
        }
        let n = self.devices.len() as u128;
        let work = Mutex::new(Work {
            next: 0,
            retry: Vec::new(),
        });
        let done_keys = Mutex::new(0u128);
        // Last measured speed of every device (0 = unknown or failed).
        let speeds = Mutex::new(vec![0f64; self.devices.len()]);
        let failures: Mutex<Vec<String>> = Mutex::new(Vec::new());
        let failed: Vec<AtomicBool> = self
            .devices
            .iter()
            .map(|_| AtomicBool::new(false))
            .collect();

        // Rounds: a piece given back by a failed device after the others
        // finished is picked up in the next round by the healthy devices.
        loop {
            std::thread::scope(|s| {
                for (di, dev) in self.devices.iter().enumerate() {
                    if failed[di].load(Ordering::Relaxed) {
                        continue;
                    }
                    let (work, done_keys, failures, failed, speeds) =
                        (&work, &done_keys, &failures, &failed, &speeds);
                    s.spawn(move || {
                        let mut speed: Option<f64> = None;
                        loop {
                            if stop.load(Ordering::Relaxed) {
                                break;
                            }
                            let piece = {
                                let mut w = work.lock().unwrap();
                                if let Some(p) = w.retry.pop() {
                                    p
                                } else {
                                    let remaining = range.count - w.next;
                                    if remaining == 0 {
                                        break;
                                    }
                                    let wanted = match speed {
                                        None => FIRST_CHUNK,
                                        Some(sp) => (sp * CHUNK_SECS) as u128,
                                    };
                                    // Near the end, take only this device's share of what
                                    // is left, in proportion to the measured speeds.
                                    let share = {
                                        let sp = speeds.lock().unwrap();
                                        let known: Vec<f64> =
                                            sp.iter().copied().filter(|v| *v > 0.0).collect();
                                        match (speed, known.is_empty()) {
                                            (Some(me), false) => me / known.iter().sum::<f64>(),
                                            _ => 1.0 / n as f64,
                                        }
                                    };
                                    let fair = (remaining as f64 * share) as u128;
                                    let size = wanted
                                        .min(fair.max(MIN_CHUNK))
                                        .max(MIN_CHUNK)
                                        .min(remaining);
                                    let p = (w.next, size);
                                    w.next += size;
                                    p
                                }
                            };
                            let sub = KeyRange {
                                start: range.start.add_u128(piece.0).0,
                                count: piece.1,
                            };
                            let t0 = Instant::now();
                            // Progress is reported live. A failed piece is scanned again,
                            // so the shown total can briefly exceed 100%; completion is
                            // decided by `done_keys`, not by it.
                            match dev.scan(&sub, targets, stop, progress, on_hit) {
                                Ok(true) => {
                                    *done_keys.lock().unwrap() += piece.1;
                                    let secs = t0.elapsed().as_secs_f64().max(1e-3);
                                    speed = Some(piece.1 as f64 / secs);
                                    speeds.lock().unwrap()[di] = piece.1 as f64 / secs;
                                }
                                Ok(false) => break,
                                Err(e) => {
                                    crate::log::error(&format!(
                                        "{} failed: {e}. The other devices take over its work.",
                                        dev.name()
                                    ));
                                    failures
                                        .lock()
                                        .unwrap()
                                        .push(format!("{}: {e}", dev.name()));
                                    work.lock().unwrap().retry.push(piece);
                                    failed[di].store(true, Ordering::Relaxed);
                                    speeds.lock().unwrap()[di] = 0.0;
                                    break;
                                }
                            }
                        }
                    });
                }
            });

            if *done_keys.lock().unwrap() == range.count {
                return Ok(true);
            }
            if stop.load(Ordering::Relaxed) {
                return Ok(false);
            }
            let healthy = failed.iter().any(|f| !f.load(Ordering::Relaxed));
            if !healthy || work.lock().unwrap().retry.is_empty() {
                return Err(failures.into_inner().unwrap().join("; "));
            }
        }
    }
}

/// CPU brand string, e.g. "AMD Ryzen 9 9950X3D 16-Core Processor".
pub fn cpu_model() -> String {
    #[cfg(target_arch = "x86_64")]
    {
        use std::arch::x86_64::__cpuid;
        #[allow(unused_unsafe)]
        let max = unsafe { __cpuid(0x8000_0000) }.eax;
        if max >= 0x8000_0004 {
            let mut bytes = Vec::with_capacity(48);
            for leaf in 0x8000_0002u32..=0x8000_0004 {
                #[allow(unused_unsafe)]
                let r = unsafe { __cpuid(leaf) };
                for reg in [r.eax, r.ebx, r.ecx, r.edx] {
                    bytes.extend_from_slice(&reg.to_le_bytes());
                }
            }
            let s = String::from_utf8_lossy(&bytes)
                .trim_matches(char::from(0))
                .trim()
                .to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    // macOS (also Apple silicon): "Apple M2", "Apple M3 Pro", ...
    #[cfg(target_os = "macos")]
    {
        let mut buf = [0u8; 128];
        let mut len = buf.len();
        let rc = unsafe {
            libc::sysctlbyname(
                c"machdep.cpu.brand_string".as_ptr(),
                buf.as_mut_ptr().cast(),
                &mut len,
                std::ptr::null_mut(),
                0,
            )
        };
        if rc == 0 {
            let s = String::from_utf8_lossy(&buf[..len.min(buf.len())])
                .trim_matches(char::from(0))
                .trim()
                .to_string();
            if !s.is_empty() {
                return s;
            }
        }
    }
    std::env::consts::ARCH.to_string()
}
