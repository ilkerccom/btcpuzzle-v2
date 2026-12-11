//! Kangaroo walk engines (algorithm `tw-v3`, docs/kangaroo-tw-v3.md). The
//! pool logic in kangaroo_mode.rs only sees [`KangarooEngine`].
//!
//! The CPU engine runs `walk` from crates/core/src/kangaroo_v3.rs; the GPU
//! engine runs the `kangaroo` kernel in kernels.cl, which must give the same
//! states, DPs and re-seeds bit for bit (checked by the kangaroo self-test).

use btcpuzzle_core::field::Fe;
use btcpuzzle_core::kangaroo::{JumpTable, Params};
use btcpuzzle_core::kangaroo_v3::{
    checkpoint_bits, walk, FoundDp, Kangaroo, SDist, QUIET_CHECKPOINT_SPACINGS,
};
use btcpuzzle_core::U256;
use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

pub enum Event {
    /// A distinguished point (not yet self-checked).
    Dp(FoundDp),
    /// This kangaroo left the distance bound or is caught in a cycle: re-seed it.
    Exhausted(usize),
}

pub trait KangarooEngine: Send {
    fn name(&self) -> String;
    /// Number of kangaroos.
    fn len(&self) -> usize;
    /// Walks for about `dur`; returns the events and the point additions done.
    fn run(&mut self, dur: Duration, stop: &AtomicBool) -> Result<(Vec<Event>, u64), String>;
    /// Walks every kangaroo exactly `steps` steps (self-test: GPU = CPU).
    fn run_steps(&mut self, steps: u32) -> Result<Vec<Event>, String>;
    /// Replaces kangaroo `k` (re-seed).
    fn set(&mut self, k: usize, kg: &Kangaroo) -> Result<(), String>;
    /// Replaces several kangaroos at once (one transfer on a GPU).
    fn set_many(&mut self, items: &[(usize, Kangaroo)]) -> Result<(), String> {
        for (k, kg) in items {
            self.set(*k, kg)?;
        }
        Ok(())
    }
    /// (distance, last audit distance) of every kangaroo, for the checkpoint.
    /// The point and its sign follow from the distance.
    fn snapshot(&mut self) -> Result<Vec<(SDist, SDist)>, String>;
}

// ---------------------------------------------------------------- CPU

pub struct CpuEngine {
    chunks: Vec<Vec<Kangaroo>>,
    /// Per chunk: kangaroos at the distance limit, waiting to be re-seeded.
    frozen: Vec<Vec<bool>>,
    table: JumpTable,
    params: Params,
    name: String,
}

/// Kangaroos per CPU thread (enough for an efficient batched inversion).
pub const CPU_PER_THREAD: usize = 1024;

impl CpuEngine {
    pub fn new(
        name: String,
        threads: usize,
        herd: Vec<Kangaroo>,
        params: &Params,
    ) -> Result<CpuEngine, String> {
        let per = herd.len().div_ceil(threads.max(1)).max(1);
        Ok(CpuEngine {
            chunks: herd.chunks(per).map(|c| c.to_vec()).collect(),
            frozen: herd.chunks(per).map(|c| vec![false; c.len()]).collect(),
            table: JumpTable::new(&params.jumps)?,
            params: params.clone(),
            name,
        })
    }

    fn per(&self) -> usize {
        self.chunks.first().map(|c| c.len()).unwrap_or(1).max(1)
    }
}

impl KangarooEngine for CpuEngine {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn len(&self) -> usize {
        self.chunks.iter().map(|c| c.len()).sum()
    }

    fn run(&mut self, dur: Duration, stop: &AtomicBool) -> Result<(Vec<Event>, u64), String> {
        let out: Mutex<Vec<Event>> = Mutex::new(Vec::new());
        let steps = AtomicU64::new(0);
        let per = self.per();
        let (table, params) = (&self.table, &self.params);
        std::thread::scope(|s| {
            for (ci, (chunk, frozen)) in self
                .chunks
                .iter_mut()
                .zip(self.frozen.iter_mut())
                .enumerate()
            {
                let (out, steps) = (&out, &steps);
                s.spawn(move || {
                    let deadline = Instant::now() + dur;
                    let mut scratch = (Vec::new(), Vec::new());
                    let mut ex = Vec::new();
                    while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
                        let mut found = Vec::new();
                        let adds = walk(
                            chunk,
                            ci * per,
                            table,
                            params,
                            32,
                            &mut found,
                            &mut ex,
                            frozen,
                            &mut scratch,
                        );
                        steps.fetch_add(adds, Ordering::Relaxed);
                        let mut o = out.lock().unwrap();
                        o.extend(found.into_iter().map(Event::Dp));
                        o.extend(ex.drain(..).map(Event::Exhausted));
                    }
                });
            }
        });
        Ok((out.into_inner().unwrap(), steps.load(Ordering::Relaxed)))
    }

    fn run_steps(&mut self, steps: u32) -> Result<Vec<Event>, String> {
        let per = self.per();
        let mut events = Vec::new();
        let mut scratch = (Vec::new(), Vec::new());
        for (ci, (chunk, frozen)) in self
            .chunks
            .iter_mut()
            .zip(self.frozen.iter_mut())
            .enumerate()
        {
            let (mut found, mut ex) = (Vec::new(), Vec::new());
            walk(
                chunk,
                ci * per,
                &self.table,
                &self.params,
                steps,
                &mut found,
                &mut ex,
                frozen,
                &mut scratch,
            );
            events.extend(found.into_iter().map(Event::Dp));
            events.extend(ex.into_iter().map(Event::Exhausted));
        }
        Ok(events)
    }

    fn set(&mut self, k: usize, kg: &Kangaroo) -> Result<(), String> {
        let per = self.per();
        if let Some(slot) = self
            .chunks
            .get_mut(k / per)
            .and_then(|c| c.get_mut(k % per))
        {
            *slot = *kg;
        }
        if let Some(f) = self
            .frozen
            .get_mut(k / per)
            .and_then(|c| c.get_mut(k % per))
        {
            *f = false;
        }
        Ok(())
    }

    fn snapshot(&mut self) -> Result<Vec<(SDist, SDist)>, String> {
        Ok(self
            .chunks
            .iter()
            .flatten()
            .map(|k| (k.dist, k.last_audit))
            .collect())
    }
}

// ---------------------------------------------------------------- GPU

/// Kangaroos per work item of kernel A `kangaroo`; must match the kernel's KGROUP.
pub const KGROUP: usize = 128;
/// Kangaroos per work item of the CUDA kernel `kangaroo_small`; must match
/// the kernel's KGROUP_SMALL.
pub const KGROUP_SMALL: usize = 12;
/// Words per jump-table record (must match the kernel's JT_WORDS).
pub const JT_WORDS: usize = 32;
/// Words per output record (must match the kernel's REC_WORDS).
pub const REC_WORDS: usize = 26;
/// Words per re-seed record of `kangaroo_set` (must match KSET_WORDS): k,
/// then every state word.
pub const KSET_WORDS: usize = 43;
/// Output records per launch (the backends allocate this many, of each kind).
pub const OUT_MAX: usize = 1 << 16;
/// Words per DP x record of kernel A (must match DPX_WORDS): k, step, x.
pub const DPX_WORDS: usize = 10;
/// Most steps per launch: kernel A keeps one 16-bit jump record per kangaroo
/// and step for kernel B.
pub const MAX_STEPS: u32 = 64;

/// Words of the jump-record buffer for `n` kangaroos.
pub fn jl_words(n: usize) -> usize {
    (n * MAX_STEPS as usize).div_ceil(2)
}
/// The kernel's state arrays (kx, ky, kd, ka, kc, kf) and their words per
/// kangaroo; see the comment above the kernel in kernels.cl.
pub const STATE_WORDS: [usize; 6] = [8, 8, 8, 8, 8, 2];
const KF_NEG: u32 = 1;
const KF_QSHIFT: u32 = 3;
/// Flag bits 20..31: look-ahead additions of the step in progress
/// ([`Kangaroo::ahead`], below 1024); the quiet count uses bits 3..19 (bits 1
/// and 2: retired by kernel B / kernel A).
const KF_ASHIFT: u32 = 20;
const KF_QMAX: u64 = (1 << (KF_ASHIFT - KF_QSHIFT)) - 1;
const TARGET_LAUNCH: Duration = Duration::from_millis(200);

/// Scalar arguments of one kernel launch.
#[derive(Clone, Copy, Debug)]
pub struct LaunchArgs {
    pub n: u32,
    pub steps: u32,
    pub jmask: u32,
    pub dp_bits: u32,
    pub audit_bits: u32,
    pub check_bits: u32,
    pub limit_bits: u32,
    /// Bit length of the longest jump.
    pub jump_bits: u32,
    pub quiet_limit: u32,
    pub out_max: u32,
}

/// What a GPU backend provides for the kangaroo kernel. All state arrays are
/// structure-of-arrays: word w of kangaroo k at index w * n + k.
pub trait GpuKangarooOps: Send {
    /// Work-group size; the number of work items is a multiple of it.
    fn local_size(&self) -> usize;
    /// Suggested number of work items for this device.
    fn suggested_items(&self) -> usize;
    /// Kangaroos per work item of the kernel in use.
    fn kgroup(&self) -> usize {
        KGROUP
    }
    /// Creates the state arrays (in [`STATE_WORDS`] order) and the jump table.
    fn upload(&mut self, n: usize, state: &[Vec<u32>], jt: &[u32]) -> Result<(), String>;
    /// Runs kernel A (`kangaroo`) and then kernel B (`kangaroo_dist`).
    fn launch(&mut self, a: &LaunchArgs) -> Result<(), String>;
    /// Output records of the last launches (REC_WORDS words each) and the DP
    /// x records of kernel A (DPX_WORDS words each); clears both.
    fn take_records(&mut self, out_max: usize) -> Result<(Vec<u32>, Vec<u32>), String>;
    /// Writes re-seeded kangaroos with the `kangaroo_set` kernel
    /// (KSET_WORDS words per kangaroo).
    fn write_kangaroos(&mut self, n: usize, recs: &[u32]) -> Result<(), String>;
    /// Reads state array `i` (STATE_WORDS[i] * n words).
    fn read_array(&mut self, n: usize, i: usize) -> Result<Vec<u32>, String>;
}

pub fn words(v: &[u64; 4]) -> [u32; 8] {
    let mut w = [0u32; 8];
    for i in 0..4 {
        w[2 * i] = v[i] as u32;
        w[2 * i + 1] = (v[i] >> 32) as u32;
    }
    w
}

fn from_words(w: &[u32]) -> [u64; 4] {
    let mut v = [0u64; 4];
    for i in 0..4 {
        v[i] = w[2 * i] as u64 | (w[2 * i + 1] as u64) << 32;
    }
    v
}

/// Two's complement negation of 256-bit words.
fn negate_words(w: &mut [u32; 8]) {
    let mut c = 1u64;
    for v in w.iter_mut() {
        c += (!*v) as u64;
        *v = c as u32;
        c >>= 32;
    }
}

/// A signed distance as the kernel stores it (256-bit two's complement).
pub fn sdist_words(d: &SDist) -> [u32; 8] {
    let mut w = words(&d.mag.0);
    if d.neg && !d.mag.is_zero() {
        negate_words(&mut w);
    }
    w
}

/// The signed distance of kernel words.
pub fn words_sdist(w: &[u32]) -> SDist {
    let mut v: [u32; 8] = w[..8].try_into().unwrap();
    let neg = v[7] >> 31 == 1;
    if neg {
        negate_words(&mut v);
    }
    SDist {
        neg,
        mag: U256(from_words(&v)),
    }
}

/// The kernel state of one kangaroo, in [`STATE_WORDS`] order.
fn state_of(kg: &Kangaroo) -> [Vec<u32>; 6] {
    let flags = (kg.neg_e as u32 * KF_NEG)
        | ((kg.quiet.min(KF_QMAX) as u32) << KF_QSHIFT)
        | (kg.ahead << KF_ASHIFT);
    [
        words(&kg.pos.x.0).to_vec(),
        words(&kg.pos.y.0).to_vec(),
        sdist_words(&kg.dist).to_vec(),
        sdist_words(&kg.last_audit).to_vec(),
        sdist_words(&kg.anchor).to_vec(),
        vec![flags, kg.checks],
    ]
}

/// Largest kangaroo count the device handles well (a multiple of the group size).
pub fn gpu_capacity<G: GpuKangarooOps>(ops: &G) -> usize {
    let l = ops.local_size().max(1);
    (ops.suggested_items() / l).max(1) * l * ops.kgroup()
}

/// Rounds `n` down to a count the kernel layout supports: whole work items
/// of `kgroup` kangaroos, and whole work groups when there are enough items
/// (small pool caps run with smaller groups, see [`launch_local`]).
pub fn gpu_usable(n: usize, local: usize, kgroup: usize) -> usize {
    let items = n / kgroup;
    let local = local.max(1);
    if items >= local {
        (items / local) * local * kgroup
    } else {
        items * kgroup
    }
}

/// Work-group size for `items` work items: the largest power of two up to
/// `local` that divides `items`.
pub fn launch_local(items: usize, local: usize) -> usize {
    let mut l = local.max(1).next_power_of_two();
    if l > local {
        l /= 2;
    }
    while l > 1 && !items.is_multiple_of(l) {
        l /= 2;
    }
    l.max(1)
}

pub struct GpuEngine<G: GpuKangarooOps> {
    ops: G,
    n: usize,
    name: String,
    args: LaunchArgs,
}

impl<G: GpuKangarooOps> GpuEngine<G> {
    pub fn new(
        mut ops: G,
        name: String,
        herd: &[Kangaroo],
        params: &Params,
        table: &JumpTable,
    ) -> Result<GpuEngine<G>, String> {
        let n = herd.len();
        if n == 0 || !n.is_multiple_of(ops.kgroup()) {
            return Err(format!("kangaroo count {n} does not fit the GPU layout"));
        }
        let mut state: Vec<Vec<u32>> = STATE_WORDS.iter().map(|w| vec![0u32; w * n]).collect();
        for (k, kg) in herd.iter().enumerate() {
            for (arr, v) in state.iter_mut().zip(state_of(kg)) {
                for (w, x) in v.iter().enumerate() {
                    arr[w * n + k] = *x;
                }
            }
        }
        // Jump table: one 128-byte record per jump (x, y, distance, padding),
        // so that a step reads a single cache line with vector loads.
        let mut jt = Vec::with_capacity(JT_WORDS * table.pts.len());
        for (p, d) in table.pts.iter().zip(&table.dist) {
            jt.extend_from_slice(&words(&p.x.0));
            jt.extend_from_slice(&words(&p.y.0));
            jt.extend_from_slice(&words(&d.0));
            jt.extend_from_slice(&[0u32; 8]);
        }
        ops.upload(n, &state, &jt)?;
        let jump_bits = table
            .dist
            .iter()
            .map(btcpuzzle_core::kangaroo::bit_len)
            .max()
            .unwrap_or(1);
        let m = table.pts.len();
        let check_bits = checkpoint_bits(m);
        Ok(GpuEngine {
            ops,
            n,
            name,
            args: LaunchArgs {
                n: n as u32,
                steps: 4,
                jmask: (m - 1) as u32,
                dp_bits: params.dp_bits,
                audit_bits: params.audit_bits,
                check_bits,
                limit_bits: params.max_distance_bits,
                jump_bits,
                quiet_limit: (QUIET_CHECKPOINT_SPACINGS << check_bits) as u32,
                out_max: OUT_MAX as u32,
            },
        })
    }

    /// One launch of `steps` steps; returns its events and whether an
    /// output buffer was full.
    fn launch(&mut self, steps: u32, events: &mut Vec<Event>) -> Result<bool, String> {
        let a = LaunchArgs {
            steps: steps.min(MAX_STEPS),
            ..self.args
        };
        self.ops.launch(&a)?;
        let (recs, dpx) = self.ops.take_records(OUT_MAX)?;
        let mut full = recs.len() / REC_WORDS >= OUT_MAX || dpx.len() / DPX_WORDS >= OUT_MAX;
        // Kernel B reports a DP with its step in place of x; kernel A wrote
        // the x of every DP it met (also those of kangaroos that kernel B
        // retired earlier in the launch, which have no record here).
        let xs: HashMap<(u32, u32), &[u32]> = dpx
            .chunks(DPX_WORDS)
            .map(|r| ((r[0], r[1]), &r[2..10]))
            .collect();
        for r in recs.chunks(REC_WORDS) {
            let k = r[1] as usize;
            if r[0] == 1 {
                events.push(Event::Exhausted(k));
            } else {
                let Some(x) = xs.get(&(r[1], r[2])) else {
                    // Its x did not fit in the DP buffer: lost, like a record
                    // that does not fit; shorter launches follow.
                    full = true;
                    continue;
                };
                events.push(Event::Dp(FoundDp {
                    k,
                    x: Fe(from_words(x)),
                    d: words_sdist(&r[10..18]),
                    p: words_sdist(&r[18..26]),
                }));
            }
        }
        Ok(full)
    }
}

impl<G: GpuKangarooOps> KangarooEngine for GpuEngine<G> {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn len(&self) -> usize {
        self.n
    }

    fn run(&mut self, dur: Duration, stop: &AtomicBool) -> Result<(Vec<Event>, u64), String> {
        let deadline = Instant::now() + dur;
        let mut events = Vec::new();
        let mut steps_done = 0u64;
        while Instant::now() < deadline && !stop.load(Ordering::Relaxed) {
            let t0 = Instant::now();
            let steps = self.args.steps;
            let full = self.launch(steps, &mut events)?;
            let el = t0.elapsed();
            steps_done += steps as u64 * self.n as u64;
            // Keep launches near the target length, and short enough that the
            // output buffer never overflows.
            if full {
                self.args.steps = (steps / 2).max(1);
            } else if el < TARGET_LAUNCH / 2 && steps < MAX_STEPS {
                self.args.steps = steps * 2;
            } else if el > TARGET_LAUNCH * 2 && steps > 1 {
                self.args.steps = steps / 2;
            }
        }
        Ok((events, steps_done))
    }

    fn run_steps(&mut self, steps: u32) -> Result<Vec<Event>, String> {
        let mut events = Vec::new();
        let mut left = steps;
        while left > 0 {
            let s = left.min(MAX_STEPS);
            if self.launch(s, &mut events)? {
                return Err("kangaroo output buffer full".into());
            }
            left -= s;
        }
        Ok(events)
    }

    fn set(&mut self, k: usize, kg: &Kangaroo) -> Result<(), String> {
        self.set_many(&[(k, *kg)])
    }

    fn set_many(&mut self, items: &[(usize, Kangaroo)]) -> Result<(), String> {
        let mut recs = Vec::with_capacity(items.len() * KSET_WORDS);
        for (k, kg) in items.iter().filter(|(k, _)| *k < self.n) {
            recs.push(*k as u32);
            for v in state_of(kg) {
                recs.extend_from_slice(&v);
            }
        }
        if recs.is_empty() {
            return Ok(());
        }
        self.ops.write_kangaroos(self.n, &recs)
    }

    fn snapshot(&mut self) -> Result<Vec<(SDist, SDist)>, String> {
        let kd = self.ops.read_array(self.n, 2)?;
        let ka = self.ops.read_array(self.n, 3)?;
        let n = self.n;
        let pick = |arr: &[u32], k: usize| {
            let mut w = [0u32; 8];
            for (i, v) in w.iter_mut().enumerate() {
                *v = arr[i * n + k];
            }
            w
        };
        Ok((0..n)
            .map(|k| (words_sdist(&pick(&kd, k)), words_sdist(&pick(&ka, k))))
            .collect())
    }
}

// ------------------------------------------------------------ devices

pub enum GpuOpsBox {
    Ocl(crate::opencl::OclKangaroo),
    Cuda(crate::cuda::CudaKangaroo),
}

impl GpuOpsBox {
    fn local(&self) -> usize {
        match self {
            GpuOpsBox::Ocl(o) => o.local_size(),
            GpuOpsBox::Cuda(o) => o.local_size(),
        }
    }

    fn kgroup(&self) -> usize {
        match self {
            GpuOpsBox::Ocl(o) => o.kgroup(),
            GpuOpsBox::Cuda(o) => o.kgroup(),
        }
    }
}

/// A device that runs kangaroos: the CPU, or a GPU from the device list.
pub enum KDevice {
    Cpu {
        name: String,
        threads: usize,
    },
    Gpu {
        entry: crate::devices::Entry,
        ops: Option<Box<GpuOpsBox>>,
    },
}

impl KDevice {
    pub fn name(&self) -> String {
        match self {
            KDevice::Cpu { name, .. } => name.clone(),
            KDevice::Gpu { entry, .. } => entry.name().to_string(),
        }
    }

    fn ensure_ops(&mut self) -> Result<(), String> {
        if let KDevice::Gpu { entry, ops } = self {
            if ops.is_none() {
                *ops = Some(Box::new(match &entry.kind {
                    crate::devices::Kind::OpenCl(d) => {
                        GpuOpsBox::Ocl(crate::opencl::OclKangaroo::new(d)?)
                    }
                    // On NVIDIA cards the tw-v3 kangaroo kernel runs through CUDA:
                    // 3.1 against 2.2 Gstep/s through OpenCL on an RTX 3090
                    // (same source; for tw-v2 it was the other way round). OpenCL
                    // is used when this build has no CUDA kernel, or with
                    // BTCPUZZLE_KANG_OPENCL=1.
                    crate::devices::Kind::Cuda(d) => {
                        let force_ocl =
                            std::env::var("BTCPUZZLE_KANG_OPENCL").is_ok_and(|v| v == "1");
                        let cuda = if force_ocl {
                            Err("OpenCL forced".to_string())
                        } else {
                            crate::cuda::CudaKangaroo::new(d)
                        };
                        match cuda {
                            Ok(c) => GpuOpsBox::Cuda(c),
                            Err(e) => match crate::devices::opencl_twin(d) {
                                Some(o) => GpuOpsBox::Ocl(crate::opencl::OclKangaroo::new(&o)?),
                                None => return Err(e),
                            },
                        }
                    }
                }));
            }
        }
        Ok(())
    }

    /// Kangaroos this device runs well (what we ask the pool for).
    pub fn capacity(&mut self) -> Result<usize, String> {
        self.ensure_ops()?;
        Ok(match self {
            KDevice::Cpu { threads, .. } => *threads * CPU_PER_THREAD,
            KDevice::Gpu { ops, .. } => match ops.as_deref().unwrap() {
                GpuOpsBox::Ocl(o) => gpu_capacity(o),
                GpuOpsBox::Cuda(o) => gpu_capacity(o),
            },
        })
    }

    /// The part of `n` granted kangaroos this device can use.
    pub fn usable(&mut self, n: usize) -> Result<usize, String> {
        self.ensure_ops()?;
        Ok(match self {
            KDevice::Cpu { .. } => n,
            KDevice::Gpu { ops, .. } => {
                let o = ops.as_ref().unwrap();
                gpu_usable(n, o.local(), o.kgroup())
            }
        })
    }

    pub fn engine(
        &mut self,
        herd: Vec<Kangaroo>,
        params: &Params,
        table: &JumpTable,
    ) -> Result<Box<dyn KangarooEngine>, String> {
        self.ensure_ops()?;
        let name = self.name();
        match self {
            KDevice::Cpu { threads, .. } => {
                Ok(Box::new(CpuEngine::new(name, *threads, herd, params)?))
            }
            KDevice::Gpu { ops, .. } => match *ops.take().ok_or("GPU already in use")? {
                GpuOpsBox::Ocl(o) => Ok(Box::new(GpuEngine::new(o, name, &herd, params, table)?)),
                GpuOpsBox::Cuda(o) => Ok(Box::new(GpuEngine::new(o, name, &herd, params, table)?)),
            },
        }
    }
}

/// Work items per SM / compute unit for the kangaroo kernel. Enough to keep
/// the device busy while kangaroo state is read from and written to memory
/// (128 per SM left an RTX 3090 three quarters idle). BTCPUZZLE_KANG_PER_SM
/// overrides it for tuning experiments.
pub fn items_per_unit(default: usize) -> usize {
    std::env::var("BTCPUZZLE_KANG_PER_SM")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// New kangaroos for the indices `ks`, made by `make` on up to `threads` CPU
/// threads. A start costs a scalar multiplication, and a large GPU herd
/// re-seeds thousands of kangaroos a second (cycles): on one thread that kept
/// the GPU waiting about 10% of the time.
pub fn reseed_many<F>(ks: &[usize], threads: usize, make: F) -> Vec<(usize, Kangaroo)>
where
    F: Fn() -> Kangaroo + Sync,
{
    if ks.len() < 32 || threads <= 1 {
        return ks.iter().map(|&k| (k, make())).collect();
    }
    let per = ks.len().div_ceil(threads);
    let make = &make;
    std::thread::scope(|s| {
        let parts: Vec<_> = ks
            .chunks(per)
            .map(|part| s.spawn(move || part.iter().map(|&k| (k, make())).collect::<Vec<_>>()))
            .collect();
        parts.into_iter().flat_map(|p| p.join().unwrap()).collect()
    })
}
