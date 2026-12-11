//! OpenCL backend (AMD, Intel, and NVIDIA when CUDA is not available).
//!
//! The OpenCL library is loaded at run time, so the client still starts on
//! machines without it.

use crate::engine::{ScanResult, Searcher};
use crate::gpu::{self, GpuOps, HALF, OUT_MAX};
use btcpuzzle_core::scan::{Hit, KeyRange, Targets};
use opencl3::command_queue::CommandQueue;
use opencl3::context::Context;
use opencl3::device::{get_all_devices, Device, CL_DEVICE_TYPE_GPU};
use opencl3::kernel::{ExecuteKernel, Kernel};
use opencl3::memory::{Buffer, CL_MEM_READ_ONLY, CL_MEM_READ_WRITE};
use opencl3::program::Program;
use opencl3::types::{cl_uint, cl_ulong, CL_BLOCKING};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::Mutex;

const SOURCE: &str = include_str!("kernels/kernels.cl");
/// Preferred work-group size (lowered to what the device and kernel allow).
const LOCAL_SIZE: usize = 256;

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub name: String,
    pub vendor: String,
    pub compute_units: u32,
    pub clock_mhz: u32,
    pub memory_mb: u64,
    pub integrated: bool,
    /// PCI bus and device (slot) number on NVIDIA's OpenCL, if reported.
    pub pci_nv: Option<(u32, u32)>,
    id: opencl3::types::cl_device_id,
}

// Device ids are plain handles owned by the OpenCL runtime.
unsafe impl Send for DeviceInfo {}
unsafe impl Sync for DeviceInfo {}

impl DeviceInfo {
    pub fn is_nvidia(&self) -> bool {
        self.vendor.to_ascii_lowercase().contains("nvidia")
    }

    /// Apple silicon GPU (M1, M2, ...). It shares memory with the CPU, but it
    /// needs a full-size workload like a dedicated card.
    pub fn is_apple(&self) -> bool {
        self.vendor.eq_ignore_ascii_case("apple")
    }

    /// An integrated GPU that gets the small workload (Intel, AMD APUs).
    fn small_workload(&self) -> bool {
        self.integrated && !self.is_apple()
    }

    fn score(&self) -> u64 {
        let base = self.compute_units as u64 * self.clock_mhz.max(1) as u64;
        if self.integrated {
            base
        } else {
            base * 16
        }
    }
}

/// All OpenCL GPUs, best first. Empty if OpenCL is not installed.
pub fn list_devices() -> Vec<DeviceInfo> {
    let ids = match std::panic::catch_unwind(|| get_all_devices(CL_DEVICE_TYPE_GPU)) {
        Ok(Ok(ids)) => ids,
        _ => return Vec::new(),
    };
    let mut out: Vec<DeviceInfo> = ids
        .into_iter()
        .map(|id| {
            let d = Device::new(id);
            DeviceInfo {
                name: d.name().unwrap_or_default().trim().to_string(),
                vendor: d.vendor().unwrap_or_default().trim().to_string(),
                compute_units: d.max_compute_units().unwrap_or(1),
                clock_mhz: d.max_clock_frequency().unwrap_or(0),
                memory_mb: d.global_mem_size().unwrap_or(0) / (1024 * 1024),
                integrated: d.host_unified_memory().unwrap_or(false),
                pci_nv: match (d.pci_bus_id_nv(), d.pci_slot_id_nv()) {
                    (Ok(b), Ok(s)) => Some((b, s)),
                    _ => None,
                },
                id,
            }
        })
        .collect();
    out.sort_by_key(|d| std::cmp::Reverse(d.score()));
    out
}

fn cl_err<E: std::fmt::Display>(what: &'static str) -> impl Fn(E) -> String {
    move |e| format!("OpenCL {what}: {e}")
}

/// Per-scan buffers.
struct ScanBuffers {
    cx: Buffer<cl_uint>,
    cy: Buffer<cl_uint>,
    targets: Buffer<cl_uint>,
    count: Buffer<cl_uint>,
    out: Buffer<cl_ulong>,
}

struct State {
    context: Context,
    queue: CommandQueue,
    kernel: Kernel,
    gx: Buffer<cl_uint>,
    gy: Buffer<cl_uint>,
    g2: Buffer<cl_uint>,
    work_items: usize,
    local: usize,
    steps: u32,
    bufs: Option<ScanBuffers>,
}

pub struct OclSearcher {
    info: DeviceInfo,
    state: Mutex<State>,
}

impl OclSearcher {
    pub fn new(info: &DeviceInfo) -> Result<OclSearcher, String> {
        let device = Device::new(info.id);
        let context = Context::from_device(&device).map_err(cl_err("context"))?;
        #[allow(deprecated)]
        let queue = CommandQueue::create_default(&context, 0).map_err(cl_err("queue"))?;
        let opts = format!("-D HALF={HALF}");
        let program = Program::create_and_build_from_source(&context, SOURCE, &opts)
            .map_err(|e| format!("OpenCL kernel build failed on {}:\n{e}", info.name))?;
        let kernel = Kernel::create(&program, "scan").map_err(cl_err("kernel"))?;

        let (gxw, gyw, g2w) = gpu::table_words();
        let make = |data: &[u32]| -> Result<Buffer<cl_uint>, String> {
            let mut b = unsafe {
                Buffer::<cl_uint>::create(&context, CL_MEM_READ_ONLY, data.len(), ptr::null_mut())
            }
            .map_err(cl_err("buffer"))?;
            unsafe { queue.enqueue_write_buffer(&mut b, CL_BLOCKING, 0, data, &[]) }
                .map_err(cl_err("write"))?;
            Ok(b)
        };
        let gx = make(&gxw)?;
        let gy = make(&gyw)?;
        let g2 = make(&g2w)?;

        let kernel_max = kernel.get_work_group_size(info.id).unwrap_or(64).max(1);
        let local = LOCAL_SIZE
            .min(kernel_max)
            .min(device.max_work_group_size().unwrap_or(64).max(1));
        // Enough work items to fill the device several times over. Apple M2 Pro:
        // 97 Mkey/s with 256 per compute unit, 233 Mkey/s with 1024.
        let per_cu = if info.small_workload() { 256 } else { 1024 };
        let work_items =
            (info.compute_units as usize * per_cu).clamp(local, 1 << 18) / local * local;

        let state = State {
            context,
            queue,
            kernel,
            gx,
            gy,
            g2,
            work_items,
            local,
            steps: 1,
            bufs: None,
        };
        Ok(OclSearcher {
            info: info.clone(),
            state: Mutex::new(state),
        })
    }
}

impl GpuOps for State {
    fn work_items(&self) -> usize {
        self.work_items
    }

    fn prepare(&mut self, cx: &[u32], cy: &[u32], targets: &[u32]) -> Result<(), String> {
        let ctx = &self.context;
        let q = &self.queue;
        let new = |len: usize, flags| unsafe {
            Buffer::<cl_uint>::create(ctx, flags, len, ptr::null_mut())
        };
        let mut b = ScanBuffers {
            cx: new(cx.len(), CL_MEM_READ_WRITE).map_err(cl_err("buffer"))?,
            cy: new(cy.len(), CL_MEM_READ_WRITE).map_err(cl_err("buffer"))?,
            targets: new(targets.len(), CL_MEM_READ_ONLY).map_err(cl_err("buffer"))?,
            count: new(1, CL_MEM_READ_WRITE).map_err(cl_err("buffer"))?,
            out: unsafe {
                Buffer::<cl_ulong>::create(ctx, CL_MEM_READ_WRITE, OUT_MAX, ptr::null_mut())
            }
            .map_err(cl_err("buffer"))?,
        };
        unsafe {
            q.enqueue_write_buffer(&mut b.cx, CL_BLOCKING, 0, cx, &[])
                .map_err(cl_err("write"))?;
            q.enqueue_write_buffer(&mut b.cy, CL_BLOCKING, 0, cy, &[])
                .map_err(cl_err("write"))?;
            q.enqueue_write_buffer(&mut b.targets, CL_BLOCKING, 0, targets, &[])
                .map_err(cl_err("write"))?;
            q.enqueue_write_buffer(&mut b.count, CL_BLOCKING, 0, &[0u32], &[])
                .map_err(cl_err("write"))?;
        }
        self.bufs = Some(b);
        Ok(())
    }

    fn launch(&mut self, ntargets: u32, slice: u64, step0: u64, steps: u32) -> Result<(), String> {
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let out_max = OUT_MAX as u32;
        unsafe {
            ExecuteKernel::new(&self.kernel)
                .set_arg(&b.cx)
                .set_arg(&b.cy)
                .set_arg(&self.gx)
                .set_arg(&self.gy)
                .set_arg(&self.g2)
                .set_arg(&b.targets)
                .set_arg(&ntargets)
                .set_arg(&(slice as cl_ulong))
                .set_arg(&(step0 as cl_ulong))
                .set_arg(&steps)
                .set_arg(&b.count)
                .set_arg(&b.out)
                .set_arg(&out_max)
                .set_global_work_size(self.work_items)
                .set_local_work_size(self.local)
                .enqueue_nd_range(&self.queue)
                .map_err(cl_err("launch"))?;
        }
        self.queue.finish().map_err(cl_err("finish"))
    }

    fn take_hits(&mut self) -> Result<Vec<u64>, String> {
        let q = &self.queue;
        let b = self.bufs.as_mut().ok_or("buffers not prepared")?;
        let mut c = [0u32];
        unsafe { q.enqueue_read_buffer(&b.count, CL_BLOCKING, 0, &mut c, &[]) }
            .map_err(cl_err("read"))?;
        if c[0] == 0 {
            return Ok(Vec::new());
        }
        let mut offs = vec![0u64; OUT_MAX];
        unsafe { q.enqueue_read_buffer(&b.out, CL_BLOCKING, 0, &mut offs, &[]) }
            .map_err(cl_err("read"))?;
        unsafe { q.enqueue_write_buffer(&mut b.count, CL_BLOCKING, 0, &[0u32], &[]) }
            .map_err(cl_err("write"))?;
        offs.truncate((c[0] as usize).min(OUT_MAX));
        Ok(offs)
    }

    fn steps_hint(&mut self) -> &mut u32 {
        &mut self.steps
    }
}

impl Searcher for OclSearcher {
    fn name(&self) -> String {
        self.info.name.clone()
    }

    fn scan(
        &self,
        range: &KeyRange,
        targets: &Targets,
        stop: &AtomicBool,
        progress: &AtomicU64,
        on_hit: &(dyn Fn(Hit) + Sync),
    ) -> ScanResult {
        let mut st = self.state.lock().unwrap();
        let r = gpu::scan(
            &mut *st,
            &self.info.name,
            range,
            targets,
            stop,
            progress,
            on_hit,
        );
        st.bufs = None;
        r
    }
}

// ------------------------------------------------------------- kangaroo

/// The kangaroo kernel on an OpenCL device.
pub struct OclKangaroo {
    context: Context,
    queue: CommandQueue,
    /// Kernel A (`kangaroo`): the point walk and its jump records.
    kernel: Kernel,
    /// Kernel B (`kangaroo_dist`): distances, cycle rules and events.
    dist: Kernel,
    /// Work-group size for kernel B (at most 256).
    dist_local: usize,
    /// `kangaroo_set`: writes re-seeded kangaroos.
    setter: Kernel,
    local: usize,
    items: usize,
    bufs: Option<KBufs>,
}

struct KBufs {
    /// The kernel state arrays (kangaroo_engine::STATE_WORDS order).
    state: Vec<Buffer<cl_uint>>,
    jt: Buffer<cl_uint>,
    count: Buffer<cl_uint>,
    out: Buffer<cl_uint>,
    /// Jump records of kernel A (16 bits per kangaroo and step).
    jl: Buffer<cl_uint>,
    /// DP x records of kernel A and their count.
    dpx_count: Buffer<cl_uint>,
    dpx: Buffer<cl_uint>,
    /// Re-seed records for `kangaroo_set` (grown as needed).
    recs: Option<(Buffer<cl_uint>, usize)>,
}

// OpenCL objects are thread-safe handles; the engine uses them from one thread at a time.
unsafe impl Send for OclKangaroo {}

impl OclKangaroo {
    pub fn new(info: &DeviceInfo) -> Result<OclKangaroo, String> {
        let device = Device::new(info.id);
        let context = Context::from_device(&device).map_err(cl_err("context"))?;
        #[allow(deprecated)]
        let queue = CommandQueue::create_default(&context, 0).map_err(cl_err("queue"))?;
        let opts = format!(
            "-D HALF={HALF} -D KGROUP={} {}",
            crate::kangaroo_engine::KGROUP,
            std::env::var("BTCPUZZLE_OCL_OPTS").unwrap_or_default()
        );
        let program = Program::create_and_build_from_source(&context, SOURCE, &opts)
            .map_err(|e| format!("OpenCL kernel build failed on {}:\n{e}", info.name))?;
        let kernel = Kernel::create(&program, "kangaroo").map_err(cl_err("kernel"))?;
        let dist = Kernel::create(&program, "kangaroo_dist").map_err(cl_err("kernel"))?;
        let dist_max = dist.get_work_group_size(info.id).unwrap_or(64).max(1);
        let mut dist_local = 256usize;
        while dist_local > dist_max {
            dist_local /= 2;
        }
        let setter = Kernel::create(&program, "kangaroo_set").map_err(cl_err("kernel"))?;
        let kernel_max = kernel.get_work_group_size(info.id).unwrap_or(64).max(1);
        let local = 64usize
            .min(kernel_max)
            .min(device.max_work_group_size().unwrap_or(64).max(1));
        // Apple M2 Pro: 32 Mstep/s with 32 per compute unit, 235 with 256
        // (and 226 with 512).
        let per_cu = if info.small_workload() {
            32
        } else if info.is_apple() {
            crate::kangaroo_engine::items_per_unit(256)
        } else {
            crate::kangaroo_engine::items_per_unit(512)
        };
        let items = (info.compute_units as usize * per_cu).max(local);
        Ok(OclKangaroo {
            context,
            queue,
            kernel,
            dist,
            dist_local,
            setter,
            local,
            items,
            bufs: None,
        })
    }
}

impl crate::kangaroo_engine::GpuKangarooOps for OclKangaroo {
    fn local_size(&self) -> usize {
        self.local
    }

    fn suggested_items(&self) -> usize {
        self.items
    }

    fn upload(&mut self, n: usize, state: &[Vec<u32>], jt: &[u32]) -> Result<(), String> {
        let ctx = &self.context;
        let q = &self.queue;
        let make = |data: &[u32], flags| -> Result<Buffer<cl_uint>, String> {
            let mut b = unsafe {
                Buffer::<cl_uint>::create(ctx, flags, data.len().max(1), ptr::null_mut())
            }
            .map_err(cl_err("buffer"))?;
            unsafe { q.enqueue_write_buffer(&mut b, CL_BLOCKING, 0, data, &[]) }
                .map_err(cl_err("write"))?;
            Ok(b)
        };
        let out_words = crate::kangaroo_engine::OUT_MAX * crate::kangaroo_engine::REC_WORDS;
        let dpx_words = crate::kangaroo_engine::OUT_MAX * crate::kangaroo_engine::DPX_WORDS;
        let jl_words = crate::kangaroo_engine::jl_words(n);
        let empty = |words: usize| -> Result<Buffer<cl_uint>, String> {
            unsafe { Buffer::<cl_uint>::create(ctx, CL_MEM_READ_WRITE, words, ptr::null_mut()) }
                .map_err(cl_err("buffer"))
        };
        self.bufs = Some(KBufs {
            state: state
                .iter()
                .map(|s| make(s, CL_MEM_READ_WRITE))
                .collect::<Result<_, _>>()?,
            jt: make(jt, CL_MEM_READ_ONLY)?,
            count: make(&[0u32], CL_MEM_READ_WRITE)?,
            out: unsafe {
                Buffer::<cl_uint>::create(ctx, CL_MEM_READ_WRITE, out_words, ptr::null_mut())
            }
            .map_err(cl_err("buffer"))?,
            jl: empty(jl_words)?,
            dpx_count: make(&[0u32], CL_MEM_READ_WRITE)?,
            dpx: empty(dpx_words)?,
            recs: None,
        });
        Ok(())
    }

    fn launch(&mut self, a: &crate::kangaroo_engine::LaunchArgs) -> Result<(), String> {
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let items = a.n as usize / crate::kangaroo_engine::KGROUP;
        let st = &b.state;
        unsafe {
            ExecuteKernel::new(&self.kernel)
                .set_arg(&st[0])
                .set_arg(&st[1])
                .set_arg(&st[5])
                .set_arg(&b.jt)
                .set_arg(&a.jmask)
                .set_arg(&a.dp_bits)
                .set_arg(&a.audit_bits)
                .set_arg(&a.check_bits)
                .set_arg(&a.n)
                .set_arg(&a.steps)
                .set_arg(&b.jl)
                .set_arg(&b.dpx_count)
                .set_arg(&b.dpx)
                .set_arg(&a.out_max)
                .set_global_work_size(items)
                .set_local_work_size(crate::kangaroo_engine::launch_local(items, self.local))
                .enqueue_nd_range(&self.queue)
                .map_err(cl_err("launch"))?;
            // 256 work items share the distance table copied to local memory.
            let local = 256usize.min(self.dist_local);
            let jcount = a.jmask + 1;
            ExecuteKernel::new(&self.dist)
                .set_arg(&st[2])
                .set_arg(&st[3])
                .set_arg(&st[4])
                .set_arg(&st[5])
                .set_arg(&b.jt)
                .set_arg(&b.jl)
                .set_arg(&jcount)
                .set_arg(&a.n)
                .set_arg(&a.steps)
                .set_arg(&a.limit_bits)
                .set_arg(&a.jump_bits)
                .set_arg(&a.quiet_limit)
                .set_arg(&b.count)
                .set_arg(&b.out)
                .set_arg(&a.out_max)
                .set_global_work_size((a.n as usize).div_ceil(local) * local)
                .set_local_work_size(local)
                .enqueue_nd_range(&self.queue)
                .map_err(cl_err("launch"))?;
        }
        self.queue.finish().map_err(cl_err("finish"))
    }

    fn take_records(&mut self, out_max: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        let q = &self.queue;
        let b = self.bufs.as_mut().ok_or("buffers not prepared")?;
        let take = |count: &mut Buffer<cl_uint>,
                    data: &Buffer<cl_uint>,
                    words: usize|
         -> Result<Vec<u32>, String> {
            let mut c = [0u32];
            unsafe { q.enqueue_read_buffer(count, CL_BLOCKING, 0, &mut c, &[]) }
                .map_err(cl_err("read"))?;
            if c[0] == 0 {
                return Ok(Vec::new());
            }
            let mut v = vec![0u32; (c[0] as usize).min(out_max) * words];
            unsafe { q.enqueue_read_buffer(data, CL_BLOCKING, 0, &mut v, &[]) }
                .map_err(cl_err("read"))?;
            unsafe { q.enqueue_write_buffer(count, CL_BLOCKING, 0, &[0u32], &[]) }
                .map_err(cl_err("write"))?;
            Ok(v)
        };
        let recs = take(&mut b.count, &b.out, crate::kangaroo_engine::REC_WORDS)?;
        let dpx = take(&mut b.dpx_count, &b.dpx, crate::kangaroo_engine::DPX_WORDS)?;
        Ok((recs, dpx))
    }

    fn write_kangaroos(&mut self, n: usize, recs: &[u32]) -> Result<(), String> {
        let count = recs.len() / crate::kangaroo_engine::KSET_WORDS;
        if count == 0 {
            return Ok(());
        }
        let ctx = &self.context;
        let q = &self.queue;
        let b = self.bufs.as_mut().ok_or("buffers not prepared")?;
        if b.recs.as_ref().is_none_or(|(_, cap)| *cap < recs.len()) {
            let cap = recs.len().next_power_of_two();
            let buf =
                unsafe { Buffer::<cl_uint>::create(ctx, CL_MEM_READ_ONLY, cap, ptr::null_mut()) }
                    .map_err(cl_err("buffer"))?;
            b.recs = Some((buf, cap));
        }
        let (rb, _) = b.recs.as_mut().unwrap();
        unsafe { q.enqueue_write_buffer(rb, CL_BLOCKING, 0, recs, &[]) }
            .map_err(cl_err("write"))?;
        let (count_u, n_u) = (count as u32, n as u32);
        let local = 64usize;
        unsafe {
            let mut k = ExecuteKernel::new(&self.setter);
            for s in &b.state {
                k.set_arg(s);
            }
            k.set_arg(&*rb)
                .set_arg(&count_u)
                .set_arg(&n_u)
                .set_global_work_size(count.div_ceil(local) * local)
                .set_local_work_size(local)
                .enqueue_nd_range(q)
                .map_err(cl_err("launch"))?;
        }
        q.finish().map_err(cl_err("finish"))
    }

    fn read_array(&mut self, n: usize, i: usize) -> Result<Vec<u32>, String> {
        let q = &self.queue;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let buf = b.state.get(i).ok_or("no such state array")?;
        let mut v = vec![0u32; crate::kangaroo_engine::STATE_WORDS[i] * n];
        unsafe { q.enqueue_read_buffer(buf, CL_BLOCKING, 0, &mut v, &[]) }
            .map_err(cl_err("read"))?;
        Ok(v)
    }
}
