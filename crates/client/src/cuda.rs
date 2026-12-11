//! CUDA backend (NVIDIA).
//!
//! Uses the CUDA *driver* API, loaded at run time from the NVIDIA driver
//! (nvcuda.dll / libcuda.so.1), so users need no CUDA toolkit. The kernel is
//! the same source as the OpenCL one, compiled at build time into a fat
//! binary (see build.rs) and embedded here.

use crate::engine::{ScanResult, Searcher};
use crate::gpu::{self, GpuOps, OUT_MAX};
use btcpuzzle_core::scan::{Hit, KeyRange, Targets};
use std::ffi::{c_char, c_int, c_uint, c_void, CStr};
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::sync::{Mutex, OnceLock};

#[cfg(has_cuda)]
static FATBIN: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/kernels.fatbin"));
#[cfg(not(has_cuda))]
static FATBIN: &[u8] = &[];

/// Whether this binary contains the CUDA kernel.
pub fn built_in() -> bool {
    !FATBIN.is_empty()
}

type CuResult = c_int;
type CuDevice = c_int;
type CuContext = *mut c_void;
type CuModule = *mut c_void;
type CuFunction = *mut c_void;
type CuDevicePtr = u64;
type CuStream = *mut c_void;

const ATTR_CLOCK_RATE: c_int = 13;
const ATTR_MULTIPROCESSOR_COUNT: c_int = 16;
const ATTR_INTEGRATED: c_int = 18;
const ATTR_CC_MAJOR: c_int = 75;
const ATTR_CC_MINOR: c_int = 76;
const ATTR_PCI_BUS_ID: c_int = 33;
const ATTR_PCI_DEVICE_ID: c_int = 34;
const ATTR_PCI_DOMAIN_ID: c_int = 50;
const ATTR_MAX_PERSISTING_L2: c_int = 108;
const ATTR_MAX_ACCESS_WINDOW: c_int = 109;
const FUNC_MAX_THREADS_PER_BLOCK: c_int = 0;
const FUNC_MAX_DYNAMIC_SHARED: c_int = 8;
/// `kangaroo_turbo`: kangaroo sets and inverter warps per block (its
/// TB_SETS), walking threads (TB_W), threads and dynamic shared memory
/// (TB_SMEM).
const TB_SETS: usize = 2;
const TB_W: usize = 512 - 32 * TB_SETS;
const TB_THREADS: usize = 512;
const TB_SMEM: usize = TB_SETS * TB_W * 32 * 2 + 512 * 4 * 16;
const LIMIT_PERSISTING_L2: c_int = 0x06;
const STREAM_ATTR_ACCESS_POLICY_WINDOW: c_int = 1;
const ACCESS_PERSISTING: u32 = 2;
const ACCESS_STREAMING: u32 = 1;

/// The driver API functions we use.
struct Driver {
    _lib: libloading::Library,
    init: unsafe extern "system" fn(c_uint) -> CuResult,
    device_get_count: unsafe extern "system" fn(*mut c_int) -> CuResult,
    device_get: unsafe extern "system" fn(*mut CuDevice, c_int) -> CuResult,
    device_get_name: unsafe extern "system" fn(*mut c_char, c_int, CuDevice) -> CuResult,
    device_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CuDevice) -> CuResult,
    device_total_mem: unsafe extern "system" fn(*mut usize, CuDevice) -> CuResult,
    primary_ctx_retain: unsafe extern "system" fn(*mut CuContext, CuDevice) -> CuResult,
    ctx_set_current: unsafe extern "system" fn(CuContext) -> CuResult,
    ctx_synchronize: unsafe extern "system" fn() -> CuResult,
    module_load_data: unsafe extern "system" fn(*mut CuModule, *const c_void) -> CuResult,
    module_get_function:
        unsafe extern "system" fn(*mut CuFunction, CuModule, *const c_char) -> CuResult,
    module_get_global: unsafe extern "system" fn(
        *mut CuDevicePtr,
        *mut usize,
        CuModule,
        *const c_char,
    ) -> CuResult,
    func_get_attribute: unsafe extern "system" fn(*mut c_int, c_int, CuFunction) -> CuResult,
    func_set_attribute: unsafe extern "system" fn(CuFunction, c_int, c_int) -> CuResult,
    mem_alloc: unsafe extern "system" fn(*mut CuDevicePtr, usize) -> CuResult,
    mem_free: unsafe extern "system" fn(CuDevicePtr) -> CuResult,
    memcpy_htod: unsafe extern "system" fn(CuDevicePtr, *const c_void, usize) -> CuResult,
    memcpy_dtoh: unsafe extern "system" fn(*mut c_void, CuDevicePtr, usize) -> CuResult,
    #[allow(clippy::type_complexity)]
    launch_kernel: unsafe extern "system" fn(
        CuFunction,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        c_uint,
        *mut c_void,
        *mut *mut c_void,
        *mut *mut c_void,
    ) -> CuResult,
    get_error_string: unsafe extern "system" fn(CuResult, *mut *const c_char) -> CuResult,
    ctx_set_limit: unsafe extern "system" fn(c_int, usize) -> CuResult,
    stream_create: unsafe extern "system" fn(*mut CuStream, c_uint) -> CuResult,
    stream_destroy: unsafe extern "system" fn(CuStream) -> CuResult,
    /// The value is a CUstreamAttrValue union (64 bytes).
    stream_set_attribute: unsafe extern "system" fn(CuStream, c_int, *const u8) -> CuResult,
}

impl Driver {
    fn load() -> Result<Driver, String> {
        let name = if cfg!(windows) {
            "nvcuda.dll"
        } else {
            "libcuda.so.1"
        };
        unsafe {
            let lib = libloading::Library::new(name).map_err(|e| {
                format!("cannot load {name}: {}", btcpuzzle_core::errtext::chain(&e))
            })?;
            macro_rules! sym {
                ($n:literal) => {
                    *lib.get(concat!($n, "\0").as_bytes())
                        .map_err(|e| format!("{}: {}", $n, btcpuzzle_core::errtext::chain(&e)))?
                };
            }
            let d = Driver {
                init: sym!("cuInit"),
                device_get_count: sym!("cuDeviceGetCount"),
                device_get: sym!("cuDeviceGet"),
                device_get_name: sym!("cuDeviceGetName"),
                device_get_attribute: sym!("cuDeviceGetAttribute"),
                device_total_mem: sym!("cuDeviceTotalMem_v2"),
                primary_ctx_retain: sym!("cuDevicePrimaryCtxRetain"),
                ctx_set_current: sym!("cuCtxSetCurrent"),
                ctx_synchronize: sym!("cuCtxSynchronize"),
                module_load_data: sym!("cuModuleLoadData"),
                module_get_function: sym!("cuModuleGetFunction"),
                module_get_global: sym!("cuModuleGetGlobal_v2"),
                func_get_attribute: sym!("cuFuncGetAttribute"),
                func_set_attribute: sym!("cuFuncSetAttribute"),
                mem_alloc: sym!("cuMemAlloc_v2"),
                mem_free: sym!("cuMemFree_v2"),
                memcpy_htod: sym!("cuMemcpyHtoD_v2"),
                memcpy_dtoh: sym!("cuMemcpyDtoH_v2"),
                launch_kernel: sym!("cuLaunchKernel"),
                get_error_string: sym!("cuGetErrorString"),
                ctx_set_limit: sym!("cuCtxSetLimit"),
                stream_create: sym!("cuStreamCreate"),
                stream_destroy: sym!("cuStreamDestroy_v2"),
                stream_set_attribute: sym!("cuStreamSetAttribute"),
                _lib: lib,
            };
            d.check((d.init)(0), "cuInit")?;
            Ok(d)
        }
    }

    fn check(&self, r: CuResult, what: &str) -> Result<(), String> {
        if r == 0 {
            return Ok(());
        }
        let mut msg: *const c_char = std::ptr::null();
        unsafe { (self.get_error_string)(r, &mut msg) };
        let text = if msg.is_null() {
            format!("error {r}")
        } else {
            unsafe { CStr::from_ptr(msg) }
                .to_string_lossy()
                .into_owned()
        };
        Err(format!("CUDA {what}: {text}"))
    }
}

fn driver() -> Result<&'static Driver, String> {
    static D: OnceLock<Result<Driver, String>> = OnceLock::new();
    D.get_or_init(Driver::load).as_ref().map_err(|e| e.clone())
}

#[derive(Clone, Debug)]
pub struct DeviceInfo {
    pub ordinal: c_int,
    pub name: String,
    pub multiprocessors: u32,
    pub clock_mhz: u32,
    pub memory_mb: u64,
    pub compute_capability: (u32, u32),
    pub integrated: bool,
    /// PCI domain, bus and device number (to find the same card in OpenCL).
    pub pci: (u32, u32, u32),
}

/// All CUDA devices in CUDA order. Empty if this build has no CUDA kernel or
/// the NVIDIA driver is missing.
pub fn list_devices() -> Vec<DeviceInfo> {
    if !built_in() {
        return Vec::new();
    }
    let Ok(d) = driver() else { return Vec::new() };
    let mut n = 0;
    if unsafe { (d.device_get_count)(&mut n) } != 0 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..n {
        let mut dev = 0;
        if unsafe { (d.device_get)(&mut dev, i) } != 0 {
            continue;
        }
        let mut name = [0 as c_char; 256];
        unsafe { (d.device_get_name)(name.as_mut_ptr(), 256, dev) };
        let attr = |a| {
            let mut v = 0;
            unsafe { (d.device_get_attribute)(&mut v, a, dev) };
            v.max(0) as u32
        };
        let mut mem = 0usize;
        unsafe { (d.device_total_mem)(&mut mem, dev) };
        out.push(DeviceInfo {
            ordinal: dev,
            name: unsafe { CStr::from_ptr(name.as_ptr()) }
                .to_string_lossy()
                .trim()
                .to_string(),
            multiprocessors: attr(ATTR_MULTIPROCESSOR_COUNT),
            clock_mhz: attr(ATTR_CLOCK_RATE) / 1000,
            memory_mb: (mem / (1024 * 1024)) as u64,
            compute_capability: (attr(ATTR_CC_MAJOR), attr(ATTR_CC_MINOR)),
            integrated: attr(ATTR_INTEGRATED) != 0,
            pci: (
                attr(ATTR_PCI_DOMAIN_ID),
                attr(ATTR_PCI_BUS_ID),
                attr(ATTR_PCI_DEVICE_ID),
            ),
        });
    }
    out
}

/// A device buffer, freed on drop.
struct DevBuf {
    ptr: CuDevicePtr,
}

impl DevBuf {
    fn new(bytes: usize) -> Result<DevBuf, String> {
        let d = driver()?;
        let mut ptr = 0;
        d.check(
            unsafe { (d.mem_alloc)(&mut ptr, bytes.max(4)) },
            "allocation",
        )?;
        Ok(DevBuf { ptr })
    }

    fn upload<T: Copy>(data: &[T]) -> Result<DevBuf, String> {
        let b = DevBuf::new(std::mem::size_of_val(data))?;
        b.write(data)?;
        Ok(b)
    }

    fn write<T: Copy>(&self, data: &[T]) -> Result<(), String> {
        let d = driver()?;
        let bytes = std::mem::size_of_val(data);
        d.check(
            unsafe { (d.memcpy_htod)(self.ptr, data.as_ptr() as *const c_void, bytes) },
            "copy to device",
        )
    }

    fn read<T: Copy>(&self, out: &mut [T]) -> Result<(), String> {
        let d = driver()?;
        let bytes = std::mem::size_of_val(out);
        d.check(
            unsafe { (d.memcpy_dtoh)(out.as_mut_ptr() as *mut c_void, self.ptr, bytes) },
            "copy from device",
        )
    }
}

impl Drop for DevBuf {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe { (d.mem_free)(self.ptr) };
        }
    }
}

struct ScanBuffers {
    cx: DevBuf,
    cy: DevBuf,
    targets: DevBuf,
    count: DevBuf,
    out: DevBuf,
}

struct State {
    ctx: CuContext,
    func: CuFunction,
    /// The kernel's __constant__ target table (address, size in bytes).
    tgt: (CuDevicePtr, usize),
    gx: DevBuf,
    gy: DevBuf,
    g2: DevBuf,
    work_items: usize,
    block: usize,
    steps: u32,
    bufs: Option<ScanBuffers>,
}

// The context and function handles may be used from any thread once the
// context is made current there (every entry point does that).
unsafe impl Send for State {}

impl State {
    fn bind(&self) -> Result<&'static Driver, String> {
        let d = driver()?;
        d.check(unsafe { (d.ctx_set_current)(self.ctx) }, "set context")?;
        Ok(d)
    }
}

/// Launches `func` on `blocks` x `block` threads; `args` are pointers to the
/// kernel arguments in order.
fn launch_fn(
    d: &Driver,
    func: CuFunction,
    blocks: usize,
    block: usize,
    args: &mut [*mut c_void],
) -> Result<(), String> {
    d.check(
        unsafe {
            (d.launch_kernel)(
                func,
                blocks as c_uint,
                1,
                1,
                block as c_uint,
                1,
                1,
                0,
                std::ptr::null_mut(),
                args.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        },
        "launch",
    )
}

/// A kernel argument pointer.
fn arg<T>(v: &mut T) -> *mut c_void {
    v as *mut T as *mut c_void
}

pub struct CudaSearcher {
    info: DeviceInfo,
    state: Mutex<State>,
}

impl CudaSearcher {
    pub fn new(info: &DeviceInfo) -> Result<CudaSearcher, String> {
        if !built_in() {
            return Err("this build has no CUDA kernel".into());
        }
        let d = driver()?;
        let mut ctx: CuContext = std::ptr::null_mut();
        d.check(
            unsafe { (d.primary_ctx_retain)(&mut ctx, info.ordinal) },
            "context",
        )?;
        d.check(unsafe { (d.ctx_set_current)(ctx) }, "set context")?;
        let mut module: CuModule = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_load_data)(&mut module, FATBIN.as_ptr() as *const c_void) },
            "load kernel (is the NVIDIA driver up to date?)",
        )?;
        let mut func: CuFunction = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_get_function)(&mut func, module, c"scan".as_ptr()) },
            "kernel",
        )?;
        let mut max_threads = 0;
        unsafe { (d.func_get_attribute)(&mut max_threads, FUNC_MAX_THREADS_PER_BLOCK, func) };
        // 128 threads per block measured best on an RTX 3090 (vs 256).
        let block = 128usize.min(max_threads.max(32) as usize);

        let (gxw, gyw, g2w) = gpu::table_words();
        // The kernel reads the table from __constant__ memory (broadcast reads).
        for (name, data) in [(c"GX_C", &gxw), (c"GY_C", &gyw), (c"G2_C", &g2w)] {
            let mut ptr: CuDevicePtr = 0;
            let mut size = 0usize;
            d.check(
                unsafe { (d.module_get_global)(&mut ptr, &mut size, module, name.as_ptr()) },
                "constant table",
            )?;
            if size != data.len() * 4 {
                return Err(format!("constant table size mismatch ({size} bytes)"));
            }
            d.check(
                unsafe { (d.memcpy_htod)(ptr, data.as_ptr() as *const c_void, size) },
                "constant table upload",
            )?;
        }
        let gx = DevBuf::upload(&gxw)?;
        let gy = DevBuf::upload(&gyw)?;
        let g2 = DevBuf::upload(&g2w)?;
        // BTCPUZZLE_CUDA_PER_SM: tuning experiments only.
        let per_sm: usize = std::env::var("BTCPUZZLE_CUDA_PER_SM")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1024);
        let work_items =
            (info.multiprocessors.max(1) as usize * per_sm).clamp(block, 1 << 22) / block * block;
        let mut tgt: (CuDevicePtr, usize) = (0, 0);
        d.check(
            unsafe { (d.module_get_global)(&mut tgt.0, &mut tgt.1, module, c"TGT_C".as_ptr()) },
            "target table",
        )?;
        let state = State {
            ctx,
            func,
            tgt,
            gx,
            gy,
            g2,
            work_items,
            block,
            steps: 1,
            bufs: None,
        };
        Ok(CudaSearcher {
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
        let d = self.bind()?;
        if targets.len() * 4 > self.tgt.1 {
            return Err(format!(
                "too many addresses to search at once ({}, at most {})",
                targets.len() / 5,
                self.tgt.1 / 20
            ));
        }
        d.check(
            unsafe {
                (d.memcpy_htod)(
                    self.tgt.0,
                    targets.as_ptr() as *const c_void,
                    targets.len() * 4,
                )
            },
            "target upload",
        )?;
        self.bufs = Some(ScanBuffers {
            cx: DevBuf::upload(cx)?,
            cy: DevBuf::upload(cy)?,
            targets: DevBuf::upload(targets)?,
            count: DevBuf::upload(&[0u32])?,
            out: DevBuf::new(OUT_MAX * 8)?,
        });
        Ok(())
    }

    fn launch(&mut self, ntargets: u32, slice: u64, step0: u64, steps: u32) -> Result<(), String> {
        let d = self.bind()?;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let (mut a_cx, mut a_cy, mut a_gx, mut a_gy, mut a_g2) =
            (b.cx.ptr, b.cy.ptr, self.gx.ptr, self.gy.ptr, self.g2.ptr);
        let (mut a_tg, mut a_nt) = (b.targets.ptr, ntargets);
        let (mut a_slice, mut a_step0, mut a_steps) = (slice, step0, steps);
        let (mut a_count, mut a_out, mut a_max) = (b.count.ptr, b.out.ptr, OUT_MAX as u32);
        let mut args: [*mut c_void; 13] = [
            &mut a_cx as *mut _ as *mut c_void,
            &mut a_cy as *mut _ as *mut c_void,
            &mut a_gx as *mut _ as *mut c_void,
            &mut a_gy as *mut _ as *mut c_void,
            &mut a_g2 as *mut _ as *mut c_void,
            &mut a_tg as *mut _ as *mut c_void,
            &mut a_nt as *mut _ as *mut c_void,
            &mut a_slice as *mut _ as *mut c_void,
            &mut a_step0 as *mut _ as *mut c_void,
            &mut a_steps as *mut _ as *mut c_void,
            &mut a_count as *mut _ as *mut c_void,
            &mut a_out as *mut _ as *mut c_void,
            &mut a_max as *mut _ as *mut c_void,
        ];
        let block = self.block;
        let blocks = (self.work_items / block) as c_uint;
        d.check(
            unsafe {
                (d.launch_kernel)(
                    self.func,
                    blocks,
                    1,
                    1,
                    block as c_uint,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "launch",
        )?;
        d.check(unsafe { (d.ctx_synchronize)() }, "kernel execution")
    }

    fn take_hits(&mut self) -> Result<Vec<u64>, String> {
        self.bind()?;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let mut c = [0u32];
        b.count.read(&mut c)?;
        if c[0] == 0 {
            return Ok(Vec::new());
        }
        let mut offs = vec![0u64; OUT_MAX];
        b.out.read(&mut offs)?;
        b.count.write(&[0u32])?;
        offs.truncate((c[0] as usize).min(OUT_MAX));
        Ok(offs)
    }

    fn steps_hint(&mut self) -> &mut u32 {
        &mut self.steps
    }
}

impl Searcher for CudaSearcher {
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
        if st.bind().is_ok() {
            st.bufs = None;
        }
        r
    }
}

// ------------------------------------------------------------- kangaroo

/// The kangaroo kernel on a CUDA device.
pub struct CudaKangaroo {
    ctx: CuContext,
    /// Kernel A (`kangaroo`): the point walk and its jump records.
    func: CuFunction,
    /// Kernel B (`kangaroo_dist`): distances, cycle rules and events.
    dist: CuFunction,
    /// `kangaroo_set`: writes re-seeded kangaroos.
    setter: CuFunction,
    /// `kangaroo_turbo` (kernel A with the inversions on two inverter warps
    /// of each block), used in place of `func` when the work items fill its
    /// blocks.
    turbo: Option<CuFunction>,
    block: usize,
    items: usize,
    /// Kangaroos per work item of `func`.
    kgroup: usize,
    /// Bytes of persisting L2 cache for the hot state (0: not used).
    persist: usize,
    /// Largest access-policy window of the device.
    max_window: usize,
    bufs: Option<KBufs>,
}

/// Bytes of kernel A's state per kangaroo that it reads and writes every
/// step: x and y (8 words each) and the flags (2 words).
const HOT_BYTES: usize = 72;

/// Kangaroo layout for a CUDA device: (small groups, threads per SM, block
/// size, persisting L2 bytes). GPUs with a large persisting L2 cache (RTX 40
/// and 50: 49 and 60 MB) run small groups with a herd whose hot state about
/// fills it; there the walk is limited by memory, not by the arithmetic.
/// 512 threads per SM in blocks of 512 (the most that run at once with 128
/// registers) and 12 kangaroos per thread were measured best for
/// `kangaroo_small` (RTX 4090 6.8-7.5, RTX 5090 9.7 Gstep/s, against 3.8 and
/// 5.9 with the large layout); `CudaKangaroo::new` then runs
/// `kangaroo_turbo` with this block size (7.5 and 10.1). The others (RTX
/// 30: 4 MB) keep large groups, measured best there.
/// BTCPUZZLE_KANG_GROUP=small|large, BTCPUZZLE_KANG_PER_SM,
/// BTCPUZZLE_KANG_BLOCK and BTCPUZZLE_KANG_L2=0 override the choice.
fn kangaroo_layout(sms: usize, persist_max: usize) -> (bool, usize, usize, usize) {
    let env = |k: &str| std::env::var(k).ok();
    let small = match env("BTCPUZZLE_KANG_GROUP").as_deref() {
        Some("small") => true,
        Some("large") => false,
        _ => persist_max >= 16 << 20,
    };
    let block: usize = env("BTCPUZZLE_KANG_BLOCK")
        .and_then(|v| v.parse().ok())
        .unwrap_or(512)
        .max(32);
    let per_sm = env("BTCPUZZLE_KANG_PER_SM")
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| {
            if !small {
                return 512;
            }
            // Fill the persisting L2 (plus 10%, the rest of the L2 helps),
            // with at most 512 threads per SM (128 registers each).
            let kangaroos = persist_max * 11 / 10 / HOT_BYTES;
            let threads = kangaroos / (sms.max(1) * crate::kangaroo_engine::KGROUP_SMALL);
            (((threads + block / 2) / block) * block).clamp(block, 512.max(block))
        });
    let l2 = env("BTCPUZZLE_KANG_L2").as_deref() != Some("0");
    let persist = if small && l2 { persist_max } else { 0 };
    (small, per_sm, block, persist)
}

struct KBufs {
    /// One allocation for the state arrays, kx, ky and kf first (the part
    /// kept in the persisting L2 cache).
    _arena: DevBuf,
    /// The state arrays in it (kangaroo_engine::STATE_WORDS order).
    state: Vec<CuDevicePtr>,
    /// The stream of kernel A (it carries the L2 access-policy window).
    stream: CuStream,
    jt: DevBuf,
    count: DevBuf,
    out: DevBuf,
    /// Jump records of kernel A (16 bits per kangaroo and step).
    jl: DevBuf,
    /// DP x records of kernel A and their count.
    dpx_count: DevBuf,
    dpx: DevBuf,
    /// Re-seed records for `kangaroo_set` (grown as needed; capacity in words).
    recs: Option<(DevBuf, usize)>,
}

impl Drop for KBufs {
    fn drop(&mut self) {
        if let Ok(d) = driver() {
            unsafe { (d.stream_destroy)(self.stream) };
        }
    }
}

// See State: the context is made current at every entry point.
unsafe impl Send for CudaKangaroo {}

impl CudaKangaroo {
    pub fn new(info: &DeviceInfo) -> Result<CudaKangaroo, String> {
        if !built_in() {
            return Err("this build has no CUDA kernel".into());
        }
        let d = driver()?;
        let mut ctx: CuContext = std::ptr::null_mut();
        d.check(
            unsafe { (d.primary_ctx_retain)(&mut ctx, info.ordinal) },
            "context",
        )?;
        d.check(unsafe { (d.ctx_set_current)(ctx) }, "set context")?;
        let mut module: CuModule = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_load_data)(&mut module, FATBIN.as_ptr() as *const c_void) },
            "load kernel (is the NVIDIA driver up to date?)",
        )?;
        let attr = |a: c_int| -> usize {
            let mut v = 0;
            unsafe { (d.device_get_attribute)(&mut v, a, info.ordinal) };
            v.max(0) as usize
        };
        let (persist_max, max_window) =
            (attr(ATTR_MAX_PERSISTING_L2), attr(ATTR_MAX_ACCESS_WINDOW));
        let (small, per_sm, want_block, persist) =
            kangaroo_layout(info.multiprocessors.max(1) as usize, persist_max);
        let name = if small {
            c"kangaroo_small"
        } else {
            c"kangaroo"
        };
        let mut func: CuFunction = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_get_function)(&mut func, module, name.as_ptr()) },
            "kernel",
        )?;
        let mut dist: CuFunction = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_get_function)(&mut dist, module, c"kangaroo_dist".as_ptr()) },
            "kernel",
        )?;
        let mut setter: CuFunction = std::ptr::null_mut();
        d.check(
            unsafe { (d.module_get_function)(&mut setter, module, c"kangaroo_set".as_ptr()) },
            "kernel",
        )?;
        let mut max_threads = 0;
        unsafe { (d.func_get_attribute)(&mut max_threads, FUNC_MAX_THREADS_PER_BLOCK, func) };
        // Large groups: 512 threads per block share one copy of the jump
        // table in shared memory (RTX 3090: 3.08 Gstep/s, 256 threads 3.00).
        let mut block = want_block.min(max_threads.max(32) as usize);
        let mut per_sm = per_sm;
        // Small groups run `kangaroo_turbo`, one block of TB_W walking
        // threads per SM, unless the layout is set by hand or
        // BTCPUZZLE_KANG_TURBO=0.
        let env_set = |k: &str| std::env::var_os(k).is_some();
        let mut turbo = None;
        if small
            && std::env::var("BTCPUZZLE_KANG_TURBO").as_deref() != Ok("0")
            && !env_set("BTCPUZZLE_KANG_BLOCK")
            && !env_set("BTCPUZZLE_KANG_PER_SM")
        {
            let mut f: CuFunction = std::ptr::null_mut();
            let ok = unsafe { (d.module_get_function)(&mut f, module, c"kangaroo_turbo".as_ptr()) }
                == 0
                && unsafe { (d.func_set_attribute)(f, FUNC_MAX_DYNAMIC_SHARED, TB_SMEM as c_int) }
                    == 0;
            if ok {
                turbo = Some(f);
                block = TB_W;
                per_sm = TB_W;
            }
        }
        let items = (info.multiprocessors.max(1) as usize * per_sm).max(block);
        Ok(CudaKangaroo {
            ctx,
            func,
            dist,
            setter,
            turbo,
            block,
            items,
            kgroup: if small {
                crate::kangaroo_engine::KGROUP_SMALL
            } else {
                crate::kangaroo_engine::KGROUP
            },
            persist,
            max_window,
            bufs: None,
        })
    }

    fn bind(&self) -> Result<&'static Driver, String> {
        let d = driver()?;
        d.check(unsafe { (d.ctx_set_current)(self.ctx) }, "set context")?;
        Ok(d)
    }
}

impl crate::kangaroo_engine::GpuKangarooOps for CudaKangaroo {
    fn local_size(&self) -> usize {
        self.block
    }

    fn suggested_items(&self) -> usize {
        self.items
    }

    fn kgroup(&self) -> usize {
        self.kgroup
    }

    fn upload(&mut self, n: usize, state: &[Vec<u32>], jt: &[u32]) -> Result<(), String> {
        let d = self.bind()?;
        self.bufs = None;
        // kx, ky and kf first: the part kernel A reads and writes every step.
        const ORDER: [usize; 6] = [0, 1, 5, 2, 3, 4];
        let arena = DevBuf::new(state.iter().map(|s| s.len() * 4).sum())?;
        let mut ptrs = vec![0; state.len()];
        let mut off = 0;
        for &i in &ORDER {
            ptrs[i] = arena.ptr + off as u64;
            d.check(
                unsafe {
                    (d.memcpy_htod)(
                        ptrs[i],
                        state[i].as_ptr() as *const c_void,
                        state[i].len() * 4,
                    )
                },
                "copy to device",
            )?;
            off += state[i].len() * 4;
        }
        let mut stream: CuStream = std::ptr::null_mut();
        d.check(unsafe { (d.stream_create)(&mut stream, 0) }, "stream")?;
        if self.persist > 0 {
            let hot = (state[0].len() + state[1].len() + state[5].len()) * 4;
            let window = hot.min(self.max_window);
            // Keep the hot state in L2; if it is larger than the persisting
            // part, a matching share of it is kept.
            let set = || -> Result<(), String> {
                d.check(
                    unsafe { (d.ctx_set_limit)(LIMIT_PERSISTING_L2, self.persist) },
                    "persisting L2 limit",
                )?;
                let ratio = (self.persist as f32 / window.max(1) as f32).min(1.0);
                let mut v = [0u8; 64];
                v[0..8].copy_from_slice(&arena.ptr.to_le_bytes());
                v[8..16].copy_from_slice(&(window as u64).to_le_bytes());
                v[16..20].copy_from_slice(&ratio.to_le_bytes());
                v[20..24].copy_from_slice(&ACCESS_PERSISTING.to_le_bytes());
                v[24..28].copy_from_slice(&ACCESS_STREAMING.to_le_bytes());
                d.check(
                    unsafe {
                        (d.stream_set_attribute)(
                            stream,
                            STREAM_ATTR_ACCESS_POLICY_WINDOW,
                            v.as_ptr(),
                        )
                    },
                    "L2 access window",
                )
            };
            // Only a speed-up: the walk works the same without it.
            if let Err(e) = set() {
                crate::log::warn(&format!("Kangaroo state not kept in L2 cache: {e}"));
            }
        }
        self.bufs = Some(KBufs {
            _arena: arena,
            state: ptrs,
            stream,
            jt: DevBuf::upload(jt)?,
            count: DevBuf::upload(&[0u32])?,
            out: DevBuf::new(
                crate::kangaroo_engine::OUT_MAX * crate::kangaroo_engine::REC_WORDS * 4,
            )?,
            jl: DevBuf::new(crate::kangaroo_engine::jl_words(n) * 4)?,
            dpx_count: DevBuf::upload(&[0u32])?,
            dpx: DevBuf::new(
                crate::kangaroo_engine::OUT_MAX * crate::kangaroo_engine::DPX_WORDS * 4,
            )?,
            recs: None,
        });
        Ok(())
    }

    fn launch(&mut self, a: &crate::kangaroo_engine::LaunchArgs) -> Result<(), String> {
        let d = self.bind()?;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let st = &b.state;
        let (mut kx, mut ky, mut kd, mut ka, mut kc, mut kf) =
            (st[0], st[1], st[2], st[3], st[4], st[5]);
        let (mut jt, mut jl) = (b.jt.ptr, b.jl.ptr);
        let (mut dpx_count, mut dpx, mut count, mut out) =
            (b.dpx_count.ptr, b.dpx.ptr, b.count.ptr, b.out.ptr);
        let mut v = *a;
        let items = a.n as usize / self.kgroup;
        let (func, grid, block, smem) = match self.turbo {
            Some(f) if items.is_multiple_of(TB_W) => (f, items / TB_W, TB_THREADS, TB_SMEM),
            _ => {
                let block = crate::kangaroo_engine::launch_local(items, self.block);
                (self.func, items / block, block, 0)
            }
        };
        let mut a_args = [
            arg(&mut kx),
            arg(&mut ky),
            arg(&mut kf),
            arg(&mut jt),
            arg(&mut v.jmask),
            arg(&mut v.dp_bits),
            arg(&mut v.audit_bits),
            arg(&mut v.check_bits),
            arg(&mut v.n),
            arg(&mut v.steps),
            arg(&mut jl),
            arg(&mut dpx_count),
            arg(&mut dpx),
            arg(&mut v.out_max),
        ];
        // Kernel A on its stream (L2 window); kernel B on the default stream,
        // which waits for it.
        d.check(
            unsafe {
                (d.launch_kernel)(
                    func,
                    grid as c_uint,
                    1,
                    1,
                    block as c_uint,
                    1,
                    1,
                    smem as c_uint,
                    b.stream,
                    a_args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "launch",
        )?;
        let mut v2 = *a;
        let mut jcount = a.jmask + 1;
        let mut b_args = [
            arg(&mut kd),
            arg(&mut ka),
            arg(&mut kc),
            arg(&mut kf),
            arg(&mut jt),
            arg(&mut jl),
            arg(&mut jcount),
            arg(&mut v2.n),
            arg(&mut v2.steps),
            arg(&mut v2.limit_bits),
            arg(&mut v2.jump_bits),
            arg(&mut v2.quiet_limit),
            arg(&mut count),
            arg(&mut out),
            arg(&mut v2.out_max),
        ];
        let local = 256usize;
        launch_fn(
            d,
            self.dist,
            (a.n as usize).div_ceil(local),
            local,
            &mut b_args,
        )?;
        d.check(unsafe { (d.ctx_synchronize)() }, "kernel execution")
    }

    fn take_records(&mut self, out_max: usize) -> Result<(Vec<u32>, Vec<u32>), String> {
        self.bind()?;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let take = |count: &DevBuf, data: &DevBuf, words: usize| -> Result<Vec<u32>, String> {
            let mut c = [0u32];
            count.read(&mut c)?;
            if c[0] == 0 {
                return Ok(Vec::new());
            }
            let mut v = vec![0u32; (c[0] as usize).min(out_max) * words];
            data.read(&mut v)?;
            count.write(&[0u32])?;
            Ok(v)
        };
        let recs = take(&b.count, &b.out, crate::kangaroo_engine::REC_WORDS)?;
        let dpx = take(&b.dpx_count, &b.dpx, crate::kangaroo_engine::DPX_WORDS)?;
        Ok((recs, dpx))
    }

    fn write_kangaroos(&mut self, n: usize, recs: &[u32]) -> Result<(), String> {
        let count = recs.len() / crate::kangaroo_engine::KSET_WORDS;
        if count == 0 {
            return Ok(());
        }
        let d = self.bind()?;
        let b = self.bufs.as_mut().ok_or("buffers not prepared")?;
        if b.recs.as_ref().is_none_or(|(_, cap)| *cap < recs.len()) {
            let cap = recs.len().next_power_of_two();
            b.recs = Some((DevBuf::new(cap * 4)?, cap));
        }
        let (rb, _) = b.recs.as_ref().unwrap();
        rb.write(recs)?;
        let mut ptrs: Vec<CuDevicePtr> = b.state.clone();
        let mut p_recs = rb.ptr;
        let (mut a_count, mut a_n) = (count as u32, n as u32);
        let mut args: Vec<*mut c_void> = Vec::with_capacity(9);
        for p in ptrs.iter_mut() {
            args.push(p as *mut _ as *mut c_void);
        }
        args.push(&mut p_recs as *mut _ as *mut c_void);
        args.push(&mut a_count as *mut _ as *mut c_void);
        args.push(&mut a_n as *mut _ as *mut c_void);
        let block = 64usize;
        let blocks = count.div_ceil(block) as c_uint;
        d.check(
            unsafe {
                (d.launch_kernel)(
                    self.setter,
                    blocks,
                    1,
                    1,
                    block as c_uint,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            "launch",
        )?;
        d.check(unsafe { (d.ctx_synchronize)() }, "kernel execution")
    }

    fn read_array(&mut self, n: usize, i: usize) -> Result<Vec<u32>, String> {
        self.bind()?;
        let b = self.bufs.as_ref().ok_or("buffers not prepared")?;
        let ptr = *b.state.get(i).ok_or("no such state array")?;
        let mut v = vec![0u32; crate::kangaroo_engine::STATE_WORDS[i] * n];
        let d = driver()?;
        d.check(
            unsafe { (d.memcpy_dtoh)(v.as_mut_ptr() as *mut c_void, ptr, v.len() * 4) },
            "copy from device",
        )?;
        Ok(v)
    }
}

#[cfg(test)]
mod tests {
    use super::kangaroo_layout;

    // The layouts measured best on the cards of the table in the README
    // (without BTCPUZZLE_KANG_* in the environment).
    #[test]
    fn kangaroo_layout_follows_the_persisting_l2_size() {
        if std::env::vars().any(|(k, _)| k.starts_with("BTCPUZZLE_KANG_")) {
            return;
        }
        // RTX 3090: 82 SMs, 4 MB persisting L2: large groups, no L2 window.
        assert_eq!(kangaroo_layout(82, 4 << 20), (false, 512, 512, 0));
        // RTX 4090: 128 SMs, 49 MB: 786k kangaroos (12 per thread).
        assert_eq!(kangaroo_layout(128, 49 << 20), (true, 512, 512, 49 << 20));
        // RTX 5090: 170 SMs, 60 MB: 1.04M kangaroos.
        assert_eq!(kangaroo_layout(170, 60 << 20), (true, 512, 512, 60 << 20));
    }
}
