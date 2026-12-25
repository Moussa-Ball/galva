//! CUDA runtime plumbing for Galva — ADR 0017.
//!
//! One crate, three jobs: find and own a device, own device memory, load and
//! launch PTX kernels. Everything is loaded dynamically (`libcuda.so.1`,
//! `libcublas.so.12`) so Galva binaries run unchanged on GPU-less machines —
//! every constructor here is a typed error, never a panic, and tests skip
//! cleanly when no device exists (AGENTS.md §6).
//!
//! The tensor engine is single-threaded (`Rc` throughout); CUDA context
//! affinity is therefore a non-issue by construction — every call happens on
//! the thread that owns the context. If the engine ever goes multi-threaded,
//! context management is revisited here, in one place.

// Index arithmetic is not a thing here, but pointer discipline is: keep lints strict.
#![forbid(unsafe_op_in_unsafe_fn)]

pub mod ffi;
pub mod kernels;

use std::ffi::{c_int, c_void};
use std::fmt;
use std::rc::Rc;

/// Every CUDA failure as a typed error — the interpreter renders these as
/// diagnostics; nothing here ever panics on a system condition.
#[derive(Debug, Clone)]
pub struct CudaError {
    /// The driver error string when the driver provided one, or a static explanation.
    pub message: String,
    /// The operation that failed ("cuMemAlloc", "loading libcublas.so.12", …).
    pub what: &'static str,
    /// The CUDA driver result code when this error came from the driver.
    /// Library-loading and validation failures have none.
    pub(crate) code: Option<ffi::CuResult>,
}

const CUDA_ERROR_OUT_OF_MEMORY: ffi::CuResult = 2;

impl CudaError {
    /// True only for CUDA_ERROR_OUT_OF_MEMORY — never for any other failure
    /// the driver or loader can report.
    pub fn is_out_of_memory(&self) -> bool {
        self.code == Some(CUDA_ERROR_OUT_OF_MEMORY)
    }

    pub(crate) fn no_driver() -> Self {
        CudaError {
            message: "no CUDA driver — libcuda.so.1 is missing or has no usable device".into(),
            what: "loading libcuda.so.1",
            code: None,
        }
    }
    pub(crate) fn missing_symbol(name: &'static str) -> Self {
        CudaError {
            message: format!("CUDA driver without {name} — driver too old for the CUDA 12 ABI"),
            what: "resolving driver symbols",
            code: None,
        }
    }
    pub(crate) fn missing_library(name: &'static str) -> Self {
        CudaError {
            message: format!("{name} not found or missing symbols"),
            what: "loading a CUDA library",
            code: None,
        }
    }
    pub(crate) fn from_code(fns: &ffi::DriverFns, code: ffi::CuResult, what: &'static str) -> Self {
        // SAFETY: cuGetErrorString writes a valid pointer on success; the string is
        // owned by the driver and lives as long as the process.
        let message = unsafe {
            let mut out: *const std::ffi::c_char = std::ptr::null();
            if (fns.cuGetErrorString)(code, &mut out) == 0 && !out.is_null() {
                std::ffi::CStr::from_ptr(out).to_string_lossy().into_owned()
            } else {
                format!("CUDA error {code}")
            }
        };
        CudaError {
            message,
            what,
            code: Some(code),
        }
    }
}

impl fmt::Display for CudaError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{} — {}", self.what, self.message)
    }
}

impl std::error::Error for CudaError {}

pub(crate) type Result<T> = std::result::Result<T, CudaError>;

/// True when a usable CUDA device exists in this process — the test-skip switch.
pub fn is_available() -> bool {
    ffi::driver_present() && device_count() > 0
}

/// Number of CUDA devices, 0 when there is no driver — never an error.
pub fn device_count() -> usize {
    let Ok(fns) = ffi::driver() else { return 0 };
    // SAFETY: writes one int on success.
    unsafe {
        let mut n = 0;
        match (fns.cuDeviceGetCount)(&mut n) {
            0 => n.max(0) as usize,
            _ => 0,
        }
    }
}

struct DeviceInner {
    ordinal: usize,
    device: ffi::CuDevice,
    context: ffi::CuContext,
    name: String,
    compute_capability: (i32, i32),
    /// The caching allocator's free lists, by bucket size in bytes. Driver
    /// allocation is expensive — tens of microseconds against the kernel's few
    /// — and `cuMemFree` synchronizes the legacy stream, serializing work that
    /// could overlap. Training is steady-state: the same sizes cycle every
    /// step, so freed blocks return to their bucket and are reused. Memory is
    /// held at the high-water mark until the device drops — the deliberate
    /// policy, PyTorch's own, because device memory is not shared with other
    /// processes and returning it would only buy the next step's reallocations.
    pool: std::cell::RefCell<std::collections::HashMap<usize, Vec<ffi::CuDevicePtr>>>,
}

/// Round a request up to its bucket: powers of two above 256 bytes, so small
/// tensors — the common case — share buckets densely while large ones waste
/// at most half a bucket, briefly.
fn bucket_of(bytes: usize) -> usize {
    let bytes = bytes.max(256);
    bytes.next_power_of_two()
}

#[cfg(test)]
static MEM_ALLOC_ATTEMPTS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[cfg(test)]
fn count_alloc_attempt() {
    MEM_ALLOC_ATTEMPTS.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

#[cfg(not(test))]
fn count_alloc_attempt() {}

impl Drop for DeviceInner {
    fn drop(&mut self) {
        // Every pooled block returns to the driver here — the one place memory
        // is truly released. Buffers still alive at this point cannot exist:
        // they hold an Rc to this inner, so the drop order proves them gone.
        if let Ok(fns) = ffi::driver() {
            // SAFETY: the context is the live primary context retained for this
            // device, and every pooled pointer was allocated against it and is
            // freed nowhere else; drop order proves no buffer still uses them.
            unsafe {
                (fns.cuCtxSetCurrent)(self.context);
                for ptrs in self.pool.borrow().values() {
                    for &ptr in ptrs {
                        (fns.cuMemFree_v2)(ptr);
                    }
                }
            }
        }
        if let Ok(fns) = ffi::driver() {
            // SAFETY: the context was retained once in CudaDevice::open and is
            // released exactly once here; device is the same ordinal.
            unsafe {
                (fns.cuCtxSetCurrent)(self.context);
                (fns.cuDevicePrimaryCtxRelease)(self.device);
            }
        }
    }
}

/// A CUDA device with its primary context retained — the unit every allocation,
/// module and kernel launch borrows from. Cloneable: clones share the context.
#[derive(Clone)]
pub struct CudaDevice {
    inner: Rc<DeviceInner>,
}

impl CudaDevice {
    /// Open device `ordinal` (0 is the first). Typed error, never a panic.
    pub fn open(ordinal: usize) -> Result<CudaDevice> {
        let fns = ffi::driver()?;
        // SAFETY: all pointers valid, results checked through `check`.
        unsafe {
            let mut device: ffi::CuDevice = 0;
            ffi::check(
                fns,
                (fns.cuDeviceGet)(&mut device, ordinal as i32),
                "cuDeviceGet",
            )?;
            let mut name_buf = vec![0i8; 128];
            ffi::check(
                fns,
                (fns.cuDeviceGetName)(name_buf.as_mut_ptr(), 128, device),
                "cuDeviceGetName",
            )?;
            let name = std::ffi::CStr::from_ptr(name_buf.as_ptr())
                .to_string_lossy()
                .into_owned();
            let mut context: ffi::CuContext = std::ptr::null_mut();
            ffi::check(
                fns,
                (fns.cuDevicePrimaryCtxRetain)(&mut context, device),
                "cuDevicePrimaryCtxRetain",
            )?;
            ffi::check(fns, (fns.cuCtxSetCurrent)(context), "cuCtxSetCurrent")?;
            // CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR = 75, MINOR = 76.
            let mut major = 0;
            let mut minor = 0;
            ffi::check(
                fns,
                (fns.cuDeviceGetAttribute)(&mut major, 75, device),
                "cuDeviceGetAttribute",
            )?;
            ffi::check(
                fns,
                (fns.cuDeviceGetAttribute)(&mut minor, 76, device),
                "cuDeviceGetAttribute",
            )?;
            Ok(CudaDevice {
                inner: Rc::new(DeviceInner {
                    ordinal,
                    device,
                    context,
                    name,
                    compute_capability: (major, minor),
                    pool: std::cell::RefCell::new(std::collections::HashMap::new()),
                }),
            })
        }
    }

    /// The device's marketing name, e.g. "NVIDIA GeForce GTX 1650".
    pub fn name(&self) -> &str {
        &self.inner.name
    }

    /// Compute capability, e.g. (7, 5) for the dev machine's sm_75 — the kernel
    /// inventory's targeting input.
    pub fn compute_capability(&self) -> (i32, i32) {
        self.inner.compute_capability
    }

    /// The device's ordinal in the system's enumeration — the stable per-process
    /// key for anything cached per device.
    pub fn ordinal(&self) -> usize {
        self.inner.ordinal
    }

    /// Make this device's context current on the calling thread. Cheap when already current.
    pub(crate) fn make_current(&self) -> Result<()> {
        let fns = ffi::driver()?;
        // SAFETY: context is alive — owned by inner.
        unsafe {
            ffi::check(
                fns,
                (fns.cuCtxSetCurrent)(self.inner.context),
                "cuCtxSetCurrent",
            )
        }
    }

    /// Allocate `bytes` of device memory. Zero bytes is a one-word allocation —
    /// empty tensors are legal in the engine and the driver rejects size 0.
    pub fn alloc(&self, bytes: usize) -> Result<CudaBuffer> {
        self.make_current()?;
        let fns = ffi::driver()?;
        let bytes = bytes.max(4);
        let bucket = bucket_of(bytes);
        // The cache first: a block the same size was freed a step ago, almost
        // certainly. Only the first generation ever reaches the driver.
        let cached = self
            .inner
            .pool
            .borrow_mut()
            .entry(bucket)
            .or_default()
            .pop();
        if let Some(ptr) = cached {
            return Ok(CudaBuffer {
                ptr,
                bytes,
                bucket,
                device: self.inner.clone(),
            });
        }
        // SAFETY: ptr written on success; freed exactly once, at device teardown,
        // because drops return blocks to the pool rather than the driver.
        unsafe {
            let mut ptr: ffi::CuDevicePtr = 0;
            count_alloc_attempt();
            let first = (fns.cuMemAlloc_v2)(&mut ptr, bucket);
            if first != 0 {
                let first_error = CudaError::from_code(fns, first, "cuMemAlloc");
                if !first_error.is_out_of_memory() {
                    return Err(first_error);
                }
                // Out of memory can mean the cache itself is hoarding every free
                // byte. Return only unused pooled blocks to the driver — blocks
                // in use are unreachable by construction — then retry exactly once.
                let cached: Vec<ffi::CuDevicePtr> = self
                    .inner
                    .pool
                    .borrow_mut()
                    .values_mut()
                    .flat_map(|ptrs| ptrs.drain(..))
                    .collect();
                for cached_ptr in cached {
                    (fns.cuMemFree_v2)(cached_ptr);
                }
                count_alloc_attempt();
                ffi::check(fns, (fns.cuMemAlloc_v2)(&mut ptr, bucket), "cuMemAlloc")?;
            }
            Ok(CudaBuffer {
                ptr,
                bytes,
                bucket,
                device: self.inner.clone(),
            })
        }
    }

    /// Load a PTX module. The driver JIT-compiles for the actual device here —
    /// invalid PTX fails at this point with the driver's own message.
    pub fn load_ptx(&self, ptx: &str) -> Result<CudaModule> {
        // PTX is an ASCII format — the embedded JIT rejects any other byte,
        // while a standalone ptxas silently tolerates them in comments. Catch
        // the divergence at the boundary, in plain words: one engine invariant
        // instead of a class of mysterious load failures.
        if !ptx.is_ascii() {
            return Err(CudaError {
                message: "generated PTX contains non-ASCII bytes — comments must be                           plain ASCII; this is an engine bug, not user input"
                    .into(),
                what: "validating PTX",
                code: None,
            });
        }
        self.make_current()?;
        let fns = ffi::driver()?;
        let cptx = ffi::cstring(ptx);
        // The JIT error log is the driver's own explanation of a rejection —
        // requested on every load, read when one fails. CU_JIT_ERROR_LOG_BUFFER
        // is option 5; SIZE_BYTES is 6 — ABI constants of the driver API.
        const JIT_ERROR_LOG_BUFFER: i32 = 5;
        const JIT_ERROR_LOG_BUFFER_SIZE_BYTES: i32 = 6;
        const LOG_SIZE: usize = 4096;
        // SAFETY: cptx is NUL-terminated and alive for the call; the log buffer
        // is ours, sized honestly, and the option arrays are exactly as long as
        // each other. The ABI subtlety, from the driver documentation itself:
        // the SIZE_BYTES value is the size passed *as* the pointer-sized value,
        // never a pointer to it — the driver reads the number straight out of
        // the array slot. Getting this wrong has the driver write gigabytes
        // into a 4096-byte buffer, which is exactly the crash this comment
        // now stands guard over.
        unsafe {
            let mut module: ffi::CuModule = std::ptr::null_mut();
            let mut log = vec![0u8; LOG_SIZE];
            let mut options = [JIT_ERROR_LOG_BUFFER, JIT_ERROR_LOG_BUFFER_SIZE_BYTES];
            let mut values: [*mut std::ffi::c_void; 2] = [
                log.as_mut_ptr() as *mut _,
                LOG_SIZE as *mut std::ffi::c_void,
            ];
            let result = (fns.cuModuleLoadDataEx)(
                &mut module,
                cptx.as_ptr() as *const c_void,
                2,
                options.as_mut_ptr(),
                values.as_mut_ptr(),
            );
            if result != 0 {
                let jit_log = log
                    .iter()
                    .position(|&b| b == 0)
                    .map(|end| String::from_utf8_lossy(&log[..end]).trim().to_string())
                    .unwrap_or_default();
                let mut error = CudaError::from_code(
                    fns,
                    result,
                    "cuModuleLoadDataEx (PTX rejected by the driver JIT)",
                );
                if !jit_log.is_empty() {
                    error.message = format!("{} — JIT says: {jit_log}", error.message);
                }
                return Err(error);
            }
            Ok(CudaModule {
                module,
                device: self.inner.clone(),
            })
        }
    }

    /// Block until every kernel launched on this device completes. The honest
    /// synchronization for a single-threaded engine: copies are synchronous,
    /// so this is needed only around kernel timing and before teardown.
    pub fn synchronize(&self) -> Result<()> {
        self.make_current()?;
        let fns = ffi::driver()?;
        // SAFETY: context current above.
        unsafe { ffi::check(fns, (fns.cuCtxSynchronize)(), "cuCtxSynchronize") }
    }
}

/// A device-memory allocation. Freed exactly once, when the last handle drops.
///
/// Debug shows the handle, never the contents — reading device memory is a
/// transfer, and a formatting hook must not silently cross the bus.
impl std::fmt::Debug for CudaBuffer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "CudaBuffer({} bytes at {:#x})", self.bytes, self.ptr)
    }
}

pub struct CudaBuffer {
    ptr: ffi::CuDevicePtr,
    bytes: usize,
    bucket: usize,
    device: Rc<DeviceInner>,
}

impl CudaBuffer {
    /// The device this allocation belongs to — kernels and copies must agree
    /// with it, so operations derive the device from their operands, never from
    /// a global.
    pub fn device(&self) -> CudaDevice {
        CudaDevice {
            inner: self.device.clone(),
        }
    }

    pub fn device_ptr(&self) -> ffi::CuDevicePtr {
        self.ptr
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Copy host bytes into the device allocation. Lengths must match exactly —
    /// partial transfers are how silent corruption starts.
    pub fn copy_from_host(&self, data: &[u8]) -> Result<()> {
        if data.len() != self.bytes {
            return Err(CudaError {
                message: format!(
                    "copy_from_host of {} bytes into a {}-byte allocation — sizes must match exactly",
                    data.len(),
                    self.bytes
                ),
                what: "cuMemcpyHtoD",
                code: None,
            });
        }
        let fns = ffi::driver()?;
        // SAFETY: src valid for len, dst owned for len, len checked equal above.
        unsafe {
            ffi::check(
                fns,
                (fns.cuMemcpyHtoD_v2)(self.ptr, data.as_ptr() as *const c_void, data.len()),
                "cuMemcpyHtoD",
            )
        }
    }

    /// Fill the allocation with one repeated 32-bit word — tensor constructors
    /// use it for constant fills, avoiding a host copy of potentially gigabytes.
    pub fn fill_u32(&self, word: u32) -> Result<()> {
        if !self.bytes.is_multiple_of(4) {
            return Err(CudaError {
                message: format!(
                    "fill_u32 on a {}-byte allocation — not a multiple of 4",
                    self.bytes
                ),
                what: "cuMemsetD32",
                code: None,
            });
        }
        let fns = ffi::driver()?;
        // SAFETY: the allocation is owned for self.bytes, and the element count
        // is exactly that byte length divided by the word size.
        unsafe {
            ffi::check(
                fns,
                (fns.cuMemsetD32_v2)(self.ptr, word, self.bytes / 4),
                "cuMemsetD32",
            )
        }
    }

    /// Copy a byte range of the allocation back to host memory — the watch
    /// scan drains only the slots a step actually used, never the whole arena.
    pub fn copy_range_to_host(&self, offset: usize, len: usize) -> Result<Vec<u8>> {
        if offset + len > self.bytes {
            return Err(CudaError {
                message: format!(
                    "copy_range_to_host of [{offset}, {}) in a {}-byte allocation — out of range",
                    offset + len,
                    self.bytes
                ),
                what: "cuMemcpyDtoH",
                code: None,
            });
        }
        let fns = ffi::driver()?;
        let mut out = vec![0u8; len];
        if len == 0 {
            return Ok(out);
        }
        // SAFETY: dst valid for len, src owned for len, range checked above.
        unsafe {
            ffi::check(
                fns,
                (fns.cuMemcpyDtoH_v2)(
                    out.as_mut_ptr() as *mut c_void,
                    self.ptr + offset as u64,
                    len,
                ),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }

    /// Fill a byte range with one repeated 32-bit word — the scan arena
    /// re-zeroes only its used region after a drain.
    pub fn fill_range_u32(&self, offset: usize, len: usize, word: u32) -> Result<()> {
        if offset + len > self.bytes || !len.is_multiple_of(4) || !offset.is_multiple_of(4) {
            return Err(CudaError {
                message: format!(
                    "fill_range_u32 of [{offset}, {}) in a {}-byte allocation — out of range or unaligned",
                    offset + len,
                    self.bytes
                ),
                what: "cuMemsetD32",
                code: None,
            });
        }
        if len == 0 {
            return Ok(());
        }
        let fns = ffi::driver()?;
        // SAFETY: range checked above, element count is len / 4 exactly.
        unsafe {
            ffi::check(
                fns,
                (fns.cuMemsetD32_v2)(self.ptr + offset as u64, word, len / 4),
                "cuMemsetD32",
            )
        }
    }

    /// Copy the whole allocation back to host memory.
    pub fn copy_to_host(&self) -> Result<Vec<u8>> {
        let fns = ffi::driver()?;
        let mut out = vec![0u8; self.bytes];
        // SAFETY: dst valid for len, src owned for len.
        unsafe {
            ffi::check(
                fns,
                (fns.cuMemcpyDtoH_v2)(out.as_mut_ptr() as *mut c_void, self.ptr, self.bytes),
                "cuMemcpyDtoH",
            )?;
        }
        Ok(out)
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        // The block returns to its bucket, never to the driver: freeing is
        // expensive and synchronizes the stream, while the next operation of
        // this size is never more than a step away. Device teardown is where
        // memory is actually released, in bulk.
        self.device
            .pool
            .borrow_mut()
            .entry(self.bucket)
            .or_default()
            .push(self.ptr);
    }
}

/// A loaded PTX module — unloaded when the last handle drops.
pub struct CudaModule {
    module: ffi::CuModule,
    device: Rc<DeviceInner>,
}

impl CudaModule {
    /// Look up a kernel by name — the exact `.entry` name in the PTX source.
    pub fn kernel(&self, name: &str) -> Result<CudaKernel<'_>> {
        let fns = ffi::driver()?;
        let cname = ffi::cstring(name);
        // SAFETY: module alive (borrowed), cname NUL-terminated.
        unsafe {
            let mut function: ffi::CuFunction = std::ptr::null_mut();
            ffi::check(
                fns,
                (fns.cuModuleGetFunction)(&mut function, self.module, cname.as_ptr()),
                "cuModuleGetFunction (kernel missing from the PTX)",
            )?;
            Ok(CudaKernel {
                function,
                module: self,
            })
        }
    }
}

impl Drop for CudaModule {
    fn drop(&mut self) {
        if let Ok(fns) = ffi::driver() {
            // SAFETY: module loaded once, unloaded only here; context kept alive by device.
            unsafe {
                (fns.cuCtxSetCurrent)(self.device.context);
                (fns.cuModuleUnload)(self.module);
            }
        }
    }
}

/// One scalar argument to a kernel launch, marshalled by value exactly as the
/// driver expects — a pointer to each argument's storage.
pub enum KernelArg {
    U32(u32),
    U64(u64),
    F32(f32),
}

/// A kernel function inside a loaded module.
pub struct CudaKernel<'m> {
    function: ffi::CuFunction,
    module: &'m CudaModule,
}

impl CudaKernel<'_> {
    /// Launch with `grid` blocks of `block` threads (1-D — all our kernels map
    /// linearly). Arguments are copied by value; the driver reads them at launch.
    pub fn launch(&self, grid: u32, block: u32, args: &[KernelArg]) -> Result<()> {
        let fns = ffi::driver()?;
        // The launch must happen with the module's own context current — kernels
        // are context-bound in the driver, and the tensor engine is single-threaded
        // so this is nearly always a no-op confirming the right state.
        // SAFETY: context alive through the module's device handle.
        unsafe {
            ffi::check(
                fns,
                (fns.cuCtxSetCurrent)(self.module.device.context),
                "cuCtxSetCurrent",
            )?;
        }
        // Storage for each argument, alive until cuLaunchKernel returns — the
        // driver reads the values during the call itself.
        let storage: Vec<KernelArg> = args
            .iter()
            .map(|a| match a {
                KernelArg::U32(v) => KernelArg::U32(*v),
                KernelArg::U64(v) => KernelArg::U64(*v),
                KernelArg::F32(v) => KernelArg::F32(*v),
            })
            .collect();
        let mut ptrs: Vec<*mut c_void> = storage
            .iter()
            .map(|a| match a {
                KernelArg::U32(v) => v as *const u32 as *mut c_void,
                KernelArg::U64(v) => v as *const u64 as *mut c_void,
                KernelArg::F32(v) => v as *const f32 as *mut c_void,
            })
            .collect();
        // SAFETY: function valid for the module; params array has one pointer per
        // declared parameter, each pointing at correctly sized storage — enforced
        // at the call sites in kernels.rs, which are written against the PTX.
        unsafe {
            ffi::check(
                fns,
                (fns.cuLaunchKernel)(
                    self.function,
                    grid,
                    1,
                    1,
                    block,
                    1,
                    1,
                    0,
                    std::ptr::null_mut(),
                    ptrs.as_mut_ptr(),
                    std::ptr::null_mut(),
                ),
                "cuLaunchKernel",
            )
        }
    }
}

/// Row-major batched matrix product through cuBLAS: `C[b] = A[b] · B[b]` with
/// A as m×k, B as k×n, C as m×n, each contiguous and batch-strided. cuBLAS is
/// column-major; the classic duality — row-major C equals column-major Cᵀ, and
/// (A·B)ᵀ = Bᵀ·Aᵀ — turns the call into B-first order with no transposition
/// ever materialized. Deterministic per cuBLAS's own contract: same inputs,
/// same hardware and library — same bits. Tensor-level callers hold the node
/// semantics; this is the raw linear algebra, nothing else.
///
/// # Safety-free contract: every pointer must be a device allocation of at
/// least the implied size — enforced at the tensor layer, which computes the
/// canonical layouts this function trusts.
/// The shape of a batched matrix product, in elements — grouped because the
/// four numbers mean nothing apart from each other.
pub struct GemmShape {
    pub m: usize,
    pub n: usize,
    pub k: usize,
    pub batch: usize,
}

pub fn sgemm_batched_row_major(
    device: &CudaDevice,
    shape: GemmShape,
    a: &CudaBuffer,
    b: &CudaBuffer,
    c: &CudaBuffer,
) -> Result<()> {
    let GemmShape { m, n, k, batch } = shape;
    device.make_current()?;
    let fns = ffi::cublas()?;
    // The handle is cached per thread — creating one costs hundreds of
    // microseconds of heuristics and workspace setup, which at tiny-gpt sizes
    // was the entire cost of every contraction, measured before this comment
    // existed. One handle per thread is the correct scoping: the engine is
    // single-threaded by construction, and cuBLAS handles are not shareable
    // across threads anyway.
    let handle = cached_cublas_handle()?;
    // SAFETY: the handle outlives the call; pointers and leading dimensions are
    // the canonical-layout contract above, alpha/beta point at valid host
    // constants for the duration of the call. cuBLAS computes on the device —
    // synchronization is the caller's, through the stream-0 discipline here.
    unsafe {
        let alpha: f32 = 1.0;
        let beta: f32 = 0.0;
        let code = (fns.cublasSgemmStridedBatched)(
            handle,
            0,
            0,
            n as c_int,
            m as c_int,
            k as c_int,
            &alpha,
            b.device_ptr(),
            n as c_int,
            (k * n) as i64,
            a.device_ptr(),
            k as c_int,
            (m * k) as i64,
            &beta,
            c.device_ptr(),
            n as c_int,
            (m * n) as i64,
            batch as c_int,
        );
        if code != 0 {
            return Err(CudaError {
                message: format!("cuBLAS sgemm error {code}"),
                what: "cublasSgemmStridedBatched",
                code: None,
            });
        }
    }
    Ok(())
}

/// The per-thread cached cuBLAS handle. Destroyed at thread exit — `Drop` on
/// thread-locals runs then, which is exactly the lifetime truth here.
struct CublasHandle(*mut c_void);

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if let Ok(fns) = ffi::cublas() {
            // SAFETY: created once in cached_cublas_handle, destroyed only here.
            unsafe {
                (fns.cublasDestroy_v2)(self.0);
            }
        }
    }
}

thread_local! {
    static CUBLAS: std::cell::RefCell<Option<CublasHandle>> = const { std::cell::RefCell::new(None) };
}

fn cached_cublas_handle() -> Result<*mut c_void> {
    if let Some(handle) = CUBLAS.with(|c| c.borrow().as_ref().map(|h| h.0)) {
        return Ok(handle);
    }
    let fns = ffi::cublas()?;
    // SAFETY: handle stored in the thread-local and destroyed exactly once,
    // at thread exit, by CublasHandle::drop.
    unsafe {
        let mut handle: *mut c_void = std::ptr::null_mut();
        if (fns.cublasCreate_v2)(&mut handle) != 0 || handle.is_null() {
            return Err(CudaError {
                message: "cublasCreate failed".into(),
                what: "creating a cuBLAS handle",
                code: None,
            });
        }
        CUBLAS.with(|c| *c.borrow_mut() = Some(CublasHandle(handle)));
        Ok(handle)
    }
}

/// cuBLAS handle owner, process-bound like everything else here. Slice 1 only
/// proves the library loads and answers its version; sgemm arrives with the
/// contraction slice.
pub fn cublas_version() -> Result<i32> {
    let fns = ffi::cublas()?;
    // SAFETY: handle created and destroyed within the call.
    unsafe {
        let mut handle: *mut c_void = std::ptr::null_mut();
        if (fns.cublasCreate_v2)(&mut handle) != 0 || handle.is_null() {
            return Err(CudaError {
                message: "cublasCreate failed".into(),
                what: "creating a cuBLAS handle",
                code: None,
            });
        }
        let mut version = 0;
        let code = (fns.cublasGetVersion_v2)(handle, &mut version);
        (fns.cublasDestroy_v2)(handle);
        if code == 0 {
            Ok(version)
        } else {
            Err(CudaError {
                message: format!("cuBLAS error {code}"),
                what: "cublasGetVersion",
                code: None,
            })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn out_of_memory_classification_is_exactly_driver_code_two() {
        let mut error = CudaError {
            message: "out of memory".into(),
            what: "cuMemAlloc",
            code: Some(2),
        };
        assert!(error.is_out_of_memory());
        error.code = Some(1);
        assert!(!error.is_out_of_memory());
        error.code = None;
        assert!(!error.is_out_of_memory());
    }

    #[test]
    fn allocation_failure_frees_the_unused_cache_and_retries_once() {
        if !is_available() {
            eprintln!("skipping — no CUDA device on this machine");
            return;
        }
        let device = CudaDevice::open(0).expect("device opens");
        let cached = device.alloc(1024).expect("small allocation");
        let bucket = bucket_of(1024);
        drop(cached);
        assert_eq!(
            device.inner.pool.borrow().get(&bucket).map(Vec::len),
            Some(1),
            "the dropped block is cached before the failure"
        );

        MEM_ALLOC_ATTEMPTS.store(0, std::sync::atomic::Ordering::SeqCst);
        // One TiB is beyond every current single GPU, so both driver calls fail
        // deterministically; what the test pins is the recovery path between
        // them, not a dependence on this machine's exact memory size.
        let err = device
            .alloc(1usize << 40)
            .expect_err("an impossible allocation is an error");
        assert!(
            err.is_out_of_memory(),
            "the driver classifies the impossible allocation as OOM: {err}"
        );
        assert_eq!(
            MEM_ALLOC_ATTEMPTS.load(std::sync::atomic::Ordering::SeqCst),
            2,
            "the driver is retried exactly once after the cache is freed: {err}"
        );
        assert!(
            device.inner.pool.borrow().values().all(Vec::is_empty),
            "the failed first attempt drained every unused cached block"
        );
    }
}
