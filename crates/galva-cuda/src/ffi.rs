//! Dynamic loading of the CUDA driver API and cuBLAS.
//!
//! Everything `unsafe` in this crate is quarantined here. The design follows
//! ADR 0017: libraries are loaded once per process and intentionally kept for
//! the process lifetime — driver libraries are never unloaded while function
//! pointers obtained from them can still be called, and CUDA teardown order
//! problems simply do not exist when nothing is ever torn down.

use std::ffi::{CString, c_char, c_int, c_uint, c_void};
use std::sync::OnceLock;

use libloading::Library;

use crate::CudaError;

pub(crate) type CuResult = c_int;
pub(crate) type CuDevice = c_int;
pub(crate) type CuContext = *mut c_void;
pub(crate) type CuModule = *mut c_void;
pub(crate) type CuFunction = *mut c_void;
pub(crate) type CuDevicePtr = u64;

macro_rules! driver_fn {
    ($struct_name:ident, $($name:ident: ( $($arg:ty),* ) -> $ret:ty),* $(,)?) => {
        #[allow(non_snake_case)]
        pub(crate) struct $struct_name {
            $(pub $name: unsafe extern "C" fn($($arg),*) -> $ret,)*
        }

        impl $struct_name {
            unsafe fn load(lib: &Library) -> Result<Self, CudaError> {
                // SAFETY: every symbol is looked up in `lib` with the exact CUDA
                // driver/cuBLAS ABI declared above; the library is deliberately
                // leaked before these pointers can be called, so they never dangle.
                unsafe {
                    Ok(Self {
                        $($name: *lib.get::<unsafe extern "C" fn($($arg),*) -> $ret>(
                            concat!(stringify!($name), "\0").as_bytes(),
                        ).map_err(|_| CudaError::missing_symbol(stringify!($name)))?,)*
                    })
                }
            }
        }
    };
}

driver_fn!(DriverFns,
    cuInit: (c_uint) -> CuResult,
    cuGetErrorString: (CuResult, *mut *const c_char) -> CuResult,
    cuDeviceGetCount: (*mut c_int) -> CuResult,
    cuDeviceGet: (*mut CuDevice, c_int) -> CuResult,
    cuDeviceGetName: (*mut c_char, c_int, CuDevice) -> CuResult,
    cuDeviceGetAttribute: (*mut c_int, c_int, CuDevice) -> CuResult,
    cuDevicePrimaryCtxRetain: (*mut CuContext, CuDevice) -> CuResult,
    cuCtxSetCurrent: (CuContext) -> CuResult,
    cuDevicePrimaryCtxRelease: (CuDevice) -> CuResult,
    cuMemAlloc_v2: (*mut CuDevicePtr, usize) -> CuResult,
    cuMemFree_v2: (CuDevicePtr) -> CuResult,
    cuMemsetD32_v2: (CuDevicePtr, c_uint, usize) -> CuResult,
    cuMemcpyHtoD_v2: (CuDevicePtr, *const c_void, usize) -> CuResult,
    cuMemcpyDtoH_v2: (*mut c_void, CuDevicePtr, usize) -> CuResult,
    cuModuleLoadDataEx: (*mut CuModule, *const c_void, c_uint, *mut c_int, *mut *mut c_void) -> CuResult,
    cuModuleUnload: (CuModule) -> CuResult,
    cuModuleGetFunction: (*mut CuFunction, CuModule, *const c_char) -> CuResult,
    cuLaunchKernel: (CuFunction, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, c_uint, *mut c_void, *mut *mut c_void, *mut *mut c_void) -> CuResult,
    cuCtxSynchronize: () -> CuResult,
);

driver_fn!(CublasFns,
    cublasCreate_v2: (*mut *mut c_void) -> CuResult,
    cublasGetVersion_v2: (*mut c_void, *mut c_int) -> CuResult,
    cublasDestroy_v2: (*mut c_void) -> CuResult,
    cublasSgemmStridedBatched: (
        *mut c_void,            // handle
        c_int, c_int,           // transa, transb (0 = none)
        c_int, c_int, c_int,    // m, n, k
        *const f32,             // alpha (host)
        u64, c_int, i64,        // A device ptr, lda, strideA
        u64, c_int, i64,        // B device ptr, ldb, strideB
        *const f32,             // beta (host)
        u64, c_int, i64,        // C device ptr, ldc, strideC
        c_int                   // batchCount
    ) -> CuResult,
);

struct Loaded {
    // The libraries are deliberately leaked: function pointers taken from them are
    // used for the rest of the process, so they must never be dropped. One allocation
    // for the lifetime of the process — not a leak in any meaningful sense.
    driver: Result<&'static DriverFns, CudaError>,
    cublas: Result<&'static CublasFns, ()>,
}

static LOADED: OnceLock<Loaded> = OnceLock::new();

fn load_process_wide() -> Loaded {
    let driver: Result<&'static DriverFns, CudaError> = (|| {
        // SAFETY: loading the system CUDA driver is the process boundary this
        // crate exists for; the library object is leaked before use, so symbols
        // cannot be unloaded while function pointers remain callable.
        let lib = unsafe { Library::new("libcuda.so.1") }.map_err(|_| CudaError::no_driver())?;
        let lib: &'static Library = Box::leak(Box::new(lib));
        // SAFETY: `lib` has just been leaked for the process lifetime, satisfying
        // the function-table contract for every pointer loaded from it.
        let fns: &'static DriverFns = Box::leak(Box::new(unsafe { DriverFns::load(lib)? }));
        // SAFETY: `cuInit` is the correctly typed driver entry point loaded above,
        // and its flags argument is the valid zero value.
        unsafe {
            match (fns.cuInit)(0) {
                0 => {}
                code => return Err(CudaError::from_code(fns, code, "cuInit")),
            }
        }
        Ok(fns)
    })();
    let cublas = if driver.is_ok() {
        (|| {
            // SAFETY: loading the system cuBLAS library is the same intentional
            // process boundary; the library is leaked before its symbols are used.
            let lib = unsafe { Library::new("libcublas.so.12") }.ok()?;
            let lib: &'static Library = Box::leak(Box::new(lib));
            // SAFETY: `lib` has just been leaked for the process lifetime, so
            // the loaded cuBLAS function pointers cannot dangle.
            let fns = unsafe { CublasFns::load(lib) }.ok()?;
            Some(Box::leak(Box::new(fns)) as &'static CublasFns)
        })()
        .ok_or(())
    } else {
        Err(())
    };
    Loaded { driver, cublas }
}

/// The process-wide driver handle. `None` when no driver or device exists — the
/// normal state of GPU-less machines, never an error in itself.
pub(crate) fn driver() -> Result<&'static DriverFns, CudaError> {
    LOADED.get_or_init(load_process_wide).driver.clone()
}

pub(crate) fn cublas() -> Result<&'static CublasFns, CudaError> {
    let loaded = LOADED.get_or_init(load_process_wide);
    loaded
        .cublas
        .map_err(|()| CudaError::missing_library("libcublas.so.12"))
}

/// True when a CUDA driver initializes in this process. Cheap after the first call.
pub fn driver_present() -> bool {
    driver().is_ok()
}

/// Render a CUDA result code through the driver's own error strings.
pub(crate) unsafe fn check(
    fns: &DriverFns,
    code: CuResult,
    what: &'static str,
) -> Result<(), CudaError> {
    if code == 0 {
        Ok(())
    } else {
        Err(CudaError::from_code(fns, code, what))
    }
}

pub(crate) fn cstring(s: &str) -> CString {
    CString::new(s)
        .expect("kernel and file names never contain NUL — they come from our own PTX inventory")
}
