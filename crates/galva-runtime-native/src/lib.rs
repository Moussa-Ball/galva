//! The native runtime for compiled Galva programs (M5 slice 2).
//!
//! Compiled programs manipulate tensors through opaque handles — each handle
//! owns one `Rc<Tensor>` clone. Constructors and operations return fresh owned
//! handles; operations borrow their inputs. The compiled code drops every
//! handle exactly once (`galva_rt_drop`), so memory management is correct by
//! discipline, verified by the absence of growth in looping programs.

use std::ffi::{CStr, CString, c_char, c_double, c_longlong};
use std::rc::Rc;

use galva_tensor::{Axis, Tensor};

type Handle = Rc<Tensor>;

// ---------------------------------------------------------------------------
// handle plumbing
// ---------------------------------------------------------------------------

/// Parse a handle — null means the runtime already reported a fatal error.
unsafe fn read<'a>(handle: *const Handle) -> &'a Handle {
    // SAFETY: handles are produced by this runtime and stay valid until
    // `galva_rt_drop`; compiled code never uses a dropped handle.
    unsafe { &*handle }
}

fn wrap(tensor: Rc<Tensor>) -> *mut Handle {
    Box::into_raw(Box::new(tensor))
}

/// Fatal runtime error: report plainly and stop. A compiled program must not
/// guess or corrupt — it fails the way the interpreter fails, in words.
fn fatal(message: &str) -> ! {
    eprintln!("runtime error: {message}");
    std::process::exit(1);
}

/// Axis names come as one comma-joined static string, sizes as an array —
/// names are compile-time literals in Galva source, sizes are runtime values.
unsafe fn parse_axes(names: *const c_char, sizes: *const c_longlong, count: usize) -> Vec<Axis> {
    // SAFETY: the compiler emits a valid NUL-terminated string and a sizes
    // array with `count` entries.
    let names = unsafe { CStr::from_ptr(names) }
        .to_str()
        .unwrap_or_else(|_| fatal("axis names are not valid utf-8"));
    let sizes = unsafe { std::slice::from_raw_parts(sizes, count) };
    let parts: Vec<&str> = if names.is_empty() {
        Vec::new()
    } else {
        names.split(',').collect()
    };
    if parts.len() != count {
        fatal("axis names and sizes disagree — internal compiler error");
    }
    parts
        .iter()
        .zip(sizes)
        .map(|(name, size)| {
            if *size < 0 {
                fatal(&format!("axis `{name}` has negative size {size}"));
            }
            Axis::new(*name, *size as usize)
        })
        .collect()
}

macro_rules! export {
    ($name:ident ( $($arg:ident : $ty:ty),* ) -> $ret:ty = $body:expr) => {
        /// # Safety
        ///
        /// Every handle argument must be a live pointer produced by this
        /// runtime and not yet dropped; axis names must be valid NUL-terminated
        /// strings and sizes arrays must have `count` entries. The compiled
        /// code upholds this by construction — these functions are never
        /// called from user-written code.
        #[unsafe(no_mangle)]
        pub unsafe extern "C" fn $name($($arg: $ty),*) -> $ret {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| $body)).unwrap_or_else(|_| {
                fatal(concat!("internal error in ", stringify!($name)))
            })
        }
    };
}

// ---------------------------------------------------------------------------
// constructors
// ---------------------------------------------------------------------------

export!(galva_rt_zeros(names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = unsafe { parse_axes(names, sizes, count) };
    wrap(Tensor::zeros(axes))
});

export!(galva_rt_ones(names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = unsafe { parse_axes(names, sizes, count) };
    wrap(Tensor::ones(axes))
});

export!(galva_rt_randn(names: *const c_char, sizes: *const c_longlong, count: usize, seed: c_longlong) -> *mut Handle = {
    let axes = unsafe { parse_axes(names, sizes, count) };
    wrap(Tensor::randn(axes, seed as u64))
});

export!(galva_rt_full(names: *const c_char, sizes: *const c_longlong, count: usize, value: c_double) -> *mut Handle = {
    let axes = unsafe { parse_axes(names, sizes, count) };
    wrap(Tensor::full(axes, value as f32))
});

export!(galva_rt_scalar(value: c_double) -> *mut Handle = {
    wrap(Tensor::scalar(value as f32))
});

// ---------------------------------------------------------------------------
// memory management — the compiled code's discipline
// ---------------------------------------------------------------------------

export!(galva_rt_clone(handle: *const Handle) -> *mut Handle = {
    wrap(unsafe { read(handle) }.clone())
});

export!(galva_rt_drop(handle: *mut Handle) -> i32 = {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: produced by wrap() exactly once per live handle.
    drop(unsafe { Box::from_raw(handle) });
    0
});

// ---------------------------------------------------------------------------
// arithmetic — inputs are borrowed, results are fresh owned handles
// ---------------------------------------------------------------------------

macro_rules! binop {
    ($name:ident, $method:ident) => {
        export!($name(a: *const Handle, b: *const Handle) -> *mut Handle = {
            let a = unsafe { read(a) };
            let b = unsafe { read(b) };
            match galva_tensor::ops::$method(a, b) {
                Ok(t) => wrap(t),
                Err(e) => fatal(&e.to_string()),
            }
        });
    };
}

binop!(galva_rt_add, add);
binop!(galva_rt_sub, sub);
binop!(galva_rt_mul, mul);
binop!(galva_rt_div, div);

// ---------------------------------------------------------------------------
// printing — byte-identical to the interpreter's format
// ---------------------------------------------------------------------------

export!(galva_rt_print(handle: *const Handle) -> i32 = {
    let t = unsafe { read(handle) };
    if t.data.len() == 1 {
        println!("{:.4}", t.data[0]);
    } else {
        let preview: Vec<String> =
            t.data.iter().take(4).map(|v| format!("{v:.3}")).collect();
        println!("tensor({}) [{}]", t.shape_words(), preview.join(", "));
    }
    0
});

// ---------------------------------------------------------------------------
// small helpers used by the codegen
// ---------------------------------------------------------------------------

export!(galva_rt_write_cstring(text: *const c_char) -> i32 = {
    let text = unsafe { CStr::from_ptr(text) }
        .to_str()
        .unwrap_or_else(|_| fatal("string is not valid utf-8"));
    println!("{text}");
    0
});

// Silence unused warnings for helpers the next slices will use.
#[allow(dead_code)]
fn _reserve(_: CString) {}

// ---------------------------------------------------------------------------
// contractions and reductions — `over` axis names are compile-time literals,
// passed as one comma-joined string
// ---------------------------------------------------------------------------

fn parse_over(spec: *const c_char) -> Vec<String> {
    let spec = unsafe { CStr::from_ptr(spec) }
        .to_str()
        .unwrap_or_else(|_| fatal("axis names are not valid utf-8"));
    if spec.is_empty() {
        Vec::new()
    } else {
        spec.split(',').map(|a| a.to_string()).collect()
    }
}

export!(galva_rt_dot(a: *const Handle, b: *const Handle, spec: *const c_char) -> *mut Handle = {
    let a = unsafe { read(a) };
    let b = unsafe { read(b) };
    match galva_tensor::ops::contract(a, b, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_sum(x: *const Handle, spec: *const c_char) -> *mut Handle = {
    let x = unsafe { read(x) };
    match galva_tensor::ops::sum(x, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_mean(x: *const Handle, spec: *const c_char) -> *mut Handle = {
    let x = unsafe { read(x) };
    match galva_tensor::ops::mean(x, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// ---------------------------------------------------------------------------
// autodiff and data — M5 slice 3
// ---------------------------------------------------------------------------

export!(galva_rt_backward(loss: *const Handle) -> i32 = {
    let loss = unsafe { read(loss) };
    match galva_tensor::backward(loss) {
        Ok(()) => 0,
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_grad(x: *const Handle) -> *mut Handle = {
    let x = unsafe { read(x) };
    let borrowed = x.grad.borrow();
    match borrowed.as_ref() {
        Some(g) => {
            let axes = g.axes.clone();
            let data = g.data.clone();
            drop(borrowed);
            match Tensor::from_data(axes, data) {
                Ok(t) => wrap(t),
                Err(e) => fatal(&e.to_string()),
            }
        }
        None => fatal("`.grad` — this tensor has no gradient; backward writes grads on the leaves the loss actually used"),
    }
});

export!(galva_rt_detach(x: *const Handle) -> *mut Handle = {
    let x = unsafe { read(x) };
    // A leaf copy: the value without the history — the evaluator's exact semantics.
    match Tensor::from_data(x.axes.clone(), x.data.clone()) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_zeros_like(x: *const Handle) -> *mut Handle = {
    let x = unsafe { read(x) };
    wrap(Tensor::zeros(x.axes.clone()))
});

export!(galva_rt_item(x: *const Handle) -> c_double = {
    let x = unsafe { read(x) };
    if x.data.len() != 1 {
        fatal("`.item()` needs a single number — this tensor has more");
    }
    x.data[0] as c_double
});

// `tensor(data, axes:)` — flat row-major data plus the axes spec.
export!(galva_rt_from_data(names: *const c_char, sizes: *const c_longlong, count: usize, data: *const c_double, len: usize) -> *mut Handle = {
    let axes = unsafe { parse_axes(names, sizes, count) };
    let expect: usize = axes.iter().map(|a| a.size).product();
    if expect != len {
        fatal(&format!(
            "the axes describe {expect} values but {len} were given"
        ));
    }
    let raw: Vec<f32> = unsafe { std::slice::from_raw_parts(data, len) }
        .iter()
        .map(|v| *v as f32)
        .collect();
    match Tensor::from_data(axes, raw) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// Print an f64 with Rust's own Display formatting — shortest round-trip,
// exactly what the interpreter prints.
export!(galva_rt_print_f64(v: c_double) -> i32 = {
    let mut text = format!("{v}");
    if text == "-0" {
        text = "0".to_string();
    }
    println!("{text}");
    0
});
