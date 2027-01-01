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

/// Read one tensor handle under the runtime handle contract. Centralizing the
/// unsafe read is deliberate: the invariant is written once instead of being
/// repeated — or forgotten — at more than a hundred call sites.
macro_rules! rt_tensor {
    ($handle:expr) => {{
        // SAFETY: compiled code passes only live handles produced by `wrap` and
        // never uses them after `galva_rt_drop`; the borrow is confined to the
        // runtime call, before ownership is dropped exactly once.
        unsafe { read($handle) }
    }};
}

/// Read one tokenizer handle under the same runtime handle contract.
macro_rules! rt_tok {
    ($handle:expr) => {{
        // SAFETY: compiled code passes only live tokenizer handles produced by
        // `wrap_tok` and never uses them after `galva_rt_tokenizer_drop`.
        unsafe { read_tok($handle) }
    }};
}

/// Read one list handle under the same runtime handle contract.
macro_rules! rt_list {
    ($handle:expr) => {{
        // SAFETY: list words are live owned handles produced by `wrap_list`;
        // compiled code and the runtime ownership tags keep them alive for the
        // whole borrow and drop them exactly once.
        unsafe { read_list($handle) }
    }};
}

/// Read one object handle under the same runtime handle contract.
macro_rules! rt_obj {
    ($handle:expr) => {{
        // SAFETY: object words are live owned handles produced by `wrap_obj`;
        // the caller owns the handle for the duration of the runtime call.
        unsafe { read_obj($handle) }
    }};
}

/// Read one immutable string handle under the same runtime handle contract.
macro_rules! rt_str {
    ($handle:expr) => {{
        // SAFETY: string words are live owned handles produced by `wrap_str`;
        // compiled code drops each handle exactly once and never after use.
        unsafe { read_str($handle) }
    }};
}

/// Read one compiler-emitted C string.
macro_rules! rt_cstr {
    ($ptr:expr) => {{
        // SAFETY: axis names, object keys and literal text pointers are
        // NUL-terminated constants emitted by the compiler (or a CString owned
        // by this runtime call) and outlive the borrow.
        unsafe { CStr::from_ptr($ptr) }
    }};
}

/// Parse one compiler-emitted axis name/size pair array.
macro_rules! rt_axes {
    ($names:expr, $sizes:expr, $count:expr) => {{
        // SAFETY: the compiler emits a NUL-terminated comma-joined names string
        // and a sizes array with exactly `$count` entries for this call.
        unsafe { parse_axes($names, $sizes, $count) }
    }};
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
    let names = rt_cstr!(names)
        .to_str()
        .unwrap_or_else(|_| fatal("axis names are not valid utf-8"));
    // SAFETY: callers of parse_axes pass the compiler-emitted sizes array with
    // exactly `count` entries, as documented on this unsafe function.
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
// the trainable tokenizer — ADR 0013. The engine is shared with the
// interpreter crate-for-crate, so training and encoding are the same
// arithmetic in both engines. Handles are opaque boxes over the Rc.
// ---------------------------------------------------------------------------

type TokHandle = Rc<galva_tokenizer::Tokenizer>;

unsafe fn read_tok<'a>(handle: *const TokHandle) -> &'a TokHandle {
    // SAFETY: same contract as every runtime handle.
    unsafe { &*handle }
}

fn wrap_tok(tok: galva_tokenizer::Tokenizer) -> *mut TokHandle {
    Box::into_raw(Box::new(Rc::new(tok)))
}

// Glob expansion is the shared data layer's deterministic rule; the runtime
// only turns its typed error into the compiled program's fatal form.
fn expand_glob_rt(pattern: &str) -> Vec<String> {
    match galva_tensor::data::expand_glob(pattern) {
        Ok(paths) => paths,
        Err(e) => fatal(&e.to_string()),
    }
}

fn read_corpus(pattern: &str) -> String {
    let mut corpus = String::new();
    for one in expand_glob_rt(pattern) {
        let part = std::fs::read_to_string(&one)
            .unwrap_or_else(|_| fatal(&format!("cannot read `{one}`")));
        corpus.push_str(&part);
        corpus.push('\n');
    }
    corpus
}

export!(galva_rt_tokenizer_train(path_handle: *const StrHandle, vocab: c_longlong) -> *mut TokHandle = {
    let path = rt_str!(path_handle).clone();
    let corpus = read_corpus(path.as_str());
    match galva_tokenizer::Tokenizer::train(&corpus, vocab as usize) {
        Ok(tok) => wrap_tok(tok),
        Err(e) => fatal(&e),
    }
});

// encode returns the id stream as a tensor on the dynamic `tokens` axis —
// the oracle's representation exactly.
export!(galva_rt_tokenizer_encode(tok_handle: *const TokHandle, text_handle: *const StrHandle) -> *mut Handle = {
    let tok = rt_tok!(tok_handle);
    let text = rt_str!(text_handle);
    let ids = tok.encode(text).unwrap_or_else(|e| fatal(&e));
    let data: Vec<f32> = ids.iter().map(|i| *i as f32).collect();
    match Tensor::from_data(vec![Axis::new("tokens", data.len())], data) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_tokenizer_encode_file(tok_handle: *const TokHandle, path_handle: *const StrHandle) -> *mut Handle = {
    let tok = rt_tok!(tok_handle);
    let path = rt_str!(path_handle).clone();
    let mut data: Vec<f32> = Vec::new();
    for one in expand_glob_rt(path.as_str()) {
        let text = std::fs::read_to_string(&one)
            .unwrap_or_else(|_| fatal(&format!("cannot read `{one}`")));
        let ids = tok.encode(&text).unwrap_or_else(|e| fatal(&e));
        data.extend(ids.iter().map(|i| *i as f32));
    }
    match Tensor::from_data(vec![Axis::new("tokens", data.len())], data) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_tokenizer_decode(tok_handle: *const TokHandle, ids_handle: *const Handle) -> *mut StrHandle = {
    let tok = rt_tok!(tok_handle);
    let ids = rt_tensor!(ids_handle);
    let host = match ids.host_copy() {
        Ok(h) => h,
        Err(e) => fatal(&e.to_string()),
    };
    let raw: Vec<u32> = host.iter().map(|v| *v as u32).collect();
    match tok.decode(&raw) {
        Ok(text) => wrap_str(Rc::new(text)),
        Err(e) => fatal(&e),
    }
});

export!(galva_rt_tokenizer_print(handle: *const TokHandle) -> i32 = {
    // `<tokenizer of N pieces>` — the oracle's constant format, byte for byte.
    let tok = rt_tok!(handle);
    println!("<tokenizer of {} pieces>", tok.pieces.len());
    0
});

export!(galva_rt_tokenizer_clone(handle: *const TokHandle) -> *mut TokHandle = {
    // The tokenizer is immutable after training — cloning the Rc shares it.
    Box::into_raw(Box::new(Rc::clone(rt_tok!(handle))))
});

export!(galva_rt_tokenizer_drop(handle: *mut TokHandle) -> i32 = {
    if !handle.is_null() {
        // SAFETY: handle was produced by wrap_tok and not yet dropped.
        drop(unsafe { Box::from_raw(handle) });
    }
    0
});

// ---------------------------------------------------------------------------
// constructors
// ---------------------------------------------------------------------------

export!(galva_rt_zeros(names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    match Tensor::zeros(axes) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_ones(names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    match Tensor::ones(axes) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_randn(names: *const c_char, sizes: *const c_longlong, count: usize, seed: c_longlong) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    match Tensor::randn(axes, seed as u64) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// Trainable values — scaled normal, scale sqrt(2 / (fan-in + fan-out)) with
// fan-in the first axis and fan-out the last, exactly the oracle's rule so
// both engines initialize bit-identical weights.
export!(galva_rt_weights(names: *const c_char, sizes: *const c_longlong, count: usize, seed: c_longlong) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    let fan_in = axes.first().map(|a| a.size).unwrap_or(1) as f32;
    let fan_out = axes.last().map(|a| a.size).unwrap_or(1) as f32;
    let scale = (2.0f32 / (fan_in + fan_out)).sqrt();
    let base = match Tensor::randn(axes.clone(), seed as u64) {
        Ok(t) => t,
        Err(e) => fatal(&e.to_string()),
    };
    let scale = match Tensor::scalar(scale) {
        Ok(t) => t,
        Err(e) => fatal(&e.to_string()),
    };
    // One multiplication per element — composed through the engine so both
    // engines initialize bit-identical weights wherever they live.
    match galva_tensor::ops::mul(&base, &scale) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_full(names: *const c_char, sizes: *const c_longlong, count: usize, value: c_double) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    match Tensor::full(axes, value as f32) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_scalar(value: c_double) -> *mut Handle = {
    match Tensor::scalar(value as f32) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// ---------------------------------------------------------------------------
// memory management — the compiled code's discipline
// ---------------------------------------------------------------------------

export!(galva_rt_clone(handle: *const Handle) -> *mut Handle = {
    wrap(rt_tensor!(handle).clone())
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
            let a = rt_tensor!(a);
            let b = rt_tensor!(b);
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
binop!(galva_rt_cmp_lt, cmp_lt);
binop!(galva_rt_cmp_lt_eq, cmp_lt_eq);
binop!(galva_rt_cmp_gt, cmp_gt);
binop!(galva_rt_cmp_gt_eq, cmp_gt_eq);
binop!(galva_rt_cmp_eq, cmp_eq);
binop!(galva_rt_cmp_not_eq, cmp_not_eq);

// ---------------------------------------------------------------------------
// printing — byte-identical to the interpreter's format
// ---------------------------------------------------------------------------

export!(galva_rt_print(handle: *const Handle) -> i32 = {
    let t = rt_tensor!(handle);
    // Printing is the documented crossing — one host copy, in the open.
    let host = t.host_copy().unwrap_or_default();
    if host.len() == 1 {
        println!("{:.4}", host[0]);
    } else {
        let preview: Vec<String> =
            host.iter().take(4).map(|v| format!("{v:.3}")).collect();
        println!("tensor({}) [{}]", t.shape_words(), preview.join(", "));
    }
    0
});

// ---------------------------------------------------------------------------
// small helpers used by the codegen
// ---------------------------------------------------------------------------

export!(galva_rt_write_cstring(text: *const c_char) -> i32 = {
    let text = rt_cstr!(text)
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
    let spec = rt_cstr!(spec)
        .to_str()
        .unwrap_or_else(|_| fatal("axis names are not valid utf-8"));
    if spec.is_empty() {
        Vec::new()
    } else {
        spec.split(',').map(|a| a.to_string()).collect()
    }
}

export!(galva_rt_dot(a: *const Handle, b: *const Handle, spec: *const c_char) -> *mut Handle = {
    let a = rt_tensor!(a);
    let b = rt_tensor!(b);
    match galva_tensor::ops::contract(a, b, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_sum(x: *const Handle, spec: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::sum(x, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_mean(x: *const Handle, spec: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::mean(x, &parse_over(spec)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// conv1d/conv2d — ADR 0010. `same` pads so each output length is
// ceil(n / stride): total padding (ceil(n/s) − 1)·s + k − n per axis, split
// with the extra cell after — asymmetric, as the spec's formula needs. The
// oracle computes these pads identically; a count pads both sides instead.
export!(galva_rt_conv(x: *const Handle, w: *const Handle, over: *const c_char, stride: c_longlong, dilation: c_longlong, same: c_longlong, causal: c_longlong, count: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    let w = rt_tensor!(w);
    let over = rt_cstr!(over)
        .to_str()
        .unwrap_or_else(|_| fatal("conv axis name is not valid utf-8"))
        .to_string();
    let s = (stride.max(1)) as usize;
    let d = (dilation.max(1)) as usize;
    let mut pads: Vec<(usize, usize)> = Vec::new();
    for axis in &w.axes {
        if axis.name == over {
            continue;
        }
        if let Some(xi) = x.axis_index(&axis.name) {
            if causal != 0 {
                // The whole window's span to the past, nothing after —
                // the streaming property (SPEC §6.4, ADR 0026).
                pads.push(((axis.size - 1) * d, 0));
            } else if same != 0 {
                let n = x.axes[xi].size;
                let k = axis.size;
                let out_len = n.div_ceil(s);
                let need = (out_len - 1) * s + k;
                let total = need.saturating_sub(n);
                pads.push((total / 2, total - total / 2));
            } else {
                pads.push((count.max(0) as usize, count.max(0) as usize));
            }
        }
    }
    match galva_tensor::ops::conv(x, w, &over, s, d, &pads) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// upsample — ADR 0026: nearest-neighbour repetition along the named axis,
// the decoder half of the codec spine.
export!(galva_rt_upsample(x: *const Handle, over: *const c_char, factor: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    let over = rt_cstr!(over)
        .to_str()
        .unwrap_or_else(|_| fatal("upsample axis name is not valid utf-8"))
        .to_string();
    match galva_tensor::ops::upsample(x, &over, factor.max(1) as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// melSpectrogram — ADR 0027: the differentiable perceptual frequency axis.
export!(galva_rt_mel_spectrogram(x: *const Handle, window: f64, hop: f64, bands: f64, rate: f64) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::mel_spectrogram(x, window as usize, hop.max(1.0) as usize, bands as usize, rate) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// ---------------------------------------------------------------------------
// autodiff and data — M5 slice 3
// ---------------------------------------------------------------------------

export!(galva_rt_backward(loss: *const Handle) -> i32 = {
    let loss = rt_tensor!(loss);
    match galva_tensor::backward(loss) {
        Ok(()) => 0,
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_grad(x: *const Handle) -> *mut Handle = {
    let x = rt_tensor!(x);
    let borrowed = x.grad.borrow();
    match borrowed.as_ref() {
        Some(g) => {
            // The stored gradient is already a leaf — expose it where it
            // lives rather than round-tripping the bus.
            let leaf = std::rc::Rc::new((**g).clone_leaf());
            drop(borrowed);
            wrap(leaf)
        }
        None => fatal("`.grad` — this tensor has no gradient; backward writes grads on the leaves the loss actually used"),
    }
});

// One gradient-descent step as a fresh leaf — the oracle's exact rule:
// `w - lr * g` elementwise in data order, never part of the graph.
export!(galva_rt_descend(x: *const Handle, lr: c_double) -> *mut Handle = {
    let x = rt_tensor!(x);
    let leaf = {
        let borrowed = x.grad.borrow();
        let grad = match borrowed.as_ref() {
            Some(g) => g,
            None => fatal("`descend` — no gradient here; call `loss.backward()` first"),
        };
        // The oracle's exact arithmetic — lr*g first, then the subtraction —
        // composed through the engine, so the update runs where the weight
        // lives (the scalar promotes, ADR 0017); then detached, because the
        // update never joins the graph.
        let grad_rc = std::rc::Rc::new((**grad).clone_leaf());
        let lr_tensor = match Tensor::scalar(lr as f32) {
            Ok(t) => t,
            Err(e) => fatal(&e.to_string()),
        };
        let scaled = match galva_tensor::ops::mul(&lr_tensor, &grad_rc) {
            Ok(t) => t,
            Err(e) => fatal(&e.to_string()),
        };
        let stepped = match galva_tensor::ops::sub(x, &scaled) {
            Ok(t) => t,
            Err(e) => fatal(&e.to_string()),
        };
        drop(borrowed);
        match stepped.detach_leaf() {
            Ok(t) => t,
            Err(e) => fatal(&e.to_string()),
        }
    };
    wrap(leaf)
});

export!(galva_rt_detach(x: *const Handle) -> *mut Handle = {
    let x = rt_tensor!(x);
    // A leaf copy: the value without the history — the evaluator's exact semantics.
    match x.detach_leaf() {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_zeros_like(x: *const Handle) -> *mut Handle = {
    let x = rt_tensor!(x);
    match Tensor::zeros(x.axes.clone()) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_item(x: *const Handle) -> c_double = {
    let x = rt_tensor!(x);
    if x.len() != 1 {
        fatal("`.item()` needs a single number — this tensor has more");
    }
    // Reading the number out is the explicit, documented crossing.
    match x.host_copy() {
        Ok(host) => host[0] as c_double,
        Err(e) => fatal(&e.to_string()),
    }
});

// `tensor(data, axes:)` — flat row-major data plus the axes spec.
export!(galva_rt_from_data(names: *const c_char, sizes: *const c_longlong, count: usize, data: *const c_double, len: usize) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    let expect: usize = axes.iter().map(|a| a.size).product();
    if expect != len {
        fatal(&format!(
            "the axes describe {expect} values but {len} were given"
        ));
    }
    // SAFETY: the compiler emits `len` contiguous f32 words for the tensor
    // data and the pointer stays valid for the duration of this call.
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
// Lists print in the oracle's `[a, b]` format. The element kind comes from
// compile-time knowledge the runtime cannot recover: 0 int, 1 float
// (bit-cast in the word), 2 bool, 3 tensor, 4 text — and a nested list of
// kind k is 10 + k, so depth-two printing recurses with kind − 10.
fn format_tensor_inline(t: &Tensor) -> String {
    let host = t.host_copy().unwrap_or_default();
    if host.len() == 1 {
        format!("{:.4}", host[0])
    } else {
        let preview: Vec<String> = host.iter().take(4).map(|v| format!("{v:.3}")).collect();
        format!("tensor({}) [{}]", t.shape_words(), preview.join(", "))
    }
}

fn format_list_elems(list: &ListHandle, kind: c_longlong) -> String {
    let borrowed = list.borrow();
    let mut parts = Vec::with_capacity(borrowed.elems.len());
    for word in &borrowed.elems {
        let part = if kind >= 10 {
            let inner = rt_list!(*word as *const ListHandle);
            format!("[{}]", format_list_elems(inner, kind - 10))
        } else {
            match kind {
                0 => format!("{word}"),
                1 => {
                    let mut text = format!("{}", f64::from_bits(*word as u64));
                    if text == "-0" {
                        text = "0".to_string();
                    }
                    text
                }
                2 => format!("{}", *word != 0),
                3 => format_tensor_inline(rt_tensor!(*word as *const Handle)),
                4 => rt_str!(*word as *const StrHandle).to_string(),
                _ => fatal("a list element kind the printer does not know"),
            }
        };
        parts.push(part);
    }
    parts.join(", ")
}

export!(galva_rt_print_list(handle: *const ListHandle, kind: c_longlong) -> i32 = {
    let list = rt_list!(handle);
    println!("[{}]", format_list_elems(list, kind));
    0
});

// Objects print in the oracle's `{ k: v, k: v }` format. The kinds descriptor
// is compile-time knowledge the runtime cannot recover: one block per object
// shape — [count, kind_0, …] — kind codes are the list protocol extended:
// negative -n is a nested object whose descriptor block starts at kinds[n],
// 30 a function (`<function>`), 31 a layer instance (`<layer instance>`),
// 32 a chain placeholder, 33 none, and 1000 + n a chain of n blocks.
fn format_obj_elems(obj: &ObjHandle, kinds: &[c_longlong], base: usize, depth: usize) -> String {
    let borrowed = obj.borrow();
    let count = kinds.get(base).copied().unwrap_or(0) as usize;
    let mut parts = Vec::with_capacity(borrowed.len());
    for (i, (key, word, tag, aux)) in borrowed.iter().enumerate() {
        // Members beyond the declared shape cannot happen — compiled objects have
        // fixed keys — but a garbage index must degrade to the tag fallback,
        // never to a bogus descriptor offset.
        let kind = kinds.get(base + 1 + i).copied().unwrap_or(-i64::MAX);
        let part = if kind < 0 && kind > -i64::MAX && depth < 8 {
            let nested = (-kind) as usize;
            format!(
                "{{ {} }}",
                format_obj_elems(rt_obj!(*word as *const ObjHandle), kinds, nested, depth + 1,)
            )
        } else if kind < 0 && kind > -i64::MAX {
            "<object>".to_string()
        } else {
            match kind {
                0 => format!("{word}"),
                1 => {
                    let mut text = format!("{}", f64::from_bits(*word as u64));
                    if text == "-0" {
                        text = "0".to_string();
                    }
                    text
                }
                2 => format!("{}", *word != 0),
                3 => format_tensor_inline(rt_tensor!(*word as *const Handle)),
                4 => rt_str!(*word as *const StrHandle).to_string(),
                30 => "<function>".to_string(),
                31 => "<layer instance>".to_string(),
                32 => "<chain>".to_string(),
                33 => "none".to_string(),
                1000..=i64::MAX => format!("<chain of {} block(s)>", kind - 1000),
                10..=29 => {
                    let inner = rt_list!(*word as *const ListHandle);
                    format!("[{}]", format_list_elems(inner, kind - 10))
                }
                _ => {
                    // A member whose compile-time kind never reached the
                    // descriptor: fall back on the runtime tag, which still
                    // distinguishes handles from plain words.
                    match *tag {
                        1 => format_tensor_inline(rt_tensor!(*word as *const Handle)),
                        2 => {
                            let inner = rt_list!(*word as *const ListHandle);
                            format!("[{}]", format_list_elems(inner, *aux))
                        }
                        3 => rt_str!(*word as *const StrHandle).to_string(),
                        4 => "<object>".to_string(),
                        _ => format!("{word}"),
                    }
                }
            }
        };
        parts.push(format!("{key}: {part}"));
    }
    let _ = count;
    parts.join(", ")
}

export!(galva_rt_print_object(handle: *const ObjHandle, kinds: *const c_longlong, kinds_len: c_longlong) -> i32 = {
    let obj = rt_obj!(handle);
    if kinds_len <= 0 {
        fatal("object kind descriptor is empty — internal compiler error");
    }
    // SAFETY: the compiler passes the static descriptor array it emitted for
    // this object shape and `kinds_len` is exactly that array's length; nested
    // descriptor offsets inside it are therefore in bounds by construction.
    let kinds = unsafe { std::slice::from_raw_parts(kinds, kinds_len as usize) };
    println!("{{ {} }}", format_obj_elems(obj, kinds, 0, 0));
    0
});

export!(galva_rt_print_f64(v: c_double) -> i32 = {
    let mut text = format!("{v}");
    if text == "-0" {
        text = "0".to_string();
    }
    println!("{text}");
    0
});

// ---------------------------------------------------------------------------
// the math vocabulary — M5 slice 4
// ---------------------------------------------------------------------------

macro_rules! unary {
    ($name:ident, $method:ident) => {
        export!($name(x: *const Handle) -> *mut Handle = {
            let x = rt_tensor!(x);
            match galva_tensor::ops::$method(x) {
                Ok(t) => wrap(t),
                Err(e) => fatal(&e.to_string()),
            }
        });
    };
}

unary!(galva_rt_exp, exp);
unary!(galva_rt_log, log);
unary!(galva_rt_sqrt, sqrt);
unary!(galva_rt_abs, abs);
unary!(galva_rt_tanh, tanh);
unary!(galva_rt_relu, relu);
unary!(galva_rt_sigmoid, sigmoid);
unary!(galva_rt_neg, neg);
unary!(galva_rt_sin, sin);
unary!(galva_rt_cos, cos);

// `concat(x, y, over)` — the axis exists in both, every other axis matches
// by name and size; galva-tensor carries the rule, both engines share it.
export!(galva_rt_concat(x: *const Handle, y: *const Handle, over: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    let y = rt_tensor!(y);
    match galva_tensor::ops::concat(x, y, &parse_one(over)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// `int(text)` — the oracle's conversion: trimmed, plain base-ten, the same
// message when the text is not a whole number.
export!(galva_rt_text_to_int(text: *const StrHandle) -> c_longlong = {
    let text = rt_str!(text);
    let trimmed = text.trim();
    match trimmed.parse::<i64>() {
        Ok(i) => i,
        Err(_) => fatal(&format!("`{trimmed}` is not a whole number")),
    }
});

/// One axis name as a string — `over` for single-axis ops.
fn parse_one(spec: *const c_char) -> String {
    rt_cstr!(spec)
        .to_str()
        .unwrap_or_else(|_| fatal("axis name is not valid utf-8"))
        .to_string()
}

export!(galva_rt_pow_base(base: c_double, x: *const Handle) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::pow_base(base as f32, x) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_pow_const(x: *const Handle, exponent: c_double) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::pow_const(x, exponent as f32) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_softmax(x: *const Handle, over: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::softmax(x, &parse_one(over)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_argmax(x: *const Handle, over: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::argmax(x, &parse_one(over)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_gather(x: *const Handle, indices: *const Handle, over: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    let indices = rt_tensor!(indices);
    match galva_tensor::ops::gather(x, indices, &parse_one(over)) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// crossEntropy(logits, targets) — the classes axis is the one axis the logits
// have and the targets do not, exactly the evaluator's rule.
export!(galva_rt_cross_entropy(logits: *const Handle, targets: *const Handle) -> *mut Handle = {
    let logits = rt_tensor!(logits);
    let targets = rt_tensor!(targets);
    let missing: Vec<String> = logits
        .axes
        .iter()
        .filter(|a| targets.axis(&a.name).is_none())
        .map(|a| a.name.clone())
        .collect();
    if missing.len() != 1 {
        fatal("cannot tell which axis holds the class scores — the logits should have exactly one axis the targets lack");
    }
    match galva_tensor::ops::cross_entropy(logits, targets, &missing[0]) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// adamFused(p, m, v, lrT) — one Adam step, fused in the engine: bit-identical
// to the unfused composition, one kernel instead of twelve on device. Returns
// the [pNext, mNext, vNext] list exactly as std's adam() contract requires.
export!(galva_rt_adam_fused(p: *const Handle, m: *const Handle, v: *const Handle, lr: c_double) -> *mut ListHandle = {
    let p = rt_tensor!(p);
    let m = rt_tensor!(m);
    let v = rt_tensor!(v);
    match galva_tensor::adam::adam_step(p, m, v, lr, 0.9, 0.999, 1e-8) {
        Ok((pn, mn, vn)) => {
            let elems = vec![
                wrap(pn) as c_longlong,
                wrap(mn) as c_longlong,
                wrap(vn) as c_longlong,
            ];
            wrap_list(Rc::new(std::cell::RefCell::new(NativeList { elems, elem_tag: 1 })))
        }
        Err(e) => fatal(&e.to_string()),
    }
});

// rename — pairs come comma-joined as "from:to,from:to"; names are
// compile-time literals in Galva source.
export!(galva_rt_rename(x: *const Handle, spec: *const c_char) -> *mut Handle = {
    let x = rt_tensor!(x);
    let spec = parse_one(spec);
    let mut pairs = Vec::new();
    for pair in spec.split(',') {
        let Some((from, to)) = pair.split_once(':') else {
            fatal("rename spec is malformed — internal compiler error");
        };
        pairs.push((from.to_string(), to.to_string()));
    }
    match x.rename(&pairs) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// split(axis, into: [heads, headDim]) — the axis name is a compile-time
// literal, the into axes are name+size pairs like constructor axes.
export!(galva_rt_split(x: *const Handle, axis: *const c_char, names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let x = rt_tensor!(x);
    let into = rt_axes!(names, sizes, count);
    match galva_tensor::ops::split_axis(x, &parse_one(axis), into) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// batched/shuffled — data loading, not algebra. The permutation and tail
// rules live in galva-tensor::data, shared with the interpreter by construction.
export!(galva_rt_batched(x: *const Handle, n: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    if n <= 0 {
        fatal("`batched` needs a positive count, like `x.batched(32)`");
    }
    match galva_tensor::data::batched(x, n as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_shuffled(x: *const Handle, seed: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::data::shuffled(x, seed as u64) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_zero_grad(x: *const Handle) -> i32 = {
    let x = rt_tensor!(x);
    *x.grad.borrow_mut() = None;
    0
});

export!(galva_rt_shape(x: *const Handle) -> *mut StrHandle = {
    let x = rt_tensor!(x);
    wrap_str(Rc::new(x.shape_words()))
});

export!(galva_rt_images(path_handle: *const StrHandle) -> *mut Handle = {
    let path = rt_str!(path_handle).clone();
    match galva_tensor::data::images(path.as_str()) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_audio(path_handle: *const StrHandle) -> *mut Handle = {
    let path = rt_str!(path_handle).clone();
    match galva_tensor::data::audio(path.as_str()) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_spectrogram(x: *const Handle, window: c_longlong, hop: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    match galva_tensor::ops::spectrogram(x, window.max(0) as usize, hop.max(0) as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_narrow(x: *const Handle, over: *const c_char, start: c_longlong, len: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    if start < 0 || len < 0 {
        fatal("`narrow` needs non-negative start and length");
    }
    match galva_tensor::ops::narrow(x, &parse_one(over), start as usize, len as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// The `train` batch machinery — the leading axis is runtime information, so
// the compiled loop cannot name it at compile time. The oracle's checks move
// here with their messages: the sizes must agree, the count comes back.
export!(galva_rt_train_batches(input: *const Handle, target: *const Handle, epochs: c_longlong) -> c_longlong = {
    if epochs < 1 {
        fatal("`epochs:` is a positive count");
    }
    let input = rt_tensor!(input);
    let target = rt_tensor!(target);
    let Some(lead) = input.axes.first() else {
        fatal("the input has no batch axis");
    };
    if target.axes.first().map(|a| a.size) != Some(lead.size) {
        fatal("input and target must share their leading batch axis — sizes disagree");
    }
    lead.size as c_longlong
});

// Narrow on the leading axis, whichever it is — the batch slice of `train`.
export!(galva_rt_narrow0(x: *const Handle, start: c_longlong, len: c_longlong) -> *mut Handle = {
    let x = rt_tensor!(x);
    let Some(lead) = x.axes.first() else {
        fatal("the input has no batch axis");
    };
    let name = lead.name.clone();
    match galva_tensor::ops::narrow(x, &name, start as usize, len as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_iota(names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    if axes.len() != 1 {
        fatal("`iota` takes exactly one axis");
    }
    match galva_tensor::ops::iota(axes[0].clone()) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_causal_mask(size: c_longlong) -> *mut Handle = {
    if size < 0 {
        fatal("`causalMask` needs a non-negative size");
    }
    match galva_tensor::ops::causal_mask(size as usize, size as usize) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// Scalar helpers — the compiled scalar forms of the math builtins and `**`.
// Rust computes them with the same libm the interpreter uses, so results
// match bit for bit.
macro_rules! f64unary {
    ($name:ident, $method:ident) => {
        export!($name(v: c_double) -> c_double = { v.$method() });
    };
}

f64unary!(galva_rt_sqrt_f64, sqrt);
f64unary!(galva_rt_exp_f64, exp);
f64unary!(galva_rt_log_f64, ln);
f64unary!(galva_rt_tanh_f64, tanh);

export!(galva_rt_sigmoid_f64(v: c_double) -> c_double = {
    1.0 / (1.0 + (-v).exp())
});

export!(galva_rt_relu_f64(v: c_double) -> c_double = {
    if v > 0.0 { v } else { 0.0 }
});

export!(galva_rt_pow_f64(base: c_double, exponent: c_double) -> c_double = {
    base.powf(exponent)
});

// int ** int — the evaluator's exact rule: exponent in 0..=63, checked
// arithmetic, overflow is an error in words.
export!(galva_rt_powi(base: c_longlong, exponent: c_longlong) -> c_longlong = {
    if !(0..=63).contains(&exponent) {
        fatal(&format!("{base} ** {exponent} — a whole-number exponent must be between 0 and 63"));
    }
    match base.checked_pow(exponent as u32) {
        Some(v) => v,
        None => fatal(&format!("{base} ** {exponent} overflows a whole number")),
    }
});

// Scalar printing — ALL output goes through Rust's stdout so tensor and
// scalar prints never interleave across two buffers (libc printf orders
// differently when piped).
export!(galva_rt_print_i64(v: c_longlong) -> i32 = {
    println!("{v}");
    0
});

export!(galva_rt_print_cstr(text: *const c_char) -> i32 = {
    let text = rt_cstr!(text)
        .to_str()
        .unwrap_or_else(|_| fatal("string is not valid utf-8"));
    println!("{text}");
    0
});

// ---------------------------------------------------------------------------
// lists — M5 slice 5
// ---------------------------------------------------------------------------
//
// A list is a reference type, exactly like the interpreter's
// Rc<RefCell<Vec<Value>>>: handles clone the reference, mutation through
// `push` is visible through every alias. Elements cross as i64 words in the
// compiler's uniform representation — tensors as handle pointers, ints and
// bools as-is, floats bitcast. The element type is compile-time knowledge;
// the runtime sees only words.
//
// Ownership discipline, mirroring the tensor rules:
// - pushing a tensor clones the element handle — the list owns that clone;
// - reading an element hands out a fresh clone — the caller owns it;
// - dropping the list's last handle drops every element handle it owns.

pub struct NativeList {
    elems: Vec<c_longlong>,
    /// What the words are — compile-time type knowledge frozen at creation:
    /// 0 scalars (no ownership), 1 tensor handles, 2 string handles,
    /// 3 list handles (which carry their own tag, so drops recurse).
    elem_tag: c_longlong,
}

type ListHandle = Rc<std::cell::RefCell<NativeList>>;

unsafe fn read_list<'a>(handle: *const ListHandle) -> &'a ListHandle {
    // SAFETY: same contract as tensor handles — produced by this runtime,
    // valid until galva_rt_list_drop, never used after.
    unsafe { &*handle }
}

fn wrap_list(list: ListHandle) -> *mut ListHandle {
    Box::into_raw(Box::new(list))
}

export!(galva_rt_list_new() -> *mut ListHandle = {
    wrap_list(Rc::new(std::cell::RefCell::new(NativeList {
        elems: Vec::new(),
        elem_tag: 0,
    })))
});

export!(galva_rt_list_clone(handle: *const ListHandle) -> *mut ListHandle = {
    wrap_list(rt_list!(handle).clone())
});

// Drop one handle. `elem_tag` tells what the words are — compile-time type
// knowledge passed as a tag, because the runtime cannot tell words apart on
// its own: 0 scalars (no ownership), 1 tensor handles, 2 string handles.
export!(galva_rt_list_drop(handle: *mut ListHandle, _elem_tag: c_longlong) -> i32 = {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: produced by wrap_list exactly once per live handle.
    let rc = unsafe { Box::from_raw(handle) };
    if Rc::strong_count(&rc) == 1 {
        let elem_tag = rc.borrow().elem_tag;
        for word in &rc.borrow().elems {
            if elem_tag == 1 {
                let ptr = *word as *mut Handle;
                if !ptr.is_null() {
                    // SAFETY: every tensor element in a list is a live owned clone.
                    drop(unsafe { Box::from_raw(ptr) });
                }
            } else if elem_tag == 2 {
                let ptr = *word as *mut StrHandle;
                if !ptr.is_null() {
                    // SAFETY: every string element in a list is a live owned clone.
                    drop(unsafe { Box::from_raw(ptr) });
                }
            } else if elem_tag == 3 {
                // A nested list carries its own element tag — the drop
                // recurses with no compile-time knowledge needed.
                // SAFETY: every list element in a list is a live owned clone.
                unsafe { galva_rt_list_drop(*word as *mut ListHandle, 0) };
            } else if elem_tag == 4 {
                // Object handles — chain elements are layer instances, the
                // same store underneath (ADR 0004).
                // SAFETY: every object element in a list is a live owned clone.
                unsafe { galva_rt_obj_drop(*word as *mut ObjHandle) };
            }
        }
    }
    drop(rc);
    0
});

// Push one word. For tensor elements the word is a handle the runtime clones
// first — the list owns the clone, the caller keeps its own handle.
export!(galva_rt_list_push(handle: *const ListHandle, word: c_longlong, elem_tag: c_longlong) -> i32 = {
    let list = rt_list!(handle);
    let word = if elem_tag == 1 {
        let tensor = rt_tensor!(word as *const Handle);
        wrap(tensor.clone()) as c_longlong
    } else if elem_tag == 2 {
        let text = rt_str!(word as *const StrHandle);
        wrap_str(text.clone()) as c_longlong
    } else if elem_tag == 3 {
        wrap_list(rt_list!(word as *const ListHandle).clone()) as c_longlong
    } else if elem_tag == 4 {
        wrap_obj(rt_obj!(word as *const ObjHandle).clone()) as c_longlong
    } else {
        word
    };
    let mut borrowed = list.borrow_mut();
    if borrowed.elems.is_empty() {
        borrowed.elem_tag = elem_tag;
    }
    borrowed.elems.push(word);
    0
});

// Read one element — tensor elements come out as fresh owned clones.
export!(galva_rt_list_get(handle: *const ListHandle, index: c_longlong, elem_tag: c_longlong) -> c_longlong = {
    let list = rt_list!(handle);
    let borrowed = list.borrow();
    let len = borrowed.elems.len() as c_longlong;
    if index < 0 || index >= len {
        fatal(&format!("index {index} is outside a list of {len}"));
    }
    let word = borrowed.elems[index as usize];
    if elem_tag == 1 {
        let tensor = rt_tensor!(word as *const Handle);
        wrap(tensor.clone()) as c_longlong
    } else if elem_tag == 2 {
        let text = rt_str!(word as *const StrHandle);
        wrap_str(text.clone()) as c_longlong
    } else if elem_tag == 3 {
        wrap_list(rt_list!(word as *const ListHandle).clone()) as c_longlong
    } else if elem_tag == 4 {
        wrap_obj(rt_obj!(word as *const ObjHandle).clone()) as c_longlong
    } else {
        word
    }
});

// Write one element — the list owns a clone of the incoming reference value,
// the replaced word drops exactly once: the same discipline as object member
// writes, because it is the same ownership fact.
export!(galva_rt_list_set(handle: *const ListHandle, index: c_longlong, word: c_longlong, elem_tag: c_longlong) -> i32 = {
    let list = rt_list!(handle);
    let word = if elem_tag == 1 {
        let tensor = rt_tensor!(word as *const Handle);
        wrap(tensor.clone()) as c_longlong
    } else if elem_tag == 2 {
        let text = rt_str!(word as *const StrHandle);
        wrap_str(text.clone()) as c_longlong
    } else if elem_tag == 3 {
        wrap_list(rt_list!(word as *const ListHandle).clone()) as c_longlong
    } else if elem_tag == 4 {
        wrap_obj(rt_obj!(word as *const ObjHandle).clone()) as c_longlong
    } else {
        word
    };
    let mut borrowed = list.borrow_mut();
    let len = borrowed.elems.len() as c_longlong;
    if index < 0 || index >= len {
        fatal(&format!("index {index} is outside a list of {len}"));
    }
    let old = borrowed.elems[index as usize];
    let old_tag = borrowed.elem_tag;
    if old_tag == 1 {
        let ptr = old as *mut Handle;
        if !ptr.is_null() {
            // SAFETY: the element being replaced is a live owned clone.
            drop(unsafe { Box::from_raw(ptr) });
        }
    } else if old_tag == 2 {
        let ptr = old as *mut StrHandle;
        if !ptr.is_null() {
            // SAFETY: the element being replaced is a live owned clone.
            drop(unsafe { Box::from_raw(ptr) });
        }
    } else if old_tag == 3 {
        // SAFETY: the element being replaced is a live owned clone.
        unsafe { galva_rt_list_drop(old as *mut ListHandle, 0) };
    } else if old_tag == 4 {
        // SAFETY: the element being replaced is a live owned clone.
        unsafe { galva_rt_obj_drop(old as *mut ObjHandle) };
    }
    borrowed.elems[index as usize] = word;
    0
});

export!(galva_rt_list_len(handle: *const ListHandle) -> c_longlong = {
    let list = rt_list!(handle);
    list.borrow().elems.len() as c_longlong
});

// ---------------------------------------------------------------------------
// strings — M5 slice 6
// ---------------------------------------------------------------------------
//
// Strings are immutable reference values — Rc<String>, the same handle
// discipline as tensors and lists. Formatting mirrors the scalar print
// rules exactly, because interpolation renders values the way print does.

type StrHandle = Rc<String>;

unsafe fn read_str<'a>(handle: *const StrHandle) -> &'a StrHandle {
    // SAFETY: same contract as every runtime handle — produced here, valid
    // until galva_rt_str_drop, never used after.
    unsafe { &*handle }
}

fn wrap_str(text: StrHandle) -> *mut StrHandle {
    Box::into_raw(Box::new(text))
}

export!(galva_rt_str_new(bytes: *const c_char, len: c_longlong) -> *mut StrHandle = {
    if bytes.is_null() || len < 0 {
        fatal("string creation received a bad buffer");
    }
    // SAFETY: the compiler passes a static byte string of exactly len bytes.
    let slice = unsafe { std::slice::from_raw_parts(bytes as *const u8, len as usize) };
    let text = String::from_utf8_lossy(slice).into_owned();
    wrap_str(Rc::new(text))
});

export!(galva_rt_str_clone(handle: *const StrHandle) -> *mut StrHandle = {
    wrap_str(rt_str!(handle).clone())
});

export!(galva_rt_str_drop(handle: *mut StrHandle) -> i32 = {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: produced by wrap_str exactly once per live handle.
    drop(unsafe { Box::from_raw(handle) });
    0
});

// `len` of text counts characters, never bytes — the oracle's rule.
export!(galva_rt_str_len(handle: *const StrHandle) -> c_longlong = {
    rt_str!(handle).chars().count() as c_longlong
});

export!(galva_rt_str_print(handle: *const StrHandle) -> i32 = {
    println!("{}", rt_str!(handle).as_str());
    0
});

export!(galva_rt_str_concat(a: *const StrHandle, b: *const StrHandle) -> *mut StrHandle = {
    let mut out = rt_str!(a).as_str().to_string();
    out.push_str(rt_str!(b).as_str());
    wrap_str(Rc::new(out))
});

fn fmt_float(v: f64) -> String {
    let mut text = format!("{v}");
    if text == "-0" {
        text = "0".to_string();
    }
    text
}

export!(galva_rt_str_from_i64(v: c_longlong) -> *mut StrHandle = {
    wrap_str(Rc::new(format!("{v}")))
});

export!(galva_rt_str_from_f64(v: c_double) -> *mut StrHandle = {
    wrap_str(Rc::new(fmt_float(v)))
});

export!(galva_rt_str_from_bool(v: c_longlong) -> *mut StrHandle = {
    wrap_str(Rc::new(if v != 0 { "true" } else { "false" }.to_string()))
});

// Tensor formatting mirrors print exactly: single values bare, larger
// tensors as shape plus preview.
export!(galva_rt_str_from_tensor(handle: *const Handle) -> *mut StrHandle = {
    let t = rt_tensor!(handle);
    let host = t.host_copy().unwrap_or_default();
    let text = if host.len() == 1 {
        format!("{:.4}", host[0])
    } else {
        let preview: Vec<String> =
            host.iter().take(4).map(|v| format!("{v:.3}")).collect();
        format!("tensor({}) [{}]", t.shape_words(), preview.join(", "))
    };
    wrap_str(Rc::new(text))
});

// List interpolation is the printer's exact formatting, returned as text
// instead of written to stdout.
export!(galva_rt_str_from_list(handle: *const ListHandle, kind: c_longlong) -> *mut StrHandle = {
    let list = rt_list!(handle);
    wrap_str(Rc::new(format!("[{}]", format_list_elems(list, kind))))
});

// ---------------------------------------------------------------------------
// objects and the corpus builtins — M5 slice 7
// ---------------------------------------------------------------------------
//
// An object is a reference type of named, tagged words. The tag tells the
// runtime which elements are handles it owns on drop — the same discipline
// as lists, but heterogeneous. Tags: 0 plain word, 1 tensor, 2 list, 3 string.

// Entries: (key, word, tag, aux) — aux is the element tag when tag is 2 (a list).
type ObjHandle = Rc<std::cell::RefCell<Vec<(String, c_longlong, c_longlong, c_longlong)>>>;

unsafe fn read_obj<'a>(handle: *const ObjHandle) -> &'a ObjHandle {
    // SAFETY: same contract as every runtime handle.
    unsafe { &*handle }
}

fn wrap_obj(obj: ObjHandle) -> *mut ObjHandle {
    Box::into_raw(Box::new(obj))
}

export!(galva_rt_obj_new() -> *mut ObjHandle = {
    wrap_obj(Rc::new(std::cell::RefCell::new(Vec::new())))
});

export!(galva_rt_obj_clone(handle: *const ObjHandle) -> *mut ObjHandle = {
    wrap_obj(rt_obj!(handle).clone())
});

// Insert or replace a key. Tensor elements are cloned — the object owns the
// clone, the caller keeps its own handle.
export!(galva_rt_obj_set(handle: *const ObjHandle, key: *const c_char, word: c_longlong, tag: c_longlong, aux: c_longlong) -> i32 = {
    let obj = rt_obj!(handle);
    let key = rt_cstr!(key)
        .to_str()
        .unwrap_or_else(|_| fatal("object key is not valid utf-8"))
        .to_string();
    // The object owns a clone of every reference value — the caller keeps
    // its own handle, the same discipline as list pushes.
    let word = if tag == 1 {
        let tensor = rt_tensor!(word as *const Handle);
        wrap(tensor.clone()) as c_longlong
    } else if tag == 2 {
        let list = rt_list!(word as *const ListHandle);
        wrap_list(list.clone()) as c_longlong
    } else if tag == 3 {
        let text = rt_str!(word as *const StrHandle);
        wrap_str(text.clone()) as c_longlong
    } else if tag == 4 {
        // Object handles — layer instances are the same store underneath, so
        // one tag covers both (ADR 0004).
        wrap_obj(rt_obj!(word as *const ObjHandle).clone()) as c_longlong
    } else {
        word
    };
    let mut entries = obj.borrow_mut();
    // Replacing a key drops the previous reference value exactly once.
    if let Some(entry) = entries.iter_mut().find(|(k, _, _, _)| *k == key) {
        drop_obj_word(entry.1, entry.2, entry.3);
        entry.1 = word;
        entry.2 = tag;
        entry.3 = aux;
    } else {
        entries.push((key, word, tag, aux));
    }
    0
});

// Drop one owned object element word, tagged: 1 tensor, 2 list (aux is its
// element tag), 3 string. Plain words carry no ownership.
fn drop_obj_word(word: c_longlong, tag: c_longlong, aux: c_longlong) {
    if tag == 1 {
        let ptr = word as *mut Handle;
        if !ptr.is_null() {
            // SAFETY: tensor elements in objects are live owned clones.
            drop(unsafe { Box::from_raw(ptr) });
        }
    } else if tag == 2 {
        let ptr = word as *mut ListHandle;
        if !ptr.is_null() {
            // SAFETY: list elements in objects are live owned clones.
            unsafe { galva_rt_list_drop(ptr, aux) };
        }
    } else if tag == 3 {
        let ptr = word as *mut StrHandle;
        if !ptr.is_null() {
            // SAFETY: string elements in objects are live owned clones.
            drop(unsafe { Box::from_raw(ptr) });
        }
    } else if tag == 4 {
        let ptr = word as *mut ObjHandle;
        if !ptr.is_null() {
            // SAFETY: object elements in objects are live owned clones.
            unsafe { galva_rt_obj_drop(ptr) };
        }
    }
}

// Read a key — reference elements come out as fresh owned clones. A missing
// key is a hard error in words, like every runtime contract violation.
export!(galva_rt_obj_get(handle: *const ObjHandle, key: *const c_char) -> c_longlong = {
    let obj = rt_obj!(handle);
    let key = rt_cstr!(key)
        .to_str()
        .unwrap_or_else(|_| fatal("object key is not valid utf-8"));
    let entries = obj.borrow();
    let Some((_, word, tag, _)) = entries.iter().find(|(k, _, _, _)| k == key) else {
        fatal(&format!("object has no key `{key}`"));
    };
    if *tag == 1 {
        let tensor = rt_tensor!(*word as *const Handle);
        wrap(tensor.clone()) as c_longlong
    } else if *tag == 2 {
        let list = rt_list!(*word as *const ListHandle);
        wrap_list(list.clone()) as c_longlong
    } else if *tag == 3 {
        let text = rt_str!(*word as *const StrHandle);
        wrap_str(text.clone()) as c_longlong
    } else if *tag == 4 {
        wrap_obj(rt_obj!(*word as *const ObjHandle).clone()) as c_longlong
    } else {
        *word
    }
});

// `len` of an object is its member count — the oracle's rule.
export!(galva_rt_obj_len(handle: *const ObjHandle) -> c_longlong = {
    rt_obj!(handle).borrow().len() as c_longlong
});

export!(galva_rt_obj_drop(handle: *mut ObjHandle) -> i32 = {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: produced by wrap_obj exactly once per live handle.
    let rc = unsafe { Box::from_raw(handle) };
    if Rc::strong_count(&rc) == 1 {
        for (_, word, tag, aux) in rc.borrow().iter() {
            drop_obj_word(*word, *tag, *aux);
        }
    }
    drop(rc);
    0
});

// charTokens(path) — the corpus builtin. The vocabulary is the sorted set of
// characters of the file, exactly like the interpreter; ids are the index of
// each character in that vocabulary. Returns an object {tokens, vocab}.
// tensor(list, axes:) — the data comes from a compiled list of numbers.
// elem_tag: 0 int words, 1 float-bitcast words.
export!(galva_rt_tensor_from_list(list_handle: *const ListHandle, elem_tag: c_longlong, names: *const c_char, sizes: *const c_longlong, count: usize) -> *mut Handle = {
    let axes = rt_axes!(names, sizes, count);
    let list = rt_list!(list_handle);
    let borrowed = list.borrow();
    let expect: usize = axes.iter().map(|a| a.size).product();
    if expect != borrowed.elems.len() {
        fatal(&format!(
            "the axes describe {expect} values but the list holds {}",
            borrowed.elems.len()
        ));
    }
    let raw: Vec<f32> = borrowed
        .elems
        .iter()
        .map(|word| {
            if elem_tag == 1 {
                f64::from_bits(*word as u64) as f32
            } else {
                *word as f32
            }
        })
        .collect();
    match Tensor::from_data(axes, raw) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// accuracy(logits, targets) — the class axis is the one logits axis missing
// from targets; argmax over it per cell, ids compared exactly, fraction as a
// float word bitcast like every float builtin.
export!(galva_rt_accuracy(logits_handle: *const Handle, targets_handle: *const Handle) -> c_longlong = {
    let logits = rt_tensor!(logits_handle);
    let targets = rt_tensor!(targets_handle);
    let missing: Vec<usize> = logits
        .axes
        .iter()
        .enumerate()
        .filter(|(_, a)| targets.axes.iter().all(|t| t.name != a.name))
        .map(|(i, _)| i)
        .collect();
    if missing.len() != 1 {
        fatal("cannot tell which axis holds the class scores");
    }
    let pos = missing[0];
    let size = logits.axes[pos].size;
    let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
    let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
    let cells = outer * inner;
    if targets.len() != cells {
        fatal("targets and logits disagree on the number of examples");
    }
    // Reporting, not arithmetic — the explicit crossings, once per call.
    let logits_host = match logits.host_copy() {
        Ok(h) => h,
        Err(e) => fatal(&e.to_string()),
    };
    let targets_host = match targets.host_copy() {
        Ok(h) => h,
        Err(e) => fatal(&e.to_string()),
    };
    let mut correct = 0usize;
    for (cell, target) in targets_host.iter().enumerate() {
        let o = cell / inner;
        let i = cell % inner;
        let base = (o * size) * inner + i;
        let mut best = 0usize;
        let mut bestv = f32::NEG_INFINITY;
        for c in 0..size {
            let v = logits_host[base + c * inner];
            if v > bestv {
                bestv = v;
                best = c;
            }
        }
        if *target as usize == best {
            correct += 1;
        }
    }
    ((correct as f64 / cells as f64).to_bits()) as c_longlong
});

// idxImages/idxLabels — uncompressed IDX files, exactly the interpreter's
// parsing: big-endian dimensions, pixels normalized to 0..1 for images,
// raw ids for labels. Axes are `examples` x `pixels` and `examples`.
export!(galva_rt_idx_images(path_handle: *const StrHandle) -> *mut Handle = {
    let path = rt_str!(path_handle).clone();
    let bytes = std::fs::read(path.as_str())
        .unwrap_or_else(|e| fatal(&format!("cannot read `{}`: {e}", path.as_str())));
    if bytes.len() < 16 || bytes[0..4] != [0, 0, 0x08, 0x03] {
        fatal("not an IDX image file (bad magic number)");
    }
    let count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let rows = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let cols = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let pixels = rows * cols;
    if bytes.len() < 16 + count * pixels {
        fatal("IDX image file is truncated");
    }
    let data: Vec<f32> = bytes[16..16 + count * pixels]
        .iter()
        .map(|b| *b as f32 / 255.0)
        .collect();
    match Tensor::from_data(
        vec![Axis::new("examples", count), Axis::new("pixels", pixels)],
        data,
    ) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_idx_labels(path_handle: *const StrHandle) -> *mut Handle = {
    let path = rt_str!(path_handle).clone();
    let bytes = std::fs::read(path.as_str())
        .unwrap_or_else(|e| fatal(&format!("cannot read `{}`: {e}", path.as_str())));
    if bytes.len() < 8 || bytes[0..4] != [0, 0, 0x08, 0x01] {
        fatal("not an IDX label file (bad magic number)");
    }
    let count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if bytes.len() < 8 + count {
        fatal("IDX label file is truncated");
    }
    let data: Vec<f32> = bytes[8..8 + count].iter().map(|b| *b as f32).collect();
    match Tensor::from_data(vec![Axis::new("examples", count)], data) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

// text(path) — the corpus as one character-id stream on the `tokens` axis
// (SPEC §6.5). The oracle's exact rule: every file of the glob gets the
// deterministic sorted-character vocabulary of its own contents, ids
// concatenated in sorted file order.
export!(galva_rt_text_corpus(path_handle: *const StrHandle) -> *mut Handle = {
    let path = rt_str!(path_handle).clone();
    let mut ids: Vec<f32> = Vec::new();
    for one in expand_glob_rt(path.as_str()) {
        let text = std::fs::read_to_string(&one)
            .unwrap_or_else(|e| fatal(&format!("cannot read `{one}`: {e}")));
        let mut vocab: Vec<char> = text.chars().collect();
        vocab.sort_unstable();
        vocab.dedup();
        for ch in text.chars() {
            let idx = vocab.iter().position(|v| *v == ch).unwrap_or(0);
            ids.push(idx as f32);
        }
    }
    let len = ids.len();
    match Tensor::from_data(vec![Axis::new("tokens", len)], ids) {
        Ok(t) => wrap(t),
        Err(e) => fatal(&e.to_string()),
    }
});

export!(galva_rt_char_tokens(path_handle: *const StrHandle) -> *mut ObjHandle = {
    let path = rt_str!(path_handle).clone();
    let text = std::fs::read_to_string(path.as_str())
        .unwrap_or_else(|e| fatal(&format!("cannot read `{}`: {e}", path.as_str())));
    let mut chars: Vec<char> = text.chars().collect();
    let mut vocab: Vec<char> = chars.clone();
    vocab.sort_unstable();
    vocab.dedup();
    let ids: Vec<f32> = chars
        .drain(..)
        .map(|c| vocab.iter().position(|v| *v == c).unwrap_or(0) as f32)
        .collect();
    let len = ids.len();
    let tensor = Tensor::from_data(vec![Axis::new("positions", len)], ids)
        .unwrap_or_else(|e| fatal(&format!("charTokens tensor: {}", e.0)));
    let obj = Rc::new(std::cell::RefCell::new(Vec::new()));
    let handle = wrap_obj(obj);
    let tokens_key = CString::new("tokens").unwrap_or_else(|_| fatal("static key"));
    let vocab_key = CString::new("vocab").unwrap_or_else(|_| fatal("static key"));
    // SAFETY: handle is a live object produced above; keys are valid C strings.
    unsafe {
        galva_rt_obj_set(handle, tokens_key.as_ptr(), wrap(tensor) as c_longlong, 1, 0);
        galva_rt_obj_set(handle, vocab_key.as_ptr(), vocab.len() as c_longlong, 0, 0);
    }
    handle
});

// detokenize(ids, path) — ids back to text with the same vocabulary rule.
export!(galva_rt_detokenize(ids_handle: *const Handle, path_handle: *const StrHandle) -> *mut StrHandle = {
    let path = rt_str!(path_handle).clone();
    let text = std::fs::read_to_string(path.as_str())
        .unwrap_or_else(|e| fatal(&format!("cannot read `{}`: {e}", path.as_str())));
    let mut vocab: Vec<char> = text.chars().collect();
    vocab.sort_unstable();
    vocab.dedup();
    let ids = rt_tensor!(ids_handle);
    let host = match ids.host_copy() {
        Ok(h) => h,
        Err(e) => fatal(&e.to_string()),
    };
    let mut out = String::new();
    for raw in host.iter() {
        let idx = *raw as usize;
        if idx < vocab.len() {
            out.push(vocab[idx]);
        }
    }
    wrap_str(Rc::new(out))
});
