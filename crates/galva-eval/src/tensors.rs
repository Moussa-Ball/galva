//! Tensor bindings for the interpreter: constructors, operations, and training
//! builtins. Axis names come from the syntax itself — a shape written
//! `[batch, dim]` names its axes after those variables.

#![allow(clippy::needless_range_loop)]

use std::rc::Rc;

use galva_diagnostics::Span;
use galva_syntax::ast::{Arg, Expr, ExprKind};
use galva_tensor::ops as t_ops;
use galva_tensor::{Axis, Tensor, backward as tensor_backward};

use crate::{Env, Interpreter, RuntimeError, Value};

impl Interpreter {
    /// Evaluate a shape list like `[batch, dim]` or `[pixels: 784]` into axes.
    /// Bare identifiers name the axis after the variable; labels name it directly.
    pub(crate) fn eval_shape(&mut self, expr: &Expr, env: &Env) -> Result<Vec<Axis>, RuntimeError> {
        let ExprKind::List(entries) = &expr.kind else {
            return Err(RuntimeError::new(
                expr.span,
                "a shape is a list of axes, like `[batch, dim]`",
            ));
        };
        let mut axes = Vec::new();
        for entry in entries {
            let size_value = self.expr(&entry.value, env)?;
            let Some(size) = as_usize(&size_value) else {
                return Err(RuntimeError::new(
                    entry.value.span,
                    format!(
                        "an axis size is a whole number, found {}",
                        size_value.type_name()
                    ),
                ));
            };
            let name = if let Some(label) = &entry.label {
                label.name.clone()
            } else if let ExprKind::Ident(name) = &entry.value.kind {
                // The axis is named after the variable giving its size — rule 1.
                name.clone()
            } else {
                return Err(RuntimeError::new(
                    entry.value.span,
                    "axes need names — write `[batch, dim]` with variables, or `[pixels: 784]` with a label",
                ));
            };
            axes.push(Axis::new(name, size));
        }
        Ok(axes)
    }

    /// The `over:` argument is an axis name — written as a bare word or text.
    pub(crate) fn axis_name_of(expr: &Expr, span: Span) -> Result<String, RuntimeError> {
        match &expr.kind {
            ExprKind::Ident(name) => Ok(name.clone()),
            ExprKind::Text(text) => Ok(text.clone()),
            _ => Err(RuntimeError::new(
                span,
                "`over:` takes an axis name, like `over: dim`",
            )),
        }
    }

    /// Tensor constructors and operations exposed as builtins.
    pub(crate) fn tensor_builtin(
        &mut self,
        name: &str,
        args: &[(Option<String>, Value)],
        arg_exprs: &[galva_syntax::ast::Arg],
        env: &Env,
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        let _timer = crate::prof::Timer::tensor();
        match name {
            "zeros" | "ones" | "full" | "randn" | "weights" => {
                let Some(shape_expr) = arg_exprs.first() else {
                    return Err(RuntimeError::new(
                        span,
                        format!("`{name}` needs a shape, like `{name}([batch, dim])`"),
                    ));
                };
                let axes = self.eval_shape(&shape_expr.value, env)?;
                let tensor = match name {
                    "zeros" => Tensor::zeros(axes).map_err(|e| RuntimeError::new(span, e.0))?,
                    "ones" => Tensor::ones(axes).map_err(|e| RuntimeError::new(span, e.0))?,
                    "full" => {
                        let value = args
                            .iter()
                            .find(|(n, _)| n.as_deref() == Some("value"))
                            .and_then(|(_, v)| match v {
                                Value::Int(i) => Some(*i as f32),
                                Value::Float(f) => Some(*f as f32),
                                _ => None,
                            });
                        let Some(value) = value else {
                            return Err(RuntimeError::new(
                                span,
                                "`full` needs a value — `full([dim: 3], value: 2.0)`",
                            ));
                        };
                        Tensor::full(axes, value).map_err(|e| RuntimeError::new(span, e.0))?
                    }
                    "weights" => {
                        // Trainable values in layers. Initialization is the
                        // standard library's rule generalized to any shape:
                        // scaled normal with scale sqrt(2 / (fan-in + fan-out)),
                        // fan-in the first axis, fan-out the last. EXPERIMENTAL
                        // — the init policy firms up with real model training.
                        let seed = named_int(args, "seed").unwrap_or(42) as u64;
                        let fan_in = axes.first().map(|a| a.size).unwrap_or(1) as f32;
                        let fan_out = axes.last().map(|a| a.size).unwrap_or(1) as f32;
                        let scale = (2.0f32 / (fan_in + fan_out)).sqrt();
                        let base = Tensor::randn(axes.clone(), seed)
                            .map_err(|e| RuntimeError::new(span, e.0))?;
                        let scale =
                            Tensor::scalar(scale).map_err(|e| RuntimeError::new(span, e.0))?;
                        // One multiplication per element, exactly the host's
                        // arithmetic — composed through the engine so residency
                        // decides where it runs (the scalar promotes, ADR 0017).
                        galva_tensor::ops::mul(&base, &scale)
                            .map_err(|e| RuntimeError::new(span, e.0))?
                    }
                    _ => {
                        let seed = named_int(args, "seed").unwrap_or(42) as u64;
                        Tensor::randn(axes, seed).map_err(|e| RuntimeError::new(span, e.0))?
                    }
                };
                Ok(Some(Value::Tensor(tensor)))
            }
            "tensor" => {
                // tensor(flat_list_or_nested, axes: [batch, dim]) — explicit construction.
                if arg_exprs.len() < 2 {
                    return Err(RuntimeError::new(
                        span,
                        "`tensor` needs data and axes: `tensor(values, axes: [batch])`",
                    ));
                }
                // Arguments are named (SPEC §1) — positional axes are an
                // error in plain words, exactly as the native compiler
                // has always required. One story in both engines.
                let Some(axes_arg) = arg_exprs
                    .iter()
                    .find(|a| a.name.as_ref().is_some_and(|n| n.name == "axes"))
                else {
                    return Err(RuntimeError::new(
                        span,
                        "`tensor` names its axes — write `tensor(values, axes: [batch])`",
                    ));
                };
                let data = flatten_numbers(&args[0].1, span)?;
                let axes = self.eval_shape(&axes_arg.value, env)?;
                let expect: usize = axes.iter().map(|a| a.size).product();
                if data.len() != expect {
                    return Err(RuntimeError::new(
                        span,
                        format!(
                            "the axes describe {expect} values but {} were given",
                            data.len()
                        ),
                    ));
                }
                let t = Tensor::from_data(axes, data).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(t)))
            }
            "dot" => {
                let (a, b) = two_tensors(args, span)?;
                let over = over_axes(arg_exprs, span)?;
                let out =
                    t_ops::contract(&a, &b, &over).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "sum" | "mean" => {
                let x = one_tensor(args, span)?;
                // Reductions name the axes they remove — one or several
                // (SPEC §6.2): `mean(x, over: dim)` or `mean(x, over: [batch, dim])`.
                let over = over_axes(arg_exprs, span)?;
                let out = if name == "sum" {
                    t_ops::sum(&x, &over)
                } else {
                    t_ops::mean(&x, &over)
                }
                .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "softmax" => {
                let x = one_tensor(args, span)?;
                let over = over_axis(arg_exprs, span)?;
                let out = t_ops::softmax(&x, &over).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "relu" | "exp" | "log" | "sqrt" | "tanh" | "sigmoid" | "sin" | "cos" => {
                // Tensor form of the math builtins — scalar forms keep working.
                if args.len() == 1
                    && let Value::Tensor(t) = &args[0].1
                {
                    let out = match name {
                        "relu" => t_ops::relu(t),
                        "exp" => t_ops::exp(t),
                        "log" => t_ops::log(t),
                        "sqrt" => t_ops::sqrt(t),
                        "tanh" => t_ops::tanh(t),
                        "sin" => t_ops::sin(t),
                        "cos" => t_ops::cos(t),
                        _ => t_ops::sigmoid(t),
                    }
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                    return Ok(Some(Value::Tensor(out)));
                }
                Ok(None)
            }
            "crossEntropy" => {
                if args.len() != 2 {
                    return Err(RuntimeError::new(
                        span,
                        "`crossEntropy` needs logits and targets",
                    ));
                }
                let (Value::Tensor(logits), Value::Tensor(targets)) = (&args[0].1, &args[1].1)
                else {
                    return Err(RuntimeError::new(span, "`crossEntropy` needs tensors"));
                };
                // The classes axis is the one the logits have and the targets do not.
                let missing: Vec<_> = logits
                    .axes
                    .iter()
                    .filter(|a| targets.axis(&a.name).is_none())
                    .collect();
                if missing.len() != 1 {
                    return Err(RuntimeError::new(
                        span,
                        "cannot tell which axis holds the class scores — the logits should have exactly one axis the targets lack",
                    ));
                }
                let classes = missing[0].name.clone();
                let out = t_ops::cross_entropy(logits, targets, &classes)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "gather" => {
                if args.len() < 2 {
                    return Err(RuntimeError::new(
                        span,
                        "`gather` needs a tensor and indices",
                    ));
                }
                let (Value::Tensor(x), Value::Tensor(indices)) = (&args[0].1, &args[1].1) else {
                    return Err(RuntimeError::new(
                        span,
                        "`gather` needs a tensor and index tensor",
                    ));
                };
                let over = over_axis(arg_exprs, span)?;
                let out =
                    t_ops::gather(x, indices, &over).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "concat" => {
                if args.len() < 2 {
                    return Err(RuntimeError::new(span, "`concat` needs two tensors"));
                }
                let (Value::Tensor(x), Value::Tensor(y)) = (&args[0].1, &args[1].1) else {
                    return Err(RuntimeError::new(span, "`concat` needs two tensors"));
                };
                let over = over_axis(arg_exprs, span)?;
                let out = t_ops::concat(x, y, &over).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "argmax" => {
                let x = one_tensor(args, span)?;
                let over = over_axis(arg_exprs, span)?;
                let out = t_ops::argmax(&x, &over).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "iota" => {
                let Some(shape_expr) = arg_exprs.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`iota` needs a shape, like `iota([tokens])`",
                    ));
                };
                let axes = self.eval_shape(&shape_expr.value, env)?;
                if axes.len() != 1 {
                    return Err(RuntimeError::new(span, "`iota` takes exactly one axis"));
                }
                Ok(Some(Value::Tensor(
                    t_ops::iota(axes[0].clone()).map_err(|e| RuntimeError::new(span, e.0))?,
                )))
            }
            "conv1d" | "conv2d" => {
                // conv1d(x, w, over: chan, stride: 1, padding: valid) — ADR 0010.
                // The kernel's spatial axes share the input spatial axes' names;
                // `over:` contracts, the one foreign kernel axis is the output.
                if args.len() < 2 {
                    return Err(RuntimeError::new(
                        span,
                        format!("`{name}` needs an input and a kernel"),
                    ));
                }
                let (Value::Tensor(x), Value::Tensor(w)) = (&args[0].1, &args[1].1) else {
                    return Err(RuntimeError::new(
                        span,
                        format!("`{name}` needs two tensors — the input and the kernel"),
                    ));
                };
                let over = over_axis(arg_exprs, span)?;
                let stride = named_int(args, "stride").unwrap_or(1) as usize;
                // `padding:` is a positional literal like an axis name — read
                // the syntax: the word `valid` or `same`, or an integer count
                // of zero positions added on both sides (SPEC §6.4).
                let mut same = false;
                let mut causal = false;
                let mut count = 0usize;
                for arg in arg_exprs {
                    if let Some(n) = &arg.name
                        && n.name == "padding"
                    {
                        if let galva_syntax::ast::ExprKind::Int(text) = &arg.value.kind {
                            match text.parse::<usize>() {
                                Ok(v) => count = v,
                                Err(_) => {
                                    return Err(RuntimeError::new(
                                        arg.value.span,
                                        "padding is a count of positions — a positive whole number",
                                    ));
                                }
                            }
                            continue;
                        }
                        match Self::axis_name_of(&arg.value, arg.value.span)?.as_str() {
                            "valid" => {}
                            "same" => same = true,
                            "causal" => causal = true,
                            other => {
                                return Err(RuntimeError::new(
                                    arg.value.span,
                                    format!(
                                        "`padding:` is `valid`, `same`, `causal` or a count like `padding: 2` — `{other}` is none of those"
                                    ),
                                ));
                            }
                        }
                    }
                }
                // `same` pads so each output length is ceil(n / stride): total
                // padding (ceil(n/s) − 1)·s + k − n per axis, split with the
                // extra cell after — asymmetric, as the spec's formula needs.
                // `causal` pushes the whole window's span to the past —
                // (k−1)·dilation before, zero after — so the output at t never
                // depends on input after t (SPEC §6.4, ADR 0026).
                let dilation = named_int(args, "dilation").unwrap_or(1) as usize;
                let s = stride.max(1);
                let mut pads: Vec<(usize, usize)> = Vec::new();
                for axis in &w.axes {
                    if axis.name == over {
                        continue;
                    }
                    if let Some(xi) = x.axis_index(&axis.name) {
                        if causal {
                            pads.push(((axis.size - 1) * dilation.max(1), 0));
                        } else if same {
                            let n = x.axes[xi].size;
                            let k = axis.size;
                            let out_len = n.div_ceil(s);
                            let need = (out_len - 1) * s + k;
                            let total = need.saturating_sub(n);
                            pads.push((total / 2, total - total / 2));
                        } else {
                            pads.push((count, count));
                        }
                    }
                }
                let out = t_ops::conv(x, w, &over, s, dilation, &pads)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "melSpectrogram" => {
                // melSpectrogram(x, window: N, hop: H, bands: B, rate: R) —
                // SPEC §6.5.1, ADR 0027: differentiable end to end.
                let Some((_, Value::Tensor(x))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`melSpectrogram` needs a tensor — `melSpectrogram(x, window: 256, bands: 40, rate: 8000)`",
                    ));
                };
                let Some(window) = named_int(args, "window") else {
                    return Err(RuntimeError::new(
                        span,
                        "`melSpectrogram` needs `window:` — a power-of-two count of samples",
                    ));
                };
                let hop = named_int(args, "hop").unwrap_or(window / 2);
                let Some(bands) = named_int(args, "bands") else {
                    return Err(RuntimeError::new(
                        span,
                        "`melSpectrogram` needs `bands:` — how many mel filters",
                    ));
                };
                let rate = args
                    .iter()
                    .find(|(n, _)| n.as_deref() == Some("rate"))
                    .and_then(|(_, v)| match v {
                        Value::Int(i) => Some(*i as f64),
                        Value::Float(f) => Some(*f),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        RuntimeError::new(
                            span,
                            "`melSpectrogram` needs `rate:` — the sample rate in Hz; mel is a physical scale",
                        )
                    })?;
                let out = t_ops::mel_spectrogram(
                    x,
                    window as usize,
                    hop as usize,
                    bands as usize,
                    rate,
                )
                .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "upsample" => {
                // upsample(x, factor: n, over: time) — ADR 0026.
                let Some((_, Value::Tensor(x))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`upsample` needs a tensor — `upsample(x, factor: 4, over: time)`",
                    ));
                };
                let Some(factor) = named_int(args, "factor") else {
                    return Err(RuntimeError::new(
                        span,
                        "`upsample` needs `factor:` — how many times each position repeats",
                    ));
                };
                let over = over_axis(arg_exprs, span)?;
                let out = t_ops::upsample(x, &over, factor as usize)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "spectrogram" => {
                // spectrogram(x, window: N, hop: H) — SPEC §6.5.1, ADR 0024.
                let Some((_, Value::Tensor(x))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`spectrogram` needs a tensor — `spectrogram(x, window: 256)`",
                    ));
                };
                let Some(window) = named_int(args, "window") else {
                    return Err(RuntimeError::new(
                        span,
                        "`spectrogram` needs `window:` — a power of two, like `window: 256`",
                    ));
                };
                let hop = named_int(args, "hop").unwrap_or(window / 2);
                let out = galva_tensor::ops::spectrogram(x, window as usize, hop.max(1) as usize)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "causalMask" => {
                let size = match args.first() {
                    Some((_, Value::Int(i))) => *i as usize,
                    _ => {
                        return Err(RuntimeError::new(
                            span,
                            "`causalMask` needs a size, like `causalMask(tokens)`",
                        ));
                    }
                };
                let keys = match args.get(1) {
                    Some((_, Value::Int(i))) => *i as usize,
                    _ => size,
                };
                Ok(Some(Value::Tensor(
                    t_ops::causal_mask(size, keys).map_err(|e| RuntimeError::new(span, e.0))?,
                )))
            }
            _ => Ok(None),
        }
    }

    /// Tensor methods: `loss.backward()`, `w.grad`, `w.descend(lr)`, `x.shape`.
    pub(crate) fn tensor_method(
        &mut self,
        tensor: &Rc<Tensor>,
        name: &str,
        args: Vec<(Option<String>, Value)>,
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        let _timer = crate::prof::Timer::tensor();
        let _ = &args;
        match name {
            "batched" => {
                // x.batched(n) — data loading, not algebra (SPEC §6.5). The
                // grouping algorithm lives in galva-tensor so both engines
                // perform the same data movement by construction.
                let n = match args.first() {
                    Some((_, Value::Int(i))) if *i > 0 => *i as usize,
                    _ => {
                        return Err(RuntimeError::new(
                            span,
                            "`batched` needs a positive count, like `x.batched(32)`",
                        ));
                    }
                };
                let out = galva_tensor::data::batched(tensor, n)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "shuffled" => {
                // x.shuffled(seed:) — deterministic in the shared data layer:
                // same seed, same order, in the interpreter and in compiled
                // programs alike.
                let seed = match args.first() {
                    Some((_, Value::Int(i))) => *i as u64,
                    _ => 42,
                };
                let out = galva_tensor::data::shuffled(tensor, seed)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "backward" => {
                let _bw = crate::prof::Timer::backward();
                tensor_backward(tensor).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::None))
            }
            "descend" => {
                // w = w.descend(lr) — one gradient-descent step, returned as a fresh
                // leaf so the update never becomes part of the graph.
                let lr = match args.first() {
                    Some((_, Value::Int(i))) => *i as f32,
                    Some((_, Value::Float(f))) => *f as f32,
                    _ => return Err(RuntimeError::new(span, "`descend` needs a learning rate")),
                };
                let leaf = {
                    let store = tensor.grad.borrow();
                    let grad = store.as_ref().ok_or_else(|| {
                        RuntimeError::new(
                            span,
                            "no gradient here — call `loss.backward()` before `descend`",
                        )
                    })?;
                    if grad.axes != tensor.axes {
                        return Err(RuntimeError::new(
                            span,
                            "gradient shape disagrees with the tensor",
                        ));
                    }
                    // The host's exact arithmetic — lr*g first, then the
                    // subtraction — composed through the engine, so the update
                    // runs where the weights live. Then detached: the update
                    // never becomes part of the graph.
                    let lr = Tensor::scalar(lr).map_err(|e| RuntimeError::new(span, e.0))?;
                    let scaled = galva_tensor::ops::mul(&lr, &Rc::new((**grad).clone_leaf()))
                        .map_err(|e| RuntimeError::new(span, e.0))?;
                    let stepped = galva_tensor::ops::sub(tensor, &scaled)
                        .map_err(|e| RuntimeError::new(span, e.0))?;
                    drop(store);
                    stepped
                        .detach_leaf()
                        .map_err(|e| RuntimeError::new(span, e.0))?
                };
                Ok(Some(Value::Tensor(leaf)))
            }
            "zeroGrad" => {
                *tensor.grad.borrow_mut() = None;
                Ok(Some(Value::None))
            }
            "zerosLike" => {
                let z =
                    Tensor::zeros(tensor.axes.clone()).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(z)))
            }
            "item" => {
                // The single number inside a tensor-of-one — how generation reads
                // the token the model chose.
                if tensor.len() != 1 {
                    return Err(RuntimeError::new(
                        span,
                        format!(
                            "`item` needs a tensor with exactly one value — this one has {}",
                            tensor.len()
                        ),
                    ));
                }
                let host = tensor
                    .host_copy()
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Float(host[0] as f64)))
            }
            "detach" => {
                // A leaf copy: the value without the history. Optimizer updates
                // must detach, or the graph would grow through every step.
                let leaf = tensor
                    .detach_leaf()
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(leaf)))
            }

            "narrow" => {
                // x.narrow(over: examples, start: 0, len: 32) — carve a batch.
                let mut over = None;
                let mut start = None;
                let mut len = None;
                for (name, value) in &args {
                    match (name.as_deref(), value) {
                        (Some("over"), Value::Text(t)) => over = Some(t.to_string()),
                        (Some("start"), Value::Int(i)) => start = Some(*i as usize),
                        (Some("len"), Value::Int(i)) => len = Some(*i as usize),
                        _ => {}
                    }
                }
                // positional fallback: narrow("examples", 0, 32)
                if over.is_none()
                    && let Some((_, Value::Text(t))) = args.first()
                {
                    over = Some(t.to_string());
                }
                if start.is_none()
                    && let Some((_, Value::Int(i))) = args.get(1)
                {
                    start = Some(*i as usize);
                }
                if len.is_none()
                    && let Some((_, Value::Int(i))) = args.get(2)
                {
                    len = Some(*i as usize);
                }
                let (Some(over), Some(start), Some(len)) = (over, start, len) else {
                    return Err(RuntimeError::new(
                        span,
                        "`narrow` needs an axis, a start and a length: `x.narrow(\"examples\", 0, 32)`",
                    ));
                };
                let out = t_ops::narrow(tensor, &over, start, len)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            _ => Ok(None),
        }
    }

    /// Tensor member access: `.grad`, `.shape`.
    pub(crate) fn tensor_member(
        &self,
        tensor: &Rc<Tensor>,
        name: &str,
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        match name {
            "grad" => {
                let copy = {
                    let store = tensor.grad.borrow();
                    let grad = store.as_ref().ok_or_else(|| {
                        RuntimeError::new(
                            span,
                            "no gradient here yet — call `loss.backward()` first",
                        )
                    })?;
                    std::rc::Rc::new((**grad).clone_leaf())
                };
                Ok(Some(Value::Tensor(copy)))
            }
            "shape" => {
                let words = tensor.shape_words();
                Ok(Some(Value::Text(Rc::new(words))))
            }
            _ => Ok(None),
        }
    }
}

fn as_usize(value: &Value) -> Option<usize> {
    match value {
        Value::Int(i) if *i >= 0 => Some(*i as usize),
        _ => None,
    }
}

fn named_int(args: &[(Option<String>, Value)], name: &str) -> Option<i64> {
    args.iter()
        .find(|(n, _)| n.as_deref() == Some(name))
        .and_then(|(_, v)| match v {
            Value::Int(i) => Some(*i),
            _ => None,
        })
}

fn one_tensor(args: &[(Option<String>, Value)], span: Span) -> Result<Rc<Tensor>, RuntimeError> {
    if let Some((_, Value::Tensor(t))) = args.first() {
        Ok(t.clone())
    } else {
        Err(RuntimeError::new(span, "expected a tensor"))
    }
}

fn two_tensors(
    args: &[(Option<String>, Value)],
    span: Span,
) -> Result<(Rc<Tensor>, Rc<Tensor>), RuntimeError> {
    if args.len() < 2 {
        return Err(RuntimeError::new(span, "needs two tensors"));
    }
    match (&args[0].1, &args[1].1) {
        (Value::Tensor(a), Value::Tensor(b)) => Ok((a.clone(), b.clone())),
        _ => Err(RuntimeError::new(span, "needs two tensors")),
    }
}

fn over_axis(arg_exprs: &[Arg], span: Span) -> Result<String, RuntimeError> {
    Ok(over_axes(arg_exprs, span)?
        .into_iter()
        .next()
        .unwrap_or_default())
}

/// `over:` as one or several axes — `over: dim` or `over: [heads, headDim]`.
fn over_axes(arg_exprs: &[Arg], span: Span) -> Result<Vec<String>, RuntimeError> {
    for arg in arg_exprs {
        if let Some(name) = &arg.name
            && name.name == "over"
        {
            if let galva_syntax::ast::ExprKind::List(entries) = &arg.value.kind {
                let mut names = Vec::new();
                for entry in entries {
                    names.push(Interpreter::axis_name_of(&entry.value, entry.value.span)?);
                }
                return Ok(names);
            }
            return Ok(vec![Interpreter::axis_name_of(&arg.value, arg.value.span)?]);
        }
    }
    Err(RuntimeError::new(
        span,
        "this operation needs `over:` — say which axis it works on, like `over: dim`",
    ))
}

fn flatten_numbers(value: &Value, span: Span) -> Result<Vec<f32>, RuntimeError> {
    match value {
        Value::Int(i) => Ok(vec![*i as f32]),
        Value::Float(f) => Ok(vec![*f as f32]),
        Value::List(items) => {
            let mut out = Vec::new();
            for item in items.borrow().iter() {
                out.extend(flatten_numbers(item, span)?);
            }
            Ok(out)
        }
        other => Err(RuntimeError::new(
            span,
            format!("tensor data must be numbers, found {}", other.type_name()),
        )),
    }
}

impl Interpreter {
    /// Axis-name methods that must read the syntax itself: `x.split(dim, into: …)`,
    /// `x.rename(tokens, keys)`. Called from `try_method`, before evaluation.
    pub(crate) fn tensor_syntax_method(
        &mut self,
        tensor: &Rc<Tensor>,
        name: &str,
        args: &[galva_syntax::ast::Arg],
        env: &Env,
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        match name {
            "split" => {
                // x.split(dim, into: [heads, headDim])
                let Some(first) = args.first() else {
                    return Err(RuntimeError::new(span, "`split` needs the axis to split"));
                };
                let axis = Self::axis_name_of(&first.value, first.value.span)?;
                let into_expr = args.iter().find_map(|a| {
                    a.name
                        .as_ref()
                        .filter(|n| n.name == "into")
                        .map(|_| &a.value)
                });
                let Some(into_expr) = into_expr else {
                    return Err(RuntimeError::new(
                        span,
                        "`split` needs `into:` — the new axes, like `into: [heads, headDim]`",
                    ));
                };
                let into = self.eval_shape(into_expr, env)?;
                let out = t_ops::split_axis(tensor, &axis, into)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "rename" => {
                // x.rename(tokens, keys) — an axis takes a new name so contraction
                // cannot confuse positions with what they look at.
                if args.len() != 2 {
                    return Err(RuntimeError::new(
                        span,
                        "`rename` takes two names: `x.rename(tokens, keys)`",
                    ));
                }
                let from = Self::axis_name_of(&args[0].value, args[0].value.span)?;
                let to = Self::axis_name_of(&args[1].value, args[1].value.span)?;
                let out = tensor
                    .rename(&[(from, to)])
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            _ => Ok(None),
        }
    }

    /// Arithmetic when at least one side is a tensor: scalars lift to rank-0.
    pub(crate) fn binary_tensor(
        &mut self,
        op: galva_syntax::ast::BinOp,
        l: Value,
        r: Value,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        use galva_syntax::ast::BinOp::*;
        let lift = |v: &Value| -> Result<Rc<Tensor>, RuntimeError> {
            match v {
                Value::Tensor(t) => Ok(t.clone()),
                Value::Int(i) => {
                    Tensor::scalar(*i as f32).map_err(|e| RuntimeError::new(span, e.0))
                }
                Value::Float(f) => {
                    Tensor::scalar(*f as f32).map_err(|e| RuntimeError::new(span, e.0))
                }
                other => Err(RuntimeError::new(
                    span,
                    format!("cannot mix tensors with {}", other.type_name()),
                )),
            }
        };
        // Pow with a scalar exponent — or a scalar base — is its own rule.
        if op == Pow
            && let Value::Tensor(t) = &r
            && matches!(l, Value::Int(_) | Value::Float(_))
        {
            let base = match &l {
                Value::Int(i) => *i as f32,
                Value::Float(f) => *f as f32,
                _ => unreachable!(),
            };
            let out = t_ops::pow_base(base, t).map_err(|e| RuntimeError::new(span, e.0))?;
            return Ok(Value::Tensor(out));
        }
        if op == Pow
            && let Value::Tensor(t) = &l
        {
            let exponent = match &r {
                Value::Int(i) => Some(*i as f32),
                Value::Float(f) => Some(*f as f32),
                _ => None,
            };
            if let Some(exponent) = exponent {
                let out =
                    t_ops::pow_const(t, exponent).map_err(|e| RuntimeError::new(span, e.0))?;
                return Ok(Value::Tensor(out));
            }
        }
        let (a, b) = (lift(&l)?, lift(&r)?);
        let out = match op {
            Add => t_ops::add(&a, &b),
            Sub => t_ops::sub(&a, &b),
            Mul => t_ops::mul(&a, &b),
            Div => t_ops::div(&a, &b),
            Lt => t_ops::cmp_lt(&a, &b),
            LtEq => t_ops::cmp_lt_eq(&a, &b),
            Gt => t_ops::cmp_gt(&a, &b),
            GtEq => t_ops::cmp_gt_eq(&a, &b),
            Eq => t_ops::cmp_eq(&a, &b),
            NotEq => t_ops::cmp_not_eq(&a, &b),
            _ => {
                return Err(RuntimeError::new(
                    span,
                    "tensors support arithmetic and comparisons — logic combines masks with multiplication",
                ));
            }
        }
        .map_err(|e| RuntimeError::new(span, e.0))?;
        // Scalar results unwrap back to numbers when both sides were scalars — but
        // with a tensor involved the result stays a tensor (zero axes is fine).
        Ok(Value::Tensor(out))
    }
}

impl Interpreter {
    /// IDX dataset loaders (the MNIST format) and a stopgap accuracy measure.
    /// `idxImages`/`idxLabels` read uncompressed IDX files; `accuracy` compares
    /// argmax over the classes axis with integer targets.
    pub(crate) fn data_builtin(
        &mut self,
        name: &str,
        args: &[(Option<String>, Value)],
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        match name {
            "idxImages" | "idxLabels" => {
                let Some((_, Value::Text(path))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        format!("`{name}` needs a file path"),
                    ));
                };
                let bytes = std::fs::read(path.as_str()).map_err(|_| {
                    RuntimeError::new(
                        span,
                        format!("cannot read `{path}` — run scripts/download-mnist.sh first"),
                    )
                })?;
                if name == "idxLabels" {
                    let t = parse_idx_labels(&bytes).map_err(|e| RuntimeError::new(span, e))?;
                    return Ok(Some(Value::Tensor(t)));
                }
                let t = parse_idx_images(&bytes).map_err(|e| RuntimeError::new(span, e))?;
                Ok(Some(Value::Tensor(t)))
            }
            "images" => {
                // images(path) — a directory or glob of images as
                // [batch, height, width, channels] (SPEC §6.5). First version
                // decodes PGM/PPM by hand — no codec dependency — and says so
                // in plain words for anything else. Values normalized to 0..1.
                let Some((_, Value::Text(path))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`images` needs a directory or glob",
                    ));
                };
                let t =
                    galva_tensor::data::images(path).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(t)))
            }
            "audio" => {
                // audio(path) — WAV into [time, channels] (or batched), SPEC §6.5.1.
                let Some((_, Value::Text(path))) = args.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`audio` needs a file path, directory or glob",
                    ));
                };
                let t =
                    galva_tensor::data::audio(path).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(t)))
            }
            "accuracy" => {
                if args.len() != 2 {
                    return Err(RuntimeError::new(
                        span,
                        "`accuracy` needs logits and targets",
                    ));
                }
                let (Value::Tensor(logits), Value::Tensor(targets)) = (&args[0].1, &args[1].1)
                else {
                    return Err(RuntimeError::new(span, "`accuracy` needs two tensors"));
                };
                let missing: Vec<_> = logits
                    .axes
                    .iter()
                    .filter(|a| targets.axis(&a.name).is_none())
                    .collect();
                if missing.len() != 1 {
                    return Err(RuntimeError::new(
                        span,
                        "cannot tell which axis holds the class scores",
                    ));
                }
                let classes = missing[0].name.clone();
                let pos = logits.axis_index(&classes).unwrap();
                let size = missing[0].size;
                let inner: usize = logits.axes[pos + 1..].iter().map(|a| a.size).product();
                let outer: usize = logits.axes[..pos].iter().map(|a| a.size).product();
                let cells = outer * inner;
                // Reporting logic, not arithmetic — one explicit crossing per
                // call, named in the code rather than hidden inside `.cpu()`.
                let logits_host = logits
                    .host_copy()
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                let targets_host = targets
                    .host_copy()
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                if targets.len() != cells {
                    return Err(RuntimeError::new(
                        span,
                        "targets and logits disagree on the number of examples",
                    ));
                }
                let mut correct = 0usize;
                for cell in 0..cells {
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
                    if targets_host[cell] as usize == best {
                        correct += 1;
                    }
                }
                Ok(Some(Value::Float(correct as f64 / cells as f64)))
            }
            "charTokens" => {
                // Character-level tokens for a first corpus: object with the id
                // stream and the vocabulary size. The vocabulary is the sorted
                // set of characters — deterministic, so `detokenize` agrees.
                let Some((_, Value::Text(path))) = args.first() else {
                    return Err(RuntimeError::new(span, "`charTokens` needs a file path"));
                };
                let (ids, vocab) = char_tokens_of(path, span)?;
                let tensor = Tensor::from_data(vec![Axis::new("positions", ids.len())], ids)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                let entries: Vec<(String, Value)> = vec![
                    ("tokens".to_string(), Value::Tensor(tensor)),
                    ("vocab".to_string(), Value::Int(vocab as i64)),
                ];
                Ok(Some(Value::Object(std::rc::Rc::new(
                    std::cell::RefCell::new(entries),
                ))))
            }
            "text" => {
                // text(path) — the corpus as one token stream on the `tokens`
                // axis (SPEC §6.5): character ids on the same deterministic
                // vocabulary as `charTokens`. Missing file: an error naming
                // the path, never an empty tensor (ADR 0011).
                let Some((_, Value::Text(path))) = args.first() else {
                    return Err(RuntimeError::new(span, "`text` needs a file path"));
                };
                // A glob (`corpus/*.txt`) reads every match in sorted order —
                // deterministic, same order every run — as one long stream.
                let paths = galva_tensor::data::expand_glob(path)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                let mut ids = Vec::new();
                for one in &paths {
                    let (mut part, _) = char_tokens_of(one, span)?;
                    ids.append(&mut part);
                }
                let tensor = Tensor::from_data(vec![Axis::new("tokens", ids.len())], ids)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(tensor)))
            }
            "detokenize" => {
                // detokenize(ids, from: path) — ids back to text using the same
                // deterministic vocabulary as `charTokens` on the same file.
                let Some((_, Value::Tensor(ids))) = args.first() else {
                    return Err(RuntimeError::new(span, "`detokenize` needs an id tensor"));
                };
                let Some((_, Value::Text(path))) = args.get(1) else {
                    return Err(RuntimeError::new(
                        span,
                        "`detokenize` needs the corpus path as its second argument",
                    ));
                };
                let chars = vocab_of(path, span)?;
                let host = ids.host_copy().map_err(|e| RuntimeError::new(span, e.0))?;
                let mut out = String::new();
                for raw in host.iter() {
                    let idx = *raw as usize;
                    if idx < chars.len() {
                        out.push(chars[idx]);
                    }
                }
                Ok(Some(Value::Text(std::rc::Rc::new(out))))
            }
            _ => Ok(None),
        }
    }
}

fn parse_idx_images(bytes: &[u8]) -> Result<Rc<Tensor>, String> {
    if bytes.len() < 16 || bytes[0..4] != [0, 0, 0x08, 0x03] {
        return Err("not an IDX image file (bad magic number)".to_string());
    }
    let count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    let rows = u32::from_be_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize;
    let cols = u32::from_be_bytes([bytes[12], bytes[13], bytes[14], bytes[15]]) as usize;
    let pixels = rows * cols;
    if bytes.len() < 16 + count * pixels {
        return Err("IDX image file is truncated".to_string());
    }
    let data: Vec<f32> = bytes[16..16 + count * pixels]
        .iter()
        .map(|b| *b as f32 / 255.0)
        .collect();
    Tensor::from_data(
        vec![Axis::new("examples", count), Axis::new("pixels", pixels)],
        data,
    )
    .map_err(|e| e.0)
}

fn parse_idx_labels(bytes: &[u8]) -> Result<Rc<Tensor>, String> {
    if bytes.len() < 8 || bytes[0..4] != [0, 0, 0x08, 0x01] {
        return Err("not an IDX label file (bad magic number)".to_string());
    }
    let count = u32::from_be_bytes([bytes[4], bytes[5], bytes[6], bytes[7]]) as usize;
    if bytes.len() < 8 + count {
        return Err("IDX label file is truncated".to_string());
    }
    let data: Vec<f32> = bytes[8..8 + count].iter().map(|b| *b as f32).collect();
    Tensor::from_data(vec![Axis::new("examples", count)], data).map_err(|e| e.0)
}

/// The sorted character vocabulary of a file — shared by both directions so
/// encoding and decoding always agree.
fn vocab_of(path: &str, span: Span) -> Result<Vec<char>, RuntimeError> {
    let text = std::fs::read_to_string(path)
        .map_err(|_| RuntimeError::new(span, format!("cannot read `{path}`")))?;
    let mut chars: Vec<char> = text.chars().collect();
    chars.sort_unstable();
    chars.dedup();
    Ok(chars)
}

fn char_tokens_of(path: &str, span: Span) -> Result<(Vec<f32>, usize), RuntimeError> {
    let text = std::fs::read_to_string(path)
        .map_err(|_| RuntimeError::new(span, format!("cannot read `{path}`")))?;
    let chars = vocab_of(path, span)?;
    let ids: Vec<f32> = text
        .chars()
        .map(|c| chars.binary_search(&c).unwrap_or(0) as f32)
        .collect();
    Ok((ids, chars.len()))
}

/// `expand_glob` for the crate outside the tensor dispatch — the tokenizer
/// reads corpora through the same deterministic glob expansion.
pub(crate) fn expand_glob_pub(
    path: &str,
    span: galva_diagnostics::span::Span,
) -> Result<Vec<String>, crate::RuntimeError> {
    galva_tensor::data::expand_glob(path).map_err(|e| crate::RuntimeError::new(span, e.0))
}
