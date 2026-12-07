//! Tensor bindings for the interpreter: constructors, operations, and training
//! builtins. Axis names come from the syntax itself — a shape written
//! `[batch, dim]` names its axes after those variables.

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
        match name {
            "zeros" | "ones" | "randn" => {
                let Some(shape_expr) = arg_exprs.first() else {
                    return Err(RuntimeError::new(
                        span,
                        format!("`{name}` needs a shape, like `{name}([batch, dim])`"),
                    ));
                };
                let axes = self.eval_shape(&shape_expr.value, env)?;
                let tensor = match name {
                    "zeros" => Tensor::zeros(axes),
                    "ones" => Tensor::ones(axes),
                    _ => {
                        let seed = named_int(args, "seed").unwrap_or(42) as u64;
                        Tensor::randn(axes, seed)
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
                let data = flatten_numbers(&args[0].1, span)?;
                let axes = self.eval_shape(&arg_exprs[1].value, env)?;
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
                let over = over_axis(arg_exprs, span)?;
                let out =
                    t_ops::contract(&a, &b, &[over]).map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(out)))
            }
            "sum" | "mean" => {
                let x = one_tensor(args, span)?;
                let over = over_axis(arg_exprs, span)?;
                let out = if name == "sum" {
                    t_ops::sum(&x, &[over])
                } else {
                    t_ops::mean(&x, &[over])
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
            "relu" | "exp" | "log" | "sqrt" | "tanh" | "sigmoid" => {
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
        match name {
            "backward" => {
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
                let data: Vec<f32> = {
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
                    tensor
                        .data
                        .iter()
                        .zip(grad.data.iter())
                        .map(|(w, g)| w - lr * g)
                        .collect()
                };
                let leaf = Tensor::from_data(tensor.axes.clone(), data)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(leaf)))
            }
            "zeroGrad" => {
                *tensor.grad.borrow_mut() = None;
                Ok(Some(Value::None))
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
                    Tensor::from_data(grad.axes.clone(), grad.data.clone())
                        .map_err(|e| RuntimeError::new(span, e.0))?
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
    for arg in arg_exprs {
        if let Some(name) = &arg.name
            && name.name == "over"
        {
            return Interpreter::axis_name_of(&arg.value, arg.value.span);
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
                Value::Int(i) => Ok(Tensor::scalar(*i as f32)),
                Value::Float(f) => Ok(Tensor::scalar(*f as f32)),
                other => Err(RuntimeError::new(
                    span,
                    format!("cannot mix tensors with {}", other.type_name()),
                )),
            }
        };
        // Pow with a scalar exponent is its own rule.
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
            _ => {
                return Err(RuntimeError::new(
                    span,
                    "tensors support `+ - * / **` — comparisons and logic come with the checker",
                ));
            }
        }
        .map_err(|e| RuntimeError::new(span, e.0))?;
        // Scalar results unwrap back to numbers when both sides were scalars — but
        // with a tensor involved the result stays a tensor (zero axes is fine).
        Ok(Value::Tensor(out))
    }
}
