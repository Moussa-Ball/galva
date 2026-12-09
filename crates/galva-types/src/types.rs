//! Static type representation, shape algebra, and scope primitives.

use std::collections::HashMap;

use galva_diagnostics::Span;
use galva_syntax::ast::{BinOp, Expr, ExprKind, Param, UnOp};

use crate::units::Dim;

/// What a condition proves: variables retyped by name.
pub(crate) type Facts = Vec<(String, Ty)>;

/// One axis of a statically known tensor shape.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Axis {
    /// `None` for opaque axes (positional literals) — compatible with anything.
    pub(crate) name: Option<String>,
    pub(crate) size: Option<i64>,
}

/// Statically inferred type. `Unknown` is not an error — it is honesty.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Ty {
    Unknown,
    None,
    Bool,
    Int,
    Float,
    Text,
    List(Box<Ty>),
    Range,
    Object,
    Function,
    LayerInstance(String),
    Chain,
    Tensor(Vec<Axis>),
    /// `T?` — a `T` on some paths, `none` on others (ADR 0007).
    Optional(Box<Ty>),
    /// A number with a physical dimension — `20ms` (SPEC §11).
    Quantity(Dim),
}

impl Ty {
    /// Whether this value may be absent — `none` itself or an optional.
    pub(crate) fn may_be_none(&self) -> bool {
        matches!(self, Ty::None | Ty::Optional(_))
    }

    /// The type once a check proved the value present. A value known to be
    /// `none` cannot be present — that branch is dead, so it stays silent.
    pub(crate) fn present(&self) -> Ty {
        match self {
            Ty::Optional(inner) => (**inner).clone(),
            Ty::None => Ty::Unknown,
            other => other.clone(),
        }
    }

    /// Where two paths meet (ADR 0007 merge table).
    pub(crate) fn join(&self, other: &Ty) -> Ty {
        match (self, other) {
            (a, b) if a == b => a.clone(),
            (Ty::None, Ty::Optional(t)) | (Ty::Optional(t), Ty::None) => Ty::Optional(t.clone()),
            (Ty::Optional(t), u) | (u, Ty::Optional(t)) => {
                Ty::Optional(Box::new(t.join(&u.present())))
            }
            (Ty::None, t) | (t, Ty::None) => Ty::Optional(Box::new(t.clone())),
            (Ty::Tensor(_), Ty::Tensor(_)) => Ty::Tensor(vec![]),
            _ => Ty::Unknown,
        }
    }

    /// Optional-ness does not cross unannotated calls (ADR 0007): a none-ish
    /// argument or return becomes unknown, checked in silence.
    pub(crate) fn across_call(self) -> Ty {
        if self.may_be_none() {
            Ty::Unknown
        } else {
            self
        }
    }
}

/// A name in scope, with what the checker knows about it.
#[derive(Debug, Clone)]
pub(crate) struct Binding {
    pub(crate) ty: Ty,
    /// Constant integer value when the binding is a compile-time integer.
    pub(crate) const_int: Option<i64>,
    /// Where the `none` this binding may hold came from — the "why" of E0110.
    pub(crate) origin: Option<Span>,
}

#[derive(Default, Clone)]
pub(crate) struct Scope {
    pub(crate) names: HashMap<String, Binding>,
}

/// Static signature of a declared `layer` or `model`.
#[derive(Debug, Clone)]
pub(crate) struct LayerSig {
    pub(crate) params: Vec<Param>,
    pub(crate) members: HashMap<String, Ty>,
    pub(crate) run_params: Vec<Param>,
    pub(crate) run_ret: Option<Ty>,
}

pub(crate) fn levenshtein(a: &str, b: &str) -> usize {
    let (a, b): (Vec<char>, Vec<char>) = (a.chars().collect(), b.chars().collect());
    let mut row: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut next = vec![i + 1];
        for (j, cb) in b.iter().enumerate() {
            let cost = usize::from(ca != cb);
            next.push((row[j + 1] + 1).min(next[j] + 1).min(row[j] + cost));
        }
        row = next;
    }
    row[b.len()]
}

/// Fold a compile-time integer constant, following simple variable bindings.
pub(crate) fn const_int(expr: &Expr, scopes: &[Scope]) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(raw) => raw.replace('_', "").parse().ok(),
        ExprKind::Ident(name) => scopes
            .iter()
            .rev()
            .find_map(|s| s.names.get(name))
            .and_then(|b| b.const_int),
        ExprKind::Unary {
            op: UnOp::Neg,
            operand,
        } => const_int(operand, scopes).map(|v| -v),
        ExprKind::Binary { op, left, right } => {
            let (l, r) = (const_int(left, scopes)?, const_int(right, scopes)?);
            match op {
                BinOp::Add => Some(l + r),
                BinOp::Sub => Some(l - r),
                BinOp::Mul => Some(l * r),
                BinOp::Div if r != 0 => Some(l / r),
                BinOp::Mod if r != 0 => Some(l % r),
                _ => None,
            }
        }
        _ => None,
    }
}

/// Interpret a list literal as a tensor shape: identifiers name axes after the
/// variable (rule 1), `label: expr` names explicitly, literals stay opaque.
pub(crate) fn shape_literal(expr: &Expr, scopes: &[Scope]) -> Option<Vec<Axis>> {
    if let ExprKind::List(entries) = &expr.kind {
        let mut axes = Vec::new();
        for entry in entries {
            if let Some(label) = &entry.label {
                axes.push(Axis {
                    name: Some(label.name.clone()),
                    size: const_int(&entry.value, scopes),
                });
                continue;
            }
            match &entry.value.kind {
                ExprKind::Ident(name) => axes.push(Axis {
                    name: Some(name.clone()),
                    size: scopes
                        .iter()
                        .rev()
                        .find_map(|s| s.names.get(name))
                        .and_then(|b| b.const_int),
                }),
                ExprKind::Int(_) => axes.push(Axis {
                    name: None,
                    size: const_int(&entry.value, scopes),
                }),
                _ => return None,
            }
        }
        return Some(axes);
    }
    None
}

/// Read the axis names out of an `over: [a, b]` or `over: a` named argument.
pub(crate) fn over_axes(named: &[(&str, &Expr)]) -> Option<Vec<String>> {
    for (name, value) in named {
        if *name == "over" {
            return match &value.kind {
                ExprKind::List(entries) => Some(
                    entries
                        .iter()
                        .filter_map(|e| match &e.value.kind {
                            ExprKind::Ident(n) => Some(n.clone()),
                            _ => None,
                        })
                        .collect(),
                ),
                ExprKind::Ident(n) => Some(vec![n.clone()]),
                _ => None,
            };
        }
    }
    None
}

/// Broadcasting two shapes by name: shared names must agree in size when both
/// are known (a size-1 axis expands). Returns the merged shape or the message
/// of the first real mismatch.
pub(crate) fn broadcast(a: &[Axis], b: &[Axis]) -> Result<Vec<Axis>, String> {
    let mut out = a.to_vec();
    for axis in b {
        match out
            .iter()
            .position(|x| x.name == axis.name && axis.name.is_some())
        {
            Some(pos) => {
                let mine = out[pos].size;
                let theirs = axis.size;
                if let (Some(x), Some(y)) = (mine, theirs) {
                    if x != y && x != 1 && y != 1 {
                        let name = axis.name.clone().unwrap_or_default();
                        return Err(format!(
                            "these shapes don't fit together: axis `{name}` is {x} on one side and {y} on the other"
                        ));
                    }
                    if mine == Some(1) {
                        out[pos].size = theirs;
                    }
                }
            }
            None => {
                if axis.name.is_some() || axis.size.is_some() {
                    out.push(axis.clone());
                }
            }
        }
    }
    Ok(out)
}

/// Contraction semantics: `over` axes must exist in both, with matching sizes
/// when known; other shared names are batch axes. Result: a minus over, then
/// the axes only b brings.
pub(crate) fn contract_checked(
    a: &[Axis],
    b: &[Axis],
    over: &[String],
) -> Result<Vec<Axis>, String> {
    for name in over {
        let ax = a.iter().find(|x| x.name.as_deref() == Some(name.as_str()));
        let bx = b.iter().find(|x| x.name.as_deref() == Some(name.as_str()));
        let (Some(ax), Some(bx)) = (ax, bx) else {
            return Err(format!(
                "cannot contract over `{name}` — both tensors need that axis"
            ));
        };
        if let (Some(x), Some(y)) = (ax.size, bx.size)
            && x != y
        {
            return Err(format!(
                "these shapes don't fit together: axis `{name}` is {x} on one side and {y} on the other"
            ));
        }
    }
    for axis in a {
        if over.iter().any(|n| Some(n) == axis.name.as_ref()) {
            continue;
        }
        if let Some(other) = b
            .iter()
            .find(|x| x.name == axis.name && axis.name.is_some())
            && let (Some(x), Some(y)) = (axis.size, other.size)
            && x != y
        {
            let name = axis.name.clone().unwrap_or_default();
            return Err(format!(
                "these shapes don't fit together: batch axis `{name}` is {x} on one side and {y} on the other"
            ));
        }
    }
    let mut out: Vec<Axis> = a
        .iter()
        .filter(|x| !over.iter().any(|n| Some(n) == x.name.as_ref()))
        .cloned()
        .collect();
    for axis in b {
        if over.iter().any(|n| Some(n) == axis.name.as_ref()) {
            continue;
        }
        if !out
            .iter()
            .any(|x| x.name == axis.name && axis.name.is_some())
        {
            out.push(axis.clone());
        }
    }
    Ok(out)
}

/// A compact structural fingerprint of a type, for instantiation caching.
pub(crate) fn fingerprint(ty: &Ty) -> String {
    match ty {
        Ty::Unknown => "?".into(),
        Ty::None => "none".into(),
        Ty::Bool => "bool".into(),
        Ty::Int => "int".into(),
        Ty::Float => "float".into(),
        Ty::Text => "text".into(),
        Ty::List(inner) => format!("list<{}>", fingerprint(inner)),
        Ty::Range => "range".into(),
        Ty::Object => "obj".into(),
        Ty::Function => "fn".into(),
        Ty::LayerInstance(name) => format!("layer:{name}"),
        Ty::Chain => "chain".into(),
        Ty::Optional(inner) => format!("{}?", fingerprint(inner)),
        Ty::Quantity(dim) => format!(
            "unit{}",
            dim.0
                .iter()
                .map(|e| e.to_string())
                .collect::<Vec<_>>()
                .join(",")
        ),
        Ty::Tensor(axes) => format!(
            "tensor[{}]",
            axes.iter()
                .map(|a| format!(
                    "{}:{}",
                    a.name.clone().unwrap_or_else(|| "_".into()),
                    a.size.map(|s| s.to_string()).unwrap_or_else(|| "?".into())
                ))
                .collect::<Vec<_>>()
                .join(",")
        ),
    }
}
