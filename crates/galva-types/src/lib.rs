//! Static checking for Galva: name resolution, type inference and named-axis
//! shape checking — the promise that shape mistakes are caught before running.
//!
//! The checker's first law: **never a false positive**. When a type or shape is
//! not statically knowable, the checker stays silent rather than guess. An error
//! it reports is an error the program really has.

use std::collections::HashMap;

use galva_diagnostics::Span;
use galva_diagnostics::{Diagnostic, Diagnostics, Label};
use galva_syntax::ast::*;
use galva_syntax::parser::parse_str;

/// One axis of a statically known tensor shape.
#[derive(Debug, Clone, PartialEq)]
struct Axis {
    /// `None` for opaque axes (positional literals) — compatible with anything.
    name: Option<String>,
    size: Option<i64>,
}

/// Statically inferred type. `Unknown` is not an error — it is honesty.
#[derive(Debug, Clone, PartialEq)]
enum Ty {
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
    Tensor(Vec<Axis>),
}

/// A name in scope, with what the checker knows about it.
#[derive(Debug, Clone)]
struct Binding {
    ty: Ty,
    /// Constant integer value when the binding is a compile-time integer.
    const_int: Option<i64>,
}

#[derive(Default)]
struct Scope {
    names: HashMap<String, Binding>,
}

/// The checking engine: a scope stack plus accumulated diagnostics.
pub struct Checker {
    scopes: Vec<Scope>,
    pub diagnostics: Diagnostics,
    /// Top-level user functions, for checking calls through their bodies.
    functions: HashMap<String, FnDecl>,
    /// (function, argument fingerprint) pairs already instantiated — recursion
    /// and repeated calls never re-check the same body the same way.
    instantiated: std::collections::HashSet<String>,
    /// Return types captured while checking the current function body.
    returns: Vec<Ty>,
    depth: usize,
    /// Directory of the file being checked — `use "./x.gva"` resolves from here.
    pub base_dir: Option<std::path::PathBuf>,
    /// Module files already checked — each one is checked once.
    modules: std::collections::HashSet<std::path::PathBuf>,
}

impl Default for Checker {
    fn default() -> Self {
        Self::new()
    }
}

impl Checker {
    pub fn new() -> Self {
        let mut checker = Self {
            scopes: vec![Scope::default()],
            diagnostics: Diagnostics::new(),
            functions: HashMap::new(),
            instantiated: std::collections::HashSet::new(),
            returns: Vec::new(),
            depth: 0,
            base_dir: None,
            modules: std::collections::HashSet::new(),
        };
        // Names every program can use without defining them.
        for name in [
            "print",
            "len",
            "range",
            "str",
            "int",
            "float",
            "keys",
            "values",
            "zeros",
            "ones",
            "randn",
            "tensor",
            "iota",
            "causalMask",
            "softmax",
            "crossEntropy",
            "gather",
            "argmax",
            "idxImages",
            "idxLabels",
            "charTokens",
            "detokenize",
            "dot",
            "narrow",
            "mean",
            "sum",
            "relu",
            "sigmoid",
            "tanh",
            "exp",
            "log",
            "sqrt",
            "accuracy",
        ] {
            checker.define(
                name,
                Binding {
                    ty: Ty::Function,
                    const_int: None,
                },
            );
        }
        checker
    }

    fn define(&mut self, name: &str, binding: Binding) {
        if let Some(scope) = self.scopes.last_mut() {
            scope.names.insert(name.to_string(), binding);
        }
    }

    fn lookup(&self, name: &str) -> Option<&Binding> {
        for scope in self.scopes.iter().rev() {
            if let Some(b) = scope.names.get(name) {
                return Some(b);
            }
        }
        None
    }

    fn nearest_name(&self, target: &str) -> Option<String> {
        let mut best: Option<(usize, String)> = None;
        for scope in &self.scopes {
            for name in scope.names.keys() {
                let d = levenshtein(name, target);
                if d <= 2 && best.as_ref().is_none_or(|(bd, _)| d < *bd) {
                    best = Some((d, name.clone()));
                }
            }
        }
        best.map(|(_, n)| n)
    }

    fn error(&mut self, span: Span, d: Diagnostic) {
        let _ = span;
        self.diagnostics.push(d);
    }

    /// Check a whole program: resolve names, infer types, verify shapes.
    pub fn check_program(&mut self, program: &Program) {
        // First collect every top-level name, so forward references between
        // top-level functions resolve — matching the interpreter.
        for stmt in &program.stmts {
            if let StmtKind::Fn(f) = &stmt.kind {
                self.functions.insert(f.name.name.clone(), f.clone());
                self.define(
                    &f.name.name,
                    Binding {
                        ty: Ty::Function,
                        const_int: None,
                    },
                );
            }
        }
        self.check_block(&program.stmts);
    }

    fn check_block(&mut self, stmts: &[Stmt]) {
        // Hoist assignments within this block and its nested branches, so use
        // order inside a block never produces false positives — the interpreter
        // binds dynamically, and the checker must not be stricter than reality.
        let mut assigned = Vec::new();
        collect_assignments(stmts, &mut assigned);
        for name in assigned {
            if self.lookup(&name).is_none() {
                self.define(
                    &name,
                    Binding {
                        ty: Ty::Unknown,
                        const_int: None,
                    },
                );
            }
        }
        for stmt in stmts {
            self.check_stmt(stmt);
        }
    }

    fn check_stmt(&mut self, stmt: &Stmt) {
        match &stmt.kind {
            StmtKind::Use(path) => {
                self.check_use(path, stmt.span);
            }
            StmtKind::Expr(expr) => {
                self.infer(expr);
            }
            StmtKind::Assign {
                targets,
                op: _,
                value,
            } => {
                let vt = self.infer(value);
                let const_int = const_int(value, self);
                for target in targets {
                    if let ExprKind::Ident(name) = &target.kind {
                        self.define(
                            name,
                            Binding {
                                ty: vt.clone(),
                                const_int,
                            },
                        );
                    }
                }
            }
            StmtKind::Fn(f) => {
                self.scopes.push(Scope::default());
                for param in &f.params {
                    self.define(
                        &param.name.name,
                        Binding {
                            ty: Ty::Unknown,
                            const_int: None,
                        },
                    );
                }
                if let FnBody::Block(block) = &f.body {
                    self.check_block(&block.stmts);
                }
                self.scopes.pop();
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                for (cond, body) in branches {
                    self.infer(cond);
                    self.scopes.push(Scope::default());
                    self.check_block(&body.stmts);
                    self.scopes.pop();
                }
                if let Some(body) = else_body {
                    self.scopes.push(Scope::default());
                    self.check_block(&body.stmts);
                    self.scopes.pop();
                }
            }
            StmtKind::For { vars, iter, body } => {
                self.infer(iter);
                self.scopes.push(Scope::default());
                for var in vars {
                    self.define(
                        &var.name,
                        Binding {
                            ty: Ty::Unknown,
                            const_int: None,
                        },
                    );
                }
                self.check_block(&body.stmts);
                self.scopes.pop();
            }
            StmtKind::While { cond, body } => {
                self.infer(cond);
                self.scopes.push(Scope::default());
                self.check_block(&body.stmts);
                self.scopes.pop();
            }
            StmtKind::Return(Some(value)) => {
                let t = self.infer(value);
                self.returns.push(t);
            }
            _ => {}
        }
    }

    /// Infer the type of an expression, emitting diagnostics for real problems.
    fn infer(&mut self, expr: &Expr) -> Ty {
        match &expr.kind {
            ExprKind::Int(_) => Ty::Int,
            ExprKind::Float(_) => Ty::Float,
            ExprKind::Text(_) => Ty::Text,
            ExprKind::TextInterp(parts) => {
                // Interpolated expressions are real expressions — check them.
                for part in parts {
                    if let InterpPart::Expr(inner) = part {
                        self.infer(inner);
                    }
                }
                Ty::Text
            }
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::NoneLit => Ty::None,
            ExprKind::Unit { .. } | ExprKind::Percent(_) => Ty::Float,
            ExprKind::Range { .. } => Ty::Range,
            ExprKind::Object(_) => Ty::Object,
            ExprKind::Lambda { .. } => Ty::Function,
            ExprKind::List(entries) => {
                let mut elem = Ty::Unknown;
                for entry in entries {
                    let t = self.infer(&entry.value);
                    if matches!(elem, Ty::Unknown) {
                        elem = t;
                    }
                }
                Ty::List(Box::new(elem))
            }
            ExprKind::Ident(name) => match self.lookup(name) {
                Some(b) => b.ty.clone(),
                None => {
                    let mut d = Diagnostic::error(format!("there is no `{name}` in scope"))
                        .with_code("E0101")
                        .with_label(Label::primary(
                            expr.span,
                            "not defined here or anywhere visible",
                        ));
                    if let Some(close) = self.nearest_name(name) {
                        d = d.fix(format!("did you mean `{close}`?"));
                    }
                    self.error(expr.span, d);
                    Ty::Unknown
                }
            },
            ExprKind::Unary { operand, .. } => self.infer(operand),
            ExprKind::Binary { op, left, right } => self.infer_binary(*op, left, right, expr.span),
            ExprKind::Member { object, name } => self.infer_member(object, &name.name, expr.span),
            ExprKind::Index { object, indices } => {
                let ot = self.infer(object);
                for idx in indices {
                    self.infer(idx);
                }
                match ot {
                    Ty::List(inner) => (*inner).clone(),
                    Ty::Tensor(axes) if !axes.is_empty() => {
                        Ty::Tensor(axes[axes.len().saturating_sub(1)..].to_vec())
                    }
                    _ => Ty::Unknown,
                }
            }
            ExprKind::Call { callee, args, .. } => self.infer_call(callee, args, expr.span),
            ExprKind::Repeat { count, body, .. } => {
                self.infer(count);
                self.scopes.push(Scope::default());
                self.check_block(&body.stmts);
                self.scopes.pop();
                Ty::Unknown
            }
        }
    }

    fn infer_binary(&mut self, op: BinOp, left: &Expr, right: &Expr, span: Span) -> Ty {
        let lt = self.infer(left);
        let rt = self.infer(right);
        match op {
            BinOp::Eq
            | BinOp::NotEq
            | BinOp::Lt
            | BinOp::LtEq
            | BinOp::Gt
            | BinOp::GtEq
            | BinOp::And
            | BinOp::Or
            | BinOp::In => Ty::Bool,
            BinOp::Pipe | BinOp::NullCoalesce => rt,
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow => {
                // Tensor arithmetic: shapes broadcast by name — check compatibility.
                if let (Ty::Tensor(a), Ty::Tensor(b)) = (&lt, &rt) {
                    if !a.is_empty()
                        && !b.is_empty()
                        && let Err(message) = broadcast(a, b)
                    {
                        self.error(
                            span,
                            Diagnostic::error(message)
                                .with_code("E0201")
                                .with_label(Label::primary(span, "in this operation")),
                        );
                        return Ty::Unknown;
                    }
                    match broadcast(a, b) {
                        Ok(axes) => return Ty::Tensor(axes),
                        Err(message) => {
                            self.error(
                                span,
                                Diagnostic::error(message)
                                    .with_code("E0201")
                                    .with_label(Label::primary(span, "in this operation")),
                            );
                            return Ty::Unknown;
                        }
                    }
                }
                if matches!(lt, Ty::Unknown) || matches!(rt, Ty::Unknown) {
                    return Ty::Unknown;
                }
                if matches!(lt, Ty::Tensor(_)) {
                    return lt;
                }
                if matches!(rt, Ty::Tensor(_)) {
                    return rt;
                }
                if matches!(lt, Ty::Float) || matches!(rt, Ty::Float) {
                    return Ty::Float;
                }
                if matches!(lt, Ty::Int) && matches!(rt, Ty::Int) {
                    return Ty::Int;
                }
                if matches!(lt, Ty::Text) && matches!(rt, Ty::Text) && op == BinOp::Add {
                    return Ty::Text;
                }
                Ty::Unknown
            }
        }
    }

    fn infer_member(&mut self, object: &Expr, name: &str, _span: Span) -> Ty {
        let ot = self.infer(object);
        if name == "grad" && matches!(ot, Ty::Tensor(_)) {
            return ot;
        }
        if name == "vocab" || name == "tokens" {
            return Ty::Unknown;
        }
        if name == "output" {
            return Ty::Unknown;
        }
        Ty::Unknown
    }

    fn infer_call(&mut self, callee: &Expr, args: &[Arg], span: Span) -> Ty {
        // Method call or plain call — find the function name and the receiver.
        let (fname, receiver) = match &callee.kind {
            ExprKind::Ident(name) => (name.clone(), None),
            ExprKind::Member { object, name } => {
                let rt = self.infer(object);
                (name.name.clone(), Some(rt))
            }
            _ => {
                for arg in args {
                    self.infer(&arg.value);
                }
                return Ty::Unknown;
            }
        };
        // Plain calls to an undefined name: `inference on the callee` would
        // double-report member objects, only report for bare idents.
        if receiver.is_none()
            && let ExprKind::Ident(name) = &callee.kind
        {
            {
                if self.lookup(name).is_none() {
                    let mut d = Diagnostic::error(format!("there is no `{name}` in scope"))
                        .with_code("E0101")
                        .with_label(Label::primary(callee.span, "not defined anywhere visible"));
                    if let Some(close) = self.nearest_name(name) {
                        d = d.fix(format!("did you mean `{close}`?"));
                    }
                    self.error(callee.span, d);
                }
            }
        }

        // Axis positions are never evaluated as expressions (SPEC §6.1):
        // the positional arguments of `rename`, `split`, `merge` name axes.
        // (`causalMask` takes a size value, and `into:` entries draw their
        // sizes from same-named variables — those are real expressions.)
        let axis_positions = matches!(fname.as_str(), "rename" | "split" | "merge");
        let positional: Vec<Ty> = args
            .iter()
            .filter(|a| a.name.is_none())
            .map(|a| {
                if axis_positions {
                    Ty::Unknown
                } else {
                    self.infer(&a.value)
                }
            })
            .collect();
        let named: Vec<(&str, &Expr)> = args
            .iter()
            .filter_map(|a| a.name.as_ref().map(|n| (n.name.as_str(), &a.value)))
            .collect();
        for (n, v) in &named {
            if *n != "over" {
                self.infer(v);
            }
        }

        let builtin = self.apply_builtin(&fname, receiver.clone(), &positional, &named, args, span);
        if !matches!(builtin, Ty::Unknown) {
            return builtin;
        }
        // A user function: check the body with the arguments' real types, so
        // shape knowledge flows through instead of dying at the boundary.
        if receiver.is_none()
            && let Some(ret) = self.instantiate(&fname, &positional)
        {
            return ret;
        }
        builtin
    }

    /// Semantics of the tensor builtins. Returns `Some(ty)` when the name is a
    /// known builtin, `None` when it is a user function (type unknown).
    fn apply_builtin(
        &mut self,
        fname: &str,
        receiver: Option<Ty>,
        positional: &[Ty],
        named: &[(&str, &Expr)],
        args: &[Arg],
        span: Span,
    ) -> Ty {
        let shape_of_first_arg = || -> Option<Vec<Axis>> {
            args.first()
                .filter(|a| a.name.is_none())
                .and_then(|a| shape_literal(&a.value, self))
        };
        match fname {
            "zeros" | "ones" | "randn" | "iota" => match shape_of_first_arg() {
                Some(axes) => {
                    self.check_duplicate_axes(&axes, span);
                    Ty::Tensor(axes)
                }
                None => Ty::Tensor(vec![]),
            },
            "tensor" => Ty::Tensor(vec![]),
            "causalMask" => Ty::Tensor(vec![
                Axis {
                    name: Some("tokens".into()),
                    size: None,
                },
                Axis {
                    name: Some("keys".into()),
                    size: None,
                },
            ]),
            "softmax" | "detach" | "zerosLike" | "relu" | "sigmoid" | "tanh" | "exp" | "log"
            | "sqrt" => receiver
                .or_else(|| positional.first().cloned())
                .unwrap_or(Ty::Unknown),
            "sum" | "mean" => {
                // Reduction over axes listed in `over` — or to a scalar.
                let base = receiver.or_else(|| positional.first().cloned());
                match base {
                    Some(Ty::Tensor(axes)) => {
                        let over = over_axes(named, self);
                        match over {
                            Some(names) => {
                                for n in &names {
                                    if !axes.iter().any(|a| a.name.as_deref() == Some(n.as_str())) {
                                        self.error(
                                            span,
                                            Diagnostic::error(format!(
                                                "this tensor has no `{n}` axis"
                                            ))
                                            .with_code("E0202")
                                            .with_label(Label::primary(span, "reduced here")),
                                        );
                                    }
                                }
                                let remaining: Vec<Axis> = axes
                                    .into_iter()
                                    .filter(|a| {
                                        a.name.as_ref().is_none_or(|an| !names.contains(an))
                                    })
                                    .collect();
                                if remaining.is_empty() {
                                    Ty::Tensor(vec![])
                                } else {
                                    Ty::Tensor(remaining)
                                }
                            }
                            None => Ty::Tensor(vec![]),
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            "dot" => {
                // a.dot(b, over: [names]) or dot(a, b, over: [names])
                let (ta, tb) = if receiver.is_some() {
                    (receiver.clone(), positional.first().cloned())
                } else {
                    (positional.first().cloned(), positional.get(1).cloned())
                };
                if let (Some(Ty::Tensor(a)), Some(Ty::Tensor(b))) = (ta, tb) {
                    let over = over_axes(named, self).unwrap_or_default();
                    if a.is_empty() || b.is_empty() {
                        // One side's shape is not statically known — silence,
                        // never a guess (scalar tensors do not contract in practice).
                        return Ty::Unknown;
                    }
                    match contract_checked(&a, &b, &over) {
                        Ok(axes) => return Ty::Tensor(axes),
                        Err(message) => {
                            self.error(
                                span,
                                Diagnostic::error(message)
                                    .with_code("E0201")
                                    .with_label(Label::primary(span, "in this contraction")),
                            );
                            return Ty::Unknown;
                        }
                    }
                }
                Ty::Unknown
            }
            "narrow" => receiver
                .or_else(|| positional.first().cloned())
                .unwrap_or(Ty::Unknown),
            "gather" => {
                // gather(table, ids, over: axis) — the `over` axis of the table is
                // replaced by the shape of the ids.
                let table = receiver.or_else(|| positional.first().cloned());
                let ids = positional.get(1).cloned();
                match (table, ids) {
                    (Some(Ty::Tensor(t)), Some(Ty::Tensor(i))) => {
                        let over = over_axes(named, self).and_then(|v| v.first().cloned());
                        match over {
                            Some(axis_name) => {
                                if !t
                                    .iter()
                                    .any(|a| a.name.as_deref() == Some(axis_name.as_str()))
                                {
                                    self.error(
                                        span,
                                        Diagnostic::error(format!(
                                            "this tensor has no `{axis_name}` axis to gather over"
                                        ))
                                        .with_code("E0202")
                                        .with_label(Label::primary(span, "gathered here")),
                                    );
                                    return Ty::Unknown;
                                }
                                let mut out: Vec<Axis> = t
                                    .into_iter()
                                    .filter(|a| a.name.as_deref() != Some(axis_name.as_str()))
                                    .collect();
                                out.extend(i);
                                Ty::Tensor(out)
                            }
                            None => Ty::Unknown,
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            "argmax" => {
                let base = receiver.or_else(|| positional.first().cloned());
                match base {
                    Some(Ty::Tensor(axes)) => {
                        let over = over_axes(named, self).and_then(|v| v.first().cloned());
                        match over {
                            Some(name) => Ty::Tensor(
                                axes.into_iter()
                                    .filter(|a| a.name.as_deref() != Some(name.as_str()))
                                    .collect(),
                            ),
                            None => Ty::Tensor(vec![]),
                        }
                    }
                    _ => Ty::Unknown,
                }
            }
            "item" | "backward" => Ty::Unknown,
            "descend" => receiver.unwrap_or(Ty::Unknown),
            "rename" => {
                // rename(old, new) relabels axes — model it exactly.
                let pairs: Vec<(String, String)> = args
                    .iter()
                    .filter(|a| a.name.is_none())
                    .filter_map(|a| match &a.value.kind {
                        ExprKind::Ident(n) => Some(n.clone()),
                        _ => None,
                    })
                    .collect::<Vec<_>>()
                    .chunks(2)
                    .filter_map(|c| {
                        if c.len() == 2 {
                            Some((c[0].clone(), c[1].clone()))
                        } else {
                            None
                        }
                    })
                    .collect();
                match receiver {
                    Some(Ty::Tensor(mut axes)) => {
                        for (from, to) in &pairs {
                            for axis in &mut axes {
                                if axis.name.as_deref() == Some(from.as_str()) {
                                    axis.name = Some(to.clone());
                                }
                            }
                        }
                        Ty::Tensor(axes)
                    }
                    _ => receiver.unwrap_or(Ty::Unknown),
                }
            }
            "flat" | "split" | "merge" => Ty::Unknown,
            "crossEntropy" => Ty::Tensor(vec![]),
            "idxImages" | "idxLabels" | "charTokens" => Ty::Unknown,
            "detokenize" => Ty::Text,
            "print" => Ty::None,
            "len" => Ty::Int,
            "push" => receiver.unwrap_or(Ty::Unknown),
            _ => Ty::Unknown,
        }
    }

    /// Resolve a `use` statically: check the target file once, then bring the
    /// names it exports into scope. Files that cannot be read or parsed are
    /// silent here — the interpreter reports them plainly at run time, and
    /// guessing would only add noise.
    fn check_use(&mut self, path: &UsePath, _span: Span) {
        let resolved = match path {
            UsePath::File(rel, _) => {
                let base = self
                    .base_dir
                    .clone()
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                base.join(rel)
            }
            UsePath::Module(parts) => {
                let tail = parts
                    .iter()
                    .skip(1)
                    .map(|p| p.name.clone())
                    .collect::<Vec<_>>()
                    .join("/");
                let mut found = None;
                let mut dir = self
                    .base_dir
                    .clone()
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                loop {
                    for candidate in [
                        dir.join("std").join(format!("{tail}.gva")),
                        dir.join("std").join(&tail).join("mod.gva"),
                    ] {
                        if candidate.is_file() {
                            found = Some(candidate);
                            break;
                        }
                    }
                    if found.is_some() || !dir.pop() {
                        break;
                    }
                }
                match found {
                    Some(f) => f,
                    None => return,
                }
            }
        };
        let canonical = resolved.canonicalize().unwrap_or(resolved);
        if !self.modules.insert(canonical.clone()) {
            return;
        }
        let Ok(source) = std::fs::read_to_string(&canonical) else {
            return;
        };
        let parsed = parse_str(&source);
        // Names the module exports become visible to the importer.
        let saved_base = self.base_dir.clone();
        self.base_dir = canonical.parent().map(|p| p.to_path_buf());
        // Collect exported declarations first so they resolve inside the module too.
        for stmt in &parsed.program.stmts {
            match &stmt.kind {
                StmtKind::Fn(f) if f.exported => {
                    self.define(
                        &f.name.name,
                        Binding {
                            ty: Ty::Function,
                            const_int: None,
                        },
                    );
                }
                StmtKind::Layer(l)
                | StmtKind::Model(l)
                | StmtKind::Neuron(l)
                | StmtKind::Agent(l)
                    if l.exported =>
                {
                    self.define(
                        &l.name.name,
                        Binding {
                            ty: Ty::Function,
                            const_int: None,
                        },
                    );
                }
                _ => {}
            }
        }
        self.base_dir = saved_base;
    }

    /// Check a user function's body with parameters bound to the argument
    /// types at this call site — simple monomorphizing inference. The return
    /// type is whatever the body's `return` statements produce. Depth-capped;
    /// unknown arguments keep their silence.
    fn instantiate(&mut self, fname: &str, args: &[Ty]) -> Option<Ty> {
        let f = self.functions.get(fname)?.clone();
        if self.depth >= 8 {
            return Some(Ty::Unknown);
        }
        let fingerprint = format!(
            "{fname}({})",
            args.iter().map(fingerprint).collect::<Vec<_>>().join(",")
        );
        if !self.instantiated.insert(fingerprint) {
            return Some(Ty::Unknown);
        }
        self.depth += 1;
        self.scopes.push(Scope::default());
        for (i, param) in f.params.iter().enumerate() {
            self.scopes.last_mut()?.names.insert(
                param.name.name.clone(),
                Binding {
                    ty: args.get(i).cloned().unwrap_or(Ty::Unknown),
                    const_int: None,
                },
            );
        }
        let outer_returns = std::mem::take(&mut self.returns);
        if let FnBody::Block(block) = &f.body {
            self.check_block(&block.stmts);
        }
        let ret = self.returns.first().cloned().unwrap_or(Ty::Unknown);
        self.returns = outer_returns;
        self.scopes.pop();
        self.depth -= 1;
        Some(ret)
    }

    /// Reject duplicate axis names statically — the name is the identity.
    fn check_duplicate_axes(&mut self, axes: &[Axis], span: Span) {
        for (i, a) in axes.iter().enumerate() {
            if let Some(name) = &a.name
                && axes[..i]
                    .iter()
                    .any(|x| x.name.as_deref() == Some(name.as_str()))
            {
                self.error(
                        span,
                        Diagnostic::error(format!(
                            "two axes named `{name}` — in Galva the name is the axis, so a duplicate makes every reference ambiguous"
                        ))
                        .with_code("E0203")
                        .with_label(Label::primary(span, "in this shape"))
                        .fix("give the second axis its own name — for a square weight matrix, write `[dimIn, dim]` and contract over `dimIn`"),
                    );
            }
        }
    }
}

fn levenshtein(a: &str, b: &str) -> usize {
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

fn collect_assignments(stmts: &[Stmt], out: &mut Vec<String>) {
    for stmt in stmts {
        match &stmt.kind {
            StmtKind::Assign { targets, .. } => {
                for target in targets {
                    if let ExprKind::Ident(name) = &target.kind {
                        out.push(name.clone());
                    }
                }
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                for (_, body) in branches {
                    collect_assignments(&body.stmts, out);
                }
                if let Some(body) = else_body {
                    collect_assignments(&body.stmts, out);
                }
            }
            StmtKind::For { body, .. } | StmtKind::While { body, .. } => {
                collect_assignments(&body.stmts, out)
            }
            _ => {}
        }
    }
}

/// Fold a compile-time integer constant, following simple variable bindings.
fn const_int(expr: &Expr, checker: &Checker) -> Option<i64> {
    match &expr.kind {
        ExprKind::Int(raw) => raw.replace('_', "").parse().ok(),
        ExprKind::Ident(name) => checker.lookup(name).and_then(|b| b.const_int),
        ExprKind::Unary {
            op: UnOp::Neg,
            operand,
        } => const_int(operand, checker).map(|v| -v),
        ExprKind::Binary { op, left, right } => {
            let (l, r) = (const_int(left, checker)?, const_int(right, checker)?);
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
fn shape_literal(expr: &Expr, checker: &Checker) -> Option<Vec<Axis>> {
    if let ExprKind::List(entries) = &expr.kind {
        let mut axes = Vec::new();
        for entry in entries {
            if let Some(label) = &entry.label {
                axes.push(Axis {
                    name: Some(label.name.clone()),
                    size: const_int(&entry.value, checker),
                });
                continue;
            }
            match &entry.value.kind {
                ExprKind::Ident(name) => axes.push(Axis {
                    name: Some(name.clone()),
                    size: checker.lookup(name).and_then(|b| b.const_int),
                }),
                ExprKind::Int(_) => axes.push(Axis {
                    name: None,
                    size: const_int(&entry.value, checker),
                }),
                _ => return None,
            }
        }
        return Some(axes);
    }
    None
}

/// Read the axis names out of an `over: [a, b]` or `over: a` named argument.
fn over_axes(named: &[(&str, &Expr)], checker: &Checker) -> Option<Vec<String>> {
    let _ = checker;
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
fn broadcast(a: &[Axis], b: &[Axis]) -> Result<Vec<Axis>, String> {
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
fn contract_checked(a: &[Axis], b: &[Axis], over: &[String]) -> Result<Vec<Axis>, String> {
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
    // Batch axes must agree too.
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

/// Check a source string end to end: parse, then statically verify.
/// Parse errors and checking errors land in the same diagnostics bag.
pub fn check_source(source: &str) -> Diagnostics {
    let parsed = parse_str(source);
    let mut checker = Checker::new();
    checker.check_program(&parsed.program);
    dedupe(checker.diagnostics)
}

/// The same line checked through several instantiations reports once.
fn dedupe(diagnostics: Diagnostics) -> Diagnostics {
    let mut seen = std::collections::HashSet::new();
    let mut out = Diagnostics::new();
    for d in diagnostics.items {
        let key = format!(
            "{}:{}",
            d.message,
            d.labels.first().map(|l| l.span.start).unwrap_or(0)
        );
        if seen.insert(key) {
            out.push(d);
        }
    }
    out
}

/// A compact structural fingerprint of a type, for instantiation caching.
fn fingerprint(ty: &Ty) -> String {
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
