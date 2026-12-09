//! Static checking for Galva: name resolution, type inference and named-axis
//! shape checking — the promise that shape mistakes are caught before running.
//!
//! The checker's first law: **never a false positive**. When a type or shape is
//! not statically knowable, the checker stays silent rather than guess. An error
//! it reports is an error the program really has: a failure a run can reach,
//! or a rule the spec mandates — using a value that may be `none` without
//! checking it first (SPEC §4.1, ADR 0007) is wrong even on a run that happens
//! to take the other path.

use std::collections::HashMap;

use galva_diagnostics::Span;
use galva_diagnostics::{Diagnostic, Diagnostics, Label};
use galva_syntax::ast::*;
use galva_syntax::parser::parse_str;

/// What a condition proves: variables retyped by name.
type Facts = Vec<(String, Ty)>;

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
    /// `T?` — a `T` on some paths, `none` on others (ADR 0007).
    Optional(Box<Ty>),
}

impl Ty {
    /// Whether this value may be absent — `none` itself or an optional.
    fn may_be_none(&self) -> bool {
        matches!(self, Ty::None | Ty::Optional(_))
    }

    /// The type once a check proved the value present. A value known to be
    /// `none` cannot be present — that branch is dead, so it stays silent.
    fn present(&self) -> Ty {
        match self {
            Ty::Optional(inner) => (**inner).clone(),
            Ty::None => Ty::Unknown,
            other => other.clone(),
        }
    }

    /// Where two paths meet (ADR 0007 merge table).
    fn join(&self, other: &Ty) -> Ty {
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

    /// Optional-ness does not cross calls yet (ADR 0007): a none-ish
    /// argument or return becomes unknown, checked in silence.
    fn across_call(self) -> Ty {
        if self.may_be_none() {
            Ty::Unknown
        } else {
            self
        }
    }
}

/// A name in scope, with what the checker knows about it.
#[derive(Debug, Clone)]
struct Binding {
    ty: Ty,
    /// Constant integer value when the binding is a compile-time integer.
    const_int: Option<i64>,
    /// Where the `none` this binding may hold came from — the "why" of E0110.
    origin: Option<Span>,
}

#[derive(Default, Clone)]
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
    /// For each enclosing loop, the states of paths that left the body early
    /// through `break` or `continue` — they reach the loop's merge too.
    loop_exits: Vec<Vec<Vec<Scope>>>,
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
            loop_exits: Vec::new(),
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
                    origin: None,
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

    /// `name = value` reassigns the nearest existing binding and declares in
    /// the current block otherwise (SPEC §4) — so a write inside a branch
    /// reaches the merge after it.
    fn assign(&mut self, name: &str, binding: Binding) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some(slot) = scope.names.get_mut(name) {
                *slot = binding;
                return;
            }
        }
        self.define(name, binding);
    }

    /// Apply what a condition proved: each fact retypes the nearest binding.
    fn narrow(&mut self, facts: &[(String, Ty)]) {
        for (name, ty) in facts {
            for scope in self.scopes.iter_mut().rev() {
                if let Some(slot) = scope.names.get_mut(name) {
                    slot.ty = ty.clone();
                    if !ty.may_be_none() {
                        slot.origin = None;
                    }
                    break;
                }
            }
        }
    }

    /// What a condition proves about plain variables: (when true, when false).
    /// Only variables that may be none narrow — a check on a value known to
    /// be present proves nothing new, and narrowing it to `none` would flag
    /// uses in a branch that never runs.
    fn facts(&self, cond: &Expr) -> (Facts, Facts) {
        match &cond.kind {
            ExprKind::Binary {
                op: op @ (BinOp::Eq | BinOp::NotEq),
                left,
                right,
            } => {
                let name = match (&left.kind, &right.kind) {
                    (ExprKind::Ident(n), ExprKind::NoneLit)
                    | (ExprKind::NoneLit, ExprKind::Ident(n)) => n,
                    _ => return (vec![], vec![]),
                };
                let Some(b) = self.lookup(name).filter(|b| b.ty.may_be_none()) else {
                    return (vec![], vec![]);
                };
                let present = vec![(name.clone(), b.ty.present())];
                let absent = vec![(name.clone(), Ty::None)];
                if *op == BinOp::NotEq {
                    (present, absent)
                } else {
                    (absent, present)
                }
            }
            ExprKind::Unary {
                op: UnOp::Not,
                operand,
            } => {
                let (t, f) = self.facts(operand);
                (f, t)
            }
            ExprKind::Binary {
                op: BinOp::And,
                left,
                right,
            } => {
                let (mut t, _) = self.facts(left);
                t.extend(self.facts(right).0);
                (t, vec![])
            }
            ExprKind::Binary {
                op: BinOp::Or,
                left,
                right,
            } => {
                let (_, mut f) = self.facts(left);
                f.extend(self.facts(right).1);
                (vec![], f)
            }
            _ => (vec![], vec![]),
        }
    }

    /// Merge the states of the paths that reach one point (ADR 0007). Only
    /// the bindings that existed before the fork matter — the rest died with
    /// their block.
    fn merge(before: &[Scope], outs: &[Vec<Scope>]) -> Vec<Scope> {
        let mut merged = before.to_vec();
        for (i, scope) in merged.iter_mut().enumerate() {
            for (name, binding) in scope.names.iter_mut() {
                let mut found = outs.iter().filter_map(|o| o.get(i)?.names.get(name));
                let Some(first) = found.next() else { continue };
                let mut ty = first.ty.clone();
                let mut const_int = first.const_int;
                let mut origin = first.origin;
                for other in found {
                    ty = ty.join(&other.ty);
                    if const_int != other.const_int {
                        const_int = None;
                    }
                    origin = origin.or(other.origin);
                }
                *binding = Binding {
                    ty,
                    const_int,
                    origin,
                };
            }
        }
        merged
    }

    /// Check a loop body: it may run zero times, so after the loop each
    /// variable holds the merge of before, the end of the body, and every
    /// path that left early through `break` or `continue`.
    fn check_loop(&mut self, entry: &[(String, Ty)], vars: &[Ident], body: &Block) {
        let before = self.scopes.clone();
        self.narrow(entry);
        self.scopes.push(Scope::default());
        for var in vars {
            self.define(
                &var.name,
                Binding {
                    ty: Ty::Unknown,
                    const_int: None,
                    origin: None,
                },
            );
        }
        self.loop_exits.push(Vec::new());
        self.check_block(&body.stmts);
        let mut outs = self.loop_exits.pop().unwrap_or_default();
        self.scopes.pop();
        outs.push(std::mem::take(&mut self.scopes));
        outs.push(before.clone());
        self.scopes = Self::merge(&before, &outs);
    }

    /// Check one branch body in its own block. Its end state joins `outs`
    /// when the branch can finish; a `break`/`continue` hands it to the
    /// enclosing loop instead, and a `return` leaves for good.
    fn check_branch(&mut self, stmts: &[Stmt], outs: &mut Vec<Vec<Scope>>) {
        self.scopes.push(Scope::default());
        self.check_block(stmts);
        self.scopes.pop();
        match stmts.last().map(|s| &s.kind) {
            Some(StmtKind::Break | StmtKind::Continue) => {
                let state = std::mem::take(&mut self.scopes);
                if let Some(exits) = self.loop_exits.last_mut() {
                    exits.push(state);
                }
            }
            _ if ends_flow(stmts) => {}
            _ => outs.push(std::mem::take(&mut self.scopes)),
        }
    }

    /// Where a `none` reaching this expression came from, for the "why".
    fn origin_of(&self, expr: &Expr, ty: &Ty) -> Option<Span> {
        if !ty.may_be_none() {
            return None;
        }
        match &expr.kind {
            ExprKind::Ident(name) => self.lookup(name).and_then(|b| b.origin),
            _ => Some(expr.span),
        }
    }

    /// A use needs a real value (ADR 0007): `none` or `T?` here is E0110.
    fn require_value(&mut self, expr: &Expr, ty: &Ty, role: &str) {
        if !ty.may_be_none() {
            return;
        }
        let definite = matches!(ty, Ty::None);
        let (headline, why, fix) = match &expr.kind {
            ExprKind::Ident(name) if definite => (
                format!("`{name}` is none here, so it has no value to use"),
                format!("every path to this line leaves `{name}` as none"),
                format!("give `{name}` a value before this line"),
            ),
            ExprKind::Ident(name) => (
                format!("`{name}` may be none here — check it before using it"),
                format!("on at least one path to this line, `{name}` is still none"),
                format!(
                    "check it first with `if {name} != none {{ … }}`, or give a default with `{name} ?? fallback`"
                ),
            ),
            _ if definite => (
                "this value is none, so it has no value to use".to_string(),
                "the expression always produces none".to_string(),
                "use a real value here".to_string(),
            ),
            _ => (
                "this value may be none here — check it before using it".to_string(),
                "on at least one path, the expression produces none".to_string(),
                "bind it to a variable and check it with `!= none`, or add a default with `??`"
                    .to_string(),
            ),
        };
        let mut d = Diagnostic::error(headline)
            .with_code("E0110")
            .with_label(Label::primary(expr.span, format!("{role} needs a value")));
        if let ExprKind::Ident(_) = &expr.kind
            && let Some(origin) = self.origin_of(expr, ty)
        {
            d = d.with_label(Label::secondary(origin, "none comes from here"));
        }
        self.error(expr.span, d.why(why).fix(fix));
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
                        origin: None,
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
                        origin: None,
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
            StmtKind::Assign { targets, op, value } => {
                let mut vt = self.infer(value);
                let mut const_int = const_int(value, self);
                if *op != AssignOp::Assign {
                    // `x += v` is `x = x + v` — the target is a use.
                    if let [target] = targets.as_slice() {
                        let tt = self.infer(target);
                        self.require_value(target, &tt, "this compound assignment");
                    }
                    vt = Ty::Unknown;
                    const_int = None;
                }
                let origin = self.origin_of(value, &vt);
                // Destructuring spreads a list over names: what each element
                // holds is not tracked, so none-ness stays silent there.
                if targets.len() > 1 && vt.may_be_none() {
                    vt = Ty::Unknown;
                }
                for target in targets {
                    if let ExprKind::Ident(name) = &target.kind {
                        self.assign(
                            name,
                            Binding {
                                ty: vt.clone(),
                                const_int,
                                origin,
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
                            origin: None,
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
                // Each branch sees its condition true and every earlier one
                // false; the implicit "none taken" path sees them all false.
                let before = self.scopes.clone();
                let mut earlier_false: Facts = Vec::new();
                let mut outs = Vec::new();
                for (cond, body) in branches {
                    self.scopes = before.clone();
                    self.narrow(&earlier_false);
                    self.infer(cond);
                    let (when_true, when_false) = self.facts(cond);
                    self.narrow(&when_true);
                    self.check_branch(&body.stmts, &mut outs);
                    earlier_false.extend(when_false);
                }
                self.scopes = before.clone();
                self.narrow(&earlier_false);
                match else_body {
                    Some(body) => self.check_branch(&body.stmts, &mut outs),
                    None => outs.push(std::mem::take(&mut self.scopes)),
                }
                self.scopes = if outs.is_empty() {
                    before
                } else {
                    Self::merge(&before, &outs)
                };
            }
            StmtKind::For { vars, iter, body } => {
                let it = self.infer(iter);
                self.require_value(iter, &it, "a `for` loop");
                self.check_loop(&[], vars, body);
            }
            StmtKind::While { cond, body } => {
                self.infer(cond);
                let (when_true, _) = self.facts(cond);
                self.check_loop(&when_true, &[], body);
            }
            StmtKind::Every { period, body, .. } => {
                self.infer(period);
                self.check_loop(&[], &[], body);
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
                let mut none_inside = false;
                for entry in entries {
                    let t = self.infer(&entry.value);
                    none_inside |= t.may_be_none();
                    if matches!(elem, Ty::Unknown) {
                        elem = t;
                    }
                }
                // Element none-ness is not tracked (ADR 0007 tracks variables).
                Ty::List(Box::new(if none_inside { Ty::Unknown } else { elem }))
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
            ExprKind::Unary { op, operand } => {
                let t = self.infer(operand);
                let role = match op {
                    UnOp::Neg => "`-`",
                    UnOp::Not => "`not`",
                };
                self.require_value(operand, &t, role);
                t
            }
            ExprKind::Binary { op, left, right } => self.infer_binary(*op, left, right, expr.span),
            ExprKind::Member { object, name } => self.infer_member(object, &name.name, expr.span),
            ExprKind::Index { object, indices } => {
                let ot = self.infer(object);
                self.require_value(object, &ot, "indexing");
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
        // `and`/`or` check their right side with the left side's proof in
        // force: `x != none and x > 0`, `x == none or x > 0`.
        if matches!(op, BinOp::And | BinOp::Or) {
            let (when_true, when_false) = self.facts(left);
            let saved = self.scopes.clone();
            self.narrow(if op == BinOp::And {
                &when_true
            } else {
                &when_false
            });
            self.infer(right);
            self.scopes = saved;
            return Ty::Bool;
        }
        let rt = self.infer(right);
        match op {
            BinOp::Lt | BinOp::LtEq | BinOp::Gt | BinOp::GtEq => {
                self.require_value(left, &lt, "a comparison");
                self.require_value(right, &rt, "a comparison");
            }
            BinOp::In => self.require_value(right, &rt, "`in`"),
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow => {
                self.require_value(left, &lt, "arithmetic");
                self.require_value(right, &rt, "arithmetic");
            }
            _ => {}
        }
        if op == BinOp::NullCoalesce {
            return match lt {
                Ty::Optional(inner) if !matches!(*inner, Ty::Unknown) => *inner,
                Ty::Unknown | Ty::None | Ty::Optional(_) => rt,
                other => other,
            };
        }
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
        self.require_value(object, &ot, "member access");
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
                self.require_value(object, &rt, "a method call");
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
            if let Some(ty) = self.lookup(name).map(|b| b.ty.clone()) {
                self.require_value(callee, &ty, "this call");
            }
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
                            origin: None,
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
                            origin: None,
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
                    ty: args.get(i).cloned().unwrap_or(Ty::Unknown).across_call(),
                    const_int: None,
                    origin: None,
                },
            );
        }
        let outer_returns = std::mem::take(&mut self.returns);
        if let FnBody::Block(block) = &f.body {
            self.check_block(&block.stmts);
        }
        let ret = self
            .returns
            .first()
            .cloned()
            .unwrap_or(Ty::Unknown)
            .across_call();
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

/// Whether a block can never finish normally — its last statement leaves
/// through `return`, `break` or `continue`, or is an `if` whose every branch
/// does.
fn ends_flow(stmts: &[Stmt]) -> bool {
    match stmts.last().map(|s| &s.kind) {
        Some(StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue) => true,
        Some(StmtKind::If {
            branches,
            else_body: Some(else_body),
        }) => branches.iter().all(|(_, b)| ends_flow(&b.stmts)) && ends_flow(&else_body.stmts),
        _ => false,
    }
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
        Ty::Optional(inner) => format!("{}?", fingerprint(inner)),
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
