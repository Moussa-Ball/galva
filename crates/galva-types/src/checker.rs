//! Static checking engine: name resolution, type inference, named-axis
//! shape checking, `none` safety, physical units, and checked annotations.

use std::collections::{HashMap, HashSet};

use galva_diagnostics::{Diagnostic, Diagnostics, Label, Span};
use galva_syntax::ast::*;
use galva_syntax::parser::parse_str;

use crate::types::{
    Axis, Binding, Facts, LayerSig, Scope, Ty, broadcast, const_int, contract_checked, fingerprint,
    levenshtein, over_axes, shape_literal,
};
use crate::units::{Dim, format_dim, parse_unit};

const BUILTINS: &[&str] = &[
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
    "full",
    "randn",
    "weights",
    "tensor",
    "iota",
    "causalMask",
    "softmax",
    "crossEntropy",
    "adamFused",
    "gather",
    "concat",
    "argmax",
    "idxImages",
    "images",
    "audio",
    "spectrogram",
    "idxLabels",
    "charTokens",
    "trainTokenizer",
    "text",
    "detokenize",
    "train",
    "dot",
    "narrow",
    "mean",
    "sum",
    "relu",
    "sigmoid",
    "tanh",
    "sin",
    "cos",
    "exp",
    "log",
    "sqrt",
    "accuracy",
    "split",
    "merge",
    "rename",
    "flat",
    "descend",
    "backward",
    "conv1d",
    "upsample",
    "melSpectrogram",
    "conv2d",
    "maxPool2d",
    "avgPool2d",
    "readText",
    "textLines",
    // brain-inspired computation (SPEC §12)
    "network",
    "connect",
    "grid",
    "stdp",
    "spike",
    "pause",
    "spikes",
];

/// The checking engine: a scope stack plus accumulated diagnostics.
pub struct Checker {
    scopes: Vec<Scope>,
    pub diagnostics: Diagnostics,
    /// Top-level user functions, for checking calls through their bodies.
    functions: HashMap<String, FnDecl>,
    /// Declared `layer` / `model` signatures, for instantiation, member and `run` checks.
    layers: HashMap<String, LayerSig>,
    /// (function, argument fingerprint) pairs already instantiated — recursion
    /// and repeated calls never re-check the same body the same way.
    instantiated: HashSet<String>,
    /// Return types captured while checking the current function/run body.
    returns: Vec<(Ty, Span)>,
    depth: usize,
    /// Directory of the file being checked — `use "./x.gva"` resolves from here.
    pub base_dir: Option<std::path::PathBuf>,
    /// Module files already checked — each one is checked once.
    modules: HashSet<std::path::PathBuf>,
    /// Cached exports of checked modules (functions, layers, top-level bindings).
    module_exports: HashMap<std::path::PathBuf, ModuleExports>,
    /// For each enclosing loop, the states of paths that left the body early
    /// through `break` or `continue` — they reach the loop's merge too.
    loop_exits: Vec<Vec<Vec<Scope>>>,
}

#[derive(Clone, Default)]
struct ModuleExports {
    bindings: Vec<(String, Binding)>,
    functions: Vec<(String, FnDecl)>,
    layers: Vec<(String, LayerSig)>,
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
            layers: HashMap::new(),
            instantiated: HashSet::new(),
            returns: Vec::new(),
            depth: 0,
            base_dir: None,
            modules: HashSet::new(),
            module_exports: HashMap::new(),
            loop_exits: Vec::new(),
        };
        checker.define_builtins();
        checker
    }

    fn define_builtins(&mut self) {
        for name in BUILTINS {
            self.define(
                name,
                Binding {
                    ty: Ty::Function,
                    const_int: None,
                    origin: None,
                },
            );
        }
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

    fn validate_param_ty(&mut self, param: &Param) -> Option<Ty> {
        let annotation = param.ty.as_ref()?;
        match self.ty_of(annotation) {
            Some(t) => {
                if let Some(default) = &param.default {
                    let dt = self.infer(default);
                    if !Self::compatible(&t, &dt) {
                        self.annotation_mismatch(
                            default.span,
                            "this default value",
                            annotation.span,
                        );
                    }
                }
                Some(t)
            }
            None => {
                self.unknown_type_error(annotation);
                None
            }
        }
    }

    fn unknown_type_error(&mut self, annotation: &TypeExpr) {
        let name = match &annotation.kind {
            TypeKind::Named { name, .. } => name.name.clone(),
            _ => "this type".to_string(),
        };
        self.error(
            annotation.span,
            Diagnostic::error(format!("there is no type `{name}`"))
                .with_code("E0114")
                .with_label(Label::primary(annotation.span, "unknown type"))
                .why("annotations must name types the checker knows — see SPEC §5")
                .fix("check the spelling — bool, text, i64, f32, a unit like `ms`, list<T>, [axes], or T?"),
        );
    }

    fn check_fn_declaration(&mut self, f: &FnDecl) {
        let param_tys: Vec<Option<Ty>> =
            f.params.iter().map(|p| self.validate_param_ty(p)).collect();
        let ret_ty = match &f.ret {
            Some(r) => match self.ty_of(r) {
                Some(t) => Some(t),
                None => {
                    self.unknown_type_error(r);
                    None
                }
            },
            None => None,
        };
        self.scopes.push(Scope::default());
        for (param, ty) in f.params.iter().zip(param_tys.iter()) {
            self.define(
                &param.name.name,
                Binding {
                    ty: ty.clone().unwrap_or(Ty::Unknown),
                    const_int: None,
                    origin: None,
                },
            );
        }
        let outer_returns = std::mem::take(&mut self.returns);
        let mut expr_ret = None;
        match &f.body {
            FnBody::Block(block) => self.check_block(&block.stmts),
            FnBody::Expr(expr) => {
                expr_ret = Some((self.infer(expr), expr.span));
            }
        }
        if let Some(ann) = &f.ret
            && let Some(at) = &ret_ty
        {
            let returns: Vec<(Ty, Span)> = match expr_ret {
                Some(pair) => vec![pair],
                None => self.returns.clone(),
            };
            for (t, span) in returns {
                if !Self::compatible(at, &t) {
                    self.annotation_mismatch(span, "this return", ann.span);
                }
            }
        }
        self.returns = outer_returns;
        self.scopes.pop();
    }

    fn check_layer_declaration(&mut self, decl: &LayerDecl) {
        let param_tys: Vec<Option<Ty>> = decl
            .params
            .iter()
            .map(|p| self.validate_param_ty(p))
            .collect();
        self.scopes.push(Scope::default());
        let mut members = HashMap::new();
        for (param, ty) in decl.params.iter().zip(param_tys.iter()) {
            let binding_ty = ty.clone().unwrap_or(Ty::Unknown);
            members.insert(param.name.name.clone(), binding_ty.clone());
            self.define(
                &param.name.name,
                Binding {
                    ty: binding_ty,
                    const_int: None,
                    origin: None,
                },
            );
        }

        let mut run_def: Option<(Vec<Param>, Block)> = None;
        for stmt in &decl.body.stmts {
            match &stmt.kind {
                StmtKind::RunDef { params, body } => {
                    run_def = Some((params.clone(), body.clone()));
                }
                StmtKind::Assign { targets, op, value } => {
                    let vt = match &value.kind {
                        ExprKind::Repeat { count, var, body } => {
                            self.infer(count);
                            self.require_value(count, &Ty::Int, "repeat count");
                            self.scopes.push(Scope::default());
                            if let Some(v) = var {
                                self.define(
                                    &v.name,
                                    Binding {
                                        ty: Ty::Int,
                                        const_int: None,
                                        origin: None,
                                    },
                                );
                            }
                            let mut all_layers = !body.stmts.is_empty();
                            for inner in &body.stmts {
                                if let StmtKind::Expr(e) = &inner.kind {
                                    let et = self.infer(e);
                                    if !matches!(et, Ty::LayerInstance(_)) {
                                        all_layers = false;
                                    }
                                } else {
                                    all_layers = false;
                                    self.check_stmt(inner);
                                }
                            }
                            self.scopes.pop();
                            if all_layers { Ty::Chain } else { Ty::Unknown }
                        }
                        _ => self.infer(value),
                    };
                    if *op == AssignOp::Assign
                        && targets.len() == 1
                        && let ExprKind::Ident(name) = &targets[0].kind
                    {
                        members.insert(name.clone(), vt.clone());
                        let origin = self.origin_of(value, &vt);
                        let ci = const_int(value, &self.scopes);
                        self.define(
                            name,
                            Binding {
                                ty: vt,
                                const_int: ci,
                                origin,
                            },
                        );
                    } else {
                        self.check_stmt(stmt);
                    }
                }
                _ => self.check_stmt(stmt),
            }
        }

        let mut run_params = Vec::new();
        let mut run_ret = None;
        if let Some((params, body)) = run_def {
            run_params = params.clone();
            let r_tys: Vec<Option<Ty>> = params.iter().map(|p| self.validate_param_ty(p)).collect();
            self.scopes.push(Scope::default());
            for (param, ty) in params.iter().zip(r_tys.iter()) {
                self.define(
                    &param.name.name,
                    Binding {
                        ty: ty.clone().unwrap_or(Ty::Unknown),
                        const_int: None,
                        origin: None,
                    },
                );
            }
            let outer_returns = std::mem::take(&mut self.returns);
            self.check_block(&body.stmts);
            run_ret = self
                .returns
                .first()
                .map(|(t, _)| t.clone())
                .filter(|t| !matches!(t, Ty::Unknown));
            self.returns = outer_returns;
            self.scopes.pop();
        }
        self.scopes.pop();

        self.layers.insert(
            decl.name.name.clone(),
            LayerSig {
                params: decl.params.clone(),
                members,
                run_params,
                run_ret,
            },
        );
    }

    fn check_kernel_declaration(&mut self, k: &FnDecl) {
        let param_tys: Vec<Option<Ty>> =
            k.params.iter().map(|p| self.validate_param_ty(p)).collect();
        let ret_ty = match &k.ret {
            Some(r) => match self.ty_of(r) {
                Some(t) => Some(t),
                None => {
                    self.unknown_type_error(r);
                    None
                }
            },
            None => None,
        };
        self.scopes.push(Scope::default());
        for (param, ty) in k.params.iter().zip(param_tys.iter()) {
            let binding_ty = ty.clone().unwrap_or(Ty::Unknown);
            if let Ty::Tensor(axes) = &binding_ty {
                for ax in axes {
                    if let Some(name) = &ax.name {
                        self.define(
                            name,
                            Binding {
                                ty: Ty::Int,
                                const_int: ax.size,
                                origin: None,
                            },
                        );
                    }
                }
            }
            self.define(
                &param.name.name,
                Binding {
                    ty: binding_ty,
                    const_int: None,
                    origin: None,
                },
            );
        }
        self.define(
            "out",
            Binding {
                ty: ret_ty.unwrap_or(Ty::Tensor(vec![])),
                const_int: None,
                origin: None,
            },
        );
        match &k.body {
            FnBody::Block(block) => self.check_block(&block.stmts),
            FnBody::Expr(expr) => {
                self.infer(expr);
            }
        }
        self.scopes.pop();
    }

    fn check_neuron_or_agent(&mut self, decl: &LayerDecl, is_neuron: bool) {
        let param_tys: Vec<Option<Ty>> = decl
            .params
            .iter()
            .map(|p| self.validate_param_ty(p))
            .collect();
        self.scopes.push(Scope::default());
        for (param, ty) in decl.params.iter().zip(param_tys.iter()) {
            self.define(
                &param.name.name,
                Binding {
                    ty: ty.clone().unwrap_or(Ty::Unknown),
                    const_int: None,
                    origin: None,
                },
            );
        }
        if is_neuron {
            // Inside `neuron`, `input`, `spike`, and `pause` are part of the neuron contract.
            for name in ["input", "spike", "pause"] {
                self.define(
                    name,
                    Binding {
                        ty: Ty::Unknown,
                        const_int: None,
                        origin: None,
                    },
                );
            }
        }
        self.check_block(&decl.body.stmts);
        self.scopes.pop();
    }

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

    fn origin_of(&self, expr: &Expr, ty: &Ty) -> Option<Span> {
        if !ty.may_be_none() {
            return None;
        }
        match &expr.kind {
            ExprKind::Ident(name) => self.lookup(name).and_then(|b| b.origin),
            _ => Some(expr.span),
        }
    }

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
        self.collect_top_level(&program.stmts);
        self.check_block(&program.stmts);
    }

    fn collect_top_level(&mut self, stmts: &[Stmt]) {
        for stmt in stmts {
            match &stmt.kind {
                StmtKind::Fn(f) => {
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
                StmtKind::Kernel(k) => {
                    self.functions.insert(k.name.name.clone(), k.clone());
                    self.define(
                        &k.name.name,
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
                | StmtKind::Agent(l) => {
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
    }

    fn check_block(&mut self, stmts: &[Stmt]) {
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
            StmtKind::Const { name, ty, value } => {
                let vt = self.infer(value);
                let ci = const_int(value, &self.scopes);
                if let Some(annotation) = ty {
                    match self.ty_of(annotation) {
                        Some(at) => {
                            if !Self::compatible(&at, &vt) {
                                self.annotation_mismatch(
                                    value.span,
                                    "this constant",
                                    annotation.span,
                                );
                            }
                            self.define(
                                &name.name,
                                Binding {
                                    ty: at,
                                    const_int: ci,
                                    origin: None,
                                },
                            );
                            return;
                        }
                        None => self.unknown_type_error(annotation),
                    }
                }
                self.define(
                    &name.name,
                    Binding {
                        ty: vt,
                        const_int: ci,
                        origin: None,
                    },
                );
            }
            StmtKind::Expr(expr) => {
                self.infer(expr);
            }
            StmtKind::Assign { targets, op, value } => {
                let mut vt = self.infer(value);
                let mut ci = const_int(value, &self.scopes);
                if *op != AssignOp::Assign {
                    if let [target] = targets.as_slice() {
                        let tt = self.infer(target);
                        self.require_value(target, &tt, "this compound assignment");
                    }
                    vt = Ty::Unknown;
                    ci = None;
                }
                let origin = self.origin_of(value, &vt);
                if targets.len() > 1 && vt.may_be_none() {
                    vt = Ty::Unknown;
                }
                for target in targets {
                    match &target.kind {
                        ExprKind::Ident(name) => {
                            self.assign(
                                name,
                                Binding {
                                    ty: vt.clone(),
                                    const_int: ci,
                                    origin,
                                },
                            );
                        }
                        ExprKind::Member { object, .. } => {
                            let ot = self.infer(object);
                            self.require_value(object, &ot, "member assignment");
                        }
                        ExprKind::Index { object, indices } => {
                            let ot = self.infer(object);
                            self.require_value(object, &ot, "index assignment");
                            for idx in indices {
                                self.infer(idx);
                            }
                        }
                        _ => {}
                    }
                }
            }
            StmtKind::Fn(f) => {
                self.check_fn_declaration(f);
            }
            StmtKind::Layer(l) | StmtKind::Model(l) => {
                self.check_layer_declaration(l);
            }
            StmtKind::Kernel(k) => {
                self.check_kernel_declaration(k);
            }
            StmtKind::Neuron(n) => {
                self.check_neuron_or_agent(n, true);
            }
            StmtKind::Agent(a) => {
                self.check_neuron_or_agent(a, false);
            }
            StmtKind::Parallel { var, axis, body } => {
                self.infer(axis);
                self.scopes.push(Scope::default());
                self.define(
                    &var.name,
                    Binding {
                        ty: Ty::Int,
                        const_int: None,
                        origin: None,
                    },
                );
                self.check_block(&body.stmts);
                self.scopes.pop();
            }
            StmtKind::EachStep { var, body } => {
                self.scopes.push(Scope::default());
                if let Some(dim) = parse_unit("s") {
                    self.define(
                        &var.name,
                        Binding {
                            ty: Ty::Quantity(dim),
                            const_int: None,
                            origin: None,
                        },
                    );
                }
                self.check_block(&body.stmts);
                self.scopes.pop();
            }
            StmtKind::When { cond, body } => {
                self.infer(cond);
                self.scopes.push(Scope::default());
                self.check_block(&body.stmts);
                self.scopes.pop();
            }
            StmtKind::Interface { which, fields } => {
                for field in fields {
                    let ft = field
                        .ty
                        .as_ref()
                        .and_then(|t| self.ty_of(t))
                        .unwrap_or(Ty::Unknown);
                    if let Some(v) = &field.value {
                        self.infer(v);
                    }
                    self.define(
                        &field.name.name,
                        Binding {
                            ty: ft,
                            const_int: None,
                            origin: None,
                        },
                    );
                }
                let iface_name = match which {
                    InterfaceKind::Sense => "sense",
                    InterfaceKind::Act => "act",
                };
                self.define(
                    iface_name,
                    Binding {
                        ty: Ty::Object,
                        const_int: None,
                        origin: None,
                    },
                );
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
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
                self.returns.push((t, value.span));
            }
            StmtKind::Return(None)
            | StmtKind::Break
            | StmtKind::Continue
            | StmtKind::RunDef { .. } => {}
        }
    }

    fn infer(&mut self, expr: &Expr) -> Ty {
        match &expr.kind {
            ExprKind::At { object, spec } => {
                self.infer(object);
                self.infer(spec);
                Ty::Unknown
            }
            ExprKind::Int(_) => Ty::Int,
            ExprKind::Float(_) | ExprKind::Percent(_) => Ty::Float,
            ExprKind::Text(_) => Ty::Text,
            ExprKind::TextInterp(parts) => {
                for part in parts {
                    if let InterpPart::Expr(inner) = part {
                        self.infer(inner);
                    }
                }
                Ty::Text
            }
            ExprKind::Bool(_) => Ty::Bool,
            ExprKind::NoneLit => Ty::None,
            ExprKind::Unit { unit, .. } => match parse_unit(unit) {
                Some(dim) => Ty::Quantity(dim),
                None => {
                    self.error(
                        expr.span,
                        Diagnostic::error(format!("`{unit}` is not a unit Galva knows"))
                            .with_code("E0111")
                            .with_label(Label::primary(expr.span, "unknown unit"))
                            .why("units are case-sensitive: `s` is the second, `S` the siemens, `m` the meter")
                            .fix("check the spelling against SPEC §11 — s, m, kg, A, K, V, Ohm, F, S, Hz, N, rad, deg, with prefixes n u m k M G"),
                    );
                    Ty::Unknown
                }
            },
            ExprKind::Range { start, end, .. } => {
                let st = self.infer(start);
                let et = self.infer(end);
                self.require_value(start, &st, "a range bound");
                self.require_value(end, &et, "a range bound");
                if let (Ty::Quantity(a), Ty::Quantity(b)) = (&st, &et)
                    && a != b
                {
                    self.unit_mismatch(BinOp::Sub, start, end, &st, &et);
                }
                Ty::Range
            }
            ExprKind::Object(entries) => {
                for entry in entries {
                    match &entry.value {
                        Some(v) => {
                            self.infer(v);
                        }
                        None => {
                            let name = &entry.key.name;
                            if self.lookup(name).is_none() {
                                let mut d =
                                    Diagnostic::error(format!("there is no `{name}` in scope"))
                                        .with_code("E0101")
                                        .with_label(Label::primary(
                                            entry.span,
                                            "shorthand object key needs a variable with that name",
                                        ));
                                if let Some(close) = self.nearest_name(name) {
                                    d = d.fix(format!("did you mean `{close}`?"));
                                }
                                self.error(entry.span, d);
                            }
                        }
                    }
                }
                Ty::Object
            }
            ExprKind::Lambda { params, body } => {
                let param_tys: Vec<Option<Ty>> =
                    params.iter().map(|p| self.validate_param_ty(p)).collect();
                self.scopes.push(Scope::default());
                for (param, ty) in params.iter().zip(param_tys.iter()) {
                    self.define(
                        &param.name.name,
                        Binding {
                            ty: ty.clone().unwrap_or(Ty::Unknown),
                            const_int: None,
                            origin: None,
                        },
                    );
                }
                self.infer(body);
                self.scopes.pop();
                Ty::Function
            }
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
            ExprKind::Call {
                callee,
                args,
                block,
            } => self.infer_call(callee, args, block.as_ref(), expr.span),
            ExprKind::Repeat { count, var, body } => {
                let ct = self.infer(count);
                self.require_value(count, &ct, "`repeat` count");
                let vars = var.iter().cloned().collect::<Vec<_>>();
                self.check_loop(&[], &vars, body);
                Ty::Unknown
            }
        }
    }

    fn ty_of(&self, ty: &TypeExpr) -> Option<Ty> {
        match &ty.kind {
            TypeKind::Optional(inner) => Some(Ty::Optional(Box::new(self.ty_of(inner)?))),
            TypeKind::Tensor { axes, .. } => {
                let mut out = Vec::new();
                for entry in axes {
                    match (&entry.label, &entry.value.kind) {
                        (None, ExprKind::Ident(name)) => out.push(Axis {
                            name: Some(name.clone()),
                            size: None,
                        }),
                        (Some(label), _) => out.push(Axis {
                            name: Some(label.name.clone()),
                            size: const_int(&entry.value, &self.scopes),
                        }),
                        _ => out.push(Axis {
                            name: None,
                            size: None,
                        }),
                    }
                }
                Some(Ty::Tensor(out))
            }
            TypeKind::Named { name, args } => {
                let n = name.name.as_str();
                if let Some(dim) = parse_unit(n) {
                    return Some(Ty::Quantity(dim));
                }
                match n {
                    "bool" => Some(Ty::Bool),
                    "text" => Some(Ty::Text),
                    "i8" | "i16" | "i32" | "i64" | "u8" | "u32" | "u64" => Some(Ty::Int),
                    "f16" | "bf16" | "f32" | "f64" | "fp8" | "int4" | "number" => Some(Ty::Float),
                    "list" => match args.first() {
                        Some(inner) => Some(Ty::List(Box::new(self.ty_of(inner)?))),
                        None => Some(Ty::List(Box::new(Ty::Unknown))),
                    },
                    _ => None,
                }
            }
        }
    }

    fn compatible(ann: &Ty, actual: &Ty) -> bool {
        if matches!(ann, Ty::Unknown) || matches!(actual, Ty::Unknown) {
            return true;
        }
        match (ann, actual) {
            (Ty::Optional(_), Ty::None) => true,
            (Ty::Optional(inner), Ty::Optional(actual)) => Self::compatible(inner, actual),
            (Ty::Optional(inner), t) => Self::compatible(inner, t),
            (Ty::Float, Ty::Int) => true,
            (Ty::Tensor(a), Ty::Tensor(b)) => {
                if a.is_empty() || b.is_empty() {
                    return true;
                }
                a.len() == b.len()
                    && a.iter().zip(b.iter()).all(|(x, y)| {
                        let names = match (&x.name, &y.name) {
                            (Some(nx), Some(ny)) => nx == ny,
                            _ => true,
                        };
                        let sizes = match (x.size, y.size) {
                            (Some(sx), Some(sy)) => sx == sy,
                            _ => true,
                        };
                        names && sizes
                    })
            }
            (Ty::List(a), Ty::List(b)) => Self::compatible(a, b),
            (a, b) => a == b,
        }
    }

    fn annotation_mismatch(&mut self, span: Span, what: &str, ann_span: Span) {
        self.error(
            span,
            Diagnostic::error(format!("{what} does not honor the annotation"))
                .with_code("E0113")
                .with_label(Label::primary(span, "the mismatching value is here"))
                .with_label(Label::secondary(ann_span, "the annotation is here"))
                .why("an annotation is a contract: callers must honor it, the body may rely on it")
                .fix("change the value, or change the annotation if it is the one that is wrong"),
        );
    }

    fn quantity_or_float(dim: Dim) -> Ty {
        if dim.is_dimensionless() {
            Ty::Float
        } else {
            Ty::Quantity(dim)
        }
    }

    fn check_units(
        &mut self,
        op: BinOp,
        lt: &Ty,
        rt: &Ty,
        left: &Expr,
        right: &Expr,
    ) -> Option<Ty> {
        let dimensionless = |t: &Ty| matches!(t, Ty::Int | Ty::Float);
        match (op, lt, rt) {
            (BinOp::Add | BinOp::Sub | BinOp::Mod, Ty::Quantity(a), Ty::Quantity(b)) => {
                if a != b {
                    self.unit_mismatch(op, left, right, lt, rt);
                    return Some(Ty::Unknown);
                }
                Some(lt.clone())
            }
            (BinOp::Add | BinOp::Sub | BinOp::Mod, Ty::Quantity(_), t)
            | (BinOp::Add | BinOp::Sub | BinOp::Mod, t, Ty::Quantity(_))
                if dimensionless(t) =>
            {
                self.unit_mismatch(op, left, right, lt, rt);
                Some(Ty::Unknown)
            }
            (BinOp::Mul | BinOp::Div, Ty::Quantity(a), Ty::Quantity(b)) => Some(
                Self::quantity_or_float(a.compose(b, if op == BinOp::Mul { 1 } else { -1 })),
            ),
            (BinOp::Mul | BinOp::Div, Ty::Quantity(_), t) if dimensionless(t) => Some(lt.clone()),
            (BinOp::Mul, t, Ty::Quantity(_)) if dimensionless(t) => Some(rt.clone()),
            (BinOp::Div, t, Ty::Quantity(b)) if dimensionless(t) => {
                Some(Self::quantity_or_float(b.scale(-1)))
            }
            (BinOp::Pow, Ty::Quantity(a), _) => {
                match const_int(right, &self.scopes).and_then(|n| i8::try_from(n).ok()) {
                    Some(n) => Some(Self::quantity_or_float(a.scale(n))),
                    None => Some(Ty::Unknown),
                }
            }
            _ => None,
        }
    }

    fn unit_mismatch(&mut self, op: BinOp, left: &Expr, right: &Expr, lt: &Ty, rt: &Ty) {
        let describe = |t: &Ty| match t {
            Ty::Quantity(dim) => format_dim(dim),
            _ => "dimensionless".to_string(),
        };
        let (ld, rd) = (describe(lt), describe(rt));
        let verb = match op {
            BinOp::Add => "add",
            BinOp::Sub => "subtract",
            BinOp::Mod => "take the remainder of",
            _ => "compare",
        };
        let bare = if ld == "dimensionless" || rd == "dimensionless" {
            " — a bare number has no dimension, write it with the unit you mean"
        } else {
            ""
        };
        self.error(
            left.span,
            Diagnostic::error(format!(
                "these units don't fit together — you cannot {verb} {ld} and {rd}"
            ))
            .with_code("E0112")
            .with_label(Label::primary(left.span, format!("this is {ld}")))
            .with_label(Label::primary(right.span, format!("this is {rd}")))
            .why(format!(
                "units are checked at compile time so a wrong one never reaches the hardware{bare}"
            ))
            .fix("give both sides the same unit, or check which quantity you actually meant"),
        );
    }

    fn infer_pipe(&mut self, left: &Expr, right: &Expr, span: Span) -> Ty {
        let lt = self.infer(left);
        match &right.kind {
            ExprKind::Call {
                callee,
                args,
                block,
            } => {
                let mut combined = Vec::with_capacity(args.len() + 1);
                combined.push(Arg {
                    name: None,
                    value: left.clone(),
                });
                combined.extend(args.iter().cloned());
                self.infer_call_with_first(callee, &combined, Some(lt), block.as_ref(), span)
            }
            ExprKind::Ident(_) | ExprKind::Member { .. } => {
                let combined = vec![Arg {
                    name: None,
                    value: left.clone(),
                }];
                self.infer_call_with_first(right, &combined, Some(lt), None, span)
            }
            _ => {
                self.infer(right);
                Ty::Unknown
            }
        }
    }

    fn infer_binary(&mut self, op: BinOp, left: &Expr, right: &Expr, span: Span) -> Ty {
        if op == BinOp::Pipe {
            return self.infer_pipe(left, right, span);
        }
        let lt = self.infer(left);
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
                if let (Ty::Quantity(a), Ty::Quantity(b)) = (&lt, &rt) {
                    if a != b {
                        self.unit_mismatch(op, left, right, &lt, &rt);
                    }
                } else if matches!(
                    (&lt, &rt),
                    (Ty::Quantity(_), Ty::Int | Ty::Float) | (Ty::Int | Ty::Float, Ty::Quantity(_))
                ) {
                    self.unit_mismatch(op, left, right, &lt, &rt);
                }
            }
            BinOp::In => self.require_value(right, &rt, "`in`"),
            BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div | BinOp::Mod | BinOp::Pow => {
                self.require_value(left, &lt, "arithmetic");
                self.require_value(right, &rt, "arithmetic");
                if let Some(ty) = self.check_units(op, &lt, &rt, left, right) {
                    return ty;
                }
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
                if let (Ty::Tensor(a), Ty::Tensor(b)) = (&lt, &rt) {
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
        if let Ty::LayerInstance(layer_name) = ot
            && let Some(sig) = self.layers.get(&layer_name)
            && let Some(member_ty) = sig.members.get(name)
        {
            return member_ty.clone();
        }
        Ty::Unknown
    }

    fn infer_call(&mut self, callee: &Expr, args: &[Arg], block: Option<&Block>, span: Span) -> Ty {
        self.infer_call_with_first(callee, args, None, block, span)
    }

    fn infer_call_with_first(
        &mut self,
        callee: &Expr,
        args: &[Arg],
        precomputed_first: Option<Ty>,
        block: Option<&Block>,
        span: Span,
    ) -> Ty {
        let mut callee_ty = Ty::Unknown;
        let (fname, receiver) = match &callee.kind {
            ExprKind::Ident(name) => (name.clone(), None),
            ExprKind::Member { object, name } => {
                let rt = self.infer(object);
                self.require_value(object, &rt, "a method call");
                (name.name.clone(), Some(rt))
            }
            _ => {
                self.infer(callee);
                for (idx, arg) in args.iter().enumerate() {
                    if idx == 0 && precomputed_first.is_some() && arg.name.is_none() {
                        continue;
                    }
                    self.infer(&arg.value);
                }
                return Ty::Unknown;
            }
        };

        if receiver.is_none()
            && let ExprKind::Ident(name) = &callee.kind
        {
            if let Some(ty) = self.lookup(name).map(|b| b.ty.clone()) {
                self.require_value(callee, &ty, "this call");
                callee_ty = ty;
            } else {
                let mut d = Diagnostic::error(format!("there is no `{name}` in scope"))
                    .with_code("E0101")
                    .with_label(Label::primary(callee.span, "not defined anywhere visible"));
                if let Some(close) = self.nearest_name(name) {
                    d = d.fix(format!("did you mean `{close}`?"));
                }
                self.error(callee.span, d);
            }
        }

        // Trailing block loops such as `sum(d in dim) { ... }` bind the loop
        // identifier inside the trailing block.
        if let Some(blk) = block {
            self.scopes.push(Scope::default());
            for arg in args {
                if let ExprKind::Binary {
                    op: BinOp::In,
                    left,
                    right,
                } = &arg.value.kind
                {
                    if let ExprKind::Ident(v) = &left.kind {
                        self.define(
                            v,
                            Binding {
                                ty: Ty::Int,
                                const_int: None,
                                origin: None,
                            },
                        );
                    }
                    self.infer(right);
                } else {
                    self.infer(&arg.value);
                }
            }
            self.check_block(&blk.stmts);
            self.scopes.pop();
            return Ty::Unknown;
        }

        // Inside `connect`'s pair expressions, `dist` — the distance between
        // the two candidate neurons — is in scope (SPEC §12.2). It lives in a
        // pushed scope so it never leaks past the call.
        let connects = fname == "connect" && receiver.is_some();
        if connects {
            self.scopes.push(Scope::default());
            for name in ["dist", "rand"] {
                self.define(
                    name,
                    Binding {
                        ty: Ty::Unknown,
                        const_int: None,
                        origin: None,
                    },
                );
            }
        }
        let axis_positions = matches!(fname.as_str(), "rename" | "split" | "merge");
        let mut positional = Vec::new();
        let mut pos_idx = 0usize;
        for arg in args {
            if arg.name.is_none() {
                let t = if axis_positions {
                    Ty::Unknown
                } else if pos_idx == 0
                    && let Some(first) = &precomputed_first
                {
                    first.clone()
                } else {
                    self.infer(&arg.value)
                };
                positional.push(t);
                pos_idx += 1;
            }
        }

        let named: Vec<(&str, &Expr)> = args
            .iter()
            .filter_map(|a| a.name.as_ref().map(|n| (n.name.as_str(), &a.value)))
            .collect();
        for (n, v) in &named {
            // `over:` takes axis names and `padding:` the literals `valid`/`same`
            // — positional literals, never resolved as values (SPEC §6.4).
            if *n != "over" && *n != "padding" {
                self.infer(v);
            }
        }
        if connects {
            self.scopes.pop();
        }

        if let Some(f) = self.functions.get(&fname).cloned() {
            self.check_param_annotations(&f.params, args, precomputed_first.as_ref());
        } else if receiver.is_none()
            && let Some(sig) = self.layers.get(&fname).cloned()
        {
            self.check_param_annotations(&sig.params, args, precomputed_first.as_ref());
            return Ty::LayerInstance(fname);
        } else if let Ty::LayerInstance(layer_name) = &callee_ty
            && let Some(sig) = self.layers.get(layer_name).cloned()
        {
            self.check_param_annotations(&sig.run_params, args, precomputed_first.as_ref());
            return sig.run_ret.unwrap_or(Ty::Unknown);
        } else if matches!(callee_ty, Ty::Chain) {
            return positional.into_iter().next().unwrap_or(Ty::Unknown);
        }

        // User-defined bindings shadow builtins of the same name (SPEC §7).
        if receiver.is_none() && self.functions.contains_key(&fname) {
            if let Some(ret) = self.instantiate(&fname, &positional) {
                return ret;
            }
            return Ty::Unknown;
        }

        let builtin = self.apply_builtin(&fname, receiver.clone(), &positional, &named, args, span);
        if !matches!(builtin, Ty::Unknown) {
            return builtin;
        }
        if receiver.is_none()
            && let Some(ret) = self.instantiate(&fname, &positional)
        {
            return ret;
        }
        builtin
    }

    fn check_param_annotations(
        &mut self,
        params: &[Param],
        args: &[Arg],
        precomputed_first: Option<&Ty>,
    ) {
        let mut pos_seen = 0usize;
        for arg in args {
            let param = match &arg.name {
                Some(n) => params.iter().find(|p| p.name.name == n.name),
                None => {
                    let p = params.get(pos_seen);
                    pos_seen += 1;
                    p
                }
            };
            if let Some(param) = param
                && let Some(annotation) = &param.ty
                && let Some(at) = self.ty_of(annotation)
            {
                let vt = if arg.name.is_none()
                    && pos_seen == 1
                    && let Some(first) = precomputed_first
                {
                    first.clone()
                } else {
                    self.infer(&arg.value)
                };
                if !Self::compatible(&at, &vt) {
                    self.annotation_mismatch(arg.value.span, "this argument", annotation.span);
                }
            }
        }
    }

    fn apply_builtin(
        &mut self,
        fname: &str,
        receiver: Option<Ty>,
        positional: &[Ty],
        named: &[(&str, &Expr)],
        args: &[Arg],
        span: Span,
    ) -> Ty {
        // `network(name: population, …)` introduces its population names in
        // the calling scope (SPEC §12) — the checker knows the same truth the
        // interpreter enacts, so `brain.connect(excitatory, …)` resolves.
        if fname == "network" {
            for arg in args {
                if let Some(name) = &arg.name {
                    self.define(
                        &name.name,
                        Binding {
                            ty: Ty::Unknown,
                            const_int: None,
                            origin: None,
                        },
                    );
                }
            }
        }
        let shape_of_first_arg = || -> Option<Vec<Axis>> {
            args.first()
                .filter(|a| a.name.is_none())
                .and_then(|a| shape_literal(&a.value, &self.scopes))
        };
        match fname {
            "zeros" | "ones" | "full" | "randn" | "weights" | "iota" => {
                match shape_of_first_arg() {
                    Some(axes) => {
                        self.check_duplicate_axes(&axes, span);
                        Ty::Tensor(axes)
                    }
                    None => Ty::Tensor(vec![]),
                }
            }
            "tensor" => {
                // The constructor's contract is statically checkable (SPEC §6):
                // exactly one positional data argument, a named `axes:` list
                // literal, entries labeled or bare identifiers. Both engines
                // reject the rest — so silence here would be the checker
                // blessing what the engines refuse.
                let positional_count = args.iter().filter(|a| a.name.is_none()).count();
                let axes_arg = args
                    .iter()
                    .find(|a| a.name.as_ref().is_some_and(|n| n.name == "axes"));
                // The checker's law decides the exact boundary: both engines
                // silently tolerate extra positional arguments, so only an
                // absent data argument or absent `axes:` is certainly wrong.
                if positional_count == 0 || axes_arg.is_none() {
                    self.error(
                        span,
                        Diagnostic::error("`tensor` needs data and axes")
                            .with_code("E0116")
                            .with_label(Label::primary(span, "in this call"))
                            .why("the constructor takes one positional data argument and a named `axes:` list — arguments are named (SPEC §1)")
                            .fix("write `tensor(values, axes: [batch, dim])`"),
                    );
                } else if let Some(axes_arg) = axes_arg {
                    if !matches!(&axes_arg.value.kind, ExprKind::List(_)) {
                        self.error(
                            axes_arg.value.span,
                            Diagnostic::error("`axes:` takes a list of axis names")
                                .with_code("E0116")
                                .with_label(Label::primary(axes_arg.value.span, "not a list literal"))
                                .why("both engines read the axes straight from the syntax — a shape is a list like `[batch, dim]`")
                                .fix("write `axes: [batch, dim]` with variables, or `axes: [n: 3]` with literal sizes"),
                        );
                    } else if let ExprKind::List(entries) = &axes_arg.value.kind {
                        for entry in entries {
                            let wellformed = entry.label.is_some()
                                || matches!(&entry.value.kind, ExprKind::Ident(_));
                            if !wellformed {
                                self.error(
                                    entry.value.span,
                                    Diagnostic::error("`axes:` entries are axis names")
                                        .with_code("E0116")
                                        .with_label(Label::primary(entry.value.span, "not an axis name"))
                                        .why("an entry is either a bare word naming the axis after its size variable, or a labeled size")
                                        .fix("write `[batch, dim]` with variables, or `[n: 3]` with a literal size"),
                                );
                            }
                        }
                    }
                }
                // `tensor(data, axes: [rows, cols])` declares its axes by name —
                // tracking them is what makes `over:` mean anything for tensor
                // literals. Without the argument nothing is known, and empty
                // stays honest: reductions treat empty as unknown, never a
                // false positive.
                match named
                    .iter()
                    .find(|(n, _)| *n == "axes")
                    .and_then(|(_, v)| shape_literal(v, &self.scopes))
                {
                    Some(axes) => {
                        self.check_duplicate_axes(&axes, span);
                        Ty::Tensor(axes)
                    }
                    None => Ty::Tensor(vec![]),
                }
            }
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
            "conv1d" | "conv2d" | "upsample" | "melSpectrogram" | "maxPool2d" | "avgPool2d" => {
                Ty::Tensor(vec![])
            }
            "sum" | "mean" => {
                let base = receiver.or_else(|| positional.first().cloned());
                match base {
                    Some(Ty::Tensor(axes)) => {
                        if axes.is_empty() {
                            // Empty means the shape is unknown — the same law as
                            // in `dot`: no axis can be proven missing, so silence.
                            return Ty::Tensor(vec![]);
                        }
                        let over = over_axes(named);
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
                let (ta, tb) = if receiver.is_some() {
                    (receiver.clone(), positional.first().cloned())
                } else {
                    (positional.first().cloned(), positional.get(1).cloned())
                };
                if let (Some(Ty::Tensor(a)), Some(Ty::Tensor(b))) = (ta, tb) {
                    let over = over_axes(named).unwrap_or_default();
                    if a.is_empty() || b.is_empty() {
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
                let table = receiver.or_else(|| positional.first().cloned());
                let ids = positional.get(1).cloned();
                match (table, ids) {
                    (Some(Ty::Tensor(t)), Some(Ty::Tensor(i))) => {
                        let over = over_axes(named).and_then(|v| v.first().cloned());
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
                        let over = over_axes(named).and_then(|v| v.first().cloned());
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
            "adamFused" => Ty::List(Box::new(Ty::Tensor(vec![]))),
            "idxImages" | "idxLabels" | "charTokens" | "audio" | "spectrogram" => Ty::Unknown,
            "readText" | "detokenize" | "str" => Ty::Text,
            "textLines" => Ty::List(Box::new(Ty::Text)),
            "keys" | "values" => Ty::List(Box::new(Ty::Unknown)),
            "range" => Ty::Range,
            "print" => Ty::None,
            "len" | "int" => Ty::Int,
            "float" => Ty::Float,
            "push" => receiver.unwrap_or(Ty::Unknown),
            _ => Ty::Unknown,
        }
    }

    /// The standard library directory — the shared search of SPEC §15:
    /// project first, then the executable's own installation.
    fn std_dir(&self) -> Option<std::path::PathBuf> {
        let base = self
            .base_dir
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        galva_syntax::resolve::find_std_dir(&base)
    }

    fn check_use(&mut self, path: &UsePath, span: Span) {
        // `use galva` bare is the prelude (ADR 0014, SPEC §15): every
        // top-level module of std/, in sorted order.
        if let UsePath::Module(parts) = path
            && parts.len() == 1
        {
            if parts[0].name != "galva" {
                self.module_not_found(span, &parts[0].name, true);
                return;
            }
            let Some(std) = self.std_dir() else {
                self.error(
                    span,
                    Diagnostic::error("there is no standard library here")
                        .with_code("E0115")
                        .with_label(Label::primary(span, "prelude not found"))
                        .why("`use galva` needs the standard library — the search of SPEC §15 found no std/ directory: not beside the program, not beside the executable")
                        .fix("install the standard library next to the galva executable, or point GALVA_STD at it"),
                );
                return;
            };
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&std)
                .map(|rd| {
                    rd.filter_map(|entry| entry.ok().map(|e| e.path()))
                        .filter(|p| p.extension().is_some_and(|ext| ext == "gva"))
                        .collect()
                })
                .unwrap_or_default();
            files.sort();
            for file in files {
                self.check_module_file(file);
            }
            return;
        }
        let resolved = match path {
            UsePath::File(rel, _) => {
                let base = self
                    .base_dir
                    .clone()
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                base.join(rel)
            }
            UsePath::Module(parts) => {
                if parts[0].name != "galva" {
                    let written = parts
                        .iter()
                        .map(|p| p.name.clone())
                        .collect::<Vec<_>>()
                        .join(".");
                    self.module_not_found(span, &written, true);
                    return;
                }
                let tail = parts
                    .iter()
                    .skip(1)
                    .map(|p| p.name.clone())
                    .collect::<Vec<_>>()
                    .join("/");
                let base = self
                    .base_dir
                    .clone()
                    .unwrap_or_else(|| std::path::PathBuf::from("."));
                match galva_syntax::resolve::resolve_std_module(&base, &tail) {
                    Some(f) => f,
                    None => {
                        self.module_not_found(span, &tail, false);
                        return;
                    }
                }
            }
        };
        self.check_module_file(resolved);
    }

    fn module_not_found(&mut self, span: Span, name: &str, bare: bool) {
        let (headline, fix) = if bare {
            (
                format!("there is no module `{name}`"),
                "the standard library is `galva` — write `use galva.nn` for one module, or `use galva` for everything".to_string(),
            )
        } else {
            (
                format!("there is no module `{name}`"),
                "check the spelling — the search looked inside the standard library directory (SPEC §15)".to_string(),
            )
        };
        self.error(
            span,
            Diagnostic::error(headline)
                .with_code("E0115")
                .with_label(Label::primary(span, "unknown module"))
                .why("module paths must resolve to a file the checker can read — see SPEC §15")
                .fix(fix),
        );
    }

    /// Check one module file: its exported names join the importer's scope,
    /// private ones stay invisible — the same rule the engines enforce.
    fn check_module_file(&mut self, resolved: std::path::PathBuf) {
        let canonical = resolved.canonicalize().unwrap_or(resolved);
        if !self.modules.insert(canonical.clone()) {
            if let Some(exports) = self.module_exports.get(&canonical).cloned() {
                self.import_exports(exports);
            }
            return;
        }
        let Ok(source) = std::fs::read_to_string(&canonical) else {
            return;
        };
        let parsed = parse_str(&source);

        let saved_scopes = std::mem::take(&mut self.scopes);
        let saved_functions = std::mem::take(&mut self.functions);
        let saved_layers = std::mem::take(&mut self.layers);
        let saved_base = self.base_dir.clone();

        self.scopes = vec![Scope::default()];
        self.define_builtins();
        self.base_dir = canonical.parent().map(|p| p.to_path_buf());
        self.check_program(&parsed.program);

        let mut exports = ModuleExports::default();
        for stmt in &parsed.program.stmts {
            match &stmt.kind {
                StmtKind::Fn(f) if f.exported => {
                    exports.functions.push((f.name.name.clone(), f.clone()));
                    exports.bindings.push((
                        f.name.name.clone(),
                        Binding {
                            ty: Ty::Function,
                            const_int: None,
                            origin: None,
                        },
                    ));
                }
                StmtKind::Layer(l)
                | StmtKind::Model(l)
                | StmtKind::Neuron(l)
                | StmtKind::Agent(l)
                    if l.exported =>
                {
                    if let Some(sig) = self.layers.get(&l.name.name) {
                        exports.layers.push((l.name.name.clone(), sig.clone()));
                    }
                    exports.bindings.push((
                        l.name.name.clone(),
                        Binding {
                            ty: Ty::Function,
                            const_int: None,
                            origin: None,
                        },
                    ));
                }
                _ => {}
            }
        }

        self.scopes = saved_scopes;
        self.functions = saved_functions;
        self.layers = saved_layers;
        self.base_dir = saved_base;

        self.module_exports.insert(canonical, exports.clone());
        self.import_exports(exports);
    }

    fn import_exports(&mut self, exports: ModuleExports) {
        for (name, f) in exports.functions {
            self.functions.insert(name, f);
        }
        for (name, sig) in exports.layers {
            self.layers.insert(name, sig);
        }
        for (name, binding) in exports.bindings {
            self.define(&name, binding);
        }
    }

    fn instantiate(&mut self, fname: &str, args: &[Ty]) -> Option<Ty> {
        let f = self.functions.get(fname)?.clone();
        if self.depth >= 8 {
            return Some(Ty::Unknown);
        }
        let fp = format!(
            "{fname}({})",
            args.iter().map(fingerprint).collect::<Vec<_>>().join(",")
        );
        if !self.instantiated.insert(fp) {
            return Some(Ty::Unknown);
        }
        self.depth += 1;
        self.scopes.push(Scope::default());
        for (i, param) in f.params.iter().enumerate() {
            let annotated = param.ty.as_ref().and_then(|t| self.ty_of(t));
            let ty = annotated
                .unwrap_or_else(|| args.get(i).cloned().unwrap_or(Ty::Unknown).across_call());
            if let Some(scope) = self.scopes.last_mut() {
                scope.names.insert(
                    param.name.name.clone(),
                    Binding {
                        ty,
                        const_int: None,
                        origin: None,
                    },
                );
            }
        }
        let outer_returns = std::mem::take(&mut self.returns);
        let mut expr_ret = None;
        match &f.body {
            FnBody::Block(block) => self.check_block(&block.stmts),
            FnBody::Expr(expr) => {
                expr_ret = Some(self.infer(expr));
            }
        }
        let ret = expr_ret
            .unwrap_or_else(|| {
                self.returns
                    .first()
                    .map(|(t, _)| t.clone())
                    .unwrap_or(Ty::Unknown)
            })
            .across_call();
        self.returns = outer_returns;
        self.scopes.pop();
        self.depth -= 1;
        Some(ret)
    }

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

/// Check a source string end to end: parse, then statically verify.
pub fn check_source(source: &str) -> Diagnostics {
    let parsed = parse_str(source);
    if parsed.diagnostics.has_errors() {
        return parsed.diagnostics;
    }
    let mut checker = Checker::new();
    checker.check_program(&parsed.program);
    dedupe(checker.diagnostics)
}

/// The same line checked through several instantiations reports once.
pub fn dedupe(diagnostics: Diagnostics) -> Diagnostics {
    let mut seen = HashSet::new();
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
