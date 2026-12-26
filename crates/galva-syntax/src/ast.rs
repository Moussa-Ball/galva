//! The abstract syntax tree: the structure of a Galva program after parsing.
//!
//! Every node carries its [`Span`] so diagnostics can always point at source code.

use galva_diagnostics::Span;

/// A whole `.gva` file.
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

/// An identifier with its source position.
#[derive(Debug, Clone, PartialEq)]
pub struct Ident {
    pub name: String,
    pub span: Span,
}

impl Ident {
    pub fn new(name: impl Into<String>, span: Span) -> Self {
        Self {
            name: name.into(),
            span,
        }
    }
}

/// A block of statements between braces.
#[derive(Debug, Clone, PartialEq)]
pub struct Block {
    pub stmts: Vec<Stmt>,
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Statements
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum StmtKind {
    Use(UsePath),
    Fn(FnDecl),
    Kernel(FnDecl),
    Layer(LayerDecl),
    Model(LayerDecl),
    Neuron(LayerDecl),
    Agent(LayerDecl),
    Const {
        name: Ident,
        ty: Option<TypeExpr>,
        value: Expr,
    },
    /// `target = value`, `target += value`, or destructuring `a, b = value`.
    Assign {
        targets: Vec<Expr>,
        op: AssignOp,
        value: Expr,
    },
    If {
        branches: Vec<(Expr, Block)>,
        else_body: Option<Block>,
    },
    For {
        vars: Vec<Ident>,
        iter: Expr,
        body: Block,
    },
    While {
        cond: Expr,
        body: Block,
    },
    /// `every 10ms { … }` or `every 100 steps { … }`.
    Every {
        period: Expr,
        steps: bool,
        body: Block,
    },
    /// `when condition { … }` — neuron event.
    When {
        cond: Expr,
        body: Block,
    },
    /// `each step dt { … }` — neuron dynamics.
    EachStep {
        var: Ident,
        body: Block,
    },
    /// `parallel i in axis { … }` — kernel parallelism.
    Parallel {
        var: Ident,
        axis: Expr,
        body: Block,
    },
    /// `run(x) { … }` — the computation block of a layer or model.
    RunDef {
        params: Vec<Param>,
        body: Block,
    },
    /// `sense` / `act` declaration inside an agent.
    Interface {
        which: InterfaceKind,
        fields: Vec<InterfaceField>,
    },
    Return(Option<Expr>),
    Break,
    Continue,
    Expr(Expr),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum InterfaceKind {
    Sense,
    Act,
}

/// `joints: [6] rad` or `torque: [6] Nm, between: -5Nm..5Nm` — one field of `sense`/`act`.
#[derive(Debug, Clone, PartialEq)]
pub struct InterfaceField {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
    pub value: Option<Expr>,
    pub span: Span,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    Add,
    Sub,
    Mul,
    Div,
}

/// `use galva.nn` or `use "./file.gva"`.
#[derive(Debug, Clone, PartialEq)]
pub enum UsePath {
    Module(Vec<Ident>),
    File(String, Span),
}

// ---------------------------------------------------------------------------
// Declarations
// ---------------------------------------------------------------------------

/// `@precision(bf16)` — an annotation on a declaration.
#[derive(Debug, Clone, PartialEq)]
pub struct Attr {
    pub name: Ident,
    pub args: Vec<Arg>,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnDecl {
    pub name: Ident,
    pub params: Vec<Param>,
    pub ret: Option<TypeExpr>,
    pub body: FnBody,
    pub attrs: Vec<Attr>,
    pub exported: bool,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FnBody {
    Block(Block),
    /// `fn scale(x, by = 2) = x * by`
    Expr(Box<Expr>),
}

/// `layer`/`model`/`neuron`/`agent` share the same shape: parameters at the top,
/// members in the body.
#[derive(Debug, Clone, PartialEq)]
pub struct LayerDecl {
    pub name: Ident,
    pub params: Vec<Param>,
    pub body: Block,
    pub attrs: Vec<Attr>,
    pub exported: bool,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Param {
    pub name: Ident,
    pub ty: Option<TypeExpr>,
    pub default: Option<Expr>,
    pub span: Span,
}

// ---------------------------------------------------------------------------
// Expressions
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

impl Expr {
    pub fn new(kind: ExprKind, span: Span) -> Self {
        Self { kind, span }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExprKind {
    /// Integer literal, raw text (`42`, `0xff`, `1_000`).
    Int(String),
    /// Float literal, raw text (`3.14`, `1e-5`).
    Float(String),
    /// `20ms`, `10MOhm` — amount is the numeric part, unit the letters.
    Unit {
        amount: String,
        unit: String,
        is_float: bool,
    },
    /// `10%` — raw digits.
    Percent(String),
    Text(String),
    TextInterp(Vec<InterpPart>),
    Bool(bool),
    NoneLit,
    Ident(String),
    /// `[a, b, label: c]` — list literal; also used for tensor axes in types.
    List(Vec<ListEntry>),
    /// `{ key: value, shorthand }`.
    Object(Vec<ObjectEntry>),
    Range {
        start: Box<Expr>,
        end: Box<Expr>,
        inclusive: bool,
    },
    Unary {
        op: UnOp,
        operand: Box<Expr>,
    },
    Binary {
        op: BinOp,
        left: Box<Expr>,
        right: Box<Expr>,
    },
    Call {
        callee: Box<Expr>,
        args: Vec<Arg>,
        /// `sum(d in dim) { x ** 2 }` — trailing block of a call.
        block: Option<Block>,
    },
    Member {
        object: Box<Expr>,
        name: Ident,
    },
    Index {
        object: Box<Expr>,
        indices: Vec<Expr>,
    },
    Lambda {
        params: Vec<Param>,
        body: Box<Expr>,
    },
    /// `population at grid(…)` — positioning, part of the population
    /// expression (SPEC §12.2). The spec is an ordinary call expression.
    At {
        object: Box<Expr>,
        spec: Box<Expr>,
    },
    /// `repeat n as i { … }` — loop as a statement, chain constructor in members.
    Repeat {
        count: Box<Expr>,
        var: Option<Ident>,
        body: Block,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub enum InterpPart {
    Text(String),
    Expr(Expr),
}

/// One element of a list literal or tensor axes: `value` or `label: value`.
#[derive(Debug, Clone, PartialEq)]
pub struct ListEntry {
    pub label: Option<Ident>,
    pub value: Expr,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ObjectEntry {
    pub key: Ident,
    /// `None` for the shorthand `{ key }` meaning `{ key: key }`.
    pub value: Option<Expr>,
    pub span: Span,
}

/// One call argument: positional or `name: value`.
#[derive(Debug, Clone, PartialEq)]
pub struct Arg {
    pub name: Option<Ident>,
    pub value: Expr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
    Eq,
    NotEq,
    Lt,
    LtEq,
    Gt,
    GtEq,
    And,
    Or,
    /// `d in dim` inside reductions such as `sum(d in dim) { … }`.
    In,
    /// `a -> f(b)` — data flow.
    Pipe,
    /// `a ?? b` — fallback when `a` is `none`.
    NullCoalesce,
}

impl BinOp {
    pub fn describe(self) -> &'static str {
        match self {
            BinOp::Add => "`+`",
            BinOp::Sub => "`-`",
            BinOp::Mul => "`*`",
            BinOp::Div => "`/`",
            BinOp::Mod => "`%`",
            BinOp::Pow => "`**`",
            BinOp::Eq => "`==`",
            BinOp::NotEq => "`!=`",
            BinOp::Lt => "`<`",
            BinOp::LtEq => "`<=`",
            BinOp::Gt => "`>`",
            BinOp::GtEq => "`>=`",
            BinOp::And => "`and`",
            BinOp::Or => "`or`",
            BinOp::In => "`in`",
            BinOp::Pipe => "`->`",
            BinOp::NullCoalesce => "`??`",
        }
    }
}

// ---------------------------------------------------------------------------
// Types
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq)]
pub struct TypeExpr {
    pub kind: TypeKind,
    pub span: Span,
}

#[derive(Debug, Clone, PartialEq)]
pub enum TypeKind {
    /// `f32`, `list<T>`, `Tensor<tokens, dim>`, units.
    Named { name: Ident, args: Vec<TypeExpr> },
    /// `[tokens, dim] bf16` — tensor with named axes; dtype optional.
    Tensor {
        axes: Vec<ListEntry>,
        dtype: Option<Ident>,
    },
    /// `T?` — may be `none`.
    Optional(Box<TypeExpr>),
}

impl StmtKind {
    /// The statement's name in plain words — diagnostics quote constructs,
    /// never debug dumps.
    pub fn name(&self) -> &'static str {
        match self {
            StmtKind::Use(_) => "`use`",
            StmtKind::Fn(_) => "a function declaration",
            StmtKind::Kernel(_) => "a kernel declaration",
            StmtKind::Layer(_) => "a layer declaration",
            StmtKind::Model(_) => "a model declaration",
            StmtKind::Neuron(_) => "a neuron declaration",
            StmtKind::Agent(_) => "an agent declaration",
            StmtKind::Const { .. } => "a constant",
            StmtKind::Assign { .. } => "an assignment",
            StmtKind::If { .. } => "`if`",
            StmtKind::For { .. } => "`for`",
            StmtKind::While { .. } => "`while`",
            StmtKind::Every { .. } => "`every`",
            StmtKind::When { .. } => "`when`",
            StmtKind::EachStep { .. } => "`every step`",
            StmtKind::Parallel { .. } => "`parallel`",
            StmtKind::RunDef { .. } => "a `run` block",
            StmtKind::Interface { .. } => "`interface`",
            StmtKind::Return(_) => "`return`",
            StmtKind::Break => "`break`",
            StmtKind::Continue => "`continue`",
            StmtKind::Expr(_) => "an expression",
        }
    }
}

impl ExprKind {
    /// The expression's name in plain words — diagnostics quote constructs,
    /// never debug dumps.
    pub fn name(&self) -> &'static str {
        match self {
            ExprKind::Int(_) => "an integer",
            ExprKind::Float(_) => "a float",
            ExprKind::Unit { .. } => "a value with units",
            ExprKind::Percent(_) => "a percentage",
            ExprKind::Text(_) => "text",
            ExprKind::TextInterp(_) => "interpolated text",
            ExprKind::Bool(_) => "a boolean",
            ExprKind::NoneLit => "`none`",
            ExprKind::Ident(_) => "a name",
            ExprKind::List(_) => "a list",
            ExprKind::Object(_) => "an object",
            ExprKind::Range { .. } => "a range",
            ExprKind::At { .. } => "a positioned population",
            ExprKind::Unary { .. } => "a unary operation",
            ExprKind::Binary { .. } => "a binary operation",
            ExprKind::Call { .. } => "a call",
            ExprKind::Member { .. } => "member access",
            ExprKind::Index { .. } => "indexing",
            ExprKind::Lambda { .. } => "a lambda",
            ExprKind::Repeat { .. } => "`repeat`",
        }
    }
}
