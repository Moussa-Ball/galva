//! The tree-walking interpreter for Galva.
//!
//! Milestone M3 covers the scalar subset: numbers, text, booleans, lists, objects,
//! functions, control flow and pipes. Tensors, units, layers and the learning
//! machinery arrive with their own milestones — executing one of those constructs
//! here produces an honest error saying so.

use std::cell::RefCell;
use std::collections::HashMap;
use std::fmt;
use std::rc::Rc;

mod prof;
mod tensors;
/// The tokenizer engine lives in the shared `galva-tokenizer` crate — the
/// compiled runtime trains and encodes with the same arithmetic.
mod tokenizer {
    pub use galva_tokenizer::Tokenizer;
}

use galva_diagnostics::{Diagnostic, Label, Span};
use galva_syntax::ast::*;
use galva_tensor::Tensor;
use galva_tensor::backward as tensor_backward;

// Values
// ---------------------------------------------------------------------------

#[derive(Clone)]
pub enum Value {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Text(Rc<String>),
    List(Rc<RefCell<Vec<Value>>>),
    Object(Rc<RefCell<Vec<(String, Value)>>>),
    Range {
        start: i64,
        end: i64,
        inclusive: bool,
    },
    Function(Rc<Closure>),
    Builtin(&'static str),
    /// A trained BPE tokenizer (ADR 0013) — pieces and merge table live in
    /// Rust because Galva text has no character arithmetic; the value itself
    /// is first-class in the language.
    Tokenizer(Rc<tokenizer::Tokenizer>),
    Tensor(Rc<Tensor>),
    LayerDef(Rc<LayerDef>),
    LayerInstance(Rc<LayerInstance>),
    /// A `neuron` declaration as a value: the type. Construction arguments
    /// (`LIF(tau: 10ms)`) produce another NeuronDef with overrides applied —
    /// the type itself never holds state, populations do.
    NeuronDef(Rc<NeuronDef>),
    /// `LIF * 800` — a count of neurons of one type. Unpositioned until the
    /// `at` clause of SPEC §12.2 lands with connections.
    Population(Rc<RefCell<Population>>),
    /// `network(name: population, …)` — the simulatable whole.
    Network(Rc<RefCell<Network>>),
    /// A `repeat` chain built in member position: blocks of callables, each
    /// block applying its lines in order — `x -> blocks` flows through all.
    Chain(Vec<Vec<Value>>),
}

/// A layer declaration as a value: the constructor. Captures the definition
/// environment, exactly like a closure — member expressions may use whatever
/// was in scope where the layer was written.
pub struct LayerDef {
    pub name: String,
    pub params: Vec<Param>,
    /// The member-declaration statements of the body, in order.
    pub members: Vec<Stmt>,
    pub run: Option<(Vec<Param>, Block)>,
    pub env: Env,
}

/// An instantiated layer: the construction environment holds the parameters
/// and the members in declaration order, so `run` — and member access from
/// outside — read them uniformly by name.
pub struct LayerInstance {
    pub def: Rc<LayerDef>,
    pub env: Env,
}

/// A neuron declaration as a value (SPEC §12): state members, dynamics and
/// events are the template; parameters are bound at construction and the
/// overrides travel with the type, so `LIF(tau: 10ms) * 200` is a population
/// of faster neurons.
pub struct NeuronDef {
    pub name: String,
    pub params: Vec<Param>,
    /// Parameter overrides applied at construction — `(name, value)` pairs,
    /// already evaluated where the type was constructed.
    pub overrides: Vec<(String, Value)>,
    /// The state-member declarations (`voltage = rest`), in order.
    pub members: Vec<Stmt>,
    /// `each step dt { … }` blocks — the variable is the dt binding's name.
    pub dynamics: Vec<(galva_syntax::ast::Ident, Block)>,
    /// `when condition { … }` blocks.
    pub events: Vec<(Expr, Block)>,
    pub env: Env,
}

/// A population of neurons (SPEC §12): a type and a count. Per-neuron state
/// exists only inside a running simulation — the population itself is a
/// description, not a pile of voltages.
pub struct Population {
    pub def: Rc<NeuronDef>,
    pub count: usize,
    /// Positions in meters, one per neuron, when the population is placed
    /// with `at` (SPEC §12.2). `connect`'s `dist` reads these.
    pub positions: Option<Vec<(f64, f64)>>,
}

/// A network: named populations plus the synapses `connect` wires between
/// them (SPEC §12).
pub struct Network {
    pub populations: Vec<(String, Rc<RefCell<Population>>)>,
    pub connections: Vec<Connection>,
    /// How many `connect` calls shaped this network — mixed into each call's
    /// seed so two default-seeded connections do not draw correlated pairs.
    pub connect_count: u64,
}

/// One `connect` statement's worth of synapses, in seconds for delays —
/// conversion to whole steps happens against the simulation's own timestep.
pub struct Connection {
    pub source: usize,
    pub target: usize,
    pub synapses: Vec<Synapse>,
    /// The plasticity rule `learning:` carries, if any (SPEC §12.4).
    pub learning: Option<StdpRule>,
}

/// The pair-based STDP of SPEC §12.4 — times in seconds, amplitudes and the
/// bound as fractions of the synapse's initial weight.
#[derive(Clone)]
pub struct StdpRule {
    pub tau_plus: f64,
    pub tau_minus: f64,
    pub a_plus: f64,
    pub a_minus: f64,
    pub max: f64,
}

/// A synapse: who fires, who receives, what the spike contributes, how long
/// the axon takes. The weight lives here so plasticity can rewrite it — the
/// delivery reads it when the spike arrives, not when it left.
pub struct Synapse {
    pub src_neuron: usize,
    pub tgt_neuron: usize,
    pub weight: f64,
    /// The initial weight — STDP's amplitudes and bound are fractions of it.
    pub w0: f64,
    pub delay: f64,
}

/// The running simulation's context, live while a `when` block executes —
/// `spike()` and `pause()` are meaningful only here.
/// Adjacency for delivery: `[population][neuron]` → the outgoing
/// `(target population, target neuron, delay, connection, synapse)` of every
/// synapse. The weight is read live from the network at emission — plasticity
/// rewrites it between spikes, and the next spike must carry the new weight.
pub type Adjacency = Vec<Vec<Vec<(usize, usize, f64, usize, usize)>>>;

/// What a step's synaptic arrivals carry: `(target population, target
/// neuron, weight)`.
pub type Deliveries = Vec<Vec<(usize, usize, f64)>>;

pub struct SimContext {
    pub time: f64,
    pub step_index: u64,
    pub step: f64,
    pub pop_index: usize,
    pub population: String,
    pub index: usize,
    pub spikes: Rc<RefCell<Vec<(f64, String, usize)>>>,
    pub refractory_until: Rc<RefCell<f64>>,
    pub adjacency: Rc<Adjacency>,
    pub deliveries: Rc<RefCell<Deliveries>>,
    pub net: Rc<RefCell<Network>>,
    /// Last spike time of every neuron — `[population][neuron]` — the memory
    /// nearest-spike STDP pairs against.
    pub last_spikes: Rc<RefCell<Vec<Vec<Option<f64>>>>>,
}

pub struct Closure {
    pub params: Vec<Param>,
    pub body: ClosureBody,
    pub env: Env,
}

pub enum ClosureBody {
    Block(Block),
    Expr(Expr),
}

impl Value {
    pub fn type_name(&self) -> &'static str {
        match self {
            Value::None => "none",
            Value::Bool(_) => "bool",
            Value::Int(_) => "int",
            Value::Float(_) => "float",
            Value::Text(_) => "text",
            Value::List(_) => "list",
            Value::Object(_) => "object",
            Value::Range { .. } => "range",
            Value::Function(_) => "function",
            Value::Builtin(_) => "function",
            Value::Tensor(_) => "tensor",
            Value::LayerDef(_) => "layer",
            Value::NeuronDef(_) => "neuron type",
            Value::Population(_) => "population",
            Value::Network(_) => "network",
            Value::LayerInstance(_) => "layer",
            Value::Chain(_) => "chain",
            Value::Tokenizer(_) => "tokenizer",
        }
    }

    fn truthy(&self, span: Span) -> Result<bool, RuntimeError> {
        match self {
            Value::Bool(b) => Ok(*b),
            other => Err(RuntimeError::new(
                span,
                format!(
                    "expected true or false here, but found {} — Galva does not guess truthiness",
                    other.type_name()
                ),
            )),
        }
    }

    pub fn display(&self) -> String {
        match self {
            Value::None => "none".to_string(),
            Value::Bool(b) => b.to_string(),
            Value::Int(i) => i.to_string(),
            Value::Float(f) => {
                let mut text = format!("{f}");
                if text == "-0" {
                    text = "0".to_string();
                }
                text
            }
            Value::Text(t) => t.to_string(),
            Value::List(items) => {
                let inner = items
                    .borrow()
                    .iter()
                    .map(|v| v.display())
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("[{inner}]")
            }
            Value::Object(entries) => {
                let inner = entries
                    .borrow()
                    .iter()
                    .map(|(k, v)| format!("{k}: {}", v.display()))
                    .collect::<Vec<_>>()
                    .join(", ");
                format!("{{ {inner} }}")
            }
            Value::Range {
                start,
                end,
                inclusive,
            } => {
                if *inclusive {
                    format!("{start}..={end}")
                } else {
                    format!("{start}..{end}")
                }
            }
            Value::Function(_) => "<function>".to_string(),
            Value::Builtin(name) => format!("<builtin {name}>"),
            Value::LayerDef(def) => format!("<layer {}>", def.name),
            Value::NeuronDef(def) => format!("<neuron {}>", def.name),
            Value::Population(pop) => {
                let borrowed = pop.borrow();
                format!("<{} × {}>", borrowed.def.name, borrowed.count)
            }
            Value::Network(net) => format!(
                "<network of {} population(s)>",
                net.borrow().populations.len()
            ),
            Value::LayerInstance(_) => "<layer instance>".to_string(),
            Value::Chain(blocks) => format!("<chain of {} block(s)>", blocks.len()),
            Value::Tokenizer(tok) => format!("<tokenizer of {} pieces>", tok.pieces.len()),
            Value::Tensor(t) => {
                // Printing is the explicit, documented crossing — a report,
                // never arithmetic. One host copy per print, in the open.
                let host = t.host_copy().unwrap_or_default();
                if host.len() == 1 {
                    return format!("{:.4}", host[0]);
                }
                let preview: Vec<String> = host.iter().take(4).map(|v| format!("{v:.3}")).collect();
                format!("tensor({}) [{}]", t.shape_words(), preview.join(", "))
            }
        }
    }
}

impl fmt::Debug for Value {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.display())
    }
}

// Scopes
// ---------------------------------------------------------------------------

pub struct Scope {
    vars: HashMap<String, Value>,
    parent: Option<Env>,
}

pub type Env = Rc<RefCell<Scope>>;

fn new_env(parent: Option<Env>) -> Env {
    Rc::new(RefCell::new(Scope {
        vars: HashMap::new(),
        parent,
    }))
}

fn lookup(env: &Env, name: &str) -> Option<Value> {
    let borrowed = env.borrow();
    if let Some(value) = borrowed.vars.get(name) {
        return Some(value.clone());
    }
    borrowed.parent.as_ref().and_then(|p| lookup(p, name))
}

fn assign(env: &Env, name: &str, value: Value) {
    // Write to the nearest existing binding; otherwise declare in the current scope.
    if env.borrow().vars.contains_key(name) {
        watch_name(name, &value);
        env.borrow_mut().vars.insert(name.to_string(), value);
        return;
    }
    let parent = env.borrow().parent.clone();
    if let Some(parent) = parent
        && lookup(&parent, name).is_some()
    {
        assign(&parent, name, value);
        return;
    }
    watch_name(name, &value);
    env.borrow_mut().vars.insert(name.to_string(), value);
}

fn declare(env: &Env, name: &str, value: Value) {
    watch_name(name, &value);
    env.borrow_mut().vars.insert(name.to_string(), value);
}

/// Tensors learn the name they are bound to (ADR 0018 slice 4): gradient
/// health is reported against `w` and `tokEmbed`, the names the user wrote —
/// never against engine internals. One thread-local insertion per binding,
/// gated inside the watch module when the debugger is off.
fn watch_name(name: &str, value: &Value) {
    if let Value::Tensor(tensor) = value {
        galva_tensor::watch::name_tensor(tensor.id, name);
    }
}

// Errors and control flow
// ---------------------------------------------------------------------------

pub struct RuntimeError {
    pub span: Span,
    pub message: String,
}

impl RuntimeError {
    fn new(span: Span, message: impl Into<String>) -> Self {
        RuntimeError {
            span,
            message: message.into(),
        }
    }

    pub fn diagnostic(&self) -> Diagnostic {
        Diagnostic::error(self.message.clone()).with_label(Label::primary(self.span, ""))
    }
}

enum Flow {
    Normal(Value),
    Break,
    Continue,
    Return(Value),
}

// The interpreter
// ---------------------------------------------------------------------------

/// Output captured or printed by `print` — the CLI wires this to stdout,
/// tests capture it.
pub struct Interpreter {
    pub output: Vec<String>,
    /// Directory of the file being run — `use "./x.gva"` resolves from here.
    pub base_dir: Option<std::path::PathBuf>,
    /// Modules already evaluated, by canonical path: each file runs once.
    modules: std::collections::HashMap<std::path::PathBuf, Vec<(String, Value)>>,
    /// Files currently being loaded — a cycle is an error in plain words.
    loading: Vec<std::path::PathBuf>,
    /// True while layer members evaluate — `repeat` reads as the chain
    /// constructor there, not the plain loop.
    building_layer_members: bool,
    /// Implicit iteration counters of the enclosing loops, innermost last —
    /// `every N steps` reads the nearest one (ADR 0006).
    loop_counters: Vec<usize>,
    /// The file currently executing — watch sites carry it so a deferred
    /// fault report can name its source. Best-effort across modules: the
    /// entry file, which is where single-file programs live.
    current_file: std::rc::Rc<str>,
    /// Explain mode (ADR 0018 §6): construction of layers is recorded,
    /// `train` is a no-op, the anatomy prints at the end.
    explain_mode: bool,
    /// Layer instances in construction order — the anatomy's raw material.
    explain_instances: Vec<Rc<LayerInstance>>,
    /// The global scope of the last run — root instances are named after
    /// the binding the user wrote, found here by identity.
    global_scope: Option<Env>,
    /// The simulation context while a `when` block runs — `spike()` and
    /// `pause()` read it; outside a simulation they are honest errors.
    sim: Option<SimContext>,
}

impl Default for Interpreter {
    fn default() -> Self {
        Self::new()
    }
}

impl Interpreter {
    pub fn new() -> Self {
        Interpreter {
            output: Vec::new(),
            base_dir: None,
            modules: std::collections::HashMap::new(),
            loading: Vec::new(),
            building_layer_members: false,
            loop_counters: Vec::new(),
            current_file: std::rc::Rc::from(""),
            explain_mode: false,
            explain_instances: Vec::new(),
            global_scope: None,
            sim: None,
        }
    }

    /// Turn on explain mode: the run records layer construction, `train`
    /// does nothing, and `explain_anatomy` renders the model tree.
    pub fn enable_explain_mode(&mut self) {
        self.explain_mode = true;
    }

    /// Run a program as the given file — `use` resolves relative to its directory.
    pub fn run_file(
        &mut self,
        program: &Program,
        path: &std::path::Path,
    ) -> Result<(), RuntimeError> {
        self.base_dir = path.parent().map(|p| p.to_path_buf());
        self.current_file = std::rc::Rc::from(path.to_string_lossy().as_ref());
        self.run(program)
    }

    /// Load a module: resolve the path, evaluate the file once in its own
    /// scope, and bring the names it marks `export` into the importer.
    /// Everything else stays private to the file (SPEC §15).
    /// The standard library directory — the shared search of SPEC §15,
    /// one implementation for the checker and both engines.
    fn std_dir(&self) -> Option<std::path::PathBuf> {
        let base = self
            .base_dir
            .clone()
            .unwrap_or_else(|| std::path::PathBuf::from("."));
        galva_syntax::resolve::find_std_dir(&base)
    }

    fn use_module(
        &mut self,
        path: &galva_syntax::ast::UsePath,
        env: &Env,
        span: galva_diagnostics::Span,
    ) -> Result<(), RuntimeError> {
        use galva_syntax::ast::UsePath;
        // `use galva` bare is the prelude (ADR 0014, SPEC §15): every
        // top-level module of std/, in sorted order — exactly as if each
        // line were written out, cached the same way.
        if let UsePath::Module(parts) = path
            && parts.len() == 1
        {
            if parts[0].name != "galva" {
                return Err(RuntimeError::new(
                    span,
                    format!(
                        "there is no module `{}` — the standard library is `galva` (write `use galva.nn`, or `use galva` for everything)",
                        parts[0].name
                    ),
                ));
            }
            let Some(std) = self.std_dir() else {
                return Err(RuntimeError::new(
                    span,
                    "there is no standard library here — the search of SPEC §15 found no std/ directory",
                ));
            };
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&std)
                .map_err(|e| {
                    RuntimeError::new(span, format!("cannot read `{}`: {e}", std.display()))
                })?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "gva"))
                .collect();
            files.sort();
            for file in files {
                self.load_module_file(&file, env, span)?;
            }
            return Ok(());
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
                // The first component is the library's name, literally
                // (ADR 0014) — a typo must never alias the standard library.
                if parts[0].name != "galva" {
                    let written = parts
                        .iter()
                        .map(|p| p.name.clone())
                        .collect::<Vec<_>>()
                        .join(".");
                    return Err(RuntimeError::new(
                        span,
                        format!(
                            "there is no module `{written}` — module paths begin with `galva`, the standard library"
                        ),
                    ));
                }
                // `use galva.nn` — walk up from the importing file looking for
                // std/nn.gva or std/nn/mod.gva (documented resolution rule).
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
                        return Err(RuntimeError::new(
                            span,
                            format!(
                                "there is no module `{tail}` — looked for std/{tail}.gva in the standard library (SPEC §15)"
                            ),
                        ));
                    }
                }
            }
        };
        self.load_module_file(&resolved, env, span)
    }

    /// Load one module file: evaluate once in its own scope, cache the
    /// exports, declare them in the importer's scope.
    fn load_module_file(
        &mut self,
        resolved: &std::path::Path,
        env: &Env,
        span: galva_diagnostics::Span,
    ) -> Result<(), RuntimeError> {
        let resolved = resolved.to_path_buf();
        let canonical = resolved.canonicalize().unwrap_or(resolved.clone());
        if self.loading.contains(&canonical) {
            return Err(RuntimeError::new(
                span,
                format!(
                    "circular import — `{}` is already being loaded",
                    resolved.display()
                ),
            ));
        }
        if let Some(exports) = self.modules.get(&canonical).cloned() {
            for (name, value) in exports {
                declare(env, &name, value);
            }
            return Ok(());
        }
        let source = std::fs::read_to_string(&canonical).map_err(|e| {
            RuntimeError::new(span, format!("cannot read `{}`: {e}", resolved.display()))
        })?;
        let parsed = galva_syntax::parser::parse_str(&source);
        if parsed.diagnostics.has_errors() {
            return Err(RuntimeError::new(
                span,
                format!(
                    "`{}` does not parse — run galva check on it",
                    resolved.display()
                ),
            ));
        }
        self.loading.push(canonical.clone());
        // Evaluate in a fresh root scope: privacy falls out of scoping itself.
        // A fresh global scope: builtins yes, the importer’s locals no.
        let module_env = self.global_env();
        let inner = (|| -> Result<(), RuntimeError> {
            for stmt in &parsed.program.stmts {
                match self.stmt(stmt, &module_env)? {
                    Flow::Normal(_) | Flow::Return(_) => {}
                    Flow::Break | Flow::Continue => {}
                }
            }
            Ok(())
        })();
        self.loading.pop();
        if let Err(err) = inner {
            // The error's span indexes the module's source, not the importer's —
            // render it here against the right file, then point at the use site.
            eprintln!(
                "{}",
                galva_diagnostics::render::render(
                    &err.diagnostic(),
                    &source,
                    &resolved.display().to_string(),
                    galva_diagnostics::ColorChoice::Auto,
                )
                .text
            );
            return Err(RuntimeError::new(
                span,
                format!("error inside `{}`: {}", resolved.display(), err.message),
            ));
        }
        // Collect the names the module exported.
        let mut exports = Vec::new();
        for stmt in &parsed.program.stmts {
            let (exported, name) = match &stmt.kind {
                StmtKind::Fn(f) => (f.exported, Some(f.name.name.clone())),
                StmtKind::Layer(l)
                | StmtKind::Model(l)
                | StmtKind::Neuron(l)
                | StmtKind::Agent(l) => (l.exported, Some(l.name.name.clone())),
                _ => (false, None),
            };
            if exported
                && let Some(name) = name
                && let Some(value) = lookup(&module_env, &name)
            {
                exports.push((name.clone(), value.clone()));
                declare(env, &name, value);
            }
        }
        self.modules.insert(canonical, exports);
        Ok(())
    }

    /// Run a parsed program in a fresh global scope.
    pub fn run(&mut self, program: &Program) -> Result<(), RuntimeError> {
        let total = std::time::Instant::now();
        let result = self.run_inner(program);
        crate::prof::report(total.elapsed().as_nanos() as u64);
        result
    }

    fn run_inner(&mut self, program: &Program) -> Result<(), RuntimeError> {
        // A program starts with a clean scan slate: a previous run that
        // errored before any drain point must not leak its pending scans
        // into this one's reports.
        galva_tensor::watch::reset_scan();
        galva_tensor::watch::set_program_file(&self.current_file);
        let env = self.global_env();
        self.global_scope = Some(env.clone());
        for stmt in &program.stmts {
            let flowed = self.stmt(stmt, &env).map_err(|mut err| {
                // A deferred GPU fault surfaces at the step boundary, inside
                // whatever expression happened to be evaluating then. Its
                // true provenance was recorded with the scan: the rendered
                // frame must be the producing expression, not this one.
                if err.message.starts_with("watch: first non-finite")
                    && let Some((site, _, _)) = galva_tensor::watch::take_fault_site()
                {
                    err.span = galva_diagnostics::Span::new(site.start, site.end);
                }
                err
            })?;
            match flowed {
                Flow::Return(_) => {
                    return Err(RuntimeError::new(
                        stmt.span,
                        "`return` outside of a function — it only makes sense inside one",
                    ));
                }
                Flow::Break | Flow::Continue => {
                    return Err(RuntimeError::new(
                        stmt.span,
                        "break/continue outside of a loop",
                    ));
                }
                Flow::Normal(_) => {}
            }
        }
        // The program ended without hitting a drain point — forward-only
        // runs that never copy a tensor back still get their detection.
        if let Err(e) = galva_tensor::watch::end_of_program() {
            let mut err = RuntimeError::new(
                program
                    .stmts
                    .last()
                    .map(|s| s.span)
                    .unwrap_or(galva_diagnostics::Span::new(0, 0)),
                e.0,
            );
            if err.message.starts_with("watch: first non-finite")
                && let Some((site, _, _)) = galva_tensor::watch::take_fault_site()
            {
                err.span = galva_diagnostics::Span::new(site.start, site.end);
            }
            return Err(err);
        }
        Ok(())
    }

    fn global_env(&self) -> Env {
        let env = new_env(None);
        for name in [
            "print",
            "len",
            "train",
            "network",
            "spike",
            "pause",
            "spikes",
            "grid",
            "stdp",
            "str",
            "int",
            "float",
            "abs",
            "sqrt",
            "min",
            "max",
            "type",
            // tensor constructors and operations
            "zeros",
            "ones",
            "full",
            "randn",
            "tensor",
            "dot",
            "sum",
            "mean",
            "softmax",
            "crossEntropy",
            "relu",
            "sin",
            "cos",
            "exp",
            "log",
            "tanh",
            "sigmoid",
            "idxImages",
            "images",
            "idxLabels",
            "accuracy",
            "gather",
            "concat",
            "argmax",
            "iota",
            "causalMask",
            "conv1d",
            "conv2d",
            "charTokens",
            "trainTokenizer",
            "text",
            "detokenize",
            "adamFused",
        ] {
            declare(&env, name, Value::Builtin(name));
        }
        env
    }

    fn unsupported(&self, span: Span, what: &str, milestone: &str) -> RuntimeError {
        RuntimeError::new(
            span,
            format!("{what} is planned for {milestone} — the interpreter does not run it yet"),
        )
    }

    // ---- statements ----

    fn stmt(&mut self, stmt: &Stmt, env: &Env) -> Result<Flow, RuntimeError> {
        match &stmt.kind {
            StmtKind::Use(path) => {
                self.use_module(path, env, stmt.span)?;
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Const { name, value, .. } => {
                let value = self.expr(value, env)?;
                declare(env, &name.name, value);
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Fn(decl) => {
                let closure = Closure {
                    params: decl.params.clone(),
                    body: match &decl.body {
                        FnBody::Block(b) => ClosureBody::Block(b.clone()),
                        FnBody::Expr(e) => ClosureBody::Expr((**e).clone()),
                    },
                    env: env.clone(),
                };
                declare(env, &decl.name.name, Value::Function(Rc::new(closure)));
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Kernel(_) => Err(self.unsupported(stmt.span, "`kernel`", "milestone M11")),
            StmtKind::Layer(decl) | StmtKind::Model(decl) => {
                let mut members = Vec::new();
                let mut run = None;
                for inner in &decl.body.stmts {
                    match &inner.kind {
                        StmtKind::RunDef { params, body } => {
                            if run.is_some() {
                                return Err(RuntimeError::new(
                                    inner.span,
                                    "a layer has at most one `run` block",
                                ));
                            }
                            run = Some((params.clone(), body.clone()));
                        }
                        _ => members.push(inner.clone()),
                    }
                }
                let def = Rc::new(LayerDef {
                    name: decl.name.name.clone(),
                    params: decl.params.clone(),
                    members,
                    run,
                    env: env.clone(),
                });
                declare(env, &decl.name.name, Value::LayerDef(def));
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Neuron(decl) => {
                let mut members = Vec::new();
                let mut dynamics = Vec::new();
                let mut events = Vec::new();
                for inner in &decl.body.stmts {
                    match &inner.kind {
                        StmtKind::EachStep { var, body } => {
                            dynamics.push((var.clone(), body.clone()));
                        }
                        StmtKind::When { cond, body } => {
                            events.push((cond.clone(), body.clone()));
                        }
                        _ => members.push(inner.clone()),
                    }
                }
                let def = Rc::new(NeuronDef {
                    name: decl.name.name.clone(),
                    params: decl.params.clone(),
                    overrides: Vec::new(),
                    members,
                    dynamics,
                    events,
                    env: env.clone(),
                });
                declare(env, &decl.name.name, Value::NeuronDef(def));
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Agent(_) => Err(self.unsupported(stmt.span, "`agent`", "milestone M10")),
            StmtKind::RunDef { .. } => Err(self.unsupported(
                stmt.span,
                "`run` outside a layer",
                "no milestone — `run` belongs inside a layer or model",
            )),
            StmtKind::Interface { .. } => {
                Err(self.unsupported(stmt.span, "sense/act interfaces", "milestone M10"))
            }
            StmtKind::Parallel { .. } => {
                Err(self.unsupported(stmt.span, "`parallel`", "milestone M11"))
            }
            StmtKind::When { .. } => Err(RuntimeError::new(
                stmt.span,
                "`when` belongs inside a `neuron` declaration — it is the neuron's event, not a statement",
            )),
            StmtKind::EachStep { .. } => Err(RuntimeError::new(
                stmt.span,
                "`each step` belongs inside a `neuron` declaration — it is the neuron's dynamics, not a statement",
            )),
            StmtKind::Every { period, body, .. } => {
                // ADR 0006: exactly `if counter % N == 0 { body }` against the
                // nearest enclosing loop's implicit counter.
                let Some(counter) = self.loop_counters.last().copied() else {
                    return Err(RuntimeError::new(
                        stmt.span,
                        "`every` needs an enclosing loop — there is no step counter here",
                    ));
                };
                let period_value = self.expr(period, env)?;
                let Value::Int(n) = period_value else {
                    return Err(RuntimeError::new(
                        period.span,
                        format!(
                            "`every` needs a whole number, found {}",
                            period_value.type_name()
                        ),
                    ));
                };
                if n <= 0 {
                    return Err(RuntimeError::new(
                        period.span,
                        "`every` needs a positive period — `every 100 steps`",
                    ));
                }
                if counter % (n as usize) == 0 {
                    return self.block(body, env);
                }
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Assign { targets, op, value } => {
                let value = self.expr(value, env)?;
                self.assign(targets, *op, value, env, stmt.span)?;
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                for (cond, body) in branches {
                    if self.expr(cond, env)?.truthy(cond.span)? {
                        return self.block(body, env);
                    }
                }
                if let Some(body) = else_body {
                    return self.block(body, env);
                }
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::While { cond, body } => {
                // One implicit counter per loop, pushed once, popped once —
                // break falls through to the single pop, return/error pop early.
                self.loop_counters.push(0);
                while self.expr(cond, env)?.truthy(cond.span)? {
                    match self.block(body, env) {
                        Err(e) => {
                            self.loop_counters.pop();
                            return Err(e);
                        }
                        Ok(Flow::Break) => break,
                        Ok(Flow::Return(v)) => {
                            self.loop_counters.pop();
                            return Ok(Flow::Return(v));
                        }
                        _ => {}
                    }
                    if let Some(top) = self.loop_counters.last_mut() {
                        *top += 1;
                    }
                }
                self.loop_counters.pop();
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::For { vars, iter, body } => {
                let iterated = self.expr(iter, env)?;
                let items = self.iterate(&iterated, iter.span)?;
                self.loop_counters.push(0);
                for item in items {
                    match vars.len() {
                        1 => assign(env, &vars[0].name, item),
                        2 => {
                            let pair = match item {
                                Value::List(items) if items.borrow().len() == 2 => items,
                                _ => {
                                    return Err(RuntimeError::new(
                                        iter.span,
                                        "`for a, b in …` needs pairs — lists of exactly two items",
                                    ));
                                }
                            };
                            let borrowed = pair.borrow();
                            assign(env, &vars[0].name, borrowed[0].clone());
                            assign(env, &vars[1].name, borrowed[1].clone());
                        }
                        _ => {
                            return Err(RuntimeError::new(
                                vars.first().map_or(iter.span, |v| v.span),
                                "`for` takes one loop variable, or two for pairs",
                            ));
                        }
                    }
                    match self.block(body, env) {
                        Err(e) => {
                            self.loop_counters.pop();
                            return Err(e);
                        }
                        Ok(Flow::Break) => break,
                        Ok(Flow::Return(v)) => {
                            self.loop_counters.pop();
                            return Ok(Flow::Return(v));
                        }
                        _ => {}
                    }
                    if let Some(top) = self.loop_counters.last_mut() {
                        *top += 1;
                    }
                }
                self.loop_counters.pop();
                Ok(Flow::Normal(Value::None))
            }
            StmtKind::Return(value) => {
                let value = match value {
                    Some(e) => self.expr(e, env)?,
                    None => Value::None,
                };
                Ok(Flow::Return(value))
            }
            StmtKind::Break => Ok(Flow::Break),
            StmtKind::Continue => Ok(Flow::Continue),
            StmtKind::Expr(e) => {
                let value = self.expr(e, env)?;
                Ok(Flow::Normal(value))
            }
        }
    }

    fn block(&mut self, block: &Block, env: &Env) -> Result<Flow, RuntimeError> {
        let scope = new_env(Some(env.clone()));
        let mut last = Value::None;
        for stmt in &block.stmts {
            match self.stmt(stmt, &scope)? {
                Flow::Normal(v) => last = v,
                flow @ (Flow::Break | Flow::Continue | Flow::Return(_)) => return Ok(flow),
            }
        }
        Ok(Flow::Normal(last))
    }

    fn iterate(&self, value: &Value, span: Span) -> Result<Vec<Value>, RuntimeError> {
        match value {
            Value::Range {
                start,
                end,
                inclusive,
            } => {
                let stop = if *inclusive { end + 1 } else { *end };
                Ok(((*start)..stop).map(Value::Int).collect())
            }
            Value::List(items) => Ok(items.borrow().clone()),
            Value::Text(text) => Ok(text
                .chars()
                .map(|c| Value::Text(Rc::new(c.to_string())))
                .collect()),
            other => Err(RuntimeError::new(
                span,
                format!(
                    "cannot loop over {} — try a range or a list",
                    other.type_name()
                ),
            )),
        }
    }

    // ---- assignment ----

    fn assign(
        &mut self,
        targets: &[Expr],
        op: AssignOp,
        value: Value,
        env: &Env,
        span: Span,
    ) -> Result<(), RuntimeError> {
        if targets.len() > 1 {
            // Destructuring: `a, b = pair` — only plain `=` makes sense.
            let items = match &value {
                Value::List(items) => items.borrow().clone(),
                _ => {
                    return Err(RuntimeError::new(
                        span,
                        format!(
                            "cannot unpack {} — destructuring needs a list",
                            value.type_name()
                        ),
                    ));
                }
            };
            if items.len() != targets.len() {
                return Err(RuntimeError::new(
                    span,
                    format!(
                        "cannot unpack {} values into {} names",
                        items.len(),
                        targets.len()
                    ),
                ));
            }
            for (target, item) in targets.iter().zip(items) {
                self.assign_one(target, AssignOp::Assign, item, env)?;
            }
            return Ok(());
        }
        self.assign_one(&targets[0], op, value, env)
    }

    fn assign_one(
        &mut self,
        target: &Expr,
        op: AssignOp,
        value: Value,
        env: &Env,
    ) -> Result<(), RuntimeError> {
        let value = if op == AssignOp::Assign {
            value
        } else {
            let current = self.expr(target, env)?;
            let binop = match op {
                AssignOp::Add => BinOp::Add,
                AssignOp::Sub => BinOp::Sub,
                AssignOp::Mul => BinOp::Mul,
                AssignOp::Div => BinOp::Div,
                AssignOp::Assign => unreachable!(),
            };
            self.binary(binop, current, value, target.span)?
        };
        match &target.kind {
            ExprKind::Ident(name) => {
                assign(env, name, value);
                Ok(())
            }
            ExprKind::Index { object, indices } => {
                let container = self.expr(object, env)?;
                let mut evaluated = Vec::new();
                for index in indices {
                    evaluated.push(self.expr(index, env)?);
                }
                self.index_assign(&container, &evaluated, value, target.span)
            }
            ExprKind::Member { object, name } => {
                let container = self.expr(object, env)?;
                match container {
                    Value::Object(entries) => {
                        let mut entries = entries.borrow_mut();
                        if let Some(slot) = entries.iter_mut().find(|(k, _)| k == &name.name) {
                            slot.1 = value;
                        } else {
                            entries.push((name.name.clone(), value));
                        }
                        Ok(())
                    }
                    Value::LayerInstance(instance) => {
                        // Writing a member is the same binding write `run`
                        // performs — the construction environment is the one
                        // shared place, so the next call reads the update
                        // (ADR 0003: the optimizer updates these very objects).
                        if lookup(&instance.env, &name.name).is_some() {
                            assign(&instance.env, &name.name, value);
                            Ok(())
                        } else {
                            Err(RuntimeError::new(
                                target.span,
                                format!("this layer has no member or parameter `{}`", name.name),
                            ))
                        }
                    }
                    other => Err(RuntimeError::new(
                        target.span,
                        format!(
                            "cannot set a field on {} — only objects and layers have fields",
                            other.type_name()
                        ),
                    )),
                }
            }
            _ => Err(RuntimeError::new(
                target.span,
                "cannot assign to this — targets are names, fields or indices",
            )),
        }
    }

    fn index_assign(
        &mut self,
        container: &Value,
        indices: &[Value],
        value: Value,
        span: Span,
    ) -> Result<(), RuntimeError> {
        if indices.len() != 1 {
            return Err(RuntimeError::new(
                span,
                "multi-axis indexing belongs to tensors, which arrive with the tensor milestones",
            ));
        }
        match (container, &indices[0]) {
            (Value::List(items), Value::Int(i)) => {
                let mut items = items.borrow_mut();
                let len = items.len() as i64;
                let at = if *i < 0 { len + i } else { *i };
                if at < 0 || at >= len {
                    return Err(RuntimeError::new(
                        span,
                        format!("index {i} is outside the list of {len} items"),
                    ));
                }
                items[at as usize] = value;
                Ok(())
            }
            (Value::Object(entries), Value::Text(key)) => {
                let mut entries = entries.borrow_mut();
                if let Some(slot) = entries.iter_mut().find(|(k, _)| k == key.as_str()) {
                    slot.1 = value;
                } else {
                    entries.push((key.to_string(), value));
                }
                Ok(())
            }
            (container, index) => Err(RuntimeError::new(
                span,
                format!(
                    "cannot index {} with {}",
                    container.type_name(),
                    index.type_name()
                ),
            )),
        }
    }

    // ---- expressions ----

    fn expr(&mut self, expr: &Expr, env: &Env) -> Result<Value, RuntimeError> {
        // Watch provenance: every tensor born inside this expression carries
        // its site, so a fault report — synchronous on CPU, deferred to the
        // step boundary on GPU — points at the code that caused it. The
        // discipline is a stack: subexpressions overwrite the site while
        // they evaluate and the parent restores its own on their return —
        // so a tensor is always attributed to the expression whose own
        // evaluation produced it, never to an operand.
        let prior_site = galva_tensor::watch::site_now();
        galva_tensor::watch::set_site(self.current_file.clone(), expr.span.start, expr.span.end);
        let outcome = self.expr_inner(expr, env);
        galva_tensor::watch::restore_site(prior_site);
        outcome
    }

    fn expr_inner(&mut self, expr: &Expr, env: &Env) -> Result<Value, RuntimeError> {
        match &expr.kind {
            ExprKind::Int(raw) => parse_int(raw).map(Value::Int).ok_or_else(|| {
                RuntimeError::new(expr.span, format!("`{raw}` is not a valid integer"))
            }),
            ExprKind::Float(raw) => raw
                .replace('_', "")
                .parse::<f64>()
                .map(Value::Float)
                .map_err(|_| {
                    RuntimeError::new(expr.span, format!("`{raw}` is not a valid number"))
                }),
            ExprKind::Percent(raw) => {
                let amount = raw.replace('_', "").parse::<f64>().map_err(|_| {
                    RuntimeError::new(expr.span, format!("`{raw}` is not a valid percent"))
                })?;
                Ok(Value::Float(amount / 100.0))
            }
            ExprKind::Unit {
                amount,
                unit,
                is_float: _,
            } => {
                let value = amount.replace('_', "").parse::<f64>().map_err(|_| {
                    RuntimeError::new(expr.span, format!("`{amount}` is not a valid number"))
                })?;
                match galva_syntax::units::parse_unit(unit) {
                    Some((_, scale)) => Ok(Value::Float(value * scale)),
                    None => Err(RuntimeError::new(
                        expr.span,
                        format!(
                            "`{unit}` is not a known unit — this should have been caught at check time"
                        ),
                    )),
                }
            }
            ExprKind::Text(text) => Ok(Value::Text(Rc::new(text.clone()))),
            ExprKind::TextInterp(parts) => {
                let mut out = String::new();
                for part in parts {
                    match part {
                        InterpPart::Text(text) => out.push_str(text),
                        InterpPart::Expr(e) => out.push_str(&self.expr(e, env)?.display()),
                    }
                }
                Ok(Value::Text(Rc::new(out)))
            }
            ExprKind::Bool(b) => Ok(Value::Bool(*b)),
            ExprKind::NoneLit => Ok(Value::None),
            ExprKind::Ident(name) => lookup(env, name).ok_or_else(|| {
                RuntimeError::new(
                    expr.span,
                    format!("`{name}` is not defined — check the spelling or define it first"),
                )
            }),
            ExprKind::List(entries) => {
                let mut items = Vec::new();
                for entry in entries {
                    if entry.label.is_some() {
                        return Err(RuntimeError::new(
                            entry.value.span,
                            "labelled entries belong to tensor axes, not plain lists",
                        ));
                    }
                    items.push(self.expr(&entry.value, env)?);
                }
                Ok(Value::List(Rc::new(RefCell::new(items))))
            }
            ExprKind::Object(entries) => {
                let mut fields: Vec<(String, Value)> = Vec::new();
                for entry in entries {
                    let value = match &entry.value {
                        Some(e) => self.expr(e, env)?,
                        // Shorthand `{ name }` reads the variable of that name.
                        None => lookup(env, &entry.key.name).ok_or_else(|| {
                            RuntimeError::new(
                                entry.key.span,
                                format!(
                                    "`{}` is not defined — object shorthand reads the variable of the same name",
                                    entry.key.name
                                ),
                            )
                        })?,
                    };
                    if let Some(slot) = fields.iter_mut().find(|(k, _)| k == &entry.key.name) {
                        slot.1 = value;
                    } else {
                        fields.push((entry.key.name.clone(), value));
                    }
                }
                Ok(Value::Object(Rc::new(RefCell::new(fields))))
            }
            ExprKind::Range {
                start,
                end,
                inclusive,
            } => {
                let start = self.expr(start, env)?;
                let end = self.expr(end, env)?;
                let (Value::Int(start), Value::Int(end)) = (&start, &end) else {
                    return Err(RuntimeError::new(
                        expr.span,
                        "ranges need whole numbers on both sides",
                    ));
                };
                Ok(Value::Range {
                    start: *start,
                    end: *end,
                    inclusive: *inclusive,
                })
            }
            ExprKind::Unary { op, operand } => {
                let value = self.expr(operand, env)?;
                match op {
                    UnOp::Neg => match value {
                        Value::Int(i) => Ok(Value::Int(-i)),
                        Value::Float(f) => Ok(Value::Float(-f)),
                        Value::Tensor(t) => {
                            let out = galva_tensor::ops::neg(&t)
                                .map_err(|e| RuntimeError::new(expr.span, e.0))?;
                            Ok(Value::Tensor(out))
                        }
                        other => Err(RuntimeError::new(
                            expr.span,
                            format!("cannot negate {} — only numbers", other.type_name()),
                        )),
                    },
                    UnOp::Not => Ok(Value::Bool(!value.truthy(operand.span)?)),
                }
            }
            ExprKind::Binary { op, left, right } => {
                // Short-circuiting operators evaluate lazily.
                match op {
                    BinOp::And => {
                        let l = self.expr(left, env)?;
                        if !l.truthy(left.span)? {
                            return Ok(Value::Bool(false));
                        }
                        let r = self.expr(right, env)?;
                        return Ok(Value::Bool(r.truthy(right.span)?));
                    }
                    BinOp::Or => {
                        let l = self.expr(left, env)?;
                        if l.truthy(left.span)? {
                            return Ok(Value::Bool(true));
                        }
                        let r = self.expr(right, env)?;
                        return Ok(Value::Bool(r.truthy(right.span)?));
                    }
                    BinOp::NullCoalesce => {
                        let l = self.expr(left, env)?;
                        return match l {
                            Value::None => self.expr(right, env),
                            other => Ok(other),
                        };
                    }
                    BinOp::Pipe => return self.pipe(left, right, env),
                    _ => {}
                }
                let l = self.expr(left, env)?;
                let r = self.expr(right, env)?;
                self.binary(*op, l, r, expr.span)
            }
            ExprKind::Call {
                callee,
                args,
                block,
            } => self.call(callee, args, block.as_ref(), env, expr.span),
            ExprKind::Member { object, name } => {
                let target = self.expr(object, env)?;
                self.member(&target, name, expr.span)
            }
            ExprKind::Index { object, indices } => {
                let target = self.expr(object, env)?;
                if indices.len() != 1 {
                    return Err(RuntimeError::new(
                        expr.span,
                        "multi-axis indexing belongs to tensors, which arrive later",
                    ));
                }
                let index = self.expr(&indices[0], env)?;
                self.index(&target, &index, expr.span)
            }
            ExprKind::Lambda { params, body } => Ok(Value::Function(Rc::new(Closure {
                params: params.clone(),
                body: ClosureBody::Expr((**body).clone()),
                env: env.clone(),
            }))),
            ExprKind::At { object, spec } => {
                let target = self.expr(object, env)?;
                let Value::Population(pop) = target else {
                    return Err(RuntimeError::new(
                        expr.span,
                        format!(
                            "`at` positions a population, found {} — write `LIF * n at grid(…)`",
                            target.type_name()
                        ),
                    ));
                };
                let layout = self.expr(spec, env)?;
                let (rows, cols, spacing) = match &layout {
                    Value::Object(entries) => {
                        let borrowed = entries.borrow();
                        let get = |key: &str| {
                            borrowed
                                .iter()
                                .find(|(k, _)| k == key)
                                .map(|(_, v)| v.clone())
                        };
                        let is_grid =
                            matches!(get("kind"), Some(Value::Text(t)) if t.as_str() == "grid");
                        if !is_grid {
                            return Err(RuntimeError::new(
                                spec.span,
                                "`at` takes a layout — `grid(rows, cols, spacing:)`",
                            ));
                        }
                        let rows = match get("rows") {
                            Some(Value::Int(n)) => n as usize,
                            _ => {
                                return Err(RuntimeError::new(
                                    spec.span,
                                    "the grid layout is missing its rows",
                                ));
                            }
                        };
                        let cols = match get("cols") {
                            Some(Value::Int(n)) => n as usize,
                            _ => {
                                return Err(RuntimeError::new(
                                    spec.span,
                                    "the grid layout is missing its columns",
                                ));
                            }
                        };
                        let spacing = match get("spacing") {
                            Some(Value::Float(s)) => s,
                            _ => {
                                return Err(RuntimeError::new(
                                    spec.span,
                                    "the grid layout is missing its spacing",
                                ));
                            }
                        };
                        (rows, cols, spacing)
                    }
                    _ => {
                        return Err(RuntimeError::new(
                            spec.span,
                            "`at` takes a layout — `grid(rows, cols, spacing:)`",
                        ));
                    }
                };
                let count = pop.borrow().count;
                if rows * cols < count {
                    return Err(RuntimeError::new(
                        spec.span,
                        format!(
                            "a {rows}×{cols} grid holds {} positions, but the population has {count} neurons",
                            rows * cols
                        ),
                    ));
                }
                // Row-major layout: neuron i sits at row i/cols, column i%cols.
                let positions: Vec<(f64, f64)> = (0..count)
                    .map(|i| ((i / cols) as f64 * spacing, (i % cols) as f64 * spacing))
                    .collect();
                // `at` produces a fresh population — positioning a value must
                // never reposition another use of the same one.
                Ok(Value::Population(Rc::new(RefCell::new(Population {
                    def: pop.borrow().def.clone(),
                    count,
                    positions: Some(positions),
                }))))
            }
            ExprKind::Repeat { count, var, body } => {
                // In member position `repeat` is the chain constructor: each
                // iteration evaluates its lines — bare expressions producing
                // callables — with `i` bound, and the chain applies every
                // block in order. Everywhere else it is the plain loop.
                if self.building_layer_members {
                    let count_value = self.expr(count, env)?;
                    let Value::Int(n) = count_value else {
                        return Err(RuntimeError::new(
                            expr.span,
                            format!(
                                "`repeat` needs a whole number, found {}",
                                count_value.type_name()
                            ),
                        ));
                    };
                    let mut blocks: Vec<Vec<Value>> = Vec::new();
                    for i in 0..n {
                        let iter_scope = new_env(Some(env.clone()));
                        if let Some(var) = var {
                            declare(&iter_scope, &var.name, Value::Int(i));
                        }
                        let mut lines = Vec::new();
                        for inner in &body.stmts {
                            let StmtKind::Expr(line) = &inner.kind else {
                                return Err(RuntimeError::new(
                                    inner.span,
                                    "a repeat chain applies bare layer lines — one per line, no assignments",
                                ));
                            };
                            lines.push(self.expr(line, &iter_scope)?);
                        }
                        blocks.push(lines);
                    }
                    return Ok(Value::Chain(blocks));
                }
                let count = self.expr(count, env)?;
                let Value::Int(n) = count else {
                    return Err(RuntimeError::new(
                        expr.span,
                        format!("`repeat` needs a whole number, found {}", count.type_name()),
                    ));
                };
                self.loop_counters.push(0);
                for i in 0..n {
                    if let Some(var) = var {
                        assign(env, &var.name, Value::Int(i));
                    }
                    match self.block(body, env) {
                        Err(e) => {
                            self.loop_counters.pop();
                            return Err(e);
                        }
                        Ok(Flow::Break) => break,
                        Ok(Flow::Return(v)) => {
                            self.loop_counters.pop();
                            return Ok(v);
                        }
                        _ => {}
                    }
                    if let Some(top) = self.loop_counters.last_mut() {
                        *top += 1;
                    }
                }
                self.loop_counters.pop();
                Ok(Value::None)
            }
        }
    }

    fn pipe(&mut self, left: &Expr, right: &Expr, env: &Env) -> Result<Value, RuntimeError> {
        // The left side is evaluated exactly once, then injected as the first argument.
        let piped = self.expr(left, env)?;
        // `a -> f(b)` calls f(a, b); `a -> f` calls f(a).
        let (function, args, block, span) = match &right.kind {
            ExprKind::Call {
                callee,
                args,
                block,
            } => (
                self.expr(callee, env)?,
                args.clone(),
                block.as_ref(),
                right.span,
            ),
            _ => (self.expr(right, env)?, Vec::new(), None, right.span),
        };
        let mut evaluated = vec![(None, piped)];
        for arg in &args {
            let value = self.expr(&arg.value, env)?;
            evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
        }
        self.invoke(&function, evaluated, block, span)
    }

    fn member(&mut self, target: &Value, name: &Ident, span: Span) -> Result<Value, RuntimeError> {
        if let Value::Tensor(tensor) = target
            && let Some(result) = self.tensor_member(tensor, &name.name, span)?
        {
            return Ok(result);
        }
        match target {
            Value::Object(entries) => {
                let entries = entries.borrow();
                entries
                    .iter()
                    .find(|(k, _)| k == &name.name)
                    .map(|(_, v)| v.clone())
                    .ok_or_else(|| {
                        let known = entries
                            .iter()
                            .map(|(k, _)| k.as_str())
                            .collect::<Vec<_>>()
                            .join(", ");
                        RuntimeError::new(
                            span,
                            format!(
                                "this object has no field `{}` — it has: {}",
                                name.name, known
                            ),
                        )
                    })
            }
            Value::LayerInstance(instance) => lookup(&instance.env, &name.name).ok_or_else(|| {
                RuntimeError::new(
                    span,
                    format!("this layer has no member or parameter `{}`", name.name),
                )
            }),
            other => Err(RuntimeError::new(
                span,
                format!(
                    "cannot read a field of {} — only objects have fields",
                    other.type_name()
                ),
            )),
        }
    }

    fn index(&mut self, target: &Value, index: &Value, span: Span) -> Result<Value, RuntimeError> {
        match (target, index) {
            (Value::List(items), Value::Int(i)) => {
                let items = items.borrow();
                let len = items.len() as i64;
                let at = if *i < 0 { len + i } else { *i };
                if at < 0 || at >= len {
                    return Err(RuntimeError::new(
                        span,
                        format!("index {i} is outside the list of {len} items"),
                    ));
                }
                Ok(items[at as usize].clone())
            }
            (Value::Text(text), Value::Int(i)) => {
                let len = text.chars().count() as i64;
                let at = if *i < 0 { len + i } else { *i };
                text.chars()
                    .nth(at as usize)
                    .map(|c| Value::Text(Rc::new(c.to_string())))
                    .ok_or_else(|| {
                        RuntimeError::new(
                            span,
                            format!("index {i} is outside the text of {len} characters"),
                        )
                    })
            }
            (Value::Object(entries), Value::Text(key)) => entries
                .borrow()
                .iter()
                .find(|(k, _)| k == key.as_str())
                .map(|(_, v)| v.clone())
                .ok_or_else(|| {
                    RuntimeError::new(span, format!("this object has no field `{key}`"))
                }),
            (target, index) => Err(RuntimeError::new(
                span,
                format!(
                    "cannot index {} with {}",
                    target.type_name(),
                    index.type_name()
                ),
            )),
        }
    }

    // ---- arithmetic and comparisons ----

    fn binary(&mut self, op: BinOp, l: Value, r: Value, span: Span) -> Result<Value, RuntimeError> {
        use BinOp::*;
        // An equality against `none` is a presence check (SPEC §4), defined
        // for every value — it must never fall into tensor arithmetic.
        if matches!(op, Eq | NotEq) && (matches!(l, Value::None) || matches!(r, Value::None)) {
            let both_none = matches!(l, Value::None) && matches!(r, Value::None);
            return Ok(Value::Bool(if op == Eq { both_none } else { !both_none }));
        }
        // Tensor arithmetic: either operand a tensor lifts the other to a scalar.
        if matches!(l, Value::Tensor(_)) || matches!(r, Value::Tensor(_)) {
            return self.binary_tensor(op, l, r, span);
        }
        match op {
            Add => {
                if let Some(joined) = self.concat(&l, &r) {
                    return Ok(joined);
                }
                self.numeric(l, r, span, Add, |a, b| a + b, |a, b| a + b)
            }
            Sub => self.numeric(l, r, span, Sub, |a, b| a - b, |a, b| a - b),
            Mul => {
                // `LIF * 800` — a neuron type times a whole count is a
                // population (SPEC §12), not arithmetic.
                if let (Value::NeuronDef(def), Value::Int(n)) = (&l, &r) {
                    if *n < 1 {
                        return Err(RuntimeError::new(
                            span,
                            format!("a population needs at least one neuron — found {n}"),
                        ));
                    }
                    return Ok(Value::Population(Rc::new(RefCell::new(Population {
                        def: def.clone(),
                        count: *n as usize,
                        positions: None,
                    }))));
                }
                self.numeric(l, r, span, Mul, |a, b| a * b, |a, b| a * b)
            }
            Div => self.divide(l, r, span),
            Mod => self.numeric(l, r, span, Mod, |a, b| a % b, |a, b| a % b),
            Pow => self.power(l, r, span),
            Eq => Ok(Value::Bool(self.values_equal(&l, &r))),
            NotEq => Ok(Value::Bool(!self.values_equal(&l, &r))),
            Lt | LtEq | Gt | GtEq => self.compare(op, l, r, span),
            In => self.contains(l, r, span),
            And | Or | NullCoalesce | Pipe => unreachable!("handled lazily"),
        }
    }

    fn numeric(
        &self,
        l: Value,
        r: Value,
        span: Span,
        op: BinOp,
        int_op: fn(i64, i64) -> i64,
        float_op: fn(f64, f64) -> f64,
    ) -> Result<Value, RuntimeError> {
        match (&l, &r) {
            (Value::Int(a), Value::Int(b)) => Ok(Value::Int(int_op(*a, *b))),
            _ => {
                let (a, b) = (as_float(&l), as_float(&r));
                match (a, b) {
                    (Some(a), Some(b)) => Ok(Value::Float(float_op(a, b))),
                    _ => Err(self.type_err(op, &l, &r, span)),
                }
            }
        }
    }

    fn concat(&self, l: &Value, r: &Value) -> Option<Value> {
        match (l, r) {
            (Value::Text(a), Value::Text(b)) => Some(Value::Text(Rc::new(format!("{a}{b}")))),
            (Value::List(a), Value::List(b)) => {
                let mut out = a.borrow().clone();
                out.extend(b.borrow().iter().cloned());
                Some(Value::List(Rc::new(RefCell::new(out))))
            }
            _ => None,
        }
    }

    fn divide(&self, l: Value, r: Value, span: Span) -> Result<Value, RuntimeError> {
        match (&l, &r) {
            (_, Value::Int(0)) => Err(RuntimeError::new(
                span,
                "division by zero — the right side is 0",
            )),
            (_, Value::Float(f)) if *f == 0.0 => Err(RuntimeError::new(
                span,
                "division by zero — the right side is 0",
            )),
            (Value::Int(a), Value::Int(b)) => Ok(Value::Float(*a as f64 / *b as f64)),
            _ => {
                let (a, b) = (as_float(&l), as_float(&r));
                match (a, b) {
                    (Some(a), Some(b)) => Ok(Value::Float(a / b)),
                    _ => Err(self.type_err(BinOp::Div, &l, &r, span)),
                }
            }
        }
    }

    fn power(&self, l: Value, r: Value, span: Span) -> Result<Value, RuntimeError> {
        match (&l, &r) {
            (Value::Int(a), Value::Int(b)) if *b >= 0 && *b <= 63 => {
                a.checked_pow(*b as u32).map(Value::Int).ok_or_else(|| {
                    RuntimeError::new(span, format!("{a} ** {b} overflows a whole number"))
                })
            }
            _ => {
                let (a, b) = (as_float(&l), as_float(&r));
                match (a, b) {
                    (Some(a), Some(b)) => Ok(Value::Float(a.powf(b))),
                    _ => Err(self.type_err(BinOp::Pow, &l, &r, span)),
                }
            }
        }
    }

    fn compare(&self, op: BinOp, l: Value, r: Value, span: Span) -> Result<Value, RuntimeError> {
        let ord = match (&l, &r) {
            (Value::Int(a), Value::Int(b)) => a.cmp(b),
            (Value::Text(a), Value::Text(b)) => a.cmp(b),
            _ => {
                let (a, b) = (as_float(&l), as_float(&r));
                match (a, b) {
                    (Some(a), Some(b)) => a
                        .partial_cmp(&b)
                        .ok_or_else(|| RuntimeError::new(span, "cannot compare with NaN"))?,
                    _ => return Err(self.type_err(op, &l, &r, span)),
                }
            }
        };
        let result = match op {
            BinOp::Lt => ord.is_lt(),
            BinOp::LtEq => ord.is_le(),
            BinOp::Gt => ord.is_gt(),
            BinOp::GtEq => ord.is_ge(),
            _ => unreachable!(),
        };
        Ok(Value::Bool(result))
    }

    fn contains(&self, needle: Value, haystack: Value, span: Span) -> Result<Value, RuntimeError> {
        match (&needle, &haystack) {
            (_, Value::List(items)) => Ok(Value::Bool(
                items
                    .borrow()
                    .iter()
                    .any(|item| self.values_equal(&needle, item)),
            )),
            (Value::Text(part), Value::Text(text)) => Ok(Value::Bool(text.contains(part.as_str()))),
            (Value::Text(key), Value::Object(entries)) => Ok(Value::Bool(
                entries.borrow().iter().any(|(k, _)| k == key.as_str()),
            )),
            (needle, haystack) => Err(RuntimeError::new(
                span,
                format!(
                    "cannot look for {} in {}",
                    needle.type_name(),
                    haystack.type_name()
                ),
            )),
        }
    }

    fn values_equal(&self, a: &Value, b: &Value) -> bool {
        match (a, b) {
            (Value::None, Value::None) => true,
            (Value::Bool(x), Value::Bool(y)) => x == y,
            (Value::Int(x), Value::Int(y)) => x == y,
            (Value::Float(x), Value::Float(y)) => x == y,
            (Value::Int(x), Value::Float(y)) | (Value::Float(y), Value::Int(x)) => *x as f64 == *y,
            (Value::Text(x), Value::Text(y)) => x == y,
            (Value::List(x), Value::List(y)) => {
                let (x, y) = (x.borrow(), y.borrow());
                x.len() == y.len() && x.iter().zip(y.iter()).all(|(a, b)| self.values_equal(a, b))
            }
            _ => false,
        }
    }

    fn type_err(&self, op: BinOp, l: &Value, r: &Value, span: Span) -> RuntimeError {
        RuntimeError::new(
            span,
            format!(
                "cannot use `{}` on {} and {}",
                op_str(op),
                l.type_name(),
                r.type_name()
            ),
        )
    }

    // ---- calls ----

    fn call(
        &mut self,
        callee: &Expr,
        args: &[Arg],
        block: Option<&Block>,
        env: &Env,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        // Builtin methods first: `list.push(x)`, `text.upper()`, …
        if let ExprKind::Member { object, name } = &callee.kind {
            let target = self.expr(object, env)?;
            if let Some(result) = self.try_method(&target, &name.name, args, env, span)? {
                return Ok(result);
            }
            // Otherwise the member itself must be a function.
            let function = self.member(&target, name, callee.span)?;
            let mut evaluated = Vec::new();
            for arg in args {
                let value = self.expr(&arg.value, env)?;
                evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
            }
            return self.invoke(&function, evaluated, block, span);
        }
        // Constructors and axis-carrying operations read names from the syntax
        // itself (`[batch, dim]`, `over: hidden`) — they hook in before evaluation.
        // A user binding of the same name shadows the builtin — progressive
        // power means the library is plain Galva, never magic the user cannot
        // replace. The standard library's own `weights` is exactly this case.
        if let ExprKind::Ident(name) = &callee.kind
            && lookup(env, name)
                .is_none_or(|v| matches!(v, Value::Builtin(n) if n == name.as_str()))
            && matches!(
                name.as_str(),
                "zeros"
                    | "ones"
                    | "full"
                    | "randn"
                    | "weights"
                    | "tensor"
                    | "dot"
                    | "sum"
                    | "mean"
                    | "softmax"
                    | "gather"
                    | "concat"
                    | "argmax"
                    | "iota"
                    | "causalMask"
                    | "conv1d"
                    | "conv2d"
            )
        {
            let mut evaluated = Vec::new();
            for (index, arg) in args.iter().enumerate() {
                // Axis positions are never evaluated (SPEC §6.1): `over:` always,
                // shape lists of constructors, `axes:` of tensor().
                let is_shape_position = matches!(
                    name.as_str(),
                    "zeros" | "ones" | "full" | "randn" | "weights" | "iota"
                ) && index == 0
                    && arg.name.is_none()
                    && matches!(arg.value.kind, ExprKind::List(_));
                let is_axis_position =
                    arg.name.as_ref().is_some_and(|n| {
                        n.name == "over" || n.name == "axes" || n.name == "padding"
                    }) || is_shape_position;
                if is_axis_position {
                    evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), Value::None));
                    continue;
                }
                let value = self.expr(&arg.value, env)?;
                evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
            }
            if let Some(result) = self.tensor_builtin(name, &evaluated, args, env, span)? {
                return Ok(result);
            }
        }
        let function = self.expr(callee, env)?;
        let mut evaluated = Vec::new();
        for arg in args {
            // `over:` is always an axis position (SPEC §6.1) — never evaluated.
            if arg
                .name
                .as_ref()
                .is_some_and(|n| n.name == "over" || n.name == "padding")
            {
                evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), Value::None));
                continue;
            }
            let value = self.expr(&arg.value, env)?;
            evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
        }
        let result = self.invoke(&function, evaluated, block, span)?;
        // `network(name: population, …)` introduces its population names in
        // the calling scope (SPEC §12) — one declarative statement, exactly as
        // `neuron LIF` introduces `LIF`.
        if matches!(&function, Value::Builtin(n) if *n == "network")
            && let Value::Network(net) = &result
        {
            for (pname, pop) in &net.borrow().populations {
                declare(env, pname, Value::Population(pop.clone()));
            }
        }
        Ok(result)
    }

    /// `train(model, data, epochs:, optimizer:, loss:)` — ADR 0012: the manual
    /// loop written once, in the open.
    fn train_builtin(
        &mut self,
        args: &[(Option<String>, Value)],
        span: Span,
    ) -> Result<Value, RuntimeError> {
        {
            // Explain mode (ADR 0018 §6): no training — construction has
            // already been recorded, and the data loading that shapes it
            // ran as ordinary program code before this call.
            if self.explain_mode {
                return Ok(Value::None);
            }
            // train(model, data, epochs:, optimizer:, loss:) — ADR 0012.
            // The manual loop written once: slice a batch, forward, backward,
            // the optimizer returns fresh detached leaves, members rebind.
            let Some((_, Value::LayerInstance(model))) = args.first() else {
                return Err(RuntimeError::new(
                    span,
                    "`train` needs the model first — `train(model, data, epochs: …, optimizer: …, loss: …)`",
                ));
            };
            let Some((_, Value::Object(data))) = args.get(1) else {
                return Err(RuntimeError::new(
                    span,
                    "`train` needs data second — an object with `input` and `target` tensors sharing a leading `batch` axis",
                ));
            };
            let field = |obj: &std::rc::Rc<std::cell::RefCell<Vec<(String, Value)>>>, key: &str| {
                obj.borrow()
                    .iter()
                    .find(|(k, _)| k == key)
                    .map(|(_, v)| v.clone())
            };
            let (Some(Value::Tensor(input)), Some(Value::Tensor(target))) =
                (field(data, "input"), field(data, "target"))
            else {
                return Err(RuntimeError::new(
                    span,
                    "data needs `input` and `target` tensors — like what `batched` prepares",
                ));
            };
            let loss_fn = args
                .iter()
                .find(|(n, _)| n.as_deref() == Some("loss"))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| {
                    RuntimeError::new(
                        span,
                        "`train` needs `loss:` — a function of (prediction, target)",
                    )
                })?;
            let optimizer = args
                .iter()
                .find(|(n, _)| n.as_deref() == Some("optimizer"))
                .map(|(_, v)| v.clone())
                .ok_or_else(|| {
                    RuntimeError::new(span, "`train` needs `optimizer:` — like `AdamW(lr: 3e-4)`")
                })?;
            let epochs = match args.iter().find(|(n, _)| n.as_deref() == Some("epochs")) {
                Some((_, Value::Int(i))) if *i > 0 => *i as usize,
                None => 1,
                _ => {
                    return Err(RuntimeError::new(span, "`epochs:` is a positive count"));
                }
            };

            // Trainable parameters: tensor members of the model instance in
            // declaration order, recursing into member layers (ADR 0012).
            fn collect_params(instance: &Rc<LayerInstance>, out: &mut Vec<(Env, String)>) {
                for stmt in &instance.def.members {
                    if let StmtKind::Assign { targets, .. } = &stmt.kind
                        && let Some(first) = targets.first()
                        && let ExprKind::Ident(member) = &first.kind
                        && let Some(value) = lookup(&instance.env, member)
                    {
                        match value {
                            Value::Tensor(_) => out.push((instance.env.clone(), member.clone())),
                            Value::LayerInstance(inner) => collect_params(&inner, out),
                            _ => {}
                        }
                    }
                }
            }
            let mut param_sites: Vec<(Env, String)> = Vec::new();
            collect_params(model, &mut param_sites);
            if param_sites.is_empty() {
                return Err(RuntimeError::new(
                    span,
                    "the model has no tensor members to train — parameters are tensor members of the layer",
                ));
            }

            let Some(lead) = input.axes.first() else {
                return Err(RuntimeError::new(span, "the input has no batch axis"));
            };
            if target.axes.first().map(|a| a.size) != Some(lead.size) {
                return Err(RuntimeError::new(
                    span,
                    "input and target must share their leading batch axis — sizes disagree",
                ));
            }
            let batches = lead.size;
            let lead_name = lead.name.clone();

            for _epoch in 0..epochs {
                for b in 0..batches {
                    let in_slice = galva_tensor::ops::narrow(&input, &lead_name, b, 1)
                        .map_err(|e| RuntimeError::new(span, e.0))?;
                    let tgt_slice = galva_tensor::ops::narrow(&target, &lead_name, b, 1)
                        .map_err(|e| RuntimeError::new(span, e.0))?;
                    let prediction = self.invoke(
                        &Value::LayerInstance(model.clone()),
                        vec![(None, Value::Tensor(in_slice))],
                        None,
                        span,
                    )?;
                    // The loss is often a tensor builtin (`crossEntropy`) —
                    // dispatch it through the tensor machinery, as a direct
                    // call in user code would.
                    let loss_value = if let Value::Builtin(bname) = &loss_fn {
                        let vals = vec![
                            (None, prediction.clone()),
                            (None, Value::Tensor(tgt_slice.clone())),
                        ];
                        match self.tensor_builtin(bname, &vals, &[], &new_env(None), span)? {
                            Some(v) => v,
                            None => self.invoke(
                                &loss_fn,
                                vec![(None, prediction), (None, Value::Tensor(tgt_slice))],
                                None,
                                span,
                            )?,
                        }
                    } else {
                        self.invoke(
                            &loss_fn,
                            vec![(None, prediction), (None, Value::Tensor(tgt_slice))],
                            None,
                            span,
                        )?
                    };
                    let Value::Tensor(loss_tensor) = loss_value else {
                        return Err(RuntimeError::new(
                            span,
                            "the loss function must return a tensor — scalar-shaped for `backward`",
                        ));
                    };
                    tensor_backward(&loss_tensor).map_err(|e| RuntimeError::new(span, e.0))?;

                    let params: Vec<Value> = param_sites
                        .iter()
                        .filter_map(|(env, name)| lookup(env, name))
                        .collect();
                    let Some(step_fn) = (match &optimizer {
                        Value::Object(obj) => field(obj, "step"),
                        _ => None,
                    }) else {
                        return Err(RuntimeError::new(
                            span,
                            "the optimizer needs a `step` — build it with `AdamW(lr: …)` from galva.optim",
                        ));
                    };
                    let updated = self.invoke(
                        &step_fn,
                        vec![(None, Value::List(Rc::new(std::cell::RefCell::new(params))))],
                        None,
                        span,
                    )?;
                    let Value::List(new_params) = updated else {
                        return Err(RuntimeError::new(
                            span,
                            "the optimizer's `step` must return the new parameters as a list",
                        ));
                    };
                    let borrowed = new_params.borrow();
                    if borrowed.len() != param_sites.len() {
                        return Err(RuntimeError::new(
                            span,
                            format!(
                                "the optimizer returned {} parameters for {} trainable members",
                                borrowed.len(),
                                param_sites.len()
                            ),
                        ));
                    }
                    for ((env, name), value) in param_sites.iter().zip(borrowed.iter()) {
                        assign(env, name, value.clone());
                    }
                    drop(borrowed);
                }
            }
            Ok(Value::LayerInstance(model.clone()))
        }
    }

    /// Call `function` with already-evaluated arguments.
    fn invoke(
        &mut self,
        function: &Value,
        args: Vec<(Option<String>, Value)>,
        block: Option<&Block>,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        match function {
            Value::Builtin(name) => self.builtin(name, args, span),
            Value::Function(closure) => {
                if block.is_some() {
                    return Err(RuntimeError::new(
                        span,
                        "trailing blocks belong to reducers like `sum`, which arrive with tensors",
                    ));
                }
                self.call_closure(closure.clone(), args, span)
            }
            Value::LayerDef(def) => self.instantiate_layer(def.clone(), args, span),
            Value::NeuronDef(def) => {
                // `LIF(tau: 10ms)` is not an instantiation — neurons exist only
                // inside populations. It is the type with parameters rebound:
                // every argument must name a declared parameter.
                let mut overrides = def.overrides.clone();
                for (name, value) in args {
                    let Some(name) = name else {
                        return Err(RuntimeError::new(
                            span,
                            format!(
                                "`{}` takes parameters by name — write `{}`",
                                def.name,
                                def.params
                                    .first()
                                    .map(|p| format!("{}: …", p.name.name))
                                    .unwrap_or_else(|| "…".to_string())
                            ),
                        ));
                    };
                    if !def.params.iter().any(|p| p.name.name == name) {
                        return Err(RuntimeError::new(
                            span,
                            format!("`{}` has no parameter `{name}`", def.name),
                        ));
                    }
                    overrides.retain(|(n, _)| *n != name);
                    overrides.push((name, value));
                }
                Ok(Value::NeuronDef(Rc::new(NeuronDef {
                    name: def.name.clone(),
                    params: def.params.clone(),
                    overrides,
                    members: def.members.clone(),
                    dynamics: def.dynamics.clone(),
                    events: def.events.clone(),
                    env: def.env.clone(),
                })))
            }
            Value::LayerInstance(instance) => self.run_layer_instance(instance.clone(), args, span),
            Value::Chain(blocks) => {
                if args.len() != 1 || args[0].0.is_some() {
                    return Err(RuntimeError::new(
                        span,
                        "a chain takes exactly one input — the value flowing through",
                    ));
                }
                let mut x = args.into_iter().next().expect("one argument").1;
                for block in blocks {
                    for line in block {
                        x = self.invoke(line, vec![(None, x)], None, span)?;
                    }
                }
                Ok(x)
            }
            other => Err(RuntimeError::new(
                span,
                format!("cannot call {} — only functions", other.type_name()),
            )),
        }
    }

    /// Calling a layer constructor builds an instance: parameters bind in a
    /// fresh construction environment, then member declarations evaluate in
    /// order — each one visible to the next, exactly like the spec's reading
    /// of the body top to bottom.
    fn instantiate_layer(
        &mut self,
        def: Rc<LayerDef>,
        args: Vec<(Option<String>, Value)>,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        let scope = new_env(Some(def.env.clone()));
        self.bind_params(&def.params, args, &scope, span)?;
        let saved_building = self.building_layer_members;
        self.building_layer_members = true;
        for stmt in &def.members {
            let StmtKind::Assign { targets, op, value } = &stmt.kind else {
                return Err(RuntimeError::new(
                    stmt.span,
                    "layer bodies declare members with `name = …` — other statements are not supported yet",
                ));
            };
            if *op != galva_syntax::ast::AssignOp::Assign || targets.len() != 1 {
                return Err(RuntimeError::new(
                    stmt.span,
                    "layer members are plain declarations — `name = value`",
                ));
            }
            let ExprKind::Ident(member) = &targets[0].kind else {
                return Err(RuntimeError::new(
                    stmt.span,
                    "layer members are plain names — `name = value`",
                ));
            };
            let v = self.expr(value, &scope)?;
            declare(&scope, member, v);
        }
        self.building_layer_members = saved_building;
        let instance = Rc::new(LayerInstance { def, env: scope });
        if self.explain_mode {
            self.explain_instances.push(instance.clone());
        }
        Ok(Value::LayerInstance(instance))
    }

    /// Calling an instance runs its `run` block: parameters and members are
    /// in scope by name — there is no `this`.
    fn run_layer_instance(
        &mut self,
        instance: Rc<LayerInstance>,
        args: Vec<(Option<String>, Value)>,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        let Some((params, body)) = &instance.def.run else {
            return Err(RuntimeError::new(
                span,
                format!(
                    "layer `{}` has no `run` block — it cannot be called",
                    instance.def.name
                ),
            ));
        };
        let scope = new_env(Some(instance.env.clone()));
        self.bind_params(params, args, &scope, span)?;
        // Watch carries the layer being run (ADR 0018): a non-finite report
        // names it, in plain words, next to the step and the operation.
        galva_tensor::watch::enter_layer(std::rc::Rc::from(instance.def.name.as_str()));
        let outcome = self.block(body, &scope);
        galva_tensor::watch::exit_layer();
        match outcome? {
            Flow::Return(v) | Flow::Normal(v) => Ok(v),
            Flow::Break | Flow::Continue => Err(RuntimeError::new(
                span,
                "break/continue cannot escape a run block",
            )),
        }
    }

    /// The oracle's argument binding, shared by functions, layer constructors
    /// and run blocks: positional arguments fill in order, named ones fill by
    /// parameter name, defaults evaluate in the callee's scope.
    fn bind_params(
        &mut self,
        params: &[Param],
        evaluated: Vec<(Option<String>, Value)>,
        scope: &Env,
        span: Span,
    ) -> Result<(), RuntimeError> {
        let mut position = 0;
        let mut filled: Vec<bool> = vec![false; params.len()];
        for (name, value) in &evaluated {
            match name {
                None => {
                    if position >= params.len() {
                        return Err(RuntimeError::new(
                            span,
                            format!("too many arguments — this takes {}", params.len()),
                        ));
                    }
                    declare(scope, &params[position].name.name, value.clone());
                    filled[position] = true;
                    position += 1;
                }
                Some(name) => {
                    let Some(index) = params.iter().position(|p| &p.name.name == name) else {
                        return Err(RuntimeError::new(
                            span,
                            format!("there is no parameter `{name}`"),
                        ));
                    };
                    if filled[index] {
                        return Err(RuntimeError::new(span, format!("`{name}` was given twice")));
                    }
                    declare(scope, name, value.clone());
                    filled[index] = true;
                }
            }
        }
        for (i, param) in params.iter().enumerate() {
            if filled[i] {
                continue;
            }
            if let Some(default) = &param.default {
                let value = self.expr(default, scope)?;
                declare(scope, &param.name.name, value);
            } else {
                return Err(RuntimeError::new(
                    span,
                    format!("missing argument `{}`", param.name.name),
                ));
            }
        }
        Ok(())
    }

    fn call_closure(
        &mut self,
        closure: Rc<Closure>,
        evaluated: Vec<(Option<String>, Value)>,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        let scope = new_env(Some(closure.env.clone()));
        // Positional args fill in order; named args fill by parameter name.
        let mut position = 0;
        let mut filled: Vec<bool> = vec![false; closure.params.len()];
        for (name, value) in &evaluated {
            match name {
                None => {
                    if position >= closure.params.len() {
                        return Err(RuntimeError::new(
                            span,
                            format!(
                                "too many arguments — this function takes {}",
                                closure.params.len()
                            ),
                        ));
                    }
                    declare(&scope, &closure.params[position].name.name, value.clone());
                    filled[position] = true;
                    position += 1;
                }
                Some(name) => {
                    let Some(index) = closure.params.iter().position(|p| &p.name.name == name)
                    else {
                        return Err(RuntimeError::new(
                            span,
                            format!("this function has no parameter `{name}`"),
                        ));
                    };
                    if filled[index] {
                        return Err(RuntimeError::new(span, format!("`{name}` was given twice")));
                    }
                    declare(&scope, name, value.clone());
                    filled[index] = true;
                }
            }
        }
        // Defaults for the rest.
        for (i, param) in closure.params.iter().enumerate() {
            if filled[i] {
                continue;
            }
            if let Some(default) = &param.default {
                let value = self.expr(default, &scope)?;
                declare(&scope, &param.name.name, value);
            } else {
                return Err(RuntimeError::new(
                    span,
                    format!("missing argument `{}`", param.name.name),
                ));
            }
        }
        match &closure.body {
            ClosureBody::Expr(e) => self.expr(e, &scope),
            ClosureBody::Block(block) => match self.block(block, &scope)? {
                Flow::Return(v) => Ok(v),
                Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Err(RuntimeError::new(
                    span,
                    "break/continue cannot escape a function",
                )),
            },
        }
    }

    /// `network(name: population, …)` — the simulatable whole (SPEC §12).
    /// Every argument names a population; connections are added with
    /// `connect` when synapses land.
    fn network_builtin(
        &mut self,
        args: &[(Option<String>, Value)],
        span: Span,
    ) -> Result<Value, RuntimeError> {
        let mut populations = Vec::new();
        for (name, value) in args {
            let Some(name) = name else {
                return Err(RuntimeError::new(
                    span,
                    "`network` takes named populations — `network(excitatory: LIF * 800)`",
                ));
            };
            let Value::Population(pop) = value else {
                return Err(RuntimeError::new(
                    span,
                    format!(
                        "`network` takes populations, found {} for `{name}` — write `LIF * n`",
                        value.type_name()
                    ),
                ));
            };
            populations.push((name.clone(), pop.clone()));
        }
        if populations.is_empty() {
            return Err(RuntimeError::new(
                span,
                "a network needs at least one population",
            ));
        }
        Ok(Value::Network(Rc::new(RefCell::new(Network {
            populations,
            connections: Vec::new(),
            connect_count: 0,
        }))))
    }

    /// `brain.connect(source, target, chance:, weight:, delay:, seed:)` —
    /// wires synapses between two populations the network holds (SPEC §12).
    /// The draw is seeded and deterministic: same seed, same network.
    /// `chance`, `weight` and `delay` are evaluated per candidate pair with
    /// `dist` — the distance between the two neurons — in scope, so nearby
    /// neurons can connect densely and distant ones sparsely.
    fn connect_network(
        &mut self,
        net: &Rc<RefCell<Network>>,
        args: &[Arg],
        env: &Env,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        let mut positional = args.iter().filter(|a| a.name.is_none());
        let population_index = |value: &Value, which: &str| -> Result<usize, RuntimeError> {
            let Value::Population(pop) = value else {
                return Err(RuntimeError::new(
                    span,
                    format!(
                        "connect's {which} must be a population, found {} — write `brain.connect(excitatory, inhibitory, …)`",
                        value.type_name()
                    ),
                ));
            };
            net.borrow()
                .populations
                .iter()
                .position(|(_, p)| Rc::ptr_eq(p, pop))
                .ok_or_else(|| {
                    RuntimeError::new(
                        span,
                        "connect's populations must belong to this network — this one is foreign",
                    )
                })
        };
        let Some(src_arg) = positional.next() else {
            return Err(RuntimeError::new(
                span,
                "connect takes a source and a target population",
            ));
        };
        let Some(tgt_arg) = positional.next() else {
            return Err(RuntimeError::new(
                span,
                "connect takes a source and a target population",
            ));
        };
        let source = population_index(&self.expr(&src_arg.value, env)?, "source")?;
        let target = population_index(&self.expr(&tgt_arg.value, env)?, "target")?;
        let named = |key: &str| {
            args.iter()
                .find(|a| a.name.as_ref().is_some_and(|n| n.name == key))
        };
        let learning = match named("learning") {
            Some(arg) => {
                let v = self.expr(&arg.value, env)?;
                let Value::Object(entries) = &v else {
                    return Err(RuntimeError::new(
                        arg.value.span,
                        "`learning:` takes a plasticity rule — `learning: stdp()`",
                    ));
                };
                let borrowed = entries.borrow();
                let get = |key: &str| {
                    borrowed
                        .iter()
                        .find(|(k, _)| k == key)
                        .and_then(|(_, v)| as_float(v))
                };
                let is_stdp = borrowed.iter().any(|(k, v)| {
                    k == "kind" && matches!(v, Value::Text(t) if t.as_str() == "stdp")
                });
                if !is_stdp {
                    return Err(RuntimeError::new(
                        arg.value.span,
                        "`learning:` takes a plasticity rule — `learning: stdp()`",
                    ));
                }
                Some(StdpRule {
                    tau_plus: get("tau_plus").unwrap_or(0.02),
                    tau_minus: get("tau_minus").unwrap_or(0.02),
                    a_plus: get("a_plus").unwrap_or(0.01),
                    a_minus: get("a_minus").unwrap_or(0.0105),
                    max: get("max").unwrap_or(2.0),
                })
            }
            None => None,
        };
        let weight_expr = named("weight").ok_or_else(|| {
            RuntimeError::new(span, "connect needs `weight:` — what a spike contributes")
        })?;
        let chance_expr = named("chance");
        let delay_expr = named("delay");
        let seed = match named("seed") {
            Some(arg) => {
                let v = self.expr(&arg.value, env)?;
                as_float(&v).unwrap_or(1.0) as u64
            }
            None => 1,
        };
        // Does any expression mention `dist`? If none does, positions are
        // irrelevant and every expression evaluates once — the flat fast path.
        let uses_dist = |expr: &Expr| {
            fn scan(expr: &Expr) -> bool {
                match &expr.kind {
                    ExprKind::Ident(name) => name == "dist",
                    ExprKind::Binary { left, right, .. } => scan(left) || scan(right),
                    ExprKind::Unary { operand, .. } => scan(operand),
                    ExprKind::Call { callee, args, .. } => {
                        scan(callee) || args.iter().any(|a| scan(&a.value))
                    }
                    ExprKind::Member { object, .. } => scan(object),
                    ExprKind::Index { object, indices } => scan(object) || indices.iter().any(scan),
                    ExprKind::At { object, spec } => scan(object) || scan(spec),
                    _ => false,
                }
            }
            scan(expr)
        };
        let any_dist = uses_dist(&weight_expr.value)
            || chance_expr.is_some_and(|a| uses_dist(&a.value))
            || delay_expr.is_some_and(|a| uses_dist(&a.value));
        let (src_count, tgt_count, src_positions, tgt_positions) = {
            let borrowed = net.borrow();
            (
                borrowed.populations[source].1.borrow().count,
                borrowed.populations[target].1.borrow().count,
                borrowed.populations[source].1.borrow().positions.clone(),
                borrowed.populations[target].1.borrow().positions.clone(),
            )
        };
        if any_dist && (src_positions.is_none() || tgt_positions.is_none()) {
            return Err(RuntimeError::new(
                span,
                "`dist` needs both populations positioned — write `LIF * n at grid(…)` when you build the network",
            ));
        }
        // One evaluation scope, reused per pair: expressions cannot mutate it,
        // so only `dist` is rewritten between evaluations.
        let eval_scope = new_env(Some(env.clone()));
        declare(&eval_scope, "dist", Value::Float(0.0));
        let evaluate =
            |expr: &Expr, dist: f64, interpreter: &mut Self| -> Result<f64, RuntimeError> {
                assign(&eval_scope, "dist", Value::Float(dist));
                let v = interpreter.expr(expr, &eval_scope)?;
                as_float(&v).ok_or_else(|| {
                    RuntimeError::new(
                        expr.span,
                        format!(
                            "connect's expressions must evaluate to numbers, found {}",
                            v.type_name()
                        ),
                    )
                })
            };
        let mixed_seed = seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(net.borrow().connect_count);
        let mut rng = galva_tensor::SmallRng::new(mixed_seed);
        let mut synapses = Vec::new();
        for src_neuron in 0..src_count {
            for tgt_neuron in 0..tgt_count {
                let dist = match (&src_positions, &tgt_positions) {
                    (Some(sp), Some(tp)) => {
                        let (x1, y1) = sp[src_neuron];
                        let (x2, y2) = tp[tgt_neuron];
                        ((x1 - x2).powi(2) + (y1 - y2).powi(2)).sqrt()
                    }
                    _ => 0.0,
                };
                let chance = match chance_expr {
                    Some(arg) => evaluate(&arg.value, dist, self)?,
                    None => 1.0,
                };
                if (rng.uniform() as f64) < chance {
                    let weight = evaluate(&weight_expr.value, dist, self)?;
                    let delay = match delay_expr {
                        Some(arg) => evaluate(&arg.value, dist, self)?,
                        None => 0.0,
                    };
                    synapses.push(Synapse {
                        src_neuron,
                        tgt_neuron,
                        weight,
                        w0: weight,
                        delay,
                    });
                }
            }
        }
        {
            let mut borrowed = net.borrow_mut();
            borrowed.connections.push(Connection {
                source,
                target,
                synapses,
                learning,
            });
            borrowed.connect_count += 1;
        }
        Ok(Value::None)
    }

    /// `brain.simulate(duration, step:, input:, record:)` — the fixed-step
    /// clock of ADR 0022: input summed, dynamics, events, recording, in this
    /// order, every step, for every neuron of every population.
    fn simulate_network(
        &mut self,
        net: &Rc<RefCell<Network>>,
        args: &[(Option<String>, Value)],
        span: Span,
    ) -> Result<Value, RuntimeError> {
        // Positional duration first, then the named controls.
        let mut positional = args.iter().filter(|(n, _)| n.is_none());
        let Some((_, duration_value)) = positional.next() else {
            return Err(RuntimeError::new(
                span,
                "`simulate` takes a duration — `brain.simulate(1s, step: 0.1ms, …)`",
            ));
        };
        let Some(duration) = as_float(duration_value) else {
            return Err(RuntimeError::new(
                span,
                format!(
                    "the simulation duration must be a number, found {}",
                    duration_value.type_name()
                ),
            ));
        };
        let named = |key: &str| {
            args.iter()
                .find(|(n, _)| n.as_deref() == Some(key))
                .map(|(_, v)| v.clone())
        };
        let step = named("step").and_then(|v| as_float(&v)).ok_or_else(|| {
            RuntimeError::new(span, "`simulate` needs `step:` — a timestep like `0.1ms`")
        })?;
        if step <= 0.0 || duration <= 0.0 {
            return Err(RuntimeError::new(
                span,
                "the duration and the timestep must be positive",
            ));
        }
        // Injected drive per population, in whatever quantity the model expects.
        let mut injection: Vec<(String, f64)> = Vec::new();
        if let Some(Value::Object(entries)) = named("input") {
            for (pop, value) in entries.borrow().iter() {
                let Some(v) = as_float(value) else {
                    return Err(RuntimeError::new(
                        span,
                        format!(
                            "the input for `{pop}` must be a number, found {}",
                            value.type_name()
                        ),
                    ));
                };
                injection.push((pop.clone(), v));
            }
        }
        // Recorders are builtin values of the language — a recorder is part
        // of the simulation runtime, there is no library logic to reimplement.
        let mut record_spikes = false;
        if let Some(Value::List(entries)) = named("record") {
            for entry in entries.borrow().iter() {
                let is_spikes = matches!(entry, Value::Builtin(n) if *n == "spikes");
                if is_spikes {
                    record_spikes = true;
                }
            }
        }

        // Instantiation: one environment per neuron — parameters bound with
        // the type's overrides, state members evaluated in order. This is the
        // same construction discipline as layers, once per neuron.
        struct NeuronState {
            env: Env,
            refractory_until: Rc<RefCell<f64>>,
        }
        let mut populations: Vec<(String, Rc<NeuronDef>, Vec<NeuronState>)> = Vec::new();
        for (pname, pop) in &net.borrow().populations {
            let (def, count) = {
                let borrowed = pop.borrow();
                (borrowed.def.clone(), borrowed.count)
            };
            let mut neurons = Vec::new();
            for _ in 0..count {
                let scope = new_env(Some(def.env.clone()));
                let overrides: Vec<(Option<String>, Value)> = def
                    .overrides
                    .iter()
                    .map(|(n, v)| (Some(n.clone()), v.clone()))
                    .collect();
                self.bind_params(&def.params, overrides, &scope, span)?;
                for stmt in &def.members {
                    let StmtKind::Assign { targets, op, value } = &stmt.kind else {
                        return Err(RuntimeError::new(
                            stmt.span,
                            "neuron bodies declare state with `name = …` — other statements belong in `each step` or `when`",
                        ));
                    };
                    if *op != galva_syntax::ast::AssignOp::Assign || targets.len() != 1 {
                        return Err(RuntimeError::new(
                            stmt.span,
                            "neuron state members are plain declarations — `name = value`",
                        ));
                    }
                    let ExprKind::Ident(member) = &targets[0].kind else {
                        return Err(RuntimeError::new(
                            stmt.span,
                            "neuron state members are plain names — `name = value`",
                        ));
                    };
                    let v = self.expr(value, &scope)?;
                    declare(&scope, member, v);
                }
                neurons.push(NeuronState {
                    env: scope,
                    refractory_until: Rc::new(RefCell::new(0.0)),
                });
            }
            populations.push((pname.clone(), def, neurons));
        }

        // The clock. ADR 0022's ordering per step: input, dynamics, events,
        // recording — a spike never affects its own step.
        let steps = (duration / step).round() as u64;
        let spikes: Rc<RefCell<Vec<(f64, String, usize)>>> = Rc::new(RefCell::new(Vec::new()));
        // Adjacency, built once: `[population][neuron]` → outgoing synapses.
        let adjacency: Rc<Adjacency> = {
            let mut built: Adjacency = populations
                .iter()
                .map(|(_, _, neurons)| (0..neurons.len()).map(|_| Vec::new()).collect())
                .collect();
            let borrowed = net.borrow();
            for (ci, conn) in borrowed.connections.iter().enumerate() {
                for (si, syn) in conn.synapses.iter().enumerate() {
                    built[conn.source][syn.src_neuron].push((
                        conn.target,
                        syn.tgt_neuron,
                        syn.delay,
                        ci,
                        si,
                    ));
                }
            }
            Rc::new(built)
        };
        let deliveries: Rc<RefCell<Deliveries>> =
            Rc::new(RefCell::new((0..=steps).map(|_| Vec::new()).collect()));
        // Spike memory for plasticity — empty at the clock's start, like the
        // neurons' voltages: a simulation is a fresh physical system wired
        // with whatever the synapses have learned so far.
        let last_spikes: Rc<RefCell<Vec<Vec<Option<f64>>>>> = Rc::new(RefCell::new(
            populations
                .iter()
                .map(|(_, _, neurons)| vec![None; neurons.len()])
                .collect(),
        ));
        for i in 0..steps {
            let t = i as f64 * step;
            // Input first: the injection plus whatever the axons deliver at
            // this step — summed per neuron before any dynamics run.
            let mut inputs: Vec<Vec<f64>> = populations
                .iter()
                .map(|(pname, _, neurons)| {
                    let drive = injection
                        .iter()
                        .find(|(n, _)| n == pname)
                        .map(|(_, v)| *v)
                        .unwrap_or(0.0);
                    vec![drive; neurons.len()]
                })
                .collect();
            for &(tp, tn, w) in &deliveries.borrow()[i as usize] {
                inputs[tp][tn] += w;
            }
            for (pop_index, (pname, def, neurons)) in populations.iter().enumerate() {
                for (index, neuron) in neurons.iter().enumerate() {
                    let in_refractory = t < *neuron.refractory_until.borrow();
                    let scope = new_env(Some(neuron.env.clone()));
                    declare(&scope, "input", Value::Float(inputs[pop_index][index]));
                    if !in_refractory {
                        for (var, body) in &def.dynamics {
                            declare(&scope, &var.name, Value::Float(step));
                            self.block(body, &scope)?;
                        }
                    }
                    for (cond, body) in &def.events {
                        let verdict = self.expr(cond, &scope)?;
                        let fires = match verdict {
                            Value::Bool(b) => b,
                            other => {
                                return Err(RuntimeError::new(
                                    span,
                                    format!(
                                        "a `when` condition must be true or false, found {}",
                                        other.type_name()
                                    ),
                                ));
                            }
                        };
                        if fires {
                            self.sim = Some(SimContext {
                                time: t,
                                step_index: i,
                                step,
                                pop_index,
                                population: pname.clone(),
                                index,
                                spikes: spikes.clone(),
                                refractory_until: neuron.refractory_until.clone(),
                                adjacency: adjacency.clone(),
                                deliveries: deliveries.clone(),
                                net: net.clone(),
                                last_spikes: last_spikes.clone(),
                            });
                            let outcome = self.block(body, &scope);
                            self.sim = None;
                            outcome?;
                        }
                    }
                }
            }
        }

        // The recordings, in plain Galva values.
        let mut rec: Vec<(String, Value)> = Vec::new();
        if record_spikes {
            let entries: Vec<Value> = spikes
                .borrow()
                .iter()
                .map(|(time, pop, index)| {
                    Value::Object(Rc::new(RefCell::new(vec![
                        ("time".to_string(), Value::Float(*time)),
                        ("population".to_string(), Value::Text(Rc::new(pop.clone()))),
                        ("index".to_string(), Value::Int(*index as i64)),
                    ])))
                })
                .collect();
            rec.push((
                "spikes".to_string(),
                Value::List(Rc::new(RefCell::new(entries))),
            ));
        }
        Ok(Value::Object(Rc::new(RefCell::new(rec))))
    }

    // ---- builtins ----

    fn builtin(
        &mut self,
        name: &str,
        args: Vec<(Option<String>, Value)>,
        span: Span,
    ) -> Result<Value, RuntimeError> {
        if name == "train" {
            return self.train_builtin(&args, span);
        }
        if name == "network" {
            return self.network_builtin(&args, span);
        }
        if name == "stdp" {
            // `stdp(tau_plus:, tau_minus:, a_plus:, a_minus:, max:)` — the
            // plasticity rule of SPEC §12.4, all parameters optional with the
            // literature's defaults. The object carries the unevaluated
            // quantities; connect reads them.
            let get = |key: &str, default: f64| -> Result<f64, RuntimeError> {
                match args.iter().find(|(n, _)| n.as_deref() == Some(key)) {
                    Some((_, v)) => as_float(v).ok_or_else(|| {
                        RuntimeError::new(span, format!("stdp's `{key}` is a number"))
                    }),
                    None => Ok(default),
                }
            };
            return Ok(Value::Object(Rc::new(RefCell::new(vec![
                ("kind".to_string(), Value::Text(Rc::new("stdp".to_string()))),
                ("tau_plus".to_string(), Value::Float(get("tau_plus", 0.02)?)),
                (
                    "tau_minus".to_string(),
                    Value::Float(get("tau_minus", 0.02)?),
                ),
                ("a_plus".to_string(), Value::Float(get("a_plus", 0.01)?)),
                ("a_minus".to_string(), Value::Float(get("a_minus", 0.0105)?)),
                ("max".to_string(), Value::Float(get("max", 2.0)?)),
            ]))));
        }
        if name == "grid" {
            // `grid(rows, cols, spacing:)` — a layout spec the `at` clause
            // interprets (SPEC §12.2). Positions are distances, so spacing is
            // a length quantity — carried as plain meters at runtime.
            let positional: Vec<&Value> = args
                .iter()
                .filter(|(n, _)| n.is_none())
                .map(|(_, v)| v)
                .collect();
            if positional.len() != 2 {
                return Err(RuntimeError::new(
                    span,
                    "`grid` takes rows and columns — `grid(20, 40, spacing: 100um)`",
                ));
            }
            let rows = match positional[0] {
                Value::Int(n) if *n > 0 => *n as usize,
                _ => {
                    return Err(RuntimeError::new(
                        span,
                        "grid's rows must be a positive whole number",
                    ));
                }
            };
            let cols = match positional[1] {
                Value::Int(n) if *n > 0 => *n as usize,
                _ => {
                    return Err(RuntimeError::new(
                        span,
                        "grid's columns must be a positive whole number",
                    ));
                }
            };
            let spacing = args
                .iter()
                .find(|(n, _)| n.as_deref() == Some("spacing"))
                .and_then(|(_, v)| as_float(v))
                .ok_or_else(|| {
                    RuntimeError::new(
                        span,
                        "`grid` needs `spacing:` — the distance between neighbors",
                    )
                })?;
            return Ok(Value::Object(Rc::new(RefCell::new(vec![
                ("kind".to_string(), Value::Text(Rc::new("grid".to_string()))),
                ("rows".to_string(), Value::Int(rows as i64)),
                ("cols".to_string(), Value::Int(cols as i64)),
                ("spacing".to_string(), Value::Float(spacing)),
            ]))));
        }
        if name == "spike" {
            return match &self.sim {
                Some(sim) => {
                    sim.spikes
                        .borrow_mut()
                        .push((sim.time, sim.population.clone(), sim.index));
                    // The spike travels: every outgoing synapse delivers its
                    // weight after the delay — never in the emitting step
                    // (ADR 0022), so arrival is at least the next step. The
                    // weight is read live: plasticity rewrites synapses, and
                    // each spike carries the weight as it is when it leaves.
                    for &(tp, tn, delay, ci, si) in &sim.adjacency[sim.pop_index][sim.index] {
                        let w = sim.net.borrow().connections[ci].synapses[si].weight;
                        let conduction = (delay / sim.step).round() as u64;
                        let arrival = sim.step_index + conduction.max(1);
                        let mut pending = sim.deliveries.borrow_mut();
                        if (arrival as usize) < pending.len() {
                            pending[arrival as usize].push((tp, tn, w));
                        }
                    }
                    // Plasticity (SPEC §12.4), nearest-spike pairing, applied
                    // after this spike's deliveries are fixed — a potentiated
                    // synapse carries its new weight from the next spike on.
                    {
                        let t = sim.time;
                        let pre_pop = sim.pop_index;
                        let pre_index = sim.index;
                        let mut net = sim.net.borrow_mut();
                        let mut last = sim.last_spikes.borrow_mut();
                        for conn in &mut net.connections {
                            let Some(rule) = conn.learning.clone() else {
                                continue;
                            };
                            if conn.source == pre_pop {
                                // This neuron spiked as the source: pair
                                // against each target's last spike — post
                                // before pre is anti-causal, depression.
                                for syn in &mut conn.synapses {
                                    if syn.src_neuron != pre_index {
                                        continue;
                                    }
                                    if let Some(t_post) = last[conn.target][syn.tgt_neuron]
                                        && t_post < t
                                    {
                                        let dw = -rule.a_minus
                                            * syn.w0
                                            * (-(t - t_post) / rule.tau_minus).exp();
                                        syn.weight = (syn.weight + dw).max(0.0);
                                    }
                                }
                            }
                            if conn.target == pre_pop {
                                // This neuron spiked as the target: pair
                                // against each source's last spike — pre
                                // before post is causal, potentiation.
                                for syn in &mut conn.synapses {
                                    if syn.tgt_neuron != pre_index {
                                        continue;
                                    }
                                    if let Some(t_pre) = last[conn.source][syn.src_neuron]
                                        && t_pre < t
                                    {
                                        let dw = rule.a_plus
                                            * syn.w0
                                            * (-(t - t_pre) / rule.tau_plus).exp();
                                        syn.weight = (syn.weight + dw).min(rule.max * syn.w0);
                                    }
                                }
                            }
                        }
                        last[pre_pop][pre_index] = Some(t);
                    }
                    Ok(Value::None)
                }
                None => Err(RuntimeError::new(
                    span,
                    "`spike()` belongs inside a `when` block of a neuron, while a simulation runs — there is no simulation here",
                )),
            };
        }
        if name == "pause" {
            let Some((_, duration)) = args.first() else {
                return Err(RuntimeError::new(
                    span,
                    "`pause` takes a duration — `pause(2ms)`",
                ));
            };
            let Some(seconds) = as_float(duration) else {
                return Err(RuntimeError::new(
                    span,
                    format!("`pause` takes a duration, found {}", duration.type_name()),
                ));
            };
            return match &self.sim {
                Some(sim) => {
                    *sim.refractory_until.borrow_mut() = sim.time + seconds;
                    Ok(Value::None)
                }
                None => Err(RuntimeError::new(
                    span,
                    "`pause()` belongs inside a `when` block of a neuron, while a simulation runs — there is no simulation here",
                )),
            };
        }
        if let Some(result) = self.data_builtin(name, &args, span)? {
            return Ok(result);
        }
        let values: Vec<Value> = args.into_iter().map(|(_, v)| v).collect();
        let arity = |expected: usize| -> Result<(), RuntimeError> {
            if values.len() == expected {
                Ok(())
            } else {
                Err(RuntimeError::new(
                    span,
                    format!(
                        "`{name}` takes {expected} argument(s), found {}",
                        values.len()
                    ),
                ))
            }
        };
        match name {
            "print" => {
                let line = values
                    .iter()
                    .map(|v| v.display())
                    .collect::<Vec<_>>()
                    .join(" ");
                // Output streams live (ADR 0018 slice 1): a long training run
                // shows its progress, and a program that errors no longer
                // swallows everything it printed before the error. The lines
                // are still collected for the test suites that inspect them.
                // Explain mode is the one silence (ADR 0018 §6): execution is
                // partial by design — `train` is a no-op — so anything printed
                // there would describe a run that did not happen. The anatomy
                // is the output of `galva explain`, and it is never a lie.
                if !self.explain_mode {
                    println!("{line}");
                    self.output.push(line);
                }
                Ok(Value::None)
            }
            "len" => {
                arity(1)?;
                match &values[0] {
                    Value::Text(t) => Ok(Value::Int(t.chars().count() as i64)),
                    Value::List(l) => Ok(Value::Int(l.borrow().len() as i64)),
                    Value::Object(o) => Ok(Value::Int(o.borrow().len() as i64)),
                    other => Err(RuntimeError::new(
                        span,
                        format!("`len` does not apply to {}", other.type_name()),
                    )),
                }
            }
            "str" => {
                arity(1)?;
                Ok(Value::Text(Rc::new(values[0].display())))
            }
            "int" => {
                arity(1)?;
                match &values[0] {
                    Value::Int(i) => Ok(Value::Int(*i)),
                    Value::Float(f) => Ok(Value::Int(*f as i64)),
                    Value::Text(t) => t.trim().parse::<i64>().map(Value::Int).map_err(|_| {
                        RuntimeError::new(span, format!("`{t}` is not a whole number"))
                    }),
                    Value::Bool(b) => Ok(Value::Int(*b as i64)),
                    other => Err(RuntimeError::new(
                        span,
                        format!("cannot turn {} into an int", other.type_name()),
                    )),
                }
            }
            "float" => {
                arity(1)?;
                as_float(&values[0]).map(Value::Float).ok_or_else(|| {
                    RuntimeError::new(
                        span,
                        format!("cannot turn {} into a float", values[0].type_name()),
                    )
                })
            }
            "abs" => {
                arity(1)?;
                match &values[0] {
                    Value::Int(i) => Ok(Value::Int(i.abs())),
                    Value::Float(f) => Ok(Value::Float(f.abs())),
                    other => Err(RuntimeError::new(
                        span,
                        format!("`abs` needs a number, found {}", other.type_name()),
                    )),
                }
            }
            "sqrt" => {
                arity(1)?;
                if let Value::Tensor(t) = &values[0] {
                    let out =
                        galva_tensor::ops::sqrt(t).map_err(|e| RuntimeError::new(span, e.0))?;
                    return Ok(Value::Tensor(out));
                }
                as_float(&values[0])
                    .map(|f| Value::Float(f.sqrt()))
                    .ok_or_else(|| RuntimeError::new(span, "`sqrt` needs a number".to_string()))
            }
            "min" | "max" => {
                if values.is_empty() {
                    return Err(RuntimeError::new(span, format!("`{name}` needs arguments")));
                }
                let mut best = as_float(&values[0])
                    .ok_or_else(|| RuntimeError::new(span, format!("`{name}` needs numbers")))?;
                for v in &values[1..] {
                    let f = as_float(v).ok_or_else(|| {
                        RuntimeError::new(span, format!("`{name}` needs numbers"))
                    })?;
                    best = if name == "min" {
                        best.min(f)
                    } else {
                        best.max(f)
                    };
                }
                if values.iter().all(|v| matches!(v, Value::Int(_))) {
                    Ok(Value::Int(best as i64))
                } else {
                    Ok(Value::Float(best))
                }
            }
            "type" => {
                arity(1)?;
                Ok(Value::Text(Rc::new(values[0].type_name().to_string())))
            }
            "trainTokenizer" => {
                // trainTokenizer(path, vocab: n) — byte-pair encoding trained
                // on the corpus itself (ADR 0013): the tokenizer is a model
                // the user trains, deterministic, first-class.
                arity(2)?;
                let Value::Text(path) = &values[0] else {
                    return Err(RuntimeError::new(
                        span,
                        "`trainTokenizer` needs a file path or glob",
                    ));
                };
                let Some(vocab) = as_float(&values[1]).map(|v| v as usize) else {
                    return Err(RuntimeError::new(span, "`vocab` is a whole number"));
                };
                let paths = tensors::expand_glob_pub(path, span)?;
                let mut corpus = String::new();
                for one in &paths {
                    let part = std::fs::read_to_string(one)
                        .map_err(|_| RuntimeError::new(span, format!("cannot read `{one}`")))?;
                    corpus.push_str(&part);
                    corpus.push('\n');
                }
                let tok = tokenizer::Tokenizer::train(&corpus, vocab)
                    .map_err(|e| RuntimeError::new(span, e))?;
                Ok(Value::Tokenizer(Rc::new(tok)))
            }
            "exp" | "log" | "tanh" | "sigmoid" | "sin" | "cos"
                if matches!(values.first(), Some(Value::Float(_) | Value::Int(_))) =>
            {
                arity(1)?;
                let x = as_float(&values[0]).expect("int or float checked above");
                let out = match name {
                    "exp" => x.exp(),
                    "log" => x.ln(),
                    "tanh" => x.tanh(),
                    "sigmoid" => 1.0 / (1.0 + (-x).exp()),
                    "sin" => x.sin(),
                    _ => x.cos(),
                };
                Ok(Value::Float(out))
            }
            "relu" | "exp" | "log" | "tanh" | "sigmoid" | "sin" | "cos"
                if matches!(values.first(), Some(Value::Tensor(_))) =>
            {
                let Value::Tensor(t) = &values[0] else {
                    unreachable!()
                };
                let out = match name {
                    "relu" => galva_tensor::ops::relu(t),
                    "exp" => galva_tensor::ops::exp(t),
                    "log" => galva_tensor::ops::log(t),
                    "tanh" => galva_tensor::ops::tanh(t),
                    "sqrt" => galva_tensor::ops::sqrt(t),
                    "sin" => galva_tensor::ops::sin(t),
                    "cos" => galva_tensor::ops::cos(t),
                    _ => galva_tensor::ops::sigmoid(t),
                }
                .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Value::Tensor(out))
            }
            "crossEntropy" => {
                arity(2)?;
                let (Value::Tensor(logits), Value::Tensor(targets)) = (&values[0], &values[1])
                else {
                    return Err(RuntimeError::new(
                        span,
                        "`crossEntropy` needs two tensors: logits and targets",
                    ));
                };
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
                let out = galva_tensor::ops::cross_entropy(logits, targets, &classes)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Value::Tensor(out))
            }
            "adamFused" => {
                // One Adam step for one parameter, fused in the engine — the
                // exact arithmetic of the unfused composition, one kernel
                // instead of twelve on device. Returns [pNext, mNext, vNext].
                arity(4)?;
                let (Value::Tensor(p), Value::Tensor(m), Value::Tensor(v)) =
                    (&values[0], &values[1], &values[2])
                else {
                    return Err(RuntimeError::new(
                        span,
                        "`adamFused` needs parameter and moment tensors first",
                    ));
                };
                let lr = match &values[3] {
                    Value::Float(f) => *f,
                    Value::Int(i) => *i as f64,
                    _ => {
                        return Err(RuntimeError::new(
                            span,
                            "`adamFused` needs a numeric learning rate",
                        ));
                    }
                };
                let (pn, mn, vn) = galva_tensor::adam::adam_step(p, m, v, lr, 0.9, 0.999, 1e-8)
                    .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Value::List(Rc::new(std::cell::RefCell::new(vec![
                    Value::Tensor(pn),
                    Value::Tensor(mn),
                    Value::Tensor(vn),
                ]))))
            }
            other => Err(RuntimeError::new(
                span,
                format!("unknown builtin `{other}`"),
            )),
        }
    }

    fn eval_args(&mut self, args: &[Arg], env: &Env) -> Result<Vec<Value>, RuntimeError> {
        let mut values = Vec::new();
        for arg in args {
            values.push(self.expr(&arg.value, env)?);
        }
        Ok(values)
    }

    /// Builtin methods like `list.push(x)`. Returns `None` when the member is not a
    /// builtin method (then it must be a field holding a function).
    fn try_method(
        &mut self,
        target: &Value,
        name: &str,
        args: &[Arg],
        env: &Env,
        span: Span,
    ) -> Result<Option<Value>, RuntimeError> {
        if let Value::Network(net) = target
            && name == "connect"
        {
            return self
                .connect_network(&net.clone(), args, env, span)
                .map(Some);
        }
        if let Value::Network(net) = target
            && name == "simulate"
        {
            let mut evaluated = Vec::new();
            for arg in args {
                let value = self.expr(&arg.value, env)?;
                evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
            }
            return self
                .simulate_network(&net.clone(), &evaluated, span)
                .map(Some);
        }
        if let Value::Tensor(tensor) = target {
            if let Some(result) = self.tensor_syntax_method(tensor, name, args, env, span)? {
                return Ok(Some(result));
            }
            // Axis-carrying operations desugar: `x.dot(w, over: dim)` is exactly
            // `dot(x, w, over: dim)` — same machinery, same syntax rules.
            if matches!(
                name,
                "dot" | "sum" | "mean" | "softmax" | "gather" | "argmax"
            ) {
                let mut evaluated = vec![(None, target.clone())];
                for arg in args {
                    if arg.name.as_ref().is_some_and(|n| n.name == "over") {
                        evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), Value::None));
                        continue;
                    }
                    let value = self.expr(&arg.value, env)?;
                    evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
                }
                if let Some(result) = self.tensor_builtin(name, &evaluated, args, env, span)? {
                    return Ok(Some(result));
                }
            }
            let mut evaluated = Vec::new();
            for arg in args {
                if arg.name.as_ref().is_some_and(|n| n.name == "over") {
                    evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), Value::None));
                    continue;
                }
                let value = self.expr(&arg.value, env)?;
                evaluated.push((arg.name.as_ref().map(|n| n.name.clone()), value));
            }
            if let Some(result) = self.tensor_method(tensor, name, evaluated, span)? {
                return Ok(Some(result));
            }
            return Err(RuntimeError::new(
                span,
                format!("tensors have no method `{name}` — try backward, descend or shape"),
            ));
        }
        match (target, name) {
            (Value::List(items), "push") => {
                let values = self.eval_args(args, env)?;
                if values.len() != 1 {
                    return Err(RuntimeError::new(span, "`push` takes one argument"));
                }
                items.borrow_mut().push(values.into_iter().next().unwrap());
                Ok(Some(Value::None))
            }
            (Value::Text(text), "upper") => Ok(Some(Value::Text(Rc::new(text.to_uppercase())))),
            (Value::Text(text), "lower") => Ok(Some(Value::Text(Rc::new(text.to_lowercase())))),
            (Value::Text(text), "split") => {
                let values = self.eval_args(args, env)?;
                let sep = match values.first() {
                    Some(Value::Text(s)) => s.to_string(),
                    None => " ".to_string(),
                    _ => return Err(RuntimeError::new(span, "`split` needs a text separator")),
                };
                let parts: Vec<Value> = text
                    .split(sep.as_str())
                    .map(|p| Value::Text(Rc::new(p.to_string())))
                    .collect();
                Ok(Some(Value::List(Rc::new(RefCell::new(parts)))))
            }
            (Value::List(_) | Value::Text(_), "len") => {
                let n = items_as_len(target).unwrap_or(0);
                Ok(Some(Value::Int(n)))
            }
            (Value::Tokenizer(tok), "encode") => {
                // tok.encode(text) — piece ids on the dynamic tokens axis.
                let values = self.eval_args(args, env)?;
                let Some(Value::Text(text)) = values.first() else {
                    return Err(RuntimeError::new(span, "`encode` needs the text to encode"));
                };
                let ids = tok.encode(text).map_err(|e| RuntimeError::new(span, e))?;
                let data: Vec<f32> = ids.iter().map(|i| *i as f32).collect();
                let tensor = galva_tensor::Tensor::from_data(
                    vec![galva_tensor::Axis::new("tokens", data.len())],
                    data,
                )
                .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(tensor)))
            }
            (Value::Tokenizer(tok), "encodeFile") => {
                // tok.encodeFile(path) — a whole corpus file (or glob) as one
                // id stream: the training pipeline encodes once, then batches.
                let values = self.eval_args(args, env)?;
                let Some(Value::Text(path)) = values.first() else {
                    return Err(RuntimeError::new(
                        span,
                        "`encodeFile` needs a file path or glob",
                    ));
                };
                let paths = tensors::expand_glob_pub(path, span)?;
                let mut data: Vec<f32> = Vec::new();
                for one in &paths {
                    let text = std::fs::read_to_string(one)
                        .map_err(|_| RuntimeError::new(span, format!("cannot read `{one}`")))?;
                    let ids = tok.encode(&text).map_err(|e| RuntimeError::new(span, e))?;
                    data.extend(ids.iter().map(|i| *i as f32));
                }
                let tensor = galva_tensor::Tensor::from_data(
                    vec![galva_tensor::Axis::new("tokens", data.len())],
                    data,
                )
                .map_err(|e| RuntimeError::new(span, e.0))?;
                Ok(Some(Value::Tensor(tensor)))
            }
            (Value::Tokenizer(tok), "decode") => {
                // tok.decode(ids) — the text back, byte for byte (SPEC §6.6).
                let values = self.eval_args(args, env)?;
                let Some(Value::Tensor(ids)) = values.first() else {
                    return Err(RuntimeError::new(span, "`decode` needs an id tensor"));
                };
                // Detokenizing is host logic — the explicit crossing, named.
                let host = ids.host_copy().map_err(|e| RuntimeError::new(span, e.0))?;
                let raw: Vec<u32> = host.iter().map(|v| *v as u32).collect();
                let text = tok.decode(&raw).map_err(|e| RuntimeError::new(span, e))?;
                Ok(Some(Value::Text(Rc::new(text))))
            }
            (Value::Object(entries), "keys") => {
                let keys: Vec<Value> = entries
                    .borrow()
                    .iter()
                    .map(|(k, _)| Value::Text(Rc::new(k.clone())))
                    .collect();
                Ok(Some(Value::List(Rc::new(RefCell::new(keys)))))
            }
            _ => Ok(None),
        }
    }
}

fn items_as_len(value: &Value) -> Option<i64> {
    match value {
        Value::List(l) => Some(l.borrow().len() as i64),
        Value::Text(t) => Some(t.chars().count() as i64),
        _ => None,
    }
}

fn as_float(value: &Value) -> Option<f64> {
    match value {
        Value::Int(i) => Some(*i as f64),
        Value::Float(f) => Some(*f),
        _ => None,
    }
}

fn parse_int(raw: &str) -> Option<i64> {
    let clean = raw.replace('_', "");
    if let Some(hex) = clean.strip_prefix("0x").or(clean.strip_prefix("0X")) {
        i64::from_str_radix(hex, 16).ok()
    } else if let Some(bin) = clean.strip_prefix("0b").or(clean.strip_prefix("0B")) {
        i64::from_str_radix(bin, 2).ok()
    } else {
        clean.parse::<i64>().ok()
    }
}

fn op_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Mod => "%",
        BinOp::Pow => "**",
        BinOp::Eq => "==",
        BinOp::NotEq => "!=",
        BinOp::Lt => "<",
        BinOp::LtEq => "<=",
        BinOp::Gt => ">",
        BinOp::GtEq => ">=",
        BinOp::And => "and",
        BinOp::Or => "or",
        BinOp::In => "in",
        BinOp::Pipe => "->",
        BinOp::NullCoalesce => "??",
    }
}

// `galva explain` — the anatomy of a model (ADR 0018 §6)
// ---------------------------------------------------------------------------

/// Thousands separators for parameter counts: 5,068,800 reads where 5068800
/// does not. Counts are exact — the anatomy is a verification tool.
fn grouped(n: usize) -> String {
    let digits = n.to_string();
    let mut out = String::new();
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// The trainable parameters below a layer instance: tensor members in
/// declaration order, recursing into member layers — the exact coverage of
/// `train`'s own traversal, so what explain counts is what training moves.
fn explain_param_count(instance: &Rc<LayerInstance>) -> usize {
    let mut total = 0;
    for stmt in &instance.def.members {
        if let StmtKind::Assign { targets, .. } = &stmt.kind
            && let Some(first) = targets.first()
            && let ExprKind::Ident(member) = &first.kind
            && let Some(value) = lookup(&instance.env, member)
        {
            match value {
                Value::Tensor(t) => total += t.len(),
                Value::LayerInstance(inner) => total += explain_param_count(&inner),
                _ => {}
            }
        }
    }
    total
}

impl Interpreter {
    /// Render the anatomy of everything the program built, in construction
    /// order: the layer tree with member shapes and parameter counts. Roots
    /// are the instances no other instance holds as a member; a root is
    /// named after the global binding the user wrote when one exists.
    pub fn explain_anatomy(&self) -> String {
        let nested: Vec<*const LayerInstance> = self
            .explain_instances
            .iter()
            .flat_map(|instance| {
                instance
                    .def
                    .members
                    .iter()
                    .filter_map(|stmt| {
                        if let StmtKind::Assign { targets, .. } = &stmt.kind {
                            targets.first().and_then(|t| {
                                if let ExprKind::Ident(member) = &t.kind {
                                    lookup(&instance.env, member)
                                } else {
                                    None
                                }
                            })
                        } else {
                            None
                        }
                    })
                    .filter_map(|value| {
                        if let Value::LayerInstance(inner) = value {
                            Some(Rc::as_ptr(&inner))
                        } else {
                            None
                        }
                    })
                    .collect::<Vec<_>>()
            })
            .collect();
        let roots: Vec<&Rc<LayerInstance>> = self
            .explain_instances
            .iter()
            .filter(|instance| !nested.contains(&Rc::as_ptr(instance)))
            .collect();
        if roots.is_empty() {
            return "no layers in this program — the anatomy is the tree of layer and model instances, and this program builds none".to_string();
        }
        let root_name = |instance: &Rc<LayerInstance>| -> String {
            if let Some(scope) = &self.global_scope {
                for (name, value) in scope.borrow().vars.iter() {
                    if let Value::LayerInstance(candidate) = value
                        && Rc::ptr_eq(candidate, instance)
                    {
                        return name.clone();
                    }
                }
            }
            instance.def.name.clone()
        };
        let mut out = String::new();
        for (i, root) in roots.iter().enumerate() {
            if i > 0 {
                out.push('\n');
            }
            let total = explain_param_count(root);
            let plural = if total == 1 {
                "parameter"
            } else {
                "parameters"
            };
            out.push_str(&format!(
                "{} — {} — {} {}\n",
                root_name(root),
                root.def.name,
                grouped(total),
                plural
            ));
            self.render_layer_members(root, "", &mut out);
        }
        out
    }

    /// One level of the tree, recursing: members in declaration order —
    /// tensors as shaped leaves, member layers as subtrees.
    fn render_layer_members(&self, instance: &Rc<LayerInstance>, prefix: &str, out: &mut String) {
        let members: Vec<(String, Value)> = instance
            .def
            .members
            .iter()
            .filter_map(|stmt| {
                if let StmtKind::Assign { targets, .. } = &stmt.kind {
                    targets.first().and_then(|t| {
                        if let ExprKind::Ident(member) = &t.kind {
                            lookup(&instance.env, member).map(|v| (member.clone(), v))
                        } else {
                            None
                        }
                    })
                } else {
                    None
                }
            })
            .filter(|(_, value)| matches!(value, Value::Tensor(_) | Value::LayerInstance(_)))
            .collect();
        let last = members.len().saturating_sub(1);
        for (i, (name, value)) in members.iter().enumerate() {
            let branch = if i == last { "└─ " } else { "├─ " };
            let extension = if i == last { "   " } else { "│  " };
            match value {
                Value::Tensor(t) => {
                    let shape = t
                        .axes
                        .iter()
                        .map(|a| format!("{}={}", a.name, a.size))
                        .collect::<Vec<_>>()
                        .join(", ");
                    out.push_str(&format!(
                        "{prefix}{branch}{name} [{shape}] — {}\n",
                        grouped(t.len())
                    ));
                }
                Value::LayerInstance(inner) => {
                    out.push_str(&format!(
                        "{prefix}{branch}{name} — {} — {}\n",
                        inner.def.name,
                        grouped(explain_param_count(inner))
                    ));
                    self.render_layer_members(inner, &format!("{prefix}{extension}"), out);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod stdp_tests {
    //! The exact arithmetic of STDP (SPEC §12.4): one controlled pairing,
    //! spike times measured from the recording itself, the weight change
    //! compared against Bi & Poo's exponential to floating-point precision.
    use super::*;

    #[test]
    fn one_causal_pairing_potentiates_by_the_exact_exponential() {
        let source = r#"
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest
  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }
  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}
brain = network(pre: LIF * 1, post: LIF * 1)
brain.connect(pre, post, weight: 100mV, learning: stdp(), seed: 1)
rec = brain.simulate(40ms, step: 0.1ms, input: {pre: 20mV, post: 19.5mV}, record: [spikes])
"#;
        let parsed = galva_syntax::parser::parse_str(source);
        assert!(!parsed.diagnostics.has_errors(), "the program parses");
        let path = std::path::Path::new("/tmp/stdp-exact.gva");
        let mut interp = Interpreter::new();
        if let Err(e) = interp.run_file(&parsed.program, path) {
            panic!("the run succeeds: {}", e.message);
        }
        let scope = interp.global_scope.as_ref().expect("a global scope");
        // The recording: exactly one pre spike then one post spike — the
        // controlled pairing the math is checked against.
        let rec = lookup(scope, "rec").expect("rec exists");
        let Value::Object(entries) = rec else {
            panic!("rec is an object");
        };
        let spikes = entries
            .borrow()
            .iter()
            .find(|(k, _)| k == "spikes")
            .map(|(_, v)| v.clone())
            .expect("rec.spikes exists");
        let mut times: Vec<(f64, String)> = Vec::new();
        if let Value::List(items) = &spikes {
            for item in items.borrow().iter() {
                if let Value::Object(fields) = item {
                    let borrowed = fields.borrow();
                    let time = borrowed
                        .iter()
                        .find(|(k, _)| k == "time")
                        .and_then(|(_, v)| as_float(v))
                        .expect("a spike time");
                    let pop = match borrowed.iter().find(|(k, _)| k == "population") {
                        Some((_, Value::Text(t))) => t.to_string(),
                        _ => panic!("a population name"),
                    };
                    times.push((time, pop));
                }
            }
        }
        let pre_times: Vec<f64> = times
            .iter()
            .filter(|(_, p)| p == "pre")
            .map(|(t, _)| *t)
            .collect();
        let post_times: Vec<f64> = times
            .iter()
            .filter(|(_, p)| p == "post")
            .map(|(t, _)| *t)
            .collect();
        assert_eq!(
            (pre_times.len(), post_times.len()),
            (1, 1),
            "exactly one spike each — the controlled pairing, got {times:?}"
        );
        let (t_pre, t_post) = (pre_times[0], post_times[0]);
        assert!(t_pre < t_post, "pre leads — the pairing is causal");
        // The network's synapse: potentiated by exactly
        // a_plus · w0 · exp(-(t_post - t_pre) / tau_plus), no more, no less.
        let brain = lookup(scope, "brain").expect("brain exists");
        let Value::Network(net) = brain else {
            panic!("brain is a network");
        };
        let synapse = &net.borrow().connections[0].synapses[0];
        let w0 = synapse.w0;
        let expected = w0 + 0.01 * w0 * (-(t_post - t_pre) / 0.02).exp();
        assert!(
            (synapse.weight - expected).abs() < 1e-15,
            "weight {} but Bi & Poo say {} (w0 {w0}, Δt {}s)",
            synapse.weight,
            expected,
            t_post - t_pre
        );
    }

    #[test]
    fn an_anti_causal_pairing_depresses_instead() {
        // The mirror: post driven harder so it fires first; when pre's spike
        // finally arrives, the pairing is anti-causal and the weight drops by
        // exactly a_minus · w0 · exp(-Δt/tau_minus).
        let source = r#"
neuron LIF(tau = 20ms, rest = -65mV, threshold = -50mV) {
  voltage = rest
  each step dt {
    voltage += (rest - voltage + input) / tau * dt
  }
  when voltage >= threshold {
    spike()
    voltage = rest
    pause(2ms)
  }
}
brain = network(pre: LIF * 1, post: LIF * 1)
brain.connect(pre, post, weight: 100mV, learning: stdp(), seed: 1)
rec = brain.simulate(32ms, step: 0.1ms, input: {pre: 19.5mV, post: 20mV}, record: [spikes])
"#;
        let parsed = galva_syntax::parser::parse_str(source);
        let path = std::path::Path::new("/tmp/stdp-anti.gva");
        let mut interp = Interpreter::new();
        if let Err(e) = interp.run_file(&parsed.program, path) {
            panic!("the run succeeds: {}", e.message);
        }
        let scope = interp.global_scope.as_ref().expect("a global scope");
        let brain = lookup(scope, "brain").expect("brain exists");
        let Value::Network(net) = brain else {
            panic!("brain is a network");
        };
        let synapse = &net.borrow().connections[0].synapses[0];
        assert!(
            synapse.weight < synapse.w0,
            "anti-causal pairing depresses: weight {} started at {}",
            synapse.weight,
            synapse.w0
        );
        // And the depression never crosses zero — a synapse never inverts.
        assert!(synapse.weight >= 0.0);
    }
}
