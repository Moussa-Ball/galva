//! LLVM native code generation for Galva — the M5 pipeline end (ADR 0002).
//!
//! First slice, honestly scoped: programs in the static integer subset —
//! i64 arithmetic and comparisons, variables, `if`/`for`/`while`, user
//! functions with integer parameters and returns, `print` of integers.
//! Anything outside the subset is a hard error in plain words, never a guess.

use std::collections::HashMap;

use galva_syntax::ast::{BinOp, Block, Expr, ExprKind, FnBody, Program, Stmt, StmtKind, UnOp};
use inkwell::IntPredicate;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::{FloatValue, FunctionValue, IntValue, PointerValue};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum ScalarTy {
    Int,
    Float,
    /// Stored as i64 0/1 — but a distinct type: `if` requires it, arithmetic forbids it.
    Bool,
    /// An opaque runtime handle owning one tensor clone (M5 slice 2).
    Tensor,
    /// Reference-type lists (M5 slice 5) — homogeneous, the element type
    /// encoded in the variant so specialization keys stay simple. `ListEmpty`
    /// is the not-yet-typed state of `xs = []` before its first push.
    ListTensor,
    ListInt,
    ListFloat,
    ListBool,
    ListText,
    ListEmpty,
    /// A list of objects — homogeneous, every element the same shape; the
    /// usize is that shape, so iteration and indexing unmarshal exactly.
    /// Runtime-wise this is the chain representation generalized: a list of
    /// tag-4 handles, ownership already correct.
    ListObject(usize),
    /// A list of layer instances — homogeneous, every element the same layer
    /// type; the usize is that type's index. Same tag-4 runtime discipline.
    ListLayer(usize),
    /// Depth-2 nested lists — `[[1, 2], [3]]`. The runtime is self-describing,
    /// so ownership recurses automatically; depth 3+ is honestly rejected.
    ListListTensor,
    ListListInt,
    ListListFloat,
    ListListBool,
    ListListText,
    /// An immutable reference-counted string (M5 slice 6).
    Text,
    /// A layer instance — the usize is the layer-type index in the compiler's
    /// registry, so slots and specialization keys preserve exactly which
    /// layer a value is (ADR 0004).
    /// An opaque runtime handle owning one trained tokenizer (ADR 0013).
    Tokenizer,
    LayerType(usize),
    /// A `repeat` chain: a runtime list of layer-instance handles, the usize
    /// indexes the chain-type table — the fixed sequence of line types the
    /// blocks repeat, so invocation dispatches statically per line.
    ChainType(usize),
    /// A closure: the object store underneath holds the captures, the usize
    /// indexes the closure-type table — which names are captured with which
    /// types, so body compilation resolves them statically (ADR 0005).
    ClosureType(usize),
    /// A reference-counted object — the compile-time shape (key types) is
    /// tracked per value in the compiler's shape registry (M5 slice 7).
    Object,
    /// The pending type of a holey variable (`x = none` before its first
    /// value assignment) — a pointer-width slot holding null until resolved.
    NoneTy,
}

impl ScalarTy {
    fn is_list(self) -> bool {
        matches!(
            self,
            ScalarTy::ListTensor
                | ScalarTy::ListInt
                | ScalarTy::ListFloat
                | ScalarTy::ListBool
                | ScalarTy::ListText
                | ScalarTy::ListEmpty
                | ScalarTy::ListListTensor
                | ScalarTy::ListListInt
                | ScalarTy::ListListFloat
                | ScalarTy::ListListBool
                | ScalarTy::ListListText
                | ScalarTy::ListObject(_)
                | ScalarTy::ListLayer(_)
        )
    }

    /// The element type of a list — `None` while still untyped.
    fn list_elem(self) -> Option<ScalarTy> {
        match self {
            ScalarTy::ListTensor => Some(ScalarTy::Tensor),
            ScalarTy::ListInt => Some(ScalarTy::Int),
            ScalarTy::ListFloat => Some(ScalarTy::Float),
            ScalarTy::ListBool => Some(ScalarTy::Bool),
            ScalarTy::ListText => Some(ScalarTy::Text),
            ScalarTy::ListListTensor => Some(ScalarTy::ListTensor),
            ScalarTy::ListListInt => Some(ScalarTy::ListInt),
            ScalarTy::ListListFloat => Some(ScalarTy::ListFloat),
            ScalarTy::ListListBool => Some(ScalarTy::ListBool),
            ScalarTy::ListListText => Some(ScalarTy::ListText),
            ScalarTy::ListObject(_) => Some(ScalarTy::Object),
            ScalarTy::ListLayer(lt) => Some(ScalarTy::LayerType(lt)),
            _ => None,
        }
    }

    /// The list type holding this element type.
    /// The runtime element tag: 0 scalars, 1 tensor handles, 2 string
    /// handles — compile-time type knowledge the runtime cannot recover.
    fn elem_tag(self) -> u64 {
        match self {
            ScalarTy::ListTensor => 1,
            ScalarTy::ListText => 2,
            ScalarTy::ListListTensor
            | ScalarTy::ListListInt
            | ScalarTy::ListListFloat
            | ScalarTy::ListListBool
            | ScalarTy::ListListText => 3,
            ScalarTy::ChainType(_) | ScalarTy::ListObject(_) | ScalarTy::ListLayer(_) => 4,
            _ => 0,
        }
    }

    fn list_of(elem: ScalarTy) -> ScalarTy {
        match elem {
            ScalarTy::Tensor => ScalarTy::ListTensor,
            ScalarTy::Int => ScalarTy::ListInt,
            ScalarTy::Float => ScalarTy::ListFloat,
            ScalarTy::Bool => ScalarTy::ListBool,
            ScalarTy::Text => ScalarTy::ListText,
            ScalarTy::ListTensor => ScalarTy::ListListTensor,
            ScalarTy::ListInt => ScalarTy::ListListInt,
            ScalarTy::ListFloat => ScalarTy::ListListFloat,
            ScalarTy::ListBool => ScalarTy::ListListBool,
            ScalarTy::ListText => ScalarTy::ListListText,
            ScalarTy::LayerType(lt) => ScalarTy::ListLayer(lt),
            other => unreachable!("lists of {other:?} are not in the compiled subset"),
        }
    }

    /// The printer's element kind: 0 int, 1 float, 2 bool, 3 tensor, 4 text
    /// — a nested list of kind k is 10 + k, so depth-two printing recurses.
    fn print_kind(self) -> u64 {
        match self {
            ScalarTy::ListInt => 0,
            ScalarTy::ListFloat => 1,
            ScalarTy::ListBool => 2,
            ScalarTy::ListTensor => 3,
            ScalarTy::ListText => 4,
            ScalarTy::ListListInt => 10,
            ScalarTy::ListListFloat => 11,
            ScalarTy::ListListBool => 12,
            ScalarTy::ListListTensor => 13,
            ScalarTy::ListListText => 14,
            _ => 0,
        }
    }

    /// Whether the handle passes through the runtime's drop with ownership —
    /// tensors and every list are reference-counted runtime objects.
    fn is_runtime_object(self) -> bool {
        matches!(
            self,
            ScalarTy::Tensor
                | ScalarTy::Text
                | ScalarTy::Object
                | ScalarTy::Tokenizer
                | ScalarTy::NoneTy
                | ScalarTy::LayerType(_)
                | ScalarTy::ChainType(_)
                | ScalarTy::ClosureType(_)
        ) || self.is_list()
    }
}

/// A compiled scalar — the subset's two numeric types, fixed per variable
/// at first assignment (documented subset restriction).
#[derive(Clone, Copy)]
enum Val<'ctx> {
    Int(IntValue<'ctx>),
    Float(FloatValue<'ctx>),
    Bool(IntValue<'ctx>),
    /// An owned tensor handle — the runtime lends it, we drop it exactly once.
    Tensor(PointerValue<'ctx>),
    /// An owned list handle — reference semantics, cloned on load, dropped
    /// exactly once like tensors. The list's own ScalarTy travels with the
    /// value (its element type is encoded in it) — no side tables.
    List(PointerValue<'ctx>, ScalarTy),
    /// An owned string handle — cloned on load, dropped exactly once.
    Text(PointerValue<'ctx>),
    /// An owned object handle — the usize indexes the compiler's shape
    /// registry (which keys exist, with which types).
    Object(PointerValue<'ctx>, usize),
    /// A layer instance — the object runtime store underneath, but a distinct
    /// compile-time type: calling it dispatches to the layer's `run` (ADR 0004).
    /// The usize indexes the compiler's layer-type registry.
    LayerInstance(PointerValue<'ctx>, usize),
    /// A chain handle — the runtime list underneath, the compile-time chain
    /// type that knows each line's layer type.
    Chain(PointerValue<'ctx>, usize),
    /// A closure value — the capture-store handle underneath, the compile-time
    /// closure type that knows its captures and body key.
    Closure(PointerValue<'ctx>, usize),
    /// An owned tokenizer handle — trained once, immutable, shared by Rc.
    Tokenizer(PointerValue<'ctx>),
    /// The `none` literal — no payload, no ownership.
    NoneLit,
    /// The loaded handle of a holey variable whose type is not yet resolved
    /// at this point in the compilation — possibly null at runtime. Owned
    /// like any handle (load clones).
    Holey(PointerValue<'ctx>),
}

/// What a layer declaration contributes to compilation (ADR 0004): the
/// parameter list for constructor binding, the member assignments in order,
/// and the `run` block. Members are validated plain `name = value` assigns.
/// Fields feed the instantiation and run slices — read when those land.
#[allow(dead_code)]
#[derive(Clone)]
struct LayerDeclInfo {
    params: Vec<galva_syntax::ast::Param>,
    members: Vec<galva_syntax::ast::Stmt>,
    run: Option<(Vec<galva_syntax::ast::Param>, galva_syntax::ast::Block)>,
}

/// One instantiated layer type — the member type table, static because the
/// declaration fixes it. `shape` is the object-store shape index the instance
/// also uses, so member access shares the object machinery.
/// Fields feed the member-access and run slices — read when those land.
#[allow(dead_code)]
/// The monomorphization key: a function, layer constructor or closure body
/// name with the types of one call's arguments — `None` marks a parameter
/// left at its default.
type SpecKey = (String, Vec<Option<ScalarTy>>);

struct LayerTypeInfo {
    name: String,
    members: Vec<(String, ScalarTy)>,
    shape: usize,
}

/// A closure type: the captured names with their types in creation order,
/// the lambda's parameters, and the body expression — everything the body
/// specialization needs to compile once per capture signature (ADR 0005).
#[derive(Clone)]
struct ClosureTypeInfo {
    /// The object shape rides along for object captures — ScalarTy::Object
    /// cannot carry it and the capture store is read back by type.
    captures: Vec<(String, ScalarTy, Option<usize>)>,
    params: Vec<galva_syntax::ast::Param>,
    body: galva_syntax::ast::Expr,
}

/// A construct outside the compiled subset — reported with what is missing.
#[derive(Debug)]
pub struct CompileError {
    pub message: String,
    /// Where it happened, when the site knows — deep runtime-shaping errors
    /// stay spanless but honest; the CLI renders the location when it exists.
    pub span: Option<galva_diagnostics::Span>,
}

impl CompileError {
    /// An error without location information — the backstop, not the goal.
    pub fn bare(message: String) -> Self {
        CompileError {
            message,
            span: None,
        }
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for CompileError {}

/// An error that knows where it happened — the user-facing sites use this;
/// deep internals fall back to `err` and the CLI renders what it can.
fn err_at<T>(span: galva_diagnostics::Span, message: impl Into<String>) -> Result<T, CompileError> {
    Err(CompileError {
        message: message.into(),
        span: Some(span),
    })
}

fn err<T>(message: impl Into<String>) -> Result<T, CompileError> {
    Err(CompileError::bare(message.into()))
}

/// Compile a program in the static integer subset into LLVM IR text.
/// The module is self-contained except for `printf` from the C library.
pub fn compile_to_ir(program: &Program) -> Result<String, CompileError> {
    compile_to_ir_in(program, std::path::Path::new("."))
}

/// Same, rooted at the importing file's directory — module resolution
/// walks up from there, exactly the interpreter's rule.
pub fn compile_to_ir_in(
    program: &Program,
    base_dir: &std::path::Path,
) -> Result<String, CompileError> {
    let context = Context::create();
    let mut compiler = Compiler::new(&context);
    compiler.base_dir = base_dir
        .canonicalize()
        .unwrap_or_else(|_| base_dir.to_path_buf());
    compiler.declare_runtime();
    compiler.compile_program(program)?;
    compiler.verify()?;
    Ok(compiler.module.print_to_string().to_string())
}

/// Compile and write an object file for the host target.
pub fn compile_to_object(program: &Program, path: &std::path::Path) -> Result<(), CompileError> {
    compile_to_object_in(program, path, std::path::Path::new("."))
}

/// Same, rooted at the importing file's directory for module resolution.
pub fn compile_to_object_in(
    program: &Program,
    path: &std::path::Path,
    base_dir: &std::path::Path,
) -> Result<(), CompileError> {
    use inkwell::targets::{
        CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetMachine,
    };
    let context = Context::create();
    let mut compiler = Compiler::new(&context);
    compiler.base_dir = base_dir
        .canonicalize()
        .unwrap_or_else(|_| base_dir.to_path_buf());
    compiler.declare_runtime();
    compiler.compile_program(program)?;
    compiler.verify()?;

    Target::initialize_native(&InitializationConfig::default())
        .map_err(|e| CompileError::bare(format!("cannot initialize the native target: {e}")))?;
    let triple = TargetMachine::get_default_triple();
    let target = Target::from_triple(&triple)
        .map_err(|e| CompileError::bare(format!("no target for this machine: {e}")))?;
    let machine = target
        .create_target_machine(
            &triple,
            "generic",
            "",
            inkwell::OptimizationLevel::Default,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or_else(|| CompileError::bare("cannot create the target machine".to_string()))?;
    machine
        .write_to_file(&compiler.module, FileType::Object, path)
        .map_err(|e| CompileError::bare(format!("cannot write the object file: {e}")))
}

struct Compiler<'ctx> {
    context: &'ctx Context,
    module: Module<'ctx>,
    builder: Builder<'ctx>,
    /// Function declarations by name — compiled lazily, one monomorphized
    /// specialization per parameter-type signature. Every specialization has
    /// the same machine boundary: all values cross as i64 words (ints and
    /// bools as-is, floats bitcast, tensor handles as pointers), so the LLVM
    /// type never depends on inference — recursion included.
    fn_decls: HashMap<String, (galva_syntax::ast::FnDecl, bool)>,
    specializations: HashMap<(String, Vec<Option<ScalarTy>>), FunctionValue<'ctx>>,
    /// Return types recorded as `return` statements compile — recursive
    /// calls use the type known so far and error clearly if there is none.
    ret_types: HashMap<(String, Vec<Option<ScalarTy>>), ScalarTy>,
    /// The specialization stack being compiled, with return types so far.
    compiling: Vec<(String, Vec<Option<ScalarTy>>)>,
    /// The directory module resolution starts from — the importing file's.
    base_dir: std::path::PathBuf,
    /// Module files being loaded right now — a repeat means a circular
    /// import, which is an error in plain words, never a stack overflow.
    loading: Vec<std::path::PathBuf>,
    /// Functions compiled from `use`d modules are isolated: they cannot see
    /// the caller's globals (module isolation is real, says std/nn.gva).
    /// Depth counter — nested module calls keep the isolation.
    isolation: usize,
    /// Top-level variables as real LLVM globals — functions read them (and
    /// write through, the evaluator's nearest-binding rule) no matter which
    /// frame they execute in. Registered in `slots` too while main compiles,
    /// so reassignment and end-of-main drops treat them uniformly.
    globals: HashMap<String, (PointerValue<'ctx>, ScalarTy)>,
    /// Variables of the current function: name → stack slot.
    slots: HashMap<String, (PointerValue<'ctx>, ScalarTy)>,
    /// Which object shape each object-typed variable holds.
    obj_var_shapes: HashMap<String, usize>,
    /// Object shapes — each entry is the ordered key/type list of one object
    /// shape known at compile time. Values carry the index.
    obj_shapes: Vec<Vec<(String, ScalarTy)>>,
    /// Layer declarations — name → what instantiation and `run` need (ADR 0004).
    /// Written and read by the instantiation slice — registration lands first.
    #[allow(dead_code)]
    layer_decls: std::collections::HashMap<String, LayerDeclInfo>,
    /// Layer types as they instantiate — the Val index is into this registry.
    layer_types: Vec<LayerTypeInfo>,
    /// Chain types: each chain is the fixed sequence of line layer types its
    /// blocks repeat — invocation unrolls over this table entry.
    chain_types: Vec<Vec<usize>>,
    /// Closure types: capture signatures and bodies — the body specialization
    /// compiles once per closure type.
    closure_types: Vec<ClosureTypeInfo>,
    /// Store-backed variable redirections: after a closure captures a local,
    /// the rest of the variable's scope reads and writes through the shared
    /// capture store — capture by reference, exactly (ADR 0005). The pointer
    /// is the anchor handle that keeps the store alive in this scope.
    /// The third element is the object shape when the capture is an object —
    /// compile-time information ScalarTy::Object cannot carry.
    store_backed: std::collections::HashMap<
        String,
        (inkwell::values::PointerValue<'ctx>, ScalarTy, Option<usize>),
    >,
    /// Constructor specialization key → the layer type it produces.
    layer_type_of: std::collections::HashMap<(String, Vec<Option<ScalarTy>>), usize>,
    /// While a `run` body compiles: the borrowed hidden instance pointer and
    /// the layer type index — member names resolve through the store (ADR 0004).
    layer_ctx: Option<(inkwell::values::PointerValue<'ctx>, usize)>,
    /// Lexical scopes: names created in each block level, innermost last.
    /// Mirrors the interpreter — block-created variables die with the block.
    scopes: Vec<Vec<String>>,
    /// Innermost-first loop contexts for break/continue: (break target,
    /// continue target, depth of the loop-body scope in `scopes`). Breaking
    /// or continuing drops every scope down to that depth before branching —
    /// the same ownership invariant as a return-terminated path.
    loop_stack: Vec<(
        inkwell::basic_block::BasicBlock<'ctx>,
        inkwell::basic_block::BasicBlock<'ctx>,
        usize,
    )>,
    /// Compile-time stack of the hidden iteration-counter slots, innermost
    /// loop last — `every N steps` compiles against the nearest one (ADR 0006).
    loop_counters: Vec<inkwell::values::PointerValue<'ctx>>,
    /// Object shapes of object-typed layer members, keyed by layer type and
    /// member name — ScalarTy::Object does not carry the shape, so member
    /// reads recover it here, exactly compile-time information.
    obj_member_shapes: std::collections::HashMap<(usize, String), usize>,
    /// Shapes of objects nested inside plain objects, keyed by the parent
    /// shape and the member name — compile-time information, exactly like
    /// the layer-member table.
    obj_nested_shapes: std::collections::HashMap<(usize, String), usize>,
    /// Object shapes of specialization return values — a specialization
    /// returns one type, so the shape is fixed per key; recorded where the
    /// return compiles, read where the call unmarshals.
    ret_obj_shapes: std::collections::HashMap<SpecKey, usize>,
    /// Object shapes of specialization parameters, position by position —
    /// recorded from the first call's supplied values. A second call with a
    /// different shape in the same position is a compile error, honestly:
    /// monomorphization cannot serve two shapes with one body.
    param_obj_shapes: std::collections::HashMap<SpecKey, Vec<Option<usize>>>,
}

impl<'ctx> Compiler<'ctx> {
    fn new(context: &'ctx Context) -> Self {
        let module = context.create_module("galva");
        Compiler {
            context,
            module,
            builder: context.create_builder(),
            fn_decls: HashMap::new(),
            specializations: HashMap::new(),
            ret_types: HashMap::new(),
            compiling: Vec::new(),
            base_dir: std::path::PathBuf::from("."),
            loading: Vec::new(),
            isolation: 0,
            globals: HashMap::new(),
            slots: HashMap::new(),
            obj_var_shapes: HashMap::new(),
            obj_shapes: Vec::new(),
            layer_decls: std::collections::HashMap::new(),
            layer_types: Vec::new(),
            chain_types: Vec::new(),
            closure_types: Vec::new(),
            store_backed: std::collections::HashMap::new(),
            layer_type_of: std::collections::HashMap::new(),
            layer_ctx: None,
            scopes: Vec::new(),
            loop_stack: Vec::new(),
            loop_counters: Vec::new(),
            obj_member_shapes: std::collections::HashMap::new(),
            obj_nested_shapes: std::collections::HashMap::new(),
            ret_obj_shapes: std::collections::HashMap::new(),
            param_obj_shapes: std::collections::HashMap::new(),
        }
    }

    fn i64(&self) -> inkwell::types::IntType<'ctx> {
        self.context.i64_type()
    }

    fn declare_runtime(&mut self) {
        let i8_ptr = self.context.ptr_type(inkwell::AddressSpace::default());
        // The native tensor runtime (libgalva_runtime_native.a) — opaque
        // handles, i64 sizes, doubles for scalar values.
        let ptr = self.context.ptr_type(inkwell::AddressSpace::default());
        let i64t = self.i64();
        let f64t = self.context.f64_type();
        let ctor_type = ptr.fn_type(&[i8_ptr.into(), ptr.into(), i64t.into()], false);
        self.module.add_function("galva_rt_zeros", ctor_type, None);
        self.module.add_function("galva_rt_ones", ctor_type, None);
        let randn_type = ptr.fn_type(
            &[i8_ptr.into(), ptr.into(), i64t.into(), i64t.into()],
            false,
        );
        self.module.add_function("galva_rt_randn", randn_type, None);
        self.module
            .add_function("galva_rt_weights", randn_type, None);
        let full_type = ptr.fn_type(
            &[i8_ptr.into(), ptr.into(), i64t.into(), f64t.into()],
            false,
        );
        self.module.add_function("galva_rt_full", full_type, None);
        let scalar_type = ptr.fn_type(&[f64t.into()], false);
        self.module
            .add_function("galva_rt_scalar", scalar_type, None);
        let binop_type = ptr.fn_type(&[ptr.into(), ptr.into()], false);
        self.module.add_function("galva_rt_add", binop_type, None);
        self.module.add_function("galva_rt_sub", binop_type, None);
        self.module.add_function("galva_rt_mul", binop_type, None);
        self.module.add_function("galva_rt_div", binop_type, None);
        for cmp in [
            "galva_rt_cmp_lt",
            "galva_rt_cmp_lt_eq",
            "galva_rt_cmp_gt",
            "galva_rt_cmp_gt_eq",
            "galva_rt_cmp_eq",
            "galva_rt_cmp_not_eq",
        ] {
            self.module.add_function(cmp, binop_type, None);
        }
        let clone_type = ptr.fn_type(&[ptr.into()], false);
        self.module.add_function("galva_rt_clone", clone_type, None);
        let drop_type = i64t.fn_type(&[ptr.into()], false);
        self.module.add_function("galva_rt_drop", drop_type, None);
        let print_t_type = i64t.fn_type(&[ptr.into()], false);
        self.module
            .add_function("galva_rt_print", print_t_type, None);
        let dot_type = ptr.fn_type(&[ptr.into(), ptr.into(), i8_ptr.into()], false);
        self.module.add_function("galva_rt_dot", dot_type, None);
        let red_type = ptr.fn_type(&[ptr.into(), i8_ptr.into()], false);
        self.module.add_function("galva_rt_sum", red_type, None);
        self.module.add_function("galva_rt_mean", red_type, None);
        self.module.add_function(
            "galva_rt_conv",
            ptr.fn_type(
                &[
                    ptr.into(),
                    ptr.into(),
                    i8_ptr.into(),
                    i64t.into(),
                    i64t.into(),
                    i64t.into(),
                    i64t.into(),
                    i64t.into(),
                ],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_upsample",
            ptr.fn_type(&[ptr.into(), i8_ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_mel_spectrogram",
            ptr.fn_type(
                &[
                    ptr.into(),
                    f64t.into(),
                    f64t.into(),
                    f64t.into(),
                    f64t.into(),
                ],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_backward",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_grad", ptr.fn_type(&[ptr.into()], false), None);
        self.module
            .add_function("galva_rt_detach", ptr.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_zeros_like",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_item", f64t.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_descend",
            ptr.fn_type(&[ptr.into(), f64t.into()], false),
            None,
        );
        let from_data_type = ptr.fn_type(
            &[
                i8_ptr.into(),
                ptr.into(),
                i64t.into(),
                ptr.into(),
                i64t.into(),
            ],
            false,
        );
        self.module
            .add_function("galva_rt_from_data", from_data_type, None);
        self.module.add_function(
            "galva_rt_print_f64",
            i64t.fn_type(&[f64t.into()], false),
            None,
        );

        // The math vocabulary — M5 slice 4. Same conventions: tensor handles
        // are opaque pointers, axis names are comma-joined static strings.
        let un_type = ptr.fn_type(&[ptr.into()], false);
        for name in [
            "galva_rt_neg",
            "galva_rt_exp",
            "galva_rt_log",
            "galva_rt_sqrt",
            "galva_rt_abs",
            "galva_rt_tanh",
            "galva_rt_relu",
            "galva_rt_sigmoid",
            "galva_rt_sin",
            "galva_rt_cos",
            "galva_rt_detach",
            "galva_rt_zeros_like",
        ] {
            if self.module.get_function(name).is_none() {
                self.module.add_function(name, un_type, None);
            }
        }
        self.module.add_function(
            "galva_rt_pow_base",
            ptr.fn_type(&[f64t.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_pow_const",
            ptr.fn_type(&[ptr.into(), f64t.into()], false),
            None,
        );
        let axis1_type = ptr.fn_type(&[ptr.into(), i8_ptr.into()], false);
        self.module
            .add_function("galva_rt_softmax", axis1_type, None);
        self.module
            .add_function("galva_rt_argmax", axis1_type, None);
        self.module
            .add_function("galva_rt_rename", axis1_type, None);
        self.module.add_function(
            "galva_rt_gather",
            ptr.fn_type(&[ptr.into(), ptr.into(), i8_ptr.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_cross_entropy", binop_type, None);
        self.module.add_function(
            "galva_rt_adam_fused",
            ptr.fn_type(
                &[
                    ptr.into(),
                    ptr.into(),
                    ptr.into(),
                    self.context.f64_type().into(),
                ],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_split",
            ptr.fn_type(
                &[
                    ptr.into(),
                    i8_ptr.into(),
                    i8_ptr.into(),
                    ptr.into(),
                    i64t.into(),
                ],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_narrow",
            ptr.fn_type(
                &[ptr.into(), i8_ptr.into(), i64t.into(), i64t.into()],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_train_batches",
            i64t.fn_type(&[ptr.into(), ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_narrow0",
            ptr.fn_type(&[ptr.into(), i64t.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_concat",
            ptr.fn_type(&[ptr.into(), ptr.into(), i8_ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_text_to_int",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );

        self.module.add_function("galva_rt_iota", ctor_type, None);
        self.module.add_function(
            "galva_rt_causal_mask",
            ptr.fn_type(&[i64t.into()], false),
            None,
        );
        let f64un_type = f64t.fn_type(&[f64t.into()], false);
        for name in [
            "galva_rt_sqrt_f64",
            "galva_rt_exp_f64",
            "galva_rt_log_f64",
            "galva_rt_tanh_f64",
            "galva_rt_sigmoid_f64",
            "galva_rt_relu_f64",
        ] {
            self.module.add_function(name, f64un_type, None);
        }
        self.module.add_function(
            "galva_rt_pow_f64",
            f64t.fn_type(&[f64t.into(), f64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_powi",
            i64t.fn_type(&[i64t.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_print_i64",
            i64t.fn_type(&[i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_print_cstr",
            i64t.fn_type(&[i8_ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_print_list",
            i64t.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_print_object",
            i64t.fn_type(&[ptr.into(), ptr.into(), i64t.into()], false),
            None,
        );

        // Lists — reference types, words cross as i64 (M5 slice 5).
        self.module
            .add_function("galva_rt_list_new", ptr.fn_type(&[], false), None);
        self.module.add_function(
            "galva_rt_list_clone",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_list_drop",
            i64t.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_list_push",
            i64t.fn_type(&[ptr.into(), i64t.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_list_get",
            i64t.fn_type(&[ptr.into(), i64t.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_list_len",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );

        // Strings — immutable reference values (M5 slice 6).
        self.module.add_function(
            "galva_rt_str_new",
            ptr.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_clone",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_drop",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_str_len", i64t.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_str_print",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_concat",
            ptr.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_from_i64",
            ptr.fn_type(&[i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_from_f64",
            ptr.fn_type(&[self.context.f64_type().into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_from_bool",
            ptr.fn_type(&[i64t.into()], false),
            None,
        );

        // The trainable tokenizer (M5 — ADR 0013 in native code).
        self.module.add_function(
            "galva_rt_tokenizer_train",
            ptr.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_encode",
            ptr.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_encode_file",
            ptr.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_decode",
            ptr.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_clone",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_drop",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tokenizer_print",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_text_corpus",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_list_set",
            i64t.fn_type(&[ptr.into(), i64t.into(), i64t.into(), i64t.into()], false),
            None,
        );

        // Objects and the corpus builtins (M5 slice 7).
        self.module
            .add_function("galva_rt_obj_new", ptr.fn_type(&[], false), None);
        self.module
            .add_function("galva_rt_obj_len", i64t.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_obj_clone",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_obj_drop",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_obj_get",
            i64t.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_obj_set",
            i64t.fn_type(
                &[
                    ptr.into(),
                    ptr.into(),
                    i64t.into(),
                    i64t.into(),
                    i64t.into(),
                ],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_str_from_tensor",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_str_from_list",
            ptr.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_shape", ptr.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_batched",
            ptr.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_shuffled",
            ptr.fn_type(&[ptr.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_zero_grad",
            i64t.fn_type(&[ptr.into()], false),
            None,
        );
        self.module
            .add_function("galva_rt_images", ptr.fn_type(&[ptr.into()], false), None);
        self.module
            .add_function("galva_rt_audio", ptr.fn_type(&[ptr.into()], false), None);
        self.module.add_function(
            "galva_rt_spectrogram",
            ptr.fn_type(&[ptr.into(), i64t.into(), i64t.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_tensor_from_list",
            ptr.fn_type(
                &[ptr.into(), i64t.into(), ptr.into(), ptr.into(), i64t.into()],
                false,
            ),
            None,
        );
        self.module.add_function(
            "galva_rt_char_tokens",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_idx_images",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_idx_labels",
            ptr.fn_type(&[ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_accuracy",
            i64t.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
        self.module.add_function(
            "galva_rt_detokenize",
            ptr.fn_type(&[ptr.into(), ptr.into()], false),
            None,
        );
    }

    /// Drop every tensor slot of the current function — end-of-scope and
    /// return paths both pass through here, so every handle dies exactly once.
    fn emit_drop_all_slots(&mut self) -> Result<(), CompileError> {
        // Every reference type drops through its own runtime path — missing
        // one is a leak on every return of a function that holds it.
        let owned: Vec<(PointerValue<'ctx>, ScalarTy)> = self
            .slots
            .values()
            .filter(|(_, ty)| ty.is_runtime_object())
            .map(|(slot, ty)| (*slot, *ty))
            .collect();
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        for (slot, ty) in owned {
            let handle = self
                .builder
                .build_load(ptr_ty, slot, "scope_drop")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                .into_pointer_value();
            if ty == ScalarTy::Tensor || ty == ScalarTy::NoneTy {
                self.emit_drop(handle)?;
            } else if ty == ScalarTy::Text {
                self.emit_drop_str(handle)?;
            } else if ty == ScalarTy::Object
                || matches!(ty, ScalarTy::LayerType(_) | ScalarTy::ClosureType(_))
            {
                self.emit_drop_obj(handle)?;
            } else if ty == ScalarTy::Tokenizer {
                // Not a list — dropping one through the list path reads a
                // garbage length and never returns.
                self.emit_drop_tokenizer(handle)?;
            } else {
                self.emit_drop_list(handle, ty)?;
            }
        }
        Ok(())
    }

    /// Drop a list handle — the element-type flag tells the runtime whether
    /// the words inside are tensor handles it owns.
    fn emit_drop_list(&self, handle: PointerValue<'ctx>, ty: ScalarTy) -> Result<(), CompileError> {
        let is_tensor = self.i64().const_int(ty.elem_tag(), false);
        let function = self
            .module
            .get_function("galva_rt_list_drop")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[handle.into(), is_tensor.into()], "listdrop")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// Call a runtime function returning a tensor handle.
    fn rt_call_tensor(
        &self,
        name: &str,
        args: &[inkwell::values::BasicMetadataValueEnum<'ctx>],
    ) -> Result<PointerValue<'ctx>, CompileError> {
        let function = self
            .module
            .get_function(name)
            .ok_or_else(|| CompileError::bare(format!("runtime function `{name}` is missing")))?;
        let call = self
            .builder
            .build_call(function, args, name)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => Ok(p),
            _ => err(format!("runtime `{name}` did not return a handle")),
        }
    }

    /// Drop one tensor handle — the ownership discipline's atom.
    fn emit_drop(&self, handle: PointerValue<'ctx>) -> Result<(), CompileError> {
        let function = self
            .module
            .get_function("galva_rt_drop")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[handle.into()], "drop")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// Clone one tensor handle — loads produce owned values this way.
    fn emit_clone(&self, handle: PointerValue<'ctx>) -> Result<PointerValue<'ctx>, CompileError> {
        self.rt_call_tensor("galva_rt_clone", &[handle.into()])
    }

    /// Emit a tensor constructor: axis names are compile-time literals,
    /// sizes are runtime integers in a stack array.
    fn emit_tensor_ctor(
        &mut self,
        func: &str,
        entries: &[galva_syntax::ast::ListEntry],
        extra: &[inkwell::values::BasicMetadataValueEnum<'ctx>],
    ) -> Result<Val<'ctx>, CompileError> {
        let mut names = Vec::new();
        let mut sizes = Vec::new();
        for entry in entries {
            // `[dim: 3]` names the axis explicitly; a bare `[dim]` names it
            // after the variable giving its size — the evaluator's rule 1.
            let name = if let Some(label) = &entry.label {
                label.name.clone()
            } else if let ExprKind::Ident(var) = &entry.value.kind {
                var.clone()
            } else {
                return err(
                    "axes need names — write `[batch, dim]` with variables, or `[pixels: 784]` with a label",
                );
            };
            names.push(name);
            let v = self.expr(&entry.value)?;
            sizes.push(self.as_int(v)?);
        }
        let joined = names.join(",");
        let names_ptr = self
            .builder
            .build_global_string_ptr(&joined, "axnames")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let array_type = self.i64().array_type(sizes.len() as u32);
        let arr = self
            .builder
            .build_alloca(array_type, "axsizes")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        for (i, size) in sizes.iter().enumerate() {
            let idx = self.i64().const_int(i as u64, false);
            // SAFETY: the alloca is an array of exactly the length this loop
            // enumerates, `idx` is that enumeration index, and the leading zero
            // indexes the array object itself.
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        array_type,
                        arr,
                        &[self.i64().const_int(0, false), idx],
                        "axp",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, *size)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        let mut args: Vec<inkwell::values::BasicMetadataValueEnum> = vec![
            names_ptr.as_pointer_value().into(),
            arr.into(),
            self.i64().const_int(sizes.len() as u64, false).into(),
        ];
        args.extend_from_slice(extra);
        self.rt_call_tensor(func, &args).map(Val::Tensor)
    }

    fn compile_program(&mut self, program: &Program) -> Result<(), CompileError> {
        // Functions compile lazily: each call site monomorphizes the
        // parameter-type signature it needs. Declarations are only indexed
        // here — nothing is generated for a function nobody calls.
        for stmt in &program.stmts {
            if let StmtKind::Fn(decl) = &stmt.kind {
                self.fn_decls
                    .insert(decl.name.name.clone(), (decl.clone(), false));
            }
        }
        // Layer declarations index the same way — lazily, compiled per
        // instantiation site (ADR 0004). Members are the non-`run` statements,
        // validated as plain `name = value` assignments when the constructor
        // compiles — exactly the oracle's split.
        for stmt in &program.stmts {
            if let StmtKind::Layer(decl) | StmtKind::Model(decl) = &stmt.kind {
                self.register_layer(decl)?;
            }
        }
        // `use galva.nn` — resolve like the interpreter: one shared search
        // (SPEC §15), one standard library per program. Exported functions
        // register as module-origin — they compile isolated from the caller's
        // globals.
        for stmt in &program.stmts {
            if let StmtKind::Use(path) = &stmt.kind {
                self.load_module(path)?;
            }
        }
        // Top-level statements become main.
        let main_type = self.i64().fn_type(&[], false);
        let main = self.module.add_function("main", main_type, None);
        let entry = self.context.append_basic_block(main, "entry");
        self.builder.position_at_end(entry);
        self.slots.clear();
        for stmt in &program.stmts {
            if matches!(
                stmt.kind,
                StmtKind::Fn(_) | StmtKind::Use(_) | StmtKind::Layer(_) | StmtKind::Model(_)
            ) {
                continue;
            }
            self.stmt(stmt)?;
        }
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        if !terminated {
            self.emit_drop_all_slots()?;
            let zero = self.i64().const_int(0, false);
            self.builder
                .build_return(Some(&zero))
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        Ok(())
    }

    /// LLVM's own verifier: invalid IR is a compile-time error in plain words,
    /// never a crash of the compiled program.
    fn verify(&self) -> Result<(), CompileError> {
        self.module.verify().map_err(|e| {
            if std::env::var("GALVA_DUMP_BAD_IR").is_ok() {
                eprintln!("{}", self.module.print_to_string().to_string());
            }
            CompileError::bare(format!(
                "internal compiler error — invalid IR: {}",
                e.to_string()
            ))
        })
    }

    /// Enter a block scope — variables created inside die at `end_scope`.
    fn begin_scope(&mut self) {
        self.scopes.push(Vec::new());
    }

    /// Leave a block scope: tensor handles of block-created variables are
    /// dropped right here (inside the block, so loops drop every iteration),
    /// and the names become undefined — the interpreter's exact semantics.
    fn end_scope(&mut self) -> Result<(), CompileError> {
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        let created = self.scopes.pop().unwrap_or_default();
        for name in created {
            if let Some((slot, ty)) = self.slots.get(&name).copied()
                && ty.is_runtime_object()
                && !terminated
            {
                // A return-terminated path already dropped every slot.
                let handle = self
                    .builder
                    .build_load(
                        self.context.ptr_type(inkwell::AddressSpace::default()),
                        slot,
                        "scope_exit",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                    .into_pointer_value();
                if ty == ScalarTy::Tensor || ty == ScalarTy::NoneTy {
                    // NoneTy slots at scope end are virtually always null
                    // (never resolved) — the runtime guards null drops.
                    self.emit_drop(handle)?;
                } else if ty == ScalarTy::Text {
                    self.emit_drop_str(handle)?;
                } else if ty == ScalarTy::Object
                    || matches!(ty, ScalarTy::LayerType(_) | ScalarTy::ClosureType(_))
                {
                    // Layer instances are the object store underneath (ADR 0004).
                    self.emit_drop_obj(handle)?;
                } else {
                    self.emit_drop_list(handle, ty)?;
                }
            }
            // else: a return already dropped every slot on this path.
            self.slots.remove(&name);
        }
        Ok(())
    }

    fn alloca(&mut self, name: &str, ty: ScalarTy) -> PointerValue<'ctx> {
        // Position at the very start of the function for a clean alloca —
        // good enough for a first slice; mem2reg cleans up later.
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let first = function.get_first_basic_block().expect("a body");
        let builder = self.context.create_builder();
        match first.get_first_instruction() {
            Some(instr) => builder.position_before(&instr),
            None => builder.position_at_end(first),
        }
        let llvm_ty: inkwell::types::BasicTypeEnum = match ty {
            ScalarTy::Int | ScalarTy::Bool => self.i64().into(),
            ScalarTy::Float => self.context.f64_type().into(),
            _ if ty.is_runtime_object() => self
                .context
                .ptr_type(inkwell::AddressSpace::default())
                .into(),
            other => unreachable!("no storage for {other:?}"),
        };
        let slot = builder
            .build_alloca(llvm_ty, name)
            .expect("alloca can always be built");
        self.slots.insert(name.to_string(), (slot, ty));
        slot
    }

    /// A temporary alloca that is not a user variable: it never enters the
    /// slots table, so scope-end and return-path drops never touch it. The
    /// ownership of whatever passes through belongs to the logic that built
    /// it — coalesce results transfer into the receiving variable exactly
    /// once, and dropping the temporary as well would double-free.
    fn temp_alloca(&self, name: &str, ty: ScalarTy) -> PointerValue<'ctx> {
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let first = function.get_first_basic_block().expect("a body");
        let builder = self.context.create_builder();
        match first.get_first_instruction() {
            Some(instr) => builder.position_before(&instr),
            None => builder.position_at_end(first),
        }
        let llvm_ty: inkwell::types::BasicTypeEnum = match ty {
            ScalarTy::Int | ScalarTy::Bool => self.i64().into(),
            ScalarTy::Float => self.context.f64_type().into(),
            _ if ty.is_runtime_object() => self
                .context
                .ptr_type(inkwell::AddressSpace::default())
                .into(),
            other => unreachable!("no storage for {other:?}"),
        };
        builder
            .build_alloca(llvm_ty, name)
            .expect("alloca can always be built")
    }

    fn block(&mut self, block: &Block) -> Result<(), CompileError> {
        for stmt in &block.stmts {
            let terminated = self
                .builder
                .get_insert_block()
                .and_then(|b| b.get_terminator())
                .is_some();
            if terminated {
                break;
            }
            self.stmt(stmt)?;
        }
        Ok(())
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<(), CompileError> {
        self.stmt_inner(stmt).map_err(|e| {
            if e.span.is_none() {
                CompileError {
                    message: e.message,
                    span: Some(stmt.span),
                }
            } else {
                e
            }
        })
    }

    fn stmt_inner(&mut self, stmt: &Stmt) -> Result<(), CompileError> {
        match &stmt.kind {
            StmtKind::Assign { targets, op, value } => {
                // Compound assignment desugars exactly like the oracle:
                // `x += v` is `x = x + v` through the same binary machinery —
                // never a silent plain assignment (SPEC §3: `+= -= *= /=`).
                let desugared;
                let value = if *op == galva_syntax::ast::AssignOp::Assign {
                    value
                } else {
                    let binop = match op {
                        galva_syntax::ast::AssignOp::Add => galva_syntax::ast::BinOp::Add,
                        galva_syntax::ast::AssignOp::Sub => galva_syntax::ast::BinOp::Sub,
                        galva_syntax::ast::AssignOp::Mul => galva_syntax::ast::BinOp::Mul,
                        galva_syntax::ast::AssignOp::Div => galva_syntax::ast::BinOp::Div,
                        galva_syntax::ast::AssignOp::Assign => unreachable!("handled above"),
                    };
                    desugared = galva_syntax::ast::Expr {
                        kind: ExprKind::Binary {
                            op: binop,
                            left: Box::new(targets[0].clone()),
                            right: Box::new(value.clone()),
                        },
                        span: value.span,
                    };
                    &desugared
                };
                let v = self.expr(value)?;
                if targets.len() != 1 {
                    return self.destructure_assign(targets, v);
                }
                if let ExprKind::Member { object, name } = &targets[0].kind {
                    // `mlp.up.w = …` — a member write from outside. The object
                    // expression loads (and thereby clones) the instance
                    // handle; writing goes into the one shared store, then
                    // the borrowed handle drops. Layer members must exist —
                    // the type is known at compile time, so a typo is a
                    // compile error where the oracle reports it at runtime.
                    let target_obj = self.expr(object)?;
                    let (instance, obj_shape) = match target_obj {
                        Val::Object(p, shape) => (p, Some(shape)),
                        Val::LayerInstance(p, _) => (p, None),
                        other => {
                            self.drop_value(other)?;
                            self.drop_value(v)?;
                            return err(
                                "cannot set a field on this — only objects and layers have fields",
                            );
                        }
                    };
                    if let Val::LayerInstance(_, lt) = target_obj {
                        let known = self
                            .layer_types
                            .get(lt)
                            .is_some_and(|t| t.members.iter().any(|(k, _)| k == &name.name));
                        if !known {
                            self.drop_value(v)?;
                            self.emit_drop_obj(instance)?;
                            return err(format!(
                                "this layer has no member or parameter `{}`",
                                name.name
                            ));
                        }
                    }
                    // The value was evaluated before the target on purpose —
                    // `c.w = c.w + x` reads the old member before writing.
                    self.emit_member_write(instance, &name.name, v)?;
                    self.emit_drop_obj(instance)?;
                    // A member write extends the object's compile-time shape:
                    // a new key registers, an existing one keeps its position
                    // and updates its type — the same reading order the store
                    // underneath already keeps. The extended shape binds where
                    // the object itself binds: plain variables in this scope.
                    if let Some(shape) = obj_shape {
                        let member_ty = match v {
                            Val::Int(_) => ScalarTy::Int,
                            Val::Float(_) => ScalarTy::Float,
                            Val::Bool(_) => ScalarTy::Bool,
                            Val::Tensor(_) => ScalarTy::Tensor,
                            Val::List(_, lty) => lty,
                            Val::Text(_) => ScalarTy::Text,
                            Val::Object(_, _) => ScalarTy::Object,
                            Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                            Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                            Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                            Val::Tokenizer(_) => ScalarTy::Tokenizer,
                            Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
                        };
                        let mut keys = self.obj_shapes.get(shape).cloned().unwrap_or_default();
                        if let Some(entry) = keys.iter_mut().find(|(k, _)| k == &name.name) {
                            entry.1 = member_ty;
                        } else {
                            keys.push((name.name.clone(), member_ty));
                        }
                        let extended = self.register_obj_shape(keys);
                        if let Val::Object(_, child) = v {
                            self.obj_nested_shapes
                                .insert((extended, name.name.clone()), child);
                        }
                        if let ExprKind::Ident(var) = &object.kind {
                            self.obj_var_shapes.insert(var.clone(), extended);
                            // A captured variable is the same binding through
                            // the store — its frozen shape must extend too,
                            // or reads after the write see the old members.
                            if let Some(entry) = self.store_backed.get_mut(var) {
                                entry.2 = Some(extended);
                            }
                        }
                    }
                    return Ok(());
                }
                if let ExprKind::Index { object, indices } = &targets[0].kind {
                    return self.index_assign(object, indices, v);
                }
                let ExprKind::Ident(name) = &targets[0].kind else {
                    return err("only plain variable assignment compiles for now");
                };
                // A captured variable writes the shared store — the closure
                // and this scope are one binding (ADR 0005).
                if let Some((store, _, _)) = self.store_backed.get(name.as_str()).copied() {
                    return self.emit_member_write(store, name, v);
                }
                // Inside `run`, assignment to a construction-environment
                // binding writes the member store — never a local. This is
                // what makes `w = descend(w, loss, lr)` train the model:
                // the optimizer's new tensor replaces the member, the
                // previous one drops exactly once inside the store (ADR 0004).
                if !self.slots.contains_key(name)
                    && !self.globals.contains_key(name)
                    && let Some((instance, lt)) = self.layer_ctx
                {
                    let is_member = self
                        .layer_types
                        .get(lt)
                        .is_some_and(|t| t.members.iter().any(|(k, _)| k == name));
                    if is_member {
                        // Inside `run`, assignment to a construction-environment
                        // binding writes the member store — never a local. This is
                        // what makes `w = descend(w, loss, lr)` train the model:
                        // the optimizer's new tensor replaces the member, the
                        // previous one drops exactly once inside the store (ADR 0004).
                        return self.emit_member_write(instance, name, v);
                    }
                }
                let mut ty = match v {
                    Val::Int(_) => ScalarTy::Int,
                    Val::Float(_) => ScalarTy::Float,
                    Val::Bool(_) => ScalarTy::Bool,
                    Val::Tensor(_) => ScalarTy::Tensor,
                    Val::List(_, lty) => lty,
                    Val::Text(_) => ScalarTy::Text,
                    Val::Object(_, _) => ScalarTy::Object,
                    Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                    Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                    Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                    Val::Tokenizer(_) => ScalarTy::Tokenizer,
                    Val::NoneLit => ScalarTy::NoneTy,
                    Val::Holey(_) => {
                        return err(
                            "copying a variable that is still none everywhere — assign it a value first",
                        );
                    }
                };
                // `preexisting` distinguishes reassignment from first assignment:
                // only a reassignment drops the slot's previous tensor handle —
                // a fresh alloca holds garbage that must never be dropped.
                //
                // Where the variable lives: the nearest existing binding is
                // written (the evaluator's rule) — a local slot if one exists,
                // else the global of the same name if there is one. First
                // assignments at the top level create globals, visible from
                // every function; first assignments anywhere else are local.
                let at_top_level = self.compiling.is_empty() && self.scopes.is_empty();
                let upgrade = matches!(self.slots.get(name), Some((_, ScalarTy::ListEmpty)))
                    && ty.is_list()
                    && self.slots.get(name).map(|(_, t)| *t) != Some(ty);
                if upgrade && let Some((slot, _)) = self.slots.get(name).copied() {
                    self.slots.insert(name.clone(), (slot, ty));
                    if self.globals.contains_key(name) {
                        self.globals.insert(name.clone(), (slot, ty));
                    }
                }
                if ty == ScalarTy::ListEmpty
                    && let Some((_, existing)) = self.slots.get(name)
                    && existing.is_list()
                    && *existing != ScalarTy::ListEmpty
                {
                    ty = *existing;
                }
                // Holey resolution: a variable born as `none` takes the type
                // of its first real value — runtime objects only, because the
                // slot is pointer-width and null-initalized.
                if ty != ScalarTy::NoneTy
                    && let Some((slot, existing)) = self.slots.get(name).copied()
                    && existing == ScalarTy::NoneTy
                {
                    if !ty.is_runtime_object() {
                        return err(format!(
                            "`{name}` was born none — it can only become a tensor, text, list or object in the compiled subset"
                        ));
                    }
                    self.slots.insert(name.clone(), (slot, ty));
                    if self.globals.contains_key(name) {
                        self.globals.insert(name.clone(), (slot, ty));
                    }
                }
                let (slot, preexisting) = match self.slots.get(name) {
                    Some((slot, existing)) => {
                        if *existing != ty {
                            return err(format!(
                                "`{name}` changes type — a variable keeps one type in the compiled subset"
                            ));
                        }
                        (*slot, true)
                    }
                    None => {
                        if self.isolation == 0
                            && let Some((gslot, existing)) = self.globals.get(name)
                        {
                            if *existing != ty {
                                return err(format!(
                                    "`{name}` changes type — a variable keeps one type in the compiled subset"
                                ));
                            }
                            // Writing through to the global — inside a function
                            // the slot is not in `slots`, so register it for
                            // the store path below without owning it.
                            (*gslot, true)
                        } else if at_top_level {
                            let gslot = self.create_global(name, ty);
                            self.globals.insert(name.clone(), (gslot, ty));
                            // Track in slots as well: main's end-of-frame drop
                            // covers tensor globals uniformly.
                            self.slots.insert(name.clone(), (gslot, ty));
                            (gslot, false)
                        } else {
                            if let Some(scope) = self.scopes.last_mut() {
                                scope.push(name.clone());
                            }
                            (self.alloca(name, ty), false)
                        }
                    }
                };
                if let Val::Object(_, shape) = v {
                    self.obj_var_shapes.insert(name.clone(), shape);
                }
                let raw: inkwell::values::BasicValueEnum = match v {
                    Val::Int(i) | Val::Bool(i) => i.into(),
                    Val::Float(f) => f.into(),
                    Val::Tensor(p) => p.into(),
                    Val::List(p, _) => p.into(),
                    Val::Text(p) => p.into(),
                    Val::Object(p, _)
                    | Val::LayerInstance(p, _)
                    | Val::Chain(p, _)
                    | Val::Closure(p, _)
                    | Val::Tokenizer(p) => p.into(),
                    Val::Holey(p) => p.into(),
                    Val::NoneLit => self
                        .context
                        .ptr_type(inkwell::AddressSpace::default())
                        .const_null()
                        .into(),
                };
                // Reassignment: the slot's previous runtime-object handle is
                // dropped — the ownership discipline that keeps loops flat.
                if ty.is_runtime_object() && preexisting {
                    // The slot was resolved above — local or global, it is the
                    // binding being reassigned and its previous handle dies.
                    let old = self
                        .builder
                        .build_load(
                            self.context.ptr_type(inkwell::AddressSpace::default()),
                            slot,
                            "old",
                        )
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                        .into_pointer_value();
                    if ty == ScalarTy::Tensor || ty == ScalarTy::NoneTy {
                        // NoneTy here is always none-over-pending: the handle
                        // is certainly null and the runtime drop guards null.
                        self.emit_drop(old)?;
                    } else if ty == ScalarTy::Text {
                        self.emit_drop_str(old)?;
                    } else if ty == ScalarTy::Object
                        || matches!(ty, ScalarTy::LayerType(_) | ScalarTy::ClosureType(_))
                    {
                        self.emit_drop_obj(old)?;
                    } else {
                        self.emit_drop_list(old, ty)?;
                    }
                }
                self.builder
                    .build_store(slot, raw)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(())
            }
            StmtKind::Const { name, value, .. } => {
                // Constness is enforced by the checker; in codegen a const is
                // a first assignment like any other.
                let v = self.expr(value)?;
                let ty = match v {
                    Val::Int(_) => ScalarTy::Int,
                    Val::Float(_) => ScalarTy::Float,
                    Val::Bool(_) => ScalarTy::Bool,
                    Val::Tensor(_) => ScalarTy::Tensor,
                    Val::List(_, lty) => lty,
                    Val::Text(_) => ScalarTy::Text,
                    Val::Object(_, _) => ScalarTy::Object,
                    Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                    Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                    Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                    Val::Tokenizer(_) => ScalarTy::Tokenizer,
                    Val::NoneLit => ScalarTy::NoneTy,
                    Val::Holey(_) => {
                        return err(
                            "a none-born variable cannot be copied before it holds a value",
                        );
                    }
                };
                let at_top_level = self.compiling.is_empty() && self.scopes.is_empty();
                if at_top_level {
                    let gslot = self.create_global(&name.name, ty);
                    self.globals.insert(name.name.clone(), (gslot, ty));
                    self.slots.insert(name.name.clone(), (gslot, ty));
                    let raw: inkwell::values::BasicValueEnum = match v {
                        Val::Int(i) | Val::Bool(i) => i.into(),
                        Val::Float(f) => f.into(),
                        Val::Tensor(p)
                        | Val::List(p, _)
                        | Val::Text(p)
                        | Val::Object(p, _)
                        | Val::LayerInstance(p, _)
                        | Val::Chain(p, _)
                        | Val::Closure(p, _)
                        | Val::Tokenizer(p)
                        | Val::Holey(p) => p.into(),
                        Val::NoneLit => self
                            .context
                            .ptr_type(inkwell::AddressSpace::default())
                            .const_null()
                            .into(),
                    };
                    self.builder
                        .build_store(gslot, raw)
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                } else {
                    if let Some(scope) = self.scopes.last_mut() {
                        scope.push(name.name.clone());
                    }
                    let slot = self.alloca(&name.name, ty);
                    self.slots.insert(name.name.clone(), (slot, ty));
                    if let Val::Object(_, shape) = v {
                        self.obj_var_shapes.insert(name.name.clone(), shape);
                    }
                    let raw: inkwell::values::BasicValueEnum = match v {
                        Val::Int(i) | Val::Bool(i) => i.into(),
                        Val::Float(f) => f.into(),
                        Val::Tensor(p)
                        | Val::List(p, _)
                        | Val::Text(p)
                        | Val::Object(p, _)
                        | Val::LayerInstance(p, _)
                        | Val::Chain(p, _)
                        | Val::Closure(p, _)
                        | Val::Tokenizer(p)
                        | Val::Holey(p) => p.into(),
                        Val::NoneLit => self
                            .context
                            .ptr_type(inkwell::AddressSpace::default())
                            .const_null()
                            .into(),
                    };
                    self.builder
                        .build_store(slot, raw)
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                }
                Ok(())
            }
            StmtKind::Expr(expr) => {
                self.expr(expr)?;
                Ok(())
            }
            StmtKind::Return(value) => {
                let v = match value {
                    Some(expr) => {
                        let v = self.expr(expr)?;
                        // The returned tensor handle is a fresh owned clone
                        // (loads clone, ops produce owned handles) — it
                        // transfers to the caller while the frame's own slots
                        // drop normally. No sharing, no exemption needed.
                        let ty = match v {
                            Val::Int(_) => ScalarTy::Int,
                            Val::Float(_) => ScalarTy::Float,
                            Val::Bool(_) => ScalarTy::Bool,
                            Val::Tensor(_) => ScalarTy::Tensor,
                            Val::List(_, lty) => lty,
                            Val::Text(_) => ScalarTy::Text,
                            Val::Object(_, _) => ScalarTy::Object,
                            Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                            Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                            Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                            Val::Tokenizer(_) => ScalarTy::Tokenizer,
                            Val::NoneLit => ScalarTy::NoneTy,
                            Val::Holey(_) => {
                                return err(
                                    "copying a variable that is still none everywhere — assign it a value first",
                                );
                            }
                        };
                        let shape = if let Val::Object(_, shape) = v {
                            Some(shape)
                        } else {
                            None
                        };
                        self.record_return_type(ty, shape)?;
                        self.marshal_out(v)?
                    }
                    None => {
                        self.record_return_type(ScalarTy::Int, None)?;
                        self.i64().const_int(0, false)
                    }
                };
                self.emit_drop_all_slots()?;
                self.builder
                    .build_return(Some(&v))
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(())
            }
            StmtKind::If {
                branches,
                else_body,
            } => {
                let function = self
                    .builder
                    .get_insert_block()
                    .and_then(|b| b.get_parent())
                    .expect("inside a function");
                let merge = self.context.append_basic_block(function, "if_merge");
                let else_block = else_body
                    .as_ref()
                    .map(|_| self.context.append_basic_block(function, "if_else"));
                let count = branches.len();
                // Tests for branches 1.. live in their own blocks; the first
                // test evaluates right where control arrives.
                let test_blocks: Vec<_> = (1..count)
                    .map(|i| {
                        self.context
                            .append_basic_block(function, &format!("if_test{i}"))
                    })
                    .collect();
                for (i, (cond, body)) in branches.iter().enumerate() {
                    let cond_v = self.expr(cond)?;
                    let as_truth = self.as_bool(cond_v)?;
                    let truthy = self.bool_bit(as_truth);
                    let then_block = self
                        .context
                        .append_basic_block(function, &format!("if_then{i}"));
                    let else_target = if i + 1 < count {
                        test_blocks[i] // index shift: test_blocks[0] is the test of branch 1
                    } else {
                        else_block.unwrap_or(merge)
                    };
                    self.builder
                        .build_conditional_branch(truthy, then_block, else_target)
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                    self.builder.position_at_end(then_block);
                    self.begin_scope();
                    self.block(body)?;
                    self.end_scope()?;
                    self.jump_unless_terminated(merge)?;
                    if i + 1 < count {
                        self.builder.position_at_end(test_blocks[i]);
                    }
                }
                if let (Some(else_body), Some(else_block)) = (else_body, else_block) {
                    self.builder.position_at_end(else_block);
                    self.begin_scope();
                    self.block(else_body)?;
                    self.end_scope()?;
                    self.jump_unless_terminated(merge)?;
                }
                self.builder.position_at_end(merge);
                Ok(())
            }
            StmtKind::For { vars, iter, body } => {
                self.begin_scope();
                if vars.len() != 1 {
                    self.end_scope()?;
                    return err("only one loop variable compiles for now");
                }
                let result = if matches!(&iter.kind, ExprKind::Range { .. }) {
                    self.for_range_loop(&vars[0].name, iter, body)
                } else {
                    self.for_list_loop(&vars[0].name, iter, body)
                };
                self.end_scope()?;
                result
            }
            StmtKind::Break => self.compile_loop_exit(true),
            StmtKind::Continue => self.compile_loop_exit(false),
            StmtKind::While { cond, body } => {
                let function = self
                    .builder
                    .get_insert_block()
                    .and_then(|b| b.get_parent())
                    .expect("inside a function");
                let cond_block = self.context.append_basic_block(function, "while_cond");
                let body_block = self.context.append_basic_block(function, "while_body");
                let after_block = self.context.append_basic_block(function, "while_after");
                // The hidden iteration counter of ADR 0006, zeroed once on
                // the entry path — never inside the loop itself.
                let counter_slot = self.temp_alloca("every_counter", ScalarTy::Int);
                self.builder
                    .build_store(counter_slot, self.i64().const_int(0, false))
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.builder
                    .build_unconditional_branch(cond_block)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

                self.builder.position_at_end(cond_block);
                let cond_v = self.expr(cond)?;
                let cond_b = self.as_bool(cond_v)?;
                let bit = self.bool_bit(cond_b);
                self.builder
                    .build_conditional_branch(bit, body_block, after_block)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

                let inc_block = self.context.append_basic_block(function, "while_inc");
                self.builder.position_at_end(body_block);
                let depth = self.scopes.len();
                self.loop_stack.push((after_block, inc_block, depth));
                self.loop_counters.push(counter_slot);
                self.begin_scope();
                self.block(body)?;
                self.end_scope()?;
                self.loop_stack.pop();
                self.loop_counters.pop();
                self.jump_unless_terminated(inc_block)?;
                self.builder.position_at_end(inc_block);
                let count_loaded = self
                    .builder
                    .build_load(self.i64(), counter_slot, "everycount")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                    .into_int_value();
                let count_next = self
                    .builder
                    .build_int_add(count_loaded, self.i64().const_int(1, false), "everynext")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.builder
                    .build_store(counter_slot, count_next)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.builder
                    .build_unconditional_branch(cond_block)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.builder.position_at_end(after_block);
                Ok(())
            }
            StmtKind::Every { period, body, .. } => {
                // ADR 0006: exactly `if counter % N == 0 { body }` against the
                // nearest enclosing loop's hidden counter — a compile error
                // outside loops, where the oracle can only fail at runtime.
                let Some(counter_slot) = self.loop_counters.last().copied() else {
                    return err("`every` needs an enclosing loop — there is no step counter here");
                };
                let period_v = self.expr(period)?;
                let n = self.as_int(period_v)?;
                let count = self
                    .builder
                    .build_load(self.i64(), counter_slot, "everycount")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                    .into_int_value();
                let rem = self
                    .builder
                    .build_int_signed_rem(count, n, "everyrem")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let fires = self
                    .builder
                    .build_int_compare(
                        IntPredicate::EQ,
                        rem,
                        self.i64().const_int(0, false),
                        "everyfires",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let function = self
                    .builder
                    .get_insert_block()
                    .and_then(|b| b.get_parent())
                    .expect("inside a function");
                let then_block = self.context.append_basic_block(function, "every_then");
                let merge = self.context.append_basic_block(function, "every_merge");
                self.builder
                    .build_conditional_branch(fires, then_block, merge)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.builder.position_at_end(then_block);
                self.begin_scope();
                self.block(body)?;
                self.end_scope()?;
                self.jump_unless_terminated(merge)?;
                self.builder.position_at_end(merge);
                Ok(())
            }
            other => err_at(
                stmt.span,
                format!("{} is not in the compiled subset yet", other.name()),
            ),
        }
    }

    /// Compile `break` / `continue`: drop every scope down to the loop-body
    /// scope (included) — the ownership invariant that lets `end_scope` skip
    /// terminated paths — then branch to the loop's target.
    fn compile_loop_exit(&mut self, is_break: bool) -> Result<(), CompileError> {
        let Some((break_bb, continue_bb, depth)) = self.loop_stack.last().copied() else {
            return err("break/continue outside of a loop");
        };
        let target = if is_break { break_bb } else { continue_bb };
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        // Collect first, innermost scope first — drops never interleave with
        // the bookkeeping they depend on.
        let mut to_drop: Vec<(PointerValue<'ctx>, ScalarTy)> = Vec::new();
        for scope in self.scopes[depth..].iter().rev() {
            for name in scope {
                if let Some((slot, ty)) = self.slots.get(name).copied()
                    && ty.is_runtime_object()
                {
                    to_drop.push((slot, ty));
                }
            }
        }
        for (slot, ty) in to_drop {
            let handle = self
                .builder
                .build_load(ptr_ty, slot, "loop_exit_drop")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                .into_pointer_value();
            if ty == ScalarTy::Tensor || ty == ScalarTy::NoneTy {
                self.emit_drop(handle)?;
            } else if ty == ScalarTy::Text {
                self.emit_drop_str(handle)?;
            } else if ty == ScalarTy::Object
                || matches!(ty, ScalarTy::LayerType(_) | ScalarTy::ClosureType(_))
            {
                self.emit_drop_obj(handle)?;
            } else {
                self.emit_drop_list(handle, ty)?;
            }
        }
        self.builder
            .build_unconditional_branch(target)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    fn jump_unless_terminated(
        &mut self,
        target: inkwell::basic_block::BasicBlock<'ctx>,
    ) -> Result<(), CompileError> {
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        if !terminated {
            self.builder
                .build_unconditional_branch(target)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        Ok(())
    }

    /// A module-level mutable cell for a top-level variable — visible from
    /// every function, zero-initialized until the first assignment runs.
    fn create_global(&mut self, name: &str, ty: ScalarTy) -> PointerValue<'ctx> {
        let llvm_ty: inkwell::types::BasicTypeEnum = match ty {
            ScalarTy::Int | ScalarTy::Bool => self.i64().into(),
            ScalarTy::Float => self.context.f64_type().into(),
            _ if ty.is_runtime_object() => self
                .context
                .ptr_type(inkwell::AddressSpace::default())
                .into(),
            other => unreachable!("no storage for {other:?}"),
        };
        let global = self
            .module
            .add_global(llvm_ty, None, &format!("galva_global_{name}"));
        match ty {
            ScalarTy::Int | ScalarTy::Bool => {
                global.set_initializer(&self.i64().const_zero());
            }
            ScalarTy::Float => {
                global.set_initializer(&self.context.f64_type().const_zero());
            }
            _ if ty.is_runtime_object() => {
                global.set_initializer(
                    &self
                        .context
                        .ptr_type(inkwell::AddressSpace::default())
                        .const_null(),
                );
            }
            other => unreachable!("no initializer for {other:?}"),
        }
        global.as_pointer_value()
    }

    /// Identifier resolution inside and outside layers: local slots win
    /// (they shadow, exactly like the oracle's scopes), then — while a `run`
    /// body compiles — construction-environment bindings read through the
    /// hidden instance's store.
    fn load_layered(&mut self, name: &str) -> Result<Val<'ctx>, CompileError> {
        // Captured variables read through the shared store — capture by
        // reference means the closure and this scope are the same binding.
        if let Some((store, ty, shape)) = self.store_backed.get(name).copied() {
            if ty == ScalarTy::Object {
                let Some(shape) = shape else {
                    return err("internal: object capture without its shape".to_string());
                };
                return self.emit_member_get_obj_shaped(store, name, shape);
            }
            return self.emit_member_get(store, name, ty);
        }
        if self.slots.contains_key(name) || self.globals.contains_key(name) {
            return self.load(name);
        }
        if let Some((instance, lt)) = self.layer_ctx {
            let member = self
                .layer_types
                .get(lt)
                .and_then(|t| t.members.iter().find(|(k, _)| k == name))
                .cloned();
            if let Some((_, ty)) = member {
                if ty == ScalarTy::Object {
                    return self.emit_member_get_obj(instance, name, lt);
                }
                return self.emit_member_get(instance, name, ty);
            }
        }
        self.load(name)
    }

    /// Write one member of a borrowed instance handle: the store clones
    /// reference values in and drops the replaced value exactly once, the
    /// caller's original drops right after — the same discipline as list
    /// pushes and object literals everywhere.
    fn emit_member_write(
        &mut self,
        instance: inkwell::values::PointerValue<'ctx>,
        key: &str,
        v: Val<'ctx>,
    ) -> Result<(), CompileError> {
        let (tag, aux) = match &v {
            Val::Int(_) | Val::Float(_) | Val::Bool(_) => (0u64, 0u64),
            Val::Tensor(_) => (1u64, 0u64),
            Val::List(_, lty) => (2u64, lty.elem_tag()),
            Val::Text(_) => (3u64, 0u64),
            Val::LayerInstance(_, _) => (4u64, 0u64),
            Val::Closure(_, _) => (4u64, 0u64),
            // A chain is the list runtime underneath — stored as a list of
            // object handles, its compile-time type lives in the members table.
            Val::Chain(_, _) => (2u64, 4u64),
            // Objects nest — the runtime store has one tag for object and
            // layer handles alike (ADR 0004); the shape is the reader's
            // compile-time business, never the store's.
            Val::Object(_, _) => (4u64, 0u64),
            Val::Tokenizer(_) | Val::NoneLit | Val::Holey(_) => {
                self.drop_value(v)?;
                return err("this value cannot be a layer member");
            }
        };
        let owned = match &v {
            Val::Tensor(p) => Some((*p, 1u8)),
            Val::Text(p) => Some((*p, 2u8)),
            Val::List(p, _) => Some((*p, 3u8)),
            Val::Chain(p, _) => Some((*p, 3u8)),
            Val::LayerInstance(p, _) => Some((*p, 4u8)),
            Val::Closure(p, _) => Some((*p, 4u8)),
            Val::Object(p, _) => Some((*p, 4u8)),
            _ => None,
        };
        let list_lty = match &v {
            Val::List(_, lty) => Some(*lty),
            Val::Chain(_, ct) => Some(ScalarTy::ChainType(*ct)),
            _ => None,
        };
        let key_cstr = self
            .builder
            .build_global_string_ptr(key, "lmwrite")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let word = self.marshal_out(v)?;
        let set_fn = self
            .module
            .get_function("galva_rt_obj_set")
            .expect("declared in the runtime");
        self.builder
            .build_call(
                set_fn,
                &[
                    instance.into(),
                    key_cstr.as_pointer_value().into(),
                    word.into(),
                    self.i64().const_int(tag, false).into(),
                    self.i64().const_int(aux, false).into(),
                ],
                "lmemwrite",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        if let Some((p, kind)) = owned {
            match kind {
                1 => self.emit_drop(p)?,
                2 => self.emit_drop_str(p)?,
                3 => self.emit_drop_list(p, list_lty.unwrap_or(ScalarTy::ListEmpty))?,
                _ => self.emit_drop_obj(p)?,
            }
        }
        Ok(())
    }

    /// Read one member of a borrowed instance handle — obj_get clones
    /// reference values out, so the result is owned by the caller while the
    /// instance itself is never dropped here.
    fn emit_member_get(
        &mut self,
        instance: inkwell::values::PointerValue<'ctx>,
        key: &str,
        ty: ScalarTy,
    ) -> Result<Val<'ctx>, CompileError> {
        let key_bytes = self
            .builder
            .build_global_string_ptr(key, "lmemkey")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let function = self
            .module
            .get_function("galva_rt_obj_get")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[instance.into(), key_bytes.as_pointer_value().into()],
                "lmemget",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("member read did not return a word — internal error");
        };
        if ty == ScalarTy::Object {
            return err(
                "internal: object members read through emit_member_get_obj — the shape is compile-time information",
            );
        }
        self.unmarshal_in(word, ty)
    }

    /// Read an object member of a layer: the shape is compile-time
    /// information ScalarTy::Object cannot carry, recovered from the
    /// constructor's registration — never guessed.
    fn emit_member_get_obj(
        &mut self,
        instance: inkwell::values::PointerValue<'ctx>,
        key: &str,
        lt: usize,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(shape) = self.obj_member_shapes.get(&(lt, key.to_string())).copied() else {
            return err(format!(
                "internal: object member `{key}` has no registered shape"
            ));
        };
        self.emit_member_get_obj_shaped(instance, key, shape)
    }

    /// Read an object member whose shape is already in hand — capture stores
    /// know it from the closure type, layer members from the registration.
    fn emit_member_get_obj_shaped(
        &mut self,
        instance: inkwell::values::PointerValue<'ctx>,
        key: &str,
        shape: usize,
    ) -> Result<Val<'ctx>, CompileError> {
        let key_bytes = self
            .builder
            .build_global_string_ptr(key, "omemkey")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let function = self
            .module
            .get_function("galva_rt_obj_get")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[instance.into(), key_bytes.as_pointer_value().into()],
                "omemget",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("member read did not return a word — internal error");
        };
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        Ok(Val::Object(
            self.builder
                .build_int_to_ptr(word, ptr_ty, "uo")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
            shape,
        ))
    }

    fn load(&self, name: &str) -> Result<Val<'ctx>, CompileError> {
        // Local slots first — then top-level globals, visible from every
        // function. Anything else is undefined, exactly the interpreter's rule.
        let visible_globals = if self.isolation > 0 {
            None
        } else {
            self.globals.get(name)
        };
        let (slot, ty) = self
            .slots
            .get(name)
            .or(visible_globals)
            .ok_or_else(|| {
                // A builtin named as a value is not "undefined" — it exists,
                // the compiled subset simply cannot pass it yet.
                if matches!(
                    name,
                    "print"
                        | "len"
                        | "train"
                        | "str"
                        | "int"
                        | "float"
                        | "abs"
                        | "sqrt"
                        | "exp"
                        | "log"
                        | "tanh"
                        | "relu"
                        | "sigmoid"
                        | "min"
                        | "max"
                        | "zeros"
                        | "ones"
                        | "randn"
                        | "weights"
                        | "full"
                        | "dot"
                        | "sum"
                        | "mean"
                        | "softmax"
                        | "argmax"
                        | "gather"
                        | "crossEntropy"
                        | "iota"
                        | "causalMask"
                        | "conv1d"
                        | "conv2d"
                        | "upsample"
                        | "trainTokenizer"
                        | "text"
                ) {
                    CompileError::bare(format!(
                        "`{name}` is a builtin — passing builtins as values is not in the compiled subset yet; wrap it in a lambda instead"
                    ))
                } else {
                    CompileError::bare(format!("`{name}` is not defined here"))
                }
            })?;
        let (slot, ty) = (*slot, *ty);
        let (slot, ty) = (&slot, &ty);
        let loaded = match ty {
            ScalarTy::Int => self
                .builder
                .build_load(self.i64(), *slot, name)
                .map(|v| Val::Int(v.into_int_value())),
            ScalarTy::Bool => self
                .builder
                .build_load(self.i64(), *slot, name)
                .map(|v| Val::Bool(v.into_int_value())),
            ScalarTy::Float => self
                .builder
                .build_load(self.context.f64_type(), *slot, name)
                .map(|v| Val::Float(v.into_float_value())),
            ScalarTy::Tensor => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Tensor(v.into_pointer_value())),
            ScalarTy::Text => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Text(v.into_pointer_value())),
            ScalarTy::Object => {
                let shape = self.obj_var_shapes.get(name).copied().unwrap_or(0);
                self.builder
                    .build_load(
                        self.context.ptr_type(inkwell::AddressSpace::default()),
                        *slot,
                        name,
                    )
                    .map(|v| Val::Object(v.into_pointer_value(), shape))
            }
            ScalarTy::LayerType(lt) => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::LayerInstance(v.into_pointer_value(), *lt)),
            other if other.is_list() => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::List(v.into_pointer_value(), *ty)),
            ScalarTy::NoneTy => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Holey(v.into_pointer_value())),
            ScalarTy::ChainType(ct) => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Chain(v.into_pointer_value(), *ct)),
            ScalarTy::ClosureType(ct) => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Closure(v.into_pointer_value(), *ct)),
            ScalarTy::Tokenizer => self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    *slot,
                    name,
                )
                .map(|v| Val::Tokenizer(v.into_pointer_value())),
            other => unreachable!("no load for {other:?}"),
        };
        // Loading a tensor clones its handle — every compiled value owns its
        // handle, so dropping after use is always correct.
        let loaded = match (ty, loaded) {
            (ScalarTy::Tensor, Ok(Val::Tensor(p))) => self.emit_clone(p).map(Val::Tensor),
            (_, Ok(Val::List(p, lty))) if ty.is_list() => self
                .rt_call_tensor("galva_rt_list_clone", &[p.into()])
                .map(|c| Val::List(c, lty)),
            (ScalarTy::Text, Ok(Val::Text(p))) => self
                .rt_call_tensor("galva_rt_str_clone", &[p.into()])
                .map(Val::Text),
            (ScalarTy::Object, Ok(Val::Object(p, shape))) => self
                .rt_call_tensor("galva_rt_obj_clone", &[p.into()])
                .map(|c| Val::Object(c, shape)),
            (ScalarTy::LayerType(lt), Ok(Val::LayerInstance(p, _))) => self
                .rt_call_tensor("galva_rt_obj_clone", &[p.into()])
                .map(|c| Val::LayerInstance(c, *lt)),
            (ScalarTy::ChainType(ct), Ok(Val::Chain(p, _))) => self
                .rt_call_tensor("galva_rt_list_clone", &[p.into()])
                .map(|c| Val::Chain(c, *ct)),
            (ScalarTy::ClosureType(ct), Ok(Val::Closure(p, _))) => self
                .rt_call_tensor("galva_rt_obj_clone", &[p.into()])
                .map(|c| Val::Closure(c, *ct)),
            (ScalarTy::Tokenizer, Ok(Val::Tokenizer(p))) => self
                .rt_call_tensor("galva_rt_tokenizer_clone", &[p.into()])
                .map(Val::Tokenizer),
            (_, other) => other.map_err(|e| CompileError::bare(format!("builder error: {e}"))),
        };
        loaded.map_err(|e| CompileError::bare(format!("builder error: {e}")))
    }

    /// Int extraction for the integer-only machinery (ranges, function calls).
    fn as_int(&self, value: Val<'ctx>) -> Result<IntValue<'ctx>, CompileError> {
        match value {
            Val::Int(i) => Ok(i),
            Val::Bool(_) => err(
                "a boolean is not an integer — the compiled subset keeps them distinct, like the interpreter",
            ),
            Val::Float(_) => err("expected an integer here, found a float"),
            Val::Tensor(_) => err("expected an integer here, found a tensor"),
            Val::List(_, _) => err("expected an integer here, found a list"),
            Val::Text(_) => err("expected an integer here, found a string"),
            Val::Object(_, _) => err("expected an integer here, found an object"),
            Val::LayerInstance(_, _) => err("expected an integer here, found a layer instance"),
            Val::Chain(_, _) => err("expected an integer here, found a chain"),
            Val::Closure(_, _) => err("expected an integer here, found a closure"),
            Val::Tokenizer(_) => err("expected an integer here, found a tokenizer"),
            Val::NoneLit | Val::Holey(_) => err("expected an integer here, found none"),
        }
    }

    /// Strict truthiness: `if`/`and`/`or` demand a real boolean, exactly like
    /// the interpreter — Galva does not guess truthiness.
    fn as_bool(&self, value: Val<'ctx>) -> Result<IntValue<'ctx>, CompileError> {
        match value {
            Val::Bool(b) => Ok(b),
            Val::Int(_) => {
                err("expected true or false here, but found int — Galva does not guess truthiness")
            }
            Val::Float(_) => err(
                "expected true or false here, but found float — Galva does not guess truthiness",
            ),
            Val::Tensor(_) => err(
                "expected true or false here, but found a tensor — Galva does not guess truthiness",
            ),
            Val::List(_, _) => err(
                "expected true or false here, but found a list — Galva does not guess truthiness",
            ),
            Val::Text(_) => err(
                "expected true or false here, but found a string — Galva does not guess truthiness",
            ),
            Val::LayerInstance(_, _) => err(
                "expected true or false here, but found a layer instance — Galva does not guess truthiness",
            ),
            Val::Chain(_, _) => err(
                "expected true or false here, but found a chain — Galva does not guess truthiness",
            ),
            Val::Tokenizer(_) => err(
                "expected true or false here, but found a tokenizer — Galva does not guess truthiness",
            ),
            Val::Closure(_, _) => err(
                "expected true or false here, but found a closure — Galva does not guess truthiness",
            ),
            Val::Object(_, _) => err(
                "expected true or false here, but found an object — Galva does not guess truthiness",
            ),
            Val::NoneLit | Val::Holey(_) => {
                err("expected true or false here, but found none — Galva does not guess truthiness")
            }
        }
    }

    /// The i1 bit of a validated i64 boolean — for conditional branches.
    fn bool_bit(&self, value: IntValue<'ctx>) -> IntValue<'ctx> {
        self.builder
            .build_int_compare(
                IntPredicate::NE,
                value,
                self.i64().const_int(0, false),
                "truthy",
            )
            .expect("comparison can always be built")
    }

    fn expr(&mut self, expr: &Expr) -> Result<Val<'ctx>, CompileError> {
        self.expr_inner(expr).map_err(|e| {
            // The deep funnel: an error that knows its tighter span keeps it —
            // a bare error from anywhere below learns at least which
            // expression it happened inside.
            if e.span.is_none() {
                CompileError {
                    message: e.message,
                    span: Some(expr.span),
                }
            } else {
                e
            }
        })
    }

    fn expr_inner(&mut self, expr: &Expr) -> Result<Val<'ctx>, CompileError> {
        match &expr.kind {
            ExprKind::Int(raw) => {
                let cleaned: String = raw.chars().filter(|c| *c != '_').collect();
                let value = if let Some(hex) = cleaned.strip_prefix("0x") {
                    i64::from_str_radix(hex, 16)
                } else {
                    cleaned.parse::<i64>()
                };
                match value {
                    Ok(v) => Ok(Val::Int(self.i64().const_int(v as u64, true))),
                    Err(_) => err(format!("`{raw}` does not fit in a 64-bit integer")),
                }
            }
            ExprKind::Float(raw) => {
                let cleaned: String = raw.chars().filter(|c| *c != '_').collect();
                match cleaned.parse::<f64>() {
                    Ok(v) => Ok(Val::Float(self.context.f64_type().const_float(v))),
                    Err(_) => err(format!("`{raw}` is not a valid float")),
                }
            }
            ExprKind::Bool(b) => Ok(Val::Bool(self.i64().const_int(*b as u64, false))),
            ExprKind::Ident(name) => self.load_layered(name),
            ExprKind::Unary { op, operand } => {
                let v = self.expr(operand)?;
                match (op, v) {
                    (UnOp::Neg, Val::Int(i)) => self
                        .builder
                        .build_int_neg(i, "neg")
                        .map(Val::Int)
                        .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
                    (UnOp::Neg, Val::Float(f)) => self
                        .builder
                        .build_float_neg(f, "neg")
                        .map(Val::Float)
                        .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
                    (UnOp::Neg, Val::NoneLit | Val::Holey(_)) => err("cannot negate none"),
                    (UnOp::Not, Val::NoneLit | Val::Holey(_)) => {
                        err("`not` needs true or false — found none")
                    }
                    (UnOp::Not, Val::Bool(b)) => {
                        let truthy = self.bool_bit(b);
                        let flipped = self
                            .builder
                            .build_not(truthy, "not")
                            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                        self.builder
                            .build_int_z_extend(flipped, self.i64(), "not64")
                            .map(Val::Bool)
                            .map_err(|e| CompileError::bare(format!("builder error: {e}")))
                    }
                    (UnOp::Not, _) => {
                        err("`not` expects true or false — Galva does not guess truthiness")
                    }
                    (UnOp::Neg, Val::Bool(_)) => err(
                        "negating a boolean is not in the compiled subset — booleans are their own type",
                    ),
                    (UnOp::Neg, Val::Tensor(h)) => {
                        let result = self.rt_call_tensor("galva_rt_neg", &[h.into()]);
                        self.emit_drop(h)?;
                        result.map(Val::Tensor)
                    }
                    (UnOp::Neg, Val::List(_, _)) => {
                        err("negating a list is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::Text(_)) => {
                        err("negating a string is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::LayerInstance(_, _)) => {
                        err("negating a layer instance is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::Chain(_, _)) => {
                        err("negating a chain is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::Closure(_, _)) => {
                        err("negating a closure is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::Tokenizer(_)) => {
                        err("negating a tokenizer is not in the compiled subset")
                    }
                    (UnOp::Neg, Val::Object(_, _)) => {
                        err("negating an object is not in the compiled subset")
                    }
                }
            }
            ExprKind::Binary { op, left, right } => {
                match op {
                    BinOp::And => return self.lazy_and(left, right).map(Val::Bool),
                    BinOp::Or => return self.lazy_or(left, right).map(Val::Bool),
                    BinOp::NullCoalesce => return self.null_coalesce(left, right),
                    BinOp::Pipe => {
                        if let ExprKind::Ident(name) = &right.kind {
                            // The pipe flows through any callable — a plain
                            // function, a layer instance, or a chain — exactly
                            // the oracle's `x -> embed -> blocks -> norm`.
                            let piped_layer = self
                                .slots
                                .get(name.as_str())
                                .or_else(|| self.globals.get(name.as_str()))
                                .map(|(_, ty)| *ty)
                                .or_else(|| {
                                    let (_, outer_lt) = self.layer_ctx?;
                                    Some(
                                        self.layer_types
                                            .get(outer_lt)?
                                            .members
                                            .iter()
                                            .find(|(k, _)| k == name.as_str())?
                                            .1,
                                    )
                                });
                            match piped_layer {
                                Some(ScalarTy::LayerType(lt)) => {
                                    let instance_val = self.load_layered(name)?;
                                    let Val::LayerInstance(instance, _) = instance_val else {
                                        return err(
                                            "internal: layer slot did not hold an instance"
                                                .to_string(),
                                        );
                                    };
                                    let arg = self.expr(left)?;
                                    return self.call_layer_run(instance, lt, vec![(None, arg)]);
                                }
                                Some(ScalarTy::ChainType(ct)) => {
                                    let chain_val = self.load_layered(name)?;
                                    let Val::Chain(chain_ptr, _) = chain_val else {
                                        return err(
                                            "internal: chain slot did not hold a chain".to_string()
                                        );
                                    };
                                    let arg = self.expr(left)?;
                                    return self.invoke_chain(chain_ptr, ct, arg);
                                }
                                _ => {
                                    let arg = self.expr(left)?;
                                    return self.call_function_typed(name, vec![(None, arg)]);
                                }
                            }
                        }
                        return err("the right side of `->` must be a plain function name for now");
                    }
                    _ => {}
                }
                let l = self.expr(left)?;
                let r = self.expr(right)?;
                self.binary(op, l, r)
            }
            ExprKind::Call { callee, args, .. } => {
                if let ExprKind::Ident(name) = &callee.kind {
                    // User bindings shadow builtins, exactly like the oracle:
                    // a program (or the std) that defines `weights` wins over
                    // the constructor everywhere the binding is visible.
                    let user_defined = self.fn_decls.contains_key(name.as_str());
                    if name == "print" && !user_defined {
                        return self.emit_print(args).map(Val::Int);
                    }
                    if !user_defined
                        && matches!(
                            name.as_str(),
                            "zeros" | "ones" | "randn" | "weights" | "full"
                        )
                    {
                        return self.tensor_constructor(name, args);
                    }
                    if !user_defined && matches!(name.as_str(), "dot" | "sum" | "mean") {
                        return self.tensor_axis_op(name, args);
                    }
                    if !user_defined
                        && matches!(
                            name.as_str(),
                            "sqrt" | "exp" | "log" | "tanh" | "relu" | "sigmoid" | "sin" | "cos" | "abs"
                        )
                    {
                        return self.math_unary(name, args);
                    }
                    if name == "adamFused" && !user_defined {
                        return self.adam_fused_call(args, expr.span);
                    }
                    if !user_defined
                        && matches!(
                            name.as_str(),
                            "softmax"
                                | "argmax"
                                | "gather"
                                | "crossEntropy"
                                | "iota"
                                | "causalMask"
                                | "conv1d"
                                | "conv2d"
                                | "upsample"
                                | "concat"
                        )
                    {
                        return self.tensor_vocab_call(name, args);
                    }
                    if name == "train" && !user_defined {
                        return self.train_call(args, expr.span);
                    }
                    if !user_defined && matches!(name.as_str(), "int" | "float") {
                        return self.scalar_convert(name, args);
                    }
                    if name == "len" {
                        return self.len_call(args);
                    }
                    if name == "charTokens" {
                        return self.char_tokens_call(args);
                    }
                    if name == "trainTokenizer" {
                        return self.train_tokenizer_call(args);
                    }
                    if name == "text" {
                        return self.text_corpus_call(args);
                    }
                    if name == "idxImages" || name == "idxLabels" {
                        return self.idx_call(name, args);
                    }
                    if name == "images" && !user_defined {
                        return self.images_call(args);
                    }
                    if name == "audio" && !user_defined {
                        if args.len() != 1 {
                            return err("`audio` needs a file path, directory or glob");
                        }
                        let v = self.expr(&args[0].value)?;
                        let Val::Text(path) = v else {
                            self.drop_value(v)?;
                            return err("`audio` needs a file path, directory or glob");
                        };
                        let result = self.rt_call_tensor("galva_rt_audio", &[path.into()]);
                        self.emit_drop_str(path)?;
                        return result.map(Val::Tensor);
                    }
                    if name == "spectrogram" && !user_defined {
                        return self.spectrogram_call(args);
                    }
                    if name == "melSpectrogram" && !user_defined {
                        return self.mel_spectrogram_call(args);
                    }
                    if name == "accuracy" {
                        return self.accuracy_call(args);
                    }
                    if name == "detokenize" {
                        return self.detokenize_call(args);
                    }
                    if name == "tensor" {
                        return self.tensor_from_data_call(args);
                    }
                    // Calling a layer instance — `lin(x)` dispatches to the
                    // layer's `run` with the instance as the hidden first word.
                    let callee_layer = self
                        .slots
                        .get(name.as_str())
                        .or_else(|| self.globals.get(name.as_str()))
                        .and_then(|(_, ty)| {
                            if let ScalarTy::LayerType(lt) = ty {
                                Some(*lt)
                            } else {
                                None
                            }
                        })
                        .or_else(|| {
                            // Inside `run`, a member that is itself a layer
                            // instance calls the same way — composition.
                            let (_, outer_lt) = self.layer_ctx?;
                            let member_ty = self
                                .layer_types
                                .get(outer_lt)?
                                .members
                                .iter()
                                .find(|(k, _)| k == name.as_str())?
                                .1;
                            if let ScalarTy::LayerType(lt) = member_ty {
                                Some(lt)
                            } else {
                                None
                            }
                        });
                    let callee_chain = self
                        .slots
                        .get(name.as_str())
                        .or_else(|| self.globals.get(name.as_str()))
                        .and_then(|(_, ty)| {
                            if let ScalarTy::ChainType(ct) = ty {
                                Some(*ct)
                            } else {
                                None
                            }
                        })
                        .or_else(|| {
                            let (_, outer_lt) = self.layer_ctx?;
                            let member_ty = self
                                .layer_types
                                .get(outer_lt)?
                                .members
                                .iter()
                                .find(|(k, _)| k == name.as_str())?
                                .1;
                            if let ScalarTy::ChainType(ct) = member_ty {
                                Some(ct)
                            } else {
                                None
                            }
                        });
                    let callee_closure = self
                        .slots
                        .get(name.as_str())
                        .or_else(|| self.globals.get(name.as_str()))
                        .and_then(|(_, ty)| {
                            if let ScalarTy::ClosureType(ct) = ty {
                                Some(*ct)
                            } else {
                                None
                            }
                        });
                    if let Some(ct) = callee_closure {
                        let closure_val = self.load_layered(name)?;
                        let Val::Closure(store, _) = closure_val else {
                            return err("internal: closure slot did not hold a closure".to_string());
                        };
                        let mut values = Vec::new();
                        for arg in args {
                            let arg_name = arg.name.as_ref().map(|i| i.name.clone());
                            values.push((arg_name, self.expr(&arg.value)?));
                        }
                        return self.call_closure_typed(store, ct, values);
                    }
                    if let Some(ct) = callee_chain {
                        let chain_val = self.load_layered(name)?;
                        if args.len() != 1 || args[0].name.is_some() {
                            self.drop_value(chain_val)?;
                            return err(
                                "a chain takes exactly one input — the value flowing through",
                            );
                        }
                        let input = self.expr(&args[0].value)?;
                        let chain_ptr = match chain_val {
                            Val::Chain(p, _) => p,
                            other => {
                                self.drop_value(other)?;
                                self.drop_value(input)?;
                                return err("internal: chain callee did not load as a chain");
                            }
                        };
                        return self.invoke_chain(chain_ptr, ct, input);
                    }
                    if let Some(lt) = callee_layer {
                        let instance_val = self.load_layered(name)?;
                        let Val::LayerInstance(instance, _) = instance_val else {
                            return err("internal: layer slot did not hold an instance".to_string());
                        };
                        let mut values = Vec::new();
                        for arg in args {
                            let arg_name = arg.name.as_ref().map(|i| i.name.clone());
                            values.push((arg_name, self.expr(&arg.value)?));
                        }
                        return self.call_layer_run(instance, lt, values);
                    }
                    if self.layer_decls.contains_key(name.as_str()) {
                        let mut values = Vec::new();
                        for arg in args {
                            let arg_name = arg.name.as_ref().map(|i| i.name.clone());
                            values.push((arg_name, self.expr(&arg.value)?));
                        }
                        return self.instantiate_layer(name, values);
                    }
                    let mut values = Vec::new();
                    for arg in args {
                        let arg_name = arg.name.as_ref().map(|i| i.name.clone());
                        values.push((arg_name, self.expr(&arg.value)?));
                    }
                    return self.call_function_typed(name, values);
                }
                if let ExprKind::Member { object, name } = &callee.kind {
                    // `xs.push(v)` is a list method — everything else with a
                    // receiver goes to the tensor machinery.
                    if name.name == "push" {
                        return self.list_push_call(object, args);
                    }
                    return self.tensor_method_call(object, &name.name, args);
                }
                err("only direct function calls compile for now")
            }
            ExprKind::Member { object, name } => self.member_read(object, &name.name),
            ExprKind::Text(text) => self.text_literal(text),
            ExprKind::TextInterp(parts) => self.text_interp(parts),
            ExprKind::List(entries) => self.list_literal(entries),
            ExprKind::Object(entries) => self.object_literal(entries),
            ExprKind::Lambda { params, body } => self.compile_lambda(params, body),
            ExprKind::Index { object, indices } => self.list_index(object, indices),
            ExprKind::Repeat { count, var, body } => self.compile_repeat(count, var, body),
            ExprKind::Unit {
                amount,
                unit,
                is_float: _,
            } => {
                let cleaned: String = amount.chars().filter(|c| *c != '_').collect();
                let value = cleaned
                    .parse::<f64>()
                    .map_err(|_| CompileError::bare(format!("`{amount}` is not a valid number")))?;
                match galva_syntax::units::parse_unit(unit) {
                    Some((_, scale)) => Ok(Val::Float(
                        self.context.f64_type().const_float(value * scale),
                    )),
                    None => err_at(
                        expr.span,
                        format!(
                            "`{unit}` is not a known unit — this should have been caught at check time"
                        ),
                    ),
                }
            }
            ExprKind::NoneLit => Ok(Val::NoneLit),
            other => err_at(
                expr.span,
                format!("{} is not in the compiled subset yet", other.name()),
            ),
        }
    }

    /// Arithmetic with at least one tensor operand. Scalars are wrapped by
    /// the runtime; both input handles are consumed (dropped after the call)
    /// because loads/ops always produce owned handles.
    fn tensor_binary(
        &mut self,
        op: &BinOp,
        l: Val<'ctx>,
        r: Val<'ctx>,
    ) -> Result<Val<'ctx>, CompileError> {
        if matches!(op, BinOp::Pow) {
            // The evaluator's two own rules: tensor ** scalar raises
            // elementwise, scalar ** tensor exponentiates elementwise —
            // tensor ** tensor is rejected in words, exactly as the oracle
            // rejects it.
            let as_f64 = |v: Val<'ctx>,
                          me: &mut Self|
             -> Result<inkwell::values::FloatValue<'ctx>, CompileError> {
                match v {
                    Val::Int(i) => me
                        .builder
                        .build_signed_int_to_float(i, me.context.f64_type(), "powc")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
                    Val::Float(f) => Ok(f),
                    other => {
                        me.drop_value(other)?;
                        err("a tensor power needs a number on the scalar side".to_string())
                    }
                }
            };
            if matches!(r, Val::Tensor(_)) {
                if matches!(l, Val::Tensor(_)) {
                    self.drop_value(l)?;
                    self.drop_value(r)?;
                    return err(
                        "tensor ** tensor is not in the compiled subset — raise to a scalar power",
                    );
                }
                let base = as_f64(l, self)?;
                let exponent = self.as_tensor_handle(r)?;
                let result =
                    self.rt_call_tensor("galva_rt_pow_base", &[base.into(), exponent.into()]);
                self.emit_drop(exponent)?;
                return result.map(Val::Tensor);
            }
            let base = self.as_tensor_handle(l)?;
            let exp = match r {
                Val::Int(i) => self
                    .builder
                    .build_signed_int_to_float(i, self.context.f64_type(), "powexp")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                Val::Float(f) => f,
                _ => {
                    self.emit_drop(base)?;
                    return err("a tensor exponent must be a number");
                }
            };
            let result = self.rt_call_tensor("galva_rt_pow_const", &[base.into(), exp.into()]);
            self.emit_drop(base)?;
            return result.map(Val::Tensor);
        }
        let rt = match op {
            BinOp::Add => "galva_rt_add",
            BinOp::Sub => "galva_rt_sub",
            BinOp::Mul => "galva_rt_mul",
            BinOp::Div => "galva_rt_div",
            BinOp::Lt => "galva_rt_cmp_lt",
            BinOp::LtEq => "galva_rt_cmp_lt_eq",
            BinOp::Gt => "galva_rt_cmp_gt",
            BinOp::GtEq => "galva_rt_cmp_gt_eq",
            BinOp::Eq => "galva_rt_cmp_eq",
            BinOp::NotEq => "galva_rt_cmp_not_eq",
            other => {
                return err(format!(
                    "this tensor operator is not in the compiled subset yet: {other:?}"
                ));
            }
        };
        let lh = self.as_tensor_handle(l)?;
        let rh = self.as_tensor_handle(r)?;
        let result = self.rt_call_tensor(rt, &[lh.into(), rh.into()]);
        // Consumption: both operand handles are dropped right after the call —
        // the runtime only borrowed them.
        self.emit_drop(lh)?;
        self.emit_drop(rh)?;
        result.map(Val::Tensor)
    }

    /// A tensor handle for the runtime — scalars are wrapped automatically.
    fn as_tensor_handle(&mut self, value: Val<'ctx>) -> Result<PointerValue<'ctx>, CompileError> {
        match value {
            Val::Tensor(p) => Ok(p),
            Val::Int(i) => {
                let f = self
                    .builder
                    .build_signed_int_to_float(i, self.context.f64_type(), "tosc")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.rt_call_tensor("galva_rt_scalar", &[f.into()])
            }
            Val::Float(f) => self.rt_call_tensor("galva_rt_scalar", &[f.into()]),
            Val::Bool(_) => err("a boolean cannot become a tensor"),
            Val::List(_, _) => err("a list cannot become a tensor"),
            Val::Text(_) => err("a string cannot become a tensor"),
            Val::Object(_, _) => err("an object cannot become a tensor"),
            Val::LayerInstance(_, _) => err("a layer instance cannot become a tensor"),
            Val::Chain(_, _) => err("a chain cannot become a tensor"),
            Val::Closure(_, _) => err("a closure cannot become a tensor"),
            Val::Tokenizer(_) => err("a tokenizer cannot become a tensor"),
            Val::NoneLit | Val::Holey(_) => err("none cannot become a tensor"),
        }
    }

    /// Arithmetic and comparison with per-type dispatch. Mixed int/float is a
    /// hard error in this slice — never a silent conversion.
    fn binary(
        &mut self,
        op: &BinOp,
        l: Val<'ctx>,
        r: Val<'ctx>,
    ) -> Result<Val<'ctx>, CompileError> {
        // Equality involving `none` intercepts before any typed dispatch —
        // the oracle's rule: none equals none and nothing else.
        if matches!(op, BinOp::Eq | BinOp::NotEq)
            && (matches!(l, Val::NoneLit | Val::Holey(_))
                || matches!(r, Val::NoneLit | Val::Holey(_)))
        {
            return self
                .eq_with_none(matches!(op, BinOp::Eq), l, r)
                .map(Val::Bool);
        }
        match (l, r) {
            (Val::Int(li), Val::Int(ri)) => self.int_binary(op, li, ri),
            (Val::Float(lf), Val::Float(rf)) => self.float_binary(op, lf, rf),
            // Mixed scalar arithmetic coerces the integer — the evaluator's
            // `as_float` rule, never a silent divergence.
            (Val::Int(li), Val::Float(rf)) => {
                let lf = self
                    .builder
                    .build_signed_int_to_float(li, self.context.f64_type(), "coerce")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.float_binary(op, lf, rf)
            }
            (Val::Float(lf), Val::Int(ri)) => {
                let rf = self
                    .builder
                    .build_signed_int_to_float(ri, self.context.f64_type(), "coerce")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.float_binary(op, lf, rf)
            }
            (Val::Text(a), Val::Text(b)) if matches!(op, BinOp::Add) => {
                let function = self
                    .module
                    .get_function("galva_rt_str_concat")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[a.into(), b.into()], "strcat")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_str(a)?;
                self.emit_drop_str(b)?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                        Ok(Val::Text(p))
                    }
                    _ => err("string concatenation did not return a handle — internal error"),
                }
            }
            (Val::Tensor(_), _) | (_, Val::Tensor(_)) => self.tensor_binary(op, l, r),
            (Val::Bool(_), _) | (_, Val::Bool(_)) => err(
                "arithmetic on booleans is not in the compiled subset — booleans are their own type",
            ),
            _ => err("arithmetic on lists is not in the compiled subset"),
        }
    }

    fn int_binary(
        &mut self,
        op: &BinOp,
        l: IntValue<'ctx>,
        r: IntValue<'ctx>,
    ) -> Result<Val<'ctx>, CompileError> {
        let build = |f: &dyn Fn(
            &Builder<'ctx>,
        )
            -> Result<IntValue<'ctx>, inkwell::builder::BuilderError>| {
            f(&self.builder).map_err(|e| CompileError::bare(format!("builder error: {e}")))
        };
        match op {
            BinOp::Add => build(&|b| b.build_int_add(l, r, "add")).map(Val::Int),
            BinOp::Sub => build(&|b| b.build_int_sub(l, r, "sub")).map(Val::Int),
            BinOp::Mul => build(&|b| b.build_int_mul(l, r, "mul")).map(Val::Int),
            BinOp::Div => build(&|b| b.build_int_signed_div(l, r, "div")).map(Val::Int),
            BinOp::Mod => build(&|b| b.build_int_signed_rem(l, r, "mod")).map(Val::Int),
            BinOp::Pow => {
                let function = self
                    .module
                    .get_function("galva_rt_powi")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[l.into(), r.into()], "powi")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::IntValue(v)) => {
                        Ok(Val::Int(v))
                    }
                    _ => err("`powi` did not return an integer"),
                }
            }
            BinOp::Eq => self.compare(IntPredicate::EQ, l, r).map(Val::Bool),
            BinOp::NotEq => self.compare(IntPredicate::NE, l, r).map(Val::Bool),
            BinOp::Lt => self.compare(IntPredicate::SLT, l, r).map(Val::Bool),
            BinOp::LtEq => self.compare(IntPredicate::SLE, l, r).map(Val::Bool),
            BinOp::Gt => self.compare(IntPredicate::SGT, l, r).map(Val::Bool),
            BinOp::GtEq => self.compare(IntPredicate::SGE, l, r).map(Val::Bool),
            other => err(format!(
                "this operator is not in the compiled subset yet: {other:?}"
            )),
        }
    }

    fn float_binary(
        &mut self,
        op: &BinOp,
        l: FloatValue<'ctx>,
        r: FloatValue<'ctx>,
    ) -> Result<Val<'ctx>, CompileError> {
        use inkwell::FloatPredicate;
        let build = |f: &dyn Fn(
            &Builder<'ctx>,
        )
            -> Result<FloatValue<'ctx>, inkwell::builder::BuilderError>| {
            f(&self.builder).map_err(|e| CompileError::bare(format!("builder error: {e}")))
        };
        let fcmp = |pred: FloatPredicate| -> Result<Val<'ctx>, CompileError> {
            let cmp = self
                .builder
                .build_float_compare(pred, l, r, "fcmp")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            self.builder
                .build_int_z_extend(cmp, self.i64(), "fcmp64")
                .map(Val::Bool)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))
        };
        match op {
            BinOp::Add => build(&|b| b.build_float_add(l, r, "fadd")).map(Val::Float),
            BinOp::Sub => build(&|b| b.build_float_sub(l, r, "fsub")).map(Val::Float),
            BinOp::Mul => build(&|b| b.build_float_mul(l, r, "fmul")).map(Val::Float),
            BinOp::Div => build(&|b| b.build_float_div(l, r, "fdiv")).map(Val::Float),
            BinOp::Eq => fcmp(FloatPredicate::OEQ),
            BinOp::NotEq => fcmp(FloatPredicate::ONE),
            BinOp::Lt => fcmp(FloatPredicate::OLT),
            BinOp::LtEq => fcmp(FloatPredicate::OLE),
            BinOp::Gt => fcmp(FloatPredicate::OGT),
            BinOp::GtEq => fcmp(FloatPredicate::OGE),
            BinOp::Pow => {
                let function = self
                    .module
                    .get_function("galva_rt_pow_f64")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[l.into(), r.into()], "powf")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::FloatValue(v)) => {
                        Ok(Val::Float(v))
                    }
                    _ => err("`pow` did not return a float"),
                }
            }
            other => err(format!(
                "this float operator is not in the compiled subset yet: {other:?}"
            )),
        }
    }

    /// `x == none` / `x != none` — the oracle's exact rule: none equals none
    /// and nothing else. For a runtime object the test is a null check on its
    /// handle — owned handles are consumed here like any binary operand.
    fn eq_with_none(
        &mut self,
        is_eq: bool,
        l: Val<'ctx>,
        r: Val<'ctx>,
    ) -> Result<IntValue<'ctx>, CompileError> {
        let constant = |bit: bool| Ok(self.i64().const_int(bit as u64, false));
        let ptr_of = |v: &Val<'ctx>| match v {
            Val::Holey(p) | Val::Tensor(p) | Val::Text(p) | Val::Object(p, _) | Val::List(p, _) => {
                Some(*p)
            }
            _ => None,
        };
        match (l, r) {
            (Val::NoneLit, Val::NoneLit) => constant(is_eq),
            (Val::Holey(_), Val::Holey(_)) => {
                err("comparing two still-unresolved variables is not in the compiled subset yet")
            }
            (Val::NoneLit, other) | (other, Val::NoneLit)
                if matches!(other, Val::Int(_) | Val::Float(_) | Val::Bool(_)) =>
            {
                // A scalar is never none — a constant answer, exactly the oracle.
                constant(!is_eq)
            }
            (Val::NoneLit, other) | (other, Val::NoneLit) if ptr_of(&other).is_some() => {
                let p = ptr_of(&other).expect("checked above");
                let is_null = self
                    .builder
                    .build_is_null(p, "isnone")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let bit = if is_eq {
                    is_null
                } else {
                    self.builder
                        .build_not(is_null, "notnone")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                };
                // Consumption — the compared handle dies here like any operand.
                self.drop_value(other)?;
                self.builder
                    .build_int_z_extend(bit, self.i64(), "nonecmp")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))
            }
            (Val::Holey(p), other) | (other, Val::Holey(p)) if ptr_of(&other).is_some() => {
                // A holey variable against a present object: equal only if both
                // are none — impossible for the object — so compare the holey
                // against null on both sides: they are equal exactly when the
                // holey is null AND the object is none — the object never is,
                // unless it is itself a null holey-like handle. The honest
                // runtime semantics: null equality of the two pointers when
                // both sides can be absent.
                let q = ptr_of(&other).expect("checked above");
                let lnull = self
                    .builder
                    .build_is_null(p, "lnull")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let rnull = self
                    .builder
                    .build_is_null(q, "rnull")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let both_null = self
                    .builder
                    .build_and(lnull, rnull, "bothnull")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let bit = if is_eq {
                    both_null
                } else {
                    self.builder
                        .build_not(both_null, "notboth")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                };
                self.drop_value(other)?;
                self.builder
                    .build_int_z_extend(bit, self.i64(), "holeycmp")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))
            }
            (l, r) => {
                self.drop_value(l)?;
                self.drop_value(r)?;
                err("this comparison with none is not in the compiled subset yet")
            }
        }
    }

    fn compare(
        &self,
        predicate: IntPredicate,
        l: IntValue<'ctx>,
        r: IntValue<'ctx>,
    ) -> Result<IntValue<'ctx>, CompileError> {
        let cmp = self
            .builder
            .build_int_compare(predicate, l, r, "cmp")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_int_z_extend(cmp, self.i64(), "cmp64")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))
    }

    /// `x ?? y` — the oracle's exact semantics: the right side is evaluated
    /// only when the left is `none` at runtime. Ownership is clean by
    /// construction: exactly one side becomes the result and the other is
    /// never evaluated, so nothing is dropped here.
    fn null_coalesce(&mut self, left: &Expr, right: &Expr) -> Result<Val<'ctx>, CompileError> {
        let l = self.expr(left)?;
        // A definitely-present left never evaluates the right — constant
        // folding, not a compilation of both sides.
        let ptr = match l {
            Val::Holey(_) => {
                // A holey load is a borrow without a clone — handing it to the
                // result would double-free. Once the variable holds a concrete
                // type its loads clone and coalescing is sound.
                return err(
                    "`??` on a variable that is still none everywhere — assign it a value first",
                );
            }
            Val::Tensor(p) | Val::Text(p) | Val::Object(p, _) => p,
            Val::List(p, _) => p,
            Val::NoneLit => return self.expr(right),
            other => return Ok(other),
        };
        let ty = match l {
            Val::Holey(_) => ScalarTy::NoneTy,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::Text(_) => ScalarTy::Text,
            Val::Object(_, _) => ScalarTy::Object,
            Val::List(_, lty) => lty,
            _ => unreachable!(),
        };
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let null_block = self.context.append_basic_block(function, "coalesce_null");
        let merge = self.context.append_basic_block(function, "coalesce_merge");
        let result = self.temp_alloca("coalesce_result", ty);
        // The left is present: it is the result. Store its handle raw.
        self.builder
            .build_store(result, ptr)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let is_null = self
            .builder
            .build_is_null(ptr, "coalesce_is_null")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(is_null, null_block, merge)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(null_block);
        // The left was null — its handle owns nothing, so evaluating the
        // right and taking over its handle is the whole story.
        self.drop_value(l)?;
        let r = self.expr(right)?;
        let rty = match r {
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::Text(_) => ScalarTy::Text,
            Val::Object(_, _) => ScalarTy::Object,
            Val::List(_, lty) => lty,
            Val::Holey(_) => ScalarTy::NoneTy,
            _ => {
                self.drop_value(r)?;
                return err("`??` needs two runtime objects or none on both sides for now");
            }
        };
        if ty != ScalarTy::NoneTy && rty != ty {
            self.drop_value(r)?;
            return err("`??` arms must have the same type in the compiled subset");
        }
        let rptr = match r {
            Val::Tensor(p) | Val::Text(p) | Val::Holey(p) | Val::Object(p, _) | Val::List(p, _) => {
                p
            }
            _ => unreachable!(),
        };
        self.builder
            .build_store(result, rptr)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(merge)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(merge);
        let merged = self
            .builder
            .build_load(
                self.context.ptr_type(inkwell::AddressSpace::default()),
                result,
                "coalesce_value",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_pointer_value();
        let out_ty = if ty == ScalarTy::NoneTy { rty } else { ty };
        Ok(match out_ty {
            ScalarTy::Tensor => Val::Tensor(merged),
            ScalarTy::Text => Val::Text(merged),
            ScalarTy::Object => Val::Object(merged, 0),
            lty if lty.is_list() => Val::List(merged, lty),
            _ => Val::Holey(merged),
        })
    }

    fn lazy_and(&mut self, left: &Expr, right: &Expr) -> Result<IntValue<'ctx>, CompileError> {
        let l = self.expr(left)?;
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let eval_right = self.context.append_basic_block(function, "and_right");
        let merge = self.context.append_basic_block(function, "and_merge");
        let result = self.temp_alloca("and_result", ScalarTy::Int);
        let li = self.as_bool(l)?;
        self.builder
            .build_store(result, li)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let truthy = self.bool_bit(li);
        self.builder
            .build_conditional_branch(truthy, eval_right, merge)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(eval_right);
        let r = self.expr(right)?;
        let ri = self.as_bool(r)?;
        self.builder
            .build_store(result, ri)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(merge)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(merge);
        self.builder
            .build_load(self.i64(), result, "and_value")
            .map(|v| v.into_int_value())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))
    }

    fn lazy_or(&mut self, left: &Expr, right: &Expr) -> Result<IntValue<'ctx>, CompileError> {
        let l = self.expr(left)?;
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let eval_right = self.context.append_basic_block(function, "or_right");
        let merge = self.context.append_basic_block(function, "or_merge");
        let result = self.temp_alloca("or_result", ScalarTy::Int);
        let li = self.as_bool(l)?;
        self.builder
            .build_store(result, li)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let truthy = self.bool_bit(li);
        self.builder
            .build_conditional_branch(truthy, merge, eval_right)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(eval_right);
        let r = self.expr(right)?;
        let ri = self.as_bool(r)?;
        self.builder
            .build_store(result, ri)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(merge)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(merge);
        self.builder
            .build_load(self.i64(), result, "or_value")
            .map(|v| v.into_int_value())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))
    }

    /// Encode a value for the uniform i64 function boundary: ints and bools
    /// as-is, floats bitcast, tensor handles as the pointer bits.
    fn marshal_out(&mut self, v: Val<'ctx>) -> Result<IntValue<'ctx>, CompileError> {
        match v {
            Val::Int(i) | Val::Bool(i) => Ok(i),
            Val::Float(f) => {
                // Bit-level reinterpretation — the f64 bits travel in the
                // i64 word; a numeric conversion would destroy the value.
                let bits = self
                    .builder
                    .build_bit_cast(f, self.i64(), "mf")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(bits.into_int_value())
            }
            Val::Tensor(p) => self
                .builder
                .build_ptr_to_int(p, self.i64(), "mt")
                .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
            Val::Holey(p) => self
                .builder
                .build_ptr_to_int(p, self.i64(), "mh")
                .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
            Val::NoneLit => Ok(self.i64().const_zero()),
            Val::List(p, _) => self
                .builder
                .build_ptr_to_int(p, self.i64(), "ml")
                .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
            Val::Text(p) | Val::LayerInstance(p, _) | Val::Closure(p, _) | Val::Tokenizer(p) => {
                self.builder
                    .build_ptr_to_int(p, self.i64(), "ms")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))
            }
            Val::Chain(p, _) => self
                .builder
                .build_ptr_to_int(p, self.i64(), "mc")
                .map_err(|e| CompileError::bare(format!("builder error: {e}"))),
            Val::Object(p, _) => {
                // Handles marshal freely — the shape is compile-time
                // information only reads need, never the boundary itself.
                self.builder
                    .build_ptr_to_int(p, self.i64(), "mo")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))
            }
        }
    }

    /// Decode a value from the i64 boundary into its compile-time type.
    /// Pin a specialization's object-parameter shapes: the first call
    /// records them, a later differing call is a compile error — one
    /// monomorphized body cannot serve two shapes in the same position.
    fn pin_param_shapes(
        &mut self,
        key: &(String, Vec<Option<ScalarTy>>),
        shapes: &[Option<usize>],
    ) -> Result<(), CompileError> {
        match self.param_obj_shapes.get(key) {
            None => {
                self.param_obj_shapes.insert(key.clone(), shapes.to_vec());
                Ok(())
            }
            Some(existing) if existing == shapes => Ok(()),
            Some(_) => err(format!(
                "`{}` is already compiled for a different object shape in one position — the compiled subset monomorphizes one shape per signature",
                key.0
            )),
        }
    }

    /// Boundary decoding with the specialization key in hand — object values
    /// recover their shape from the return-site registration instead of
    /// erroring, because the shape is compile-time information the type
    /// cannot carry (same discipline as the object-member tables).
    fn unmarshal_boundary(
        &mut self,
        word: IntValue<'ctx>,
        ty: ScalarTy,
        key: &(String, Vec<Option<ScalarTy>>),
    ) -> Result<Val<'ctx>, CompileError> {
        if ty == ScalarTy::Object {
            let Some(shape) = self.ret_obj_shapes.get(key).copied() else {
                return err(format!(
                    "`{}` returns an object before its shape is known — restructure so the return compiles first",
                    key.0
                ));
            };
            let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
            return Ok(Val::Object(
                self.builder
                    .build_int_to_ptr(word, ptr_ty, "ubo")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                shape,
            ));
        }
        self.unmarshal_in(word, ty)
    }

    fn unmarshal_in(
        &mut self,
        word: IntValue<'ctx>,
        ty: ScalarTy,
    ) -> Result<Val<'ctx>, CompileError> {
        match ty {
            ScalarTy::Int => Ok(Val::Int(word)),
            ScalarTy::Bool => Ok(Val::Bool(word)),
            ScalarTy::Float => {
                let bits = self
                    .builder
                    .build_bit_cast(word, self.context.f64_type(), "uf")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(Val::Float(bits.into_float_value()))
            }
            ScalarTy::Tensor => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::Tensor(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "ut")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                ))
            }
            ScalarTy::Text => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::Text(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "us")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                ))
            }
            ScalarTy::LayerType(lt) => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::LayerInstance(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "uly")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    lt,
                ))
            }
            ScalarTy::ChainType(ct) => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::Chain(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "uc")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    ct,
                ))
            }
            ScalarTy::ClosureType(ct) => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::Closure(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "ucl")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    ct,
                ))
            }
            _ if ty.is_list() => {
                let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                Ok(Val::List(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "ul")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    ty,
                ))
            }
            other => err(format!("no boundary decoding for {other:?}")),
        }
    }

    /// Decode one element read from a list — object elements carry no shape
    /// in ScalarTy::Object, so the shape comes from the list type itself.
    fn unmarshal_list_elem(
        &mut self,
        word: IntValue<'ctx>,
        lty: ScalarTy,
    ) -> Result<Val<'ctx>, CompileError> {
        if let ScalarTy::ListObject(shape) = lty {
            let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
            return Ok(Val::Object(
                self.builder
                    .build_int_to_ptr(word, ptr_ty, "ulo")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                shape,
            ));
        }
        if let ScalarTy::ListLayer(lt) = lty {
            let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
            return Ok(Val::LayerInstance(
                self.builder
                    .build_int_to_ptr(word, ptr_ty, "ull")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                lt,
            ));
        }
        let Some(elem) = lty.list_elem() else {
            return err("reading elements of an untyped list — internal error");
        };
        self.unmarshal_in(word, elem)
    }

    /// Record a return statement's type for the specialization being
    /// compiled — consistency across returns is enforced in words.
    fn record_return_type(
        &mut self,
        ty: ScalarTy,
        shape: Option<usize>,
    ) -> Result<(), CompileError> {
        let Some(key) = self.compiling.last().cloned() else {
            // Top-level `return` — nothing to record, main is always int.
            return Ok(());
        };
        if let Some(shape) = shape {
            self.ret_obj_shapes.insert(key.clone(), shape);
        }
        match self.ret_types.get(&key) {
            None => {
                self.ret_types.insert(key, ty);
                Ok(())
            }
            Some(existing) if *existing == ty => Ok(()),
            Some(existing) => err(format!(
                "`{}` returns both {:?} and {:?} — a function returns one type in the compiled subset",
                key.0, existing, ty
            )),
        }
    }

    /// Compile the specialization for this signature if needed — depth-first,
    /// saving and restoring the caller's compilation state. Then emit the
    /// call across the uniform i64 boundary.
    fn call_function_typed(
        &mut self,
        name: &str,
        args: Vec<(Option<String>, Val<'ctx>)>,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some((decl, _)) = self.fn_decls.get(name).cloned() else {
            return err(format!(
                "`{name}` is not a compiled function — builtins are not in the subset yet"
            ));
        };
        // The oracle's binding, computed at compile time: positional
        // arguments fill parameters in order, named ones fill by name.
        let mut bound: Vec<Option<Val<'ctx>>> = (0..decl.params.len()).map(|_| None).collect();
        let mut position = 0usize;
        for (arg_name, value) in args {
            match arg_name {
                None => {
                    if position >= decl.params.len() {
                        return err(format!(
                            "`{name}` takes {} argument(s) — more were given",
                            decl.params.len()
                        ));
                    }
                    if bound[position].is_some() {
                        return err(format!(
                            "`{}` was given twice",
                            decl.params[position].name.name
                        ));
                    }
                    bound[position] = Some(value);
                    position += 1;
                }
                Some(n) => {
                    let Some(index) = decl.params.iter().position(|p| p.name.name == n) else {
                        return err(format!("`{name}` has no parameter `{n}`"));
                    };
                    if bound[index].is_some() {
                        return err(format!("`{n}` was given twice"));
                    }
                    bound[index] = Some(value);
                }
            }
        }
        // The specialization key is per-parameter: supplied arguments carry
        // their type, defaulted parameters are compiled inside the callee.
        let mut key_types: Vec<Option<ScalarTy>> = Vec::new();
        let mut supplied: Vec<Val<'ctx>> = Vec::new();
        for (i, entry) in bound.into_iter().enumerate() {
            match entry {
                Some(v) => {
                    key_types.push(Some(match &v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => *lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(*ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(*ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
                    }));
                    supplied.push(v);
                }
                None => {
                    if decl.params[i].default.is_none() {
                        return err(format!("missing argument `{}`", decl.params[i].name.name));
                    }
                    key_types.push(None);
                }
            }
        }
        let key = (name.to_string(), key_types);
        // Object arguments pin the specialization's parameter shapes — the
        // first call records them, a later call with a different shape in the
        // same position cannot be served by the one compiled body.
        let shapes: Vec<Option<usize>> = supplied
            .iter()
            .map(|v| {
                if let Val::Object(_, shape) = v {
                    Some(*shape)
                } else {
                    None
                }
            })
            .collect();
        self.pin_param_shapes(&key, &shapes)?;
        if !self.specializations.contains_key(&key) {
            if self.compiling.contains(&key) {
                // Active recursion — the LLVM function exists already.
            } else {
                self.compile_specialization(&key)?;
            }
        }
        let function = self.specializations[&key];

        // Marshal: tensor arguments are cloned — ownership of the clone
        // passes to the callee, whose parameter slot drops it at exit.
        let mut words: Vec<inkwell::values::BasicMetadataValueEnum> = Vec::new();
        for v in supplied {
            let v = match v {
                Val::Tensor(p) => {
                    let cloned = self.rt_call_tensor("galva_rt_clone", &[p.into()])?;
                    self.emit_drop(p)?;
                    Val::Tensor(cloned)
                }
                Val::List(p, lty) => {
                    let cloned = self.rt_call_tensor("galva_rt_list_clone", &[p.into()])?;
                    self.emit_drop_list(p, lty)?;
                    Val::List(cloned, lty)
                }
                other => other,
            };
            words.push(self.marshal_out(v)?.into());
        }
        let call = self
            .builder
            .build_call(function, &words, "call")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let ret_ty = self.ret_types.get(&key).copied().ok_or_else(|| {
            CompileError::bare(format!(
                "`{name}` calls itself before its first `return` — restructure so the base case comes first"
            ))
        })?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("a function call did not return a word — internal error");
        };
        self.unmarshal_boundary(word, ret_ty, &key)
    }

    /// Instantiate a layer — `Linear(4, 3, seed: 1)` compiles as a call to
    /// the constructor specialization, exactly the oracle's binding rules
    /// resolved at compile time (ADR 0004). The instance is the object
    /// runtime store underneath; what makes it a layer is compile-time.
    fn instantiate_layer(
        &mut self,
        name: &str,
        args: Vec<(Option<String>, Val<'ctx>)>,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(info) = self.layer_decls.get(name).cloned() else {
            return err(format!("`{name}` is not a declared layer"));
        };
        // The oracle's binding, computed at compile time — identical to
        // call_function_typed: positional in order, named by parameter name.
        let mut bound: Vec<Option<Val<'ctx>>> = (0..info.params.len()).map(|_| None).collect();
        let mut position = 0usize;
        for (arg_name, value) in args {
            match arg_name {
                None => {
                    if position >= info.params.len() {
                        return err(format!(
                            "`{name}` takes {} argument(s) — more were given",
                            info.params.len()
                        ));
                    }
                    if bound[position].is_some() {
                        return err(format!(
                            "`{}` was given twice",
                            info.params[position].name.name
                        ));
                    }
                    bound[position] = Some(value);
                    position += 1;
                }
                Some(n) => {
                    let Some(index) = info.params.iter().position(|p| p.name.name == n) else {
                        return err(format!("`{name}` has no parameter `{n}`"));
                    };
                    if bound[index].is_some() {
                        return err(format!("`{n}` was given twice"));
                    }
                    bound[index] = Some(value);
                }
            }
        }
        let mut key_types: Vec<Option<ScalarTy>> = Vec::new();
        let mut supplied: Vec<Val<'ctx>> = Vec::new();
        for (i, entry) in bound.into_iter().enumerate() {
            match entry {
                Some(v) => {
                    key_types.push(Some(match &v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => *lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(*ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(*ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
                    }));
                    supplied.push(v);
                }
                None => {
                    if info.params[i].default.is_none() {
                        return err(format!("missing argument `{}`", info.params[i].name.name));
                    }
                    key_types.push(None);
                }
            }
        }
        let key = (format!("layer:{name}"), key_types);
        if !self.specializations.contains_key(&key) {
            if self.compiling.contains(&key) {
                return err(format!(
                    "layer `{name}` instantiates itself in its own body — recursive layers are not in the compiled subset"
                ));
            }
            self.compile_layer_ctor(&key)?;
        }
        let function = self.specializations[&key];
        let Some(&lt) = self.layer_type_of.get(&key) else {
            return err("internal: layer constructor did not register its type".to_string());
        };

        // Marshal: reference arguments are cloned — ownership of the clone
        // passes to the constructor, whose parameter slots drop at exit.
        let mut words: Vec<inkwell::values::BasicMetadataValueEnum> = Vec::new();
        for v in supplied {
            let v = match v {
                Val::Tensor(p) => {
                    let cloned = self.rt_call_tensor("galva_rt_clone", &[p.into()])?;
                    self.emit_drop(p)?;
                    Val::Tensor(cloned)
                }
                Val::List(p, lty) => {
                    let cloned = self.rt_call_tensor("galva_rt_list_clone", &[p.into()])?;
                    self.emit_drop_list(p, lty)?;
                    Val::List(cloned, lty)
                }
                Val::LayerInstance(p, lt) => {
                    let cloned = self.rt_call_tensor("galva_rt_obj_clone", &[p.into()])?;
                    self.emit_drop_obj(p)?;
                    Val::LayerInstance(cloned, lt)
                }
                other => other,
            };
            words.push(self.marshal_out(v)?.into());
        }
        let call = self
            .builder
            .build_call(function, &words, "lctor")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("a layer constructor did not return a word — internal error");
        };
        let ptr = self
            .builder
            .build_int_to_ptr(
                word,
                self.context.ptr_type(inkwell::AddressSpace::default()),
                "linst",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(Val::LayerInstance(ptr, lt))
    }

    /// Compile a layer constructor specialization: parameters bind exactly
    /// like a function's, then member assignments evaluate in order — each
    /// visible to the next through a local slot — and write into the object
    /// store. The handle returns as a word; the instance's members are the
    /// store's clones, so slot drops at exit never touch them (ADR 0004).
    fn compile_layer_ctor(
        &mut self,
        key: &(String, Vec<Option<ScalarTy>>),
    ) -> Result<(), CompileError> {
        let (key_name, types) = key;
        let name = key_name
            .strip_prefix("layer:")
            .expect("layer keys are prefixed");
        let Some(info) = self.layer_decls.get(name).cloned() else {
            return err(format!("`{name}` is not a declared layer"));
        };
        let mangled = format!(
            "galva_layer_{}_{}",
            name,
            types
                .iter()
                .map(|t| match t {
                    Some(ScalarTy::Int) => "i",
                    Some(ScalarTy::Float) => "f",
                    Some(ScalarTy::Bool) => "b",
                    Some(ScalarTy::Tensor) => "t",
                    Some(ScalarTy::ListTensor) => "T",
                    Some(ScalarTy::ListInt) => "I",
                    Some(ScalarTy::ListFloat) => "F",
                    Some(ScalarTy::ListBool) => "B",
                    Some(ScalarTy::ListText) => "x",
                    Some(ScalarTy::ListEmpty) => "E",
                    Some(ScalarTy::ListListTensor) => "TT",
                    Some(ScalarTy::ListListInt) => "II",
                    Some(ScalarTy::ListListFloat) => "FF",
                    Some(ScalarTy::ListListBool) => "BB",
                    Some(ScalarTy::ListListText) => "xx",
                    Some(ScalarTy::LayerType(lt)) => {
                        Box::leak(format!("L{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ChainType(ct)) => {
                        Box::leak(format!("C{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::ListObject(shape)) => {
                        Box::leak(format!("O{shape}").into_boxed_str())
                    }
                    Some(ScalarTy::ListLayer(lt)) => {
                        Box::leak(format!("Y{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ClosureType(ct)) => {
                        Box::leak(format!("Z{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::Tokenizer) => "k",
                    Some(ScalarTy::Text) => "s",
                    Some(ScalarTy::Object) => "o",
                    Some(ScalarTy::NoneTy) => "n",
                    None => "d",
                })
                .collect::<String>()
        );
        let supplied_count = types.iter().flatten().count();
        let fn_type = self
            .i64()
            .fn_type(&vec![self.i64().into(); supplied_count], false);
        let function = self.module.add_function(&mangled, fn_type, None);
        self.specializations.insert(key.clone(), function);
        self.compiling.push(key.clone());

        let saved_block = self.builder.get_insert_block();
        let saved_slots = std::mem::take(&mut self.slots);
        let saved_backed = std::mem::take(&mut self.store_backed);
        let saved_obj_shapes = std::mem::take(&mut self.obj_var_shapes);
        let saved_scopes = std::mem::take(&mut self.scopes);

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.begin_scope();
        // Parameter binding — the exact discipline of compile_specialization:
        // supplied words unmarshal in order, defaults compile in scope.
        let mut word_index = 0u32;
        for (i, param) in info.params.iter().enumerate() {
            let (ty, value) = match types[i] {
                Some(ty) => {
                    let word = function
                        .get_nth_param(word_index)
                        .ok_or_else(|| CompileError::bare("missing parameter value".to_string()))?
                        .into_int_value();
                    word_index += 1;
                    let v = if ty == ScalarTy::Object {
                        let shape = self
                            .param_obj_shapes
                            .get(key)
                            .and_then(|shapes| shapes.get(i).copied().flatten());
                        let Some(shape) = shape else {
                            return err(
                                "internal: object parameter without its pinned shape".to_string()
                            );
                        };
                        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                        Val::Object(
                            self.builder
                                .build_int_to_ptr(word, ptr_ty, "upo")
                                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                            shape,
                        )
                    } else {
                        self.unmarshal_in(word, ty)?
                    };
                    (ty, v)
                }
                None => {
                    let default = param
                        .default
                        .clone()
                        .expect("checked at the call site — unsupplied parameters have defaults");
                    let v = self.expr(&default)?;
                    let ty = match v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit => ScalarTy::NoneTy,
                        Val::Holey(_) => ScalarTy::NoneTy,
                    };
                    (ty, v)
                }
            };
            if let Val::Object(_, shape) = value {
                self.obj_var_shapes.insert(param.name.name.clone(), shape);
            }
            let slot = self.alloca(&param.name.name, ty);
            let stored: inkwell::values::BasicValueEnum = match value {
                Val::Int(x) | Val::Bool(x) => x.into(),
                Val::Float(x) => x.into(),
                Val::Tensor(x) => x.into(),
                Val::List(x, _) => x.into(),
                Val::Text(x) => x.into(),
                Val::Object(x, _)
                | Val::LayerInstance(x, _)
                | Val::Chain(x, _)
                | Val::Closure(x, _)
                | Val::Tokenizer(x) => x.into(),
                Val::Holey(x) => x.into(),
                Val::NoneLit => self
                    .context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into(),
            };
            self.builder
                .build_store(slot, stored)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        // The instance — members write into it in declaration order.
        let instance = self.rt_call_tensor("galva_rt_obj_new", &[])?;
        // Parameters are construction-environment bindings too: the oracle
        // reads them uniformly through member access, so they write into the
        // store first — a member of the same name shadows by replacing,
        // exactly like the environment rebinding.
        let set_fn_early = self
            .module
            .get_function("galva_rt_obj_set")
            .expect("declared in the runtime");
        let mut member_types: Vec<(String, ScalarTy)> = Vec::new();
        for param in info.params.iter() {
            // Every parameter bound into a slot above — its type is the slot's.
            let Some((_, ty)) = self.slots.get(&param.name.name).copied() else {
                continue;
            };
            let loaded = self.load(&param.name.name)?;
            // The store clones reference values — the loaded clone drops
            // right after the write, exactly the object-literal discipline.
            let loaded_owned = match &loaded {
                Val::Tensor(p) => Some((*p, 1u8)),
                Val::Text(p) => Some((*p, 2u8)),
                Val::List(p, _) => Some((*p, 3u8)),
                Val::LayerInstance(p, _) => Some((*p, 4u8)),
                _ => None,
            };
            let (tag, aux) = match ty {
                ScalarTy::Int | ScalarTy::Float | ScalarTy::Bool => (0u64, 0u64),
                ScalarTy::Tensor => (1u64, 0u64),
                t if t.is_list() => (2u64, t.elem_tag()),
                ScalarTy::Text => (3u64, 0u64),
                ScalarTy::LayerType(_) => (4u64, 0u64),
                _ => (0u64, 0u64),
            };
            let key_cstr = self
                .builder
                .build_global_string_ptr(&param.name.name, "lparkey")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let word = self.marshal_out(loaded)?;
            self.builder
                .build_call(
                    set_fn_early,
                    &[
                        instance.into(),
                        key_cstr.as_pointer_value().into(),
                        word.into(),
                        self.i64().const_int(tag, false).into(),
                        self.i64().const_int(aux, false).into(),
                    ],
                    "lparset",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            if let Some((p, kind)) = loaded_owned {
                match kind {
                    1 => self.emit_drop(p)?,
                    2 => self.emit_drop_str(p)?,
                    3 => self.emit_drop_list(p, ty)?,
                    _ => self.emit_drop_obj(p)?,
                }
            }
            member_types.push((param.name.name.clone(), ty));
        }
        let set_fn = self
            .module
            .get_function("galva_rt_obj_set")
            .expect("declared in the runtime");
        let mut obj_member_shapes_pending: Vec<(String, usize)> = Vec::new();
        for member in &info.members {
            let galva_syntax::ast::StmtKind::Assign { targets, value, .. } = &member.kind else {
                return err(
                    "layer bodies declare members with `name = …` — other statements are not in the compiled subset yet",
                );
            };
            if targets.len() != 1 {
                return err("layer members are plain declarations — `name = value`");
            }
            let galva_syntax::ast::ExprKind::Ident(member_name) = &targets[0].kind else {
                return err("layer members are plain names — `name = value`");
            };
            // `blocks = repeat n as i { … }` in member position is the chain
            // constructor — everywhere else repeat stays the plain loop.
            let v = if let galva_syntax::ast::ExprKind::Repeat { count, var, body } = &value.kind {
                self.compile_chain_construction(count, var, body)?
            } else {
                self.expr(value)?
            };
            let (tag, aux, ty) = match &v {
                Val::Int(_) => (0u64, 0u64, ScalarTy::Int),
                Val::Float(_) => (0u64, 0u64, ScalarTy::Float),
                Val::Bool(_) => (0u64, 0u64, ScalarTy::Bool),
                Val::Tensor(_) => (1u64, 0u64, ScalarTy::Tensor),
                Val::List(_, lty) => (2u64, lty.elem_tag(), *lty),
                Val::Text(_) => (3u64, 0u64, ScalarTy::Text),
                Val::LayerInstance(_, lt) => (4u64, 0u64, ScalarTy::LayerType(*lt)),
                Val::Closure(_, ct) => (4u64, 0u64, ScalarTy::ClosureType(*ct)),
                Val::Chain(_, ct) => (2u64, 4u64, ScalarTy::ChainType(*ct)),
                Val::Tokenizer(_) => {
                    self.drop_value(v)?;
                    return err(
                        "a tokenizer cannot be an object member yet — keep it in a variable",
                    );
                }
                Val::Object(_, shape) => {
                    obj_member_shapes_pending.push((member_name.clone(), *shape));
                    (4u64, 0u64, ScalarTy::Object)
                }
                Val::NoneLit | Val::Holey(_) => {
                    self.drop_value(v)?;
                    return err("none cannot be a layer member");
                }
            };
            // The member stays visible to later members by name — extract
            // the raw before marshalling (inkwell values copy freely), then
            // the slot owns the original handle while the store owns its clone.
            let stored: inkwell::values::BasicValueEnum = match &v {
                Val::Int(x) | Val::Bool(x) => (*x).into(),
                Val::Float(x) => (*x).into(),
                Val::Tensor(x) => (*x).into(),
                Val::List(x, _) => (*x).into(),
                Val::Text(x) => (*x).into(),
                Val::Object(x, _)
                | Val::LayerInstance(x, _)
                | Val::Chain(x, _)
                | Val::Closure(x, _)
                | Val::Tokenizer(x) => (*x).into(),
                Val::Holey(x) => (*x).into(),
                Val::NoneLit => self
                    .context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into(),
            };
            let member_slot = self.alloca(member_name, ty);
            self.builder
                .build_store(member_slot, stored)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let key_cstr = self
                .builder
                .build_global_string_ptr(member_name, "lmemkey")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let word = self.marshal_out(v)?;
            self.builder
                .build_call(
                    set_fn,
                    &[
                        instance.into(),
                        key_cstr.as_pointer_value().into(),
                        word.into(),
                        self.i64().const_int(tag, false).into(),
                        self.i64().const_int(aux, false).into(),
                    ],
                    "lmemset",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            if let Some(entry) = member_types.iter_mut().find(|(k, _)| k == member_name) {
                entry.1 = ty;
            } else {
                member_types.push((member_name.clone(), ty));
            }
        }

        // Register the type — the shape is shared with plain objects so
        // member access uses one machinery.
        let shape = self.register_obj_shape(member_types.clone());
        self.layer_types.push(LayerTypeInfo {
            name: name.to_string(),
            members: member_types,
            shape,
        });
        let lt = self.layer_types.len() - 1;
        self.layer_type_of.insert(key.clone(), lt);
        for (member, shape) in obj_member_shapes_pending.drain(..) {
            self.obj_member_shapes.insert((lt, member), shape);
        }

        // Return the handle as a word — slots drop, the store keeps its clones.
        let word = self
            .builder
            .build_ptr_to_int(instance, self.i64(), "lret")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_all_slots()?;
        self.builder
            .build_return(Some(&word))
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.slots = saved_slots;
        self.store_backed = saved_backed;
        self.obj_var_shapes = saved_obj_shapes;
        self.scopes = saved_scopes;
        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        self.compiling.pop();
        Ok(())
    }

    /// Compile a `run` specialization: the hidden instance is the first word,
    /// borrowed — the caller keeps ownership. Inside, member and parameter
    /// names resolve through the store, and assignment to a member writes
    /// the store, so `w = descend(w, loss, lr)` trains the model (ADR 0004).
    fn compile_layer_run(
        &mut self,
        key: &(String, Vec<Option<ScalarTy>>),
        lt: usize,
    ) -> Result<(), CompileError> {
        let (key_name, types) = key;
        let stripped = key_name
            .strip_prefix("run:")
            .expect("run keys are prefixed");
        let name = stripped
            .rsplit_once(':')
            .map(|(n, _)| n)
            .expect("run keys carry the layer type index");
        let Some(info) = self.layer_decls.get(name).cloned() else {
            return err(format!("`{name}` is not a declared layer"));
        };
        let Some((run_params, run_body)) = info.run.clone() else {
            return err(format!(
                "layer `{name}` has no `run` block — it cannot be called"
            ));
        };
        let mangled = format!(
            "galva_run_{}_{}_{}",
            name,
            lt,
            types
                .iter()
                .map(|t| match t {
                    Some(ScalarTy::Int) => "i",
                    Some(ScalarTy::Float) => "f",
                    Some(ScalarTy::Bool) => "b",
                    Some(ScalarTy::Tensor) => "t",
                    Some(ScalarTy::ListTensor) => "T",
                    Some(ScalarTy::ListInt) => "I",
                    Some(ScalarTy::ListFloat) => "F",
                    Some(ScalarTy::ListBool) => "B",
                    Some(ScalarTy::ListText) => "x",
                    Some(ScalarTy::ListEmpty) => "E",
                    Some(ScalarTy::ListListTensor) => "TT",
                    Some(ScalarTy::ListListInt) => "II",
                    Some(ScalarTy::ListListFloat) => "FF",
                    Some(ScalarTy::ListListBool) => "BB",
                    Some(ScalarTy::ListListText) => "xx",
                    Some(ScalarTy::LayerType(lt)) => {
                        Box::leak(format!("L{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ChainType(ct)) => {
                        Box::leak(format!("C{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::ListObject(shape)) => {
                        Box::leak(format!("O{shape}").into_boxed_str())
                    }
                    Some(ScalarTy::ListLayer(lt)) => {
                        Box::leak(format!("Y{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ClosureType(ct)) => {
                        Box::leak(format!("Z{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::Tokenizer) => "k",
                    Some(ScalarTy::Text) => "s",
                    Some(ScalarTy::Object) => "o",
                    Some(ScalarTy::NoneTy) => "n",
                    None => "d",
                })
                .collect::<String>()
        );
        let supplied_count = types.iter().flatten().count();
        // Word zero is the borrowed instance — the rest are supplied args.
        let fn_type = self
            .i64()
            .fn_type(&vec![self.i64().into(); supplied_count + 1], false);
        let function = self.module.add_function(&mangled, fn_type, None);
        self.specializations.insert(key.clone(), function);
        self.compiling.push(key.clone());

        let saved_block = self.builder.get_insert_block();
        let saved_slots = std::mem::take(&mut self.slots);
        let saved_backed = std::mem::take(&mut self.store_backed);
        let saved_obj_shapes = std::mem::take(&mut self.obj_var_shapes);
        let saved_scopes = std::mem::take(&mut self.scopes);
        let saved_layer_ctx = self.layer_ctx;

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.begin_scope();
        let instance_word = function
            .get_nth_param(0)
            .ok_or_else(|| CompileError::bare("missing instance value".to_string()))?
            .into_int_value();
        let instance = self
            .builder
            .build_int_to_ptr(
                instance_word,
                self.context.ptr_type(inkwell::AddressSpace::default()),
                "runinst",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.layer_ctx = Some((instance, lt));

        // Run parameters bind exactly like function parameters — supplied
        // words unmarshal from index 1, defaults compile in scope.
        let mut word_index = 1u32;
        for (i, param) in run_params.iter().enumerate() {
            let (ty, value) = match types[i] {
                Some(ty) => {
                    let word = function
                        .get_nth_param(word_index)
                        .ok_or_else(|| CompileError::bare("missing parameter value".to_string()))?
                        .into_int_value();
                    word_index += 1;
                    let v = if ty == ScalarTy::Object {
                        let shape = self
                            .param_obj_shapes
                            .get(key)
                            .and_then(|shapes| shapes.get(i).copied().flatten());
                        let Some(shape) = shape else {
                            return err(
                                "internal: object parameter without its pinned shape".to_string()
                            );
                        };
                        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                        Val::Object(
                            self.builder
                                .build_int_to_ptr(word, ptr_ty, "upo")
                                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                            shape,
                        )
                    } else {
                        self.unmarshal_in(word, ty)?
                    };
                    (ty, v)
                }
                None => {
                    let default = param
                        .default
                        .clone()
                        .expect("checked at the call site — unsupplied parameters have defaults");
                    let v = self.expr(&default)?;
                    let ty = match v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit => ScalarTy::NoneTy,
                        Val::Holey(_) => ScalarTy::NoneTy,
                    };
                    (ty, v)
                }
            };
            if let Val::Object(_, shape) = value {
                self.obj_var_shapes.insert(param.name.name.clone(), shape);
            }
            let slot = self.alloca(&param.name.name, ty);
            let stored: inkwell::values::BasicValueEnum = match value {
                Val::Int(x) | Val::Bool(x) => x.into(),
                Val::Float(x) => x.into(),
                Val::Tensor(x) => x.into(),
                Val::List(x, _) => x.into(),
                Val::Text(x) => x.into(),
                Val::Object(x, _)
                | Val::LayerInstance(x, _)
                | Val::Chain(x, _)
                | Val::Closure(x, _)
                | Val::Tokenizer(x) => x.into(),
                Val::Holey(x) => x.into(),
                Val::NoneLit => self
                    .context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into(),
            };
            self.builder
                .build_store(slot, stored)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        self.block(&run_body)?;
        // No explicit return — `run` evaluates to none, the zero word.
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        if !terminated {
            self.emit_drop_all_slots()?;
            let zero = self.i64().const_int(0, false);
            self.builder
                .build_return(Some(&zero))
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        self.slots = saved_slots;
        self.store_backed = saved_backed;
        self.obj_var_shapes = saved_obj_shapes;
        self.scopes = saved_scopes;
        self.layer_ctx = saved_layer_ctx;
        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        self.compiling.pop();
        Ok(())
    }

    /// Dispatch a call on a layer instance: bind arguments by the oracle's
    /// rules against the `run` parameters, pass the instance as the borrowed
    /// hidden first word — the caller keeps ownership and drops after.
    /// Calling a chain: the input flows through every line of every block in
    /// order. The block loop is runtime (the count was runtime), the lines
    /// unroll at compile time — the chain type knows each line's layer type,
    /// so every call dispatches to a static `run` specialization. The flowing
    /// value lives in a slot: each line consumes it exactly once and stores
    /// its result back — no sharing, no leaks, one owner at a time.
    fn invoke_chain(
        &mut self,
        chain: inkwell::values::PointerValue<'ctx>,
        ct: usize,
        input: Val<'ctx>,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(lines) = self.chain_types.get(ct).cloned() else {
            return err("internal: unknown chain type at call".to_string());
        };
        if lines.is_empty() {
            self.emit_drop_list(chain, ScalarTy::ChainType(ct))?;
            self.drop_value(input)?;
            return err("a chain with no lines cannot be called");
        }
        let lines_len = lines.len() as u64;
        // The flowing value crosses the loop in a raw-word slot — ownership
        // moves with the word: written once, read once, rewritten.
        let input_ty = match &input {
            Val::Int(_) => ScalarTy::Int,
            Val::Float(_) => ScalarTy::Float,
            Val::Bool(_) => ScalarTy::Bool,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::List(_, lty) => *lty,
            Val::Text(_) => ScalarTy::Text,
            Val::Object(_, _) => ScalarTy::Object,
            Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
            Val::Closure(_, ct) => ScalarTy::ClosureType(*ct),
            Val::Chain(_, ct2) => ScalarTy::ChainType(*ct2),
            Val::Tokenizer(_) => ScalarTy::Tokenizer,
            Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
        };
        let flow_slot = self.temp_alloca("chain_flow", input_ty);
        let initial = self.marshal_out(input)?;
        self.builder
            .build_store(flow_slot, initial)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        // nblocks = len / lines — exact by construction.
        let len_fn = self
            .module
            .get_function("galva_rt_list_len")
            .expect("declared in the runtime");
        let len_call = self
            .builder
            .build_call(len_fn, &[chain.into()], "chainlen")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(total_len)) =
            len_call.try_as_basic_value()
        else {
            return err("list length did not return a word — internal error");
        };
        let nblocks = self
            .builder
            .build_int_unsigned_div(
                total_len,
                self.i64().const_int(lines_len, false),
                "chainblocks",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let blk_slot = self.temp_alloca("chain_blk", ScalarTy::Int);
        self.builder
            .build_store(blk_slot, self.i64().const_zero())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let cond_block = self.context.append_basic_block(function, "chainrun_cond");
        let body_block = self.context.append_basic_block(function, "chainrun_body");
        let inc_block = self.context.append_basic_block(function, "chainrun_inc");
        let after_block = self.context.append_basic_block(function, "chainrun_after");
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(cond_block);
        let blk = self
            .builder
            .build_load(self.i64(), blk_slot, "chainrun_blk")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let cont = self
            .builder
            .build_int_compare(inkwell::IntPredicate::SLT, blk, nblocks, "chainrun_cont")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(cont, body_block, after_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(body_block);
        let flow_ty = input_ty;
        for (line_no, lt) in lines.iter().enumerate() {
            // index = blk * lines + line_no
            let base = self
                .builder
                .build_int_mul(
                    self.builder
                        .build_load(self.i64(), blk_slot, "chainrun_blk2")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                        .into_int_value(),
                    self.i64().const_int(lines_len, false),
                    "chainbase",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let index = self
                .builder
                .build_int_add(
                    base,
                    self.i64().const_int(line_no as u64, false),
                    "chainidx",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let get_fn = self
                .module
                .get_function("galva_rt_list_get")
                .expect("declared in the runtime");
            let tag4 = self.i64().const_int(4, false);
            let get_call = self
                .builder
                .build_call(
                    get_fn,
                    &[chain.into(), index.into(), tag4.into()],
                    "chainelem",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(elem_word)) =
                get_call.try_as_basic_value()
            else {
                return err("list read did not return a word — internal error");
            };
            let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
            let elem = self
                .builder
                .build_int_to_ptr(elem_word, ptr_ty, "chainelemp")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            // The flowing word becomes the call's argument — ownership moves
            // into the callee exactly once.
            let flow_word = self
                .builder
                .build_load(self.i64(), flow_slot, "chainflow")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                .into_int_value();
            let flow_val = self.unmarshal_in(flow_word, flow_ty)?;
            let result = self.call_layer_run(elem, *lt, vec![(None, flow_val)])?;
            let result_ty = match &result {
                Val::Int(_) => ScalarTy::Int,
                Val::Float(_) => ScalarTy::Float,
                Val::Bool(_) => ScalarTy::Bool,
                Val::Tensor(_) => ScalarTy::Tensor,
                Val::List(_, lty) => *lty,
                Val::Text(_) => ScalarTy::Text,
                Val::Object(_, _) => ScalarTy::Object,
                Val::LayerInstance(_, lt2) => ScalarTy::LayerType(*lt2),
                Val::Chain(_, ct2) => ScalarTy::ChainType(*ct2),
                Val::Closure(_, ct2) => ScalarTy::ClosureType(*ct2),
                Val::Tokenizer(_) => ScalarTy::Tokenizer,
                Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
            };
            if result_ty != flow_ty {
                self.drop_value(result)?;
                self.emit_drop_list(chain, ScalarTy::ChainType(ct))?;
                return err(
                    "chain lines must keep the flowing type — the value changes type mid-chain",
                );
            }
            let word = self.marshal_out(result)?;
            self.builder
                .build_store(flow_slot, word)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        self.builder
            .build_unconditional_branch(inc_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(inc_block);
        let cur = self
            .builder
            .build_load(self.i64(), blk_slot, "chainrun_cur")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(cur, self.i64().const_int(1, false), "chainrun_next")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(blk_slot, next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(after_block);
        self.emit_drop_list(chain, ScalarTy::ChainType(ct))?;
        let final_word = self
            .builder
            .build_load(self.i64(), flow_slot, "chainfinal")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        self.unmarshal_in(final_word, flow_ty)
    }

    fn call_layer_run(
        &mut self,
        instance: inkwell::values::PointerValue<'ctx>,
        lt: usize,
        args: Vec<(Option<String>, Val<'ctx>)>,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(type_info) = self.layer_types.get(lt) else {
            return err("internal: unknown layer type at call".to_string());
        };
        let layer_name = type_info.name.clone();
        let Some(info) = self.layer_decls.get(&layer_name).cloned() else {
            return err(format!("`{layer_name}` is not a declared layer"));
        };
        let Some((run_params, _)) = info.run.clone() else {
            self.emit_drop_obj(instance)?;
            return err(format!(
                "layer `{layer_name}` has no `run` block — it cannot be called"
            ));
        };
        // The oracle's binding — positional in order, named by parameter name.
        let mut bound: Vec<Option<Val<'ctx>>> = (0..run_params.len()).map(|_| None).collect();
        let mut position = 0usize;
        for (arg_name, value) in args {
            match arg_name {
                None => {
                    if position >= run_params.len() {
                        return err(format!(
                            "`run` takes {} argument(s) — more were given",
                            run_params.len()
                        ));
                    }
                    if bound[position].is_some() {
                        return err(format!(
                            "`{}` was given twice",
                            run_params[position].name.name
                        ));
                    }
                    bound[position] = Some(value);
                    position += 1;
                }
                Some(n) => {
                    let Some(index) = run_params.iter().position(|p| p.name.name == n) else {
                        return err(format!("`run` has no parameter `{n}`"));
                    };
                    if bound[index].is_some() {
                        return err(format!("`{n}` was given twice"));
                    }
                    bound[index] = Some(value);
                }
            }
        }
        let mut key_types: Vec<Option<ScalarTy>> = Vec::new();
        let mut supplied: Vec<Val<'ctx>> = Vec::new();
        for (i, entry) in bound.into_iter().enumerate() {
            match entry {
                Some(v) => {
                    key_types.push(Some(match &v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => *lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(*ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(*ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
                    }));
                    supplied.push(v);
                }
                None => {
                    if run_params[i].default.is_none() {
                        return err(format!("missing argument `{}`", run_params[i].name.name));
                    }
                    key_types.push(None);
                }
            }
        }
        let key = (format!("run:{layer_name}:{lt}"), key_types);
        if !self.specializations.contains_key(&key) {
            if self.compiling.contains(&key) {
                return err(format!(
                    "layer `{layer_name}` runs itself recursively in a way the compiler cannot yet follow"
                ));
            }
            self.compile_layer_run(&key, lt)?;
        }
        let function = self.specializations[&key];

        // Marshal: instance first as a borrowed pointer word — reference
        // arguments clone exactly like function calls.
        let mut words: Vec<inkwell::values::BasicMetadataValueEnum> = Vec::new();
        let inst_word = self
            .builder
            .build_ptr_to_int(instance, self.i64(), "instword")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        words.push(inst_word.into());
        for v in supplied {
            let v = match v {
                Val::Tensor(p) => {
                    let cloned = self.rt_call_tensor("galva_rt_clone", &[p.into()])?;
                    self.emit_drop(p)?;
                    Val::Tensor(cloned)
                }
                Val::List(p, lty) => {
                    let cloned = self.rt_call_tensor("galva_rt_list_clone", &[p.into()])?;
                    self.emit_drop_list(p, lty)?;
                    Val::List(cloned, lty)
                }
                Val::LayerInstance(p, lt) => {
                    let cloned = self.rt_call_tensor("galva_rt_obj_clone", &[p.into()])?;
                    self.emit_drop_obj(p)?;
                    Val::LayerInstance(cloned, lt)
                }
                other => other,
            };
            words.push(self.marshal_out(v)?.into());
        }
        let call = self
            .builder
            .build_call(function, &words, "runcall")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        // The caller's own instance handle drops after the call — the callee
        // only ever borrowed it.
        self.emit_drop_obj(instance)?;
        let ret_ty = self.ret_types.get(&key).copied().ok_or_else(|| {
            CompileError::bare(format!(
                "`{layer_name}`s run has no `return` — a layer call must produce a value in the compiled subset"
            ))
        })?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("a layer run did not return a word — internal error");
        };
        self.unmarshal_in(word, ret_ty)
    }

    /// Resolve and index a `use`d module. Only `export fn` is in the
    /// compiled subset — modules written in plain Galva, like the std.
    fn load_module(&mut self, path: &galva_syntax::ast::UsePath) -> Result<(), CompileError> {
        use galva_syntax::ast::UsePath;
        // `use galva` bare is the prelude (ADR 0014, SPEC §15): every
        // top-level module of std/, in sorted order — as if each line
        // were written out.
        if let UsePath::Module(parts) = path
            && parts.len() == 1
        {
            if parts[0].name != "galva" {
                return err(format!(
                    "there is no module `{}` — the standard library is `galva` (write `use galva.nn`, or `use galva` for everything)",
                    parts[0].name
                ));
            }
            let Some(std_dir) = galva_syntax::resolve::find_std_dir(&self.base_dir) else {
                return err(
                    "there is no standard library here — the search of SPEC §15 found no std/ directory",
                );
            };
            let mut files: Vec<std::path::PathBuf> = std::fs::read_dir(&std_dir)
                .map_err(|e| CompileError::bare(format!("cannot read {}: {e}", std_dir.display())))?
                .filter_map(|entry| entry.ok().map(|e| e.path()))
                .filter(|p| p.extension().is_some_and(|ext| ext == "gva"))
                .collect();
            files.sort();
            for file in files {
                self.load_module_file(&file)?;
            }
            return Ok(());
        }
        let resolved = match path {
            UsePath::File(rel, _) => self.base_dir.join(rel),
            UsePath::Module(parts) => {
                // The first component is the library's name, literally
                // (ADR 0014) — a typo must never alias the standard library.
                if parts[0].name != "galva" {
                    let written = parts
                        .iter()
                        .map(|p| p.name.clone())
                        .collect::<Vec<_>>()
                        .join(".");
                    return err(format!(
                        "there is no module `{written}` — module paths begin with `galva`, the standard library"
                    ));
                }
                let tail = parts
                    .iter()
                    .skip(1)
                    .map(|p| p.name.clone())
                    .collect::<Vec<_>>()
                    .join("/");
                match galva_syntax::resolve::resolve_std_module(&self.base_dir, &tail) {
                    Some(f) => f,
                    None => {
                        return err(format!(
                            "there is no module `{tail}` — looked for std/{tail}.gva in the standard library (SPEC §15)"
                        ));
                    }
                }
            }
        };
        self.load_module_file(&resolved)
    }

    /// Load one module file — exported declarations join the caller's
    /// globals, private ones stay invisible.
    fn load_module_file(&mut self, resolved: &std::path::Path) -> Result<(), CompileError> {
        let canonical = resolved
            .canonicalize()
            .unwrap_or_else(|_| resolved.to_path_buf());
        if self.loading.contains(&canonical) {
            return err(format!(
                "circular import — `{}` is already being loaded",
                resolved.display()
            ));
        }
        let source = std::fs::read_to_string(resolved)
            .map_err(|e| CompileError::bare(format!("cannot read {}: {e}", resolved.display())))?;
        let parsed = galva_syntax::parser::parse_str(&source);
        if parsed.diagnostics.has_errors() {
            return err(format!("the module {} does not parse", resolved.display()));
        }
        self.loading.push(canonical);
        let result = self.load_module_stmts(&parsed.program.stmts);
        self.loading.pop();
        result
    }

    fn load_module_stmts(&mut self, stmts: &[galva_syntax::ast::Stmt]) -> Result<(), CompileError> {
        for stmt in stmts {
            match &stmt.kind {
                StmtKind::Fn(decl) if decl.exported => {
                    self.fn_decls
                        .insert(decl.name.name.clone(), (decl.clone(), true));
                }
                StmtKind::Use(nested) => self.load_module(nested)?,
                StmtKind::Layer(decl) | StmtKind::Model(decl) if decl.exported => {
                    // Register like a top-level declaration — the instantiation
                    // machinery decides what compiles, never the mere sight of
                    // a declaration the program may not even use.
                    self.register_layer(decl)?;
                }
                StmtKind::Fn(_) | StmtKind::Layer(_) | StmtKind::Model(_) => {
                    // Private to its file — invisible, exactly the rule.
                }
                other => {
                    return err_at(
                        stmt.span,
                        format!(
                            "{} is not in the compiled subset yet (inside a module)",
                            other.name()
                        ),
                    );
                }
            }
        }
        Ok(())
    }

    /// Register a layer (or model) declaration for later instantiation —
    /// the same split the reference oracle makes: members are assignments,
    /// `run` is the forward pass, at most one.
    fn register_layer(&mut self, decl: &galva_syntax::ast::LayerDecl) -> Result<(), CompileError> {
        let mut members = Vec::new();
        let mut run = None;
        for inner in &decl.body.stmts {
            match &inner.kind {
                StmtKind::RunDef { params, body } => {
                    if run.is_some() {
                        // The oracle errors the same way — one run only.
                        return err("a layer has at most one `run` block");
                    }
                    run = Some((params.clone(), body.clone()));
                }
                _ => members.push(inner.clone()),
            }
        }
        self.layer_decls.insert(
            decl.name.name.clone(),
            LayerDeclInfo {
                params: decl.params.clone(),
                members,
                run,
            },
        );
        Ok(())
    }

    /// Compile one monomorphized specialization of a user function.
    fn compile_specialization(
        &mut self,
        key: &(String, Vec<Option<ScalarTy>>),
    ) -> Result<(), CompileError> {
        let (name, types) = key;
        let Some((decl, module_origin)) = self.fn_decls.get(name).cloned() else {
            return err(format!(
                "`{name}` is not a compiled function — builtins are not in the subset yet"
            ));
        };
        debug_assert_eq!(
            types.len(),
            decl.params.len(),
            "binding keys are per-parameter — built at the call site"
        );
        for (i, param) in decl.params.iter().enumerate() {
            if types[i].is_none() && param.default.is_none() {
                return err(format!(
                    "`{name}` is missing argument `{}` — it has no default",
                    param.name.name
                ));
            }
        }
        let mangled = format!(
            "galva_fn_{}_{}",
            name,
            types
                .iter()
                .map(|t| match t {
                    Some(ScalarTy::Int) => "i",
                    Some(ScalarTy::Float) => "f",
                    Some(ScalarTy::Bool) => "b",
                    Some(ScalarTy::Tensor) => "t",
                    Some(ScalarTy::ListTensor) => "T",
                    Some(ScalarTy::ListInt) => "I",
                    Some(ScalarTy::ListFloat) => "F",
                    Some(ScalarTy::ListBool) => "B",
                    Some(ScalarTy::ListText) => "x",
                    Some(ScalarTy::ListEmpty) => "E",
                    Some(ScalarTy::ListListTensor) => "TT",
                    Some(ScalarTy::ListListInt) => "II",
                    Some(ScalarTy::ListListFloat) => "FF",
                    Some(ScalarTy::ListListBool) => "BB",
                    Some(ScalarTy::ListListText) => "xx",
                    Some(ScalarTy::LayerType(lt)) => {
                        // Leaks one small string per specialization key — the
                        // mangled name needs a &'static-shaped encoding and
                        // the count of layer types is small and bounded.
                        Box::leak(format!("L{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ChainType(ct)) => {
                        Box::leak(format!("C{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::ListObject(shape)) => {
                        Box::leak(format!("O{shape}").into_boxed_str())
                    }
                    Some(ScalarTy::ListLayer(lt)) => {
                        Box::leak(format!("Y{lt}").into_boxed_str())
                    }
                    Some(ScalarTy::ClosureType(ct)) => {
                        Box::leak(format!("Z{ct}").into_boxed_str())
                    }
                    Some(ScalarTy::Tokenizer) => "k",
                    Some(ScalarTy::Text) => "s",
                    Some(ScalarTy::Object) => "o",
                    Some(ScalarTy::NoneTy) => "n",
                    None => "d",
                })
                .collect::<String>()
        );
        let supplied_count = types.iter().flatten().count();
        let fn_type = self
            .i64()
            .fn_type(&vec![self.i64().into(); supplied_count], false);
        let function = self.module.add_function(&mangled, fn_type, None);
        self.specializations.insert(key.clone(), function);
        self.compiling.push(key.clone());

        // Save the caller's compilation state — the callee compiles
        // depth-first in the middle of the caller's body.
        let saved_block = self.builder.get_insert_block();
        let saved_slots = std::mem::take(&mut self.slots);
        let saved_backed = std::mem::take(&mut self.store_backed);
        let saved_obj_shapes = std::mem::take(&mut self.obj_var_shapes);
        let saved_scopes = std::mem::take(&mut self.scopes);
        let saved_isolation = self.isolation;
        if module_origin {
            self.isolation += 1;
        }

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.begin_scope();
        // Parameters bind in declaration order: supplied ones unmarshal a
        // word (in order of appearance among the supplied), unsupplied ones
        // compile their default — which may use any parameter before it,
        // exactly like the oracle evaluating defaults in the callee's scope.
        let mut word_index = 0u32;
        for (i, param) in decl.params.iter().enumerate() {
            let (ty, value) = match types[i] {
                Some(ty) => {
                    let word = function
                        .get_nth_param(word_index)
                        .ok_or_else(|| CompileError::bare("missing parameter value".to_string()))?
                        .into_int_value();
                    word_index += 1;
                    let v = if ty == ScalarTy::Object {
                        let shape = self
                            .param_obj_shapes
                            .get(key)
                            .and_then(|shapes| shapes.get(i).copied().flatten());
                        let Some(shape) = shape else {
                            return err(
                                "internal: object parameter without its pinned shape".to_string()
                            );
                        };
                        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
                        Val::Object(
                            self.builder
                                .build_int_to_ptr(word, ptr_ty, "upo")
                                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                            shape,
                        )
                    } else {
                        self.unmarshal_in(word, ty)?
                    };
                    (ty, v)
                }
                None => {
                    let default = param
                        .default
                        .clone()
                        .expect("checked above — every unsupplied parameter has a default");
                    let v = self.expr(&default)?;
                    let ty = match v {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        Val::Bool(_) => ScalarTy::Bool,
                        Val::Tensor(_) => ScalarTy::Tensor,
                        Val::List(_, lty) => lty,
                        Val::Text(_) => ScalarTy::Text,
                        Val::Object(_, _) => ScalarTy::Object,
                        Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                        Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                        Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                        Val::Tokenizer(_) => ScalarTy::Tokenizer,
                        Val::NoneLit => ScalarTy::NoneTy,
                        Val::Holey(_) => ScalarTy::NoneTy,
                    };
                    (ty, v)
                }
            };
            if let Val::Object(_, shape) = value {
                self.obj_var_shapes.insert(param.name.name.clone(), shape);
            }
            let slot = self.alloca(&param.name.name, ty);
            let stored: inkwell::values::BasicValueEnum = match value {
                Val::Int(x) | Val::Bool(x) => x.into(),
                Val::Float(x) => x.into(),
                Val::Tensor(x) => x.into(),
                Val::List(x, _) => x.into(),
                Val::Text(x) => x.into(),
                Val::Object(x, _)
                | Val::LayerInstance(x, _)
                | Val::Chain(x, _)
                | Val::Closure(x, _)
                | Val::Tokenizer(x) => x.into(),
                Val::Holey(x) => x.into(),
                Val::NoneLit => self
                    .context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into(),
            };
            self.builder
                .build_store(slot, stored)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        match &decl.body {
            FnBody::Block(block) => self.block(block).map_err(|e| CompileError {
                message: format!("in `{name}`: {}", e.message),
                span: e.span,
            })?,
            FnBody::Expr(e) => {
                // `fn f(x) = expr` is exactly `fn f(x) { return expr }`.
                let v = self.expr(e).map_err(|e| CompileError {
                    message: format!("in `{name}`: {}", e.message),
                    span: e.span,
                })?;
                let ty = match v {
                    Val::Int(_) => ScalarTy::Int,
                    Val::Float(_) => ScalarTy::Float,
                    Val::Bool(_) => ScalarTy::Bool,
                    Val::Tensor(_) => ScalarTy::Tensor,
                    Val::List(_, lty) => lty,
                    Val::Text(_) => ScalarTy::Text,
                    Val::Object(_, _) => ScalarTy::Object,
                    Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                    Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
                    Val::Chain(_, ct) => ScalarTy::ChainType(ct),
                    Val::Tokenizer(_) => ScalarTy::Tokenizer,
                    Val::NoneLit => ScalarTy::NoneTy,
                    Val::Holey(_) => {
                        return err(
                            "copying a variable that is still none everywhere — assign it a value first",
                        );
                    }
                };
                let shape = if let Val::Object(_, shape) = v {
                    Some(shape)
                } else {
                    None
                };
                self.record_return_type(ty, shape)?;
                let word = self.marshal_out(v)?;
                self.emit_drop_all_slots()?;
                self.builder
                    .build_return(Some(&word))
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            }
        }
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        if !terminated {
            self.emit_drop_all_slots()?;
            // Falling off the end returns the zero word — int 0.
            self.record_return_type(ScalarTy::Int, None)?;
            let zero = self.i64().const_int(0, false);
            self.builder
                .build_return(Some(&zero))
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        self.compiling.pop();
        self.slots = saved_slots;
        self.store_backed = saved_backed;
        self.obj_var_shapes = saved_obj_shapes;
        self.scopes = saved_scopes;
        self.isolation = saved_isolation;
        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        Ok(())
    }

    /// Method calls on tensors: `loss.backward()`, `w.zerosLike()`, …
    /// `text(path)` — the corpus as one character-id stream on the `tokens`
    /// axis (SPEC §6.5); glob expansion and per-file vocabularies are the
    /// runtime's, exactly like the oracle.
    fn text_corpus_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`text` needs a file path");
        }
        let v = self.expr(&args[0].value)?;
        let Val::Text(path) = v else {
            self.drop_value(v)?;
            return err("`text` needs a file path");
        };
        let result = self.rt_call_tensor("galva_rt_text_corpus", &[path.into()]);
        self.emit_drop_str(path)?;
        result.map(Val::Tensor)
    }

    /// `trainTokenizer(path, vocab: n)` — byte-pair encoding trained on the
    /// corpus itself (ADR 0013), the oracle's contract exactly: glob or
    /// directory expansion and newline joining happen inside the runtime.
    fn train_tokenizer_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let mut path = None;
        let mut vocab = None;
        for arg in args {
            match arg.name.as_ref().map(|i| i.name.as_str()) {
                None if path.is_none() => path = Some(self.expr(&arg.value)?),
                Some("vocab") => vocab = Some(self.expr(&arg.value)?),
                _ => return err("`trainTokenizer` takes a path and `vocab:` — nothing else"),
            }
        }
        let (Some(path), Some(vocab)) = (path, vocab) else {
            return err(
                "`trainTokenizer` needs a file path or glob and `vocab:` — trainTokenizer(\"corpus.txt\", vocab: 8000)",
            );
        };
        let Val::Text(path_handle) = path else {
            self.drop_value(path)?;
            self.drop_value(vocab)?;
            return err("`trainTokenizer` needs a file path or glob");
        };
        let vocab_word = match vocab {
            Val::Int(i) => i,
            Val::Float(f) => {
                // The oracle reads vocab through as_float — whole numbers only
                // in practice; the runtime truncates the same way.
                self.builder
                    .build_float_to_signed_int(f, self.i64(), "voci")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            }
            _ => {
                self.emit_drop_str(path_handle)?;
                self.drop_value(vocab)?;
                return err("`vocab` is a whole number");
            }
        };
        let function = self
            .module
            .get_function("galva_rt_tokenizer_train")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[path_handle.into(), vocab_word.into()],
                "toktrain",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_str(path_handle)?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                Ok(Val::Tokenizer(p))
            }
            _ => err("`trainTokenizer` did not return a tokenizer — internal error"),
        }
    }

    /// Methods on a trained tokenizer: `encode(text)` and `encodeFile(path)`
    /// return the id stream as a tensor on the dynamic `tokens` axis,
    /// `decode(ids)` returns the text — the oracle's contract byte for byte.
    fn tokenizer_method_call(
        &mut self,
        tok: PointerValue<'ctx>,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let (rt, need, what) = match name {
            "encode" => ("galva_rt_tokenizer_encode", "the text to encode", "text"),
            "encodeFile" => (
                "galva_rt_tokenizer_encode_file",
                "a file path or glob",
                "text",
            ),
            "decode" => ("galva_rt_tokenizer_decode", "an id tensor", "tensor"),
            _ => {
                self.emit_drop_tokenizer(tok)?;
                return err(format!(
                    "the tokenizer method `{name}` does not exist — encode, encodeFile and decode do"
                ));
            }
        };
        if args.len() != 1 {
            self.emit_drop_tokenizer(tok)?;
            return err(format!("`{name}` needs {need}"));
        }
        let arg = self.expr(&args[0].value)?;
        let function = self
            .module
            .get_function(rt)
            .expect("declared in the runtime");
        match what {
            "text" => {
                let Val::Text(text) = arg else {
                    self.emit_drop_tokenizer(tok)?;
                    self.drop_value(arg)?;
                    return err(format!("`{name}` needs {need}"));
                };
                let call = self
                    .builder
                    .build_call(function, &[tok.into(), text.into()], "tokm")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_str(text)?;
                self.emit_drop_tokenizer(tok)?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                        Ok(Val::Tensor(p))
                    }
                    _ => err(format!("`{name}` did not return a tensor — internal error")),
                }
            }
            _ => {
                let handle = match arg {
                    Val::Tensor(p) => p,
                    _ => {
                        self.emit_drop_tokenizer(tok)?;
                        self.drop_value(arg)?;
                        return err(format!("`{name}` needs {need}"));
                    }
                };
                let call = self
                    .builder
                    .build_call(function, &[tok.into(), handle.into()], "tokm")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                self.emit_drop_tokenizer(tok)?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                        Ok(Val::Text(p))
                    }
                    _ => err("`decode` did not return text — internal error"),
                }
            }
        }
    }

    fn tensor_method_call(
        &mut self,
        object: &Expr,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let v = self.expr(object)?;
        if let Val::Tokenizer(tok) = v {
            return self.tokenizer_method_call(tok, name, args);
        }
        // `obj.step(args)` — a closure stored as a member is a plain function
        // value: read it out, call it through the closure machinery, exactly
        // like the oracle resolving the member then invoking it.
        let member_host = match v {
            Val::Object(handle, shape) => Some((handle, shape, None)),
            Val::LayerInstance(handle, lt) => {
                let shape = self.layer_types.get(lt).map(|t| t.shape);
                match shape {
                    Some(shape) => Some((handle, shape, Some(lt))),
                    None => {
                        self.emit_drop_obj(handle)?;
                        return err("internal: unknown layer type at member call".to_string());
                    }
                }
            }
            _ => None,
        };
        if let Some((host, shape, _)) = member_host
            && let Some((_, member_ty @ ScalarTy::ClosureType(_))) = self
                .obj_shapes
                .get(shape)
                .and_then(|keys| keys.iter().find(|(k, _)| k == name))
                .cloned()
        {
            {
                let closure = match self.emit_member_get(host, name, member_ty)? {
                    Val::Closure(store, ct) => {
                        // obj_get clones out — the closure is owned here.
                        self.emit_drop_obj(host)?;
                        (store, ct)
                    }
                    other => {
                        self.drop_value(other)?;
                        self.emit_drop_obj(host)?;
                        return err(
                            "internal: closure member read back as another type".to_string()
                        );
                    }
                };
                let mut values = Vec::new();
                for arg in args {
                    let arg_name = arg.name.as_ref().map(|i| i.name.clone());
                    values.push((arg_name, self.expr(&arg.value)?));
                }
                return self.call_closure_typed(closure.0, closure.1, values);
            }
        }
        let handle = self.as_tensor_handle(v)?;
        let no_args = args.is_empty();
        let result = match (name, no_args) {
            ("backward", true) => {
                let function = self
                    .module
                    .get_function("galva_rt_backward")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[handle.into()], "backward")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                return Ok(Val::Int(self.i64().const_int(0, false)));
            }
            ("zeroGrad", true) => {
                let function = self
                    .module
                    .get_function("galva_rt_zero_grad")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[handle.into()], "zerograd")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                return Ok(Val::NoneLit);
            }
            ("zerosLike", true) => self.rt_call_tensor("galva_rt_zeros_like", &[handle.into()]),
            ("descend", false) if args.len() == 1 => {
                let lr = self.expr(&args[0].value)?;
                let lr = match lr {
                    Val::Float(f) => f,
                    Val::Int(i) => self
                        .builder
                        .build_signed_int_to_float(i, self.context.f64_type(), "lrf")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    _ => {
                        self.emit_drop(handle)?;
                        return err("`descend` needs a numeric learning rate");
                    }
                };
                let function = self
                    .module
                    .get_function("galva_rt_descend")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[handle.into(), lr.into()], "descend")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                // No drop here — the shared epilogue consumes the handle.
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => Ok(p),
                    _ => err("`descend` did not return a tensor — internal error"),
                }
            }
            ("detach", true) => self.rt_call_tensor("galva_rt_detach", &[handle.into()]),
            ("item", true) => {
                let function = self
                    .module
                    .get_function("galva_rt_item")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[handle.into()], "item")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                return match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::FloatValue(f)) => {
                        Ok(Val::Float(f))
                    }
                    _ => err("`item` did not return a number"),
                };
            }
            _ => {
                // Methods with arguments get their own compilation — the
                // no-arg fast path above does not apply.
                return self.tensor_method_with_args(handle, object, name, args);
            }
        };
        self.emit_drop(handle)?;
        result.map(Val::Tensor)
    }

    /// Tensor methods that take arguments: `x.dot(w, over:)`, `x.rename(a, b)`,
    /// `x.split(axis, into:)`, `x.narrow(over, start, len)`. The receiver
    /// handle is owned here and consumed exactly once.
    fn tensor_method_with_args(
        &mut self,
        handle: PointerValue<'ctx>,
        _object: &Expr,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        match name {
            "dot" => {
                // x.dot(w, over: [dimIn]) — same as the free form with the
                // receiver first.
                let mut other: Option<&galva_syntax::ast::Arg> = None;
                let mut over: Option<String> = None;
                for arg in args {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("over") {
                        let ExprKind::List(entries) = &arg.value.kind else {
                            return err("`over:` takes a list of axis names, like `over: [dimIn]`");
                        };
                        let mut axes = Vec::new();
                        for entry in entries {
                            if let ExprKind::Ident(axis) = &entry.value.kind {
                                axes.push(axis.clone());
                            } else {
                                return err("`over:` entries are axis names, not expressions");
                            }
                        }
                        over = Some(axes.join(","));
                    } else if arg.name.is_none() && other.is_none() {
                        other = Some(arg);
                    } else {
                        self.emit_drop(handle)?;
                        return err(
                            "`x.dot` takes one tensor and `over:` — `x.dot(w, over: [dimIn])`",
                        );
                    }
                }
                let (Some(other), Some(over)) = (other, over) else {
                    self.emit_drop(handle)?;
                    return err("`x.dot` takes one tensor and `over:` — `x.dot(w, over: [dimIn])`");
                };
                let ov = self
                    .builder
                    .build_global_string_ptr(&over, "overnames")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let v = self.expr(&other.value)?;
                let b = self.as_tensor_handle(v)?;
                let result = self.rt_call_tensor(
                    "galva_rt_dot",
                    &[handle.into(), b.into(), ov.as_pointer_value().into()],
                );
                self.emit_drop(handle)?;
                self.emit_drop(b)?;
                result.map(Val::Tensor)
            }
            "sum" | "mean" => {
                // x.sum(over: [dimIn]) — the method form of the reduction,
                // same axes parsing as the free form.
                let mut over: Option<String> = None;
                let mut extra = false;
                for arg in args {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("over") {
                        match &arg.value.kind {
                            ExprKind::List(entries) => {
                                let mut axes = Vec::new();
                                for entry in entries {
                                    if let ExprKind::Ident(axis) = &entry.value.kind {
                                        axes.push(axis.clone());
                                    } else {
                                        return err(
                                            "`over:` entries are axis names, not expressions",
                                        );
                                    }
                                }
                                over = Some(axes.join(","));
                            }
                            ExprKind::Ident(axis) => {
                                over = Some(axis.clone());
                            }
                            _ => {
                                return err(
                                    "`over:` takes axis names — `over: dim` or `over: [batch, dim]`",
                                );
                            }
                        }
                    } else {
                        extra = true;
                    }
                }
                let Some(over) = over else {
                    self.emit_drop(handle)?;
                    return err(format!("`x.{name}` needs its axes — `x.{name}(over: dim)`"));
                };
                if extra {
                    self.emit_drop(handle)?;
                    return err(format!("`x.{name}` takes only `over:` — the tensor is `x`"));
                }
                let ov = self
                    .builder
                    .build_global_string_ptr(&over, "overnames")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let rt = if name == "sum" {
                    "galva_rt_sum"
                } else {
                    "galva_rt_mean"
                };
                let result =
                    self.rt_call_tensor(rt, &[handle.into(), ov.as_pointer_value().into()]);
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "rename" => {
                // x.rename(tokens, keys) — both names are compile-time axis
                // literals, never evaluated.
                if args.len() != 2 {
                    self.emit_drop(handle)?;
                    return err("`rename` takes two names: `x.rename(tokens, keys)`");
                }
                let from = Self::axis_name_of(&args[0].value)?;
                let to = Self::axis_name_of(&args[1].value)?;
                let spec = format!("{from}:{to}");
                let sp = self
                    .builder
                    .build_global_string_ptr(&spec, "renamespec")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let result = self.rt_call_tensor(
                    "galva_rt_rename",
                    &[handle.into(), sp.as_pointer_value().into()],
                );
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "split" => {
                // x.split(dim, into: [heads, headDim])
                let mut axis: Option<String> = None;
                let mut into_entries: Option<&Vec<galva_syntax::ast::ListEntry>> = None;
                for arg in args {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("into") {
                        let ExprKind::List(entries) = &arg.value.kind else {
                            self.emit_drop(handle)?;
                            return err(
                                "`into:` takes a list of axes, like `into: [heads, headDim]`",
                            );
                        };
                        into_entries = Some(entries);
                    } else if arg.name.is_none() && axis.is_none() {
                        axis = Some(Self::axis_name_of(&arg.value)?);
                    }
                }
                let (Some(axis), Some(entries)) = (axis, into_entries) else {
                    self.emit_drop(handle)?;
                    return err(
                        "`split` needs the axis and the shape — `x.split(dim, into: [heads, headDim])`",
                    );
                };
                let ax = self
                    .builder
                    .build_global_string_ptr(&axis, "splitax")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let (names, sizes, count) = self.compile_axis_specs(entries)?;
                let result = self.rt_call_tensor(
                    "galva_rt_split",
                    &[
                        handle.into(),
                        ax.as_pointer_value().into(),
                        names.into(),
                        sizes.into(),
                        self.i64().const_int(count, false).into(),
                    ],
                );
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "narrow" => {
                // x.narrow("positions", start, len) — positional or named.
                let mut over: Option<String> = None;
                let mut start: Option<IntValue<'ctx>> = None;
                let mut len: Option<IntValue<'ctx>> = None;
                let mut positional: Vec<&galva_syntax::ast::Arg> = Vec::new();
                for arg in args {
                    match arg.name.as_ref().map(|i| i.name.as_str()) {
                        Some("over") => over = Some(Self::axis_name_of(&arg.value)?),
                        Some("start") => {
                            let v = self.expr(&arg.value)?;
                            start = Some(self.as_int(v)?);
                        }
                        Some("len") => {
                            let v = self.expr(&arg.value)?;
                            len = Some(self.as_int(v)?);
                        }
                        Some(_) => {
                            self.emit_drop(handle)?;
                            return err(
                                "`narrow` takes `over:`, `start:`, `len:` — or positional `x.narrow(\"dim\", 0, 32)`",
                            );
                        }
                        None => positional.push(arg),
                    }
                }
                if !positional.is_empty() {
                    if positional.len() != 3 || over.is_some() || start.is_some() || len.is_some() {
                        self.emit_drop(handle)?;
                        return err(
                            "`narrow` takes `over:`, `start:`, `len:` — or positional `x.narrow(\"dim\", 0, 32)`",
                        );
                    }
                    over = Some(Self::axis_name_of(&positional[0].value)?);
                    let v = self.expr(&positional[1].value)?;
                    start = Some(self.as_int(v)?);
                    let v = self.expr(&positional[2].value)?;
                    len = Some(self.as_int(v)?);
                }
                let (Some(over), Some(start), Some(len)) = (over, start, len) else {
                    self.emit_drop(handle)?;
                    return err("`narrow` needs its axis, start and length");
                };
                let ov = self
                    .builder
                    .build_global_string_ptr(&over, "narrowax")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let result = self.rt_call_tensor(
                    "galva_rt_narrow",
                    &[
                        handle.into(),
                        ov.as_pointer_value().into(),
                        start.into(),
                        len.into(),
                    ],
                );
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "batched" => {
                if args.len() != 1 || args[0].name.is_some() {
                    self.emit_drop(handle)?;
                    return err("`batched` needs a positive count, like `x.batched(32)`");
                }
                let v = self.expr(&args[0].value)?;
                let n = self.as_int(v)?;
                let result = self.rt_call_tensor("galva_rt_batched", &[handle.into(), n.into()]);
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "shuffled" => {
                if args.len() > 1 {
                    self.emit_drop(handle)?;
                    return err("`shuffled` takes at most `seed:` — `x.shuffled(seed: 7)`");
                }
                let seed = if let Some(arg) = args.first() {
                    if arg.name.is_some()
                        && arg.name.as_ref().map(|i| i.name.as_str()) != Some("seed")
                    {
                        self.emit_drop(handle)?;
                        return err("`shuffled` takes `seed:` — `x.shuffled(seed: 7)`");
                    }
                    let v = self.expr(&arg.value)?;
                    self.as_int(v)?
                } else {
                    self.i64().const_int(42, false)
                };
                let result =
                    self.rt_call_tensor("galva_rt_shuffled", &[handle.into(), seed.into()]);
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            "softmax" => {
                if args.len() != 1 || args[0].name.as_ref().map(|i| i.name.as_str()) != Some("over")
                {
                    self.emit_drop(handle)?;
                    return err("`x.softmax` needs its axis — `x.softmax(over: dim)`");
                }
                let over = Self::axis_name_of(&args[0].value)?;
                let ov = self
                    .builder
                    .build_global_string_ptr(&over, "softmaxax")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let result = self.rt_call_tensor(
                    "galva_rt_softmax",
                    &[handle.into(), ov.as_pointer_value().into()],
                );
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            _ => {
                self.emit_drop(handle)?;
                err(format!(
                    "the tensor method `{name}` is not in the compiled subset yet"
                ))
            }
        }
    }

    /// Member access on tensors — `.grad` is the one that exists so far.
    /// `tensor([[0], [1]], axes: [batch, dimIn])` — nested lists flattened in
    /// row-major order; axis names are the identifiers, sizes their values.
    fn tensor_from_data_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(data_arg) = args.first() else {
            return err("`tensor` needs data and axes — `tensor([[1]], axes: [dim])`");
        };
        // Flatten nested lists into row-major scalar expressions.
        fn flatten<'a>(expr: &'a Expr, out: &mut Vec<&'a Expr>) -> Result<(), CompileError> {
            match &expr.kind {
                ExprKind::List(entries) => {
                    for entry in entries {
                        if entry.label.is_some() {
                            return err("tensor data is plain nested lists — no labels");
                        }
                        flatten(&entry.value, out)?;
                    }
                    Ok(())
                }
                _ => {
                    out.push(expr);
                    Ok(())
                }
            }
        }
        let mut scalars = Vec::new();
        flatten(&data_arg.value, &mut scalars)?;

        // Axes: identifiers give both the name and the size variable.
        let mut axes_spec: Option<Vec<(String, Expr)>> = None;
        for arg in &args[1..] {
            if arg.name.as_ref().map(|i| i.name.as_str()) == Some("axes") {
                let ExprKind::List(entries) = &arg.value.kind else {
                    return err("`axes:` takes a list of axis names");
                };
                let mut spec = Vec::new();
                for entry in entries {
                    // `[n: 3]` names the axis explicitly; a bare `[n]` names it
                    // after the variable giving its size — the evaluator's rule.
                    if let Some(label) = &entry.label {
                        spec.push((label.name.clone(), entry.value.clone()));
                    } else if let ExprKind::Ident(axis) = &entry.value.kind {
                        spec.push((axis.clone(), entry.value.clone()));
                    } else {
                        return err("`axes:` entries are axis names — `[batch, dim]` or `[n: 3]`");
                    }
                }
                axes_spec = Some(spec);
            }
        }
        let Some(axes_spec) = axes_spec else {
            return err("`tensor` needs `axes:` — `tensor([[1]], axes: [dim])`");
        };

        // Sizes array (i64) — reuse the constructor machinery's shape.
        let names = axes_spec
            .iter()
            .map(|(n, _)| n.clone())
            .collect::<Vec<_>>()
            .join(",");
        let names_ptr = self
            .builder
            .build_global_string_ptr(&names, "fdnames")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let count = axes_spec.len();
        let i64arr = self.i64().array_type(count as u32);
        let sizes_arr = self
            .builder
            .build_alloca(i64arr, "fdsizes")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        for (i, (_, size_expr)) in axes_spec.iter().enumerate() {
            let v = self.expr(size_expr)?;
            let size = self.as_int(v)?;
            let idx = self.i64().const_int(i as u64, false);
            // SAFETY: the alloca is an array of exactly the length this loop
            // enumerates, `idx` is that enumeration index, and the leading zero
            // indexes the array object itself.
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        i64arr,
                        sizes_arr,
                        &[self.i64().const_int(0, false), idx],
                        "fdsp",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, size)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        // `tensor(window, axes:)` — data from a list variable: the runtime
        // reads the words straight out of the list.
        if !matches!(&data_arg.value.kind, ExprKind::List(_)) {
            let v = self.expr(&data_arg.value)?;
            let Val::List(list, lty) = v else {
                self.drop_value(v)?;
                return err("tensor data is a nested literal or a list of numbers");
            };
            let Some(elem) = lty.list_elem() else {
                self.emit_drop_list(list, lty)?;
                return err("tensor data needs a typed list — this one is empty");
            };
            if !matches!(elem, ScalarTy::Int | ScalarTy::Float) {
                self.emit_drop_list(list, lty)?;
                return err("tensor data entries must be numbers");
            }
            let tag = self
                .i64()
                .const_int((elem == ScalarTy::Float) as u64, false);
            let result = self.rt_call_tensor(
                "galva_rt_tensor_from_list",
                &[
                    list.into(),
                    tag.into(),
                    names_ptr.as_pointer_value().into(),
                    sizes_arr.into(),
                    self.i64().const_int(count as u64, false).into(),
                ],
            );
            self.emit_drop_list(list, lty)?;
            return result.map(Val::Tensor);
        }

        // Data array (f64), row-major flat.
        let f64arr = self.context.f64_type().array_type(scalars.len() as u32);
        let data_arr = self
            .builder
            .build_alloca(f64arr, "fddata")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        for (i, scalar) in scalars.iter().enumerate() {
            let v = self.expr(scalar)?;
            let f = match v {
                Val::Int(iv) => self
                    .builder
                    .build_signed_int_to_float(iv, self.context.f64_type(), "fdv")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                Val::Float(fv) => fv,
                _ => return err("tensor data entries must be numbers"),
            };
            let idx = self.i64().const_int(i as u64, false);
            // SAFETY: the alloca is an array of exactly the length this loop
            // enumerates, `idx` is that enumeration index, and the leading zero
            // indexes the array object itself.
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        f64arr,
                        data_arr,
                        &[self.i64().const_int(0, false), idx],
                        "fddp",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, f)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }

        self.rt_call_tensor(
            "galva_rt_from_data",
            &[
                names_ptr.as_pointer_value().into(),
                sizes_arr.into(),
                self.i64().const_int(count as u64, false).into(),
                data_arr.into(),
                self.i64().const_int(scalars.len() as u64, false).into(),
            ],
        )
        .map(Val::Tensor)
    }

    /// `a, b, c = xs` — each name binds one element, owned and typed by
    /// the list. Every target is a fresh variable in the current scope.
    fn destructure_assign(&mut self, targets: &[Expr], v: Val<'ctx>) -> Result<(), CompileError> {
        let Val::List(handle, lty) = v else {
            self.drop_value(v)?;
            return err("destructuring needs a list value — `a, b = pair`");
        };
        let Some(elem) = lty.list_elem() else {
            self.emit_drop_list(handle, lty)?;
            return err("destructuring an untyped empty list");
        };
        let is_tensor = self.i64().const_int(
            if elem == ScalarTy::Object {
                4
            } else {
                ScalarTy::list_of(elem).elem_tag()
            },
            false,
        );
        for (i, target) in targets.iter().enumerate() {
            let ExprKind::Ident(name) = &target.kind else {
                self.emit_drop_list(handle, lty)?;
                return err("destructuring targets are plain names in the compiled subset");
            };
            let idx = self.i64().const_int(i as u64, false);
            let function = self
                .module
                .get_function("galva_rt_list_get")
                .expect("declared in the runtime");
            let call = self
                .builder
                .build_call(
                    function,
                    &[handle.into(), idx.into(), is_tensor.into()],
                    "ldget",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
                call.try_as_basic_value()
            else {
                self.emit_drop_list(handle, lty)?;
                return err("list read did not return a word — internal error");
            };
            let element = self.unmarshal_list_elem(word, lty)?;
            // The oracle's rule: destructuring writes the nearest existing
            // binding or declares fresh — reassignment is the optimizer-loop
            // pattern (`w, b = updated`), with the same ownership discipline
            // as plain assignment.
            let existing = self
                .slots
                .get(name)
                .copied()
                .or_else(|| self.globals.get(name).copied());
            if let Some((slot, existing_ty)) = existing {
                if existing_ty != elem {
                    self.drop_value(element)?;
                    self.emit_drop_list(handle, lty)?;
                    return err(format!(
                        "`{name}` changes type through destructuring — a variable keeps one type in the compiled subset"
                    ));
                }
                if let Val::Object(_, shape) = element {
                    self.obj_var_shapes.insert(name.clone(), shape);
                }
                let stored: inkwell::values::BasicValueEnum = match element {
                    Val::Int(x) | Val::Bool(x) => x.into(),
                    Val::Float(x) => x.into(),
                    Val::Tensor(x) => x.into(),
                    Val::Text(x) => x.into(),
                    Val::Object(x, _) => x.into(),
                    Val::LayerInstance(x, _) => x.into(),
                    Val::List(_, _)
                    | Val::Chain(_, _)
                    | Val::Closure(_, _)
                    | Val::Tokenizer(_)
                    | Val::NoneLit
                    | Val::Holey(_) => {
                        self.emit_drop_list(handle, lty)?;
                        return err(
                            "lists of lists, layers or closures are not in the compiled subset",
                        );
                    }
                };
                if existing_ty.is_runtime_object() {
                    let old = self
                        .builder
                        .build_load(
                            self.context.ptr_type(inkwell::AddressSpace::default()),
                            slot,
                            "dest_old",
                        )
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                        .into_pointer_value();
                    if existing_ty == ScalarTy::Tensor {
                        self.emit_drop(old)?;
                    } else if existing_ty == ScalarTy::Text {
                        self.emit_drop_str(old)?;
                    } else if existing_ty == ScalarTy::Object
                        || matches!(
                            existing_ty,
                            ScalarTy::LayerType(_) | ScalarTy::ClosureType(_)
                        )
                    {
                        self.emit_drop_obj(old)?;
                    } else {
                        self.emit_drop_list(old, existing_ty)?;
                    }
                }
                self.builder
                    .build_store(slot, stored)
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                continue;
            }
            if let Some(scope) = self.scopes.last_mut() {
                scope.push(name.clone());
            }
            if let Val::Object(_, shape) = element {
                self.obj_var_shapes.insert(name.clone(), shape);
            }
            let slot = self.alloca(name, elem);
            let stored: inkwell::values::BasicValueEnum = match element {
                Val::Int(x) | Val::Bool(x) => x.into(),
                Val::Float(x) => x.into(),
                Val::Tensor(x) => x.into(),
                Val::Text(x) => x.into(),
                Val::Object(x, _) => x.into(),
                Val::LayerInstance(x, _) => x.into(),
                Val::List(_, _)
                | Val::Chain(_, _)
                | Val::Closure(_, _)
                | Val::Tokenizer(_)
                | Val::NoneLit
                | Val::Holey(_) => {
                    self.emit_drop_list(handle, lty)?;
                    return err(
                        "lists of lists, chains or closures are not in the compiled subset",
                    );
                }
            };
            self.builder
                .build_store(slot, stored)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        self.emit_drop_list(handle, lty)?;
        Ok(())
    }

    /// `for i in a..b` — the integer range loop, iterating by incrementing
    /// the loop variable slot. The variable dies with the loop's scope.
    /// `repeat n as i { … }` — a counted loop. The interpreter evaluates it
    /// to `none`; the compiled subset has no none yet, so the expression
    /// yields a zero integer — unobservable in statement position, which is
    /// the only documented use until optionals land.
    /// The free identifiers of one expression that a lambda would capture:
    /// every ident that is not a parameter of the lambda itself, nor of a
    /// nested lambda. Whether they truly are captures — visible slots or
    /// globals of the creating scope — is decided at creation time.
    fn free_idents(expr: &galva_syntax::ast::Expr, bound: &mut Vec<String>, out: &mut Vec<String>) {
        use galva_syntax::ast::ExprKind as EK;
        match &expr.kind {
            EK::Ident(name) => {
                if !bound.iter().any(|b| b == name) && !out.iter().any(|o| o == name) {
                    out.push(name.clone());
                }
            }
            EK::Unary { operand, .. } => Self::free_idents(operand, bound, out),
            EK::At { object, spec } => {
                Self::free_idents(object, bound, out);
                Self::free_idents(spec, bound, out);
            }
            EK::Binary { left, right, .. } => {
                Self::free_idents(left, bound, out);
                Self::free_idents(right, bound, out);
            }
            EK::Call {
                callee,
                args,
                block,
                ..
            } => {
                Self::free_idents(callee, bound, out);
                for arg in args {
                    Self::free_idents(&arg.value, bound, out);
                }
                if let Some(block) = block {
                    for stmt in &block.stmts {
                        Self::free_idents_stmt(stmt, bound, out);
                    }
                }
            }
            EK::Member { object, .. } => Self::free_idents(object, bound, out),
            EK::Index { object, indices } => {
                Self::free_idents(object, bound, out);
                for index in indices {
                    Self::free_idents(index, bound, out);
                }
            }
            EK::List(entries) => {
                for entry in entries {
                    Self::free_idents(&entry.value, bound, out);
                }
            }
            EK::Object(entries) => {
                for entry in entries {
                    match &entry.value {
                        Some(value) => Self::free_idents(value, bound, out),
                        // `{ shorthand }` reads the variable of the key's name.
                        None => {
                            if !bound.iter().any(|b| b == &entry.key.name)
                                && !out.iter().any(|o| o == &entry.key.name)
                            {
                                out.push(entry.key.name.clone());
                            }
                        }
                    }
                }
            }
            EK::Range { start, end, .. } => {
                Self::free_idents(start, bound, out);
                Self::free_idents(end, bound, out);
            }
            EK::Lambda { params, body } => {
                let before = bound.len();
                for param in params {
                    bound.push(param.name.name.clone());
                }
                Self::free_idents(body, bound, out);
                bound.truncate(before);
            }
            EK::Repeat { count, var, body } => {
                Self::free_idents(count, bound, out);
                let before = bound.len();
                if let Some(var) = var {
                    bound.push(var.name.clone());
                }
                for stmt in &body.stmts {
                    Self::free_idents_stmt(stmt, bound, out);
                }
                bound.truncate(before);
            }
            EK::TextInterp(parts) => {
                for part in parts {
                    if let galva_syntax::ast::InterpPart::Expr(e) = part {
                        Self::free_idents(e, bound, out);
                    }
                }
            }
            EK::Int(_)
            | EK::Float(_)
            | EK::Unit { .. }
            | EK::Percent(_)
            | EK::Text(_)
            | EK::Bool(_)
            | EK::NoneLit => {}
        }
    }

    fn free_idents_stmt(
        stmt: &galva_syntax::ast::Stmt,
        bound: &mut Vec<String>,
        out: &mut Vec<String>,
    ) {
        use galva_syntax::ast::StmtKind as SK;
        match &stmt.kind {
            SK::Expr(e) => Self::free_idents(e, bound, out),
            SK::Assign { targets, value, .. } => {
                Self::free_idents(value, bound, out);
                for target in targets {
                    Self::free_idents(target, bound, out);
                }
            }
            SK::Return(Some(e)) => Self::free_idents(e, bound, out),
            _ => {}
        }
    }

    /// Calling a closure: the body compiled once per closure type, the
    /// capture store passed as the hidden first word — the run-dispatch
    /// design of layers, generalized (ADR 0005).
    fn call_closure_typed(
        &mut self,
        store: inkwell::values::PointerValue<'ctx>,
        ct: usize,
        args: Vec<(Option<String>, Val<'ctx>)>,
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(info) = self.closure_types.get(ct).cloned() else {
            self.emit_drop_obj(store)?;
            return err("internal: unknown closure type at call".to_string());
        };
        // Positional binding only — lambdas do not carry defaults in the
        // compiled subset yet, honestly rejected.
        if args.iter().any(|(n, _)| n.is_some()) {
            self.emit_drop_obj(store)?;
            return err("named arguments do not apply to lambdas in the compiled subset yet");
        }
        if args.len() != info.params.len() {
            self.emit_drop_obj(store)?;
            return err(format!(
                "this lambda takes {} argument(s) — {} were given",
                info.params.len(),
                args.len()
            ));
        }
        let mut key_types: Vec<Option<ScalarTy>> = vec![];
        let mut supplied: Vec<Val<'ctx>> = vec![];
        for (_, v) in args.into_iter() {
            key_types.push(Some(match &v {
                Val::Int(_) => ScalarTy::Int,
                Val::Float(_) => ScalarTy::Float,
                Val::Bool(_) => ScalarTy::Bool,
                Val::Tensor(_) => ScalarTy::Tensor,
                Val::List(_, lty) => *lty,
                Val::Text(_) => ScalarTy::Text,
                Val::Object(_, _) => ScalarTy::Object,
                Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
                Val::Chain(_, ct2) => ScalarTy::ChainType(*ct2),
                Val::Closure(_, ct2) => ScalarTy::ClosureType(*ct2),
                Val::Tokenizer(_) => ScalarTy::Tokenizer,
                Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
            }));
            supplied.push(v);
        }
        let key = (format!("closure:{ct}"), key_types);
        let shapes: Vec<Option<usize>> = supplied
            .iter()
            .map(|v| {
                if let Val::Object(_, shape) = v {
                    Some(*shape)
                } else {
                    None
                }
            })
            .collect();
        self.pin_param_shapes(&key, &shapes)?;
        if !self.specializations.contains_key(&key) {
            self.compile_closure_body(&key, ct)?;
        }
        let function = self
            .specializations
            .get(&key)
            .copied()
            .expect("compiled above");
        // Marshal: hidden store word first, then the arguments in order.
        let store_word = self
            .builder
            .build_ptr_to_int(store, self.i64(), "clstore")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let mut words = vec![store_word.into()];
        for v in supplied {
            words.push(self.marshal_out(v)?.into());
        }
        let call = self
            .builder
            .build_call(function, &words, "closurecall")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_obj(store)?;
        let either::Either::Left(word) = call.try_as_basic_value() else {
            return err("a closure body did not return a word — internal error");
        };
        let return_ty = self.ret_types.get(&key).copied().unwrap_or(ScalarTy::Int);
        self.unmarshal_boundary(word.into_int_value(), return_ty, &key)
    }

    /// The body specialization: captures resolve through the hidden store,
    /// parameters are plain slots — exactly the oracle's scope nesting.
    fn compile_closure_body(
        &mut self,
        key: &(String, Vec<Option<ScalarTy>>),
        ct: usize,
    ) -> Result<(), CompileError> {
        let info = self
            .closure_types
            .get(ct)
            .cloned()
            .expect("checked by caller");
        let (key_name, types) = key;
        let supplied_count = types.iter().flatten().count();
        let mangled = format!(
            "galva_closure_{}_{}",
            ct,
            types
                .iter()
                .map(|t| match t {
                    Some(ScalarTy::Int) => "i",
                    Some(ScalarTy::Float) => "f",
                    Some(ScalarTy::Bool) => "b",
                    Some(ScalarTy::Tensor) => "t",
                    Some(_) => "p",
                    None => "d",
                })
                .collect::<String>()
        );
        let fn_type = self
            .i64()
            .fn_type(&vec![self.i64().into(); supplied_count + 1], false);
        let function = self.module.add_function(&mangled, fn_type, None);
        self.specializations.insert(key.clone(), function);
        self.compiling.push(key.clone());

        let saved_block = self.builder.get_insert_block();
        let saved_slots = std::mem::take(&mut self.slots);
        let saved_backed = std::mem::take(&mut self.store_backed);
        let saved_obj_shapes = std::mem::take(&mut self.obj_var_shapes);
        let saved_scopes = std::mem::take(&mut self.scopes);

        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.begin_scope();

        // The hidden first word is the capture store — borrowed, never
        // dropped here. Captured names resolve through it via store_backed,
        // the very same redirection the creating scope uses.
        let store_word = function
            .get_nth_param(0)
            .expect("the hidden store word")
            .into_int_value();
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        let store = self
            .builder
            .build_int_to_ptr(store_word, ptr_ty, "clcapture")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        for (name, ty, shape) in &info.captures {
            self.store_backed.insert(name.clone(), (store, *ty, *shape));
        }

        // Parameters bind as plain slots, in order after the hidden word.
        for (word_index, (i, param)) in (1u32..).zip(info.params.iter().enumerate()) {
            let ty = types[i].expect("lambdas supply every parameter");
            let word = function
                .get_nth_param(word_index)
                .ok_or_else(|| CompileError::bare("missing parameter value".to_string()))?
                .into_int_value();
            let v = if ty == ScalarTy::Object {
                let shape = self
                    .param_obj_shapes
                    .get(key)
                    .and_then(|shapes| shapes.get(i).copied().flatten());
                let Some(shape) = shape else {
                    return err("internal: object parameter without its pinned shape".to_string());
                };
                Val::Object(
                    self.builder
                        .build_int_to_ptr(word, ptr_ty, "upo")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    shape,
                )
            } else {
                self.unmarshal_in(word, ty)?
            };
            if let Val::Object(_, shape) = v {
                self.obj_var_shapes.insert(param.name.name.clone(), shape);
            }
            let slot = self.alloca(&param.name.name, ty);
            let raw: inkwell::values::BasicValueEnum = match v {
                Val::Int(x) | Val::Bool(x) => x.into(),
                Val::Float(x) => x.into(),
                Val::Tensor(p)
                | Val::List(p, _)
                | Val::Text(p)
                | Val::Object(p, _)
                | Val::LayerInstance(p, _)
                | Val::Chain(p, _)
                | Val::Closure(p, _)
                | Val::Tokenizer(p)
                | Val::Holey(p) => p.into(),
                Val::NoneLit => self
                    .context
                    .ptr_type(inkwell::AddressSpace::default())
                    .const_null()
                    .into(),
            };
            self.builder
                .build_store(slot, raw)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            if let Some(scope) = self.scopes.last_mut() {
                scope.push(param.name.name.clone());
            }
        }

        // The body is one expression — evaluate, marshal out, return.
        let result = self.expr(&info.body)?;
        let result_ty = match &result {
            Val::Int(_) => ScalarTy::Int,
            Val::Float(_) => ScalarTy::Float,
            Val::Bool(_) => ScalarTy::Bool,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::List(_, lty) => *lty,
            Val::Text(_) => ScalarTy::Text,
            Val::Object(_, _) => ScalarTy::Object,
            Val::LayerInstance(_, lt) => ScalarTy::LayerType(*lt),
            Val::Chain(_, ct2) => ScalarTy::ChainType(*ct2),
            Val::Closure(_, ct2) => ScalarTy::ClosureType(*ct2),
            Val::Tokenizer(_) => ScalarTy::Tokenizer,
            Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
        };
        let shape = if let Val::Object(_, shape) = result {
            Some(shape)
        } else {
            None
        };
        self.record_return_type(result_ty, shape)?;
        let word = self.marshal_out(result)?;
        self.emit_drop_all_slots()?;
        self.builder
            .build_return(Some(&word))
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.slots = saved_slots;
        self.store_backed = saved_backed;
        self.obj_var_shapes = saved_obj_shapes;
        self.scopes = saved_scopes;
        if let Some(block) = saved_block {
            self.builder.position_at_end(block);
        }
        self.compiling.retain(|k| k != key);
        let _ = key_name;
        Ok(())
    }

    /// `x => body` — closure creation (ADR 0005). Capture analysis is
    /// compile-time and exact: free idents that resolve to slots or globals
    /// of this scope move into one shared object store; from here on, every
    /// read and write of those variables — outside and inside alike — goes
    /// through the store, which is what "capture by reference" means.
    fn compile_lambda(
        &mut self,
        params: &[galva_syntax::ast::Param],
        body: &galva_syntax::ast::Expr,
    ) -> Result<Val<'ctx>, CompileError> {
        let mut bound: Vec<String> = params.iter().map(|p| p.name.name.clone()).collect();
        let mut free: Vec<String> = Vec::new();
        Self::free_idents(body, &mut bound, &mut free);
        // A capture is a free ident visible here — local slot or global.
        let mut captures: Vec<(String, ScalarTy, Option<usize>)> = Vec::new();
        for name in &free {
            let visible = self
                .slots
                .get(name)
                .or_else(|| self.globals.get(name))
                .map(|(_, ty)| *ty);
            if let Some(ty) = visible {
                let shape = if ty == ScalarTy::Object {
                    self.obj_var_shapes.get(name).copied()
                } else {
                    None
                };
                captures.push((name.clone(), ty, shape));
            }
            // Anything else resolves at call time exactly the way it does in
            // the oracle — builtins, functions, nothing at all.
        }

        let store = self.rt_call_tensor("galva_rt_obj_new", &[])?;
        // Each capture: obj_set clones the value in, the variable keeps its
        // own handle — both are the same reference object underneath, and
        // from now on they can only diverge through writes, which the store
        // backing makes impossible.
        for (name, _, _) in &captures {
            let v = self.load(name)?;
            self.emit_member_write(store, name, v)?;
        }

        // The anchor keeps the store alive in this scope independently of the
        // closure value itself — a capture store is shared state, not a
        // detail of one closure object.
        let anchor = self
            .rt_call_tensor("galva_rt_obj_clone", &[store.into()])
            .unwrap_or(store);
        // Redirect: subsequent loads and assignments of captured names in
        // this scope compile through the store.
        for (name, ty, shape) in &captures {
            self.store_backed
                .insert(name.clone(), (anchor, *ty, *shape));
        }
        // The anchor dies at scope end like every handle — park it in a
        // hidden slot the drop machinery owns.
        let anchor_slot = self.alloca(
            &format!("closure_anchor_{}", self.closure_types.len()),
            ScalarTy::Object,
        );
        self.builder
            .build_store(anchor_slot, anchor)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(format!("closure_anchor_{}", self.closure_types.len()));
        }

        self.closure_types.push(ClosureTypeInfo {
            captures,
            params: params.to_vec(),
            body: body.clone(),
        });
        let ct = self.closure_types.len() - 1;
        Ok(Val::Closure(store, ct))
    }

    /// `repeat n as i { A(…) B(…) }` in member position — the chain
    /// constructor. Compiles to one runtime loop: every iteration evaluates
    /// the lines (layer instantiations, with `i` bound) and pushes each
    /// handle into the chain list. The compile-time chain type is the fixed
    /// sequence of line layer types, captured while the body compiles once —
    /// invocation later unrolls over exactly it (ADR 0004).
    fn compile_chain_construction(
        &mut self,
        count: &Expr,
        var: &Option<galva_syntax::ast::Ident>,
        body: &galva_syntax::ast::Block,
    ) -> Result<Val<'ctx>, CompileError> {
        // Every line must be a bare expression — the oracle's words: one per
        // line, no assignments — and each must instantiate a layer, because
        // invocation dispatches on layer types.
        for inner in &body.stmts {
            let galva_syntax::ast::StmtKind::Expr(line) = &inner.kind else {
                return err(
                    "a repeat chain applies bare layer lines — one per line, no assignments",
                );
            };
            if !matches!(line.kind, galva_syntax::ast::ExprKind::Call { .. }) {
                return err("chain lines instantiate layers — `Attention(…)`, one per line");
            }
        }
        let count_val = self.expr(count)?;
        let count_v = self.as_int(count_val)?;
        let chain = self.rt_call_tensor("galva_rt_list_new", &[])?;
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        self.begin_scope();
        let idx_slot = self.temp_alloca("chain_idx", ScalarTy::Int);
        self.builder
            .build_store(idx_slot, self.i64().const_zero())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        if let Some(var) = var {
            let slot = self.alloca(&var.name, ScalarTy::Int);
            self.slots.insert(var.name.clone(), (slot, ScalarTy::Int));
            if let Some(scope) = self.scopes.last_mut() {
                scope.push(var.name.clone());
            }
        }

        let cond_block = self.context.append_basic_block(function, "chain_cond");
        let body_block = self.context.append_basic_block(function, "chain_body");
        let inc_block = self.context.append_basic_block(function, "chain_inc");
        let after_block = self.context.append_basic_block(function, "chain_after");
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(cond_block);
        let cur = self
            .builder
            .build_load(self.i64(), idx_slot, "chain_cur")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let cont = self
            .builder
            .build_int_compare(inkwell::IntPredicate::SLT, cur, count_v, "chain_cont")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(cont, body_block, after_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(body_block);
        // Bind the iteration variable for the line expressions.
        if let Some(var) = var {
            let (slot, _) = self.slots[&var.name.clone()];
            self.builder
                .build_store(slot, cur)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        let mut line_types: Vec<usize> = Vec::new();
        for inner in &body.stmts {
            let galva_syntax::ast::StmtKind::Expr(line) = &inner.kind else {
                unreachable!("checked above")
            };
            let v = self.expr(line)?;
            let Val::LayerInstance(handle, lt) = v else {
                self.drop_value(v)?;
                self.emit_drop_list(chain, ScalarTy::ChainType(0))?;
                return err("chain lines must instantiate layers — nothing else compiles here");
            };
            line_types.push(lt);
            // The list owns its clone — the original drops right after,
            // exactly like every push.
            let tag4 = self.i64().const_int(4, false);
            let word = self
                .builder
                .build_ptr_to_int(handle, self.i64(), "chainword")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let push_fn = self
                .module
                .get_function("galva_rt_list_push")
                .expect("declared in the runtime");
            self.builder
                .build_call(
                    push_fn,
                    &[chain.into(), word.into(), tag4.into()],
                    "chainpush",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            self.emit_drop_obj(handle)?;
        }
        self.builder
            .build_unconditional_branch(inc_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(inc_block);
        let cur2 = self
            .builder
            .build_load(self.i64(), idx_slot, "chain_cur2")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(cur2, self.i64().const_int(1, false), "chain_next")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(idx_slot, next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(after_block);
        self.end_scope()?;
        // Homogeneous repetition: every line type sequence must be identical
        // across the lines — they are, by construction, since the same code
        // compiles once. Register the chain type.
        self.chain_types.push(line_types);
        let ct = self.chain_types.len() - 1;
        Ok(Val::Chain(chain, ct))
    }

    fn compile_repeat(
        &mut self,
        count: &Expr,
        var: &Option<galva_syntax::ast::Ident>,
        body: &galva_syntax::ast::Block,
    ) -> Result<Val<'ctx>, CompileError> {
        let count_val = self.expr(count)?;
        let count_v = self.as_int(count_val)?;
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        self.begin_scope();
        let idx_slot = self.temp_alloca("repeat_idx", ScalarTy::Int);
        if let Some(scope) = self.scopes.last_mut() {
            scope.push("repeat_idx".to_string());
        }
        self.builder
            .build_store(idx_slot, self.i64().const_zero())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let var_slot = var.as_ref().map(|v| {
            let slot = self.alloca(&v.name, ScalarTy::Int);
            if let Some(scope) = self.scopes.last_mut() {
                scope.push(v.name.clone());
            }
            slot
        });

        let cond_block = self.context.append_basic_block(function, "rep_cond");
        let body_block = self.context.append_basic_block(function, "rep_body");
        let inc_block = self.context.append_basic_block(function, "rep_inc");
        let after_block = self.context.append_basic_block(function, "rep_after");
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(cond_block);
        let cur = self
            .builder
            .build_load(self.i64(), idx_slot, "rep_cur")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let keep_going = self
            .builder
            .build_int_compare(IntPredicate::SLT, cur, count_v, "rep_cond")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(keep_going, body_block, after_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(body_block);
        if let Some(slot) = var_slot {
            let cur2 = self
                .builder
                .build_load(self.i64(), idx_slot, "rep_cur2")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            self.builder
                .build_store(slot, cur2)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        let depth = self.scopes.len();
        self.loop_stack.push((after_block, inc_block, depth));
        self.begin_scope();
        self.block(body)?;
        self.end_scope()?;
        self.loop_stack.pop();
        self.jump_unless_terminated(inc_block)?;

        self.builder.position_at_end(inc_block);
        let cur3 = self
            .builder
            .build_load(self.i64(), idx_slot, "rep_cur3")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(cur3, self.i64().const_int(1, false), "rep_next")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(idx_slot, next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(after_block);
        self.end_scope()?;
        Ok(Val::Int(self.i64().const_zero()))
    }

    fn for_range_loop(
        &mut self,
        var: &str,
        iter: &Expr,
        body: &galva_syntax::ast::Block,
    ) -> Result<(), CompileError> {
        let ExprKind::Range {
            start,
            end,
            inclusive,
        } = &iter.kind
        else {
            return err("for_range_loop compiles ranges only — internal error");
        };
        let start_val = self.expr(start)?;
        let end_val = self.expr(end)?;
        let start_v = self.as_int(start_val)?;
        let end_v = self.as_int(end_val)?;
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let slot = self.alloca(var, ScalarTy::Int);
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(var.to_string());
        }
        self.builder
            .build_store(slot, start_v)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        // The hidden iteration counter of ADR 0006 — a plain integer slot
        // invisible to user code, incremented on the back-edge like the
        // oracle's counter.
        let counter_slot = self.temp_alloca("every_counter", ScalarTy::Int);
        self.builder
            .build_store(counter_slot, self.i64().const_int(0, false))
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        let cond_block = self.context.append_basic_block(function, "for_cond");
        let body_block = self.context.append_basic_block(function, "for_body");
        let after_block = self.context.append_basic_block(function, "for_after");
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(cond_block);
        let loaded = self.load(var)?;
        let current = self.as_int(loaded)?;
        let limit = if *inclusive {
            end_v
        } else {
            self.builder
                .build_int_sub(end_v, self.i64().const_int(1, false), "limit")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
        };
        let keep_going = self
            .builder
            .build_int_compare(IntPredicate::SLE, current, limit, "cond")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(keep_going, body_block, after_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        let inc_block = self.context.append_basic_block(function, "for_inc");
        self.builder.position_at_end(body_block);
        let depth = self.scopes.len();
        self.loop_stack.push((after_block, inc_block, depth));
        self.loop_counters.push(counter_slot);
        self.begin_scope();
        self.block(body)?;
        self.end_scope()?;
        self.loop_stack.pop();
        self.loop_counters.pop();
        self.jump_unless_terminated(inc_block)?;

        self.builder.position_at_end(inc_block);
        // Iteration count first — completed iterations, exactly the oracle.
        let count_loaded = self
            .builder
            .build_load(self.i64(), counter_slot, "everycount")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let count_next = self
            .builder
            .build_int_add(count_loaded, self.i64().const_int(1, false), "everynext")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(counter_slot, count_next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let loaded = self.load(var)?;
        let current = self.as_int(loaded)?;
        let next = self
            .builder
            .build_int_add(current, self.i64().const_int(1, false), "next")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(slot, next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(after_block);
        Ok(())
    }

    /// `for p in xs` — compiles to a hidden index loop. The element of each
    /// iteration is owned by the loop variable slot: initialized to null,
    /// the previous element dropped before each store, the last one dropped
    /// by the ordinary scope machinery. The list itself is dropped after.
    fn for_list_loop(
        &mut self,
        var: &str,
        iter: &Expr,
        body: &galva_syntax::ast::Block,
    ) -> Result<(), CompileError> {
        let iv = self.expr(iter)?;
        let Val::List(list, lty) = iv else {
            self.drop_value(iv)?;
            return err("`for` iterates over a range or a list in the compiled subset");
        };
        let Some(elem) = lty.list_elem() else {
            self.emit_drop_list(list, lty)?;
            return err("iterating an untyped empty list — its element type never appeared");
        };
        if self.slots.contains_key(var) {
            self.emit_drop_list(list, lty)?;
            return err(format!(
                "`{var}` already exists — a loop variable is fresh in the compiled subset"
            ));
        }
        let len_fn = self
            .module
            .get_function("galva_rt_list_len")
            .expect("declared in the runtime");
        let len_call = self
            .builder
            .build_call(len_fn, &[list.into()], "forlen")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(len)) =
            len_call.try_as_basic_value()
        else {
            self.emit_drop_list(list, lty)?;
            return err("list length did not return an integer — internal error");
        };
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        // The hidden index and the loop variable slots.
        let idx_slot = self.alloca(&format!("{var}_idx"), ScalarTy::Int);
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(format!("{var}_idx"));
        }
        self.builder
            .build_store(idx_slot, self.i64().const_zero())
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let slot = self.alloca(var, elem);
        // Null/zero initial content — the unconditional drop inside the loop
        // is safe on null (the runtime guards it).
        let zero: inkwell::values::BasicValueEnum = match elem {
            ScalarTy::Tensor | ScalarTy::Text => self
                .context
                .ptr_type(inkwell::AddressSpace::default())
                .const_null()
                .into(),
            _ => self.i64().const_zero().into(),
        };
        self.builder
            .build_store(slot, zero)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        // Register so the final element drops at scope end.
        if let Some(scope) = self.scopes.last_mut() {
            scope.push(var.to_string());
        }

        let cond_block = self.context.append_basic_block(function, "forl_cond");
        let body_block = self.context.append_basic_block(function, "forl_body");
        let after_block = self.context.append_basic_block(function, "forl_after");
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(cond_block);
        let cur = self
            .builder
            .build_load(self.i64(), idx_slot, "forl_cur")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let keep_going = self
            .builder
            .build_int_compare(IntPredicate::SLT, cur, len, "forl_cond")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_conditional_branch(keep_going, body_block, after_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(body_block);
        // Extract this iteration's element — owned by the loop variable.
        let is_tensor = self.i64().const_int(
            if elem == ScalarTy::Object {
                4
            } else {
                ScalarTy::list_of(elem).elem_tag()
            },
            false,
        );
        let get_fn = self
            .module
            .get_function("galva_rt_list_get")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                get_fn,
                &[list.into(), cur.into(), is_tensor.into()],
                "forl_get",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            self.emit_drop_list(list, lty)?;
            return err("list read did not return a word — internal error");
        };
        // Drop the previous iteration's element, store the new one.
        if elem == ScalarTy::Tensor
            || elem == ScalarTy::Text
            || elem == ScalarTy::Object
            || matches!(elem, ScalarTy::LayerType(_))
        {
            let old = self
                .builder
                .build_load(
                    self.context.ptr_type(inkwell::AddressSpace::default()),
                    slot,
                    "forl_old",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                .into_pointer_value();
            if elem == ScalarTy::Tensor {
                self.emit_drop(old)?;
            } else if elem == ScalarTy::Object || matches!(elem, ScalarTy::LayerType(_)) {
                self.emit_drop_obj(old)?;
            } else {
                self.emit_drop_str(old)?;
            }
        }
        let element = self.unmarshal_list_elem(word, lty)?;
        if let Val::Object(_, shape) = element {
            self.obj_var_shapes.insert(var.to_string(), shape);
        }
        let stored: inkwell::values::BasicValueEnum = match element {
            Val::Int(x) | Val::Bool(x) => x.into(),
            Val::Float(x) => x.into(),
            Val::Tensor(x) => x.into(),
            Val::Text(x) => x.into(),
            Val::Object(x, _) => x.into(),
            Val::LayerInstance(x, _) => x.into(),
            Val::List(_, _)
            | Val::Chain(_, _)
            | Val::Closure(_, _)
            | Val::Tokenizer(_)
            | Val::NoneLit
            | Val::Holey(_) => {
                self.emit_drop_list(list, lty)?;
                return err("lists of lists, layers or closures are not in the compiled subset");
            }
        };
        self.builder
            .build_store(slot, stored)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        let inc_block = self.context.append_basic_block(function, "forl_inc");
        let depth = self.scopes.len();
        self.loop_stack.push((after_block, inc_block, depth));
        // The element index counts iterations exactly as ADR 0006 requires —
        // zeroed before the loop, incremented once on the back-edge — so it
        // serves as the every-counter directly, no hidden slot needed.
        self.loop_counters.push(idx_slot);
        self.begin_scope();
        self.block(body)?;
        self.end_scope()?;
        self.loop_stack.pop();
        self.loop_counters.pop();
        self.jump_unless_terminated(inc_block)?;

        self.builder.position_at_end(inc_block);
        let cur = self
            .builder
            .build_load(self.i64(), idx_slot, "forl_cur2")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_int_value();
        let next = self
            .builder
            .build_int_add(cur, self.i64().const_int(1, false), "forl_next")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(idx_slot, next)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(cond_block)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder.position_at_end(after_block);
        self.emit_drop_list(list, lty)?;
        Ok(())
    }

    /// `xs.push(v)` — mutation through the reference: the element type is
    /// fixed by the first push ever observed on this list's type.
    fn list_push_call(
        &mut self,
        object: &Expr,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`push` takes one argument");
        }
        // `obj.ms.push(v)` — the list member is a shared reference, so the
        // push mutates the one underlying list the object already holds; the
        // compile-time member type upgrades in the host's shape exactly like
        // a plain variable's first push upgrades its slot type.
        if let ExprKind::Member {
            object: host_expr,
            name: member,
        } = &object.kind
        {
            return self.member_push_call(host_expr, &member.name.clone(), args);
        }
        // The object must be a plain variable for the type to upgrade in
        // place — `xs = []` learns its element type at the first push.
        let ExprKind::Ident(var) = &object.kind else {
            return err("`push` compiles on plain list variables for now");
        };
        let Some((_, slot_ty)) = self.slots.get(&var.clone()).copied() else {
            return err(format!("`{var}` is not defined here"));
        };
        if !slot_ty.is_list() {
            return err(format!("`{var}` is not a list — `push` needs one"));
        }
        let v = self.expr(&args[0].value)?;
        let mut obj_shape: Option<usize> = None;
        let vt = match v {
            Val::Int(_) => ScalarTy::Int,
            Val::Float(_) => ScalarTy::Float,
            Val::Bool(_) => ScalarTy::Bool,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::Text(_) => ScalarTy::Text,
            Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
            Val::Chain(_, _) | Val::Closure(_, _) | Val::Tokenizer(_) => {
                self.drop_value(v)?;
                return err(
                    "lists of chains, closures or tokenizers are not in the compiled subset yet",
                );
            }
            Val::List(_, lty) => {
                if lty.list_elem().is_some_and(|e| e.is_list()) || lty == ScalarTy::ListEmpty {
                    self.drop_value(v)?;
                    return err(
                        "pushing lists nested deeper than two levels is not in the compiled subset yet",
                    );
                }
                lty
            }
            Val::Object(_, shape) => {
                // Homogeneous like everything else: the shape is part of the
                // element type, so a different-shaped object mismatches below.
                obj_shape = Some(shape);
                ScalarTy::Object
            }
            Val::NoneLit | Val::Holey(_) => {
                self.drop_value(v)?;
                return err("lists of none are not in the compiled subset yet");
            }
        };
        // Type check or upgrade — an empty list learns its type exactly once.
        let want = match obj_shape {
            Some(shape) => ScalarTy::ListObject(shape),
            None => ScalarTy::list_of(vt),
        };
        let final_ty = match slot_ty {
            ScalarTy::ListEmpty => want,
            t if t == want => t,
            other => {
                self.drop_value(v)?;
                return err(format!(
                    "`{var}` holds {other:?} — a list keeps one element type"
                ));
            }
        };
        if slot_ty == ScalarTy::ListEmpty {
            self.slots
                .insert(var.clone(), (self.slots[var].0, final_ty));
            if self.globals.contains_key(var.as_str()) {
                let gslot = self.globals[var.as_str()].0;
                self.globals.insert(var.clone(), (gslot, final_ty));
            }
        }
        let handle = match self.load(var)? {
            Val::List(h, _) => h,
            _ => return err("internal: a list variable did not load as a list"),
        };
        self.list_push_value(handle, v, vt)?;
        self.emit_drop_list(handle, final_ty)?;
        Ok(Val::Int(self.i64().const_int(0, false)))
    }

    /// `host.member.push(v)` — push through a member access. The host must
    /// be a plain variable: the element-type upgrade writes into its shape,
    /// and shapes bind to variables in the compiled subset.
    fn member_push_call(
        &mut self,
        host_expr: &Expr,
        member: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`push` takes one argument");
        }
        let ExprKind::Ident(host_var) = &host_expr.kind else {
            return err("`push` on members compiles through a plain object variable for now");
        };
        let host = self.expr(host_expr)?;
        let Val::Object(handle, shape) = host else {
            self.drop_value(host)?;
            return err("`push` on members needs an object holding the list");
        };
        let Some((_, member_ty)) = self
            .obj_shapes
            .get(shape)
            .and_then(|keys| keys.iter().find(|(k, _)| k == member))
            .cloned()
        else {
            self.emit_drop_obj(handle)?;
            return err(format!("this object has no key `{member}` at compile time"));
        };
        if !member_ty.is_list() {
            self.emit_drop_obj(handle)?;
            return err(format!("`{member}` is not a list — `push` needs one"));
        }
        let v = self.expr(&args[0].value)?;
        let mut obj_elem_shape: Option<usize> = None;
        let vt = match v {
            Val::Int(_) => ScalarTy::Int,
            Val::Float(_) => ScalarTy::Float,
            Val::Bool(_) => ScalarTy::Bool,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::Text(_) => ScalarTy::Text,
            Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
            Val::Chain(_, _) | Val::Closure(_, _) | Val::Tokenizer(_) => {
                self.drop_value(v)?;
                self.emit_drop_obj(handle)?;
                return err(
                    "lists of chains, closures or tokenizers are not in the compiled subset yet",
                );
            }
            Val::List(_, lty) => {
                if lty.list_elem().is_some_and(|e| e.is_list()) || lty == ScalarTy::ListEmpty {
                    self.drop_value(v)?;
                    self.emit_drop_obj(handle)?;
                    return err(
                        "pushing lists nested deeper than two levels is not in the compiled subset yet",
                    );
                }
                lty
            }
            Val::Object(_, shape) => {
                obj_elem_shape = Some(shape);
                ScalarTy::Object
            }
            Val::NoneLit | Val::Holey(_) => {
                self.drop_value(v)?;
                self.emit_drop_obj(handle)?;
                return err("lists of none are not in the compiled subset yet");
            }
        };
        let want = match obj_elem_shape {
            Some(shape) => ScalarTy::ListObject(shape),
            None => ScalarTy::list_of(vt),
        };
        let final_ty = match member_ty {
            ScalarTy::ListEmpty => want,
            t if t == want => t,
            other => {
                self.drop_value(v)?;
                self.emit_drop_obj(handle)?;
                return err(format!(
                    "`{member}` holds {other:?} — a list keeps one element type"
                ));
            }
        };
        // The upgrade writes into the host variable's shape — the same
        // machinery as a member write, because it is the same fact.
        if member_ty == ScalarTy::ListEmpty {
            let mut keys = self.obj_shapes.get(shape).cloned().unwrap_or_default();
            if let Some(entry) = keys.iter_mut().find(|(k, _)| k == member) {
                entry.1 = final_ty;
            }
            let extended = self.register_obj_shape(keys);
            self.obj_var_shapes.insert(host_var.clone(), extended);
            if let Some(entry) = self.store_backed.get_mut(host_var) {
                entry.2 = Some(extended);
            }
        }
        // Read the member — the clone shares the one underlying list, so the
        // push lands in the object's own list with no write-back.
        let list = match self.emit_member_get(handle, member, member_ty)? {
            Val::List(h, _) => h,
            other => {
                self.drop_value(other)?;
                self.emit_drop_obj(handle)?;
                return err("internal: a list member did not read back as a list".to_string());
            }
        };
        self.emit_drop_obj(handle)?;
        self.list_push_value(list, v, vt)?;
        self.emit_drop_list(list, final_ty)?;
        Ok(Val::Int(self.i64().const_int(0, false)))
    }

    /// `xs[i] = v` — element write through any expression evaluating to a
    /// list. The runtime clones reference values in and drops the replaced
    /// element exactly once; the list being a shared reference, the mutation
    /// is visible through every handle — no write-back, exactly the oracle's
    /// in-place semantics.
    fn index_assign(
        &mut self,
        object: &Expr,
        indices: &[Expr],
        v: Val<'ctx>,
    ) -> Result<(), CompileError> {
        if indices.len() != 1 {
            self.drop_value(v)?;
            return err("one index at a time in the compiled subset");
        }
        let target = self.expr(object)?;
        let Val::List(handle, lty) = target else {
            self.drop_value(target)?;
            self.drop_value(v)?;
            return err("indexed assignment compiles on lists for now");
        };
        let Some(elem) = lty.list_elem() else {
            self.emit_drop_list(handle, lty)?;
            self.drop_value(v)?;
            return err("indexed assignment into an empty list — its element type never appeared");
        };
        let iv = self.expr(&indices[0])?;
        let idx = match self.as_int(iv) {
            Ok(idx) => idx,
            Err(e) => {
                self.emit_drop_list(handle, lty)?;
                self.drop_value(v)?;
                return Err(e);
            }
        };
        // The written value must match the element type — a list keeps one.
        let vt = match v {
            Val::Int(_) => ScalarTy::Int,
            Val::Float(_) => ScalarTy::Float,
            Val::Bool(_) => ScalarTy::Bool,
            Val::Tensor(_) => ScalarTy::Tensor,
            Val::Text(_) => ScalarTy::Text,
            Val::Object(_, _) => ScalarTy::Object,
            Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
            Val::List(_, lty2) => lty2,
            Val::Chain(_, ct) => ScalarTy::ChainType(ct),
            Val::Closure(_, ct) => ScalarTy::ClosureType(ct),
            Val::Tokenizer(_) => ScalarTy::Tokenizer,
            Val::NoneLit | Val::Holey(_) => ScalarTy::NoneTy,
        };
        if vt != elem {
            self.emit_drop_list(handle, lty)?;
            self.drop_value(v)?;
            return err(format!(
                "the list holds {elem:?} — a list keeps one element type"
            ));
        }
        let word = match self.marshal_out(v) {
            Ok(word) => word,
            Err(e) => {
                self.emit_drop_list(handle, lty)?;
                return Err(e);
            }
        };
        let elem_tag = self.i64().const_int(
            if elem == ScalarTy::Object {
                4
            } else {
                ScalarTy::list_of(elem).elem_tag()
            },
            false,
        );
        let function = self
            .module
            .get_function("galva_rt_list_set")
            .expect("declared in the runtime");
        self.builder
            .build_call(
                function,
                &[handle.into(), idx.into(), word.into(), elem_tag.into()],
                "lstset",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_list(handle, lty)?;
        // The runtime cloned reference values in — the caller's own handle
        // drops here, the same discipline as push.
        self.drop_value(v)?;
        Ok(())
    }

    /// Walk a layer type's members in declaration order, recursing into
    /// member layers — the oracle's `collect_params`, except the paths are
    /// compile-time member chains because the instance layout is static.
    /// The same vector drives collection and rebinding, so order is
    /// internally consistent by construction.
    fn collect_param_paths(&self, lt: usize, prefix: &mut Vec<String>, out: &mut Vec<Vec<String>>) {
        let Some(info) = self.layer_types.get(lt) else {
            return;
        };
        for (name, ty) in &info.members {
            match ty {
                ScalarTy::Tensor => {
                    prefix.push(name.clone());
                    out.push(prefix.clone());
                    prefix.pop();
                }
                ScalarTy::LayerType(inner) => {
                    prefix.push(name.clone());
                    self.collect_param_paths(*inner, prefix, out);
                    prefix.pop();
                }
                _ => {}
            }
        }
    }

    /// Read the tensor at the end of a compile-time member path — the
    /// intermediate layer handles clone out and drop as the walk descends;
    /// stores are shared references, so the master instance never changes
    /// hands. The tensor comes back owned.
    fn read_member_path_tensor(
        &mut self,
        host: PointerValue<'ctx>,
        lt: usize,
        path: &[String],
    ) -> Result<Val<'ctx>, CompileError> {
        let mut owned_host: Option<(PointerValue<'ctx>, usize)> = None;
        for (i, key) in path.iter().enumerate() {
            let (h, cur_lt) = owned_host.unwrap_or((host, lt));
            let member_ty = self
                .layer_types
                .get(cur_lt)
                .and_then(|info| info.members.iter().find(|(k, _)| k == key))
                .map(|(_, ty)| *ty);
            let last = i + 1 == path.len();
            if last {
                if member_ty != Some(ScalarTy::Tensor) {
                    if let Some((oh, _)) = owned_host {
                        self.emit_drop_obj(oh)?;
                    }
                    return err("internal: a parameter path does not end on a tensor".to_string());
                }
                let v = self.emit_member_get(h, key, ScalarTy::Tensor)?;
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                return Ok(v);
            }
            let Some(ScalarTy::LayerType(inner)) = member_ty else {
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                return err("internal: a parameter path crosses a non-layer member".to_string());
            };
            let next = self.emit_member_get(h, key, ScalarTy::LayerType(inner))?;
            let Val::LayerInstance(next_ptr, _) = next else {
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                return err("internal: a layer member read back as another type".to_string());
            };
            if let Some((oh, _)) = owned_host {
                self.emit_drop_obj(oh)?;
            }
            owned_host = Some((next_ptr, inner));
        }
        err("internal: an empty parameter path".to_string())
    }

    /// Write the tensor at the end of a compile-time member path — the
    /// oracle's `assign(env, name, value)`: the stores are shared references,
    /// so the write lands in the very instance `train` was given.
    fn write_member_path_tensor(
        &mut self,
        host: PointerValue<'ctx>,
        lt: usize,
        path: &[String],
        v: Val<'ctx>,
    ) -> Result<(), CompileError> {
        let mut owned_host: Option<(PointerValue<'ctx>, usize)> = None;
        for (i, key) in path.iter().enumerate() {
            let (h, cur_lt) = owned_host.unwrap_or((host, lt));
            let last = i + 1 == path.len();
            if last {
                let result = self.emit_member_write(h, key, v);
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                return result;
            }
            let member_ty = self
                .layer_types
                .get(cur_lt)
                .and_then(|info| info.members.iter().find(|(k, _)| k == key))
                .map(|(_, ty)| *ty);
            let Some(ScalarTy::LayerType(inner)) = member_ty else {
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                self.drop_value(v)?;
                return err("internal: a parameter path crosses a non-layer member".to_string());
            };
            let next = self.emit_member_get(h, key, ScalarTy::LayerType(inner))?;
            let Val::LayerInstance(next_ptr, _) = next else {
                if let Some((oh, _)) = owned_host {
                    self.emit_drop_obj(oh)?;
                }
                self.drop_value(v)?;
                return err("internal: a layer member read back as another type".to_string());
            };
            if let Some((oh, _)) = owned_host {
                self.emit_drop_obj(oh)?;
            }
            owned_host = Some((next_ptr, inner));
        }
        self.drop_value(v)?;
        err("internal: an empty parameter path".to_string())
    }

    /// `train(model, data, epochs:, optimizer:, loss:)` — ADR 0012 compiled.
    /// The oracle's manual loop, expanded at compile time: the trainable
    /// parameters are compile-time member paths into the instance, the batch
    /// loop is dynamic, and every step inside it is the very machinery user
    /// code compiles to — forward through the layer, the loss closure,
    /// backward, the optimizer's own `step`, members rebound in place.
    fn train_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
        span: galva_diagnostics::Span,
    ) -> Result<Val<'ctx>, CompileError> {
        let mut positional: Vec<&galva_syntax::ast::Expr> = Vec::new();
        let mut named: Vec<(&str, &galva_syntax::ast::Expr)> = Vec::new();
        for arg in args {
            match &arg.name {
                None => positional.push(&arg.value),
                Some(n) => named.push((n.name.as_str(), &arg.value)),
            }
        }
        let missing = |what: &str| {
            err_at(
                span,
                format!(
                    "`train` needs {what} — `train(model, data, epochs: …, optimizer: …, loss: …)`"
                ),
            )
        };
        let Some(model_expr) = positional.first() else {
            return missing("the model first");
        };
        let Some(data_expr) = positional.get(1) else {
            return missing("data second");
        };

        // The model — a layer instance whose type carries the member layout.
        let model_v = self.expr(model_expr)?;
        let Val::LayerInstance(instance, lt) = model_v else {
            self.drop_value(model_v)?;
            return missing("the model first");
        };
        // The data — an object with `input` and `target` tensor members.
        let data_v = self.expr(data_expr)?;
        let Val::Object(data_handle, data_shape) = data_v else {
            self.drop_value(data_v)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "`train` needs data second — an object with `input` and `target` tensors sharing a leading `batch` axis",
            );
        };
        let data_member = |key: &str| {
            self.obj_shapes
                .get(data_shape)
                .and_then(|keys| keys.iter().find(|(k, _)| k == key))
                .map(|(_, ty)| *ty)
        };
        if data_member("input") != Some(ScalarTy::Tensor)
            || data_member("target") != Some(ScalarTy::Tensor)
        {
            self.emit_drop_obj(data_handle)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "data needs `input` and `target` tensors — like what `batched` prepares",
            );
        }
        let input = match self.emit_member_get(data_handle, "input", ScalarTy::Tensor)? {
            Val::Tensor(p) => p,
            _ => unreachable!("typed read"),
        };
        let target = match self.emit_member_get(data_handle, "target", ScalarTy::Tensor)? {
            Val::Tensor(p) => p,
            _ => unreachable!("typed read"),
        };
        self.emit_drop_obj(data_handle)?;

        // The named arguments — optimizer, loss, epochs.
        let Some((_, opt_expr)) = named.iter().find(|(n, _)| *n == "optimizer") else {
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(span, "`train` needs `optimizer:` — like `AdamW(lr: 3e-4)`");
        };
        let opt_expr = *opt_expr;
        let Some((_, loss_expr)) = named.iter().find(|(n, _)| *n == "loss") else {
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "`train` needs `loss:` — a function of (prediction, target)",
            );
        };
        let loss_expr = *loss_expr;
        let opt_v = self.expr(opt_expr)?;
        let Val::Object(opt_handle, opt_shape) = opt_v else {
            self.drop_value(opt_v)?;
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(span, "the optimizer is an object — like `AdamW(lr: 3e-4)`");
        };
        let step_member = self
            .obj_shapes
            .get(opt_shape)
            .and_then(|keys| keys.iter().find(|(k, _)| k == "step"))
            .map(|(_, ty)| *ty);
        let Some(ScalarTy::ClosureType(step_ct)) = step_member else {
            self.emit_drop_obj(opt_handle)?;
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "the optimizer needs a `step` — build it with `AdamW(lr: …)` from galva.optim",
            );
        };
        let step_v = self.emit_member_get(opt_handle, "step", ScalarTy::ClosureType(step_ct))?;
        let Val::Closure(step_store, _) = step_v else {
            self.emit_drop_obj(opt_handle)?;
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err("internal: the step member read back as another type".to_string());
        };
        let loss_v = self.expr(loss_expr)?;
        let Val::Closure(loss_store, loss_ct) = loss_v else {
            self.drop_value(loss_v)?;
            self.emit_drop_obj(step_store)?;
            self.emit_drop_obj(opt_handle)?;
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "`loss:` compiles as a lambda for now — `(pred, tgt) => …`",
            );
        };
        let epochs = match named.iter().find(|(n, _)| *n == "epochs") {
            Some((_, e)) => {
                let v = self.expr(e)?;
                match self.as_int(v) {
                    Ok(i) => i,
                    Err(e2) => {
                        self.emit_drop_obj(loss_store)?;
                        self.emit_drop_obj(step_store)?;
                        self.emit_drop_obj(opt_handle)?;
                        self.emit_drop(input)?;
                        self.emit_drop(target)?;
                        self.emit_drop_obj(instance)?;
                        return Err(e2);
                    }
                }
            }
            None => self.i64().const_int(1, false),
        };

        // The trainable parameters — compile-time member paths, the oracle's
        // collection order preserved by construction.
        let mut paths = Vec::new();
        self.collect_param_paths(lt, &mut Vec::new(), &mut paths);
        if paths.is_empty() {
            self.emit_drop_obj(loss_store)?;
            self.emit_drop_obj(step_store)?;
            self.emit_drop_obj(opt_handle)?;
            self.emit_drop(input)?;
            self.emit_drop(target)?;
            self.emit_drop_obj(instance)?;
            return err_at(
                span,
                "the model has no tensor members to train — parameters are tensor members of the layer",
            );
        }

        // The batch count — the runtime checks the leading axes agree, with
        // the oracle's messages.
        let batches_fn = self
            .module
            .get_function("galva_rt_train_batches")
            .expect("declared in the runtime");
        let batches = self
            .builder
            .build_call(
                batches_fn,
                &[input.into(), target.into(), epochs.into()],
                "trainbatches",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .try_as_basic_value()
            .left()
            .expect("i64 result")
            .into_int_value();

        // The loop — the oracle's `for _epoch in 0..epochs { for b in 0..batches }`.
        let function = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_parent())
            .expect("inside a function");
        let epoch_slot = self.temp_alloca("train_epoch", ScalarTy::Int);
        let batch_slot = self.temp_alloca("train_batch", ScalarTy::Int);
        self.builder
            .build_store(epoch_slot, self.i64().const_int(0, false))
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.builder
            .build_store(batch_slot, self.i64().const_int(0, false))
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let epoch_cond = self
            .context
            .append_basic_block(function, "train_epoch_cond");
        let epoch_body = self
            .context
            .append_basic_block(function, "train_epoch_body");
        let epoch_inc = self.context.append_basic_block(function, "train_epoch_inc");
        let batch_cond = self
            .context
            .append_basic_block(function, "train_batch_cond");
        let batch_body = self
            .context
            .append_basic_block(function, "train_batch_body");
        let batch_inc = self.context.append_basic_block(function, "train_batch_inc");
        let batch_after = self
            .context
            .append_basic_block(function, "train_batch_after");
        let train_after = self.context.append_basic_block(function, "train_after");
        self.builder
            .build_unconditional_branch(epoch_cond)
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        self.builder.position_at_end(epoch_cond);
        let e_cur = self
            .builder
            .build_load(self.i64(), epoch_slot, "traine")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?
            .into_int_value();
        let e_go = self
            .builder
            .build_int_compare(IntPredicate::SLT, e_cur, epochs, "trainego")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_conditional_branch(e_go, epoch_body, train_after)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;

        self.builder.position_at_end(epoch_body);
        self.builder
            .build_store(batch_slot, self.i64().const_int(0, false))
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_unconditional_branch(batch_cond)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;

        self.builder.position_at_end(batch_cond);
        let b_cur = self
            .builder
            .build_load(self.i64(), batch_slot, "trainb")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?
            .into_int_value();
        let b_go = self
            .builder
            .build_int_compare(IntPredicate::SLT, b_cur, batches, "trainbgo")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_conditional_branch(b_go, batch_body, batch_after)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;

        // ---- the batch step ----
        self.builder.position_at_end(batch_body);
        let one = self.i64().const_int(1, false);
        let narrow_fn = self
            .module
            .get_function("galva_rt_narrow0")
            .expect("declared in the runtime");
        let narrow = |x: PointerValue<'ctx>| -> Result<PointerValue<'ctx>, CompileError> {
            let call = self
                .builder
                .build_call(
                    narrow_fn,
                    &[x.into(), b_cur.into(), one.into()],
                    "trainslice",
                )
                .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
            match call.try_as_basic_value() {
                either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => Ok(p),
                _ => err("internal: narrow0 did not return a tensor".to_string()),
            }
        };
        let in_slice = narrow(input)?;
        let tgt_slice = narrow(target)?;

        // Forward — the run borrows a clone of the instance, the master
        // handle stays alive across iterations.
        let run_clone = self.rt_call_tensor("galva_rt_obj_clone", &[instance.into()])?;
        let pred = self.call_layer_run(run_clone, lt, vec![(None, Val::Tensor(in_slice))])?;

        // The loss — closure calls move their reference arguments.
        let loss_clone = self.rt_call_tensor("galva_rt_obj_clone", &[loss_store.into()])?;
        let loss_val = self.call_closure_typed(
            loss_clone,
            loss_ct,
            vec![(None, pred), (None, Val::Tensor(tgt_slice))],
        )?;
        let Val::Tensor(loss_t) = loss_val else {
            self.drop_value(loss_val)?;
            return err_at(
                span,
                "the loss function must return a tensor — scalar-shaped for `backward`",
            );
        };
        let backward_fn = self
            .module
            .get_function("galva_rt_backward")
            .expect("declared in the runtime");
        self.builder
            .build_call(backward_fn, &[loss_t.into()], "trainbackward")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.emit_drop(loss_t)?;

        // Collect the parameters — fresh owned clones pushed into a new list.
        let params = self.rt_call_tensor("galva_rt_list_new", &[])?;
        let push_fn = self
            .module
            .get_function("galva_rt_list_push")
            .expect("declared in the runtime");
        for path in &paths {
            let v = self.read_member_path_tensor(instance, lt, path)?;
            let Val::Tensor(t) = v else {
                self.drop_value(v)?;
                self.emit_drop_list(params, ScalarTy::ListTensor)?;
                return err("internal: a parameter read back as another type".to_string());
            };
            let word = self
                .builder
                .build_ptr_to_int(t, self.i64(), "trainpw")
                .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
            self.builder
                .build_call(
                    push_fn,
                    &[
                        params.into(),
                        word.into(),
                        self.i64().const_int(1, false).into(),
                    ],
                    "trainpush",
                )
                .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
            self.emit_drop(t)?;
        }

        // The optimizer's step — a clone of the closure store per call,
        // because closure calls consume it.
        let step_clone = self.rt_call_tensor("galva_rt_obj_clone", &[step_store.into()])?;
        let updated = self.call_closure_typed(
            step_clone,
            step_ct,
            vec![(None, Val::List(params, ScalarTy::ListTensor))],
        )?;
        let Val::List(updated_list, _) = updated else {
            self.drop_value(updated)?;
            return err_at(
                span,
                "the optimizer's `step` must return the new parameters as a list",
            );
        };
        let get_fn = self
            .module
            .get_function("galva_rt_list_get")
            .expect("declared in the runtime");
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        for (i, path) in paths.iter().enumerate() {
            let word = self
                .builder
                .build_call(
                    get_fn,
                    &[
                        updated_list.into(),
                        self.i64().const_int(i as u64, false).into(),
                        self.i64().const_int(1, false).into(),
                    ],
                    "trainget",
                )
                .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?
                .try_as_basic_value()
                .left()
                .expect("i64 result")
                .into_int_value();
            let elem = self
                .builder
                .build_int_to_ptr(word, ptr_ty, "trainpe")
                .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
            self.write_member_path_tensor(instance, lt, path, Val::Tensor(elem))?;
        }
        self.emit_drop_list(updated_list, ScalarTy::ListTensor)?;

        self.builder
            .build_unconditional_branch(batch_inc)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder.position_at_end(batch_inc);
        let b_next = self
            .builder
            .build_int_add(b_cur, one, "trainbnext")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_store(batch_slot, b_next)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_unconditional_branch(batch_cond)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;

        self.builder.position_at_end(batch_after);
        self.builder
            .build_unconditional_branch(epoch_inc)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder.position_at_end(epoch_inc);
        let e_next = self
            .builder
            .build_int_add(e_cur, one, "trainenext")
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_store(epoch_slot, e_next)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;
        self.builder
            .build_unconditional_branch(epoch_cond)
            .map_err(|e2| CompileError::bare(format!("builder error: {e2}")))?;

        self.builder.position_at_end(train_after);
        // Loop-invariant handles release after the last iteration.
        self.emit_drop(input)?;
        self.emit_drop(target)?;
        self.emit_drop_obj(loss_store)?;
        self.emit_drop_obj(step_store)?;
        self.emit_drop_obj(opt_handle)?;
        // The oracle returns the model — the same shared instance, mutated
        // in place. The caller's handle passes through untouched.
        Ok(Val::LayerInstance(instance, lt))
    }

    /// `int(x)` / `float(x)` — the oracle's conversions. `int` passes ints
    /// through, truncates floats (Rust `as` semantics for every ordinary
    /// value), turns false/true into 0/1 and parses trimmed text with the
    /// oracle's message; `float` is numbers only, exactly like the oracle.
    fn scalar_convert(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err(format!("`{name}` takes exactly one argument"));
        }
        let v = self.expr(&args[0].value)?;
        match (name, v) {
            ("int", Val::Int(i)) => Ok(Val::Int(i)),
            ("int", Val::Bool(b)) => Ok(Val::Int(b)),
            ("int", Val::Float(f)) => {
                let i = self
                    .builder
                    .build_float_to_signed_int(f, self.i64(), "toint")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(Val::Int(i))
            }
            ("int", Val::Text(handle)) => {
                let function = self
                    .module
                    .get_function("galva_rt_text_to_int")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[handle.into()], "parseint")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_str(handle)?;
                match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::IntValue(i)) => {
                        Ok(Val::Int(i))
                    }
                    _ => err("`int` did not return a number — internal error".to_string()),
                }
            }
            ("int", other) => {
                let what = match &other {
                    Val::Tensor(_) => "a tensor",
                    Val::List(_, _) => "a list",
                    Val::Object(_, _) => "an object",
                    Val::LayerInstance(_, _) => "a layer instance",
                    Val::Chain(_, _) => "a chain",
                    Val::Closure(_, _) => "a closure",
                    Val::Tokenizer(_) => "a tokenizer",
                    Val::NoneLit | Val::Holey(_) => "none",
                    Val::Int(_) | Val::Float(_) | Val::Bool(_) | Val::Text(_) => {
                        unreachable!("handled above")
                    }
                };
                self.drop_value(other)?;
                err(format!("cannot turn {what} into an int"))
            }
            ("float", Val::Float(f)) => Ok(Val::Float(f)),
            ("float", Val::Int(i)) => {
                let f = self
                    .builder
                    .build_signed_int_to_float(i, self.context.f64_type(), "tofloat")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                Ok(Val::Float(f))
            }
            ("float", other) => {
                let what = match &other {
                    Val::Tensor(_) => "a tensor",
                    Val::List(_, _) => "a list",
                    Val::Text(_) => "text",
                    Val::Bool(_) => "a boolean",
                    Val::Object(_, _) => "an object",
                    Val::LayerInstance(_, _) => "a layer instance",
                    Val::Chain(_, _) => "a chain",
                    Val::Closure(_, _) => "a closure",
                    Val::Tokenizer(_) => "a tokenizer",
                    Val::NoneLit | Val::Holey(_) => "none",
                    Val::Int(_) | Val::Float(_) => unreachable!("handled above"),
                };
                self.drop_value(other)?;
                err(format!("cannot turn {what} into a float"))
            }
            _ => unreachable!("dispatch guarantees int or float"),
        }
    }

    /// `len(xs)` — the list length as an integer.
    fn len_call(&mut self, args: &[galva_syntax::ast::Arg]) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`len` takes one argument");
        }
        let v = self.expr(&args[0].value)?;
        // The drop comes AFTER the read — dropping first would free the
        // handle the call is about to use.
        enum LenKind {
            List(ScalarTy),
            Text,
            Object,
        }
        let (handle, runtime_fn, kind) = match v {
            Val::List(handle, lty) => (handle, "galva_rt_list_len", LenKind::List(lty)),
            Val::Text(handle) => (handle, "galva_rt_str_len", LenKind::Text),
            Val::Object(handle, _) => (handle, "galva_rt_obj_len", LenKind::Object),
            other => {
                self.drop_value(other)?;
                return err("`len` needs a list, a text or an object");
            }
        };
        let function = self
            .module
            .get_function(runtime_fn)
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[handle.into()], "llen")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        match kind {
            LenKind::List(lty) => self.emit_drop_list(handle, lty)?,
            LenKind::Text => self.emit_drop_str(handle)?,
            LenKind::Object => self.emit_drop_obj(handle)?,
        }
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::IntValue(n)) => Ok(Val::Int(n)),
            _ => err("`len` did not return an integer"),
        }
    }

    /// Drop a tokenizer handle.
    fn emit_drop_tokenizer(&self, handle: PointerValue<'ctx>) -> Result<(), CompileError> {
        let function = self
            .module
            .get_function("galva_rt_tokenizer_drop")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[handle.into()], "tkdrop")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// Drop an object handle.
    fn emit_drop_obj(&self, handle: PointerValue<'ctx>) -> Result<(), CompileError> {
        let function = self
            .module
            .get_function("galva_rt_obj_drop")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[handle.into()], "odrop")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// Drop a string handle.
    fn emit_drop_str(&self, handle: PointerValue<'ctx>) -> Result<(), CompileError> {
        let function = self
            .module
            .get_function("galva_rt_str_drop")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[handle.into()], "sdrop")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// A string literal — static bytes copied into a runtime handle.
    fn text_literal(&mut self, text: &str) -> Result<Val<'ctx>, CompileError> {
        let bytes = self
            .builder
            .build_global_string_ptr(text, "strlit")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let len = self.i64().const_int(text.len() as u64, false);
        let function = self
            .module
            .get_function("galva_rt_str_new")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[bytes.as_pointer_value().into(), len.into()],
                "snew",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                Ok(Val::Text(p))
            }
            _ => err("string creation did not return a handle — internal error"),
        }
    }

    /// A runtime string handle for a compile-time-known literal.
    fn str_literal_handle(&mut self, text: &str) -> Result<PointerValue<'ctx>, CompileError> {
        match self.text_literal(text)? {
            Val::Text(p) => Ok(p),
            _ => err("string literal did not produce a handle — internal error"),
        }
    }

    /// One value rendered as a string handle — the print formatting rules.
    fn str_from_value(&mut self, v: Val<'ctx>) -> Result<PointerValue<'ctx>, CompileError> {
        if let Val::NoneLit = v {
            // Interpolating the bare literal prints `none`, the oracle's rule.
            return self.str_literal_handle("none");
        }
        if let Val::Holey(_) = v {
            return err(
                "interpolating a variable that is still none everywhere — assign it a value first",
            );
        }
        let (name, arg): (&str, inkwell::values::BasicValueEnum) = match v {
            Val::NoneLit | Val::Holey(_) => unreachable!("handled above"),
            Val::Int(i) => ("galva_rt_str_from_i64", i.into()),
            Val::Bool(i) => ("galva_rt_str_from_bool", i.into()),
            Val::Float(f) => ("galva_rt_str_from_f64", f.into()),
            Val::LayerInstance(_, _) | Val::Chain(_, _) | Val::Closure(_, _) => {
                return err(
                    "converting a layer instance to a string is not in the compiled subset yet",
                );
            }
            Val::Tokenizer(_) => {
                self.drop_value(v)?;
                return err("converting a tokenizer to a string is not in the compiled subset yet");
            }
            Val::Tensor(p) => {
                let function = self
                    .module
                    .get_function("galva_rt_str_from_tensor")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[p.into()], "sft")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop(p)?;
                return match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(h)) => Ok(h),
                    _ => err("tensor formatting did not return a string — internal error"),
                };
            }
            Val::List(p, lty) => {
                let function = self
                    .module
                    .get_function("galva_rt_str_from_list")
                    .expect("declared in the runtime");
                let kind = self.i64().const_int(lty.print_kind(), false);
                let call = self
                    .builder
                    .build_call(function, &[p.into(), kind.into()], "sfl")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_list(p, lty)?;
                return match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(h)) => Ok(h),
                    _ => err("list formatting did not return a string — internal error"),
                };
            }
            Val::Object(_, _) => {
                return err("interpolating an object is not in the compiled subset yet");
            }
            Val::Text(p) => return Ok(p),
        };
        if let Val::Tensor(p) = v {
            self.emit_drop(p)?;
        }
        let function = self
            .module
            .get_function(name)
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[arg.into()], "sfrom")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => Ok(p),
            _ => err("string conversion did not return a handle — internal error"),
        }
    }

    /// Interpolation: `"step {step}"` — concat of literal parts and rendered
    /// expressions, left to right, each intermediate handle dropped exactly once.
    fn text_interp(
        &mut self,
        parts: &[galva_syntax::ast::InterpPart],
    ) -> Result<Val<'ctx>, CompileError> {
        let concat = self
            .module
            .get_function("galva_rt_str_concat")
            .expect("declared in the runtime");
        let mut acc: Option<PointerValue<'ctx>> = None;
        for part in parts {
            let piece = match part {
                galva_syntax::ast::InterpPart::Text(text) => {
                    let Val::Text(p) = self.text_literal(text)? else {
                        return err("internal: text literal is not text");
                    };
                    p
                }
                galva_syntax::ast::InterpPart::Expr(e) => {
                    let v = self.expr(e)?;
                    self.str_from_value(v)?
                }
            };
            acc = Some(match acc {
                None => piece,
                Some(prev) => {
                    let call = self
                        .builder
                        .build_call(concat, &[prev.into(), piece.into()], "scat")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                    self.emit_drop_str(prev)?;
                    self.emit_drop_str(piece)?;
                    match call.try_as_basic_value() {
                        either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => p,
                        _ => return err("concat did not return a handle — internal error"),
                    }
                }
            });
        }
        match acc {
            Some(p) => Ok(Val::Text(p)),
            None => self.text_literal(""),
        }
    }

    /// `accuracy(logits, targets)` — returns the fraction as a float, the
    /// runtime bitpacks it into the word like every float builtin.
    fn accuracy_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 2 {
            return err("`accuracy` needs logits and targets");
        }
        let la = self.expr(&args[0].value)?;
        let logits = self.as_tensor_handle(la)?;
        let ta = self.expr(&args[1].value)?;
        let targets = self.as_tensor_handle(ta)?;
        let function = self
            .module
            .get_function("galva_rt_accuracy")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[logits.into(), targets.into()], "acc")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop(logits)?;
        self.emit_drop(targets)?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("accuracy did not return a word — internal error");
        };
        let f = self
            .builder
            .build_bit_cast(word, self.context.f64_type(), "accf")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            .into_float_value();
        Ok(Val::Float(f))
    }

    /// `images(path)` — the shared PGM/PPM loader, one algorithm with the
    /// interpreter because both sides call galva-tensor::data.
    fn images_call(&mut self, args: &[galva_syntax::ast::Arg]) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`images` needs a directory or glob");
        }
        let v = self.expr(&args[0].value)?;
        let Val::Text(path) = v else {
            self.drop_value(v)?;
            return err("`images` needs a directory or glob");
        };
        let result = self.rt_call_tensor("galva_rt_images", &[path.into()]);
        self.emit_drop_str(path)?;
        result.map(Val::Tensor)
    }

    /// `spectrogram(x, window:, hop:)` — the shared STFT magnitudes, one
    /// algorithm with the interpreter because both call galva-tensor::ops.
    fn spectrogram_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.is_empty() {
            return err("`spectrogram` needs a tensor — `spectrogram(x, window: 256)`");
        }
        let v = self.expr(&args[0].value)?;
        let Val::Tensor(x) = v else {
            self.drop_value(v)?;
            return err("`spectrogram` needs a tensor — `spectrogram(x, window: 256)`");
        };
        let mut int_arg =
            |name: &str| -> Result<Option<inkwell::values::IntValue<'ctx>>, CompileError> {
                let Some(arg) = args
                    .iter()
                    .find(|a| a.name.as_ref().is_some_and(|n| n.name == name))
                else {
                    return Ok(None);
                };
                match self.expr(&arg.value)? {
                    Val::Int(i) => Ok(Some(i)),
                    other => {
                        self.drop_value(other)?;
                        err(format!("`spectrogram`'s `{name}` is a whole number"))
                    }
                }
            };
        let Some(window) = int_arg("window")? else {
            self.drop_value(Val::Tensor(x))?;
            return err("`spectrogram` needs `window:` — a power of two, like `window: 256`");
        };
        let hop = match int_arg("hop")? {
            Some(h) => h,
            None => self
                .builder
                .build_int_unsigned_div(
                    window,
                    window.get_type().const_int(2, false),
                    "hop_default",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
        };
        let out = self.rt_call_tensor(
            "galva_rt_spectrogram",
            &[x.into(), window.into(), hop.into()],
        )?;
        Ok(Val::Tensor(out))
    }

    /// `melSpectrogram` — SPEC §6.5.1, ADR 0027: the differentiable mel axis.
    fn mel_spectrogram_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.is_empty() {
            return err("`melSpectrogram` needs a tensor — `melSpectrogram(x, window: 256, bands: 40, rate: 8000)`");
        }
        let v = self.expr(&args[0].value)?;
        let Val::Tensor(x) = v else {
            self.drop_value(v)?;
            return err("`melSpectrogram` needs a tensor first");
        };
        let mut num_arg =
            |name: &str| -> Result<Option<inkwell::values::FloatValue<'ctx>>, CompileError> {
                let Some(arg) = args
                    .iter()
                    .find(|a| a.name.as_ref().is_some_and(|n| n.name == name))
                else {
                    return Ok(None);
                };
                match self.expr(&arg.value)? {
                    Val::Int(i) => Ok(Some(
                        self.builder
                            .build_signed_int_to_float(i, self.context.f64_type(), "i2f")
                            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    )),
                    Val::Float(f) => Ok(Some(f)),
                    other => {
                        self.drop_value(other)?;
                        err(format!("`melSpectrogram`'s `{name}` is a number"))
                    }
                }
            };
        let need = |v: Option<inkwell::values::FloatValue<'ctx>>, name: &str| {
            v.ok_or_else(|| {
                CompileError::bare(format!("`melSpectrogram` needs `{name}:`"))
            })
        };
        let window = need(num_arg("window")?, "window")?;
        let bands = need(num_arg("bands")?, "bands")?;
        let rate = need(num_arg("rate")?, "rate")?;
        let hop = match num_arg("hop")? {
            Some(h) => h,
            None => self
                .builder
                .build_float_div(
                    window,
                    window.get_type().const_float(2.0),
                    "hop_default",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
        };
        let out = self.rt_call_tensor(
            "galva_rt_mel_spectrogram",
            &[x.into(), window.into(), hop.into(), bands.into(), rate.into()],
        )?;
        Ok(Val::Tensor(out))
    }

    /// `idxImages(path)`/`idxLabels(path)` — the IDX data builtins, the
    /// same parsing as the oracle down to the magic bytes.
    fn idx_call(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err(format!("`{name}` takes the file path"));
        }
        let v = self.expr(&args[0].value)?;
        let Val::Text(path) = v else {
            self.drop_value(v)?;
            return err(format!("`{name}` needs a string path"));
        };
        let rt = if name == "idxImages" {
            "galva_rt_idx_images"
        } else {
            "galva_rt_idx_labels"
        };
        let function = self
            .module
            .get_function(rt)
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[path.into()], "idx")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_str(path)?;
        let either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(handle)) =
            call.try_as_basic_value()
        else {
            return err("idx builtin did not return a tensor — internal error");
        };
        Ok(Val::Tensor(handle))
    }

    /// `charTokens(path)` — the corpus object, shape registered once.
    fn char_tokens_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`charTokens` takes the corpus path");
        }
        let v = self.expr(&args[0].value)?;
        let Val::Text(path) = v else {
            self.drop_value(v)?;
            return err("`charTokens` needs a string path");
        };
        let function = self
            .module
            .get_function("galva_rt_char_tokens")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[path.into()], "chartok")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_str(path)?;
        let either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(handle)) =
            call.try_as_basic_value()
        else {
            return err("charTokens did not return an object — internal error");
        };
        // The fixed corpus shape — registered once, shared by every object
        // this builtin produces.
        let shape = self.obj_shapes.iter().position(|s| {
            s.len() == 2
                && s[0] == ("tokens".to_string(), ScalarTy::Tensor)
                && s[1] == ("vocab".to_string(), ScalarTy::Int)
        });
        let shape = match shape {
            Some(i) => i,
            None => {
                self.obj_shapes.push(vec![
                    ("tokens".to_string(), ScalarTy::Tensor),
                    ("vocab".to_string(), ScalarTy::Int),
                ]);
                self.obj_shapes.len() - 1
            }
        };
        Ok(Val::Object(handle, shape))
    }

    /// `detokenize(ids, path)` — ids back to text with the same vocabulary.
    fn detokenize_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 2 {
            return err("`detokenize` takes the id tensor and the corpus path");
        }
        let ids = self.expr(&args[0].value)?;
        let Val::Tensor(ids) = ids else {
            self.drop_value(ids)?;
            return err("`detokenize` needs an id tensor first");
        };
        let path = self.expr(&args[1].value)?;
        let Val::Text(path) = path else {
            self.emit_drop(ids)?;
            self.drop_value(path)?;
            return err("`detokenize` needs the corpus path second");
        };
        let function = self
            .module
            .get_function("galva_rt_detokenize")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[ids.into(), path.into()], "detok")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop(ids)?;
        self.emit_drop_str(path)?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                Ok(Val::Text(p))
            }
            _ => err("detokenize did not return a string — internal error"),
        }
    }

    /// `obj.key` — member access, typed at compile time by the object's
    /// registered shape. Objects are plain variables in this slice.
    fn member_read(&mut self, object: &Expr, key: &str) -> Result<Val<'ctx>, CompileError> {
        let v = self.expr(object)?;
        if let Val::Tensor(handle) = v {
            return match key {
                "grad" => {
                    let result = self.rt_call_tensor("galva_rt_grad", &[handle.into()]);
                    self.emit_drop(handle)?;
                    result.map(Val::Tensor)
                }
                "shape" => {
                    let result = self.rt_call_tensor("galva_rt_shape", &[handle.into()]);
                    self.emit_drop(handle)?;
                    result.map(Val::Text)
                }
                _ => {
                    self.emit_drop(handle)?;
                    err(format!(
                        "the tensor member `.{key}` is not in the compiled subset yet"
                    ))
                }
            };
        }
        let (handle, shape, layer_lt) = match v {
            Val::Object(handle, shape) => (handle, shape, None),
            // A layer instance reads through its type's member table — the
            // object store underneath makes the access machinery identical
            // (ADR 0004).
            Val::LayerInstance(handle, lt) => {
                let shape = self.layer_types.get(lt).map(|t| t.shape);
                let Some(shape) = shape else {
                    self.emit_drop_obj(handle)?;
                    return err("internal: unknown layer type at member access".to_string());
                };
                (handle, shape, Some(lt))
            }
            other => {
                self.drop_value(other)?;
                return err(
                    "member access compiles on tensors, objects and layers in the compiled subset",
                );
            }
        };
        let Some((_, ty)) = self
            .obj_shapes
            .get(shape)
            .and_then(|keys| keys.iter().find(|(k, _)| k == key))
            .cloned()
        else {
            self.emit_drop_obj(handle)?;
            return err(format!("this object has no key `{key}` at compile time"));
        };
        // A none member needs no runtime read at all — the value is
        // compile-time definite, the type table already says everything.
        if ty == ScalarTy::NoneTy {
            self.emit_drop_obj(handle)?;
            return Ok(Val::NoneLit);
        }
        // Object members of layers carry their shape in the constructor's
        // registration — the dedicated path recovers it, never guesses.
        if ty == ScalarTy::Object {
            if let Some(lt) = layer_lt {
                // The instance handle is owned here — the read clones the
                // member out, then the handle drops exactly like the plain
                // member path below.
                let member = self.emit_member_get_obj(handle, key, lt)?;
                self.emit_drop_obj(handle)?;
                return Ok(member);
            }
            let Some(nested) = self
                .obj_nested_shapes
                .get(&(shape, key.to_string()))
                .copied()
            else {
                self.emit_drop_obj(handle)?;
                return err(format!(
                    "internal: nested object `{key}` has no registered shape"
                ));
            };
            let key_bytes = self
                .builder
                .build_global_string_ptr(key, "nmemkey")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let function = self
                .module
                .get_function("galva_rt_obj_get")
                .expect("declared in the runtime");
            let call = self
                .builder
                .build_call(
                    function,
                    &[handle.into(), key_bytes.as_pointer_value().into()],
                    "nmemget",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
                call.try_as_basic_value()
            else {
                return err("member read did not return a word — internal error");
            };
            self.emit_drop_obj(handle)?;
            let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
            return Ok(Val::Object(
                self.builder
                    .build_int_to_ptr(word, ptr_ty, "un")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                nested,
            ));
        }
        let key_bytes = self
            .builder
            .build_global_string_ptr(key, "objkey")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let function = self
            .module
            .get_function("galva_rt_obj_get")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[handle.into(), key_bytes.as_pointer_value().into()],
                "oget",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_obj(handle)?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("object read did not return a word — internal error");
        };
        self.unmarshal_in(word, ty)
    }

    /// Register an object shape — keys in insertion order with their types —
    /// or find it if an identical layout exists already.
    fn register_obj_shape(&mut self, keys: Vec<(String, ScalarTy)>) -> usize {
        if let Some(i) = self.obj_shapes.iter().position(|s| *s == keys) {
            return i;
        }
        self.obj_shapes.push(keys);
        self.obj_shapes.len() - 1
    }

    /// `{ key: value, .. }` — insertion-ordered named words, typed at compile
    /// time into a registered shape. Entries evaluate in written order; a
    /// duplicate key keeps its first position and takes the last value,
    /// exactly like the oracle. `{ key }` reads the variable of that name.
    fn object_literal(
        &mut self,
        entries: &[galva_syntax::ast::ObjectEntry],
    ) -> Result<Val<'ctx>, CompileError> {
        let mut ordered: Vec<(String, Val<'ctx>)> = Vec::new();
        let mut nested_pending: Vec<(String, usize)> = Vec::new();
        for entry in entries {
            let value = match &entry.value {
                Some(e) => self.expr(e)?,
                None => self.load(&entry.key.name)?,
            };
            if let Val::Holey(_) = &value {
                return err(
                    "a sometimes-none value inside an object is not in the compiled subset yet",
                );
            }
            if let Some(slot) = ordered.iter_mut().find(|(k, _)| *k == entry.key.name) {
                let previous = std::mem::replace(&mut slot.1, value);
                self.drop_value(previous)?;
            } else {
                ordered.push((entry.key.name.clone(), value));
            }
        }

        let handle = self.rt_call_tensor("galva_rt_obj_new", &[])?;
        let mut shape_keys: Vec<(String, ScalarTy)> = Vec::new();
        let set_fn = self
            .module
            .get_function("galva_rt_obj_set")
            .expect("declared in the runtime");
        for (key, value) in ordered {
            let (tag, aux, ty) = match &value {
                Val::Int(_) | Val::Float(_) | Val::Bool(_) => (
                    0u64,
                    0u64,
                    match &value {
                        Val::Int(_) => ScalarTy::Int,
                        Val::Float(_) => ScalarTy::Float,
                        _ => ScalarTy::Bool,
                    },
                ),
                Val::LayerInstance(_, lt) => (4u64, 0u64, ScalarTy::LayerType(*lt)),
                Val::Closure(_, ct) => (4u64, 0u64, ScalarTy::ClosureType(*ct)),
                Val::Chain(_, ct) => (2u64, 4u64, ScalarTy::ChainType(*ct)),
                Val::Tensor(_) => (1u64, 0u64, ScalarTy::Tensor),
                Val::List(_, lty) => {
                    let elem_tag = match lty {
                        ScalarTy::ListTensor => 1u64,
                        ScalarTy::ListText => 2u64,
                        _ => 0u64,
                    };
                    (2u64, elem_tag, *lty)
                }
                Val::Text(_) => (3u64, 0u64, ScalarTy::Text),
                Val::Tokenizer(_) => {
                    self.drop_value(value)?;
                    return err(
                        "a tokenizer cannot be an object member yet — keep it in a variable",
                    );
                }
                Val::Object(_, shape) => {
                    nested_pending.push((key.clone(), *shape));
                    (4u64, 0u64, ScalarTy::Object)
                }
                Val::NoneLit => (0u64, 0u64, ScalarTy::NoneTy),
                Val::Holey(_) => unreachable!("checked above"),
            };
            shape_keys.push((key.clone(), ty));
            let owned_handle = match &value {
                Val::Tensor(p) => Some((*p, 1u8)),
                Val::List(p, _) => Some((*p, 2u8)),
                Val::Text(p) => Some((*p, 3u8)),
                Val::Object(p, _) | Val::LayerInstance(p, _) | Val::Closure(p, _) => {
                    Some((*p, 4u8))
                }
                _ => None,
            };
            let owned_lty = match &value {
                Val::List(_, lty) => Some(*lty),
                _ => None,
            };
            let word = self.marshal_out(value)?;
            let key_ptr = self
                .builder
                .build_global_string_ptr(&key, "objkey")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            self.builder
                .build_call(
                    set_fn,
                    &[
                        handle.into(),
                        key_ptr.as_pointer_value().into(),
                        word.into(),
                        self.i64().const_int(tag, false).into(),
                        self.i64().const_int(aux, false).into(),
                    ],
                    "oset",
                )
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            // The object owns its clone — the value evaluated here still
            // belongs to this frame and is dropped exactly once.
            if let Some((p, kind)) = owned_handle {
                match kind {
                    1 => self.emit_drop(p)?,
                    2 => self.emit_drop_list(p, owned_lty.expect("lists carry their type"))?,
                    4 => self.emit_drop_obj(p)?,
                    _ => self.emit_drop_str(p)?,
                }
            }
        }
        let shape = self.register_obj_shape(shape_keys);
        for (key, child) in nested_pending.drain(..) {
            // The parent shape keys member *types*, not nested shapes — the
            // same outer shape holding a differently-shaped inner object
            // would silently misread, so it is a compile error in words.
            if let Some(existing) = self.obj_nested_shapes.insert((shape, key.clone()), child)
                && existing != child
            {
                return err(format!(
                    "`{key}` holds objects of different shapes in the same outer shape — compile-time shapes must agree"
                ));
            }
        }
        Ok(Val::Object(handle, shape))
    }

    /// A list literal: `[]` starts untyped, `[a, b]` types from its first
    /// element — homogeneous, mismatch is a compile error in words.
    fn list_literal(
        &mut self,
        entries: &[galva_syntax::ast::ListEntry],
    ) -> Result<Val<'ctx>, CompileError> {
        let handle = self.rt_call_tensor("galva_rt_list_new", &[])?;
        let mut elem_ty: Option<ScalarTy> = None;
        let mut obj_shape: Option<usize> = None;
        for entry in entries {
            if entry.label.is_some() {
                self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                return err("list values have no labels — `[a, b]`, not shape specs");
            }
            let v = self.expr(&entry.value)?;
            let vt = match v {
                Val::Int(_) => ScalarTy::Int,
                Val::Float(_) => ScalarTy::Float,
                Val::Bool(_) => ScalarTy::Bool,
                Val::Tensor(_) => ScalarTy::Tensor,
                Val::Text(_) => ScalarTy::Text,
                Val::LayerInstance(_, lt) => ScalarTy::LayerType(lt),
                Val::Chain(_, _) | Val::Closure(_, _) | Val::Tokenizer(_) => {
                    self.drop_value(v)?;
                    self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                    return err(
                        "lists of chains, closures or tokenizers are not in the compiled subset yet",
                    );
                }
                Val::List(_, lty) => {
                    if lty.list_elem().is_some_and(|e| e.is_list()) {
                        self.drop_value(v)?;
                        self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                        return err(
                            "lists nested deeper than two levels are not in the compiled subset yet",
                        );
                    }
                    if lty == ScalarTy::ListEmpty {
                        self.drop_value(v)?;
                        self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                        return err("a list element must be a typed list, not an empty one");
                    }
                    lty
                }
                Val::Object(_, shape) => {
                    match obj_shape {
                        None => obj_shape = Some(shape),
                        Some(existing) if existing == shape => {}
                        Some(_) => {
                            self.drop_value(v)?;
                            self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                            return err("a list of objects holds one shape — this element differs");
                        }
                    }
                    ScalarTy::Object
                }
                Val::NoneLit | Val::Holey(_) => {
                    self.drop_value(v)?;
                    self.emit_drop_list(handle, ScalarTy::ListEmpty)?;
                    return err("lists of none are not in the compiled subset yet");
                }
            };
            match elem_ty {
                None => elem_ty = Some(vt),
                Some(t) if t == vt => {}
                Some(t) => {
                    self.drop_value(v)?;
                    self.emit_drop_list(handle, ScalarTy::list_of(t))?;
                    return err(format!(
                        "a list holds one type — this one started with {t:?}"
                    ));
                }
            }
            self.list_push_value(handle, v, vt)?;
        }
        let lty = match (elem_ty, obj_shape) {
            (Some(ScalarTy::Object), Some(shape)) => ScalarTy::ListObject(shape),
            (other, _) => other.map_or(ScalarTy::ListEmpty, ScalarTy::list_of),
        };
        Ok(Val::List(handle, lty))
    }

    /// Push one value onto a list — marshalled through the word boundary,
    /// tensor elements cloned by the runtime.
    fn list_push_value(
        &mut self,
        list: PointerValue<'ctx>,
        v: Val<'ctx>,
        elem: ScalarTy,
    ) -> Result<(), CompileError> {
        // Object elements tag 4 directly — ScalarTy::Object is shapeless, so
        // list_of cannot answer for it; the runtime only needs the tag.
        let tag = if elem == ScalarTy::Object {
            4u64
        } else {
            ScalarTy::list_of(elem).elem_tag()
        };
        let is_tensor = self.i64().const_int(tag, false);
        // The runtime clones reference elements into the list — the caller's
        // own handle is still owned here and must drop after the call, exactly
        // like the operands of a binary tensor operation.
        let owned = match v {
            Val::Tensor(p) => Some((p, 1u8)),
            Val::Text(p) => Some((p, 2)),
            Val::List(p, _) => Some((p, 3)),
            Val::Object(p, _) | Val::LayerInstance(p, _) | Val::Closure(p, _) => Some((p, 4)),
            _ => None,
        };
        let word = self.marshal_out(v)?;
        let function = self
            .module
            .get_function("galva_rt_list_push")
            .expect("declared in the runtime");
        self.builder
            .build_call(
                function,
                &[list.into(), word.into(), is_tensor.into()],
                "lpush",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        if let Some((p, kind)) = owned {
            match kind {
                1 => self.emit_drop(p)?,
                2 => self.emit_drop_str(p)?,
                4 => self.emit_drop_obj(p)?,
                _ => self.emit_drop_list(p, ScalarTy::ListEmpty)?,
            }
        }
        Ok(())
    }

    /// Drop whatever a value owns — the shared cleanup of error paths.
    fn drop_value(&mut self, v: Val<'ctx>) -> Result<(), CompileError> {
        match v {
            Val::Tensor(p) => self.emit_drop(p),
            Val::List(p, lty) => self.emit_drop_list(p, lty),
            Val::Text(p) => self.emit_drop_str(p),
            Val::Object(p, _) | Val::LayerInstance(p, _) | Val::Closure(p, _) => {
                self.emit_drop_obj(p)
            }
            Val::Chain(p, ct) => self.emit_drop_list(p, ScalarTy::ChainType(ct)),
            Val::Tokenizer(p) => self.emit_drop_tokenizer(p),
            _ => Ok(()),
        }
    }

    /// Indexing: `xs[i]` — the element comes out owned, typed by the list.
    fn list_index(&mut self, object: &Expr, indices: &[Expr]) -> Result<Val<'ctx>, CompileError> {
        let v = self.expr(object)?;
        let Val::List(handle, lty) = v else {
            self.drop_value(v)?;
            return err("only list indexing compiles for now — `xs[i]`");
        };
        if indices.len() != 1 {
            self.emit_drop_list(handle, lty)?;
            return err("one index at a time in the compiled subset");
        }
        let Some(elem) = lty.list_elem() else {
            self.emit_drop_list(handle, lty)?;
            return err("indexing an empty list — its element type never appeared");
        };
        let iv = self.expr(&indices[0])?;
        let idx = self.as_int(iv)?;
        let is_tensor = self.i64().const_int(
            if elem == ScalarTy::Object {
                4
            } else {
                ScalarTy::list_of(elem).elem_tag()
            },
            false,
        );
        let function = self
            .module
            .get_function("galva_rt_list_get")
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(
                function,
                &[handle.into(), idx.into(), is_tensor.into()],
                "lget",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        self.emit_drop_list(handle, lty)?;
        let either::Either::Left(inkwell::values::BasicValueEnum::IntValue(word)) =
            call.try_as_basic_value()
        else {
            return err("list read did not return a word — internal error");
        };
        self.unmarshal_list_elem(word, lty)
    }

    /// Compile an axis-spec list like `[batch, dim]` or `[pixels: 784]` into
    /// the runtime ABI pieces: names pointer, sizes array, count.
    fn compile_axis_specs(
        &mut self,
        entries: &[galva_syntax::ast::ListEntry],
    ) -> Result<
        (
            inkwell::values::PointerValue<'ctx>,
            inkwell::values::PointerValue<'ctx>,
            u64,
        ),
        CompileError,
    > {
        let mut names = Vec::new();
        let mut sizes = Vec::new();
        for entry in entries {
            let name = if let Some(label) = &entry.label {
                label.name.clone()
            } else if let ExprKind::Ident(var) = &entry.value.kind {
                var.clone()
            } else {
                return err(
                    "axes need names — write `[batch, dim]` with variables, or `[pixels: 784]` with a label",
                );
            };
            names.push(name);
            let v = self.expr(&entry.value)?;
            sizes.push(self.as_int(v)?);
        }
        let joined = names.join(",");
        let names_ptr = self
            .builder
            .build_global_string_ptr(&joined, "axspec")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let array_type = self.i64().array_type(sizes.len() as u32);
        let arr = self
            .builder
            .build_alloca(array_type, "axspecsizes")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        for (i, size) in sizes.iter().enumerate() {
            let idx = self.i64().const_int(i as u64, false);
            // SAFETY: the alloca is an array of exactly the length this loop
            // enumerates, `idx` is that enumeration index, and the leading zero
            // indexes the array object itself.
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        array_type,
                        arr,
                        &[self.i64().const_int(0, false), idx],
                        "axspecp",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, *size)
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        }
        Ok((names_ptr.as_pointer_value(), arr, sizes.len() as u64))
    }

    /// One axis name from an argument — a bare word or a text literal, never
    /// evaluated (the evaluator's `axis_name_of`).
    fn axis_name_of(expr: &Expr) -> Result<String, CompileError> {
        match &expr.kind {
            ExprKind::Ident(name) => Ok(name.clone()),
            ExprKind::Text(text) => Ok(text.clone()),
            _ => err("`over:` takes an axis name, like `over: dim`"),
        }
    }

    /// The scalar-or-tensor math builtins: `sqrt(x)`, `exp(x)`, …
    /// Tensor argument → the tensor op; number argument → the f64 scalar form,
    /// always a float result, exactly the evaluator's rule.
    fn math_unary(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 1 {
            return err(format!("`{name}` takes exactly one argument"));
        }
        let v = self.expr(&args[0].value)?;
        match v {
            Val::NoneLit | Val::Holey(_) => err(format!("`{name}` does not apply to none")),
            Val::LayerInstance(_, _) => err(format!("`{name}` does not apply to a layer instance")),
            Val::Chain(_, _) => err(format!("`{name}` does not apply to a chain")),
            Val::Closure(_, _) => err(format!("`{name}` does not apply to a closure")),
            Val::Tokenizer(_) => err(format!("`{name}` does not apply to a tokenizer")),
            Val::Tensor(handle) => {
                let rt = format!("galva_rt_{name}");
                let result = self.rt_call_tensor(&rt, &[handle.into()]);
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            Val::Int(i) => {
                if name != "sqrt" {
                    return err(format!(
                        "scalar `{name}` does not exist in Galva — the math builtins beyond `sqrt` are tensor operations"
                    ));
                }
                let f = self
                    .builder
                    .build_signed_int_to_float(i, self.context.f64_type(), "tof")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.scalar_math(name, f)
            }
            Val::Float(f) => {
                if name != "sqrt" {
                    return err(format!(
                        "scalar `{name}` does not exist in Galva — the math builtins beyond `sqrt` are tensor operations"
                    ));
                }
                self.scalar_math(name, f)
            }
            Val::Bool(_) => err(format!("`{name}` needs a number, not a boolean")),
            Val::List(_, _) => err(format!("`{name}` needs a number or tensor, not a list")),
            Val::Text(_) => err(format!("`{name}` needs a number or tensor, not a string")),
            Val::Object(_, _) => err(format!("`{name}` needs a number or tensor, not an object")),
        }
    }

    fn scalar_math(&mut self, name: &str, f: FloatValue<'ctx>) -> Result<Val<'ctx>, CompileError> {
        let rt = format!("galva_rt_{name}_f64");
        let function = self
            .module
            .get_function(&rt)
            .expect("declared in the runtime");
        let call = self
            .builder
            .build_call(function, &[f.into()], "scalarmath")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::FloatValue(v)) => {
                Ok(Val::Float(v))
            }
            _ => err(format!("`{name}` did not return a float")),
        }
    }

    /// `adamFused(p, m, v, lrT)` — the fused engine step, returning the
    /// [pNext, mNext, vNext] list. Bit-exact against the composition it
    /// replaces, verified in galva-tensor's suite on both devices.
    fn adam_fused_call(
        &mut self,
        args: &[galva_syntax::ast::Arg],
        span: galva_diagnostics::Span,
    ) -> Result<Val<'ctx>, CompileError> {
        if args.len() != 4 || args.iter().any(|a| a.name.is_some()) {
            return err_at(
                span,
                "`adamFused` needs exactly four positional arguments — (p, m, v, lrT)",
            );
        }
        let mut handles = Vec::new();
        for arg in &args[..3] {
            let v = self.expr(&arg.value)?;
            let h = self.as_tensor_handle(v)?;
            handles.push(h);
        }
        let lr = self.expr(&args[3].value)?;
        let lr = match lr {
            Val::Float(f) => f,
            Val::Int(i) => self
                .builder
                .build_signed_int_to_float(i, self.context.f64_type(), "lrf")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
            _ => return err_at(span, "`adamFused` needs a numeric learning rate"),
        };
        let function = self
            .module
            .get_function("galva_rt_adam_fused")
            .expect("declared above");
        let call = self
            .builder
            .build_call(
                function,
                &[
                    handles[0].into(),
                    handles[1].into(),
                    handles[2].into(),
                    lr.into(),
                ],
                "adamfused",
            )
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        // The input handles are consumed — the runtime clones what it needs.
        for h in handles {
            self.emit_drop(h)?;
        }
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::PointerValue(p)) => {
                Ok(Val::List(p, ScalarTy::ListTensor))
            }
            _ => err_at(span, "`adamFused` did not return a list — internal error"),
        }
    }

    /// The tensor vocabulary: `softmax`, `argmax`, `gather`, `crossEntropy`,
    /// `iota`, `causalMask` — free-function forms.
    fn tensor_vocab_call(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        // Split positional args from the `over:` axis name.
        let mut positional = Vec::new();
        let mut over: Option<String> = None;
        for arg in args {
            if arg.name.as_ref().map(|i| i.name.as_str()) == Some("over") {
                over = Some(Self::axis_name_of(&arg.value)?);
            } else {
                positional.push(arg);
            }
        }
        let over_ptr =
            |me: &mut Self| -> Result<inkwell::values::PointerValue<'ctx>, CompileError> {
                let Some(over) = &over else {
                    return err("this operation needs its axis — `over: dim`");
                };
                Ok(me
                    .builder
                    .build_global_string_ptr(over, "axis1")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?
                    .as_pointer_value())
            };
        let tensor_arg = |me: &mut Self,
                          arg: &galva_syntax::ast::Arg|
         -> Result<PointerValue<'ctx>, CompileError> {
            let v = me.expr(&arg.value)?;
            me.as_tensor_handle(v)
        };
        match name {
            "conv1d" | "conv2d" => {
                // conv(x, w, over: chan, stride: 1, padding: valid) — ADR 0010.
                // stride is a literal count; padding is the word `valid` or
                // `same`, or a literal count of zero positions on both sides.
                let mut tensors = Vec::new();
                let mut stride: u64 = 1;
                let mut dilation: u64 = 1;
                let mut same = false;
                let mut causal = false;
                let mut count: u64 = 0;
                for arg in positional {
                    match arg.name.as_ref().map(|i| i.name.as_str()) {
                        None => tensors.push(arg),
                        Some("stride") => {
                            let galva_syntax::ast::ExprKind::Int(text) = &arg.value.kind else {
                                return err("`stride:` is a positive whole-number literal");
                            };
                            stride = text.parse::<u64>().map_err(|_| {
                                CompileError::bare(
                                    "`stride:` is a positive whole number".to_string(),
                                )
                            })?;
                        }
                        Some("dilation") => {
                            let galva_syntax::ast::ExprKind::Int(text) = &arg.value.kind else {
                                return err("`dilation:` is a positive whole-number literal");
                            };
                            dilation = text.parse::<u64>().map_err(|_| {
                                CompileError::bare(
                                    "`dilation:` is a positive whole number".to_string(),
                                )
                            })?;
                        }
                        Some("padding") => {
                            if let galva_syntax::ast::ExprKind::Int(text) = &arg.value.kind {
                                count = text.parse::<u64>().map_err(|_| {
                                    CompileError::bare(
                                        "padding is a count of positions — a positive whole number"
                                            .to_string(),
                                    )
                                })?;
                            } else {
                                match Self::axis_name_of(&arg.value)?.as_str() {
                                    "valid" => {}
                                    "same" => same = true,
                                    "causal" => causal = true,
                                    other => {
                                        return err(format!(
                                            "`padding:` is `valid`, `same`, `causal` or a count like `padding: 2` — `{other}` is none of those"
                                        ));
                                    }
                                }
                            }
                        }
                        Some(other) => {
                            return err(format!("`{name}` does not take `{other}:`"));
                        }
                    }
                }
                if tensors.len() != 2 {
                    return err(format!("`{name}` needs an input and a kernel"));
                }
                let x = tensor_arg(self, tensors[0])?;
                let w = tensor_arg(self, tensors[1])?;
                let ov = over_ptr(self)?;
                let s = self.i64().const_int(stride, false);
                let dl = self.i64().const_int(dilation, false);
                let sm = self.i64().const_int(same as u64, false);
                let cz = self.i64().const_int(causal as u64, false);
                let ct = self.i64().const_int(count, false);
                let result = self.rt_call_tensor(
                    "galva_rt_conv",
                    &[
                        x.into(),
                        w.into(),
                        ov.into(),
                        s.into(),
                        dl.into(),
                        sm.into(),
                        cz.into(),
                        ct.into(),
                    ],
                );
                self.emit_drop(x)?;
                self.emit_drop(w)?;
                result.map(Val::Tensor)
            }
            "upsample" => {
                // upsample(x, factor: n, over: time) — ADR 0026: nearest-
                // neighbour repetition along the named axis.
                let mut tensor_expr = None;
                let mut factor: u64 = 0;
                for arg in positional {
                    match arg.name.as_ref().map(|i| i.name.as_str()) {
                        None => tensor_expr = Some(arg),
                        Some("factor") => {
                            let galva_syntax::ast::ExprKind::Int(text) = &arg.value.kind else {
                                return err("`factor:` is a positive whole-number literal");
                            };
                            factor = text.parse::<u64>().map_err(|_| {
                                CompileError::bare(
                                    "`factor:` is a positive whole number".to_string(),
                                )
                            })?;
                        }
                        Some("over") => {}
                        Some(other) => {
                            return err(format!("`upsample` does not take `{other}:`"));
                        }
                    }
                }
                let Some(tensor_expr) = tensor_expr else {
                    return err("`upsample` needs a tensor — `upsample(x, factor: 4, over: time)`".to_string());
                };
                if factor == 0 {
                    return err("`upsample` needs `factor:` — how many times each position repeats".to_string());
                }
                let x = tensor_arg(self, tensor_expr)?;
                let ov = over_ptr(self)?;
                let f = self.i64().const_int(factor, false);
                let result =
                    self.rt_call_tensor("galva_rt_upsample", &[x.into(), ov.into(), f.into()]);
                self.emit_drop(x)?;
                result.map(Val::Tensor)
            }
            "concat" => {
                // concat(x, y, over: dim) — two tensors joined along the
                // named axis; galva-tensor carries the matching rules.
                if positional.len() != 2 {
                    return err(
                        "`concat` needs two tensors — `concat(x, y, over: dim)`".to_string()
                    );
                }
                let x = tensor_arg(self, positional[0])?;
                let y = tensor_arg(self, positional[1])?;
                let ov = over_ptr(self)?;
                let result =
                    self.rt_call_tensor("galva_rt_concat", &[x.into(), y.into(), ov.into()]);
                self.emit_drop(x)?;
                self.emit_drop(y)?;
                result.map(Val::Tensor)
            }
            "softmax" | "argmax" => {
                if positional.len() != 1 {
                    return err(format!("`{name}` takes one tensor"));
                }
                let x = tensor_arg(self, positional[0])?;
                let ov = over_ptr(self)?;
                let rt = format!("galva_rt_{name}");
                let result = self.rt_call_tensor(&rt, &[x.into(), ov.into()]);
                self.emit_drop(x)?;
                result.map(Val::Tensor)
            }
            "gather" => {
                if positional.len() != 2 {
                    return err("`gather` needs a tensor and indices");
                }
                let x = tensor_arg(self, positional[0])?;
                let idx = tensor_arg(self, positional[1])?;
                let ov = over_ptr(self)?;
                let result =
                    self.rt_call_tensor("galva_rt_gather", &[x.into(), idx.into(), ov.into()]);
                self.emit_drop(x)?;
                self.emit_drop(idx)?;
                result.map(Val::Tensor)
            }
            "crossEntropy" => {
                if positional.len() != 2 {
                    return err("`crossEntropy` needs logits and targets");
                }
                let a = tensor_arg(self, positional[0])?;
                let b = tensor_arg(self, positional[1])?;
                let result = self.rt_call_tensor("galva_rt_cross_entropy", &[a.into(), b.into()]);
                self.emit_drop(a)?;
                self.emit_drop(b)?;
                result.map(Val::Tensor)
            }
            "iota" => {
                if positional.len() != 1 {
                    return err("`iota` needs a shape, like `iota([tokens])`");
                }
                let ExprKind::List(entries) = &positional[0].value.kind else {
                    return err("`iota` takes a shape list, like `iota([tokens])`");
                };
                let (names, sizes, count) = self.compile_axis_specs(entries)?;
                self.rt_call_tensor(
                    "galva_rt_iota",
                    &[
                        names.into(),
                        sizes.into(),
                        self.i64().const_int(count, false).into(),
                    ],
                )
                .map(Val::Tensor)
            }
            "causalMask" => {
                if positional.len() != 1 {
                    return err("`causalMask` needs a size, like `causalMask(tokens)`");
                }
                let v = self.expr(&positional[0].value)?;
                let n = self.as_int(v)?;
                self.rt_call_tensor("galva_rt_causal_mask", &[n.into()])
                    .map(Val::Tensor)
            }
            _ => unreachable!("filtered by the caller"),
        }
    }

    /// `dot(a, b, over: [dimIn])`, `sum(x, over: [batch, dim])` — the `over:`
    /// names are axis positions, never evaluated (SPEC §6.1).
    fn tensor_axis_op(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let mut positional = Vec::new();
        let mut over: Option<String> = None;
        for arg in args {
            if arg.name.as_ref().map(|i| i.name.as_str()) == Some("over") {
                // `over: [batch, dim]` lists several axes; `over: dim` is the
                // same with one — both are axis names, never evaluated.
                match &arg.value.kind {
                    ExprKind::List(entries) => {
                        let mut axes = Vec::new();
                        for entry in entries {
                            if let ExprKind::Ident(axis) = &entry.value.kind {
                                axes.push(axis.clone());
                            } else {
                                return err("`over:` entries are axis names, not expressions");
                            }
                        }
                        over = Some(axes.join(","));
                    }
                    ExprKind::Ident(axis) => {
                        over = Some(axis.clone());
                    }
                    _ => {
                        return err(
                            "`over:` takes axis names — `over: dim` or `over: [batch, dim]`",
                        );
                    }
                }
            } else {
                positional.push(arg);
            }
        }
        let Some(over) = over else {
            return err(format!(
                "`{name}` needs its axes — `{name}(…, over: [dimIn])`"
            ));
        };
        let over_ptr = self
            .builder
            .build_global_string_ptr(&over, "overnames")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;

        let consume = |me: &mut Self,
                       arg: &galva_syntax::ast::Arg|
         -> Result<PointerValue<'ctx>, CompileError> {
            let v = me.expr(&arg.value)?;
            me.as_tensor_handle(v)
        };
        match (name, positional.len()) {
            ("dot", 2) => {
                let a = consume(self, positional[0])?;
                let b = consume(self, positional[1])?;
                let result = self.rt_call_tensor(
                    "galva_rt_dot",
                    &[a.into(), b.into(), over_ptr.as_pointer_value().into()],
                );
                self.emit_drop(a)?;
                self.emit_drop(b)?;
                result.map(Val::Tensor)
            }
            ("sum" | "mean", 1) => {
                let x = consume(self, positional[0])?;
                let rt = if name == "sum" {
                    "galva_rt_sum"
                } else {
                    "galva_rt_mean"
                };
                let result =
                    self.rt_call_tensor(rt, &[x.into(), over_ptr.as_pointer_value().into()]);
                self.emit_drop(x)?;
                result.map(Val::Tensor)
            }
            _ => err(format!(
                "`{name}` takes {} tensor argument(s)",
                if name == "dot" { "two" } else { "one" }
            )),
        }
    }

    /// `zeros([dim: 3])`, `randn([dim: 2], seed: 7)` — tensor constructors.
    fn tensor_constructor(
        &mut self,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let Some(first) = args.first() else {
            return err(format!(
                "`{name}` needs an axes list, like `{name}([dim: 3])`"
            ));
        };
        let ExprKind::List(entries) = &first.value.kind else {
            return err(format!(
                "`{name}` takes an axes list first — `{name}([dim: 3])`"
            ));
        };
        match name {
            "zeros" | "ones" => {
                let rt = if name == "zeros" {
                    "galva_rt_zeros"
                } else {
                    "galva_rt_ones"
                };
                self.emit_tensor_ctor(rt, entries, &[])
            }
            "randn" | "weights" => {
                let mut seed = self.i64().const_int(42, false);
                for arg in &args[1..] {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("seed") {
                        let v = self.expr(&arg.value)?;
                        seed = self.as_int(v)?;
                    }
                }
                let rt = if name == "randn" {
                    "galva_rt_randn"
                } else {
                    "galva_rt_weights"
                };
                self.emit_tensor_ctor(rt, entries, &[seed.into()])
            }
            "full" => {
                let mut value = None;
                for arg in &args[1..] {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("value") {
                        value = Some(self.expr(&arg.value)?);
                    }
                }
                let Some(value) = value else {
                    return err("`full` needs a value — `full([dim: 3], value: 2.0)`");
                };
                let v = match value {
                    Val::Int(i) => self
                        .builder
                        .build_signed_int_to_float(i, self.context.f64_type(), "fval")
                        .map_err(|e| CompileError::bare(format!("builder error: {e}")))?,
                    Val::Float(f) => f,
                    _ => return err("`full`'s value must be a number"),
                };
                self.emit_tensor_ctor("galva_rt_full", entries, &[v.into()])
            }
            _ => unreachable!("filtered by the caller"),
        }
    }

    /// Print a constant string through the runtime — one stdout for
    /// everything, so the order of mixed prints stays exact.
    fn emit_print_literal(&mut self, text: &str) -> Result<(), CompileError> {
        let s = self
            .builder
            .build_global_string_ptr(text, "plstr")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        let function = self
            .module
            .get_function("galva_rt_print_cstr")
            .expect("declared in the runtime");
        self.builder
            .build_call(function, &[s.as_pointer_value().into()], "printlit")
            .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
        Ok(())
    }

    /// Emit the kind descriptor for one object shape: `[count, kind…]` at the
    /// returned offset inside `out`. Kind codes are the list protocol extended
    /// — negative values point at nested descriptors by absolute offset,
    /// 30 `<function>`, 31 `<layer instance>`, 33 `none`, `1000+n` a chain.
    fn object_descriptor(
        &mut self,
        shape: usize,
        out: &mut Vec<i64>,
        offsets: &mut std::collections::HashMap<usize, i64>,
        depth: usize,
    ) -> Result<i64, CompileError> {
        if let Some(offset) = offsets.get(&shape) {
            if *offset == 0 && depth > 0 {
                return err("printing recursive object shapes is not in the compiled subset yet");
            }
            return Ok(*offset);
        }
        if depth > 8 {
            return err("printing objects nested deeper than 8 is not in the compiled subset yet");
        }
        let offset = out.len() as i64;
        offsets.insert(shape, offset);
        out.push(0); // count, patched at the end
        let Some(members) = self.obj_shapes.get(shape).cloned() else {
            return err("an object shape the descriptor does not know");
        };
        // Member kinds are reserved BEFORE recursing — nested descriptors
        // must land after this block, never interleaved inside it.
        let base = out.len();
        out.resize(base + members.len(), 0);
        for (i, (member_name, ty)) in members.iter().enumerate() {
            let kind: i64 = match ty {
                ScalarTy::Int => 0,
                ScalarTy::Float => 1,
                ScalarTy::Bool => 2,
                ScalarTy::Tensor => 3,
                ScalarTy::Text => 4,
                ScalarTy::NoneTy => 33,
                ScalarTy::ClosureType(_) => 30,
                ScalarTy::LayerType(_) => 31,
                ScalarTy::ChainType(ct) => {
                    1000 + self.chain_types.get(*ct).map(|c| c.len()).unwrap_or(0) as i64
                }
                ScalarTy::Object => {
                    // The member's nested shape lives in the dedicated
                    // registry — the same lookup member access performs.
                    let Some(nested) = self
                        .obj_nested_shapes
                        .get(&(shape, member_name.clone()))
                        .copied()
                    else {
                        return err(format!(
                            "internal: nested object member `{member_name}` has no registered shape"
                        ));
                    };
                    -self.object_descriptor(nested, out, offsets, depth + 1)?
                }
                ScalarTy::ListObject(_) | ScalarTy::ListLayer(_) => {
                    return err("printing lists of objects is not in the compiled subset yet");
                }
                other if other.is_list() => 10 + other.print_kind() as i64,
                _ => 0,
            };
            out[base + i] = kind;
        }
        out[offset as usize] = members.len() as i64;
        Ok(offset)
    }

    fn emit_print(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<IntValue<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`print` takes exactly one argument in the compiled subset");
        }
        let value = self.expr(&args[0].value)?;
        if let Val::Tensor(p) = value {
            let function = self
                .module
                .get_function("galva_rt_print")
                .expect("declared in the runtime");
            self.builder
                .build_call(function, &[p.into()], "printt")
                .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            self.emit_drop(p)?;
            return Ok(self.i64().const_int(0, false));
        }
        match value {
            Val::NoneLit => {
                let handle = self.str_literal_handle("none")?;
                let function = self
                    .module
                    .get_function("galva_rt_str_print")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[handle.into()], "printn")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_str(handle)?;
            }
            Val::Holey(_) => {
                return err(
                    "printing a variable that is still none everywhere — assign it a value first",
                );
            }
            Val::LayerInstance(p, _) => {
                // The oracle prints a constant — so does the compiler.
                self.emit_print_literal("<layer instance>")?;
                self.emit_drop_obj(p)?;
            }
            Val::Chain(p, ct) => {
                // `<chain of N block(s)>` — N is compile-time knowledge.
                let blocks = self.chain_types.get(ct).map(|c| c.len()).unwrap_or(0);
                self.emit_print_literal(&format!("<chain of {blocks} block(s)>"))?;
                self.emit_drop_list(p, ScalarTy::ChainType(ct))?;
            }
            Val::Closure(p, _) => {
                self.emit_print_literal("<function>")?;
                self.emit_drop_obj(p)?;
            }
            Val::Tokenizer(p) => {
                // `<tokenizer of N pieces>` — the runtime reads the oracle's
                // format off the handle, byte for byte.
                let function = self
                    .module
                    .get_function("galva_rt_tokenizer_print")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[p.into()], "tokprint")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_tokenizer(p)?;
            }
            Val::Object(p, shape) => {
                // `{ k: v, k: v }` — the runtime walks the members, the
                // compiler hands it the kind descriptor it cannot recover.
                let mut kinds = Vec::new();
                let mut offsets = std::collections::HashMap::new();
                self.object_descriptor(shape, &mut kinds, &mut offsets, 0)?;
                let n = kinds.len() as u64;
                let i64t = self.i64();
                let arr_ty = i64t.array_type(n as u32);
                let words: Vec<inkwell::values::IntValue> = kinds
                    .iter()
                    .map(|k| i64t.const_int(*k as u64, true))
                    .collect();
                let array = i64t.const_array(&words);
                let global = self.module.add_global(
                    arr_ty,
                    Some(inkwell::AddressSpace::default()),
                    "objkinds",
                );
                global.set_initializer(&array);
                global.set_constant(true);
                let function = self
                    .module
                    .get_function("galva_rt_print_object")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(
                        function,
                        &[
                            p.into(),
                            global.as_pointer_value().into(),
                            i64t.const_int(n, false).into(),
                        ],
                        "oprint",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_obj(p)?;
            }
            Val::Text(p) => {
                let function = self
                    .module
                    .get_function("galva_rt_str_print")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[p.into()], "sprint")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_str(p)?;
            }
            Val::Int(v) => {
                // Through the runtime — one stdout for everything, so the
                // order of mixed scalar/tensor prints is exact.
                let function = self
                    .module
                    .get_function("galva_rt_print_i64")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[v.into()], "printi")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            }
            Val::Float(v) => {
                // Through the runtime: Rust's Display, shortest round-trip —
                // printf's %g cannot match it on every value.
                let function = self
                    .module
                    .get_function("galva_rt_print_f64")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[v.into()], "printf64")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            }
            Val::List(p, lty) => {
                let kind = self.i64().const_int(lty.print_kind(), false);
                let function = self
                    .module
                    .get_function("galva_rt_print_list")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[p.into(), kind.into()], "lprint")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                self.emit_drop_list(p, lty)?;
            }
            Val::Tensor(_) => unreachable!("tensors are handled before this match"),
            Val::Bool(v) => {
                let true_str = self
                    .builder
                    .build_global_string_ptr("true", "boolt")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let false_str = self
                    .builder
                    .build_global_string_ptr("false", "boolf")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                let bit = self.bool_bit(v);
                let chosen = self
                    .builder
                    .build_select(
                        bit,
                        true_str.as_pointer_value(),
                        false_str.as_pointer_value(),
                        "boolstr",
                    )
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
                // Through the runtime — one stdout for everything.
                let function = self
                    .module
                    .get_function("galva_rt_print_cstr")
                    .expect("declared in the runtime");
                self.builder
                    .build_call(function, &[chosen.into()], "printb")
                    .map_err(|e| CompileError::bare(format!("builder error: {e}")))?;
            }
        }
        Ok(self.i64().const_int(0, false))
    }
}
