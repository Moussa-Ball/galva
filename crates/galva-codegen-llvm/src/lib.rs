//! LLVM native code generation for Galva — the M5 pipeline end (ADR 0002).
//!
//! First slice, honestly scoped: programs in the static integer subset —
//! i64 arithmetic and comparisons, variables, `if`/`for`/`while`, user
//! functions with integer parameters and returns, `print` of integers.
//! Anything outside the subset is a hard error in plain words, never a guess.

use std::collections::HashMap;

use galva_syntax::ast::{
    BinOp, Block, Expr, ExprKind, FnBody, FnDecl, Program, Stmt, StmtKind, UnOp,
};
use inkwell::IntPredicate;
use inkwell::builder::Builder;
use inkwell::context::Context;
use inkwell::module::Module;
use inkwell::values::{FloatValue, FunctionValue, IntValue, PointerValue};

#[derive(Clone, Copy, PartialEq)]
enum ScalarTy {
    Int,
    Float,
    /// Stored as i64 0/1 — but a distinct type: `if` requires it, arithmetic forbids it.
    Bool,
    /// An opaque runtime handle owning one tensor clone (M5 slice 2).
    Tensor,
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
}

/// A construct outside the compiled subset — reported with what is missing.
#[derive(Debug)]
pub struct CompileError(pub String);

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for CompileError {}

fn err<T>(message: impl Into<String>) -> Result<T, CompileError> {
    Err(CompileError(message.into()))
}

/// Compile a program in the static integer subset into LLVM IR text.
/// The module is self-contained except for `printf` from the C library.
pub fn compile_to_ir(program: &Program) -> Result<String, CompileError> {
    let context = Context::create();
    let mut compiler = Compiler::new(&context);
    compiler.declare_runtime();
    compiler.compile_program(program)?;
    compiler.verify()?;
    Ok(compiler.module.print_to_string().to_string())
}

/// Compile and write an object file for the host target.
pub fn compile_to_object(program: &Program, path: &std::path::Path) -> Result<(), CompileError> {
    use inkwell::targets::{
        CodeModel, FileType, InitializationConfig, RelocMode, Target, TargetMachine,
    };
    let context = Context::create();
    let mut compiler = Compiler::new(&context);
    compiler.declare_runtime();
    compiler.compile_program(program)?;
    compiler.verify()?;

    Target::initialize_native(&InitializationConfig::default())
        .map_err(|e| CompileError(format!("cannot initialize the native target: {e}")))?;
    let triple = TargetMachine::get_default_triple();
    let target = Target::from_triple(&triple)
        .map_err(|e| CompileError(format!("no target for this machine: {e}")))?;
    let machine = target
        .create_target_machine(
            &triple,
            "generic",
            "",
            inkwell::OptimizationLevel::Default,
            RelocMode::PIC,
            CodeModel::Default,
        )
        .ok_or_else(|| CompileError("cannot create the target machine".to_string()))?;
    machine
        .write_to_file(&compiler.module, FileType::Object, path)
        .map_err(|e| CompileError(format!("cannot write the object file: {e}")))
}

struct Compiler<'ctx> {
    context: &'ctx Context,
    module: Module<'ctx>,
    builder: Builder<'ctx>,
    /// User functions, declared before use so recursion works.
    functions: HashMap<String, FunctionValue<'ctx>>,
    /// Variables of the current function: name → stack slot.
    slots: HashMap<String, (PointerValue<'ctx>, ScalarTy)>,
    /// Lexical scopes: names created in each block level, innermost last.
    /// Mirrors the interpreter — block-created variables die with the block.
    scopes: Vec<Vec<String>>,
}

impl<'ctx> Compiler<'ctx> {
    fn new(context: &'ctx Context) -> Self {
        let module = context.create_module("galva");
        Compiler {
            context,
            module,
            builder: context.create_builder(),
            functions: HashMap::new(),
            slots: HashMap::new(),
            scopes: Vec::new(),
        }
    }

    fn i64(&self) -> inkwell::types::IntType<'ctx> {
        self.context.i64_type()
    }

    fn declare_runtime(&mut self) {
        let i8_ptr = self.context.ptr_type(inkwell::AddressSpace::default());
        let printf_type = self.i64().fn_type(&[i8_ptr.into()], true);
        self.module.add_function("printf", printf_type, None);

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
    }

    /// Drop every tensor slot of the current function — end-of-scope and
    /// return paths both pass through here, so every handle dies exactly once.
    fn emit_drop_all_slots(&mut self) -> Result<(), CompileError> {
        let tensors: Vec<PointerValue<'ctx>> = self
            .slots
            .values()
            .filter(|(_, ty)| *ty == ScalarTy::Tensor)
            .map(|(slot, _)| *slot)
            .collect();
        let ptr_ty = self.context.ptr_type(inkwell::AddressSpace::default());
        for slot in tensors {
            let handle = self
                .builder
                .build_load(ptr_ty, slot, "scope_drop")
                .map_err(|e| CompileError(format!("builder error: {e}")))?
                .into_pointer_value();
            self.emit_drop(handle)?;
        }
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
            .ok_or_else(|| CompileError(format!("runtime function `{name}` is missing")))?;
        let call = self
            .builder
            .build_call(function, args, name)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
            let Some(label) = &entry.label else {
                return err("tensor axes need names — `zeros([dim: 3])`, not `zeros([3])`");
            };
            names.push(label.name.clone());
            let v = self.expr(&entry.value)?;
            sizes.push(self.as_int(v)?);
        }
        let joined = names.join(",");
        let names_ptr = self
            .builder
            .build_global_string_ptr(&joined, "axnames")
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        let array_type = self.i64().array_type(sizes.len() as u32);
        let arr = self
            .builder
            .build_alloca(array_type, "axsizes")
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        for (i, size) in sizes.iter().enumerate() {
            let idx = self.i64().const_int(i as u64, false);
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        array_type,
                        arr,
                        &[self.i64().const_int(0, false), idx],
                        "axp",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, *size)
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
        // Declare every function first — recursion and forward references.
        for stmt in &program.stmts {
            if let StmtKind::Fn(decl) = &stmt.kind {
                self.declare_fn(decl)?;
            }
        }
        // Define them.
        for stmt in &program.stmts {
            if let StmtKind::Fn(decl) = &stmt.kind {
                self.define_fn(decl)?;
            }
        }
        // Top-level statements become main.
        let main_type = self.i64().fn_type(&[], false);
        let main = self.module.add_function("main", main_type, None);
        let entry = self.context.append_basic_block(main, "entry");
        self.builder.position_at_end(entry);
        self.slots.clear();
        for stmt in &program.stmts {
            if matches!(stmt.kind, StmtKind::Fn(_)) {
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
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
        }
        Ok(())
    }

    /// LLVM's own verifier: invalid IR is a compile-time error in plain words,
    /// never a crash of the compiled program.
    fn verify(&self) -> Result<(), CompileError> {
        self.module.verify().map_err(|e| {
            CompileError(format!(
                "internal compiler error — invalid IR: {}",
                e.to_string()
            ))
        })
    }

    fn declare_fn(&mut self, decl: &FnDecl) -> Result<(), CompileError> {
        for param in &decl.params {
            if param.default.is_some() {
                return err(format!(
                    "`{}` has a default parameter — not in the compiled subset yet",
                    decl.name.name
                ));
            }
        }
        let param_types: Vec<_> = decl.params.iter().map(|_| self.i64().into()).collect();
        let fn_type = self.i64().fn_type(&param_types, false);
        let function = self.module.add_function(&decl.name.name, fn_type, None);
        self.functions.insert(decl.name.name.clone(), function);
        Ok(())
    }

    fn define_fn(&mut self, decl: &FnDecl) -> Result<(), CompileError> {
        let function = self.functions[&decl.name.name];
        let entry = self.context.append_basic_block(function, "entry");
        self.builder.position_at_end(entry);
        self.slots.clear();
        self.scopes.clear();
        self.begin_scope();
        for (i, param) in decl.params.iter().enumerate() {
            let slot = self.alloca(&param.name.name, ScalarTy::Int);
            let value = function
                .get_nth_param(i as u32)
                .ok_or_else(|| CompileError("missing parameter value".to_string()))?;
            self.builder
                .build_store(slot, value)
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
        }
        let body = match &decl.body {
            FnBody::Block(block) => block,
            _ => {
                return err(format!(
                    "`{}` uses an expression body — only block bodies compile for now",
                    decl.name.name
                ));
            }
        };
        self.block(body)?;
        // Functions that fall off the end return 0 — the subset requires an
        // explicit return everywhere control can escape, enforced by usage.
        let terminated = self
            .builder
            .get_insert_block()
            .and_then(|b| b.get_terminator())
            .is_some();
        if !terminated {
            let zero = self.i64().const_int(0, false);
            self.builder
                .build_return(Some(&zero))
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
        }
        Ok(())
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
            if let Some((slot, ScalarTy::Tensor)) = self.slots.get(&name) {
                // A return-terminated path already dropped every slot.
                if !terminated {
                    let slot = *slot;
                    let handle = self
                        .builder
                        .build_load(
                            self.context.ptr_type(inkwell::AddressSpace::default()),
                            slot,
                            "scope_exit",
                        )
                        .map_err(|e| CompileError(format!("builder error: {e}")))?
                        .into_pointer_value();
                    self.emit_drop(handle)?;
                }
                // else: a return already dropped every slot on this path.
            }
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
            ScalarTy::Tensor => self
                .context
                .ptr_type(inkwell::AddressSpace::default())
                .into(),
        };
        let slot = builder
            .build_alloca(llvm_ty, name)
            .expect("alloca can always be built");
        self.slots.insert(name.to_string(), (slot, ty));
        slot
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
        match &stmt.kind {
            StmtKind::Assign { targets, value, .. } => {
                let v = self.expr(value)?;
                if targets.len() != 1 {
                    return err("destructuring assignment is not in the compiled subset yet");
                }
                let ExprKind::Ident(name) = &targets[0].kind else {
                    return err("only plain variable assignment compiles for now");
                };
                let ty = match v {
                    Val::Int(_) => ScalarTy::Int,
                    Val::Float(_) => ScalarTy::Float,
                    Val::Bool(_) => ScalarTy::Bool,
                    Val::Tensor(_) => ScalarTy::Tensor,
                };
                // `preexisting` distinguishes reassignment from first assignment:
                // only a reassignment drops the slot's previous tensor handle —
                // a fresh alloca holds garbage that must never be dropped.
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
                        if let Some(scope) = self.scopes.last_mut() {
                            scope.push(name.clone());
                        }
                        (self.alloca(name, ty), false)
                    }
                };
                let raw: inkwell::values::BasicValueEnum = match v {
                    Val::Int(i) | Val::Bool(i) => i.into(),
                    Val::Float(f) => f.into(),
                    Val::Tensor(p) => p.into(),
                };
                // Reassignment: the slot's previous tensor handle is dropped —
                // the ownership discipline that keeps loops flat in memory.
                if ty == ScalarTy::Tensor && preexisting {
                    let (slot, _) = self
                        .slots
                        .get(name)
                        .expect("a preexisting variable always has its slot");
                    let slot = *slot;
                    let old = self
                        .builder
                        .build_load(
                            self.context.ptr_type(inkwell::AddressSpace::default()),
                            slot,
                            "old",
                        )
                        .map_err(|e| CompileError(format!("builder error: {e}")))?
                        .into_pointer_value();
                    self.emit_drop(old)?;
                }
                self.builder
                    .build_store(slot, raw)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
                        self.as_int(v)?
                    }
                    None => self.i64().const_int(0, false),
                };
                self.emit_drop_all_slots()?;
                self.builder
                    .build_return(Some(&v))
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
                        .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
                // Only `for i in a..b` integer ranges compile in this slice.
                let ExprKind::Range {
                    start,
                    end,
                    inclusive,
                } = &iter.kind
                else {
                    return err("only range loops compile for now — `for i in a..b`");
                };
                if vars.len() != 1 {
                    return err("only one loop variable compiles for now");
                }
                let start_val = self.expr(start)?;
                let end_val = self.expr(end)?;
                let start_v = self.as_int(start_val)?;
                let end_v = self.as_int(end_val)?;
                let function = self
                    .builder
                    .get_insert_block()
                    .and_then(|b| b.get_parent())
                    .expect("inside a function");
                let var = &vars[0].name;
                let slot = self.alloca(var, ScalarTy::Int);
                self.builder
                    .build_store(slot, start_v)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;

                let cond_block = self.context.append_basic_block(function, "for_cond");
                let body_block = self.context.append_basic_block(function, "for_body");
                let after_block = self.context.append_basic_block(function, "for_after");
                self.builder
                    .build_unconditional_branch(cond_block)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;

                self.builder.position_at_end(cond_block);
                let loaded = self.load(var)?;
                let current = self.as_int(loaded)?;
                let limit = if *inclusive {
                    end_v
                } else {
                    self.builder
                        .build_int_sub(end_v, self.i64().const_int(1, false), "limit")
                        .map_err(|e| CompileError(format!("builder error: {e}")))?
                };
                let keep_going = self
                    .builder
                    .build_int_compare(IntPredicate::SLE, current, limit, "cond")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder
                    .build_conditional_branch(keep_going, body_block, after_block)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;

                self.builder.position_at_end(body_block);
                self.begin_scope();
                self.block(body)?;
                self.end_scope()?;
                let loaded = self.load(var)?;
                let current = self.as_int(loaded)?;
                let next = self
                    .builder
                    .build_int_add(current, self.i64().const_int(1, false), "next")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder
                    .build_store(slot, next)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder
                    .build_unconditional_branch(cond_block)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder.position_at_end(after_block);
                Ok(())
            }
            StmtKind::While { cond, body } => {
                let function = self
                    .builder
                    .get_insert_block()
                    .and_then(|b| b.get_parent())
                    .expect("inside a function");
                let cond_block = self.context.append_basic_block(function, "while_cond");
                let body_block = self.context.append_basic_block(function, "while_body");
                let after_block = self.context.append_basic_block(function, "while_after");
                self.builder
                    .build_unconditional_branch(cond_block)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;

                self.builder.position_at_end(cond_block);
                let cond_v = self.expr(cond)?;
                let cond_b = self.as_bool(cond_v)?;
                let bit = self.bool_bit(cond_b);
                self.builder
                    .build_conditional_branch(bit, body_block, after_block)
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;

                self.builder.position_at_end(body_block);
                self.begin_scope();
                self.block(body)?;
                self.end_scope()?;
                self.jump_unless_terminated(cond_block)?;
                self.builder.position_at_end(after_block);
                Ok(())
            }
            other => err(format!(
                "this statement is not in the compiled subset yet: {other:?}"
            )),
        }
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
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
        }
        Ok(())
    }

    fn load(&self, name: &str) -> Result<Val<'ctx>, CompileError> {
        let (slot, ty) = self
            .slots
            .get(name)
            .ok_or_else(|| CompileError(format!("`{name}` is not defined here")))?;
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
        };
        // Loading a tensor clones its handle — every compiled value owns its
        // handle, so dropping after use is always correct.
        let loaded = match (ty, loaded) {
            (ScalarTy::Tensor, Ok(Val::Tensor(p))) => self.emit_clone(p).map(Val::Tensor),
            (_, other) => other.map_err(|e| CompileError(format!("builder error: {e}"))),
        };
        loaded.map_err(|e| CompileError(format!("builder error: {e}")))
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
            ExprKind::Ident(name) => self.load(name),
            ExprKind::Unary { op, operand } => {
                let v = self.expr(operand)?;
                match (op, v) {
                    (UnOp::Neg, Val::Int(i)) => self
                        .builder
                        .build_int_neg(i, "neg")
                        .map(Val::Int)
                        .map_err(|e| CompileError(format!("builder error: {e}"))),
                    (UnOp::Neg, Val::Float(f)) => self
                        .builder
                        .build_float_neg(f, "neg")
                        .map(Val::Float)
                        .map_err(|e| CompileError(format!("builder error: {e}"))),
                    (UnOp::Not, Val::Bool(b)) => {
                        let truthy = self.bool_bit(b);
                        let flipped = self
                            .builder
                            .build_not(truthy, "not")
                            .map_err(|e| CompileError(format!("builder error: {e}")))?;
                        self.builder
                            .build_int_z_extend(flipped, self.i64(), "not64")
                            .map(Val::Bool)
                            .map_err(|e| CompileError(format!("builder error: {e}")))
                    }
                    (UnOp::Not, _) => {
                        err("`not` expects true or false — Galva does not guess truthiness")
                    }
                    (UnOp::Neg, Val::Bool(_)) => err(
                        "negating a boolean is not in the compiled subset — booleans are their own type",
                    ),
                    (UnOp::Neg, Val::Tensor(_)) => err(
                        "negating a tensor is not in the compiled subset yet — write `0 - x` for now",
                    ),
                }
            }
            ExprKind::Binary { op, left, right } => {
                match op {
                    BinOp::And => return self.lazy_and(left, right).map(Val::Bool),
                    BinOp::Or => return self.lazy_or(left, right).map(Val::Bool),
                    BinOp::Pipe => {
                        if let ExprKind::Ident(name) = &right.kind {
                            let arg = self.expr(left)?;
                            let argi = self.as_int(arg)?;
                            return self.call_function(name, &[argi]).map(Val::Int);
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
                    if name == "print" {
                        return self.emit_print(args).map(Val::Int);
                    }
                    if matches!(name.as_str(), "zeros" | "ones" | "randn" | "full") {
                        return self.tensor_constructor(name, args);
                    }
                    if matches!(name.as_str(), "dot" | "sum" | "mean") {
                        return self.tensor_axis_op(name, args);
                    }
                    if name == "tensor" {
                        return self.tensor_from_data_call(args);
                    }
                    let mut values = Vec::new();
                    for arg in args {
                        if arg.name.is_some() {
                            return err("named arguments are not in the compiled subset yet");
                        }
                        let v = self.expr(&arg.value)?;
                        values.push(self.as_int(v)?);
                    }
                    return self.call_function(name, &values).map(Val::Int);
                }
                if let ExprKind::Member { object, name } = &callee.kind {
                    return self.tensor_method_call(object, &name.name, args);
                }
                err("only direct function calls compile for now")
            }
            ExprKind::Member { object, name } => self.tensor_member(object, &name.name),
            other => err(format!(
                "this expression is not in the compiled subset yet: {other:?}"
            )),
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
        let rt = match op {
            BinOp::Add => "galva_rt_add",
            BinOp::Sub => "galva_rt_sub",
            BinOp::Mul => "galva_rt_mul",
            BinOp::Div => "galva_rt_div",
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
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.rt_call_tensor("galva_rt_scalar", &[f.into()])
            }
            Val::Float(f) => self.rt_call_tensor("galva_rt_scalar", &[f.into()]),
            Val::Bool(_) => err("a boolean cannot become a tensor"),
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
        match (l, r) {
            (Val::Int(li), Val::Int(ri)) => self.int_binary(op, li, ri),
            (Val::Float(lf), Val::Float(rf)) => self.float_binary(op, lf, rf),
            (Val::Tensor(_), _) | (_, Val::Tensor(_)) => self.tensor_binary(op, l, r),
            (Val::Bool(_), _) | (_, Val::Bool(_)) => err(
                "arithmetic on booleans is not in the compiled subset — booleans are their own type",
            ),
            _ => err(
                "mixing integers and floats is not in the compiled subset yet — convert explicitly or keep one type",
            ),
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
            f(&self.builder).map_err(|e| CompileError(format!("builder error: {e}")))
        };
        match op {
            BinOp::Add => build(&|b| b.build_int_add(l, r, "add")).map(Val::Int),
            BinOp::Sub => build(&|b| b.build_int_sub(l, r, "sub")).map(Val::Int),
            BinOp::Mul => build(&|b| b.build_int_mul(l, r, "mul")).map(Val::Int),
            BinOp::Div => build(&|b| b.build_int_signed_div(l, r, "div")).map(Val::Int),
            BinOp::Mod => build(&|b| b.build_int_signed_rem(l, r, "mod")).map(Val::Int),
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
            f(&self.builder).map_err(|e| CompileError(format!("builder error: {e}")))
        };
        let fcmp = |pred: FloatPredicate| -> Result<Val<'ctx>, CompileError> {
            let cmp = self
                .builder
                .build_float_compare(pred, l, r, "fcmp")
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
            self.builder
                .build_int_z_extend(cmp, self.i64(), "fcmp64")
                .map(Val::Bool)
                .map_err(|e| CompileError(format!("builder error: {e}")))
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
            other => err(format!(
                "this float operator is not in the compiled subset yet: {other:?}"
            )),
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
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder
            .build_int_z_extend(cmp, self.i64(), "cmp64")
            .map_err(|e| CompileError(format!("builder error: {e}")))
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
        let result = self.alloca("and_result", ScalarTy::Int);
        let li = self.as_bool(l)?;
        self.builder
            .build_store(result, li)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        let truthy = self.bool_bit(li);
        self.builder
            .build_conditional_branch(truthy, eval_right, merge)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder.position_at_end(eval_right);
        let r = self.expr(right)?;
        let ri = self.as_bool(r)?;
        self.builder
            .build_store(result, ri)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(merge)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder.position_at_end(merge);
        self.builder
            .build_load(self.i64(), result, "and_value")
            .map(|v| v.into_int_value())
            .map_err(|e| CompileError(format!("builder error: {e}")))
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
        let result = self.alloca("or_result", ScalarTy::Int);
        let li = self.as_bool(l)?;
        self.builder
            .build_store(result, li)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        let truthy = self.bool_bit(li);
        self.builder
            .build_conditional_branch(truthy, merge, eval_right)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder.position_at_end(eval_right);
        let r = self.expr(right)?;
        let ri = self.as_bool(r)?;
        self.builder
            .build_store(result, ri)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder
            .build_unconditional_branch(merge)
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        self.builder.position_at_end(merge);
        self.builder
            .build_load(self.i64(), result, "or_value")
            .map(|v| v.into_int_value())
            .map_err(|e| CompileError(format!("builder error: {e}")))
    }

    fn call_function(
        &mut self,
        name: &str,
        args: &[IntValue<'ctx>],
    ) -> Result<IntValue<'ctx>, CompileError> {
        let function = self.functions.get(name).ok_or_else(|| {
            CompileError(format!(
                "`{name}` is not a compiled function — builtins are not in the subset yet"
            ))
        })?;
        let arg_values: Vec<inkwell::values::BasicMetadataValueEnum> =
            args.iter().map(|v| (*v).into()).collect();
        let call = self
            .builder
            .build_call(*function, &arg_values, "call")
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        match call.try_as_basic_value() {
            either::Either::Left(inkwell::values::BasicValueEnum::IntValue(v)) => Ok(v),
            _ => err(format!("`{name}` did not return an integer")),
        }
    }

    /// Method calls on tensors: `loss.backward()`, `w.zerosLike()`, …
    fn tensor_method_call(
        &mut self,
        object: &Expr,
        name: &str,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<Val<'ctx>, CompileError> {
        let v = self.expr(object)?;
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
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                return Ok(Val::Int(self.i64().const_int(0, false)));
            }
            ("zerosLike", true) => self.rt_call_tensor("galva_rt_zeros_like", &[handle.into()]),
            ("detach", true) => self.rt_call_tensor("galva_rt_detach", &[handle.into()]),
            ("item", true) => {
                let function = self
                    .module
                    .get_function("galva_rt_item")
                    .expect("declared in the runtime");
                let call = self
                    .builder
                    .build_call(function, &[handle.into()], "item")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.emit_drop(handle)?;
                return match call.try_as_basic_value() {
                    either::Either::Left(inkwell::values::BasicValueEnum::FloatValue(f)) => {
                        Ok(Val::Float(f))
                    }
                    _ => err("`item` did not return a number"),
                };
            }
            _ => {
                self.emit_drop(handle)?;
                return err(format!(
                    "the tensor method `{name}` is not in the compiled subset yet"
                ));
            }
        };
        self.emit_drop(handle)?;
        result.map(Val::Tensor)
    }

    /// Member access on tensors — `.grad` is the one that exists so far.
    fn tensor_member(&mut self, object: &Expr, name: &str) -> Result<Val<'ctx>, CompileError> {
        let v = self.expr(object)?;
        let handle = self.as_tensor_handle(v)?;
        match name {
            "grad" => {
                let result = self.rt_call_tensor("galva_rt_grad", &[handle.into()]);
                self.emit_drop(handle)?;
                result.map(Val::Tensor)
            }
            _ => {
                self.emit_drop(handle)?;
                err(format!(
                    "the tensor member `.{name}` is not in the compiled subset yet"
                ))
            }
        }
    }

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
                    if let ExprKind::Ident(axis) = &entry.value.kind {
                        spec.push((axis.clone(), entry.value.clone()));
                    } else {
                        return err("`axes:` entries are axis names");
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
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        let count = axes_spec.len();
        let i64arr = self.i64().array_type(count as u32);
        let sizes_arr = self
            .builder
            .build_alloca(i64arr, "fdsizes")
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        for (i, (_, size_expr)) in axes_spec.iter().enumerate() {
            let v = self.expr(size_expr)?;
            let size = self.as_int(v)?;
            let idx = self.i64().const_int(i as u64, false);
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        i64arr,
                        sizes_arr,
                        &[self.i64().const_int(0, false), idx],
                        "fdsp",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, size)
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
        }

        // Data array (f64), row-major flat.
        let f64arr = self.context.f64_type().array_type(scalars.len() as u32);
        let data_arr = self
            .builder
            .build_alloca(f64arr, "fddata")
            .map_err(|e| CompileError(format!("builder error: {e}")))?;
        for (i, scalar) in scalars.iter().enumerate() {
            let v = self.expr(scalar)?;
            let f = match v {
                Val::Int(iv) => self
                    .builder
                    .build_signed_int_to_float(iv, self.context.f64_type(), "fdv")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?,
                Val::Float(fv) => fv,
                _ => return err("tensor data entries must be numbers"),
            };
            let idx = self.i64().const_int(i as u64, false);
            let ptr = unsafe {
                self.builder
                    .build_gep(
                        f64arr,
                        data_arr,
                        &[self.i64().const_int(0, false), idx],
                        "fddp",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?
            };
            self.builder
                .build_store(ptr, f)
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
            .map_err(|e| CompileError(format!("builder error: {e}")))?;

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
            "randn" => {
                let mut seed = self.i64().const_int(0, false);
                for arg in &args[1..] {
                    if arg.name.as_ref().map(|i| i.name.as_str()) == Some("seed") {
                        let v = self.expr(&arg.value)?;
                        seed = self.as_int(v)?;
                    }
                }
                self.emit_tensor_ctor("galva_rt_randn", entries, &[seed.into()])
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
                        .map_err(|e| CompileError(format!("builder error: {e}")))?,
                    Val::Float(f) => f,
                    _ => return err("`full`'s value must be a number"),
                };
                self.emit_tensor_ctor("galva_rt_full", entries, &[v.into()])
            }
            _ => unreachable!("filtered by the caller"),
        }
    }

    fn emit_print(
        &mut self,
        args: &[galva_syntax::ast::Arg],
    ) -> Result<IntValue<'ctx>, CompileError> {
        if args.len() != 1 {
            return err("`print` takes exactly one argument in the compiled subset");
        }
        let value = self.expr(&args[0].value)?;
        let printf = self
            .module
            .get_function("printf")
            .expect("declared in the runtime");
        if let Val::Tensor(p) = value {
            let function = self
                .module
                .get_function("galva_rt_print")
                .expect("declared in the runtime");
            self.builder
                .build_call(function, &[p.into()], "printt")
                .map_err(|e| CompileError(format!("builder error: {e}")))?;
            self.emit_drop(p)?;
            return Ok(self.i64().const_int(0, false));
        }
        match value {
            Val::Int(v) => {
                let format = self
                    .builder
                    .build_global_string_ptr("%lld\n", "fmt")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder
                    .build_call(
                        printf,
                        &[format.as_pointer_value().into(), v.into()],
                        "print",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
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
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
            }
            Val::Tensor(_) => unreachable!("tensors are handled before this match"),
            Val::Bool(v) => {
                let true_str = self
                    .builder
                    .build_global_string_ptr("true\n", "boolt")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                let false_str = self
                    .builder
                    .build_global_string_ptr("false\n", "boolf")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                let bit = self.bool_bit(v);
                let chosen = self
                    .builder
                    .build_select(
                        bit,
                        true_str.as_pointer_value(),
                        false_str.as_pointer_value(),
                        "boolstr",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                let format = self
                    .builder
                    .build_global_string_ptr("%s", "fmts")
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
                self.builder
                    .build_call(
                        printf,
                        &[format.as_pointer_value().into(), chosen.into()],
                        "printb",
                    )
                    .map_err(|e| CompileError(format!("builder error: {e}")))?;
            }
        }
        Ok(self.i64().const_int(0, false))
    }
}
