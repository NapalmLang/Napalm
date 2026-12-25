#![allow(dead_code)]

use crate::napalm_arena::ScratchVec as Vec;
use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet, ScratchSmallMap as SmallMap, ScratchSmallMap16 as SmallMap16};
use bumpalo::{Bump, collections::Vec as BumpVec};
use smallvec::SmallVec;

use crate::napalm_ir::{
    BlockId, CallConv, ClassSet, CmpKind, Constant, Edge, EffectBehavior, EffectKind, F64BinOp, F64UnaryOp,
    FieldSlot, FuncId, Function, FunctionKind, Inst, InstId, IntBinOp, IntUnaryOp, MemoizationKind,
    MethodKind, ModuleId, ModuleSlot, Node, Program, SiteId, StaticFieldSlot, StringId, Type, ValueDef,
    ValueId,
};
use crate::napalm_ir_escape::ScalarReplacement;
use crate::napalm_ir_optimizer::{
    repair_effect_chain, FunctionOptimization, Optimize, ProgramOptimization,
};

#[path = "napalm_ir/deforestation.rs"]
mod deforestation;
pub use deforestation::{Deforestation, DeforestationStats};
#[path = "napalm_ir/loop_fusion.rs"]
mod loop_fusion;
pub use loop_fusion::{LoopFusion, LoopFusionStats};
#[path = "napalm_ir/typed_object_specialization.rs"]
mod typed_object_specialization;
pub use typed_object_specialization::TypedObjectSpecialization;
#[path = "napalm_ir/shared_constant_literals.rs"]
mod shared_constant_literals;
pub use shared_constant_literals::SharedConstantLiterals;
#[path = "napalm_ir/static_type_specialization.rs"]
mod static_type_specialization;
pub use static_type_specialization::StaticTypeSpecialization;

#[path = "napalm_ir/aot.rs"]
pub mod aot;

/// Interpreter-oriented WIR optimization pipeline.
///
/// The default stage combines bounded scalar folding, local value numbering,
/// memory forwarding/DSE, guard cleanup, copy propagation, DCE and cheap CFG
/// cleanup. The implementation intentionally avoids dominator trees, PRE, LICM
/// and other analyses whose cold-start cost belongs in the later JIT tier.
pub fn optimization_passes() -> Optimize {
    // Keep the default pipeline as a single optimizer stage. In debug builds the
    // framework verifies after every stage, so bundling the cheap transforms also
    // avoids repeatedly paying verifier cost during development.
    Optimize::new()
        .with_function_pass(InterpreterOptimizationBundle::default())
        // Whole-program use of static types (class-hierarchy devirtualization,
        // typed call results, validation elimination). It must precede
        // memoization so the purity analysis sees the resolved call graph.
        .with_program_finalizer(StaticTypeSpecialization::default())
        .with_program_finalizer(AutoMemoization::default())
        .with_program_finalizer(SharedConstantLiterals::default())
}

/// Optimize independent WIR functions concurrently using one optimizer instance
/// per worker. `worker_count == 0` selects the host's available parallelism.
///
/// The default WIR pipeline is deliberately function-local, so workers never
/// share mutable optimizer state or mutate global `Program` metadata. This keeps
/// the hot optimizer data structures thread-local and preserves deterministic
/// function ordering in `Program::functions`.
pub fn optimize_program_parallel(program: &mut Program, worker_count: usize) {
    let _scratch = crate::napalm_arena::StageArena::enter("hir-optimization");
    let function_count = program.functions.len();
    let total_nodes = program
        .functions
        .iter()
        .map(|function| function.nodes.len())
        .sum::<usize>();
    if function_count <= 1 {
        optimization_passes().optimize_program(program);
        return;
    }

    let available = std::thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    // Auto mode avoids creating a thread per tiny function. Roughly one worker
    // per 1K HIR nodes gives EA/SROA enough work to amortize thread startup while
    // still exploiting a few very large functions. Explicit counts are honored.
    let workers = if worker_count == 0 {
        let work_limited = total_nodes.saturating_add(1023) / 1024;
        available.min(work_limited.max(1))
    } else {
        worker_count
    }
    .max(1)
    .min(function_count);

    if workers == 1 {
        optimization_passes().optimize_program(program);
        return;
    }

    // WIR function costs are uneven (EA/SROA can make one function much more
    // expensive than its neighbours), so use a tiny synchronized work queue
    // instead of fixed contiguous chunks. Each `&mut Function` is produced once
    // by `iter_mut`, preserving exclusive ownership without unsafe code.
    //
    // Keep the queue in its own lexical scope. The channel stores `&mut Function`
    // values, so its Receiver carries the exclusive borrow of `program.functions`
    // in its type until the Receiver is dropped. AutoMemoization needs `&mut Program`
    // afterwards; ending this scope before that pass makes the borrow end explicitly.
    {
        let (work_tx, work_rx) = std::sync::mpsc::channel::<&mut Function>();
        let work_rx = parking_lot::Mutex::new(work_rx);

        std::thread::scope(|scope| {
            for _ in 0..workers {
                let work_rx = &work_rx;
                scope.spawn(move || {
                    let mut optimizer = optimization_passes();
                    loop {
                        let function = {
                            let receiver = work_rx.lock();
                            receiver.recv()
                        };
                        let Ok(function) = function else {
                            break;
                        };
                        optimizer.optimize_function(function);
                    }
                });
            }

            for function in &mut program.functions {
                work_tx
                    .send(function)
                    .expect("all WIR optimizer workers stopped unexpectedly");
            }
            drop(work_tx);
        });
    }

    // Function-local optimization is parallel; the whole-program passes need the
    // finalized call graph and class hierarchy and run once after workers join.
    let _ = StaticTypeSpecialization.optimize_program(program);
    let mut memoization = AutoMemoization::default();
    let _ = memoization.optimize_program(program);
    // Literal sharing needs the direct call graph produced by memoization.
    let _ = SharedConstantLiterals.optimize_program(program);
}

/// Static auto-memoization for scalar-key pure functions.
///
/// The current TypeScript-like frontend lowers a source call through the ordinary
/// `Invoke("call")` protocol, including recursion through module bindings. This
/// pass therefore reconstructs immutable module-function bindings and a small
/// pure call graph instead of relying on `CallDirect` alone. Runtime caching is
/// conditional on scalar arguments, so `any` parameters remain safe. Allocating
/// functions additionally need the global literal-sharing analysis to prove
/// that every map they allocate has unobservable identity and mutation.
#[derive(Default)]
pub struct AutoMemoization;

#[derive(Clone, Debug, Default)]
struct MemoCandidate {
    locally_pure: bool,
    allocates: bool,
    callees: Vec<FuncId>,
}

impl ProgramOptimization for AutoMemoization {
    fn optimize_program(&mut self, program: &mut Program) -> bool {
        // Source functions are represented as immutable module-held closures and
        // ordinary calls arrive as Invoke("call"). Resolve those identities once
        // at whole-program time so recursive/hot calls can use the direct bytecode
        // ABI instead of Closure method dispatch on every edge.
        let direct_calls = rewrite_known_function_calls(program);
        analyze_auto_memoization(program, false) | direct_calls
    }
}

/// Build-pipeline auto-memoization. HIR rounds repeat until a fixed point, and
/// later rounds see a reshaped program (hoisted literals, inlined bodies) on
/// which the whole-program purity/identity proofs can lose precision. Memoization
/// has priority over those reshaping passes: a classification made in an
/// earlier round is never withdrawn, only new functions are added.
#[derive(Default)]
pub struct MonotoneAutoMemoization;

impl ProgramOptimization for MonotoneAutoMemoization {
    fn optimize_program(&mut self, program: &mut Program) -> bool {
        let direct_calls = rewrite_known_function_calls(program);
        analyze_auto_memoization(program, true) | direct_calls
    }
}

fn rewrite_known_function_calls(program: &mut Program) -> bool {
    let module_functions = discover_module_function_bindings(program);
    if module_functions.is_empty() {
        return false;
    }

    let mut changed = false;
    for function_index in 0..program.functions.len() {
        let (replacements, changed_blocks) = {
            let function = &program.functions[function_index];
            let mut replacements = Vec::<(InstId, Inst)>::new();
            let mut changed_blocks = Vec::<usize>::new();
            for (block_ix, block) in function.blocks.iter().enumerate() {
                let replacements_before = replacements.len();
                for &id in &block.insts {
                    let node = &function.nodes[id.0 as usize];
                    match &node.kind {
                        Inst::Invoke { receiver, method, args, .. } => {
                            let Some(signature) = program.method(*method) else { continue; };
                            if signature.kind != MethodKind::Method
                                || signature.arity as usize != args.len()
                                || program.string(signature.name) != Some("call")
                            {
                                continue;
                            }
                            let Some(callee) = resolve_direct_call_callee(
                                function,
                                *receiver,
                                &module_functions,
                                0,
                            ) else { continue; };
                            let Some(target) = program.function(callee) else { continue; };
                            if target.kind != FunctionKind::Closure
                                || target.is_async
                                || target.is_concurrent
                                || !target.captures.is_empty()
                                || target.signature.params.len() != args.len()
                            {
                                continue;
                            }
                            replacements.push((id, Inst::CallDirect {
                                conv: CallConv::Napalm,
                                callee,
                                args: args.clone(),
                            }));
                        }
                        Inst::TailInvoke { receiver, method, args, .. } => {
                            let Some(signature) = program.method(*method) else { continue; };
                            if signature.kind != MethodKind::Method
                                || signature.arity as usize != args.len()
                                || program.string(signature.name) != Some("call")
                            {
                                continue;
                            }
                            let Some(callee) = resolve_direct_call_callee(
                                function,
                                *receiver,
                                &module_functions,
                                0,
                            ) else { continue; };
                            let Some(target) = program.function(callee) else { continue; };
                            if target.kind != FunctionKind::Closure
                                || target.is_async
                                || target.is_concurrent
                                || !target.captures.is_empty()
                                || target.signature.params.len() != args.len()
                            {
                                continue;
                            }
                            replacements.push((id, Inst::TailCallDirect {
                                conv: CallConv::Napalm,
                                callee,
                                args: args.clone(),
                            }));
                        }
                        _ => {}
                    }
                }
                if replacements.len() != replacements_before {
                    changed_blocks.push(block_ix);
                }
            }
            (replacements, changed_blocks)
        };

        if replacements.is_empty() {
            continue;
        }
        let function = &mut program.functions[function_index];
        for (id, replacement) in replacements {
            function.nodes[id.0 as usize].kind = replacement;
        }
        for block_ix in changed_blocks {
            repair_effect_chain(function, block_ix);
        }
        changed = true;
    }
    changed
}

fn resolve_direct_call_callee(
    function: &Function,
    value: ValueId,
    module_functions: &HashMap<(ModuleId, ModuleSlot), FuncId>,
    depth: u8,
) -> Option<FuncId> {
    if depth >= 16 {
        return None;
    }
    let value_info = function.value(value)?;
    let ValueDef::InstResult(inst, 0) = value_info.def else {
        return None;
    };
    match &function.node(inst)?.kind {
        Inst::MakeClosure { function, .. } => Some(*function),
        Inst::Move(source) => {
            resolve_direct_call_callee(function, *source, module_functions, depth + 1)
        }
        Inst::LoadModuleVar { module, slot } => module_functions.get(&(*module, *slot)).copied(),
        _ => None,
    }
}

fn analyze_auto_memoization(program: &mut Program, monotone: bool) -> bool {
    let module_functions = discover_module_function_bindings(program);
    let shareable_maps = shared_constant_literals::memoizable_map_operations(program);
    let shared_literals = shared_constant_literals::shared_literal_slots(program);
    let mut summaries: HashMap<FuncId, MemoCandidate> = HashMap::default();

    for function in &program.functions {
        summaries.insert(
            function.id,
            analyze_memo_candidate(program, function, &module_functions, &shareable_maps, &shared_literals),
        );
        // Build rounds keep earlier classifications: every pass preserves
        // semantics, so a function proven pure stays pure even when a later,
        // reshaped program defeats the (imprecise) analysis. Seeding it as a
        // pure leaf also lets its callers keep or gain memoization.
        if monotone && function.memoization.enabled() && !function.memoization.is_reactive() {
            summaries.insert(function.id, MemoCandidate {
                locally_pure: true,
                allocates: function.memoization.allows_heap_results(),
                callees: Vec::new(),
            });
        }
    }

    // Purity is a closed property over the statically known call graph. Start
    // from locally valid functions and remove anything that calls an invalid or
    // unknown target. Self/mutual recursion naturally survives this fixed point.
    let mut pure: HashSet<FuncId> = summaries
        .iter()
        .filter_map(|(&id, summary)| summary.locally_pure.then_some(id))
        .collect();
    loop {
        let mut removed = Vec::new();
        for &id in &pure {
            let Some(summary) = summaries.get(&id) else { continue; };
            if summary.callees.iter().any(|callee| !pure.contains(callee)) {
                removed.push(id);
            }
        }
        if removed.is_empty() { break; }
        for id in removed { pure.remove(&id); }
    }

    let mut changed = false;
    let recursive = recursive_memo_functions(&pure, &summaries);
    let mut allocating: HashSet<FuncId> = pure.iter().copied()
        .filter(|id| summaries[id].allocates).collect();
    loop {
        let additional: Vec<_> = pure.iter().copied().filter(|id| {
            !allocating.contains(id)
                && summaries[id].callees.iter().any(|callee| allocating.contains(callee))
        }).collect();
        if additional.is_empty() { break; }
        allocating.extend(additional);
    }
    for function in &mut program.functions {
        // `computed` getters are classified by the lowerer, not by purity.
        if function.memoization.is_reactive() {
            continue;
        }
        // Monotone (build) mode: an earlier round's classification stands.
        if monotone && function.memoization.enabled() {
            continue;
        }
        // A constructor initializes a fresh `this` on every call: caching it
        // would hand out a shared instance. Constructors are never memoized
        // (NewClassInstance also relies on this and pushes the frame directly).
        let next = if function.kind == crate::napalm_ir::FunctionKind::Constructor {
            MemoizationKind::None
        } else if pure.contains(&function.id) {
            match (recursive.contains(&function.id), allocating.contains(&function.id)) {
                (true, true) => MemoizationKind::RecursiveShared,
                // Allocating purity is useful for proving recursive producers,
                // but is not by itself a reason to cache a function. In
                // particular, keep ordinary factories and their callers eligible
                // for native compilation/inlining instead of installing a cache.
                (false, true) => MemoizationKind::None,
                (true, false) => MemoizationKind::Recursive,
                (false, false) => MemoizationKind::Pure,
            }
        } else {
            MemoizationKind::None
        };
        if function.memoization != next {
            function.memoization = next;
            changed = true;
        }
    }
    changed
}

fn discover_module_function_bindings(program: &Program) -> HashMap<(ModuleId, ModuleSlot), FuncId> {
    let mut found: HashMap<(ModuleId, ModuleSlot), FuncId> = HashMap::default();
    let mut ambiguous: HashSet<(ModuleId, ModuleSlot)> = HashSet::default();

    // A module binding is usable as a static function identity only when every
    // write is part of module initialization and stores the same closure target.
    // A later assignment from any ordinary function makes the binding mutable,
    // even if the module body itself looked like a simple declaration.
    for function in &program.functions {
        for block in &function.blocks {
            for &id in &block.insts {
                let node = &function.nodes[id.0 as usize];
                let Inst::StoreModuleVar { module, slot, value } = &node.kind else { continue; };
                let key = (*module, *slot);
                if function.kind != FunctionKind::ModuleBody {
                    ambiguous.insert(key);
                    continue;
                }
                let Some(target) = resolve_local_closure(function, *value, 0) else {
                    ambiguous.insert(key);
                    continue;
                };
                match found.get(&key).copied() {
                    None => { found.insert(key, target); }
                    Some(previous) if previous == target => {}
                    Some(_) => { ambiguous.insert(key); }
                }
            }
        }
    }
    for key in ambiguous { found.remove(&key); }
    found
}

fn resolve_local_closure(function: &Function, value: ValueId, depth: u8) -> Option<FuncId> {
    if depth >= 16 { return None; }
    let value = function.value(value)?;
    if let Type::Closure(Some(target)) = &value.ty {
        return Some(*target);
    }
    let ValueDef::InstResult(inst, 0) = value.def else { return None; };
    match &function.node(inst)?.kind {
        Inst::MakeClosure { function, .. } => Some(*function),
        Inst::Move(source) => resolve_local_closure(function, *source, depth + 1),
        _ => None,
    }
}

fn resolve_known_callee(
    function: &Function,
    value: ValueId,
    module_functions: &HashMap<(ModuleId, ModuleSlot), FuncId>,
    depth: u8,
) -> Option<FuncId> {
    if depth >= 16 { return None; }
    let value_info = function.value(value)?;
    if let Type::Closure(Some(target)) = &value_info.ty {
        return Some(*target);
    }
    let ValueDef::InstResult(inst, 0) = value_info.def else { return None; };
    match &function.node(inst)?.kind {
        Inst::MakeClosure { function, .. } => Some(*function),
        Inst::Move(source) => resolve_known_callee(function, *source, module_functions, depth + 1),
        Inst::LoadModuleVar { module, slot } => module_functions.get(&(*module, *slot)).copied(),
        _ => None,
    }
}

fn analyze_memo_candidate(
    program: &Program,
    function: &Function,
    module_functions: &HashMap<(ModuleId, ModuleSlot), FuncId>,
    shareable_maps: &HashSet<(FuncId, InstId)>,
    shared_literals: &HashSet<(ModuleId, ModuleSlot)>,
) -> MemoCandidate {
    // Receiver-bearing methods and closures with captures have hidden inputs that
    // are not represented by the explicit scalar memo key. Async/concurrent code
    // also has scheduling semantics that must never be elided by a cache hit.
    if function.kind != FunctionKind::Closure
        || function.is_async
        || function.is_concurrent
        || !function.captures.is_empty()
        || !(1..=4).contains(&function.signature.params.len())
    {
        return MemoCandidate::default();
    }

    let mut callees = Vec::new();
    let mut allocates = false;
    for block in &function.blocks {
        for &id in &block.insts {
            let inst = &function.nodes[id.0 as usize].kind;
            match inst {
                Inst::AllocMap | Inst::MapSet { .. }
                    if shareable_maps.contains(&(function.id, id)) =>
                {
                    allocates |= matches!(inst, Inst::AllocMap);
                }
                Inst::Jump { .. }
                | Inst::Branch { .. }
                | Inst::Switch { .. }
                | Inst::Return(_)
                | Inst::Unreachable
                | Inst::Safepoint
                | Inst::OSRPoint
                | Inst::Const(_)
                | Inst::Move(_)
                | Inst::GuardType { .. }
                | Inst::GuardClass { .. }
                | Inst::GuardBounds { .. }
                | Inst::GuardNotNull { .. }
                | Inst::GuardInt32 { .. }
                | Inst::GuardF64 { .. }
                | Inst::Bailout { .. }
                | Inst::IntUnary { .. }
                | Inst::IntBin { .. }
                | Inst::F64Unary { .. }
                | Inst::F64Bin { .. }
                | Inst::CmpInt { .. }
                | Inst::CmpF64 { .. }
                | Inst::RefEq { .. }
                | Inst::NumToInt32 { .. }
                | Inst::NumToF64 { .. }
                | Inst::Int32ToNum { .. }
                | Inst::F64ToNum { .. } => {}

                // A hoisted shared literal stands for the shareable allocation it
                // replaced (repeated build rounds see it after hoisting).
                Inst::LoadModuleVar { module, slot } if shared_literals.contains(&(*module, *slot)) => {
                    allocates = true;
                }
                Inst::LoadModuleVar { module, slot } => {
                    if !module_functions.contains_key(&(*module, *slot)) {
                        return MemoCandidate::default();
                    }
                }

                Inst::CallDirect { callee, .. } | Inst::TailCallDirect { callee, .. } => {
                    callees.push(*callee);
                }
                Inst::CallClosure { closure, .. } | Inst::TailCallClosure { closure, .. } => {
                    let Some(callee) = resolve_known_callee(function, *closure, module_functions, 0) else {
                        return MemoCandidate::default();
                    };
                    callees.push(callee);
                }
                Inst::Invoke { receiver, method, .. } | Inst::TailInvoke { receiver, method, .. } => {
                    let Some(signature) = program.method(*method) else {
                        return MemoCandidate::default();
                    };
                    let Some(name) = program.string(signature.name) else {
                        return MemoCandidate::default();
                    };
                    if signature.kind == MethodKind::Method && name == "call" {
                        let Some(callee) = resolve_known_callee(function, *receiver, module_functions, 0) else {
                            return MemoCandidate::default();
                        };
                        callees.push(callee);
                    } else if !is_scalar_pure_method(name, signature.kind, signature.arity) {
                        return MemoCandidate::default();
                    }
                }

                // Every remaining operation touches mutable/external state, allocates
                // observable identity, invokes unknown code, or participates in an
                // async/fiber boundary. Be conservative: a false negative only loses
                // an optimization, while a false positive changes program semantics.
                _ => return MemoCandidate::default(),
            }
        }
    }

    callees.sort_unstable_by_key(|id| id.0);
    callees.dedup();
    MemoCandidate { locally_pure: true, allocates, callees }
}

fn is_scalar_pure_method(name: &str, kind: MethodKind, arity: u8) -> bool {
    match (kind, name, arity) {
        (MethodKind::Method, "-" | "!" | "~", 0) => true,
        (MethodKind::Method,
            "**" | "*" | "/" | "%" | "+" | "-" | "<<" | ">>" | "&" | "^" | "|"
                | "<" | "<=" | ">" | ">=" | "is" | "==" | "!=",
            1,
        ) => true,
        // Stock Number scalar getters are deterministic and allocate no managed
        // result. Method-epoch invalidation still protects user rebinding.
        (MethodKind::Getter,
            "abs" | "floor" | "ceil" | "round" | "sqrt" | "sin" | "cos"
                | "tan" | "log" | "exp" | "isInteger" | "isNan" | "isInfinity",
            0,
        ) => true,
        _ => false,
    }
}

fn recursive_memo_functions(
    pure: &HashSet<FuncId>,
    summaries: &HashMap<FuncId, MemoCandidate>,
) -> HashSet<FuncId> {
    fn reaches_start(
        start: FuncId,
        current: FuncId,
        pure: &HashSet<FuncId>,
        summaries: &HashMap<FuncId, MemoCandidate>,
        seen: &mut HashSet<FuncId>,
    ) -> bool {
        if !seen.insert(current) { return false; }
        let Some(summary) = summaries.get(&current) else { return false; };
        for &callee in &summary.callees {
            if !pure.contains(&callee) { continue; }
            if callee == start { return true; }
            if reaches_start(start, callee, pure, summaries, seen) { return true; }
        }
        false
    }

    let mut recursive = HashSet::default();
    for &id in pure {
        let mut seen = HashSet::default();
        if reaches_start(id, id, pure, summaries, &mut seen) {
            recursive.insert(id);
        }
    }
    recursive
}

/// Cold-start-conscious optimizer bundle for interpreter-visible WIR.
///
/// The expensive optimizations deliberately live elsewhere (JIT/trace IR). This
/// bundle sticks to bounded local analyses and linear whole-function cleanups.
#[derive(Default)]
pub struct InterpreterOptimizationBundle;


impl FunctionOptimization for InterpreterOptimizationBundle {
    /// This deliberately uses the most aggressive behavior:
    /// - an initial local fixed-point to expose cheap opportunities early;
    /// - CFG cleanup before escape analysis;
    /// - SROA/PEA followed by scalar cleanup;
    /// - up to four global fixed-point rounds including dominator CSE;
    /// - extra cleanup whenever any optimization changes the function.
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        // The bundle's scratch data dies with this call. Program finalizers
        // re-run it on many functions inside the program's arena, which would
        // otherwise keep every one of those runs until the whole program is done.
        let _scratch = crate::napalm_arena::StageArena::enter("hir-optimization");
        let mut changed_any = false;

        let mut cse = DominatorCSE::default();
        let mut typed_objects = TypedObjectSpecialization::default();
        let mut proven_types = ProvenTypeBoundaryElimination::default();
        let mut contract_checks = DominatingContractElimination::default();
        let mut simplify = FastLocalSimplify::default();
        let mut copies = CopyPropagation::default();
        let mut dce = DeadCodeElimination::default();
        let mut cfg = ControlFlowCleanup::default();
        let mut sroa = ScalarReplacement::default();
        let mut deforestation = Deforestation::default();
        let mut loop_fusion = LoopFusion::default();

        // ---------------------------------------------------------------------
        // Phase 1: cheap local fixed point.
        //
        // Keep the original interpreter-oriented warm-up because folding and copy
        // propagation make later global CSE and SROA substantially more effective.
        // ---------------------------------------------------------------------
        for _ in 0..2 {
            let simplified = simplify.optimize_function(function);
            let propagated = copies.optimize_function(function);

            let changed = simplified | propagated;
            changed_any |= changed;

            if !changed {
                break;
            }
        }

        // Recover exact structural/class facts across the SSA merges produced by
        // the frontend before guard cleanup and escape analysis consume them.
        changed_any |= typed_objects.optimize_function(function);
        changed_any |= proven_types.optimize_function(function);
        changed_any |= contract_checks.optimize_function(function);

        // Remove dead values before touching the CFG.
        changed_any |= dce.optimize_function(function);

        // Simplify/thread the CFG before escape analysis and dominator-based work.
        let cfg_changed = cfg.optimize_function(function);
        changed_any |= cfg_changed;

        if cfg_changed {
            let propagated = copies.optimize_function(function);
            changed_any |= propagated;

            if propagated {
                changed_any |= simplify.optimize_function(function);
                changed_any |= dce.optimize_function(function);
            }
        }

        // Fuse canonical, effect-free counted reductions and remove single-use
        // List staging buffers before escape analysis materializes any of them.
        // Both passes are deliberately conservative about exceptions and aliasing.
        changed_any |= loop_fusion.optimize_function(function);
        changed_any |= deforestation.optimize_function(function);

        // ---------------------------------------------------------------------
        // Phase 2: first PEA/SROA pass.
        //
        // Running this before the global fixed point exposes virtual-object fields
        // as ordinary SSA values, which can then participate in CSE/folding/etc.
        // ---------------------------------------------------------------------
        if sroa.optimize_function(function) {
            changed_any = true;

            // Scalar replacement commonly leaves moves, constants and dead nodes
            // behind, so clean them immediately.
            simplify.optimize_function(function);
            copies.optimize_function(function);
            typed_objects.optimize_function(function);
            dce.optimize_function(function);
        }

        // ---------------------------------------------------------------------
        // Phase 3: aggressive whole-function fixed point.
        //
        // Four rounds preserve the more aggressive policy from
        // AggressiveOptimizationBundle while bounding compile time.
        // ---------------------------------------------------------------------
        for _ in 0..4 {
            let mut round = false;

            // Global pure-expression elimination first. This can expose constants
            // and simpler operands to all subsequent local passes.
            round |= cse.optimize_function(function);

            // Canonicalize SSA identities before semantic type propagation.
            round |= copies.optimize_function(function);

            // Moves, guards and loop block parameters may now expose exact closed
            // object/class facts which make the following guard sweep much cheaper.
            round |= typed_objects.optimize_function(function);
            round |= proven_types.optimize_function(function);
            round |= contract_checks.optimize_function(function);

            // Constant folding, peepholes, local CSE, guard simplification, memory
            // forwarding and the other bounded transformations contained here.
            round |= simplify.optimize_function(function);

            // Remove newly dead instructions before CFG transformations.
            round |= dce.optimize_function(function);

            // Thread/simplify CFG after data-flow simplification.
            round |= cfg.optimize_function(function);

            // Local simplifications may expose a new append/spread staging buffer
            // or a new pair of adjacent canonical induction loops.
            round |= loop_fusion.optimize_function(function);
            round |= deforestation.optimize_function(function);

            // Re-run PEA/SROA because all previous passes may have converted an
            // escaping allocation into a non-escaping or partially escaping one.
            round |= sroa.optimize_function(function);

            if round {
                // SROA and CFG cleanup frequently expose another short scalar chain.
                // Do a cleanup here rather than waiting for the next global round.
                let propagated = copies.optimize_function(function);
                let specialized = typed_objects.optimize_function(function);
                let simplified = simplify.optimize_function(function);
                let eliminated = dce.optimize_function(function);

                round |= propagated | specialized | simplified | eliminated;
            }

            changed_any |= round;

            if !round {
                break;
            }
        }

        // ---------------------------------------------------------------------
        // Phase 4: final canonical cleanup.
        //
        // We intentionally do not run another SROA here: if SROA could make another
        // change, the fixed-point loop above would not have terminated.
        // ---------------------------------------------------------------------
        let final_copies = copies.optimize_function(function);
        let final_typed = typed_objects.optimize_function(function);
        let final_boundaries = proven_types.optimize_function(function);
        let final_contracts = contract_checks.optimize_function(function);
        let final_simplify = simplify.optimize_function(function);

        let mut final_changed = final_copies | final_typed | final_boundaries | final_contracts | final_simplify;

        if final_changed {
            final_changed |= dce.optimize_function(function);
        }

        changed_any |= final_changed;

        changed_any
    }
}

// ---------------------------------------------------------------------------
// Sound typed-boundary elimination
// ---------------------------------------------------------------------------
//
// The source-level type carried by an SSA Value is not, on its own, evidence
// that a runtime contract has been installed. In particular, a typed function
// parameter can still be entered from dynamic code, and a typed collection may
// have mutable heap-side contracts. Only operations with checked semantics can
// establish the facts used by these passes.

/// Can an already established contract safely discharge a new boundary?
///
/// Persistent contracts are intentionally invariant here. `List<Number>` does
/// not allow us to skip installing `List<any>`, or the other way around, merely
/// because `Type::accepts` happens to accept the element types. Structural
/// objects may also be class instances, so their static HIR type cannot be used
/// to prove an unrelated heap kind.
fn boundary_contract_implies(required: &Type, established: &Type) -> bool {
    // Binding a union of heap contracts can choose and install a particular
    // member. A later binding might need to install a different member, so an
    // earlier successful union bind is not an idempotence certificate.
    if matches!(required, Type::Union(alternatives)
        if !alternatives.iter().all(boundary_is_plain_scalar))
    {
        return false;
    }
    if required == established {
        return true;
    }

    match (required, established) {
        // List(None) is only the shallow list-kind check. List(Some(Top))
        // represents an explicit any[] contract: it must not be confused with
        // List(None), nor discharged by List(Some(Num)).
        (Type::List(None), Type::List(Some(_))) => true,
        (Type::Set(None), Type::Set(Some(_))) => true,
        (Type::Closure(None), Type::Closure(Some(_))) => true,
        (Type::Foreign(None), Type::Foreign(Some(_))) => true,
        (Type::Instance(classes), Type::GenericInstance { class, .. }) => {
            classes.is_unknown() || classes.contains(*class)
        }
        (Type::Instance(expected), Type::Instance(actual))
        | (Type::Class(expected), Type::Class(actual)) => {
            expected.is_unknown()
                || (!actual.is_unknown()
                    && actual.as_slice().iter().all(|class| expected.contains(*class)))
        }
        (Type::Builtin(required, None), Type::Builtin(established, Some(_))) => {
            required == established
        }
        // Every alternative is known to satisfy the non-persistent union.
        // Unions containing a heap contract are excluded: binding them may
        // perform an additional persistent installation.
        (Type::Union(required), established)
            if required.iter().all(boundary_is_plain_scalar) => {
                match established {
                    Type::Union(alternatives) => alternatives.iter().all(|actual| {
                        required.iter().any(|ty| boundary_contract_implies(ty, actual))
                    }),
                    _ => required.iter().any(|ty| boundary_contract_implies(ty, established)),
                }
            }
        _ => false,
    }
}

fn boundary_is_plain_scalar(ty: &Type) -> bool {
    matches!(ty, Type::Null | Type::Bool | Type::Num | Type::String)
}

fn boundary_constant_proves(required: &Type, constant: &Constant) -> bool {
    let actual = match constant {
        Constant::Null => Type::Null,
        Constant::Bool(_) => Type::Bool,
        Constant::Num(_) => Type::Num,
        // Int32 constants occupy raw internal registers, not tagged Number slots.
        Constant::Int32(_) => return false,
        Constant::String(_) => Type::String,
    };
    boundary_contract_implies(required, &actual)
}

/// Normal-edge successors of every block, deduplicated. Exception edges are
/// implicit and deliberately absent.
fn boundary_successors(function: &Function) -> Vec<Vec<usize>> {
    let n = function.blocks.len();
    let mut succs = crate::scratch_vec![Vec::new(); n];
    for (block_ix, block) in function.blocks.iter().enumerate() {
        let Some(last) = block.insts.last() else { continue; };
        let Some(node) = function.node(*last) else { continue; };
        for edge in node.kind.edges() {
            let target = edge.target.0 as usize;
            if target < n && !succs[block_ix].contains(&target) {
                succs[block_ix].push(target);
            }
        }
    }
    succs
}

/// Reverse post-order over normal edges from the entry block, followed by
/// every block not reached that way (handlers, unreachable blocks). The order
/// only affects how fast a dataflow converges, never its result.
fn boundary_block_order(function: &Function, succs: &[Vec<usize>]) -> Vec<usize> {
    let n = function.blocks.len();
    let mut visited = crate::scratch_vec![false; n];
    let mut postorder = Vec::with_capacity(n);
    let entry = function.entry.0 as usize;
    if entry < n {
        // Iterative DFS: (block, index of the next successor to visit).
        let mut stack = crate::scratch_vec![(entry, 0usize)];
        visited[entry] = true;
        while let Some(top) = stack.last_mut() {
            let block = top.0;
            if let Some(&next) = succs[block].get(top.1) {
                top.1 += 1;
                if !visited[next] {
                    visited[next] = true;
                    stack.push((next, 0));
                }
            } else {
                postorder.push(block);
                stack.pop();
            }
        }
    }
    postorder.reverse();
    postorder.extend((0..n).filter(|&block| !visited[block]));
    postorder
}

/// Collect only normal SSA predecessor arguments. Exception handlers have an
/// implicit error edge and are never allowed to inherit ordinary-path facts.
///
/// Edges leaving an unreachable block never execute, so their arguments are
/// ignored: they must not weaken the facts of a reachable parameter. This
/// relies on `compute_reachable` being conservative (every block that can run,
/// including handler-reachable ones, is marked reachable).
fn boundary_phi_inputs(function: &Function, reachable: &[bool]) -> Vec<Vec<ValueId>> {
    let mut inputs = crate::scratch_vec![Vec::new(); function.values.len()];
    for (block_ix, block) in function.blocks.iter().enumerate() {
        if !reachable.get(block_ix).copied().unwrap_or(false) { continue; }
        let Some(last) = block.insts.last() else { continue; };
        let Some(node) = function.node(*last) else { continue; };
        for edge in node.kind.edges() {
            let Some(target) = function.block(edge.target) else { continue; };
            for (parameter, source) in target.params.iter().zip(&edge.args) {
                inputs[parameter.0 as usize].push(*source);
            }
        }
    }
    inputs
}

/// A cheap greatest fixed-point analysis of guaranteed SSA contracts.
///
/// Only successful BindInterface results, tagged literals, and a handful
/// of intrinsically typed operations provide seed facts. Moves and block
/// parameters merely forward facts. Starting these forwarding nodes at true
/// and propagating false backwards through their users handles loop-carried
/// block parameters without the false negatives of an optimistic `false` seed.
/// An unvalidated entry parameter is always false even if its HIR Type is exact.
///
/// Every seed must produce a value in the same (tagged) representation as the
/// BindInterface result it may replace, because elimination rewrites the bind
/// into a plain `Move`. Raw Int32/F64 registers are never seeds. In the current
/// bytecode VM, CmpInt, CmpF64 and RefEq produce tagged Bool values.
fn boundary_proven_values(
    function: &Function,
    required: &Type,
    phi_inputs: &[Vec<ValueId>],
    live: &[bool],
    handler_blocks: &[bool],
    reachable: &[bool],
) -> Vec<bool> {
    use crate::napalm_arena::ScratchDeque as VecDeque;

    let n = function.values.len();
    let mut proven = crate::scratch_vec![false; n];
    let mut dependents: Vec<Vec<usize>> = crate::scratch_vec![Vec::new(); n];
    let mut forwarded: Vec<Vec<usize>> = crate::scratch_vec![Vec::new(); n];

    for (index, value) in function.values.iter().enumerate() {
        let mut known = false;
        let mut dependencies = Vec::new();
        match value.def {
            ValueDef::BlockParam(block, _) => {
                let block_ix = block.0 as usize;
                if block != function.entry
                    && reachable.get(block_ix) == Some(&true)
                    && !handler_blocks.get(block_ix).copied().unwrap_or(true)
                    && !phi_inputs[index].is_empty()
                {
                    dependencies.extend(phi_inputs[index].iter().map(|id| id.0 as usize));
                }
            }
            ValueDef::CaptureParam(_) => {}
            ValueDef::InstResult(inst, _) if live.get(inst.0 as usize) == Some(&true) => {
                match &function.nodes[inst.0 as usize].kind {
                    Inst::BindInterface { value, expected, .. } => {
                        known = boundary_contract_implies(required, expected);
                        if !known { dependencies.push(value.0 as usize); }
                    }
                    // A speculative guard can be deleted by a different pass;
                    // it must not be treated as a durable source-level proof.
                    Inst::Move(source)
                    | Inst::GuardType { value: source, .. }
                    | Inst::GuardClass { value: source, .. }
                    | Inst::GuardNotNull { value: source, .. } => {
                        dependencies.push(source.0 as usize);
                    }
                    Inst::Const(constant) => {
                        known = boundary_constant_proves(required, constant);
                    }
                    // All three comparison opcodes store Value::from_bool(...)
                    // and therefore yield a tagged Bool (not a raw bit).
                    Inst::CmpInt { .. } | Inst::CmpF64 { .. } | Inst::RefEq { .. }
                        if required == &Type::Bool => {
                        known = true;
                    }
                    Inst::Int32ToNum { .. } | Inst::F64ToNum { .. }
                        if required == &Type::Num => {
                        known = true;
                    }
                    Inst::AllocList { .. } if required == &Type::List(None) => {
                        known = true;
                    }
                    Inst::AllocMap if required == &Type::Map => {
                        known = true;
                    }
                    _ => {}
                }
            }
            ValueDef::InstResult(_, _) => {}
        }

        if known {
            proven[index] = true;
        } else if !dependencies.is_empty() {
            // Keep ALL dependencies: a phi is known only if every incoming
            // value is known, including backedges and switch alternatives.
            proven[index] = true;
            forwarded[index] = dependencies;
        }
    }

    for (index, dependencies) in forwarded.iter().enumerate() {
        for &source in dependencies {
            if let Some(users) = dependents.get_mut(source) {
                users.push(index);
            } else {
                // The HIR verifier will reject this reference. Never use an
                // invalid dependency as a proof in the meantime.
                proven[index] = false;
            }
        }
    }

    let mut queue: VecDeque<usize> = proven.iter().enumerate()
        .filter_map(|(index, known)| (!known).then_some(index))
        .collect();
    while let Some(value) = queue.pop_front() {
        for &user in &dependents[value] {
            if proven[user] {
                proven[user] = false;
                queue.push_back(user);
            }
        }
    }
    proven
}

fn boundary_live_nodes(function: &Function) -> Vec<bool> {
    let mut live = crate::scratch_vec![false; function.nodes.len()];
    for block in &function.blocks {
        for &id in &block.insts {
            live[id.0 as usize] = true;
        }
    }
    live
}

fn boundary_handlers(function: &Function) -> Vec<bool> {
    let mut handlers = crate::scratch_vec![false; function.blocks.len()];
    for region in &function.exception_regions {
        if let Some(handler) = handlers.get_mut(region.handler.0 as usize) {
            *handler = true;
        }
    }
    handlers
}

/// Eliminate a boundary only when the *SSA producer* has already established its
/// contract on every path. Never infer proof merely from Value.ty: types on
/// dynamic function entry parameters and optimistically specialized calls are
/// not runtime validation certificates.
#[derive(Default)]
pub struct ProvenTypeBoundaryElimination;

impl FunctionOptimization for ProvenTypeBoundaryElimination {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let mut expected_types = Vec::<Type>::new();
        for block in &function.blocks {
            for &id in &block.insts {
                if let Inst::BindInterface { expected, .. } = &function.nodes[id.0 as usize].kind {
                    if !expected_types.contains(expected) {
                        expected_types.push(expected.clone());
                    }
                }
            }
        }
        if expected_types.is_empty() { return false; }

        let live = boundary_live_nodes(function);
        let reachable = compute_reachable(function);
        let phi_inputs = boundary_phi_inputs(function, &reachable);
        let handlers = boundary_handlers(function);
        let mut changed_blocks = crate::scratch_vec![false; function.blocks.len()];
        let mut changed = false;

        for expected in &expected_types {
            let proven = boundary_proven_values(function, expected, &phi_inputs, &live, &handlers, &reachable);
            for (block_ix, block) in function.blocks.iter().enumerate() {
                for &id in &block.insts {
                    if let Inst::BindInterface { value, expected: current, .. } =
                        &function.nodes[id.0 as usize].kind
                    {
                        if current == expected && proven.get(value.0 as usize) == Some(&true) {
                            let source = *value;
                            function.nodes[id.0 as usize].kind = Inst::Move(source);
                            changed_blocks[block_ix] = true;
                            changed = true;
                        }
                    }
                }
            }
        }
        if changed {
            for (block_ix, changed) in changed_blocks.into_iter().enumerate() {
                if changed { repair_effect_chain(function, block_ix); }
            }
        }
        changed
    }
}

/// A must-analysis over normal CFG paths for successful contract installations.
///
/// Revalidating exactly the same SSA object (possibly through identity-preserving
/// moves or checks) cannot add a new contract. Facts meet by intersection at
/// merges, are loop-stable, and are killed at exception handler entries. The
/// runtime protects all subsequent heap writes, so facts survive ordinary calls
/// and safepoints: they describe the permanent *contract*, not a mutable field.
///
/// Only executable edges take part in the meet: unreachable predecessors are
/// dropped so they cannot shrink the intersection. Bitsets are stored flat
/// (`block * words + word`) and all buffers are reused across contracts and
/// iterations; blocks are visited in reverse post-order so forward facts
/// usually converge in one or two sweeps.
#[derive(Default)]
pub struct DominatingContractElimination;

impl FunctionOptimization for DominatingContractElimination {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let n = function.blocks.len();
        if n == 0 { return false; }

        let mut contracts = Vec::<Type>::new();
        for block in &function.blocks {
            for &id in &block.insts {
                if let Inst::BindInterface { expected, .. } = &function.nodes[id.0 as usize].kind {
                    if !contracts.contains(expected) { contracts.push(expected.clone()); }
                }
            }
        }
        if contracts.is_empty() { return false; }

        let handlers = boundary_handlers(function);
        let reachable = compute_reachable(function);
        let is_reachable = |block: usize| reachable.get(block).copied().unwrap_or(false);
        let succs = boundary_successors(function);
        let mut preds = crate::scratch_vec![Vec::<usize>::new(); n];
        for (block_ix, targets) in succs.iter().enumerate() {
            if !is_reachable(block_ix) { continue; }
            for &target in targets { preds[target].push(block_ix); }
        }
        let order = boundary_block_order(function, &succs);
        let entry = function.entry.0 as usize;
        let is_root: Vec<bool> = (0..n)
            .map(|block| {
                block == entry || !is_reachable(block) || handlers[block] || preds[block].is_empty()
            })
            .collect();

        let mut changed = false;
        let mut changed_blocks = crate::scratch_vec![false; n];
        // Flat bitsets and scratch space, reused for every contract.
        let mut generated = Vec::<u64>::new();
        let mut inputs = Vec::<u64>::new();
        let mut outputs = Vec::<u64>::new();
        let mut scratch = Vec::<u64>::new();

        for expected in &contracts {
            // Index only the original SSA aliases actually checked for this
            // type. This avoids a block-by-all-SSA-value bitset on big functions.
            let mut roots = HashMap::<ValueId, usize>::default();
            for block in &function.blocks {
                for &id in &block.insts {
                    if let Inst::BindInterface { value, expected: current, .. } =
                        &function.nodes[id.0 as usize].kind
                    {
                        if current == expected {
                            let root = object_alias_root(function, *value);
                            let next = roots.len();
                            roots.entry(root).or_insert(next);
                        }
                    }
                }
            }
            if roots.is_empty() { continue; }
            let Some(words) = roots.len().checked_add(63).map(|count| count / 64) else {
                continue;
            };
            let Some(total_words) = n.checked_mul(words) else {
                continue;
            };
            let span = |block: usize| block * words..(block + 1) * words;

            generated.clear();
            generated.resize(total_words, 0);
            for (block_ix, block) in function.blocks.iter().enumerate() {
                for &id in &block.insts {
                    if let Inst::BindInterface { value, expected: installed, .. } =
                        &function.nodes[id.0 as usize].kind
                    {
                        if boundary_contract_implies(expected, installed) {
                            let root = object_alias_root(function, *value);
                            if let Some(&bit) = roots.get(&root) {
                                generated[block_ix * words + bit / 64] |= 1u64 << (bit % 64);
                            }
                        }
                    }
                }
            }

            // Greatest fixed point is needed for backedges. A check inside one
            // loop iteration cannot justify its own first iteration unless a
            // predecessor path already established the same contract.
            inputs.clear();
            inputs.resize(total_words, u64::MAX);
            outputs.clear();
            outputs.resize(total_words, u64::MAX);
            for block in 0..n {
                if is_root[block] {
                    inputs[span(block)].fill(0);
                    outputs[span(block)].copy_from_slice(&generated[span(block)]);
                }
            }

            scratch.clear();
            scratch.resize(words, 0);
            let mut changed_dataflow = true;
            while changed_dataflow {
                changed_dataflow = false;
                for &block in &order {
                    // Roots have fixed facts: IN = ∅, OUT = GEN.
                    if is_root[block] { continue; }

                    // IN = ∩ OUT(executable predecessors)
                    scratch.fill(u64::MAX);
                    for &pred in &preds[block] {
                        for (word, previous) in scratch.iter_mut().zip(&outputs[span(pred)]) {
                            *word &= *previous;
                        }
                    }
                    if inputs[span(block)] != scratch[..] {
                        inputs[span(block)].copy_from_slice(&scratch);
                    }

                    // OUT = IN ∪ GEN
                    for (word, added) in scratch.iter_mut().zip(&generated[span(block)]) {
                        *word |= *added;
                    }
                    if outputs[span(block)] != scratch[..] {
                        outputs[span(block)].copy_from_slice(&scratch);
                        changed_dataflow = true;
                    }
                }
            }

            // Instructions are considered in source order. The first successful
            // check makes the contract a fact for following instructions; only
            // repetitions are rewritten. Never remove the establishing check.
            for (block_ix, block) in function.blocks.iter().enumerate() {
                scratch.copy_from_slice(&inputs[span(block_ix)]);
                for &id in &block.insts {
                    // Only an idempotent bind (one that `implies` the contract,
                    // which excludes unions with heap members) establishes the
                    // fact or can be removed; matching `GEN` above.
                    let candidate = match &function.nodes[id.0 as usize].kind {
                        Inst::BindInterface { value, expected: current, .. }
                            if boundary_contract_implies(expected, current) =>
                            Some((*value, current == expected)),
                        _ => None,
                    };
                    let Some((source, is_target_bind)) = candidate else { continue; };
                    let root = object_alias_root(function, source);
                    let Some(&bit) = roots.get(&root) else { continue; };
                    let mask = 1u64 << (bit % 64);
                    if is_target_bind && scratch[bit / 64] & mask != 0 {
                        function.nodes[id.0 as usize].kind = Inst::Move(source);
                        changed_blocks[block_ix] = true;
                        changed = true;
                    }
                    scratch[bit / 64] |= mask;
                }
            }
        }
        if changed {
            for (block_ix, changed) in changed_blocks.into_iter().enumerate() {
                if changed { repair_effect_chain(function, block_ix); }
            }
        }
        changed
    }
}

/// Global value numbering for effect-free WIR expressions using the dominator
/// tree. The default interpreter optimizer intentionally performs only block-local
/// CSE; this pass is reserved for the aggressive/hot tier where constructing the
/// CFG and dominators is amortized by repeated execution.
#[derive(Default)]
pub struct DominatorCSE;

impl FunctionOptimization for DominatorCSE {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let n = function.blocks.len();
        if n <= 1 {
            return false;
        }

        let arena = crate::napalm_arena::bump();
        let mut succs = bumpalo::vec![in &arena; Vec::<usize>::new(); n];
        for (block_ix, block) in function.blocks.iter().enumerate() {
            if let Some(term) = block.insts.last().and_then(|id| function.node(*id)) {
                for edge in term.kind.edges() {
                    let target = edge.target.0 as usize;
                    if target < n && !succs[block_ix].contains(&target) {
                        succs[block_ix].push(target);
                    }
                }
            }
        }
        // Exceptional handlers are real CFG successors for dominance purposes.
        for region in &function.exception_regions {
            let handler = region.handler.0 as usize;
            if handler >= n {
                continue;
            }
            for &protected in &region.protected_blocks {
                let source = protected.0 as usize;
                if source < n && !succs[source].contains(&handler) {
                    succs[source].push(handler);
                }
            }
        }

        let entry = function.entry.0 as usize;
        if entry >= n {
            return false;
        }
        let reachable = arena.alloc_slice_fill_copy(n, false);
        let mut post = BumpVec::with_capacity_in(n, &arena);
        reachable[entry] = true;
        let mut stack = bumpalo::vec![in &arena; (entry, 0usize)];
        while let Some((block, next)) = stack.last_mut() {
            if *next < succs[*block].len() {
                let child = succs[*block][*next];
                *next += 1;
                if !reachable[child] {
                    reachable[child] = true;
                    stack.push((child, 0));
                }
            } else {
                post.push(*block);
                stack.pop();
            }
        }
        post.reverse();
        let rpo = post;
        if rpo.is_empty() {
            return false;
        }
        let rpo_index = arena.alloc_slice_fill_copy(n, usize::MAX);
        for (index, &block) in rpo.iter().enumerate() {
            rpo_index[block] = index;
        }
        let mut preds = bumpalo::vec![in &arena; Vec::<usize>::new(); n];
        for &block in &rpo {
            for &succ in &succs[block] {
                if reachable[succ] {
                    preds[succ].push(block);
                }
            }
        }
        let idom = arena.alloc_slice_fill_copy(n, usize::MAX);
        idom[entry] = entry;
        let intersect = |idom: &[usize], mut a: usize, mut b: usize| -> usize {
            while a != b {
                while rpo_index[a] > rpo_index[b] {
                    a = idom[a];
                }
                while rpo_index[b] > rpo_index[a] {
                    b = idom[b];
                }
            }
            a
        };
        let mut progress = true;
        while progress {
            progress = false;
            for &block in rpo.iter().skip(1) {
                let mut new_idom = usize::MAX;
                for &pred in &preds[block] {
                    if idom[pred] == usize::MAX {
                        continue;
                    }
                    new_idom = if new_idom == usize::MAX {
                        pred
                    } else {
                        intersect(&idom, pred, new_idom)
                    };
                }
                if new_idom != usize::MAX && idom[block] != new_idom {
                    idom[block] = new_idom;
                    progress = true;
                }
            }
        }

        let mut children = bumpalo::vec![in &arena; Vec::<usize>::new(); n];
        for &block in rpo.iter().skip(1) {
            if idom[block] != usize::MAX {
                children[idom[block]].push(block);
            }
        }

        // The exceptional edge leaves a protected block from the middle (at any
        // throwing instruction), not from its end. A handler dominated by one of
        // its own protected blocks therefore must not reuse values that block
        // defines: they may not have been computed when the throw happened.
        let exceptional_edges: HashSet<(usize, usize)> = function
            .exception_regions
            .iter()
            .flat_map(|region| {
                let handler = region.handler.0 as usize;
                region
                    .protected_blocks
                    .iter()
                    .map(move |protected| (protected.0 as usize, handler))
            })
            .collect();

        fn visit(
            function: &mut Function,
            block: usize,
            children: &[Vec<usize>],
            exceptional_edges: &HashSet<(usize, usize)>,
            values: &mut HashMap<PureKey, ValueId>,
            arena: &Bump,
            changed: &mut bool,
        ) {
            // Undo only bindings introduced in this dominator subtree.
            let mut inserted = BumpVec::new_in(arena);
            for index in 0..function.blocks[block].insts.len() {
                let id = function.blocks[block].insts[index];
                let Some(key) = pure_key(&function.nodes[id.0 as usize].kind) else {
                    continue;
                };
                let Some(result) = single_result(function, id) else {
                    continue;
                };
                if let Some(&previous) = values.get(&key) {
                    if previous != result {
                        function.nodes[id.0 as usize].kind = Inst::Move(previous);
                        *changed = true;
                    }
                } else {
                    inserted.push((key.clone(), result));
                    values.insert(key, result);
                }
            }
            for &child in &children[block] {
                if exceptional_edges.contains(&(block, child)) {
                    for (key, _) in &inserted {
                        values.remove(key);
                    }
                    visit(function, child, children, exceptional_edges, values, arena, changed);
                    for (key, result) in &inserted {
                        values.insert(key.clone(), *result);
                    }
                } else {
                    visit(function, child, children, exceptional_edges, values, arena, changed);
                }
            }
            for (key, _) in inserted {
                values.remove(&key);
            }
        }

        let mut changed = false;
        visit(
            function,
            entry,
            &children,
            &exceptional_edges,
            &mut HashMap::default(),
            &arena,
            &mut changed,
        );
        changed
    }
}

/// Constant propagation/folding plus cheap algebraic and control-flow folding.
///
/// This pass is intentionally strict about Napalm's representation split:
/// `Constant::Num` is a semantic Napalm number, while `Constant::Int32` is the
/// internal integer representation. There is no fake `F64` constant; F64
/// values are only *analysed* through their producers and are folded when the
/// consumer's result can be represented correctly (for example `CmpF64` or
/// `F64ToNum`).
#[derive(Default)]
pub struct ConstantFold;

impl FunctionOptimization for ConstantFold {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let mut changed_any = false;

        // Keep this public standalone pass bounded as well. The default bundle
        // performs its own bounded revisit after copy propagation.
        for _ in 0..2 {
            let live = live_instruction_ids(function);
            let mut changed = false;
            let mut effect_shape_changed = false;

            for id in live {
                let Some(replacement) = fold_instruction(function, id) else {
                    continue;
                };

                let node = &mut function.nodes[id.0 as usize];
                debug_assert_eq!(
                    node.results.len(),
                    replacement.result_count(),
                    "constant folding must preserve SSA result arity"
                );
                effect_shape_changed |= node.kind.effect_behavior() != replacement.effect_behavior();
                node.kind = replacement;
                changed = true;
            }

            // Folding a proven read (such as a closed record's MapLen) into a
            // constant removes its effect token. Reconnect consumers and edges.
            if effect_shape_changed {
                for block_ix in 0..function.blocks.len() {
                    repair_effect_chain(function, block_ix);
                }
            }

            if !changed {
                break;
            }
            changed_any = true;
        }

        changed_any
    }
}

fn fold_instruction(function: &Function, id: InstId) -> Option<Inst> {
    use Inst::*;

    let kind = function.nodes.get(id.0 as usize)?.kind.clone();

    match kind {
        IntUnary { op, value } => {
            if op == IntUnaryOp::BitNot {
                if let Some(Inst::IntUnary {
                    op: IntUnaryOp::BitNot,
                    value: inner,
                }) = producer_kind(function, value)
                {
                    return Some(Move(*inner));
                }
            }

            let value = resolve_i32(function, value, 0)?;
            fold_int_unary(op, value).map(|value| Const(Constant::Int32(value)))
        }

        IntBin { op, left, right } => {
            if left == right {
                match op {
                    IntBinOp::Sub | IntBinOp::BitXor => {
                        return Some(Const(Constant::Int32(0)));
                    }
                    IntBinOp::BitAnd | IntBinOp::BitOr => {
                        return Some(Move(left));
                    }
                    _ => {}
                }
            }

            let lhs = resolve_i32(function, left, 0);
            let rhs = resolve_i32(function, right, 0);

            if let (Some(lhs), Some(rhs)) = (lhs, rhs) {
                if let Some(value) = fold_int_bin(op, lhs, rhs) {
                    return Some(Const(Constant::Int32(value)));
                }
            }

            fold_int_identity(op, left, right, lhs, rhs)
        }

        CmpInt { kind, left, right } => {
            if left == right {
                let value = match kind {
                    CmpKind::Eq | CmpKind::Le | CmpKind::Ge => true,
                    CmpKind::Ne | CmpKind::Lt | CmpKind::Gt => false,
                };
                return Some(Const(Constant::Bool(value)));
            }

            let lhs = resolve_i32(function, left, 0);
            let rhs = resolve_i32(function, right, 0);
            if let (Some(lhs), Some(rhs)) = (lhs, rhs) {
                return Some(Const(Constant::Bool(compare_i32(kind, lhs, rhs))));
            }
            fold_cmp_int_bounds(kind, lhs, rhs).map(|value| Const(Constant::Bool(value)))
        }

        CmpF64 { kind, left, right } => {
            let left = resolve_f64(function, left, 0)?;
            let right = resolve_f64(function, right, 0)?;
            Some(Const(Constant::Bool(compare_f64(kind, left, right))))
        }

        F64Unary {
            op: F64UnaryOp::Neg,
            value,
        } => {
            if let Some(Inst::F64Unary {
                op: F64UnaryOp::Neg,
                value: inner,
            }) = producer_kind(function, value)
            {
                return Some(Move(*inner));
            }
            None
        }

        NumToInt32 { value } => {
            if let Some(Inst::Int32ToNum { value: inner }) = producer_kind(function, value) {
                return Some(Move(*inner));
            }
            let value = resolve_num(function, value, 0)?;
            exact_i32(value).map(|value| Const(Constant::Int32(value)))
        }

        NumToF64 { value } => {
            if let Some(Inst::F64ToNum { value: inner }) = producer_kind(function, value) {
                return Some(Move(*inner));
            }
            None
        }

        Int32ToNum { value } => {
            let value = resolve_i32(function, value, 0)?;
            Some(Const(Constant::Num(value as f64)))
        }

        F64ToNum { value } => {
            if let Some(Inst::NumToF64 { value: inner }) = producer_kind(function, value) {
                return Some(Move(*inner));
            }
            let value = resolve_f64(function, value, 0)?;
            Some(Const(Constant::Num(value)))
        }

        RefEq { left, right } if left == right && reflexive_ref_eq_type(function, left) => {
            Some(Const(Constant::Bool(true)))
        }

        RefEq { left, right } => {
            let left = resolve_constant(function, left, 0)?;
            let right = resolve_constant(function, right, 0)?;
            fold_ref_eq_constants(&left, &right).map(|value| Const(Constant::Bool(value)))
        }

        MapLen { map } => match function.value(map).map(|value| &value.ty) {
            // A closed record has no undeclared properties. When every declared
            // field is required, successful contract installation also proves
            // the exact property count for the rest of the object's lifetime.
            Some(Type::Record(fields))
                if fields.iter().all(|field| !field.optional)
                    && fields.len() <= i32::MAX as usize =>
            {
                Some(Const(Constant::Int32(fields.len() as i32)))
            }
            _ => None,
        },

        Branch {
            cond,
            then_edge,
            else_edge,
        } => {
            if same_edge_payload(&then_edge, &else_edge) {
                return Some(Jump { edge: then_edge });
            }

            let constant = resolve_constant(function, cond, 0)?;
            let take_then = constant_truthiness(&constant);
            Some(Jump {
                edge: if take_then { then_edge } else { else_edge },
            })
        }

        Switch {
            tag,
            default_edge,
            cases,
        } => {
            if cases.is_empty()
                || cases
                    .iter()
                    .all(|case| same_edge_payload(&case.edge, &default_edge))
            {
                return Some(Jump { edge: default_edge });
            }

            let tag = resolve_i32(function, tag, 0)? as i64;
            let edge = cases
                .into_iter()
                .find(|case| case.value == tag)
                .map(|case| case.edge)
                .unwrap_or(default_edge);
            Some(Jump { edge })
        }

        _ => None,
    }
}

fn fold_int_identity(
    op: IntBinOp,
    left: ValueId,
    right: ValueId,
    lhs: Option<i32>,
    rhs: Option<i32>,
) -> Option<Inst> {
    use IntBinOp::*;

    match op {
        Add => {
            if rhs == Some(0) {
                Some(Inst::Move(left))
            } else if lhs == Some(0) {
                Some(Inst::Move(right))
            } else {
                None
            }
        }
        Sub => {
            if rhs == Some(0) {
                Some(Inst::Move(left))
            } else if lhs == Some(0) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::Neg,
                    value: right,
                })
            } else {
                None
            }
        }
        Mul => {
            if rhs == Some(1) {
                Some(Inst::Move(left))
            } else if lhs == Some(1) {
                Some(Inst::Move(right))
            } else if rhs == Some(0) || lhs == Some(0) {
                Some(Inst::Const(Constant::Int32(0)))
            } else if rhs == Some(-1) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::Neg,
                    value: left,
                })
            } else if lhs == Some(-1) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::Neg,
                    value: right,
                })
            } else {
                None
            }
        }
        DivS => {
            if rhs == Some(1) {
                Some(Inst::Move(left))
            } else if rhs == Some(-1) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::Neg,
                    value: left,
                })
            } else {
                None
            }
        }
        RemS => (rhs == Some(1)).then_some(Inst::Const(Constant::Int32(0))),
        BitAnd => {
            if rhs == Some(-1) {
                Some(Inst::Move(left))
            } else if lhs == Some(-1) {
                Some(Inst::Move(right))
            } else if rhs == Some(0) || lhs == Some(0) {
                Some(Inst::Const(Constant::Int32(0)))
            } else {
                None
            }
        }
        BitOr => {
            if rhs == Some(0) {
                Some(Inst::Move(left))
            } else if lhs == Some(0) {
                Some(Inst::Move(right))
            } else if rhs == Some(-1) || lhs == Some(-1) {
                Some(Inst::Const(Constant::Int32(-1)))
            } else {
                None
            }
        }
        BitXor => {
            if rhs == Some(0) {
                Some(Inst::Move(left))
            } else if lhs == Some(0) {
                Some(Inst::Move(right))
            } else if rhs == Some(-1) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::BitNot,
                    value: left,
                })
            } else if lhs == Some(-1) {
                Some(Inst::IntUnary {
                    op: IntUnaryOp::BitNot,
                    value: right,
                })
            } else {
                None
            }
        }
        Shl | ShrU | Sar => (rhs == Some(0)).then_some(Inst::Move(left)),
    }
}

#[inline]
fn fold_int_unary(op: IntUnaryOp, value: i32) -> Option<i32> {
    match op {
        IntUnaryOp::Neg => value.checked_neg(),
        IntUnaryOp::BitNot => Some(!value),
    }
}

#[inline]
fn fold_int_bin(op: IntBinOp, left: i32, right: i32) -> Option<i32> {
    match op {
        IntBinOp::Add => left.checked_add(right),
        IntBinOp::Sub => left.checked_sub(right),
        IntBinOp::Mul => left.checked_mul(right),
        IntBinOp::DivS => left.checked_div(right),
        IntBinOp::RemS => left.checked_rem(right),
        IntBinOp::BitAnd => Some(left & right),
        IntBinOp::BitOr => Some(left | right),
        IntBinOp::BitXor => Some(left ^ right),
        IntBinOp::Shl if (0..32).contains(&right) => Some(left.wrapping_shl(right as u32)),
        IntBinOp::ShrU if (0..32).contains(&right) => {
            Some(((left as u32) >> (right as u32)) as i32)
        }
        IntBinOp::Sar if (0..32).contains(&right) => Some(left >> (right as u32)),
        IntBinOp::Shl | IntBinOp::ShrU | IntBinOp::Sar => None,
    }
}

fn fold_cmp_int_bounds(kind: CmpKind, lhs: Option<i32>, rhs: Option<i32>) -> Option<bool> {
    match (kind, lhs, rhs) {
        (CmpKind::Lt, _, Some(i32::MIN)) => Some(false),
        (CmpKind::Ge, _, Some(i32::MIN)) => Some(true),
        (CmpKind::Gt, _, Some(i32::MAX)) => Some(false),
        (CmpKind::Le, _, Some(i32::MAX)) => Some(true),
        (CmpKind::Gt, Some(i32::MIN), _) => Some(false),
        (CmpKind::Le, Some(i32::MIN), _) => Some(true),
        (CmpKind::Lt, Some(i32::MAX), _) => Some(false),
        (CmpKind::Ge, Some(i32::MAX), _) => Some(true),
        _ => None,
    }
}

#[inline]
fn compare_i32(kind: CmpKind, left: i32, right: i32) -> bool {
    match kind {
        CmpKind::Eq => left == right,
        CmpKind::Ne => left != right,
        CmpKind::Lt => left < right,
        CmpKind::Le => left <= right,
        CmpKind::Gt => left > right,
        CmpKind::Ge => left >= right,
    }
}

#[inline]
fn compare_f64(kind: CmpKind, left: f64, right: f64) -> bool {
    match kind {
        CmpKind::Eq => left == right,
        CmpKind::Ne => left != right,
        CmpKind::Lt => left < right,
        CmpKind::Le => left <= right,
        CmpKind::Gt => left > right,
        CmpKind::Ge => left >= right,
    }
}

#[inline]
fn exact_i32(value: f64) -> Option<i32> {
    if value.is_finite()
        && value.trunc() == value
        && value >= i32::MIN as f64
        && value <= i32::MAX as f64
    {
        Some(value as i32)
    } else {
        None
    }
}

fn producer_kind(function: &Function, value: ValueId) -> Option<&Inst> {
    let ValueDef::InstResult(inst, _) = function.value(value)?.def else {
        return None;
    };
    function.node(inst).map(|node| &node.kind)
}

fn resolve_constant(function: &Function, value: ValueId, depth: u8) -> Option<Constant> {
    if depth >= 48 {
        return None;
    }

    let value_info = function.value(value)?;
    let ValueDef::InstResult(inst, _) = value_info.def else {
        return None;
    };
    let node = function.node(inst)?;

    match &node.kind {
        Inst::Const(constant) => Some(constant.clone()),
        Inst::Move(source) => resolve_constant(function, *source, depth + 1),
        Inst::IntUnary { op, value } => {
            let value = resolve_i32(function, *value, depth + 1)?;
            fold_int_unary(*op, value).map(Constant::Int32)
        }
        Inst::IntBin { op, left, right } => {
            let left = resolve_i32(function, *left, depth + 1)?;
            let right = resolve_i32(function, *right, depth + 1)?;
            fold_int_bin(*op, left, right).map(Constant::Int32)
        }
        Inst::CmpInt { kind, left, right } => Some(Constant::Bool(compare_i32(
            *kind,
            resolve_i32(function, *left, depth + 1)?,
            resolve_i32(function, *right, depth + 1)?,
        ))),
        Inst::CmpF64 { kind, left, right } => Some(Constant::Bool(compare_f64(
            *kind,
            resolve_f64(function, *left, depth + 1)?,
            resolve_f64(function, *right, depth + 1)?,
        ))),
        Inst::Int32ToNum { value } => {
            Some(Constant::Num(resolve_i32(function, *value, depth + 1)? as f64))
        }
        Inst::F64ToNum { value } => {
            Some(Constant::Num(resolve_f64(function, *value, depth + 1)?))
        }
        Inst::NumToInt32 { value } => {
            exact_i32(resolve_num(function, *value, depth + 1)?).map(Constant::Int32)
        }
        _ => None,
    }
}

fn resolve_i32(function: &Function, value: ValueId, depth: u8) -> Option<i32> {
    if depth >= 48 {
        return None;
    }

    match resolve_constant(function, value, depth + 1)? {
        Constant::Int32(value) => Some(value),
        _ => None,
    }
}

fn resolve_num(function: &Function, value: ValueId, depth: u8) -> Option<f64> {
    if depth >= 48 {
        return None;
    }

    match resolve_constant(function, value, depth + 1)? {
        Constant::Num(value) => Some(value),
        _ => None,
    }
}

fn resolve_f64(function: &Function, value: ValueId, depth: u8) -> Option<f64> {
    if depth >= 48 {
        return None;
    }

    let value_info = function.value(value)?;
    let ValueDef::InstResult(inst, _) = value_info.def else {
        return None;
    };
    let node = function.node(inst)?;

    match &node.kind {
        Inst::Move(source) => resolve_f64(function, *source, depth + 1),
        Inst::NumToF64 { value } => resolve_num(function, *value, depth + 1),
        Inst::GuardF64 { value, .. } => resolve_num(function, *value, depth + 1),
        Inst::F64Unary {
            op: F64UnaryOp::Neg,
            value,
        } => Some(-resolve_f64(function, *value, depth + 1)?),
        Inst::F64Bin { op, left, right } => {
            let left = resolve_f64(function, *left, depth + 1)?;
            let right = resolve_f64(function, *right, depth + 1)?;
            Some(match op {
                F64BinOp::Add => left + right,
                F64BinOp::Sub => left - right,
                F64BinOp::Mul => left * right,
                F64BinOp::Div => left / right,
                F64BinOp::Rem => left % right,
            })
        }
        _ => None,
    }
}

#[inline]
fn constant_truthiness(constant: &Constant) -> bool {
    match constant {
        Constant::Null => false,
        Constant::Bool(value) => *value,
        Constant::Num(_) | Constant::String(_) | Constant::Int32(_) => true,
    }
}

#[inline]
fn same_edge_payload(left: &crate::napalm_ir::Edge, right: &crate::napalm_ir::Edge) -> bool {
    left.target == right.target && left.args == right.args
}

fn reflexive_ref_eq_type(function: &Function, value: ValueId) -> bool {
    function.value(value).is_some_and(|value| {
        value.ty.is_reference_like()
            || matches!(&value.ty, Type::Null | Type::Bool | Type::RawPtr)
    })
}

fn fold_ref_eq_constants(left: &Constant, right: &Constant) -> Option<bool> {
    match (left, right) {
        (Constant::Null, Constant::Null) => Some(true),
        (Constant::Bool(left), Constant::Bool(right)) => Some(left == right),
        (Constant::Null, _) | (_, Constant::Null) => Some(false),
        (Constant::Bool(_), Constant::Num(_) | Constant::String(_) | Constant::Int32(_))
        | (Constant::Num(_) | Constant::String(_) | Constant::Int32(_), Constant::Bool(_)) => {
            Some(false)
        }
        _ => None,
    }
}


/// Follow operations that preserve the exact runtime object identity. This is
/// intentionally narrower than general copy propagation: representation-changing
/// guards/conversions are not aliases even if they originate from the same SSA value.
fn object_alias_root(function: &Function, mut value: ValueId) -> ValueId {
    for _ in 0..=function.values.len() {
        let Some(info) = function.value(value) else { break };
        let ValueDef::InstResult(inst, _) = info.def else { break };
        let Some(node) = function.node(inst) else { break };
        let source = match &node.kind {
            Inst::Move(source)
            | Inst::BindInterface { value: source, .. }
            | Inst::GuardType { value: source, .. }
            | Inst::GuardClass { value: source, .. }
            | Inst::GuardNotNull { value: source, .. } => Some(*source),
            _ => None,
        };
        let Some(source) = source else { break };
        if source == value { break; }
        value = source;
    }
    value
}

fn fresh_object_allocation(function: &Function, value: ValueId) -> Option<InstId> {
    let value = object_alias_root(function, value);
    let ValueDef::InstResult(inst, _) = function.value(value)?.def else { return None };
    matches!(
        &function.node(inst)?.kind,
        Inst::AllocInstance { .. }
            | Inst::AllocForeign { .. }
            | Inst::AllocCell { .. }
            | Inst::MakeClosure { .. }
            | Inst::AllocList { .. }
            | Inst::AllocMap
            | Inst::MakeRange { .. }
            | Inst::MakeFiber { .. }
    )
    .then_some(inst)
}

#[inline]
fn objects_definitely_distinct(function: &Function, lhs: ValueId, rhs: ValueId) -> bool {
    let lhs = object_alias_root(function, lhs);
    let rhs = object_alias_root(function, rhs);
    lhs != rhs
        && fresh_object_allocation(function, lhs)
            .zip(fresh_object_allocation(function, rhs))
            .is_some_and(|(lhs, rhs)| lhs != rhs)
}

fn string_constant(function: &Function, value: ValueId) -> Option<StringId> {
    let value = object_alias_root(function, value);
    let ValueDef::InstResult(inst, _) = function.value(value)?.def else { return None };
    match &function.node(inst)?.kind {
        Inst::Const(Constant::String(value)) => Some(*value),
        _ => None,
    }
}

#[inline]
fn map_keys_definitely_distinct(function: &Function, lhs: ValueId, rhs: ValueId) -> bool {
    match (string_constant(function, lhs), string_constant(function, rhs)) {
        (Some(lhs), Some(rhs)) => lhs != rhs,
        _ => false,
    }
}

/// One bounded block-local sweep that combines scalar folding, guard cleanup,
/// local value numbering, load forwarding and conservative dead-store removal.
#[derive(Default)]
pub struct FastLocalSimplify;

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum PureKey {
    Null,
    Bool(bool),
    Num(u64),
    String(StringId),
    Int32(i32),
    IntUnary(IntUnaryOp, ValueId),
    IntBin(IntBinOp, ValueId, ValueId),
    F64Unary(F64UnaryOp, ValueId),
    F64Bin(F64BinOp, ValueId, ValueId),
    CmpInt(CmpKind, ValueId, ValueId),
    CmpF64(CmpKind, ValueId, ValueId),
    RefEq(ValueId, ValueId),
    NumToInt32(ValueId),
    NumToF64(ValueId),
    Int32ToNum(ValueId),
    F64ToNum(ValueId),
    IsInstance(ValueId, ValueId),
    StringLen(ValueId),
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum GuardKey {
    Type(ValueId, Type),
    Class(ValueId, ClassSet),
    NotNull(ValueId),
    Int32(ValueId),
    F64(ValueId),
    Bounds(ValueId, ValueId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SeqReadKey {
    ListLen(ValueId),
    ListGet(ValueId, ValueId),
    MapLen(ValueId),
    MapGet(ValueId, ValueId),
    StringCodePointAt(ValueId, ValueId),
}

type FieldKey = (ValueId, FieldSlot);
type StaticFieldKey = (ValueId, StaticFieldSlot);
type ModuleKey = (ModuleId, ModuleSlot);

impl FunctionOptimization for FastLocalSimplify {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        if function.blocks.is_empty() {
            return false;
        }

        let mut changed = false;
        let mut removed = crate::scratch_vec![false; function.nodes.len()];

        for block_ix in 0..function.blocks.len() {
            let insts = function.blocks[block_ix].insts.clone();
            if insts.is_empty() {
                continue;
            }

            let mut pure_values: SmallMap<PureKey, ValueId> = SmallMap::default();
            let mut guards: SmallMap16<GuardKey, Option<ValueId>> = SmallMap16::default();

            let mut field_values: SmallMap<FieldKey, ValueId> = SmallMap::default();
            let mut static_values: SmallMap<StaticFieldKey, ValueId> = SmallMap::default();
            let mut cell_values: SmallMap<ValueId, ValueId> = SmallMap::default();
            let mut module_values: SmallMap<ModuleKey, ValueId> = SmallMap::default();
            let mut list_values: SmallMap<SeqReadKey, ValueId> = SmallMap::default();
            let mut map_values: SmallMap<SeqReadKey, ValueId> = SmallMap::default();
            let mut string_values: SmallMap<SeqReadKey, ValueId> = SmallMap::default();

            let mut last_field_store: SmallMap<FieldKey, InstId> = SmallMap::default();
            let mut last_static_store: SmallMap<StaticFieldKey, InstId> = SmallMap::default();
            let mut last_cell_store: SmallMap<ValueId, InstId> = SmallMap::default();
            let mut last_module_store: SmallMap<ModuleKey, InstId> = SmallMap::default();

            let mut effect_shape_changed = false;

            for id in insts {
                if removed.get(id.0 as usize).copied().unwrap_or(false) {
                    continue;
                }

                // Scalar/control folding is deliberately done in the same sweep as
                // CSE and memory simplification to minimize front-end passes.
                if let Some(replacement) = fold_instruction(function, id) {
                    let node = &mut function.nodes[id.0 as usize];
                    debug_assert_eq!(node.results.len(), replacement.result_count());
                    effect_shape_changed |= node.kind.effect_behavior() != replacement.effect_behavior();
                    node.kind = replacement;
                    changed = true;
                }

                let mut kind = function.nodes[id.0 as usize].kind.clone();

                // Prove guards from static WIR types or an identical dominating
                // guard earlier in the same block. Replacing a value-producing
                // guard by Move keeps its SSA result ID stable.
                if let Some(replacement) = redundant_guard_replacement(function, id, &kind, &guards) {
                    match replacement {
                        GuardReplacement::Move(value) => {
                            function.nodes[id.0 as usize].kind = Inst::Move(value);
                        }
                        GuardReplacement::Erase => {
                            removed[id.0 as usize] = true;
                        }
                    }
                    changed = true;
                    effect_shape_changed = true;
                    continue;
                }

                if let Some((key, result)) = guard_fact(function, id, &kind) {
                    if !guards.contains_key(&key) {
                        guards.insert(key, result);
                    }
                }

                kind = function.nodes[id.0 as usize].kind.clone();

                // Block-local CSE is dominance-free by construction: an earlier
                // instruction in the same basic block dominates the later one.
                if let Some(key) = pure_key(&kind) {
                    if let Some(result) = single_result(function, id) {
                        if let Some(existing) = pure_values.get(&key).copied() {
                            function.nodes[id.0 as usize].kind = Inst::Move(existing);
                            changed = true;
                            continue;
                        }
                        pure_values.insert(key, result);
                    }
                }

                let effect_kind = kind.effect_kind();
                match kind {
                    Inst::LoadField { object, slot } => {
                        let object = object_alias_root(function, object);
                        // A read only makes stores to the same physical slot
                        // observable. Stores to another fixed slot are disjoint;
                        // distinct fresh allocations are also a no-alias proof.
                        last_field_store.retain(|(stored_object, stored_slot), _| {
                            *stored_slot != slot
                                || objects_definitely_distinct(
                                    function,
                                    *stored_object,
                                    object,
                                )
                        });
                        let key = (object, slot);
                        if let Some(value) = field_values.get(&key).copied() {
                            function.nodes[id.0 as usize].kind = Inst::Move(value);
                            changed = true;
                            effect_shape_changed = true;
                        } else if let Some(result) = single_result(function, id) {
                            field_values.insert(key, result);
                        }
                    }
                    Inst::StoreField { object, slot, value } => {
                        let object = object_alias_root(function, object);
                        let key = (object, slot);
                        if let Some(previous) = last_field_store.insert(key, id) {
                            removed[previous.0 as usize] = true;
                            changed = true;
                            effect_shape_changed = true;
                        }
                        field_values.retain(|(known_object, known_slot), _| {
                            if *known_object == object {
                                *known_slot != slot
                            } else {
                                objects_definitely_distinct(function, *known_object, object)
                            }
                        });
                        field_values.insert(key, value);
                    }
                    Inst::LoadStaticField { class, slot } => {
                        let class = object_alias_root(function, class);
                        last_static_store.retain(|(stored_class, stored_slot), _| {
                            *stored_slot != slot
                                || objects_definitely_distinct(function, *stored_class, class)
                        });
                        let key = (class, slot);
                        if let Some(value) = static_values.get(&key).copied() {
                            function.nodes[id.0 as usize].kind = Inst::Move(value);
                            changed = true;
                            effect_shape_changed = true;
                        } else if let Some(result) = single_result(function, id) {
                            static_values.insert(key, result);
                        }
                    }
                    Inst::StoreStaticField { class, slot, value } => {
                        let class = object_alias_root(function, class);
                        let key = (class, slot);
                        if let Some(previous) = last_static_store.insert(key, id) {
                            removed[previous.0 as usize] = true;
                            changed = true;
                            effect_shape_changed = true;
                        }
                        static_values.retain(|(known_class, known_slot), _| {
                            if *known_class == class {
                                *known_slot != slot
                            } else {
                                objects_definitely_distinct(function, *known_class, class)
                            }
                        });
                        static_values.insert(key, value);
                    }
                    Inst::LoadCell { cell } => {
                        let cell = object_alias_root(function, cell);
                        last_cell_store.retain(|stored_cell, _| {
                            objects_definitely_distinct(function, *stored_cell, cell)
                        });
                        if let Some(value) = cell_values.get(&cell).copied() {
                            function.nodes[id.0 as usize].kind = Inst::Move(value);
                            changed = true;
                            effect_shape_changed = true;
                        } else if let Some(result) = single_result(function, id) {
                            cell_values.insert(cell, result);
                        }
                    }
                    Inst::StoreCell { cell, value } => {
                        let cell = object_alias_root(function, cell);
                        if let Some(previous) = last_cell_store.insert(cell, id) {
                            removed[previous.0 as usize] = true;
                            changed = true;
                            effect_shape_changed = true;
                        }
                        cell_values.retain(|known_cell, _| {
                            objects_definitely_distinct(function, *known_cell, cell)
                        });
                        cell_values.insert(cell, value);
                    }
                    Inst::LoadModuleVar { module, slot } => {
                        let key = (module, slot);
                        last_module_store.remove(&key);
                        if let Some(value) = module_values.get(&key).copied() {
                            function.nodes[id.0 as usize].kind = Inst::Move(value);
                            changed = true;
                            effect_shape_changed = true;
                        } else if let Some(result) = single_result(function, id) {
                            module_values.insert(key, result);
                        }
                    }
                    Inst::StoreModuleVar { module, slot, value } => {
                        let key = (module, slot);
                        if let Some(previous) = last_module_store.insert(key, id) {
                            removed[previous.0 as usize] = true;
                            changed = true;
                            effect_shape_changed = true;
                        }
                        module_values.insert(key, value);
                    }
                    Inst::ListLen { list } => {
                        cse_read(
                            function,
                            id,
                            SeqReadKey::ListLen(list),
                            &mut list_values,
                            &mut changed,
                            &mut effect_shape_changed,
                        );
                    }
                    Inst::ListGet { list, index } => {
                        cse_read(
                            function,
                            id,
                            SeqReadKey::ListGet(list, index),
                            &mut list_values,
                            &mut changed,
                            &mut effect_shape_changed,
                        );
                    }
                    Inst::ListSet { list, index, value } => {
                        list_values.clear();
                        list_values.insert(SeqReadKey::ListGet(list, index), value);
                    }
                    Inst::ListAppend { .. }
                    | Inst::ListSpread { .. }
                    | Inst::ListInsert { .. }
                    | Inst::ListRemoveAt { .. } => {
                        list_values.clear();
                    }
                    Inst::MapLen { map } => {
                        let map = object_alias_root(function, map);
                        cse_read(
                            function,
                            id,
                            SeqReadKey::MapLen(map),
                            &mut map_values,
                            &mut changed,
                            &mut effect_shape_changed,
                        );
                    }
                    Inst::MapGet { map, key }
                    | Inst::LoadProperty { object: map, key, .. } => {
                        let map = object_alias_root(function, map);
                        let key = object_alias_root(function, key);
                        cse_read(
                            function,
                            id,
                            SeqReadKey::MapGet(map, key),
                            &mut map_values,
                            &mut changed,
                            &mut effect_shape_changed,
                        );
                    }
                    Inst::MapSet { map, key, value }
                    | Inst::StoreProperty { object: map, key, value, .. } => {
                        let map = object_alias_root(function, map);
                        let key = object_alias_root(function, key);
                        map_values.retain(|cached, _| match cached {
                            SeqReadKey::MapGet(known_map, known_key) => {
                                if *known_map == map {
                                    map_keys_definitely_distinct(function, *known_key, key)
                                } else {
                                    objects_definitely_distinct(function, *known_map, map)
                                }
                            }
                            SeqReadKey::MapLen(known_map) => {
                                objects_definitely_distinct(function, *known_map, map)
                            }
                            _ => true,
                        });
                        map_values.insert(SeqReadKey::MapGet(map, key), value);
                    }
                    Inst::StorePropertyIfPresent { object: map, key, .. } => {
                        let map = object_alias_root(function, map);
                        let key = object_alias_root(function, key);
                        // Presence is dynamic: invalidate aliases that the store may
                        // touch, but do not forward the stored value unconditionally.
                        map_values.retain(|cached, _| match cached {
                            SeqReadKey::MapGet(known_map, known_key) => {
                                if *known_map == map {
                                    map_keys_definitely_distinct(function, *known_key, key)
                                } else {
                                    objects_definitely_distinct(function, *known_map, map)
                                }
                            }
                            SeqReadKey::MapLen(known_map) => {
                                objects_definitely_distinct(function, *known_map, map)
                            }
                            _ => true,
                        });
                    }
                    Inst::MapLookupOrInsert { .. } | Inst::MapRemove { .. } | Inst::MapSpread { .. } => {
                        map_values.clear();
                    }
                    Inst::StringCodePointAt { string, index } => {
                        cse_read(
                            function,
                            id,
                            SeqReadKey::StringCodePointAt(string, index),
                            &mut string_values,
                            &mut changed,
                            &mut effect_shape_changed,
                        );
                    }
                    _ => match effect_kind {
                        Some(
                            EffectKind::Call
                            | EffectKind::Foreign
                            | EffectKind::Fiber
                            | EffectKind::Class
                            | EffectKind::Module,
                        ) => {
                            invalidate_memory_values(
                                &mut field_values,
                                &mut static_values,
                                &mut cell_values,
                                &mut module_values,
                                &mut list_values,
                                &mut map_values,
                            );
                            clear_last_stores(
                                &mut last_field_store,
                                &mut last_static_store,
                                &mut last_cell_store,
                                &mut last_module_store,
                            );
                        }
                        Some(
                            EffectKind::Alloc
                            | EffectKind::Guard
                            | EffectKind::Safepoint
                            | EffectKind::Barrier,
                        ) => {
                            // Allocation/guard/safepoint can make prior stores
                            // observable through GC or deoptimization state, but do
                            // not mutate ordinary Napalm memory by themselves.
                            clear_last_stores(
                                &mut last_field_store,
                                &mut last_static_store,
                                &mut last_cell_store,
                                &mut last_module_store,
                            );
                        }
                        _ => {}
                    },
                }
            }

            if removed.iter().any(|removed| *removed) {
                function.blocks[block_ix]
                    .insts
                    .retain(|id| !removed.get(id.0 as usize).copied().unwrap_or(false));
            }

            if effect_shape_changed {
                repair_effect_chain(function, block_ix);
            }
        }

        if changed {
            function
                .profiles
                .numeric_sites
                .retain(|id, _| !removed.get(id.0 as usize).copied().unwrap_or(false));
        }

        changed
    }
}

#[derive(Clone, Copy)]
enum GuardReplacement {
    Move(ValueId),
    Erase,
}

fn redundant_guard_replacement(
    function: &Function,
    _id: InstId,
    kind: &Inst,
    guards: &SmallMap16<GuardKey, Option<ValueId>>,
) -> Option<GuardReplacement> {
    let key = match kind {
        Inst::GuardType { value, expected, .. } => {
            if function
                .value(*value)
                .is_some_and(|actual| expected.accepts(&actual.ty))
            {
                return Some(GuardReplacement::Move(*value));
            }
            GuardKey::Type(*value, expected.clone())
        }
        Inst::GuardClass { value, expected, .. } => {
            if function
                .value(*value)
                .is_some_and(|actual| class_guard_known(&actual.ty, expected))
            {
                return Some(GuardReplacement::Move(*value));
            }
            GuardKey::Class(*value, expected.clone())
        }
        Inst::GuardNotNull { value, .. } => {
            if function
                .value(*value)
                .is_some_and(|value| type_definitely_non_null(&value.ty))
            {
                return Some(GuardReplacement::Move(*value));
            }
            GuardKey::NotNull(*value)
        }
        Inst::GuardInt32 { value, .. } => {
            if function
                .value(*value)
                .is_some_and(|value| matches!(&value.ty, Type::Int32))
            {
                return Some(GuardReplacement::Move(*value));
            }
            GuardKey::Int32(*value)
        }
        Inst::GuardF64 { value, .. } => {
            if function
                .value(*value)
                .is_some_and(|value| matches!(&value.ty, Type::F64))
            {
                return Some(GuardReplacement::Move(*value));
            }
            GuardKey::F64(*value)
        }
        Inst::GuardBounds { index, length, .. } => {
            if let (Some(index), Some(length)) = (
                resolve_i32(function, *index, 0),
                resolve_i32(function, *length, 0),
            ) {
                if index >= 0 && index < length {
                    return Some(GuardReplacement::Erase);
                }
            }
            GuardKey::Bounds(*index, *length)
        }
        _ => return None,
    };

    guards.get(&key).and_then(|result| match result {
        Some(value) => Some(GuardReplacement::Move(*value)),
        None => Some(GuardReplacement::Erase),
    })
}

fn guard_fact(function: &Function, id: InstId, kind: &Inst) -> Option<(GuardKey, Option<ValueId>)> {
    let result = single_result(function, id);
    match kind {
        Inst::GuardType { value, expected, .. } => {
            Some((GuardKey::Type(*value, expected.clone()), result))
        }
        Inst::GuardClass { value, expected, .. } => {
            Some((GuardKey::Class(*value, expected.clone()), result))
        }
        Inst::GuardNotNull { value, .. } => Some((GuardKey::NotNull(*value), result)),
        Inst::GuardInt32 { value, .. } => Some((GuardKey::Int32(*value), result)),
        Inst::GuardF64 { value, .. } => Some((GuardKey::F64(*value), result)),
        Inst::GuardBounds { index, length, .. } => {
            Some((GuardKey::Bounds(*index, *length), None))
        }
        _ => None,
    }
}

fn class_guard_known(actual: &Type, expected: &ClassSet) -> bool {
    if expected.is_unknown() {
        return true;
    }
    match actual {
        Type::Class(actual) | Type::Instance(actual) if !actual.is_unknown() => actual
            .as_slice()
            .iter()
            .all(|class| expected.contains(*class)),
        Type::Foreign(Some(class)) => expected.contains(*class),
        Type::Union(types) => types.iter().all(|ty| class_guard_known(ty, expected)),
        Type::Bottom => true,
        _ => false,
    }
}

fn type_definitely_non_null(ty: &Type) -> bool {
    match ty {
        Type::Bottom => true,
        Type::Top | Type::Null | Type::RawPtr => false,
        Type::Union(types) => !types.is_empty() && types.iter().all(type_definitely_non_null),
        _ => true,
    }
}

fn single_result(function: &Function, id: InstId) -> Option<ValueId> {
    let node = function.node(id)?;
    match node.results.as_slice() {
        [result] => Some(*result),
        _ => None,
    }
}

fn pure_key(kind: &Inst) -> Option<PureKey> {
    match kind {
        Inst::Const(Constant::Null) => Some(PureKey::Null),
        Inst::Const(Constant::Bool(value)) => Some(PureKey::Bool(*value)),
        Inst::Const(Constant::Num(value)) => Some(PureKey::Num(value.to_bits())),
        Inst::Const(Constant::String(value)) => Some(PureKey::String(*value)),
        Inst::Const(Constant::Int32(value)) => Some(PureKey::Int32(*value)),
        Inst::IntUnary { op, value } => Some(PureKey::IntUnary(*op, *value)),
        Inst::IntBin { op, left, right } => {
            let (left, right) = if matches!(
                *op,
                IntBinOp::Add | IntBinOp::Mul | IntBinOp::BitAnd | IntBinOp::BitOr | IntBinOp::BitXor
            ) {
                ordered_pair(*left, *right)
            } else {
                (*left, *right)
            };
            Some(PureKey::IntBin(*op, left, right))
        }
        Inst::F64Unary { op, value } => Some(PureKey::F64Unary(*op, *value)),
        Inst::F64Bin { op, left, right } => Some(PureKey::F64Bin(*op, *left, *right)),
        Inst::CmpInt { kind, left, right } => {
            let (left, right) = if matches!(*kind, CmpKind::Eq | CmpKind::Ne) {
                ordered_pair(*left, *right)
            } else {
                (*left, *right)
            };
            Some(PureKey::CmpInt(*kind, left, right))
        }
        Inst::CmpF64 { kind, left, right } => {
            let (left, right) = if matches!(*kind, CmpKind::Eq | CmpKind::Ne) {
                ordered_pair(*left, *right)
            } else {
                (*left, *right)
            };
            Some(PureKey::CmpF64(*kind, left, right))
        }
        Inst::RefEq { left, right } => {
            let (left, right) = ordered_pair(*left, *right);
            Some(PureKey::RefEq(left, right))
        }
        Inst::NumToInt32 { value } => Some(PureKey::NumToInt32(*value)),
        Inst::NumToF64 { value } => Some(PureKey::NumToF64(*value)),
        Inst::Int32ToNum { value } => Some(PureKey::Int32ToNum(*value)),
        Inst::F64ToNum { value } => Some(PureKey::F64ToNum(*value)),
        Inst::IsInstance { value, class } => Some(PureKey::IsInstance(*value, *class)),
        Inst::StringLen { string } => Some(PureKey::StringLen(*string)),
        _ => None,
    }
}

#[inline]
fn ordered_pair(left: ValueId, right: ValueId) -> (ValueId, ValueId) {
    if left <= right {
        (left, right)
    } else {
        (right, left)
    }
}

fn cse_read(
    function: &mut Function,
    id: InstId,
    key: SeqReadKey,
    values: &mut SmallMap<SeqReadKey, ValueId>,
    changed: &mut bool,
    effect_shape_changed: &mut bool,
) {
    if let Some(value) = values.get(&key).copied() {
        function.nodes[id.0 as usize].kind = Inst::Move(value);
        *changed = true;
        *effect_shape_changed = true;
    } else if let Some(result) = single_result(function, id) {
        values.insert(key, result);
    }
}

fn invalidate_memory_values(
    fields: &mut SmallMap<FieldKey, ValueId>,
    statics: &mut SmallMap<StaticFieldKey, ValueId>,
    cells: &mut SmallMap<ValueId, ValueId>,
    modules: &mut SmallMap<ModuleKey, ValueId>,
    lists: &mut SmallMap<SeqReadKey, ValueId>,
    maps: &mut SmallMap<SeqReadKey, ValueId>,
) {
    fields.clear();
    statics.clear();
    cells.clear();
    modules.clear();
    lists.clear();
    maps.clear();
}

fn clear_last_stores(
    fields: &mut SmallMap<FieldKey, InstId>,
    statics: &mut SmallMap<StaticFieldKey, InstId>,
    cells: &mut SmallMap<ValueId, InstId>,
    modules: &mut SmallMap<ModuleKey, InstId>,
) {
    fields.clear();
    statics.clear();
    cells.clear();
    modules.clear();
}

/// Cheap CFG cleanup: bounded jump threading, switch cleanup and unreachable
/// block compaction. Blocks keep stable IDs; unreachable blocks become a single
/// `Unreachable` terminator instead of forcing global ID renumbering.
#[derive(Default)]
pub struct ControlFlowCleanup;

impl FunctionOptimization for ControlFlowCleanup {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let mut changed = false;

        for block_ix in 0..function.blocks.len() {
            let Some(id) = function.blocks[block_ix].insts.last().copied() else {
                continue;
            };
            let old = function.nodes[id.0 as usize].kind.clone();
            if let Some(new_kind) = simplify_terminator(function, old) {
                function.nodes[id.0 as usize].kind = new_kind;
                changed = true;
            }
        }

        let reachable = compute_reachable(function);
        let mut compacted = false;

        for block_ix in 0..function.blocks.len() {
            if reachable.get(block_ix).copied().unwrap_or(false) {
                continue;
            }

            let already_unreachable = function.blocks[block_ix].insts.len() == 1
                && matches!(
                    &function.nodes[function.blocks[block_ix].insts[0].0 as usize].kind,
                    Inst::Unreachable
                );
            if already_unreachable {
                continue;
            }

            let source = function.blocks[block_ix]
                .insts
                .first()
                .and_then(|id| function.node(*id))
                .and_then(|node| node.source);
            let id = InstId(function.nodes.len() as u32);
            function.nodes.push(Node {
                id,
                kind: Inst::Unreachable,
                results: SmallVec::new(),
                effect_in: Some(function.blocks[block_ix].effect),
                effect_out: None,
                source,
            });
            function.blocks[block_ix].insts.clear();
            function.blocks[block_ix].insts.push(id);
            compacted = true;
        }

        if compacted {
            changed = true;
        }

        #[cfg(debug_assertions)]
        debug_assert_reachable_block_param_uses(function, &reachable);

        if changed {
            let live = live_node_bitmap(function);
            function
                .profiles
                .numeric_sites
                .retain(|id, _| live.get(id.0 as usize).copied().unwrap_or(false));
            function.profiles.block_counters.retain(|block, _| {
                reachable
                    .get(block.0 as usize)
                    .copied()
                    .unwrap_or(false)
            });

            let mut live_sites: HashSet<SiteId> = HashSet::default();
            for block in &function.blocks {
                for id in block.insts.iter().copied() {
                    match &function.nodes[id.0 as usize].kind {
                        Inst::Invoke { site, .. } | Inst::InvokeSuper { site, .. } => {
                            live_sites.insert(*site);
                        }
                        _ => {}
                    }
                }
            }
            function
                .profiles
                .call_sites
                .retain(|site, _| live_sites.contains(site));
        }

        changed
    }
}

#[cfg(debug_assertions)]
fn debug_assert_reachable_block_param_uses(function: &Function, reachable: &[bool]) {
    for (block_index, block) in function.blocks.iter().enumerate() {
        if !reachable.get(block_index).copied().unwrap_or(false) {
            continue;
        }
        for &inst in &block.insts {
            let Some(node) = function.node(inst) else {
                continue;
            };
            for operand in node.kind.operands() {
                let Some(value) = function.value(operand) else {
                    continue;
                };
                let ValueDef::BlockParam(owner, _) = value.def else {
                    continue;
                };
                debug_assert!(
                    reachable.get(owner.0 as usize).copied().unwrap_or(false),
                    "reachable block {:?} uses {:?}, a block parameter owned by unreachable block {:?}",
                    block.id,
                    operand,
                    owner,
                );
            }
        }
    }
}

fn simplify_terminator(function: &Function, kind: Inst) -> Option<Inst> {
    match kind {
        Inst::Jump { mut edge } => {
            if thread_edge(function, &mut edge) {
                Some(Inst::Jump { edge })
            } else {
                None
            }
        }
        Inst::Branch {
            cond,
            mut then_edge,
            mut else_edge,
        } => {
            let mut changed = thread_edge(function, &mut then_edge);
            changed |= thread_edge(function, &mut else_edge);
            if same_edge_payload(&then_edge, &else_edge) {
                return Some(Inst::Jump { edge: then_edge });
            }
            changed.then_some(Inst::Branch {
                cond,
                then_edge,
                else_edge,
            })
        }
        Inst::Switch {
            tag,
            mut default_edge,
            mut cases,
        } => {
            let mut changed = thread_edge(function, &mut default_edge);
            for case in &mut cases {
                changed |= thread_edge(function, &mut case.edge);
            }

            let old_len = cases.len();
            let mut seen = HashSet::with_capacity_and_hasher_in(cases.len(), Default::default(), Default::default());
            cases.retain(|case| {
                seen.insert(case.value) && !same_edge_payload(&case.edge, &default_edge)
            });
            changed |= cases.len() != old_len;

            if cases.is_empty() {
                return Some(Inst::Jump { edge: default_edge });
            }

            changed.then_some(Inst::Switch {
                tag,
                default_edge,
                cases,
            })
        }
        _ => None,
    }
}

fn thread_edge(function: &Function, edge: &mut Edge) -> bool {
    let original = edge.clone();
    let mut candidate = edge.clone();
    let incoming_effect = edge.effect;
    let mut seen = Vec::<BlockId>::with_capacity(8);
    let mut changed = false;

    for _ in 0..8 {
        if seen.contains(&candidate.target) {
            return false;
        }
        seen.push(candidate.target);

        let Some(next) = thread_edge_once(function, &candidate, incoming_effect) else {
            break;
        };
        candidate = next;
        changed = true;
    }

    if changed
        && (candidate.target != original.target || candidate.args != original.args)
    {
        *edge = candidate;
        true
    } else {
        false
    }
}

fn thread_edge_once(function: &Function, incoming: &Edge, effect: crate::napalm_ir::EffectId) -> Option<Edge> {
    if incoming.target == function.entry {
        return None;
    }
    let block = function.block(incoming.target)?;
    if block.insts.len() != 1 {
        return None;
    }
    let node = function.node(block.insts[0])?;
    let Inst::Jump { edge: outgoing } = &node.kind else {
        return None;
    };
    // Bypassing the block only remaps its parameters inside its own Jump. If a
    // block it dominates also reads them (e.g. the header of `while (true)`
    // once its constant branch has folded), the bypass would leave those reads
    // without a definition.
    if !block.params.is_empty() && block_params_used_elsewhere(function, block.id) {
        return None;
    }

    let mut args = outgoing.args.clone();
    for arg in &mut args {
        let Some(value) = function.value(*arg) else {
            continue;
        };
        let ValueDef::BlockParam(owner, index) = value.def else {
            continue;
        };
        if owner == block.id {
            *arg = *incoming.args.get(index as usize)?;
        }
    }

    Some(Edge {
        target: outgoing.target,
        args,
        effect,
    })
}

fn block_params_used_elsewhere(function: &Function, owner: BlockId) -> bool {
    function
        .blocks
        .iter()
        .filter(|block| block.id != owner)
        .flat_map(|block| block.insts.iter())
        .filter_map(|&inst| function.node(inst))
        .any(|node| {
            node.kind.operands().into_iter().any(|operand| {
                function
                    .value(operand)
                    .is_some_and(|value| matches!(value.def, ValueDef::BlockParam(block, _) if block == owner))
            })
        })
}

fn compute_reachable(function: &Function) -> Vec<bool> {
    let mut reachable = crate::scratch_vec![false; function.blocks.len()];
    let mut exceptional_successors = crate::scratch_vec![Vec::<BlockId>::new(); function.blocks.len()];
    for region in &function.exception_regions {
        for &protected in &region.protected_blocks {
            if let Some(successors) = exceptional_successors.get_mut(protected.0 as usize) {
                if !successors.contains(&region.handler) {
                    successors.push(region.handler);
                }
            }
        }
    }

    let mut stack = Vec::new();
    if (function.entry.0 as usize) < reachable.len() {
        stack.push(function.entry);
    }

    while let Some(block_id) = stack.pop() {
        let block_ix = block_id.0 as usize;
        if block_ix >= reachable.len() || reachable[block_ix] {
            continue;
        }
        reachable[block_ix] = true;

        let Some(block) = function.block(block_id) else {
            continue;
        };
        let Some(term) = block.insts.last().and_then(|id| function.node(*id)) else {
            continue;
        };
        for edge in term.kind.edges() {
            let target_ix = edge.target.0 as usize;
            if target_ix < reachable.len() && !reachable[target_ix] {
                stack.push(edge.target);
            }
        }
        for &handler in &exceptional_successors[block_ix] {
            let target_ix = handler.0 as usize;
            if target_ix < reachable.len() && !reachable[target_ix] {
                stack.push(handler);
            }
        }
    }

    reachable
}

fn live_node_bitmap(function: &Function) -> Vec<bool> {
    let mut live = crate::scratch_vec![false; function.nodes.len()];
    for block in &function.blocks {
        for id in block.insts.iter().copied() {
            if let Some(slot) = live.get_mut(id.0 as usize) {
                *slot = true;
            }
        }
    }
    live
}

/// Global copy propagation / RAUW for `Move`.
///
/// This is linear in the number of live operands plus values. It canonicalizes
/// complete move chains, rewrites normal operands *and deoptimization snapshots*,
/// then detaches the redundant move instructions.
#[derive(Default)]
pub struct CopyPropagation;

impl FunctionOptimization for CopyPropagation {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        let value_count = function.values.len();
        if value_count == 0 {
            return false;
        }

        let mut alias: Vec<ValueId> = (0..value_count)
            .map(|index| ValueId(index as u32))
            .collect();
        let live = live_instruction_ids(function);

        for id in live.iter().copied() {
            let node = &function.nodes[id.0 as usize];
            let Inst::Move(source) = &node.kind else {
                continue;
            };
            let [result] = node.results.as_slice() else {
                continue;
            };
            if can_substitute(function, *source, *result) {
                alias[result.0 as usize] = *source;
            }
        }

        compress_aliases(&mut alias);

        // A block parameter fed by the same SSA value on every reachable edge is
        // an identity phi. Self-fed backedges are ignored, which also catches the
        // common loop-invariant parameter pattern.
        let reachable = compute_reachable(function);
        let mut candidate = crate::scratch_vec![None; value_count];
        let mut conflict = crate::scratch_vec![false; value_count];
        for _ in 0..4 {
            candidate.fill(None);
            conflict.fill(false);

            for (block_ix, block) in function.blocks.iter().enumerate() {
                if !reachable.get(block_ix).copied().unwrap_or(false) {
                    continue;
                }
                for id in block.insts.iter().copied() {
                    for edge in function.nodes[id.0 as usize].kind.edges() {
                        let Some(target) = function.block(edge.target) else {
                            continue;
                        };
                        for (&param, &arg) in target.params.iter().zip(&edge.args) {
                            let p = param.0 as usize;
                            if p >= value_count || conflict[p] {
                                continue;
                            }
                            let arg = canonical_alias(&alias, arg);
                            if arg == param {
                                continue;
                            }
                            match candidate[p] {
                                None => candidate[p] = Some(arg),
                                Some(previous) if previous == arg => {}
                                Some(_) => conflict[p] = true,
                            }
                        }
                    }
                }
            }

            let mut added = false;
            for index in 0..value_count {
                if conflict[index] || alias[index] != ValueId(index as u32) {
                    continue;
                }
                let Some(source) = candidate[index] else {
                    continue;
                };
                let result = ValueId(index as u32);
                if matches!(function.values[index].def, ValueDef::BlockParam(_, _))
                    && can_eliminate_identity_block_param(function, source, result)
                {
                    alias[index] = source;
                    added = true;
                }
            }
            if !added {
                break;
            }
            compress_aliases(&mut alias);
        }

        compress_aliases(&mut alias);
        let mut changed = false;

        for id in live.iter().copied() {
            let node = &mut function.nodes[id.0 as usize];
            node.kind.for_each_operand_mut(|operand| {
                let index = operand.0 as usize;
                let canonical = alias.get(index).copied().unwrap_or(*operand);
                if canonical != *operand {
                    *operand = canonical;
                    changed = true;
                }
            });
        }

        for deopt in &mut function.deopts {
            for slot in &mut deopt.snapshot.slots {
                let canonical = alias
                    .get(slot.value.0 as usize)
                    .copied()
                    .unwrap_or(slot.value);
                if canonical != slot.value {
                    slot.value = canonical;
                    changed = true;
                }
            }
            for frame in &mut deopt.snapshot.inlined_frames {
                for slot in &mut frame.slots {
                    let canonical = alias
                        .get(slot.value.0 as usize)
                        .copied()
                        .unwrap_or(slot.value);
                    if canonical != slot.value {
                        slot.value = canonical;
                        changed = true;
                    }
                }
            }
        }

        let mut removable = crate::scratch_vec![false; function.nodes.len()];
        for id in live {
            let node = &function.nodes[id.0 as usize];
            if !matches!(&node.kind, Inst::Move(_)) {
                continue;
            }
            let [result] = node.results.as_slice() else {
                continue;
            };
            if alias
                .get(result.0 as usize)
                .copied()
                .unwrap_or(*result)
                != *result
            {
                removable[id.0 as usize] = true;
            }
        }

        if removable.iter().any(|removed| *removed) {
            for block in &mut function.blocks {
                block.insts.retain(|id| !removable[id.0 as usize]);
            }
            function
                .profiles
                .numeric_sites
                .retain(|id, _| !removable.get(id.0 as usize).copied().unwrap_or(false));
            changed = true;
        }

        changed
    }
}

/// Returns whether an identity block parameter can be replaced globally by its
/// incoming SSA value without making a later CFG rewrite invalidate dominance.
///
/// A block parameter owned by an intermediate predecessor is only available after
/// entering that predecessor. Copying it into a successor is valid while that
/// predecessor remains on every path, but `ControlFlowCleanup` may subsequently
/// thread the predecessor away. The replacement would then leave uses referring
/// to a value defined in an unreachable block. Entry parameters are stable because
/// the entry block is never bypassed; instruction results are handled by the normal
/// substitution/type checks below.
fn can_eliminate_identity_block_param(
    function: &Function,
    source: ValueId,
    result: ValueId,
) -> bool {
    if !can_substitute(function, source, result) {
        return false;
    }

    let Some(source_value) = function.value(source) else {
        return false;
    };
    match source_value.def {
        ValueDef::BlockParam(owner, _) => owner == function.entry,
        ValueDef::InstResult(_, _) | ValueDef::CaptureParam(_) => true,
    }
}

fn can_substitute(function: &Function, source: ValueId, result: ValueId) -> bool {
    let Some(source_ty) = function.value(source).map(|value| &value.ty) else {
        return false;
    };
    let Some(result_ty) = function.value(result).map(|value| &value.ty) else {
        return false;
    };

    if source_ty == result_ty {
        return true;
    }
    if source_ty.is_internal_representation() || result_ty.is_internal_representation() {
        return false;
    }
    result_ty.accepts(source_ty)
}

fn compress_aliases(alias: &mut [ValueId]) {
    for index in 0..alias.len() {
        let value = ValueId(index as u32);
        let canonical = canonical_alias(alias, value);
        alias[index] = canonical;
    }
}

fn canonical_alias(alias: &[ValueId], start: ValueId) -> ValueId {
    let mut current = start;
    for _ in 0..=alias.len() {
        let Some(next) = alias.get(current.0 as usize).copied() else {
            return current;
        };
        if next == current {
            return current;
        }
        current = next;
    }
    start
}

/// Cascading dead-code elimination for effect-free SSA producers.
///
/// Uses in deoptimization snapshots are roots. Removing one dead instruction
/// decrements the use counts of its operands and can immediately make its
/// producers dead, so a whole chain disappears in one linear worklist pass.
#[derive(Default)]
pub struct DeadCodeElimination;

impl FunctionOptimization for DeadCodeElimination {
    fn optimize_function(&mut self, function: &mut Function) -> bool {
        if function.nodes.is_empty() {
            return false;
        }

        let arena = crate::napalm_arena::bump();
        let live = arena.alloc_slice_fill_copy(function.nodes.len(), false);
        let uses = arena.alloc_slice_fill_copy(function.values.len(), 0usize);

        for block in &function.blocks {
            for id in block.insts.iter().copied() {
                live[id.0 as usize] = true;
                for operand in function.nodes[id.0 as usize].kind.operands() {
                    if let Some(count) = uses.get_mut(operand.0 as usize) {
                        *count += 1;
                    }
                }
            }
        }

        // Deopt state is semantically observable on bailout and must keep its
        // referenced SSA values alive.
        for deopt in &function.deopts {
            for slot in &deopt.snapshot.slots {
                if let Some(count) = uses.get_mut(slot.value.0 as usize) {
                    *count += 1;
                }
            }
            for frame in &deopt.snapshot.inlined_frames {
                for slot in &frame.slots {
                    if let Some(count) = uses.get_mut(slot.value.0 as usize) {
                        *count += 1;
                    }
                }
            }
        }

        let mut worklist = BumpVec::new_in(&arena);
        for id in live_instruction_ids(function) {
            if dce_candidate(function, id, &uses) {
                worklist.push(id);
            }
        }

        let mut changed = false;

        while let Some(id) = worklist.pop() {
            let index = id.0 as usize;
            if !live.get(index).copied().unwrap_or(false)
                || !dce_candidate(function, id, &uses)
            {
                continue;
            }

            live[index] = false;
            changed = true;

            let operands = function.nodes[index].kind.operands();
            for operand in operands {
                let operand_index = operand.0 as usize;
                let Some(count) = uses.get_mut(operand_index) else {
                    continue;
                };
                debug_assert!(*count > 0, "SSA use count underflow for {operand:?}");
                if *count == 0 {
                    continue;
                }
                *count -= 1;

                if *count != 0 {
                    continue;
                }

                let Some(ValueDef::InstResult(producer, _)) =
                    function.value(operand).map(|value| value.def)
                else {
                    continue;
                };

                if live
                    .get(producer.0 as usize)
                    .copied()
                    .unwrap_or(false)
                    && dce_candidate(function, producer, &uses)
                {
                    worklist.push(producer);
                }
            }
        }

        if !changed {
            return false;
        }

        for block in &mut function.blocks {
            block
                .insts
                .retain(|id| live.get(id.0 as usize).copied().unwrap_or(false));
        }

        function
            .profiles
            .numeric_sites
            .retain(|id, _| live.get(id.0 as usize).copied().unwrap_or(false));

        true
    }
}

fn dce_candidate(function: &Function, id: InstId, uses: &[usize]) -> bool {
    let Some(node) = function.node(id) else {
        return false;
    };

    if node.kind.is_terminator()
        || !matches!(node.kind.effect_behavior(), EffectBehavior::None)
        || node.results.is_empty()
    {
        return false;
    }

    node.results.iter().all(|value| {
        uses.get(value.0 as usize)
            .copied()
            .unwrap_or(usize::MAX)
            == 0
    })
}

fn live_instruction_ids(function: &Function) -> Vec<InstId> {
    let capacity = function
        .blocks
        .iter()
        .map(|block| block.insts.len())
        .sum();
    let mut ids = Vec::with_capacity(capacity);

    for block in &function.blocks {
        ids.extend_from_slice(&block.insts);
    }

    ids
}

#[cfg(test)]
mod sound_type_boundary_tests {
    use std::vec::Vec;
    use super::*;
    use crate::napalm_ir::{Builder, FunctionKind, InterfaceFieldType, Program};

    fn bind(builder: &mut Builder<'_>, value: ValueId, expected: Type) -> ValueId {
        builder.emit1(
            Inst::BindInterface {
                value,
                expected: expected.clone(),
                layout: None,
            },
            expected,
        )
    }

    fn is_check(function: &Function, value: ValueId) -> bool {
        let ValueDef::InstResult(inst, _) = function.value(value).unwrap().def else {
            panic!("expected instruction result");
        };
        matches!(&function.node(inst).unwrap().kind, Inst::BindInterface { .. })
    }

    fn is_move(function: &Function, value: ValueId) -> bool {
        let ValueDef::InstResult(inst, _) = function.value(value).unwrap().def else {
            panic!("expected instruction result");
        };
        matches!(&function.node(inst).unwrap().kind, Inst::Move(_))
    }

    #[test]
    fn dynamic_entry_keeps_first_scalar_check_even_when_hir_type_is_number() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "typed_entry",
            FunctionKind::Closure, vec![Type::Num], Type::Num);
        let unknown = builder.param(0);
        let first = bind(&mut builder, unknown, Type::Num);
        let repeated = bind(&mut builder, first, Type::Num);
        builder.ret(repeated);
        let function_id = builder.finish();
        let function = &mut program.functions[function_id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_check(function, first));
        assert!(is_move(function, repeated));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn same_dynamic_ssa_word_is_checked_only_once() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "same_value",
            FunctionKind::Closure, vec![Type::Top], Type::Num);
        let incoming = builder.param(0);
        let first = bind(&mut builder, incoming, Type::Num);
        let repeated = bind(&mut builder, incoming, Type::Num);
        builder.ret(repeated);
        let function_id = builder.finish();
        let function = &mut program.functions[function_id.0 as usize];
        assert!(!ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(DominatingContractElimination.optimize_function(function));
        assert!(is_check(function, first));
        assert!(is_move(function, repeated));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn persistent_contract_is_installed_once_but_different_contract_is_preserved() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "persistent",
            FunctionKind::Closure, vec![Type::Top], Type::Top);
        let incoming = builder.param(0);
        let record = Type::Record(vec![InterfaceFieldType {
            name: "x".into(), ty: Type::Num, optional: false, readonly: false,
        }]);
        let other = Type::Record(vec![InterfaceFieldType {
            name: "y".into(), ty: Type::Bool, optional: false, readonly: false,
        }]);
        let first = bind(&mut builder, incoming, record.clone());
        let repeated = bind(&mut builder, first, record);
        let different = bind(&mut builder, repeated, other);
        builder.ret(different);
        let function_id = builder.finish();
        let function = &mut program.functions[function_id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_check(function, first));
        assert!(is_move(function, repeated));
        assert!(is_check(function, different));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn diamond_requires_checks_on_every_predecessor() {
        for both_checked in [false, true] {
            let mut program = Program::new();
            let module = program.add_module("boundary", 0);
            let mut builder = Builder::new(&mut program, module, "diamond",
                FunctionKind::Closure, vec![Type::Bool, Type::Top], Type::Num);
            let condition = builder.param(0);
            let incoming = builder.param(1);
            let left = builder.new_block(&[]);
            let right = builder.new_block(&[]);
            let join = builder.new_block(&[]);
            builder.branch(condition, left, vec![], right, vec![]);
            builder.position_at(left);
            let _left_bound = bind(&mut builder, incoming, Type::Num);
            builder.jump(join, vec![]);
            builder.position_at(right);
            if both_checked {
                let _right_bound = bind(&mut builder, incoming, Type::Num);
            }
            builder.jump(join, vec![]);
            builder.position_at(join);
            let after_join = bind(&mut builder, incoming, Type::Num);
            builder.ret(after_join);
            let id = builder.finish();
            let function = &mut program.functions[id.0 as usize];
            let changed = DominatingContractElimination.optimize_function(function);
            assert_eq!(changed, both_checked);
            assert_eq!(is_move(function, after_join), both_checked);
            crate::napalm_ir::verify_function(function).unwrap();
        }
    }

    #[test]
    fn merging_checked_values_preserves_proof_across_block_parameters() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "phi",
            FunctionKind::Closure, vec![Type::Bool, Type::Top, Type::Top], Type::Num);
        let condition = builder.param(0);
        let first = builder.param(1);
        let second = builder.param(2);
        let left = builder.new_block(&[]);
        let right = builder.new_block(&[]);
        let join = builder.new_block(&[Type::Num]);
        builder.branch(condition, left, vec![], right, vec![]);
        builder.position_at(left);
        let validated_left = bind(&mut builder, first, Type::Num);
        builder.jump(join, vec![validated_left]);
        builder.position_at(right);
        let validated_right = bind(&mut builder, second, Type::Num);
        builder.jump(join, vec![validated_right]);
        builder.position_at(join);
        let phi = builder.block_param(join, 0);
        let redundant = bind(&mut builder, phi, Type::Num);
        builder.ret(redundant);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_move(function, redundant));
        assert!(is_check(function, validated_left));
        assert!(is_check(function, validated_right));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn loop_carried_phi_proof_requires_a_checked_entry_edge() {
        for entry_checked in [false, true] {
            let mut program = Program::new();
            let module = program.add_module("boundary", 0);
            let mut builder = Builder::new(&mut program, module, "loop",
                FunctionKind::Closure, vec![Type::Bool, Type::Top], Type::Num);
            let condition = builder.param(0);
            let dynamic = builder.param(1);
            let header = builder.new_block(&[Type::Top]);
            let exit = builder.new_block(&[Type::Num]);
            let initial = if entry_checked {
                bind(&mut builder, dynamic, Type::Num)
            } else {
                dynamic
            };
            builder.jump(header, vec![initial]);
            builder.position_at(header);
            let phi = builder.block_param(header, 0);
            let checked = bind(&mut builder, phi, Type::Num);
            builder.branch(condition, header, vec![checked], exit, vec![checked]);
            builder.position_at(exit);
            builder.ret(builder.block_param(exit, 0));
            let id = builder.finish();
            let function = &mut program.functions[id.0 as usize];
            let changed = ProvenTypeBoundaryElimination.optimize_function(function);
            assert_eq!(changed, entry_checked);
            assert_eq!(is_move(function, checked), entry_checked);
            crate::napalm_ir::verify_function(function).unwrap();
        }
    }

    #[test]
    fn exception_handler_does_not_inherit_validated_contracts() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "catch",
            FunctionKind::Closure, vec![Type::Top], Type::Num);
        let dynamic = builder.param(0);
        let protected = builder.new_block(&[]);
        let handler = builder.new_block(&[Type::Top]);
        builder.jump(protected, vec![]);
        builder.position_at(protected);
        let first = bind(&mut builder, dynamic, Type::Num);
        builder.ret(first);
        builder.position_at(handler);
        let error = builder.block_param(handler, 0);
        let checked = bind(&mut builder, dynamic, Type::Num);
        builder.ret(checked);
        builder.add_exception_region(vec![protected], handler, error, 0);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(!ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(!DominatingContractElimination.optimize_function(function));
        assert!(is_check(function, checked));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn scalar_union_reuses_a_checked_scalar_without_skipping_the_first_boundary() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "scalar_union",
            FunctionKind::Closure, vec![Type::Top], Type::Top);
        let dynamic = builder.param(0);
        let first = bind(&mut builder, dynamic, Type::Num);
        let union = Type::Union(vec![Type::Num, Type::Null]);
        let redundant = bind(&mut builder, first, union);
        builder.ret(redundant);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_check(function, first));
        assert!(is_move(function, redundant));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn mutable_contract_union_is_not_assumed_idempotent() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "contract_union",
            FunctionKind::Closure, vec![Type::Top], Type::Top);
        let dynamic = builder.param(0);
        let record = Type::Record(vec![InterfaceFieldType {
            name: "value".into(), ty: Type::Num, optional: false, readonly: false,
        }]);
        let union = Type::Union(vec![record, Type::Null]);
        let first = bind(&mut builder, dynamic, union.clone());
        let second = bind(&mut builder, first, union);
        builder.ret(second);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(!ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(!DominatingContractElimination.optimize_function(function));
        assert!(is_check(function, first));
        assert!(is_check(function, second));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn internal_int32_is_not_a_tagged_number_proof() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "raw_int",
            FunctionKind::Closure, vec![], Type::Num);
        let internal = builder.const_i32(42);
        let checked = bind(&mut builder, internal, Type::Num);
        builder.ret(checked);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(!ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(!DominatingContractElimination.optimize_function(function));
        assert!(is_check(function, checked));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn shallow_list_checks_do_not_replace_element_contract_installation() {
        let shallow = Type::List(None);
        let any = Type::List(Some(Box::new(Type::Top)));
        let numbers = Type::List(Some(Box::new(Type::Num)));

        assert!(boundary_contract_implies(&shallow, &any));
        assert!(boundary_contract_implies(&shallow, &numbers));
        assert!(!boundary_contract_implies(&any, &shallow));
        assert!(!boundary_contract_implies(&numbers, &shallow));
        assert!(!boundary_contract_implies(&any, &numbers));
        assert!(!boundary_contract_implies(&numbers, &any));
    }

    #[test]
    fn comparison_result_is_a_tagged_bool_and_proves_a_bool_boundary() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "comparison",
            FunctionKind::Closure, vec![], Type::Bool);
        let lhs = builder.const_i32(2);
        let rhs = builder.const_i32(3);
        let compared = builder.emit1(
            Inst::CmpInt { kind: CmpKind::Lt, left: lhs, right: rhs }, Type::Bool);
        let redundant = bind(&mut builder, compared, Type::Bool);
        builder.ret(redundant);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_move(function, redundant));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn float_comparison_result_proves_bool_boundary() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "float_comparison",
            FunctionKind::Closure, vec![], Type::Bool);
        let lhs_num = builder.const_num(2.0);
        let rhs_num = builder.const_num(3.0);
        let lhs = builder.emit1(Inst::NumToF64 { value: lhs_num }, Type::F64);
        let rhs = builder.emit1(Inst::NumToF64 { value: rhs_num }, Type::F64);
        let compared = builder.emit1(
            Inst::CmpF64 { kind: CmpKind::Lt, left: lhs, right: rhs }, Type::Bool);
        let redundant = bind(&mut builder, compared, Type::Bool);
        builder.ret(redundant);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_move(function, redundant));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn reference_equality_result_proves_bool_boundary() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "reference_equality",
            FunctionKind::Closure, vec![], Type::Bool);
        let lhs = builder.const_null();
        let rhs = builder.const_null();
        let compared = builder.emit1(Inst::RefEq { left: lhs, right: rhs }, Type::Bool);
        let redundant = bind(&mut builder, compared, Type::Bool);
        builder.ret(redundant);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_move(function, redundant));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn unreachable_predecessor_cannot_erase_reachable_phi_proof() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "dead_predecessor",
            FunctionKind::Closure, vec![Type::Top], Type::Num);
        let dynamic = builder.param(0);
        let join = builder.new_block(&[Type::Top]);
        let dead = builder.new_block(&[]);
        let checked = bind(&mut builder, dynamic, Type::Num);
        builder.jump(join, vec![checked]);
        builder.position_at(dead);
        builder.jump(join, vec![dynamic]);
        builder.position_at(join);
        let incoming = builder.block_param(join, 0);
        let repeated = bind(&mut builder, incoming, Type::Num);
        builder.ret(repeated);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(is_check(function, checked));
        assert!(is_move(function, repeated));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn first_list_any_contract_cannot_be_skipped_after_list_number_contract() {
        let mut program = Program::new();
        let module = program.add_module("boundary", 0);
        let mut builder = Builder::new(&mut program, module, "invariant_list",
            FunctionKind::Closure, vec![Type::Top], Type::Top);
        let dynamic = builder.param(0);
        let numeric_type = Type::List(Some(Box::new(Type::Num)));
        let any_type = Type::List(Some(Box::new(Type::Top)));
        let numeric = bind(&mut builder, dynamic, numeric_type);
        let any = bind(&mut builder, numeric, any_type);
        builder.ret(any);
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(!ProvenTypeBoundaryElimination.optimize_function(function));
        assert!(!DominatingContractElimination.optimize_function(function));
        assert!(is_check(function, numeric));
        assert!(is_check(function, any));
        crate::napalm_ir::verify_function(function).unwrap();
    }

}

#[cfg(test)]
mod typed_object_tests {
    use std::vec::Vec;
    use super::*;
    use crate::napalm_ir::{Builder, FunctionKind, InterfaceFieldType, Program};

    #[test]
    fn dominator_cse_does_not_leak_sibling_bindings() {
        let mut program = Program::new();
        let module = program.add_module("cse", 0);
        let mut builder = Builder::new(&mut program, module, "diamond",
            FunctionKind::Closure, vec![Type::Bool, Type::Int32, Type::Int32], Type::Int32);
        let condition = builder.param(0);
        let lhs = builder.param(1);
        let rhs = builder.param(2);
        let left = builder.new_block(&[]);
        let right = builder.new_block(&[]);
        let join = builder.new_block(&[Type::Int32]);
        builder.branch(condition, left, vec![], right, vec![]);
        let expression = Inst::IntBin { op: IntBinOp::Add, left: lhs, right: rhs };
        builder.position_at(left);
        let first = builder.emit1(expression.clone(), Type::Int32);
        let duplicate = builder.emit1(expression.clone(), Type::Int32);
        builder.jump(join, vec![duplicate]);
        builder.position_at(right);
        let sibling = builder.emit1(expression, Type::Int32);
        builder.jump(join, vec![sibling]);
        builder.position_at(join);
        builder.ret(builder.block_param(join, 0));
        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];
        assert!(DominatorCSE.optimize_function(function));
        let kind = |value| {
            let ValueDef::InstResult(id, _) = function.value(value).unwrap().def else { panic!() };
            &function.nodes[id.0 as usize].kind
        };
        assert!(matches!(kind(duplicate), Inst::Move(value) if *value == first));
        assert!(matches!(kind(sibling), Inst::IntBin { .. }));
        crate::napalm_ir::verify_function(function).unwrap();
    }

    #[test]
    fn closed_required_record_has_constant_map_length() {
        let mut program = Program::new();
        let module = program.add_module("typed", 0);
        let record = Type::Record(vec![
            InterfaceFieldType {
                name: "x".into(),
                ty: Type::Num,
                optional: false,
                readonly: false,
            },
            InterfaceFieldType {
                name: "payload".into(),
                ty: Type::Top,
                optional: false,
                readonly: false,
            },
        ]);
        let mut builder = Builder::new(
            &mut program,
            module,
            "len",
            FunctionKind::Closure,
            vec![record],
            Type::Int32,
        );
        let map = builder.param(0);
        let x = builder.const_string("x");
        let payload = builder.const_string("payload");
        builder.emit1(Inst::MapGet { map, key: x }, Type::Num);
        let first_len = builder.emit1(Inst::MapLen { map }, Type::Int32);
        // Exercise both a following effectful read and a CFG edge after a
        // folded read: neither may retain the removed effect token.
        builder.emit1(Inst::MapGet { map, key: payload }, Type::Top);
        let len = builder.emit1(Inst::MapLen { map }, Type::Int32);
        let next = builder.new_block(&[Type::Int32]);
        builder.jump(next, vec![len]);
        builder.position_at(next);
        let result = builder.block_param(next, 0);
        builder.ret(result);
        let function_id = builder.finish();

        for pass in [&mut ConstantFold as &mut dyn FunctionOptimization, &mut FastLocalSimplify] {
            let mut function = program.functions[function_id.0 as usize].clone();
            crate::napalm_ir::verify_function(&function).unwrap();
            assert!(pass.optimize_function(&mut function));
            for value in [first_len, len] {
                // Local CSE may reuse the first constant through a Move.
                assert!(matches!(
                    resolve_constant(&function, value, 0),
                    Some(Constant::Int32(2))
                ));
            }
            crate::napalm_ir::verify_function(&function).unwrap();
        }
    }

    #[test]
    fn optional_record_field_prevents_constant_map_length() {
        let mut program = Program::new();
        let module = program.add_module("typed", 0);
        let record = Type::Record(vec![InterfaceFieldType {
            name: "x".into(),
            ty: Type::Num,
            optional: true,
            readonly: false,
        }]);
        let mut builder = Builder::new(
            &mut program,
            module,
            "len",
            FunctionKind::Closure,
            vec![record],
            Type::Int32,
        );
        let map = builder.param(0);
        let len = builder.emit1(Inst::MapLen { map }, Type::Int32);
        builder.ret(len);
        let function_id = builder.finish();
        for pass in [&mut ConstantFold as &mut dyn FunctionOptimization, &mut FastLocalSimplify] {
            let mut function = program.functions[function_id.0 as usize].clone();
            pass.optimize_function(&mut function);
            let ValueDef::InstResult(inst, _) = function.value(len).unwrap().def else {
                panic!("MapLen result must stay instruction-backed");
            };
            assert!(matches!(
                function.node(inst).map(|node| &node.kind),
                Some(Inst::MapLen { .. })
            ));
            crate::napalm_ir::verify_function(&function).unwrap();
        }
    }

    #[test]
    fn auto_memoization_marks_recursive_scalar_function() {
        let mut program = Program::new();
        let module = program.add_module("memo", 0);
        let mut builder = Builder::new(
            &mut program,
            module,
            "countdown",
            FunctionKind::Closure,
            vec![Type::Int32],
            Type::Int32,
        );
        let function = builder.function_id();
        let n = builder.param(0);
        let zero = builder.const_i32(0);
        let done = builder.emit1(
            Inst::CmpInt { kind: CmpKind::Le, left: n, right: zero },
            Type::Bool,
        );
        let base = builder.new_block(&[]);
        let recurse = builder.new_block(&[]);
        builder.branch(done, base, vec![], recurse, vec![]);
        builder.position_at(base);
        builder.ret(zero);
        builder.position_at(recurse);
        let one = builder.const_i32(1);
        let next = builder.emit1(
            Inst::IntBin { op: IntBinOp::Sub, left: n, right: one },
            Type::Int32,
        );
        let result = builder.emit1(
            Inst::CallDirect {
                conv: crate::napalm_ir::CallConv::Napalm,
                callee: function,
                args: vec![next],
            },
            Type::Int32,
        );
        builder.ret(result);
        let id = builder.finish();

        assert!(AutoMemoization.optimize_program(&mut program));
        assert_eq!(program.functions[id.0 as usize].memoization, MemoizationKind::Recursive);
    }

    #[test]
    fn auto_memoization_recognizes_source_style_module_recursive_call() {
        let mut program = Program::new();
        let module = program.add_module("memo", 1);
        let slot = ModuleSlot(0);

        // The TypeScript frontend represents `function fibonacci` as an immutable
        // module binding containing a closure. Recursive source calls load that
        // binding and invoke the ordinary `call` method rather than emitting an
        // early CallDirect, so exercise that exact WIR shape here.
        let mut fib = Builder::new(
            &mut program,
            module,
            "fibonacci",
            FunctionKind::Closure,
            vec![Type::Int32],
            Type::Int32,
        );
        let fib_id = fib.function_id();
        let call = fib.intern_method("call", MethodKind::Method, 1);
        let n = fib.param(0);
        let zero = fib.const_i32(0);
        let done = fib.emit1(
            Inst::CmpInt { kind: CmpKind::Le, left: n, right: zero },
            Type::Bool,
        );
        let base = fib.new_block(&[]);
        let recurse = fib.new_block(&[]);
        fib.branch(done, base, vec![], recurse, vec![]);
        fib.position_at(base);
        fib.ret(zero);
        fib.position_at(recurse);
        let one = fib.const_i32(1);
        let next = fib.emit1(
            Inst::IntBin { op: IntBinOp::Sub, left: n, right: one },
            Type::Int32,
        );
        let closure = fib.emit1(
            Inst::LoadModuleVar { module, slot },
            Type::Closure(Some(fib_id)),
        );
        let result = fib.invoke_typed(closure, call, vec![next], Type::Int32);
        fib.ret(result);
        fib.finish();

        let mut init = Builder::new(
            &mut program,
            module,
            "<module>",
            FunctionKind::ModuleBody,
            vec![],
            Type::Null,
        );
        let closure = init.make_closure(fib_id, vec![]);
        init.emit0(Inst::StoreModuleVar { module, slot, value: closure });
        let null = init.const_null();
        init.ret(null);
        init.finish();

        assert!(AutoMemoization.optimize_program(&mut program));
        let fib_function = &program.functions[fib_id.0 as usize];
        assert_eq!(fib_function.memoization, MemoizationKind::Recursive);
        assert!(fib_function.blocks.iter().flat_map(|block| block.insts.iter()).any(|id| {
            matches!(
                &fib_function.nodes[id.0 as usize].kind,
                Inst::CallDirect { callee, .. } if *callee == fib_id
            )
        }));
    }

    #[test]
    fn auto_memoization_marks_nonrecursive_pure_function() {
        let mut program = Program::new();
        let module = program.add_module("memo", 0);
        let mut builder = Builder::new(
            &mut program,
            module,
            "square",
            FunctionKind::Closure,
            vec![Type::Int32],
            Type::Int32,
        );
        let n = builder.param(0);
        let result = builder.emit1(
            Inst::IntBin { op: IntBinOp::Mul, left: n, right: n },
            Type::Int32,
        );
        builder.ret(result);
        let id = builder.finish();

        assert!(AutoMemoization.optimize_program(&mut program));
        assert_eq!(program.functions[id.0 as usize].memoization, MemoizationKind::Pure);
    }

    #[test]
    fn auto_memoization_rejects_mutable_module_state() {
        let mut program = Program::new();
        let module = program.add_module("memo", 1);
        let mut builder = Builder::new(
            &mut program,
            module,
            "impure",
            FunctionKind::Closure,
            vec![Type::Int32],
            Type::Int32,
        );
        let n = builder.param(0);
        builder.emit0(Inst::StoreModuleVar {
            module,
            slot: ModuleSlot(0),
            value: n,
        });
        builder.ret(n);
        let id = builder.finish();

        let _ = AutoMemoization.optimize_program(&mut program);
        assert_eq!(program.functions[id.0 as usize].memoization, MemoizationKind::None);
    }


    #[test]
    fn copy_propagation_does_not_leave_block_param_from_threaded_bridge() {
        let mut program = Program::new();
        let module = program.add_module("copy_cfg", 0);
        let mut builder = Builder::new(
            &mut program,
            module,
            "bridge_phi",
            FunctionKind::Closure,
            vec![Type::Bool, Type::Num, Type::Num],
            Type::Num,
        );

        let condition = builder.param(0);
        let left_value = builder.param(1);
        let right_value = builder.param(2);
        let left = builder.new_block(&[]);
        let right = builder.new_block(&[]);
        let bridge = builder.new_block(&[Type::Num]);
        let join = builder.new_block(&[Type::Num]);

        builder.branch(condition, left, vec![], right, vec![]);

        builder.position_at(left);
        builder.jump(bridge, vec![left_value]);

        builder.position_at(right);
        builder.jump(bridge, vec![right_value]);

        builder.position_at(bridge);
        let bridge_param = builder.block_param(bridge, 0);
        builder.jump(join, vec![bridge_param]);

        builder.position_at(join);
        let join_param = builder.block_param(join, 0);
        builder.ret(join_param);

        let id = builder.finish();
        let function = &mut program.functions[id.0 as usize];

        // The bridge parameter has conflicting incoming values, while the join
        // parameter has the bridge parameter as its single incoming value. The old
        // copy propagation pass globally rewrote `join_param -> bridge_param`; CFG
        // cleanup then threaded `bridge` away and left the return using a value
        // defined in an unreachable block.
        let _ = CopyPropagation.optimize_function(function);
        assert!(ControlFlowCleanup.optimize_function(function));

        let join_block = function.block(join).expect("join block must remain live");
        let return_inst = *join_block.insts.last().expect("join block must terminate");
        let returned = match function.node(return_inst).map(|node| &node.kind) {
            Some(Inst::Return(value)) => *value,
            other => panic!("expected Return in join block, got {other:?}"),
        };

        assert_eq!(returned, join_param);
        assert_ne!(returned, bridge_param);
        assert!(matches!(
            function.value(returned).map(|value| value.def),
            Some(ValueDef::BlockParam(owner, _)) if owner == join
        ));
        crate::napalm_ir::verify_function(function).unwrap();
    }

}
