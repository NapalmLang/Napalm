//! LIR optimization passes (the analyses they use live in
//! `napalm_lir_optimizer.rs`).
//!
//! LIR only knows loads, stores, arithmetic, branches and calls, so these are
//! the optimizations decidable at that level, for every tier at once:
//! - `StackScalarReplacement`: escape analysis of stack slots; a slot whose
//!   address only feeds its own loads and stores becomes variables.
//! - `SsaConstruction`: variables become SSA values and block parameters.
//! - `Sccp`: sparse conditional constant propagation (constants through
//!   block parameters, edges that can never run dropped).
//! - `InstCombine`: constant folding, algebraic identities, immediate forms
//!   and bit-level boxing round trips (`unbox(box(x))`, boolean re-tests).
//! - `SelectSimplification`: zero tests, negations and nested selects folded
//!   into `select`/`brif` conditions; boolean selects become the boolean.
//! - `Reassociation`: chains of associative operations regrouped with their
//!   constants folded and loop-invariant operands first.
//! - `KnownBitsSimplification` / `DemandedBitsSimplification`: masks,
//!   extensions and comparisons decided by the bits a value can have, or the
//!   bits its users can observe.
//! - `AddressCanonicalization`: constant address arithmetic folded into the
//!   access offset; stack accesses relative to the slot start.
//! - `GlobalValueNumbering`: dominator-scoped CSE of pure instructions.
//! - `PartialRedundancyElimination`: an expression computed at a join that
//!   some predecessors already computed becomes a block parameter.
//! - `MemoryForwarding`: store-to-load and load-to-load forwarding along
//!   dominator paths of single-predecessor blocks, with dead and redundant
//!   store elimination inside a block.
//! - `GlobalMemoryForwarding`: the same across joins (block parameters) and
//!   loops (locations the loop never writes).
//! - `GlobalDeadStoreElimination`: stores overwritten on every path before
//!   anything may read them.
//! - `GuardFolding`: branches and comparisons decided by the truth of
//!   dominating branch conditions (any value, comparisons with constants).
//! - `SparseValueRangePropagation`: integer ranges from definitions and
//!   dominating branch conditions decide comparisons, branches and masks
//!   (repeated guards, bounds checks).
//! - `SimplifyCfg`: constant and same-target branches, jump threading and
//!   merging of single-predecessor blocks.
//! - `DeadCode`: unused side-effect-free instructions and block parameters.
//! - `AggressiveDeadCode`: everything not needed by an effect, including
//!   branches nothing depends on and dead cycles of block parameters.
//! - `LoopInvariantCodeMotion`, `InductionVariableSimplification`,
//!   `LoopStrengthReduction`: invariant code to preheaders, duplicate
//!   induction variables merged and extensions widened, multiplications of
//!   induction variables turned into additions.
//! - `ColdPropagation`: blocks reachable only from cold blocks are cold.
//!
//! Language-level optimizations (object escape analysis, guard semantics,
//! contracts, inlining) live in the front-end IRs; vectorization in the
//! backends.
//!
//! `NAPALM_LIR_OPT=0` skips the pipeline.

use crate::napalm_arena::ScratchVec as Vec;
use super::optimizer::*;
use super::*;
use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet};

/// Optimize one LIR function in place.
pub fn optimize(f: &mut Function) -> Result<(), String> {
    if !enabled() {
        return Ok(());
    }
    let scalar: [&dyn LirOptimization; 17] = [
        &Sccp, &InstCombine, &SelectSimplification, &Reassociation, &KnownBitsSimplification,
        &DemandedBitsSimplification, &AddressCanonicalization, &GlobalValueNumbering,
        &PartialRedundancyElimination, &MemoryForwarding, &GlobalMemoryForwarding, &GlobalDeadStoreElimination,
        &GuardFolding, &SparseValueRangePropagation, &SimplifyCfg, &DeadCode, &AggressiveDeadCode,
    ];
    let loops: [&dyn LirOptimization; 4] =
        [&LoopInvariantCodeMotion, &LoopScalarPromotion, &InductionVariableSimplification, &LoopStrengthReduction];
    let setup: [&dyn LirOptimization; 3] = [&StackScalarReplacement, &SsaConstruction, &AddressCanonicalization];
    let finish: [&dyn LirOptimization; 2] = [&ColdPropagation, &Compact];
    Optimize {
        phases: &[
            Phase { passes: &setup, max_rounds: 1, after_change: false },
            Phase { passes: &scalar, max_rounds: 2, after_change: false },
            Phase { passes: &loops, max_rounds: 1, after_change: false },
            Phase { passes: &scalar, max_rounds: 1, after_change: true },
            Phase { passes: &finish, max_rounds: 1, after_change: false },
        ],
        verify_each: cfg!(debug_assertions),
    }
    .run(f)
}

/// `function` through the pipeline. One the pipeline left invalid (a pass
/// bug) is used unoptimized instead, reported under `NAPALM_JIT_EVENTS`;
/// validation runs (`NAPALM_LIR_VERIFY=1`) and debug builds stop instead.
/// `NAPALM_LIR_DUMP=1` prints it before and after.
pub fn optimized(function: Function) -> Function {
    let dump = std::env::var_os("NAPALM_LIR_DUMP").is_some();
    if dump { eprintln!("[napalm-lir] before optimization:\n{function}"); }
    let mut optimized = function.clone();
    match optimize(&mut optimized) {
        Ok(()) => {
            if dump { eprintln!("[napalm-lir] after optimization:\n{optimized}"); }
            optimized
        }
        Err(error) => {
            assert!(std::env::var_os("NAPALM_LIR_VERIFY").is_none(), "LIR optimization failed: {error}");
            if std::env::var_os("NAPALM_JIT_EVENTS").is_some() {
                eprintln!("[napalm-lir] optimization of {} failed, using it unoptimized: {error}", function.name);
            }
            debug_assert!(false, "LIR optimization failed: {error}");
            function
        }
    }
}

fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NAPALM_LIR_OPT").ok().as_deref() != Some("0"))
}

// ============================================================================
// Shared helpers
// ============================================================================

#[derive(Clone, Copy, Debug, PartialEq)]
enum Const {
    Int(Type, i64),
    F64(u64),
}

fn const_data(constant: Const) -> InstData {
    match constant {
        Const::Int(ty, imm) => InstData::Iconst { ty, imm },
        Const::F64(bits) => InstData::F64const { bits },
    }
}

fn constant(f: &Function, defs: &[Option<Inst>], value: Value) -> Option<Const> {
    match &f.insts[defs.get(value.index()).copied()??.index()].data {
        InstData::Iconst { ty, imm } => Some(Const::Int(*ty, normalize(*ty, *imm))),
        InstData::F64const { bits } => Some(Const::F64(*bits)),
        _ => None,
    }
}

fn int_constant(f: &Function, defs: &[Option<Inst>], value: Value) -> Option<i64> {
    match constant(f, defs, value)? {
        Const::Int(_, imm) => Some(imm),
        Const::F64(_) => None,
    }
}

fn def_data<'a>(f: &'a Function, defs: &[Option<Inst>], value: Value) -> Option<&'a InstData> {
    defs.get(value.index()).copied().flatten().map(|inst| &f.insts[inst.index()].data)
}

fn eval_int_bin(op: IntBinOp, ty: Type, lhs: i64, rhs: i64) -> i64 {
    let shift = (rhs as u64 & (ty.bits() as u64 - 1)) as u32;
    let unsigned = lhs as u64 & mask(ty);
    normalize(ty, match op {
        IntBinOp::Iadd => lhs.wrapping_add(rhs),
        IntBinOp::Isub => lhs.wrapping_sub(rhs),
        IntBinOp::Imul => lhs.wrapping_mul(rhs),
        IntBinOp::Band => lhs & rhs,
        IntBinOp::Bor => lhs | rhs,
        IntBinOp::Bxor => lhs ^ rhs,
        IntBinOp::Ishl => lhs.wrapping_shl(shift),
        IntBinOp::Ushr => (unsigned >> shift) as i64,
        IntBinOp::Sshr => normalize(ty, lhs) >> shift,
    })
}

fn eval_icmp(cc: IntCC, ty: Type, lhs: i64, rhs: i64) -> bool {
    Range::constant(ty, lhs).compare(cc, &Range::constant(ty, rhs)).expect("constants compare")
}

fn eval_fcmp(cc: FloatCC, lhs: f64, rhs: f64) -> bool {
    match cc {
        FloatCC::Equal => lhs == rhs,
        FloatCC::NotEqual => lhs != rhs,
        FloatCC::LessThan => lhs < rhs,
        FloatCC::LessThanOrEqual => lhs <= rhs,
        FloatCC::GreaterThan => lhs > rhs,
        FloatCC::GreaterThanOrEqual => lhs >= rhs,
        FloatCC::Unordered => lhs.is_nan() || rhs.is_nan(),
        FloatCC::Ordered => !lhs.is_nan() && !rhs.is_nan(),
    }
}

/// The constant result of a pure instruction whose operands `get` knows.
/// NaN results are not folded (their payload is backend-specific), nor are
/// `fmin`/`fmax` (signed-zero rules).
fn eval_inst(f: &Function, data: &InstData, ty: Type, get: &dyn Fn(Value) -> Option<Const>) -> Option<Const> {
    let int = |value: Value| match get(value)? { Const::Int(_, imm) => Some(imm), Const::F64(_) => None };
    let float = |value: Value| match get(value)? { Const::F64(bits) => Some(f64::from_bits(bits)), Const::Int(..) => None };
    Some(match data {
        InstData::Iconst { ty, imm } => Const::Int(*ty, normalize(*ty, *imm)),
        InstData::F64const { bits } => Const::F64(*bits),
        InstData::IntBin { op, lhs, rhs } => Const::Int(ty, eval_int_bin(*op, ty, int(*lhs)?, int(*rhs)?)),
        InstData::IntBinImm { op, lhs, imm } => Const::Int(ty, eval_int_bin(*op, ty, int(*lhs)?, normalize(ty, *imm))),
        InstData::Ineg { arg } => Const::Int(ty, normalize(ty, int(*arg)?.wrapping_neg())),
        InstData::Icmp { cc, lhs, rhs } => Const::Int(types::I8, i64::from(eval_icmp(*cc, f.value_type(*lhs), int(*lhs)?, int(*rhs)?))),
        InstData::IcmpImm { cc, lhs, imm } => Const::Int(types::I8, i64::from(eval_icmp(*cc, f.value_type(*lhs), int(*lhs)?, *imm))),
        InstData::Fcmp { cc, lhs, rhs } => Const::Int(types::I8, i64::from(eval_fcmp(*cc, float(*lhs)?, float(*rhs)?))),
        InstData::FloatBin { op, lhs, rhs } => {
            let (a, b) = (float(*lhs)?, float(*rhs)?);
            let value = match op {
                FloatBinOp::Fadd => a + b,
                FloatBinOp::Fsub => a - b,
                FloatBinOp::Fmul => a * b,
                FloatBinOp::Fdiv => a / b,
                FloatBinOp::Fcopysign => a.copysign(b),
                FloatBinOp::Fmin | FloatBinOp::Fmax => return None,
            };
            if value.is_nan() { return None; }
            Const::F64(value.to_bits())
        }
        InstData::IntDiv { op, lhs, rhs } => {
            let (a, b) = (int(*lhs)?, int(*rhs)?);
            let (ua, ub) = (a as u64 & mask(ty), b as u64 & mask(ty));
            if ub == 0 { return None; }
            let value = match op {
                DivOp::Sdiv | DivOp::Srem if a == signed_min(ty) && b == -1 => return None,
                DivOp::Sdiv => a / b,
                DivOp::Srem => a % b,
                DivOp::Udiv => (ua / ub) as i64,
                DivOp::Urem => (ua % ub) as i64,
            };
            Const::Int(ty, normalize(ty, value))
        }
        InstData::FloatUn { op, arg } => {
            let a = float(*arg)?;
            let value = match op {
                FloatUnOp::Fneg => -a,
                FloatUnOp::Fabs => a.abs(),
                FloatUnOp::Floor => a.floor(),
                FloatUnOp::Ceil => a.ceil(),
                FloatUnOp::Trunc => a.trunc(),
                FloatUnOp::Nearest => a.round_ties_even(),
                FloatUnOp::Sqrt => a.sqrt(),
            };
            if value.is_nan() && !matches!(op, FloatUnOp::Fneg | FloatUnOp::Fabs) { return None; }
            Const::F64(value.to_bits())
        }
        InstData::Select { condition, if_true, if_false } => get(if int(*condition)? != 0 { *if_true } else { *if_false })?,
        InstData::Conv { op, ty: to, arg } => {
            let from = f.value_type(*arg);
            match (op, get(*arg)?) {
                (ConvOp::Uextend, Const::Int(_, a)) => Const::Int(*to, normalize(*to, (a as u64 & mask(from)) as i64)),
                (ConvOp::Sextend, Const::Int(_, a)) => Const::Int(*to, normalize(*to, normalize(from, a))),
                (ConvOp::Ireduce, Const::Int(_, a)) => Const::Int(*to, normalize(*to, a)),
                (ConvOp::Bitcast, Const::Int(_, a)) if *to == types::F64 => Const::F64(a as u64),
                (ConvOp::Bitcast, Const::F64(bits)) if *to == types::I64 => Const::Int(types::I64, bits as i64),
                (ConvOp::FcvtFromSint, Const::Int(_, a)) => Const::F64((normalize(from, a) as f64).to_bits()),
                _ => return None,
            }
        }
        _ => return None,
    })
}

/// Remove the instructions in `dead` from their blocks.
fn remove_insts(f: &mut Function, dead: &[Inst]) {
    if dead.is_empty() { return; }
    let mut is_dead = crate::scratch_vec![false; f.insts.len()];
    for inst in dead { is_dead[inst.index()] = true; }
    for block in &mut f.blocks {
        block.insts.retain(|inst| !is_dead[inst.index()]);
    }
}

/// Rewrite instructions in place and redirect aliased values. True when
/// anything changed.
fn apply(f: &mut Function, rewrites: Vec<(Inst, InstData)>, aliases: &[Option<Value>]) -> bool {
    let mut changed = false;
    for (inst, data) in rewrites {
        if f.insts[inst.index()].data != data {
            rewrite_inst(f, inst, data);
            changed = true;
        }
    }
    if aliases.iter().any(Option::is_some) {
        replace_uses(f, aliases);
        changed = true;
    }
    changed
}

/// A decided `brif` becomes a jump along the edge it always takes.
fn decided_branch(f: &Function, inst: Inst, truth: bool) -> Option<InstData> {
    let InstData::Brif { then, otherwise, .. } = &f.insts[inst.index()].data else { return None };
    Some(InstData::Jump { dest: if truth { then.clone() } else { otherwise.clone() } })
}

/// Iterative dominator-tree walk: `enter` runs before a block's children and
/// returns a token handed back to `exit` after them.
fn walk_dominators<T>(cfg: &Cfg, root: Block, mut enter: impl FnMut(Block) -> T, mut exit: impl FnMut(Block, T)) {
    enum Step<T> { Enter(Block), Exit(Block, T) }
    let mut stack = crate::scratch_vec![Step::Enter(root)];
    while let Some(step) = stack.pop() {
        match step {
            Step::Enter(block) => {
                let token = enter(block);
                stack.push(Step::Exit(block, token));
                for &child in cfg.dom_children[block.index()].iter().rev() {
                    stack.push(Step::Enter(child));
                }
            }
            Step::Exit(block, token) => exit(block, token),
        }
    }
}

// ============================================================================
// StackScalarReplacement
// ============================================================================

/// Escape analysis of stack slots. A slot whose address (and constant
/// offsets from it) is only used as the address of loads and stores never
/// escapes: each distinct `(offset, type)` access becomes a variable, which
/// `SsaConstruction` then turns into SSA values. Slots with overlapping
/// accesses of different shapes are left alone.
struct StackScalarReplacement;

impl LirOptimization for StackScalarReplacement {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        if f.stack_slots.is_empty() { return false; }
        let cfg = analyses.cfg(f);
        let slot_count = f.stack_slots.len();
        // One pass in reverse postorder (definitions precede their uses):
        // addresses derived from each slot (value -> (slot, byte offset)),
        // the accesses through them, and the slots whose address escapes.
        let mut derived: HashMap<Value, (usize, i64)> = HashMap::default();
        let mut accesses: Vec<Vec<(Inst, i64, Type)>> = crate::scratch_vec![Vec::new(); slot_count];
        let mut escaped = crate::scratch_vec![false; slot_count];
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                match &node.data {
                    InstData::StackAddr { slot, offset } => {
                        derived.insert(node.results[0], (slot.index(), i64::from(*offset)));
                    }
                    InstData::IntBinImm { op: IntBinOp::Iadd, lhs, imm } if derived.contains_key(lhs) => {
                        let (slot, base) = derived[lhs];
                        derived.insert(node.results[0], (slot, base + imm));
                    }
                    InstData::Load { ty, addr, offset, .. } if derived.contains_key(addr) => {
                        let (slot, base) = derived[addr];
                        accesses[slot].push((inst, base + i64::from(*offset), *ty));
                    }
                    InstData::Store { value, addr, offset, .. } if derived.contains_key(addr) => {
                        let (slot, base) = derived[addr];
                        accesses[slot].push((inst, base + i64::from(*offset), f.value_type(*value)));
                        // Storing one slot's address anywhere lets it escape.
                        if let Some(&(stored, _)) = derived.get(value) { escaped[stored] = true; }
                    }
                    other => {
                        for arg in other.args() {
                            if let Some(&(slot, _)) = derived.get(&arg) { escaped[slot] = true; }
                        }
                    }
                }
            }
        }
        let mut changed = false;
        for slot in 0..slot_count {
            if escaped[slot] || accesses[slot].is_empty() { continue; }
            // Accesses must be identical or disjoint.
            let mut shapes: Vec<(i64, Type)> = Vec::new();
            for &(_, offset, ty) in &accesses[slot] {
                if !shapes.contains(&(offset, ty)) { shapes.push((offset, ty)); }
            }
            let overlapping = shapes.iter().enumerate().any(|(i, &(a, ta))| {
                shapes.iter().skip(i + 1).any(|&(b, tb)| a < b + i64::from(tb.bytes()) && b < a + i64::from(ta.bytes()))
            });
            if overlapping { continue; }
            let variables: Vec<Variable> = shapes.iter().map(|&(_, ty)| {
                f.variables.push(ty);
                Variable(f.variables.len() as u32 - 1)
            }).collect();
            for &(inst, offset, ty) in &accesses[slot] {
                let var = variables[shapes.iter().position(|&shape| shape == (offset, ty)).unwrap()];
                let node = &mut f.insts[inst.index()];
                node.data = match node.data {
                    InstData::Load { .. } => InstData::UseVar { var },
                    InstData::Store { value, .. } => InstData::DefVar { var, value },
                    _ => unreachable!(),
                };
            }
            changed = true;
        }
        changed
    }
}

// ============================================================================
// SsaConstruction
// ============================================================================

/// Variables to SSA (Cytron et al.): block parameters at the iterated
/// dominance frontier of each variable's definitions, renaming along the
/// dominator tree, then removal of trivial parameters. A read before any
/// definition reads zero (as with Cranelift's variables). Variables that
/// would need a parameter on the entry block keep their `DefVar`/`UseVar`.
struct SsaConstruction;

impl LirOptimization for SsaConstruction {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        if f.variables.is_empty() { return false; }
        let cfg = analyses.cfg(f);
        let entry_block = entry(f);
        let var_count = f.variables.len();
        let mut def_blocks: Vec<Vec<Block>> = crate::scratch_vec![Vec::new(); var_count];
        let mut used = crate::scratch_vec![false; var_count];
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                match f.insts[inst.index()].data {
                    InstData::DefVar { var, .. } => {
                        if !def_blocks[var.index()].contains(&block) { def_blocks[var.index()].push(block); }
                        used[var.index()] = true;
                    }
                    InstData::UseVar { var } => used[var.index()] = true,
                    _ => {}
                }
            }
        }
        let frontiers = cfg.frontiers();
        // Parameter placement.
        let mut converted = crate::scratch_vec![false; var_count];
        let mut added: Vec<Vec<(Variable, Value)>> = crate::scratch_vec![Vec::new(); f.blocks.len()];
        for var in 0..var_count {
            if !used[var] { continue; }
            let mut has_param = crate::scratch_vec![false; f.blocks.len()];
            let mut work: Vec<Block> = def_blocks[var].clone();
            let mut queued = crate::scratch_vec![false; f.blocks.len()];
            for b in &work { queued[b.index()] = true; }
            let mut placements = Vec::new();
            let mut supported = true;
            while let Some(block) = work.pop() {
                for &frontier in &frontiers[block.index()] {
                    if has_param[frontier.index()] { continue; }
                    if frontier == entry_block { supported = false; break; }
                    has_param[frontier.index()] = true;
                    placements.push(frontier);
                    if !queued[frontier.index()] {
                        queued[frontier.index()] = true;
                        work.push(frontier);
                    }
                }
                if !supported { break; }
            }
            if !supported { continue; }
            converted[var] = true;
            let ty = f.variables[var];
            for block in placements {
                let param = new_value(f, ty);
                f.blocks[block.index()].params.push(param);
                added[block.index()].push((Variable(var as u32), param));
            }
        }
        if !converted.iter().any(|&c| c) { return false; }

        // Zero constants for reads before any definition, at the entry.
        let mut zeros: HashMap<Type, Value> = HashMap::default();
        let mut zero = |f: &mut Function, ty: Type| -> Value {
            *zeros.entry(ty).or_insert_with(|| {
                let data = if ty == types::F64 { InstData::F64const { bits: 0 } } else { InstData::Iconst { ty, imm: 0 } };
                let (inst, results) = new_inst(f, entry_block, data, &[ty]);
                insert_inst(f, entry_block, 0, inst);
                results[0]
            })
        };

        // Renaming.
        let mut stacks: Vec<Vec<Value>> = crate::scratch_vec![Vec::new(); var_count];
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut dead: Vec<Inst> = Vec::new();
        let cfg_children = cfg.dom_children.clone();
        enum Step { Enter(Block), Exit(Vec<usize>) }
        let mut stack = crate::scratch_vec![Step::Enter(entry_block)];
        while let Some(step) = stack.pop() {
            match step {
                Step::Enter(block) => {
                    let saved: Vec<usize> = stacks.iter().map(Vec::len).collect();
                    for &(var, param) in &added[block.index()] {
                        stacks[var.index()].push(param);
                    }
                    let insts = f.blocks[block.index()].insts.clone();
                    for inst in insts {
                        let data = f.insts[inst.index()].data.clone();
                        match data {
                            InstData::UseVar { var } if converted[var.index()] => {
                                let value = match stacks[var.index()].last() {
                                    Some(&value) => value,
                                    None => zero(f, f.variables[var.index()]),
                                };
                                let result = f.insts[inst.index()].results[0];
                                if aliases.len() < f.value_types.len() { aliases.resize(f.value_types.len(), None); }
                                aliases[result.index()] = Some(value);
                                dead.push(inst);
                            }
                            InstData::DefVar { var, value } if converted[var.index()] => {
                                stacks[var.index()].push(value);
                                dead.push(inst);
                            }
                            _ => {}
                        }
                    }
                    // Feed the parameters added to each successor.
                    let last = terminator(f, block);
                    let targets: Vec<Block> = f.insts[last.index()].data.edges().iter().map(|e| e.block).collect();
                    for (slot, target) in targets.into_iter().enumerate() {
                        let mut values = Vec::new();
                        for &(var, _) in &added[target.index()] {
                            values.push(match stacks[var.index()].last() {
                                Some(&value) => value,
                                None => zero(f, f.variables[var.index()]),
                            });
                        }
                        let edge = &mut f.insts[last.index()].data.edges_mut().into_iter().nth(slot).expect("edge").args;
                        edge.extend(values);
                    }
                    stack.push(Step::Exit(saved));
                    for &child in cfg_children[block.index()].iter().rev() {
                        stack.push(Step::Enter(child));
                    }
                }
                Step::Exit(saved) => {
                    for (var_stack, length) in stacks.iter_mut().zip(saved) {
                        var_stack.truncate(length);
                    }
                }
            }
        }
        aliases.resize(f.value_types.len(), None);
        remove_insts(f, &dead);
        replace_uses(f, &aliases);
        analyses.invalidate();
        remove_trivial_params(f, analyses, &added);
        true
    }

    fn invalidates_cfg(&self) -> bool { true }
}

/// A parameter whose incoming arguments are all one value (or itself) is
/// that value. Applied to the parameters SSA construction added, repeatedly.
fn remove_trivial_params(f: &mut Function, analyses: &mut Analyses, added: &[Vec<(Variable, Value)>]) {
    let mut candidates: Vec<(Block, Value)> = added.iter().enumerate()
        .flat_map(|(block, params)| params.iter().map(move |&(_, param)| (Block(block as u32), param)))
        .collect();
    loop {
        let cfg = analyses.cfg(f);
        let mut removed = None;
        for (index, &(block, param)) in candidates.iter().enumerate() {
            let Some(position) = f.blocks[block.index()].params.iter().position(|&p| p == param) else { continue };
            let mut unique: Option<Value> = None;
            let mut trivial = true;
            for &pred in &cfg.preds[block.index()] {
                let last = terminator(f, pred);
                for edge in f.insts[last.index()].data.edges() {
                    if edge.block != block { continue; }
                    let arg = edge.args[position];
                    if arg == param { continue; }
                    match unique {
                        None => unique = Some(arg),
                        Some(existing) if existing == arg => {}
                        Some(_) => trivial = false,
                    }
                }
            }
            if trivial && let Some(value) = unique {
                removed = Some((index, block, position, param, value));
                break;
            }
        }
        let Some((index, block, position, param, value)) = removed else { return };
        remove_block_param(f, block, position);
        let mut aliases = crate::scratch_vec![None; f.value_types.len()];
        aliases[param.index()] = Some(value);
        replace_uses(f, &aliases);
        candidates.swap_remove(index);
        analyses.invalidate();
    }
}

/// Remove parameter `index` of `block` and the matching argument of every
/// edge into it.
fn remove_block_param(f: &mut Function, block: Block, index: usize) {
    f.blocks[block.index()].params.remove(index);
    for pred in 0..f.blocks.len() {
        let Some(&last) = f.blocks[pred].insts.last() else { continue };
        for edge in f.insts[last.index()].data.edges_mut() {
            if edge.block == block {
                edge.args.remove(index);
            }
        }
    }
}

// ============================================================================
// Sccp
// ============================================================================

/// Sparse conditional constant propagation (Wegman and Zadeck): values start
/// undefined, blocks unreachable; constants flow through instructions and
/// along executable edges into block parameters, and a `brif` on a constant
/// only makes its taken edge executable. Constant results become constants,
/// constant parameters are replaced, and branches with one executable edge
/// become jumps (the other side is then unreachable).
struct Sccp;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Lattice {
    Undefined,
    Known(Const),
    Varying,
}

fn meet(a: Lattice, b: Lattice) -> Lattice {
    match (a, b) {
        (Lattice::Undefined, x) | (x, Lattice::Undefined) => x,
        (Lattice::Known(x), Lattice::Known(y)) if x == y => Lattice::Known(x),
        _ => Lattice::Varying,
    }
}

struct SccpState<'a> {
    f: &'a Function,
    lattice: Vec<Lattice>,
    /// Instructions reading each value (edge arguments excluded).
    users: Vec<Vec<Inst>>,
    /// Edges passing each value: (source block, edge slot, parameter fed).
    edge_users: Vec<Vec<(Block, usize, Value)>>,
    block_executable: Vec<bool>,
    edge_executable: Vec<[bool; 2]>,
    block_work: Vec<Block>,
    inst_work: Vec<Inst>,
    /// Parameters to meet with an argument whose state changed.
    param_work: Vec<(Value, Value)>,
    /// Already in `inst_work` (each instruction waits there at most once).
    queued: Vec<bool>,
}

impl SccpState<'_> {
    fn lower(&mut self, value: Value, new: Lattice) {
        let merged = meet(self.lattice[value.index()], new);
        if merged != self.lattice[value.index()] {
            self.lattice[value.index()] = merged;
            for &user in &self.users[value.index()] {
                if !self.queued[user.index()] {
                    self.queued[user.index()] = true;
                    self.inst_work.push(user);
                }
            }
            for &(from, slot, param) in &self.edge_users[value.index()] {
                if self.edge_executable[from.index()][slot] { self.param_work.push((param, value)); }
            }
        }
    }

    /// An edge becomes executable: its target runs, its arguments flow (later
    /// changes of an argument reach the parameter through `edge_users`).
    fn flow(&mut self, from: Block, slot: usize, edge: &Edge) {
        if self.edge_executable[from.index()][slot] { return; }
        self.edge_executable[from.index()][slot] = true;
        if !self.block_executable[edge.block.index()] {
            self.block_executable[edge.block.index()] = true;
            self.block_work.push(edge.block);
        }
        for (index, &arg) in edge.args.iter().enumerate() {
            let param = self.f.blocks[edge.block.index()].params[index];
            self.lower(param, self.lattice[arg.index()]);
        }
    }

    fn visit(&mut self, inst: Inst) {
        let f = self.f;
        let node = &f.insts[inst.index()];
        let block = node.block;
        match &node.data {
            InstData::Jump { dest } => self.flow(block, 0, dest),
            InstData::Brif { condition, then, otherwise } => match self.lattice[condition.index()] {
                Lattice::Known(Const::Int(_, c)) => {
                    if c != 0 { self.flow(block, 0, then) } else { self.flow(block, 1, otherwise) }
                }
                _ => {
                    self.flow(block, 0, then);
                    self.flow(block, 1, otherwise);
                }
            },
            InstData::Return { .. } => {}
            data => match node.results.as_slice() {
                [result] => {
                    let value = self.evaluate(data, f.value_type(*result));
                    self.lower(*result, value);
                }
                results => {
                    for &result in results { self.lower(result, Lattice::Varying); }
                }
            },
        }
    }

    fn evaluate(&self, data: &InstData, ty: Type) -> Lattice {
        let state = |value: Value| self.lattice[value.index()];
        match data {
            InstData::Select { condition, if_true, if_false } => match state(*condition) {
                Lattice::Undefined => Lattice::Undefined,
                Lattice::Known(Const::Int(_, c)) => state(if c != 0 { *if_true } else { *if_false }),
                _ => meet(state(*if_true), state(*if_false)),
            },
            InstData::Iconst { .. } | InstData::F64const { .. } | InstData::IntBin { .. } | InstData::IntBinImm { .. }
            | InstData::Ineg { .. } | InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::Fcmp { .. }
            | InstData::FloatBin { .. } | InstData::FloatUn { .. } | InstData::Conv { .. } | InstData::IntDiv { .. } => {
                let args = data.args();
                if args.iter().any(|&arg| state(arg) == Lattice::Varying) { return Lattice::Varying; }
                if args.iter().any(|&arg| state(arg) == Lattice::Undefined) { return Lattice::Undefined; }
                let known = |value: Value| match state(value) { Lattice::Known(c) => Some(c), _ => None };
                eval_inst(self.f, data, ty, &known).map_or(Lattice::Varying, Lattice::Known)
            }
            _ => Lattice::Varying,
        }
    }
}

impl LirOptimization for Sccp {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let entry_block = entry(f);
        let mut users: Vec<Vec<Inst>> = crate::scratch_vec![Vec::new(); f.value_types.len()];
        let mut edge_users: Vec<Vec<(Block, usize, Value)>> = crate::scratch_vec![Vec::new(); f.value_types.len()];
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let data = &f.insts[inst.index()].data;
                let operands = match data {
                    InstData::Jump { .. } => ValueList::new(),
                    InstData::Brif { condition, .. } => smallvec::smallvec![*condition],
                    other => other.args(),
                };
                for arg in operands {
                    // An instruction using a value several times is one user.
                    if users[arg.index()].last() != Some(&inst) { users[arg.index()].push(inst); }
                }
                for (slot, edge) in data.edges().into_iter().enumerate() {
                    for (index, &arg) in edge.args.iter().enumerate() {
                        edge_users[arg.index()].push((block, slot, f.blocks[edge.block.index()].params[index]));
                    }
                }
            }
        }
        let mut state = SccpState {
            f: &*f,
            lattice: crate::scratch_vec![Lattice::Undefined; f.value_types.len()],
            users,
            edge_users,
            block_executable: crate::scratch_vec![false; f.blocks.len()],
            edge_executable: crate::scratch_vec![[false; 2]; f.blocks.len()],
            block_work: crate::scratch_vec![entry_block],
            inst_work: Vec::new(),
            param_work: Vec::new(),
            queued: crate::scratch_vec![false; f.insts.len()],
        };
        for &param in &f.blocks[entry_block.index()].params { state.lattice[param.index()] = Lattice::Varying; }
        state.block_executable[entry_block.index()] = true;
        loop {
            if let Some((param, arg)) = state.param_work.pop() {
                state.lower(param, state.lattice[arg.index()]);
            } else if let Some(block) = state.block_work.pop() {
                let fr = state.f;
                for &inst in &fr.blocks[block.index()].insts { state.visit(inst); }
            } else if let Some(inst) = state.inst_work.pop() {
                state.queued[inst.index()] = false;
                if state.block_executable[state.f.insts[inst.index()].block.index()] { state.visit(inst); }
            } else {
                break;
            }
        }
        let mut rewrites: Vec<(Inst, InstData)> = Vec::new();
        let mut constant_params: Vec<(Block, Value, Const)> = Vec::new();
        for &block in &cfg.rpo {
            if !state.block_executable[block.index()] { continue; }
            if block != entry_block {
                for &param in &f.blocks[block.index()].params {
                    if let Lattice::Known(c) = state.lattice[param.index()] { constant_params.push((block, param, c)); }
                }
            }
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                match &node.data {
                    InstData::Brif { then, otherwise, .. } => {
                        match state.edge_executable[block.index()] {
                            [true, false] => rewrites.push((inst, InstData::Jump { dest: then.clone() })),
                            [false, true] => rewrites.push((inst, InstData::Jump { dest: otherwise.clone() })),
                            _ => {}
                        }
                    }
                    InstData::Iconst { .. } | InstData::F64const { .. } => {}
                    data if removable(f, data) && node.results.len() == 1 => {
                        if let Lattice::Known(c) = state.lattice[node.results[0].index()] {
                            rewrites.push((inst, const_data(c)));
                        }
                    }
                    _ => {}
                }
            }
        }
        drop(state);
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = !constant_params.is_empty();
        for (block, param, c) in constant_params {
            let (inst, results) = new_inst(f, block, const_data(c), &[f.value_type(param)]);
            insert_inst(f, block, 0, inst);
            aliases[param.index()] = Some(results[0]);
        }
        aliases.resize(f.value_types.len(), None);
        changed |= apply(f, rewrites, &aliases);
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// InstCombine
// ============================================================================

/// Local folding and canonicalization:
/// - constant folding of integer, float, comparison, select and conversion
///   instructions (results rewritten in place as constants);
/// - identities (`x + 0`, `x & -1`, `x * 1`, `x | 0`, shifts by 0, `select`
///   with equal arms or a constant condition, `ireduce(uextend(x))`,
///   `bitcast(bitcast(x))`);
/// - immediate forms (`iadd(x, c)` -> `iadd_imm`, `icmp(c, x)` ->
///   `icmp_imm` swapped) and nested immediates;
/// - boxing round trips: `bitcast_f64(select(fcmp_uno(x, x), NaN, bitcast_i64(x)))`
///   is `x` (only the NaN payload differs, and boxing re-canonicalizes it),
///   and `icmp_imm ne b, 0` of a boolean is the boolean itself.
struct InstCombine;

impl LirOptimization for InstCombine {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let insts: Vec<Inst> = cfg.rpo.iter().flat_map(|b| f.blocks[b.index()].insts.iter().copied()).collect();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = false;
        for inst in insts {
            let node = &f.insts[inst.index()];
            let Some(&result) = node.results.first() else { continue };
            let result_ty = f.value_type(result);
            let mut data = node.data.clone();
            data.for_each_value_mut(|value| *value = aliases.get(value.index()).copied().flatten().unwrap_or(*value));
            // x / 2^k is exactly x * 2^-k (same rounding, signs and specials):
            // a multiplication instead of a division.
            if let InstData::FloatBin { op: FloatBinOp::Fdiv, lhs, rhs } = data
                && let Some(Const::F64(bits)) = constant(f, &defs, rhs)
                && let Some(reciprocal) = exact_power_of_two_reciprocal(f64::from_bits(bits))
            {
                let block = f.insts[inst.index()].block;
                let position = f.blocks[block.index()].insts.iter().position(|&i| i == inst).expect("placed instruction");
                let (constant_inst, results) = new_inst(f, block, InstData::F64const { bits: reciprocal.to_bits() }, &[types::F64]);
                insert_inst(f, block, position, constant_inst);
                f.insts[inst.index()].data = InstData::FloatBin { op: FloatBinOp::Fmul, lhs, rhs: results[0] };
                changed = true;
                continue;
            }
            let folded = match data {
                InstData::Iconst { .. } | InstData::F64const { .. } => None,
                _ => eval_inst(f, &data, result_ty, &|value| constant(f, &defs, value)),
            };
            let replacement = match folded {
                Some(c) => Some(Ok(const_data(c))),
                None => combine(f, &defs, &data, result_ty),
            };
            match replacement {
                Some(Ok(new_data)) if new_data != f.insts[inst.index()].data => {
                    rewrite_inst(f, inst, new_data);
                    changed = true;
                }
                Some(Err(value)) if value != result => {
                    aliases[result.index()] = Some(value);
                    changed = true;
                }
                _ => {
                    if data != f.insts[inst.index()].data {
                        f.insts[inst.index()].data = data;
                    }
                }
            }
        }
        if changed { replace_uses(f, &aliases); }
        changed
    }
}

/// A simpler form of `data` (`Ok`) or the value it equals (`Err`).
fn combine(f: &Function, defs: &[Option<Inst>], data: &InstData, result_ty: Type) -> Option<Result<InstData, Value>> {
    match data {
        InstData::IntBin { op, lhs, rhs } => match (int_constant(f, defs, *lhs), int_constant(f, defs, *rhs)) {
            (_, Some(b)) => Some(Ok(match op {
                IntBinOp::Isub => InstData::IntBinImm { op: IntBinOp::Iadd, lhs: *lhs, imm: normalize(result_ty, b.wrapping_neg()) },
                _ => InstData::IntBinImm { op: *op, lhs: *lhs, imm: b },
            })),
            (Some(a), None) if matches!(op, IntBinOp::Iadd | IntBinOp::Imul | IntBinOp::Band | IntBinOp::Bor | IntBinOp::Bxor) => {
                Some(Ok(InstData::IntBinImm { op: *op, lhs: *rhs, imm: a }))
            }
            _ if lhs == rhs && matches!(op, IntBinOp::Bxor | IntBinOp::Isub) => Some(Ok(InstData::Iconst { ty: result_ty, imm: 0 })),
            _ if lhs == rhs && matches!(op, IntBinOp::Band | IntBinOp::Bor) => Some(Err(*lhs)),
            _ => None,
        },
        InstData::IntBinImm { op, lhs, imm } => {
            let imm = normalize(result_ty, *imm);
            let all_ones = normalize(result_ty, -1);
            match (op, imm) {
                (IntBinOp::Iadd | IntBinOp::Isub | IntBinOp::Bor | IntBinOp::Bxor | IntBinOp::Ishl | IntBinOp::Ushr | IntBinOp::Sshr, 0) => Some(Err(*lhs)),
                (IntBinOp::Imul, 1) => Some(Err(*lhs)),
                (IntBinOp::Band, i) if i == all_ones => Some(Err(*lhs)),
                (IntBinOp::Band | IntBinOp::Imul, 0) => Some(Ok(InstData::Iconst { ty: result_ty, imm: 0 })),
                _ => match def_data(f, defs, *lhs) {
                    // (x + a) + b, (x & a) & b, (x | a) | b, (x ^ a) ^ b
                    Some(InstData::IntBinImm { op: inner, lhs: x, imm: a })
                        if inner == op && matches!(op, IntBinOp::Iadd | IntBinOp::Band | IntBinOp::Bor | IntBinOp::Bxor) =>
                    {
                        Some(Ok(InstData::IntBinImm { op: *op, lhs: *x, imm: eval_int_bin(*op, result_ty, *a, imm) }))
                    }
                    _ => None,
                },
            }
        }
        InstData::Icmp { cc, lhs, rhs } => match (int_constant(f, defs, *lhs), int_constant(f, defs, *rhs)) {
            (_, Some(b)) => Some(Ok(InstData::IcmpImm { cc: *cc, lhs: *lhs, imm: b })),
            (Some(a), None) => Some(Ok(InstData::IcmpImm { cc: swap(*cc), lhs: *rhs, imm: a })),
            _ if lhs == rhs => Some(Ok(InstData::Iconst { ty: types::I8, imm: i64::from(eval_icmp(*cc, f.value_type(*lhs), 0, 0)) })),
            _ => None,
        },
        InstData::IcmpImm { cc: IntCC::NotEqual, lhs, imm: 0 } if is_boolean(f, defs, *lhs) => Some(Err(*lhs)),
        InstData::Select { condition, if_true, if_false } => {
            if if_true == if_false {
                Some(Err(*if_true))
            } else {
                int_constant(f, defs, *condition).map(|c| Err(if c != 0 { *if_true } else { *if_false }))
            }
        }
        InstData::Conv { op, ty, arg } => match (op, def_data(f, defs, *arg)) {
            (ConvOp::Bitcast, Some(InstData::Conv { op: ConvOp::Bitcast, arg: inner, .. })) if f.value_type(*inner) == *ty => Some(Err(*inner)),
            (ConvOp::Ireduce, Some(InstData::Conv { op: ConvOp::Uextend | ConvOp::Sextend, arg: inner, .. })) if f.value_type(*inner) == *ty => Some(Err(*inner)),
            (ConvOp::Bitcast, Some(InstData::Select { condition, if_true, if_false })) if *ty == types::F64 => {
                unbox_round_trip(f, defs, *condition, *if_true, *if_false).map(Err)
            }
            _ => None,
        },
        _ => None,
    }
}

/// The reciprocal of an exact binary power of two, when IEEE division by it
/// equals multiplication by the reciprocal: a finite, normal divisor whose
/// reciprocal neither overflows nor underflows (division by zero, infinity
/// and NaN are excluded).
fn exact_power_of_two_reciprocal(divisor: f64) -> Option<f64> {
    const FRACTION_MASK: u64 = (1u64 << 52) - 1;
    let abs_bits = divisor.to_bits() & !(1u64 << 63);
    let exponent = (abs_bits >> 52) & 0x7ff;
    if exponent == 0 || exponent == 0x7ff || (abs_bits & FRACTION_MASK) != 0 {
        return None;
    }
    let reciprocal = divisor.recip();
    (reciprocal.is_finite() && reciprocal != 0.0 && reciprocal.is_normal()).then_some(reciprocal)
}

/// `select(fcmp_uno(x, x), NaN, bitcast_i64(x))` reinterpreted as F64 is `x`.
fn unbox_round_trip(f: &Function, defs: &[Option<Inst>], condition: Value, if_true: Value, if_false: Value) -> Option<Value> {
    let Some(InstData::Fcmp { cc: FloatCC::Unordered, lhs, rhs }) = def_data(f, defs, condition) else { return None };
    if lhs != rhs { return None; }
    let Some(InstData::Conv { op: ConvOp::Bitcast, arg, .. }) = def_data(f, defs, if_false) else { return None };
    if arg != lhs { return None; }
    let nan = match constant(f, defs, if_true)? {
        Const::Int(_, bits) => f64::from_bits(bits as u64).is_nan(),
        Const::F64(_) => false,
    };
    nan.then_some(*lhs)
}

// ============================================================================
// SelectSimplification
// ============================================================================

/// Conditions of `select` and `brif`:
/// - `x != 0` tests `x` itself; `x == 0` tests `x` with the arms swapped;
/// - a negated boolean (`b ^ 1`) swaps the branch edges instead;
/// - `select(c, select(c, a, _), b)` is `select(c, a, b)` (and the mirror);
/// - `select(b, 1, 0)` of a boolean is the boolean (zero-extended when the
///   result is wider); `select(b, 0, 1)` is `b ^ 1`.
struct SelectSimplification;

/// `x != 0` (not inverted) or `x == 0` (inverted) of an integer `x`.
fn zero_test(f: &Function, defs: &[Option<Inst>], value: Value) -> Option<(Value, bool)> {
    match def_data(f, defs, value)? {
        InstData::IcmpImm { cc: IntCC::NotEqual, lhs, imm: 0 } if f.value_type(*lhs).is_int() => Some((*lhs, false)),
        InstData::IcmpImm { cc: IntCC::Equal, lhs, imm: 0 } if f.value_type(*lhs).is_int() => Some((*lhs, true)),
        _ => None,
    }
}

impl LirOptimization for SelectSimplification {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let mut rewrites: Vec<(Inst, InstData)> = Vec::new();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut swapped: Vec<Inst> = Vec::new();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                match &node.data {
                    &InstData::Select { condition, if_true, if_false } => {
                        let result = node.results[0];
                        let ty = f.value_type(result);
                        if let Some((test, inverted)) = zero_test(f, &defs, condition) {
                            let (a, b) = if inverted { (if_false, if_true) } else { (if_true, if_false) };
                            rewrites.push((inst, InstData::Select { condition: test, if_true: a, if_false: b }));
                        } else if let Some(&InstData::Select { condition: inner, if_true: a, .. }) = def_data(f, &defs, if_true)
                            && inner == condition
                        {
                            rewrites.push((inst, InstData::Select { condition, if_true: a, if_false }));
                        } else if let Some(&InstData::Select { condition: inner, if_false: b, .. }) = def_data(f, &defs, if_false)
                            && inner == condition
                        {
                            rewrites.push((inst, InstData::Select { condition, if_true, if_false: b }));
                        } else if ty.is_int() && is_boolean(f, &defs, condition) {
                            match (int_constant(f, &defs, if_true), int_constant(f, &defs, if_false)) {
                                (Some(1), Some(0)) if ty == types::I8 => aliases[result.index()] = Some(condition),
                                (Some(1), Some(0)) => rewrites.push((inst, InstData::Conv { op: ConvOp::Uextend, ty, arg: condition })),
                                (Some(0), Some(1)) if ty == types::I8 => {
                                    rewrites.push((inst, InstData::IntBinImm { op: IntBinOp::Bxor, lhs: condition, imm: 1 }));
                                }
                                _ => {}
                            }
                        }
                    }
                    InstData::Brif { condition, then, otherwise } => {
                        if let Some((test, inverted)) = zero_test(f, &defs, *condition) {
                            let (a, b) = if inverted { (otherwise, then) } else { (then, otherwise) };
                            rewrites.push((inst, InstData::Brif { condition: test, then: a.clone(), otherwise: b.clone() }));
                            if inverted { swapped.push(inst); }
                        } else if let Some(&InstData::IntBinImm { op: IntBinOp::Bxor, lhs, imm: 1 }) = def_data(f, &defs, *condition)
                            && is_boolean(f, &defs, lhs)
                        {
                            rewrites.push((inst, InstData::Brif { condition: lhs, then: otherwise.clone(), otherwise: then.clone() }));
                            swapped.push(inst);
                        }
                    }
                    _ => {}
                }
            }
        }
        // Measured counts follow their edges.
        for inst in swapped {
            if let Some((then_count, else_count)) = f.branch_weights.get(&inst).copied() {
                f.branch_weights.insert(inst, (else_count, then_count));
            }
        }
        apply(f, rewrites, &aliases)
    }
}

// ============================================================================
// Reassociation
// ============================================================================

/// Trees of one associative, commutative integer operation (`+`, `*`, `&`,
/// `|`, `^`) whose inner nodes are single-use and in the same block are
/// rebuilt as a left-deep chain: constants folded into one immediate at the
/// root, operands ordered by the reverse-postorder rank of their definition
/// (loop-invariant operands combine first, so LICM can hoist the partial
/// result), duplicates cancelled (`x ^ x`) or merged (`x & x`).
struct Reassociation;

const ASSOCIATIVE: [IntBinOp; 5] = [IntBinOp::Iadd, IntBinOp::Imul, IntBinOp::Band, IntBinOp::Bor, IntBinOp::Bxor];

/// `(op, lhs, rhs or immediate)` of an associative operation.
fn associative(data: &InstData) -> Option<(IntBinOp, Value, Result<Value, i64>)> {
    match data {
        InstData::IntBin { op, lhs, rhs } if ASSOCIATIVE.contains(op) => Some((*op, *lhs, Ok(*rhs))),
        InstData::IntBinImm { op, lhs, imm } if ASSOCIATIVE.contains(op) => Some((*op, *lhs, Err(*imm))),
        _ => None,
    }
}

impl LirOptimization for Reassociation {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let uses = use_counts(f, cfg);
        let blocks = def_blocks(f, cfg);
        let rpo_index = cfg.rpo_index.clone();
        let order = cfg.rpo.clone();
        let mut user: Vec<Option<Inst>> = crate::scratch_vec![None; f.value_types.len()];
        for &block in &order {
            for &inst in &f.blocks[block.index()].insts {
                for arg in f.insts[inst.index()].data.args() {
                    if uses[arg.index()] == 1 { user[arg.index()] = Some(inst); }
                }
            }
        }
        let rank = |value: Value| blocks[value.index()].map_or(0, |b| rpo_index[b.index()]);
        // An inner node: defined in `block` by `op`, used once, by `op` in `block`.
        let inner = |f: &Function, value: Value, op: IntBinOp, block: Block| -> Option<Inst> {
            let def = defs.get(value.index()).copied().flatten()?;
            let user = user[value.index()]?;
            (f.insts[def.index()].block == block && f.insts[user.index()].block == block
                && associative(&f.insts[def.index()].data).is_some_and(|(o, ..)| o == op)
                && associative(&f.insts[user.index()].data).is_some_and(|(o, ..)| o == op))
                .then_some(def)
        };
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = false;
        for block in order {
            let insts = f.blocks[block.index()].insts.clone();
            for root in insts {
                let Some((op, _, _)) = associative(&f.insts[root.index()].data) else { continue };
                let result = f.insts[root.index()].results[0];
                let ty = f.value_type(result);
                if inner(f, result, op, block).is_some() { continue; }
                // Leaves and constants of the tree.
                let mut leaves: Vec<Value> = Vec::new();
                let mut constants: Vec<i64> = Vec::new();
                let mut stack = crate::scratch_vec![root];
                let mut nodes = 0;
                while let Some(node) = stack.pop() {
                    nodes += 1;
                    let (_, lhs, rhs) = associative(&f.insts[node.index()].data).unwrap();
                    for operand in [Ok(lhs), rhs] {
                        match operand {
                            Err(imm) => constants.push(normalize(ty, imm)),
                            Ok(value) => match inner(f, value, op, block) {
                                Some(def) => stack.push(def),
                                None => match int_constant(f, &defs, value) {
                                    Some(imm) => constants.push(imm),
                                    None => leaves.push(value),
                                },
                            },
                        }
                    }
                }
                if nodes < 2 || leaves.len() + constants.len() > 16 { continue; }
                let identity = match op { IntBinOp::Imul => 1, IntBinOp::Band => normalize(ty, -1), _ => 0 };
                let mut folded = constants.iter().fold(None, |acc: Option<i64>, &c| {
                    Some(acc.map_or(c, |acc| eval_int_bin(op, ty, acc, c)))
                });
                let absorbing = match op {
                    IntBinOp::Imul | IntBinOp::Band => Some(0),
                    IntBinOp::Bor => Some(normalize(ty, -1)),
                    _ => None,
                };
                if folded.is_some() && folded == absorbing {
                    rewrite_inst(f, root, InstData::Iconst { ty, imm: folded.unwrap() });
                    changed = true;
                    continue;
                }
                if folded == Some(identity) { folded = None; }
                leaves.sort_by_key(|&value| (rank(value), value.0));
                match op {
                    IntBinOp::Band | IntBinOp::Bor => leaves.dedup(),
                    IntBinOp::Bxor => {
                        let mut kept: Vec<Value> = Vec::new();
                        for leaf in leaves {
                            if kept.last() == Some(&leaf) { kept.pop(); } else { kept.push(leaf); }
                        }
                        leaves = kept;
                    }
                    _ => {}
                }
                // Already canonical: a left chain of these leaves with the
                // folded constant (if any) at the root.
                let mut chain: Vec<Value> = Vec::new();
                let (_, lhs, rhs) = associative(&f.insts[root.index()].data).unwrap();
                let mut root_constant = None;
                let mut canonical = true;
                match rhs {
                    Err(imm) => root_constant = Some(normalize(ty, imm)),
                    Ok(value) => chain.push(value),
                }
                let mut next = lhs;
                loop {
                    match inner(f, next, op, block) {
                        Some(def) => match associative(&f.insts[def.index()].data).unwrap() {
                            (_, l, Ok(r)) => { chain.push(r); next = l; }
                            (_, _, Err(_)) => { canonical = false; break; }
                        },
                        None => { chain.push(next); break; }
                    }
                }
                chain.reverse();
                if canonical && chain == leaves && root_constant == folded { continue; }
                // Rebuild before the root.
                changed = true;
                if leaves.is_empty() {
                    rewrite_inst(f, root, InstData::Iconst { ty, imm: folded.unwrap_or(identity) });
                    continue;
                }
                if leaves.len() == 1 && folded.is_none() {
                    aliases[result.index()] = Some(leaves[0]);
                    continue;
                }
                let mut position = f.blocks[block.index()].insts.iter().position(|&i| i == root).unwrap();
                let mut acc = leaves[0];
                for (index, &leaf) in leaves.iter().enumerate().skip(1) {
                    let data = InstData::IntBin { op, lhs: acc, rhs: leaf };
                    if index == leaves.len() - 1 && folded.is_none() {
                        rewrite_inst(f, root, data);
                    } else {
                        let (inst, results) = new_inst(f, block, data, &[ty]);
                        insert_inst(f, block, position, inst);
                        position += 1;
                        acc = results[0];
                    }
                }
                if let Some(imm) = folded {
                    rewrite_inst(f, root, InstData::IntBinImm { op, lhs: acc, imm });
                }
            }
        }
        if aliases.iter().any(Option::is_some) {
            aliases.resize(f.value_types.len(), None);
            replace_uses(f, &aliases);
        }
        changed
    }
}

// ============================================================================
// KnownBitsSimplification
// ============================================================================

/// Rewrites decided by known bits: a result whose bits are all known is a
/// constant; `x & m` and `x | m` that cannot change `x` are `x`; comparisons
/// the possible values decide fold; `b != 0` / `b == 0` of a 0/1 value are
/// `b` / `b ^ 1`; `sshr` of a non-negative value is `ushr`; a branch on a
/// value with a known one bit always goes the same way.
struct KnownBitsSimplification;

impl LirOptimization for KnownBitsSimplification {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let known = known_bits(f, cfg);
        let mut rewrites: Vec<(Inst, InstData)> = Vec::new();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                if let InstData::Brif { condition, .. } = node.data {
                    if known[condition.index()].one != 0 {
                        rewrites.extend(decided_branch(f, inst, true).map(|data| (inst, data)));
                    }
                    continue;
                }
                let [result] = node.results.as_slice() else { continue };
                let ty = f.value_type(*result);
                if ty.is_float() || !removable(f, &node.data) || matches!(node.data, InstData::Iconst { .. }) { continue; }
                let m = mask(ty);
                let bits = |value: Value| known[value.index()];
                if let Some(c) = bits(*result).value(ty) {
                    rewrites.push((inst, InstData::Iconst { ty, imm: c }));
                    continue;
                }
                match node.data {
                    InstData::IntBinImm { op: IntBinOp::Band, lhs, imm } if !(imm as u64) & m & bits(lhs).maybe_one(ty) == 0 => {
                        aliases[result.index()] = Some(lhs);
                    }
                    InstData::IntBinImm { op: IntBinOp::Bor, lhs, imm } if (imm as u64) & m & !bits(lhs).one == 0 => {
                        aliases[result.index()] = Some(lhs);
                    }
                    InstData::IntBin { op: IntBinOp::Band, lhs, rhs } => {
                        if bits(lhs).maybe_one(ty) & !bits(rhs).one == 0 { aliases[result.index()] = Some(lhs); }
                        else if bits(rhs).maybe_one(ty) & !bits(lhs).one == 0 { aliases[result.index()] = Some(rhs); }
                    }
                    InstData::IntBin { op: IntBinOp::Bor, lhs, rhs } => {
                        if bits(rhs).maybe_one(ty) & !bits(lhs).one == 0 { aliases[result.index()] = Some(lhs); }
                        else if bits(lhs).maybe_one(ty) & !bits(rhs).one == 0 { aliases[result.index()] = Some(rhs); }
                    }
                    InstData::IntBinImm { op: IntBinOp::Sshr, lhs, imm } if bits(lhs).zero & (1u64 << (ty.bits() - 1)) != 0 => {
                        rewrites.push((inst, InstData::IntBinImm { op: IntBinOp::Ushr, lhs, imm }));
                    }
                    InstData::IcmpImm { cc, lhs, imm } => {
                        let lty = f.value_type(lhs);
                        let k = bits(lhs);
                        let c = imm as u64 & mask(lty);
                        let conflict = c & k.zero != 0 || !c & mask(lty) & k.one != 0;
                        let decided = k.range(lty).decide(lty, cc, imm).or(match cc {
                            IntCC::Equal if conflict => Some(false),
                            IntCC::NotEqual if conflict => Some(true),
                            _ => None,
                        });
                        if let Some(truth) = decided {
                            rewrites.push((inst, InstData::Iconst { ty: types::I8, imm: i64::from(truth) }));
                        } else if lty == types::I8 && k.zero & 0xFE == 0xFE && imm == 0 {
                            match cc {
                                IntCC::NotEqual => aliases[result.index()] = Some(lhs),
                                IntCC::Equal => rewrites.push((inst, InstData::IntBinImm { op: IntBinOp::Bxor, lhs, imm: 1 })),
                                _ => {}
                            }
                        }
                    }
                    InstData::Icmp { cc, lhs, rhs } => {
                        let lty = f.value_type(lhs);
                        let (a, b) = (bits(lhs), bits(rhs));
                        let conflict = (a.one & b.zero) | (a.zero & b.one) != 0;
                        let decided = a.range(lty).compare(cc, &b.range(lty)).or(match cc {
                            IntCC::Equal if conflict => Some(false),
                            IntCC::NotEqual if conflict => Some(true),
                            _ => None,
                        });
                        if let Some(truth) = decided {
                            rewrites.push((inst, InstData::Iconst { ty: types::I8, imm: i64::from(truth) }));
                        }
                    }
                    _ => {}
                }
            }
        }
        apply(f, rewrites, &aliases)
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// DemandedBitsSimplification
// ============================================================================

/// Rewrites decided by the bits users observe: a result whose demanded bits
/// are all known is a constant; `x & m`, `x | m`, `x ^ m` (and their
/// two-operand forms) that only touch undemanded bits are `x`;
/// `extend(ireduce(x))` of which only the narrow bits are demanded is `x`.
struct DemandedBitsSimplification;

impl LirOptimization for DemandedBitsSimplification {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let known = known_bits(f, cfg);
        let demanded = demanded_bits(f, cfg, &defs, &known);
        let mut rewrites: Vec<(Inst, InstData)> = Vec::new();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                let [result] = node.results.as_slice() else { continue };
                let ty = f.value_type(*result);
                if ty.is_float() || !removable(f, &node.data) || matches!(node.data, InstData::Iconst { .. }) { continue; }
                let d = demanded[result.index()];
                if d == 0 { continue; }
                let m = mask(ty);
                let bits = |value: Value| known[value.index()];
                let own = bits(*result);
                if d & !(own.zero | own.one) == 0 {
                    rewrites.push((inst, InstData::Iconst { ty, imm: normalize(ty, own.one as i64) }));
                    continue;
                }
                let alias = match node.data {
                    InstData::IntBinImm { op: IntBinOp::Band, lhs, imm } => (d & !(imm as u64) & m & bits(lhs).maybe_one(ty) == 0).then_some(lhs),
                    InstData::IntBinImm { op: IntBinOp::Bor, lhs, imm } => (d & (imm as u64) & !bits(lhs).one == 0).then_some(lhs),
                    InstData::IntBinImm { op: IntBinOp::Bxor, lhs, imm } => (d & (imm as u64) & m == 0).then_some(lhs),
                    InstData::IntBin { op: IntBinOp::Band, lhs, rhs } => {
                        if d & !bits(rhs).one & bits(lhs).maybe_one(ty) == 0 { Some(lhs) }
                        else if d & !bits(lhs).one & bits(rhs).maybe_one(ty) == 0 { Some(rhs) }
                        else { None }
                    }
                    InstData::IntBin { op: IntBinOp::Bor | IntBinOp::Bxor, lhs, rhs } => {
                        let or = matches!(node.data, InstData::IntBin { op: IntBinOp::Bor, .. });
                        // The other side is zero on every demanded bit (or,
                        // for `|`, this side is already one there).
                        let covers = |this: Value, other: Value| {
                            let other_ones = d & bits(other).maybe_one(ty);
                            other_ones == 0 || (or && other_ones & !bits(this).one == 0)
                        };
                        if covers(lhs, rhs) { Some(lhs) } else if covers(rhs, lhs) { Some(rhs) } else { None }
                    }
                    InstData::Conv { op: ConvOp::Uextend | ConvOp::Sextend, arg, .. } => match def_data(f, &defs, arg) {
                        Some(&InstData::Conv { op: ConvOp::Ireduce, arg: inner, .. })
                            if f.value_type(inner) == ty && d & !mask(f.value_type(arg)) == 0 => Some(inner),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(value) = alias { aliases[result.index()] = Some(value); }
            }
        }
        apply(f, rewrites, &aliases)
    }
}

// ============================================================================
// AddressCanonicalization
// ============================================================================

/// Constant address arithmetic moves into the access offset: `load(x + c, o)`
/// is `load(x, o + c)`, and an access through `stack_addr(ss, c)` uses the
/// slot's start (one `stack_addr ss, 0` in the entry block) with the offset
/// folded. Accesses to one location then share one base, which memory
/// forwarding and dead store elimination compare.
struct AddressCanonicalization;

impl LirOptimization for AddressCanonicalization {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let entry_block = entry(f);
        let mut slot_starts: HashMap<StackSlot, Value> = HashMap::default();
        for &inst in &f.blocks[entry_block.index()].insts {
            if let InstData::StackAddr { slot, offset: 0 } = f.insts[inst.index()].data {
                slot_starts.entry(slot).or_insert(f.insts[inst.index()].results[0]);
            }
        }
        let mut updates: Vec<(Inst, Result<Value, StackSlot>, i32)> = Vec::new();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let (addr, offset) = match f.insts[inst.index()].data {
                    InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => (addr, offset),
                    _ => continue,
                };
                let mut base = Ok(addr);
                let mut total = i64::from(offset);
                for _ in 0..8 {
                    let Ok(current) = base else { break };
                    match def_data(f, &defs, current) {
                        Some(&InstData::IntBinImm { op: IntBinOp::Iadd, lhs, imm }) if f.value_type(lhs) == types::I64 => {
                            base = Ok(lhs);
                            total = total.saturating_add(imm);
                        }
                        Some(&InstData::StackAddr { slot, offset }) if offset != 0 || !slot_starts.get(&slot).is_some_and(|&s| s == current) => {
                            base = Err(slot);
                            total = total.saturating_add(i64::from(offset));
                        }
                        _ => break,
                    }
                }
                let Ok(total) = i32::try_from(total) else { continue };
                if base == Ok(addr) { continue; }
                updates.push((inst, base, total));
            }
        }
        if updates.is_empty() { return false; }
        for &(_, base, _) in &updates {
            if let Err(slot) = base && !slot_starts.contains_key(&slot) {
                let (inst, results) = new_inst(f, entry_block, InstData::StackAddr { slot, offset: 0 }, &[types::I64]);
                insert_inst(f, entry_block, 0, inst);
                slot_starts.insert(slot, results[0]);
            }
        }
        for (inst, base, total) in updates {
            let base = base.unwrap_or_else(|slot| slot_starts[&slot]);
            match &mut f.insts[inst.index()].data {
                InstData::Load { addr, offset, .. } | InstData::Store { addr, offset, .. } => {
                    *addr = base;
                    *offset = total;
                }
                _ => unreachable!(),
            }
        }
        true
    }
}

// ============================================================================
// GlobalValueNumbering
// ============================================================================

/// Dominator-scoped common subexpression elimination of pure instructions
/// (commutative operands normalized).
struct GlobalValueNumbering;

fn gvn_key(f: &Function, data: &InstData) -> Option<InstData> {
    let mut data = match data {
        InstData::Iconst { .. } | InstData::F64const { .. } | InstData::IntBin { .. } | InstData::IntBinImm { .. }
        | InstData::Ineg { .. } | InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::FloatBin { .. }
        | InstData::FloatUn { .. } | InstData::Fcmp { .. } | InstData::Select { .. } | InstData::Conv { .. }
        | InstData::StackAddr { .. } | InstData::IntDiv { .. } => data.clone(),
        InstData::Call { func, .. } if f.ext_funcs[func.index()].pure => data.clone(),
        _ => return None,
    };
    match &mut data {
        InstData::IntBin { op: IntBinOp::Iadd | IntBinOp::Imul | IntBinOp::Band | IntBinOp::Bor | IntBinOp::Bxor, lhs, rhs }
        | InstData::Icmp { cc: IntCC::Equal | IntCC::NotEqual, lhs, rhs }
        | InstData::FloatBin { op: FloatBinOp::Fadd | FloatBinOp::Fmul, lhs, rhs }
        | InstData::Fcmp { cc: FloatCC::Equal | FloatCC::NotEqual | FloatCC::Unordered | FloatCC::Ordered, lhs, rhs } => {
            if lhs.0 > rhs.0 { std::mem::swap(lhs, rhs); }
        }
        _ => {}
    }
    Some(data)
}

impl LirOptimization for GlobalValueNumbering {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        // Scoped table: an entered block adds keys, leaving it removes them.
        let table: std::cell::RefCell<HashMap<InstData, Value>> = std::cell::RefCell::new(HashMap::default());
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = false;
        let resolve = |value: Value, aliases: &[Option<Value>]| aliases[value.index()].unwrap_or(value);
        let f_ref = &*f;
        walk_dominators(cfg, entry(f_ref), |block| {
            let mut added = Vec::new();
            let mut table = table.borrow_mut();
            for &inst in &f_ref.blocks[block.index()].insts {
                let node = &f_ref.insts[inst.index()];
                if node.results.len() != 1 { continue; }
                let mut data = node.data.clone();
                data.for_each_value_mut(|value| *value = resolve(*value, &aliases));
                let Some(key) = gvn_key(f_ref, &data) else { continue };
                match table.get(&key) {
                    Some(&existing) => {
                        aliases[node.results[0].index()] = Some(existing);
                        changed = true;
                    }
                    None => {
                        table.insert(key.clone(), node.results[0]);
                        added.push(key);
                    }
                }
            }
            added
        }, |_, added| {
            let mut table = table.borrow_mut();
            for key in added {
                table.remove(&key);
            }
        });
        if changed { replace_uses(f, &aliases); }
        changed
    }
}

// ============================================================================
// PartialRedundancyElimination
// ============================================================================

/// At a join (no back edge into it), a pure instruction whose operands are
/// defined before the join (or are its parameters) is computed again when
/// some predecessors already computed it: those predecessors pass their value
/// in a new block parameter, the others (each ending in a jump to the join)
/// compute it before jumping, and the instruction becomes the parameter.
/// No path computes it more often than before; paths through the
/// predecessors that had it compute it once less.
struct PartialRedundancyElimination;

impl LirOptimization for PartialRedundancyElimination {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let entry_block = entry(f);
        // Where each expression is computed.
        let mut available: HashMap<InstData, Vec<(Block, Value)>> = HashMap::default();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                if node.results.len() == 1 && let Some(key) = gvn_key(f, &node.data) {
                    available.entry(key).or_default().push((block, node.results[0]));
                }
            }
        }
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let resolve = |aliases: &[Option<Value>], value: Value| aliases.get(value.index()).copied().flatten().unwrap_or(value);
        let mut dead: Vec<Inst> = Vec::new();
        for &block in &cfg.rpo {
            let preds = &cfg.preds[block.index()];
            if block == entry_block || preds.len() < 2 || f.blocks[block.index()].cold
                || preds.iter().any(|&p| cfg.retreating(p, block))
            {
                continue;
            }
            let Some(mut pred_args): Option<Vec<ValueList>> = preds.iter().map(|&p| edge_args(f, p, block)).collect() else { continue };
            let insts = f.blocks[block.index()].insts.clone();
            for inst in insts {
                let node = &f.insts[inst.index()];
                let [result] = node.results.as_slice() else { continue };
                let result = *result;
                let ty = f.value_type(result);
                let mut data = node.data.clone();
                data.for_each_value_mut(|value| *value = resolve(&aliases, *value));
                if matches!(data, InstData::Iconst { .. } | InstData::F64const { .. } | InstData::StackAddr { .. }) { continue; }
                if gvn_key(f, &data).is_none() { continue; }
                // Operands from before the join, or its own parameters.
                let local = data.args().iter().any(|arg| {
                    defs.get(arg.index()).copied().flatten().is_some_and(|d| f.insts[d.index()].block == block && !dead.contains(&d))
                });
                if local { continue; }
                let params = f.blocks[block.index()].params.clone();
                let mut found: Vec<Option<Value>> = Vec::new();
                let mut translated: Vec<InstData> = Vec::new();
                for (k, &pred) in preds.iter().enumerate() {
                    let mut t = data.clone();
                    t.for_each_value_mut(|value| {
                        if let Some(position) = params.iter().position(|p| p == value) { *value = pred_args[k][position]; }
                    });
                    let key = gvn_key(f, &t).unwrap();
                    let hit = available.get(&key)
                        .and_then(|list| list.iter().find(|(b, _)| cfg.dominates(*b, pred)))
                        .map(|&(_, value)| resolve(&aliases, value));
                    found.push(hit);
                    translated.push(t);
                }
                if found.iter().all(Option::is_none) { continue; }
                let insertable = preds.iter().zip(&found).all(|(&pred, hit)| {
                    hit.is_some() || matches!(f.insts[terminator(f, pred).index()].data, InstData::Jump { .. })
                });
                if !insertable { continue; }
                for (k, &pred) in preds.iter().enumerate() {
                    if found[k].is_none() {
                        let key = gvn_key(f, &translated[k]).unwrap();
                        let value = insert_before_terminator(f, pred, translated[k].clone(), ty);
                        available.entry(key).or_default().push((pred, value));
                        found[k] = Some(value);
                    }
                }
                let param = new_value(f, ty);
                f.blocks[block.index()].params.push(param);
                for (k, &pred) in preds.iter().enumerate() {
                    push_edge_arg(f, pred, block, found[k].unwrap());
                    pred_args[k].push(found[k].unwrap());
                }
                if aliases.len() < f.value_types.len() { aliases.resize(f.value_types.len(), None); }
                aliases[result.index()] = Some(param);
                dead.push(inst);
            }
        }
        if dead.is_empty() { return false; }
        remove_insts(f, &dead);
        aliases.resize(f.value_types.len(), None);
        replace_uses(f, &aliases);
        true
    }
}

// ============================================================================
// GlobalMemoryForwarding
// ============================================================================

/// Store-to-load and load-to-load forwarding across the whole function, and
/// elimination of stores writing the value a location already holds.
///
/// Blocks are visited in reverse postorder with the locations known to hold
/// a value. At a join the predecessors' knowledge is met: a location holding
/// one value everywhere keeps it; one holding different values becomes a
/// pending block parameter, materialized only when a load uses it. A loop
/// header keeps what its entry edges know about locations the loop never
/// writes. Any impure call forgets everything; a store forgets every location
/// it may overlap (alias regions, same base with overlapping ranges,
/// different stack slots: see `may_alias`).
struct GlobalMemoryForwarding;

#[derive(Clone, Copy, PartialEq)]
enum Held {
    Known(Value),
    Phi(usize),
}

#[derive(Clone)]
struct Avail {
    base: Value,
    offset: i32,
    ty: Type,
    region: Option<u32>,
    held: Held,
    /// From an invariant load: no store or call changes it.
    invariant: bool,
}

impl Avail {
    fn location(&self) -> Location { (self.base, self.offset, self.ty.bytes(), self.region) }
    fn same_place(&self, other: &Avail) -> bool { self.base == other.base && self.offset == other.offset && self.ty == other.ty }
}

struct PendingPhi {
    block: Block,
    ty: Type,
    incoming: Vec<(Block, Held)>,
    param: Option<Value>,
}

fn materialize(f: &mut Function, phis: &mut Vec<PendingPhi>, index: usize) -> Value {
    if let Some(param) = phis[index].param { return param; }
    let block = phis[index].block;
    let param = new_value(f, phis[index].ty);
    phis[index].param = Some(param);
    let incoming = phis[index].incoming.clone();
    let values: Vec<(Block, Value)> = incoming.into_iter().map(|(pred, held)| {
        (pred, match held { Held::Known(value) => value, Held::Phi(inner) => materialize(f, phis, inner) })
    }).collect();
    f.blocks[block.index()].params.push(param);
    for (pred, value) in values { push_edge_arg(f, pred, block, value); }
    param
}

/// What every predecessor knows; with `phis`, places holding different
/// values become pending parameters of `block`.
fn meet_memory(out: &[Option<Vec<Avail>>], preds: &[Block], block: Block, mut phis: Option<&mut Vec<PendingPhi>>) -> Vec<Avail> {
    let Some(first) = out[preds[0].index()].as_ref() else { return Vec::new() };
    let mut met = Vec::new();
    let mut created = 0;
    'places: for avail in first {
        let mut incoming = crate::scratch_vec![(preds[0], avail.held)];
        let mut region = avail.region;
        let mut invariant = avail.invariant;
        for &pred in &preds[1..] {
            let Some(other) = out[pred.index()].as_ref().and_then(|s| s.iter().find(|o| o.same_place(avail))) else { continue 'places };
            if other.region != region { region = None; }
            if !other.invariant { invariant = false; }
            incoming.push((pred, other.held));
        }
        if incoming.iter().all(|(_, held)| *held == avail.held) {
            met.push(Avail { region, invariant, ..avail.clone() });
        } else if let Some(phis) = phis.as_deref_mut() && created < 16 {
            phis.push(PendingPhi { block, ty: avail.ty, incoming, param: None });
            created += 1;
            met.push(Avail { region, invariant, held: Held::Phi(phis.len() - 1), ..avail.clone() });
        }
    }
    met
}

impl LirOptimization for GlobalMemoryForwarding {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let slots = MemoryModel::new(f, cfg);
        let loop_memory: HashMap<Block, LoopMemory> = natural_loops(cfg).iter()
            .map(|lp| (lp.header, LoopMemory::new(f, lp)))
            .collect();
        let entry_block = entry(f);
        let mut out: Vec<Option<Vec<Avail>>> = crate::scratch_vec![None; f.blocks.len()];
        let mut phis: Vec<PendingPhi> = Vec::new();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let resolve = |aliases: &[Option<Value>], value: Value| aliases.get(value.index()).copied().flatten().unwrap_or(value);
        let mut dead: Vec<Inst> = Vec::new();
        for &block in &cfg.rpo {
            let preds = &cfg.preds[block.index()];
            let mut state: Vec<Avail> = if block == entry_block || preds.is_empty() {
                Vec::new()
            } else if preds.iter().any(|&p| cfg.retreating(p, block)) {
                // A natural loop header: entry knowledge about places the loop
                // never writes survives every iteration.
                match loop_memory.get(&block) {
                    Some(memory) if preds.iter().all(|&p| !cfg.retreating(p, block) || cfg.dominates(block, p)) => {
                        let forward: Vec<Block> = preds.iter().copied().filter(|&p| !cfg.retreating(p, block)).collect();
                        let mut state = meet_memory(&out, &forward, block, None);
                        state.retain(|avail| avail.invariant || memory.preserves(&slots, avail.location()));
                        state
                    }
                    _ => Vec::new(),
                }
            } else {
                meet_memory(&out, preds, block, (preds.len() >= 2).then_some(&mut phis))
            };
            for inst in f.blocks[block.index()].insts.clone() {
                let data = f.insts[inst.index()].data.clone();
                match data {
                    InstData::Load { ty, flags, addr, offset } => {
                        let result = f.insts[inst.index()].results[0];
                        let base = resolve(&aliases, addr);
                        let probe = Avail { base, offset, ty, region: flags.alias_region, held: Held::Known(result), invariant: flags.invariant };
                        match state.iter().find(|avail| avail.same_place(&probe)).map(|avail| avail.held) {
                            Some(Held::Known(value)) => aliases[result.index()] = Some(value),
                            Some(Held::Phi(index)) => aliases[result.index()] = Some(materialize(f, &mut phis, index)),
                            None => state.push(probe),
                        }
                    }
                    InstData::Store { flags, value, addr, offset } => {
                        let base = resolve(&aliases, addr);
                        let value = resolve(&aliases, value);
                        let ty = f.value_type(value);
                        let written = Avail { base, offset, ty, region: flags.alias_region, held: Held::Known(value), invariant: false };
                        if flags.trusted && state.iter().any(|avail| avail.same_place(&written) && avail.held == written.held) {
                            dead.push(inst);
                            continue;
                        }
                        state.retain(|avail| avail.invariant || !slots.may_alias(written.location(), avail.location()));
                        state.push(written);
                    }
                    ref other if clobbers_memory(f, other) => state.retain(|avail| avail.invariant || f.call_leaves_region(inst, avail.region)),
                    _ => {}
                }
            }
            out[block.index()] = Some(state);
        }
        let forwarded = aliases.iter().any(Option::is_some);
        if !forwarded && dead.is_empty() { return false; }
        remove_insts(f, &dead);
        aliases.resize(f.value_types.len(), None);
        replace_uses(f, &aliases);
        true
    }
}

// ============================================================================
// GlobalDeadStoreElimination
// ============================================================================

/// A trusted store is dead when, on every path from it, its bytes are
/// overwritten before anything may read them. Backward must-analysis of the
/// locations "overwritten before read" at each block start (optimistic in
/// loops, iterated to a fixed point): a load forgets the locations it may
/// read, an impure call or a return forgets everything (the caller and the
/// runtime observe memory), a store adds its location.
struct GlobalDeadStoreElimination;

/// At most this many locations are tracked per program point.
const DSE_TRACKED: usize = 32;

fn covers(set: &[Location], location: Location) -> bool {
    set.iter().any(|e| {
        e.0 == location.0 && i64::from(e.1) <= i64::from(location.1)
            && i64::from(location.1) + i64::from(location.2) <= i64::from(e.1) + i64::from(e.2)
    })
}

impl GlobalDeadStoreElimination {
    /// The set at `block`'s start from the set at its end; dead stores are
    /// pushed into `dead` when given.
    fn transfer(f: &Function, slots: &MemoryModel, block: Block, mut set: Vec<Location>,
                mut dead: Option<&mut Vec<Inst>>) -> Vec<Location> {
        for &inst in f.blocks[block.index()].insts.iter().rev() {
            let data = &f.insts[inst.index()].data;
            match data {
                InstData::Store { flags, .. } => {
                    let location = access_location(f, data).unwrap();
                    if covers(&set, location) {
                        if flags.trusted && let Some(dead) = dead.as_deref_mut() { dead.push(inst); }
                    } else if set.len() < DSE_TRACKED {
                        set.push(location);
                    }
                }
                InstData::Load { .. } => {
                    let location = access_location(f, data).unwrap();
                    set.retain(|&e| !slots.may_alias(e, location));
                }
                other if clobbers_memory(f, other) => set.retain(|location| f.call_leaves_region(inst, location.3)),
                InstData::Return { .. } => set.clear(),
                _ => {}
            }
        }
        set.sort_unstable();
        set.dedup();
        set
    }

    /// Locations overwritten before read on every successor (unknown ones
    /// skipped: optimistic); `None` while no successor is known.
    fn exit_set(cfg: &Cfg, starts: &[Option<Vec<Location>>], block: Block) -> Option<Vec<Location>> {
        let succs = &cfg.succs[block.index()];
        if succs.is_empty() { return Some(Vec::new()); }
        let mut result: Option<Vec<Location>> = None;
        for succ in succs {
            let Some(set) = &starts[succ.index()] else { continue };
            result = Some(match result {
                None => set.clone(),
                Some(current) => {
                    let mut both: Vec<Location> = current.iter().copied().filter(|&l| covers(set, l)).collect();
                    both.extend(set.iter().copied().filter(|&l| covers(&current, l)));
                    both.sort_unstable();
                    both.dedup();
                    both
                }
            });
        }
        result
    }
}

impl LirOptimization for GlobalDeadStoreElimination {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        if !f.blocks.iter().flat_map(|b| &b.insts).any(|i| matches!(f.insts[i.index()].data, InstData::Store { .. })) {
            return false;
        }
        let slots = MemoryModel::new(f, cfg);
        let order: Vec<Block> = cfg.rpo.iter().rev().copied().collect();
        let mut starts: Vec<Option<Vec<Location>>> = crate::scratch_vec![None; f.blocks.len()];
        let mut stable = false;
        for _ in 0..12 {
            let mut changed = false;
            for &block in &order {
                let Some(exit) = Self::exit_set(cfg, &starts, block) else { continue };
                let start = Self::transfer(f, &slots, block, exit, None);
                if starts[block.index()].as_ref() != Some(&start) {
                    starts[block.index()] = Some(start);
                    changed = true;
                }
            }
            if !changed { stable = true; break; }
        }
        if !stable { return false; }
        let mut dead = Vec::new();
        for &block in &order {
            let exit = Self::exit_set(cfg, &starts, block).unwrap_or_default();
            Self::transfer(f, &slots, block, exit, Some(&mut dead));
        }
        if dead.is_empty() { return false; }
        remove_insts(f, &dead);
        true
    }
}

// ============================================================================
// SparseValueRangePropagation
// ============================================================================

/// Integer comparisons, branches, selects and low-bit masks decided by value
/// ranges (`ValueRanges`: ranges from definitions, narrowed by every
/// dominating branch condition and on each edge; loop parameters by widening
/// iteration). Covers repeated guards, bounds checks against known lengths,
/// and conditions implied by earlier ones (`x < 10` then `x < 20`).
struct SparseValueRangePropagation;

impl LirOptimization for SparseValueRangePropagation {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let Some(mut ranges) = ValueRanges::compute(f, cfg, &defs) else { return false };
        let mut rewrites: Vec<(Inst, InstData)> = Vec::new();
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let f_ref = &*f;
        ranges.walk(f_ref, cfg, &defs, false, &mut |inst, get| {
            let node = &f_ref.insts[inst.index()];
            let decided = |value: Value| {
                let range = get(value);
                if range.ulo > 0 { Some(true) } else if range.uhi == 0 { Some(false) } else { None }
            };
            match node.data {
                InstData::Brif { condition, .. } => {
                    if let Some(truth) = decided(condition) {
                        rewrites.extend(decided_branch(f_ref, inst, truth).map(|data| (inst, data)));
                    }
                }
                InstData::IcmpImm { cc, lhs, imm } => {
                    if let Some(truth) = get(lhs).decide(f_ref.value_type(lhs), cc, imm) {
                        rewrites.push((inst, InstData::Iconst { ty: types::I8, imm: i64::from(truth) }));
                    }
                }
                InstData::Icmp { cc, lhs, rhs } => {
                    if let Some(truth) = get(lhs).compare(cc, &get(rhs)) {
                        rewrites.push((inst, InstData::Iconst { ty: types::I8, imm: i64::from(truth) }));
                    }
                }
                InstData::Select { condition, if_true, if_false } => {
                    if let Some(truth) = decided(condition) {
                        aliases[node.results[0].index()] = Some(if truth { if_true } else { if_false });
                    }
                }
                InstData::IntBinImm { op: IntBinOp::Band, lhs, imm } => {
                    let ty = f_ref.value_type(lhs);
                    let low = imm as u64 & mask(ty);
                    if low & low.wrapping_add(1) == 0 && get(lhs).uhi <= low {
                        aliases[node.results[0].index()] = Some(lhs);
                    }
                }
                _ => {}
            }
        });
        apply(f, rewrites, &aliases)
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// SimplifyCfg
// ============================================================================

/// Branch simplification: `brif` on a constant or with two identical edges
/// becomes a jump; edges into blocks that only jump on are threaded through;
/// a block whose single predecessor jumps to it is merged into that
/// predecessor.
struct SimplifyCfg;

impl LirOptimization for SimplifyCfg {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let mut changed = false;
        // Constant and same-target branches.
        {
            let cfg = analyses.cfg(f);
            let defs = defs(f, cfg);
            let blocks = cfg.rpo.clone();
            for block in blocks {
                let last = terminator(f, block);
                let InstData::Brif { condition, then, otherwise } = f.insts[last.index()].data.clone() else { continue };
                let target = if let Some(c) = int_constant(f, &defs, condition) {
                    Some(if c != 0 { then } else { otherwise })
                } else if then == otherwise {
                    Some(then)
                } else {
                    None
                };
                if let Some(dest) = target {
                    f.insts[last.index()].data = InstData::Jump { dest };
                    changed = true;
                }
            }
        }
        if changed { analyses.invalidate(); }
        // Jump threading through blocks that contain only a jump. Only when
        // the block's parameters feed nothing but that jump: afterwards the
        // block no longer dominates its target, whose own uses of them would
        // be left undefined.
        let entry_block = entry(f);
        let uses = use_counts(f, analyses.cfg(f));
        let forwarding: Vec<Option<(ValueList, Edge)>> = f.blocks.iter().enumerate().map(|(index, data)| {
            let block = Block(index as u32);
            if block == entry_block || data.insts.len() != 1 { return None; }
            match &f.insts[data.insts[0].index()].data {
                InstData::Jump { dest } if dest.block != block => {
                    let local = |param: &Value| dest.args.iter().filter(|arg| *arg == param).count() as u32;
                    data.params.iter().all(|param| uses[param.index()] == local(param))
                        .then(|| (data.params.clone(), dest.clone()))
                }
                _ => None,
            }
        }).collect();
        let blocks: Vec<Block> = analyses.cfg(f).rpo.clone();
        for &block in &blocks {
            let last = terminator(f, block);
            let mut node_data = f.insts[last.index()].data.clone();
            let mut threaded = false;
            for edge in node_data.edges_mut() {
                // Follow a bounded chain of forwarding blocks.
                for _ in 0..8 {
                    let Some((params, dest)) = &forwarding[edge.block.index()] else { break };
                    let mapped: ValueList = dest.args.iter().map(|arg| {
                        params.iter().position(|p| p == arg).map_or(*arg, |i| edge.args[i])
                    }).collect();
                    // A forwarding block may use values defined elsewhere only
                    // when they dominate the new source; parameters are mapped.
                    *edge = Edge { block: dest.block, args: mapped };
                    threaded = true;
                }
            }
            if threaded {
                f.insts[last.index()].data = node_data;
                changed = true;
            }
        }
        if changed { analyses.invalidate(); }
        // Merge single-predecessor blocks into the predecessor that jumps
        // there, in one sweep: merging moves a block's edges to its
        // predecessor without changing any block's predecessor count, so the
        // counts computed up front stay valid.
        let cfg = analyses.cfg(f);
        let single_pred: Vec<bool> = cfg.preds.iter().map(|preds| preds.len() == 1).collect();
        let order = cfg.rpo.clone();
        let mut merged = crate::scratch_vec![false; f.blocks.len()];
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut any_merge = false;
        for block in order {
            if merged[block.index()] { continue; }
            loop {
                let last = terminator(f, block);
                let InstData::Jump { dest } = &f.insts[last.index()].data else { break };
                let target = dest.block;
                if target == block || target == entry_block || !single_pred[target.index()] || merged[target.index()] {
                    break;
                }
                let dest = dest.clone();
                let params = std::mem::take(&mut f.blocks[target.index()].params);
                for (param, arg) in params.iter().zip(&dest.args) {
                    aliases[param.index()] = Some(*arg);
                }
                let moved = std::mem::take(&mut f.blocks[target.index()].insts);
                // The emptied target becomes unreachable; give it a terminator
                // so the function verifies until it is compacted away.
                let (stub, _) = new_inst(f, target, InstData::Return { values: ValueList::new() }, &[]);
                f.blocks[target.index()].insts.push(stub);
                f.blocks[block.index()].insts.pop();
                for &inst in &moved { f.insts[inst.index()].block = block; }
                f.blocks[block.index()].insts.extend(moved);
                merged[target.index()] = true;
                any_merge = true;
            }
        }
        if any_merge {
            aliases.resize(f.value_types.len(), None);
            replace_uses(f, &aliases);
            analyses.invalidate();
            changed = true;
        }
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// AggressiveDeadCode
// ============================================================================

/// Aggressive dead code elimination (Cytron et al.): everything is dead until
/// proven live. Effects (stores, impure calls, untrusted loads, returns,
/// variable writes) are live; a live instruction makes its operands live and
/// the branches it is control dependent on live; a live block parameter makes
/// its incoming arguments and its predecessors' branches live. A dead `brif`
/// becomes a jump to its immediate post-dominator (skipping code nothing
/// needs); dead instructions and parameters go, including parameter cycles
/// that only feed each other. Branches in regions that never return are kept.
struct AggressiveDeadCode;

impl LirOptimization for AggressiveDeadCode {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let pdom = PostDominators::new(f, cfg);
        let defs = defs(f, cfg);
        let entry_block = entry(f);
        let mut param_of: Vec<Option<(Block, usize)>> = crate::scratch_vec![None; f.value_types.len()];
        for &block in &cfg.rpo {
            if block == entry_block { continue; }
            for (index, &param) in f.blocks[block.index()].params.iter().enumerate() {
                param_of[param.index()] = Some((block, index));
            }
        }
        let mut live = crate::scratch_vec![false; f.insts.len()];
        let mut live_param = crate::scratch_vec![false; f.value_types.len()];
        let mut live_block = crate::scratch_vec![false; f.blocks.len()];
        let mut work: Vec<Inst> = Vec::new();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                match &f.insts[inst.index()].data {
                    // Structural: kept, but a jump alone makes nothing else live.
                    InstData::Jump { .. } => live[inst.index()] = true,
                    InstData::Brif { .. } if pdom.reaches_exit(block) && cfg.succs[block.index()].iter().all(|s| pdom.reaches_exit(*s)) => {}
                    other if matches!(other, InstData::Brif { .. } | InstData::Return { .. }) || !removable(f, other) => {
                        live[inst.index()] = true;
                        work.push(inst);
                    }
                    _ => {}
                }
            }
        }
        // A block holding something live needs the branches it depends on.
        fn enliven(f: &Function, pdom: &PostDominators, block: Block, live: &mut [bool], live_block: &mut [bool], work: &mut Vec<Inst>) {
            if live_block[block.index()] { return; }
            live_block[block.index()] = true;
            for &controller in &pdom.control[block.index()] {
                let branch = terminator(f, controller);
                if !live[branch.index()] { live[branch.index()] = true; work.push(branch); }
            }
        }
        loop {
            let mut values: Vec<Value> = Vec::new();
            while let Some(inst) = work.pop() {
                enliven(f, &pdom, f.insts[inst.index()].block, &mut live, &mut live_block, &mut work);
                match &f.insts[inst.index()].data {
                    InstData::Brif { condition, .. } => values.push(*condition),
                    InstData::Jump { .. } => {}
                    other => values.extend(other.args()),
                }
                while let Some(value) = values.pop() {
                    if let Some(def) = defs[value.index()] {
                        if !live[def.index()] { live[def.index()] = true; work.push(def); }
                    } else if let Some((block, index)) = param_of[value.index()] && !live_param[value.index()] {
                        // The value depends on the path taken into `block`.
                        live_param[value.index()] = true;
                        for &pred in &cfg.preds[block.index()] {
                            let branch = terminator(f, pred);
                            if !live[branch.index()] { live[branch.index()] = true; work.push(branch); }
                            enliven(f, &pdom, pred, &mut live, &mut live_block, &mut work);
                            for edge in f.insts[branch.index()].data.edges() {
                                if edge.block == block { values.push(edge.args[index]); }
                            }
                        }
                    }
                }
            }
            // A dead branch jumps to its post-dominator; keep it when that
            // block takes live parameters (they depend on the path taken).
            let mut revived = false;
            for &block in &cfg.rpo {
                let branch = terminator(f, block);
                if live[branch.index()] { continue; }
                let target = pdom.ipdom[block.index()];
                let keep = target == usize::MAX || target == pdom.exit
                    || f.blocks[target].params.iter().any(|p| live_param[p.index()]);
                if keep {
                    live[branch.index()] = true;
                    work.push(branch);
                    revived = true;
                }
            }
            if !revived { break; }
        }
        let mut changed = false;
        for &block in &cfg.rpo {
            let branch = terminator(f, block);
            if !live[branch.index()] {
                let target = Block(pdom.ipdom[block.index()] as u32);
                let args = f.blocks[target.index()].params.clone();
                f.insts[branch.index()].data = InstData::Jump { dest: Edge { block: target, args } };
                changed = true;
            }
            let before = f.blocks[block.index()].insts.len();
            f.blocks[block.index()].insts.retain(|&inst| inst == branch || live[inst.index()]);
            changed |= f.blocks[block.index()].insts.len() != before;
        }
        let dead_params: Vec<Vec<bool>> = f.blocks.iter().enumerate().map(|(index, data)| {
            if Block(index as u32) == entry_block || !cfg.reachable(Block(index as u32)) {
                crate::scratch_vec![false; data.params.len()]
            } else {
                data.params.iter().map(|p| !live_param[p.index()]).collect()
            }
        }).collect();
        if dead_params.iter().flatten().any(|&dead| dead) {
            changed = true;
            for (block, flags) in dead_params.iter().enumerate() {
                let mut index = 0;
                f.blocks[block].params.retain(|_| { let keep = !flags[index]; index += 1; keep });
            }
            for block in 0..f.blocks.len() {
                let Some(&last) = f.blocks[block].insts.last() else { continue };
                for edge in f.insts[last.index()].data.edges_mut() {
                    let flags = &dead_params[edge.block.index()];
                    if !flags.contains(&true) { continue; }
                    let mut index = 0;
                    edge.args.retain(|_| { let keep = !flags[index]; index += 1; keep });
                }
            }
        }
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// LoopInvariantCodeMotion
// ============================================================================

/// Instructions of a loop whose operands are defined outside it (or by other
/// invariant instructions) move to the loop's preheader (created when
/// missing), innermost loops first so code can climb several levels. Pure
/// instructions and trusted loads never trap, so they may run even when the
/// loop body would not have; loads only move when nothing in the loop may
/// write their location; pure calls only from blocks that run every
/// iteration. Cold blocks keep their code; constants only move with the code
/// that uses them.
struct LoopInvariantCodeMotion;

fn hoistable(f: &Function, cfg: &Cfg, slots: &MemoryModel, lp: &Loop, memory: &LoopMemory, block: Block, data: &InstData) -> bool {
    match data {
        InstData::Iconst { .. } | InstData::F64const { .. } | InstData::IntBin { .. } | InstData::IntBinImm { .. }
        | InstData::Ineg { .. } | InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::FloatBin { .. }
        | InstData::FloatUn { .. } | InstData::Fcmp { .. } | InstData::Select { .. }
        | InstData::StackAddr { .. } => true,
        // Range-checked conversions are undefined before their check.
        InstData::Conv { op, .. } => !op.may_be_undefined(),
        // Invariant memory is never written while the function runs.
        InstData::Load { flags, .. } => flags.trusted && (flags.invariant || memory.preserves(slots, access_location(f, data).unwrap())),
        InstData::Call { func, .. } => f.ext_funcs[func.index()].pure && lp.latches.iter().all(|&latch| cfg.dominates(block, latch)),
        _ => false,
    }
}

/// The instructions of `lp` to hoist, in definition order: invariant ones,
/// constants only when a hoisted instruction uses them. Empty when nothing
/// but constants would move.
fn loop_invariants(f: &Function, cfg: &Cfg, slots: &MemoryModel, lp: &Loop,
                   value_block: &dyn Fn(Value) -> Option<Block>) -> Vec<Inst> {
    let memory = LoopMemory::new(f, lp);
    let mut invariant: HashSet<Value> = HashSet::default();
    let mut order = Vec::new();
    for &block in &lp.blocks {
        if f.blocks[block.index()].cold { continue; }
        for &inst in &f.blocks[block.index()].insts {
            let node = &f.insts[inst.index()];
            let [result] = node.results.as_slice() else { continue };
            if !hoistable(f, cfg, slots, lp, &memory, block, &node.data) { continue; }
            let outside = |value: &Value| invariant.contains(value) || value_block(*value).is_none_or(|b| !lp.contains(b));
            if node.data.args().iter().all(outside) {
                invariant.insert(*result);
                order.push(inst);
            }
        }
    }
    let is_constant = |inst: Inst| matches!(f.insts[inst.index()].data, InstData::Iconst { .. } | InstData::F64const { .. });
    let mut needed: HashSet<Value> = HashSet::default();
    let mut hoist = Vec::new();
    for &inst in order.iter().rev() {
        if !is_constant(inst) || needed.contains(&f.insts[inst.index()].results[0]) {
            needed.extend(f.insts[inst.index()].data.args());
            hoist.push(inst);
        }
    }
    if hoist.iter().all(|&inst| is_constant(inst)) { return Vec::new(); }
    hoist.reverse();
    hoist
}

impl LirOptimization for LoopInvariantCodeMotion {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let mut changed = false;
        // Preheaders for the loops with something to hoist.
        loop {
            let cfg = analyses.cfg(f);
            let blocks = def_blocks(f, cfg);
            let slots = MemoryModel::new(f, cfg);
            let mut created = false;
            for lp in natural_loops(cfg) {
                if loop_invariants(f, cfg, &slots, &lp, &|v| blocks[v.index()]).is_empty() { continue; }
                if let Some((_, true)) = preheader(f, cfg, &lp, true) {
                    created = true;
                    break;
                }
            }
            if !created { break; }
            analyses.invalidate();
            changed = true;
        }
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let blocks = def_blocks(f, cfg);
        let slots = MemoryModel::new(f, cfg);
        for lp in natural_loops(cfg) {
            let Some((pre, _)) = preheader(f, cfg, &lp, false) else { continue };
            // Placement changes as inner loops hoist: read it from `f`.
            let hoist = {
                let fr = &*f;
                let value_block = |value: Value| match defs[value.index()] {
                    Some(inst) => Some(fr.insts[inst.index()].block),
                    None => blocks[value.index()],
                };
                loop_invariants(fr, cfg, &slots, &lp, &value_block)
            };
            if hoist.is_empty() { continue; }
            let moving: HashSet<Inst> = hoist.iter().copied().collect();
            for &block in &lp.blocks {
                f.blocks[block.index()].insts.retain(|inst| !moving.contains(inst));
            }
            for inst in hoist {
                let position = f.blocks[pre.index()].insts.len() - 1;
                insert_inst(f, pre, position, inst);
            }
            changed = true;
        }
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// LoopScalarPromotion
// ============================================================================

/// Memory a loop writes through a loop-invariant `writable` address (a fixed
/// VM slot) lives in a variable while the loop runs: one load in the
/// preheader, a store on every edge leaving the loop, SSA in between, and no
/// load or store per iteration. Every access in the loop that may overlap the
/// location must be that exact access, and every call in the loop must leave
/// its region untouched. An exit taken before the loop wrote the location
/// stores back the value it already holds, which `writable` memory allows
/// (nothing observes it but the function's calls). LLVM cannot do this: it
/// cannot prove that no other thread sees the memory.
struct LoopScalarPromotion;

/// A promotable location: (address, offset, type, flags of its accesses).
type Promotion = (Value, i32, Type, MemFlagsData);

/// The locations of `lp` to promote.
fn promotions(f: &Function, memory: &MemoryModel, lp: &Loop, blocks: &[Option<Block>]) -> Vec<Promotion> {
    let mut accesses: Vec<(Location, Type, MemFlagsData, bool)> = Vec::new();
    let mut calls: Vec<Inst> = Vec::new();
    for &block in &lp.blocks {
        for &inst in &f.blocks[block.index()].insts {
            let data = &f.insts[inst.index()].data;
            match data {
                InstData::Load { ty, flags, .. } => accesses.push((access_location(f, data).unwrap(), *ty, *flags, false)),
                InstData::Store { flags, value, .. } => {
                    accesses.push((access_location(f, data).unwrap(), f.value_type(*value), *flags, true));
                }
                _ if clobbers_memory(f, data) => calls.push(inst),
                _ => {}
            }
        }
    }
    let mut found: Vec<Promotion> = Vec::new();
    for &(location, ty, flags, store) in &accesses {
        let (addr, offset, _, region) = location;
        if !store || !flags.writable || !flags.trusted || region.is_none() { continue; }
        if found.iter().any(|&(a, o, t, _)| (a, o, t) == (addr, offset, ty)) { continue; }
        if blocks[addr.index()].is_some_and(|block| lp.contains(block)) { continue; }
        let exact = |&(other, other_ty, other_flags, _): &(Location, Type, MemFlagsData, bool)| {
            !memory.may_alias(other, location)
                || (other.0 == addr && other.1 == offset && other_ty == ty && other_flags.writable && !other_flags.invariant)
        };
        if !accesses.iter().all(exact) { continue; }
        if !calls.iter().all(|&call| f.call_leaves_region(call, region)) { continue; }
        found.push((addr, offset, ty, flags));
    }
    found
}

impl LirOptimization for LoopScalarPromotion {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let mut changed = false;
        // One loop per round: promotion adds blocks (preheaders, exit
        // stores), and the stores it leaves in an enclosing loop may be
        // promoted there next.
        loop {
            let cfg = analyses.cfg(f);
            let blocks = def_blocks(f, cfg);
            let memory = MemoryModel::new(f, cfg);
            let Some((lp, found)) = natural_loops(cfg).into_iter()
                .find_map(|lp| { let found = promotions(f, &memory, &lp, &blocks); (!found.is_empty()).then_some((lp, found)) })
            else { break };
            let preds = cfg.preds.clone();
            let Some((pre, _)) = preheader(f, cfg, &lp, true) else { break };
            changed = true;
            // Edges leaving the loop: (source, successor slot, target).
            let mut exits: Vec<(Block, usize, Block)> = Vec::new();
            for &block in &lp.blocks {
                for (slot, edge) in f.insts[terminator(f, block).index()].data.edges().iter().enumerate() {
                    if !lp.contains(edge.block) { exits.push((block, slot, edge.block)); }
                }
            }
            // Where each exit stores: the target itself when only the loop
            // enters it, else a new block on the edge.
            let mut landings: Vec<Block> = Vec::new();
            for &(source, slot, target) in &exits {
                let only_loop = preds[target.index()].iter().all(|&pred| lp.contains(pred));
                if only_loop {
                    if !landings.contains(&target) { landings.push(target); }
                    continue;
                }
                let landing = Block(f.blocks.len() as u32);
                f.blocks.push(BlockData { cold: f.blocks[target.index()].cold, ..BlockData::default() });
                let last = terminator(f, source);
                let edge = f.insts[last.index()].data.edges_mut().into_iter().nth(slot).expect("exit edge");
                let dest = Edge { block: target, args: std::mem::take(&mut edge.args) };
                edge.block = landing;
                let (jump, _) = new_inst(f, landing, InstData::Jump { dest }, &[]);
                insert_inst(f, landing, 0, jump);
                landings.push(landing);
            }
            for (addr, offset, ty, flags) in found {
                let flags = flags.with_invariant(false);
                f.variables.push(ty);
                let var = Variable(f.variables.len() as u32 - 1);
                let initial = insert_before_terminator(f, pre, InstData::Load { ty, flags, addr, offset }, ty);
                let (def, _) = new_inst(f, pre, InstData::DefVar { var, value: initial }, &[]);
                let position = f.blocks[pre.index()].insts.len() - 1;
                insert_inst(f, pre, position, def);
                for &block in &lp.blocks {
                    for index in 0..f.blocks[block.index()].insts.len() {
                        let inst = f.blocks[block.index()].insts[index];
                        let node = &mut f.insts[inst.index()];
                        let same = |a: Value, o: i32| a == addr && o == offset;
                        node.data = match node.data {
                            InstData::Load { ty: load_ty, addr: a, offset: o, .. } if same(a, o) && load_ty == ty => InstData::UseVar { var },
                            InstData::Store { value, addr: a, offset: o, .. } if same(a, o) => InstData::DefVar { var, value },
                            ref other => other.clone(),
                        };
                    }
                }
                for &landing in &landings {
                    let (read, results) = new_inst(f, landing, InstData::UseVar { var }, &[ty]);
                    let (store, _) = new_inst(f, landing, InstData::Store { flags, value: results[0], addr, offset }, &[]);
                    insert_inst(f, landing, 0, store);
                    insert_inst(f, landing, 0, read);
                }
            }
            analyses.invalidate();
        }
        if changed {
            SsaConstruction.run(f, analyses);
            analyses.invalidate();
        }
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// Induction variables
// ============================================================================

/// A basic induction variable: header parameter `index` that every back edge
/// advances by the constant `step`.
struct BasicIv {
    index: usize,
    param: Value,
    step: i64,
}

fn basic_ivs(f: &Function, defs: &[Option<Inst>], lp: &Loop) -> Vec<BasicIv> {
    let header = lp.header;
    let mut ivs = Vec::new();
    for (index, &param) in f.blocks[header.index()].params.iter().enumerate() {
        let ty = f.value_type(param);
        if !ty.is_int() { continue; }
        let mut step: Option<i64> = None;
        let mut basic = true;
        for &latch in &lp.latches {
            for edge in f.insts[terminator(f, latch).index()].data.edges() {
                if edge.block != header { continue; }
                match def_data(f, defs, edge.args[index]) {
                    Some(&InstData::IntBinImm { op: IntBinOp::Iadd, lhs, imm })
                        if lhs == param && step.is_none_or(|s| s == normalize(ty, imm)) => step = Some(normalize(ty, imm)),
                    _ => basic = false,
                }
            }
        }
        if basic && let Some(step) = step {
            ivs.push(BasicIv { index, param, step });
        }
    }
    ivs
}

/// The header's predecessors outside the loop with the arguments each passes
/// (`None` when one passes different ones on two edges).
fn entry_args(f: &Function, cfg: &Cfg, lp: &Loop) -> Option<Vec<(Block, ValueList)>> {
    cfg.preds[lp.header.index()].iter()
        .filter(|&&p| !lp.contains(p))
        .map(|&p| edge_args(f, p, lp.header).map(|args| (p, args)))
        .collect()
}

/// Adds a header parameter of type `ty` to `lp`: each entry predecessor
/// passes `init(pred, its args)`, each latch `step(latch, param)`; both build
/// their value with instructions placed before the predecessor's terminator.
fn add_loop_param(f: &mut Function, cfg: &Cfg, lp: &Loop, ty: Type, entries: &[(Block, ValueList)],
                  init: &dyn Fn(&mut Function, Block, &[Value]) -> Value,
                  step: &dyn Fn(&mut Function, Block, Value) -> Value) -> Value {
    let header = lp.header;
    let param = new_value(f, ty);
    let values: Vec<(Block, Value)> = cfg.preds[header.index()].iter().map(|&pred| {
        let value = match entries.iter().find(|(p, _)| *p == pred) {
            Some((_, args)) => init(f, pred, args),
            None => step(f, pred, param),
        };
        (pred, value)
    }).collect();
    f.blocks[header.index()].params.push(param);
    for (pred, value) in values { push_edge_arg(f, pred, header, value); }
    param
}

/// Induction variable simplification:
/// - two basic induction variables with the same step and the same initial
///   value on every entry edge are one (the second is replaced);
/// - a narrow induction variable extended to I64 (`sextend`/`uextend`) whose
///   increments provably never wrap (value ranges at each increment) gets a
///   parallel I64 induction variable that replaces the extensions.
struct InductionVariableSimplification;

impl LirOptimization for InductionVariableSimplification {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let loops = natural_loops(cfg);
        if loops.is_empty() { return false; }
        let defs = defs(f, cfg);
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = false;
        // Extensions of each value (for widening).
        let mut extensions: HashMap<Value, Vec<(Inst, ConvOp)>> = HashMap::default();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                if let InstData::Conv { op: op @ (ConvOp::Sextend | ConvOp::Uextend), ty: types::I64, arg } = f.insts[inst.index()].data {
                    extensions.entry(arg).or_default().push((inst, op));
                }
            }
        }
        // Wrap-freedom of every `iadd_imm` at its definition: (signed, unsigned).
        let mut no_wrap: HashMap<Value, (bool, bool)> = HashMap::default();
        let wants_ranges = loops.iter().any(|lp| basic_ivs(f, &defs, lp).iter().any(|iv| extensions.contains_key(&iv.param)));
        if wants_ranges && let Some(mut ranges) = ValueRanges::compute(f, cfg, &defs) {
            let fr = &*f;
            ranges.walk(fr, cfg, &defs, false, &mut |inst, get| {
                let node = &fr.insts[inst.index()];
                if let InstData::IntBinImm { op: IntBinOp::Iadd, lhs, imm } = node.data {
                    let ty = fr.value_type(lhs);
                    let (range, imm) = (get(lhs), normalize(ty, imm));
                    let signed = i128::from(range.shi) + i128::from(imm) <= i128::from(signed_max(ty))
                        && i128::from(range.slo) + i128::from(imm) >= i128::from(signed_min(ty));
                    let unsigned = imm >= 0 && range.uhi.checked_add(imm as u64).is_some_and(|hi| hi <= mask(ty));
                    no_wrap.insert(node.results[0], (signed, unsigned));
                }
            });
        }
        for lp in &loops {
            let ivs = basic_ivs(f, &defs, lp);
            let Some(entries) = entry_args(f, cfg, lp) else { continue };
            // Duplicates.
            for (i, a) in ivs.iter().enumerate() {
                if aliases[a.param.index()].is_some() { continue; }
                for b in &ivs[i + 1..] {
                    if aliases[b.param.index()].is_none() && a.step == b.step
                        && f.value_type(a.param) == f.value_type(b.param)
                        && entries.iter().all(|(_, args)| args[a.index] == args[b.index])
                    {
                        aliases[b.param.index()] = Some(a.param);
                        changed = true;
                    }
                }
            }
            // Widening.
            for iv in &ivs {
                if aliases[iv.param.index()].is_some() || f.value_type(iv.param) == types::I64 { continue; }
                let Some(uses) = extensions.get(&iv.param) else { continue };
                let increments: Vec<Value> = lp.latches.iter()
                    .filter_map(|&latch| edge_args(f, latch, lp.header).map(|args| args[iv.index]))
                    .collect();
                if increments.len() != lp.latches.len() { continue; }
                for op in [ConvOp::Sextend, ConvOp::Uextend] {
                    let replaced: Vec<Inst> = uses.iter().filter(|(_, o)| *o == op).map(|(inst, _)| *inst).collect();
                    if replaced.is_empty() { continue; }
                    let proven = increments.iter().all(|inc| {
                        no_wrap.get(inc).is_some_and(|&(signed, unsigned)| if op == ConvOp::Sextend { signed } else { unsigned })
                    });
                    if !proven { continue; }
                    let index = iv.index;
                    let step = iv.step;
                    let wide = add_loop_param(f, cfg, lp, types::I64, &entries,
                        &|f, pred, args| insert_before_terminator(f, pred, InstData::Conv { op, ty: types::I64, arg: args[index] }, types::I64),
                        &|f, latch, param| insert_before_terminator(f, latch, InstData::IntBinImm { op: IntBinOp::Iadd, lhs: param, imm: step }, types::I64));
                    if aliases.len() < f.value_types.len() { aliases.resize(f.value_types.len(), None); }
                    for inst in replaced {
                        aliases[f.insts[inst.index()].results[0].index()] = Some(wide);
                    }
                    changed = true;
                }
            }
        }
        if changed {
            aliases.resize(f.value_types.len(), None);
            replace_uses(f, &aliases);
        }
        changed
    }
}

/// Loop strength reduction: inside a loop, `iv * c` (a constant that is not a
/// power of two) and `base + (iv << k)` / `base + iv * c` (`base` loop
/// invariant: address arithmetic) become a new induction variable that starts
/// at the expression's entry value and advances by `step * c` on every back
/// edge. Wrapping arithmetic keeps the two equal modulo 2^n.
struct LoopStrengthReduction;

impl LirOptimization for LoopStrengthReduction {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let loops = natural_loops(cfg);
        if loops.is_empty() { return false; }
        let defs = defs(f, cfg);
        let blocks = def_blocks(f, cfg);
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut changed = false;
        for lp in &loops {
            let ivs = basic_ivs(f, &defs, lp);
            if ivs.is_empty() { continue; }
            let Some(entries) = entry_args(f, cfg, lp) else { continue };
            let invariant = |value: Value| blocks.get(value.index()).copied().flatten().is_some_and(|b| !lp.contains(b));
            // (derived instruction, induction variable, factor, invariant base)
            let mut candidates: Vec<(Inst, usize, i64, Option<Value>)> = Vec::new();
            for &block in &lp.blocks {
                if f.blocks[block.index()].cold { continue; }
                for &inst in &f.blocks[block.index()].insts {
                    let node = &f.insts[inst.index()];
                    let scaled = |value: Value| -> Option<(usize, i64)> {
                        let ty = f.value_type(value);
                        match def_data(f, &defs, value)? {
                            &InstData::IntBinImm { op: IntBinOp::Imul, lhs, imm } => {
                                ivs.iter().position(|iv| iv.param == lhs).map(|i| (i, normalize(ty, imm)))
                            }
                            &InstData::IntBinImm { op: IntBinOp::Ishl, lhs, imm } => {
                                let k = (imm as u64 & u64::from(ty.bits() - 1)) as u32;
                                ivs.iter().position(|iv| iv.param == lhs).map(|i| (i, normalize(ty, 1i64.wrapping_shl(k))))
                            }
                            _ => None,
                        }
                    };
                    match node.data {
                        InstData::IntBinImm { op: IntBinOp::Imul, lhs, imm } => {
                            let ty = f.value_type(lhs);
                            let c = normalize(ty, imm);
                            if let Some(i) = ivs.iter().position(|iv| iv.param == lhs)
                                && !matches!(c, -1..=1) && (c as u64 & mask(ty)).count_ones() > 1
                            {
                                candidates.push((inst, i, c, None));
                            }
                        }
                        InstData::IntBin { op: IntBinOp::Iadd, lhs, rhs } => {
                            for (base, term) in [(lhs, rhs), (rhs, lhs)] {
                                if invariant(base) && let Some((i, c)) = scaled(term) {
                                    candidates.push((inst, i, c, Some(base)));
                                    break;
                                }
                            }
                        }
                        _ => {}
                    }
                }
            }
            for (inst, iv, factor, base) in candidates.into_iter().take(4) {
                let result = f.insts[inst.index()].results[0];
                let ty = f.value_type(result);
                let (index, step) = (ivs[iv].index, normalize(ty, ivs[iv].step.wrapping_mul(factor)));
                let reduced = add_loop_param(f, cfg, lp, ty, &entries,
                    &|f, pred, args| {
                        let scaled = insert_before_terminator(f, pred, InstData::IntBinImm { op: IntBinOp::Imul, lhs: args[index], imm: factor }, ty);
                        match base {
                            Some(base) => insert_before_terminator(f, pred, InstData::IntBin { op: IntBinOp::Iadd, lhs: base, rhs: scaled }, ty),
                            None => scaled,
                        }
                    },
                    &|f, latch, param| insert_before_terminator(f, latch, InstData::IntBinImm { op: IntBinOp::Iadd, lhs: param, imm: step }, ty));
                aliases[result.index()] = Some(reduced);
                changed = true;
            }
        }
        if changed {
            aliases.resize(f.value_types.len(), None);
            replace_uses(f, &aliases);
        }
        changed
    }
}

// ============================================================================
// MemoryForwarding
// ============================================================================

/// Store-to-load and load-to-load forwarding with dead and redundant store
/// elimination, along dominator-tree paths of single-predecessor blocks.
/// Any call that is not `pure` may read or write any memory. Trusted stores
/// are removed when overwritten in the same block before any possible read,
/// or when they write the value the location is known to hold
/// (re-materializing an unchanged VM register).
struct MemoryForwarding;

#[derive(Clone)]
struct MemEntry {
    base: Value,
    offset: i32,
    size: u32,
    ty: Type,
    region: Option<u32>,
    value: Value,
    /// The store that wrote `value`, while nothing may have read it.
    pending_store: Option<Inst>,
}

impl LirOptimization for MemoryForwarding {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let slots = MemoryModel::new(f, cfg);
        let f_ref = &*f;
        let mut aliases: Vec<Option<Value>> = crate::scratch_vec![None; f.value_types.len()];
        let mut dead: Vec<Inst> = Vec::new();
        let mut states: Vec<Option<Vec<MemEntry>>> = crate::scratch_vec![None; f.blocks.len()];
        let resolve = |value: Value, aliases: &[Option<Value>]| aliases[value.index()].unwrap_or(value);
        walk_dominators(cfg, entry(f_ref), |block| {
            // Inherit the parent's state only through a single-predecessor edge.
            let preds = &cfg.preds[block.index()];
            let mut state: Vec<MemEntry> = match (preds.as_slice(), cfg.idom[block.index()]) {
                ([pred], Some(parent)) if *pred == parent => states[parent.index()].clone().unwrap_or_default(),
                _ => Vec::new(),
            };
            // Pending stores are only removable inside their own block.
            for entry in &mut state { entry.pending_store = None; }
            for &inst in &f_ref.blocks[block.index()].insts {
                let node = &f_ref.insts[inst.index()];
                match &node.data {
                    InstData::Load { ty, flags, addr, offset } => {
                        let base = resolve(*addr, &aliases);
                        let key = (base, *offset, ty.bytes(), flags.alias_region);
                        if let Some(entry) = state.iter().find(|e| e.base == base && e.offset == *offset && e.ty == *ty) {
                            aliases[node.results[0].index()] = Some(entry.value);
                        } else {
                            state.push(MemEntry { base, offset: *offset, size: ty.bytes(), ty: *ty,
                                region: flags.alias_region, value: node.results[0], pending_store: None });
                        }
                        // Anything this load may observe has been read.
                        for entry in &mut state {
                            if slots.may_alias(key, (entry.base, entry.offset, entry.size, entry.region)) {
                                entry.pending_store = None;
                            }
                        }
                    }
                    InstData::Store { flags, value, addr, offset } => {
                        let base = resolve(*addr, &aliases);
                        let value = resolve(*value, &aliases);
                        let ty = f_ref.value_type(value);
                        let key = (base, *offset, ty.bytes(), flags.alias_region);
                        let exact = state.iter().position(|e| e.base == base && e.offset == *offset && e.ty == ty);
                        if flags.trusted && let Some(index) = exact && state[index].value == value {
                            // The location already holds this value.
                            dead.push(inst);
                            continue;
                        }
                        if let Some(index) = exact && let Some(previous) = state[index].pending_store {
                            // Overwritten before anything could read it.
                            dead.push(previous);
                        }
                        state.retain(|e| !slots.may_alias(key, (e.base, e.offset, e.size, e.region)));
                        state.push(MemEntry { base, offset: *offset, size: ty.bytes(), ty, region: flags.alias_region,
                            value, pending_store: flags.trusted.then_some(inst) });
                    }
                    other if clobbers_memory(f_ref, other) => state.retain(|entry| f_ref.call_leaves_region(inst, entry.region)),
                    _ => {}
                }
            }
            states[block.index()] = Some(state);
        }, |_, ()| {});
        if aliases.iter().all(Option::is_none) && dead.is_empty() {
            return false;
        }
        remove_insts(f, &dead);
        replace_uses(f, &aliases);
        true
    }
}

// ============================================================================
// GuardFolding
// ============================================================================

/// Branches and comparisons decided by dominating branch conditions. Entering
/// a block whose only predecessor ends in `brif c` gives `c` a known truth;
/// when `c` is a comparison of `x` with a constant, `x` also gets unsigned and
/// signed ranges. Later comparisons implied by those facts become constants
/// and `brif`s on them become jumps (repeated guards, bounds checks).
struct GuardFolding;

impl LirOptimization for GuardFolding {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let f_ref = &*f;
        let facts = std::cell::RefCell::new(TruthFacts::default());
        let mut decided_branches: Vec<(Inst, bool)> = Vec::new();
        let mut decided_values: Vec<(Inst, bool)> = Vec::new();
        walk_dominators(cfg, entry(f_ref), |block| {
            let mut facts = facts.borrow_mut();
            let mark = facts.mark();
            // A branch condition is known in a successor it alone leads to.
            if let [pred] = cfg.preds[block.index()].as_slice() {
                let last = terminator(f_ref, *pred);
                if let InstData::Brif { condition, then, otherwise } = &f_ref.insts[last.index()].data
                    && then.block != otherwise.block
                {
                    facts.assume(f_ref, &defs, *condition, then.block == block, 0);
                }
            }
            for &inst in &f_ref.blocks[block.index()].insts {
                let node = &f_ref.insts[inst.index()];
                match &node.data {
                    InstData::Brif { condition, .. } => {
                        if let Some(truth) = facts.decide(f_ref, &defs, *condition, 0) {
                            decided_branches.push((inst, truth));
                        }
                    }
                    InstData::Icmp { .. } | InstData::IcmpImm { .. } => {
                        if let Some(truth) = facts.decide(f_ref, &defs, node.results[0], 0) {
                            decided_values.push((inst, truth));
                        }
                    }
                    _ => {}
                }
            }
            mark
        }, |_, mark| facts.borrow_mut().rollback(mark));
        let changed = !decided_branches.is_empty() || !decided_values.is_empty();
        for (inst, truth) in decided_values {
            rewrite_inst(f, inst, InstData::Iconst { ty: types::I8, imm: i64::from(truth) });
        }
        for (inst, truth) in decided_branches {
            if let Some(data) = decided_branch(f, inst, truth) { f.insts[inst.index()].data = data; }
        }
        changed
    }

    fn invalidates_cfg(&self) -> bool { true }
}

// ============================================================================
// DeadCode
// ============================================================================

/// Unused side-effect-free instructions and unused block parameters (the
/// entry block's are the function's parameters and stay).
struct DeadCode;

impl LirOptimization for DeadCode {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        // Linear: use counts are computed once and decremented as
        // instructions and parameters die (a worklist), never recomputed.
        let cfg = analyses.cfg(f);
        let mut uses = use_counts(f, cfg);
        let defs = defs(f, cfg);
        let entry_block = entry(f);
        let blocks = cfg.rpo.clone();
        let preds = cfg.preds.clone();
        let mut dead = crate::scratch_vec![false; f.insts.len()];
        let mut dead_count = 0usize;
        // Block parameter -> (block, index) for parameters of reachable blocks.
        let mut param_of: HashMap<Value, (Block, usize)> = HashMap::default();
        for &block in &blocks {
            if block == entry_block { continue; }
            for (index, &param) in f.blocks[block.index()].params.iter().enumerate() {
                param_of.insert(param, (block, index));
            }
        }
        let mut dead_params: Vec<Vec<bool>> = f.blocks.iter().map(|b| crate::scratch_vec![false; b.params.len()]).collect();
        let mut work: Vec<Value> = (0..f.value_types.len() as u32).map(Value).filter(|v| uses[v.index()] == 0).collect();
        while let Some(value) = work.pop() {
            if let Some(inst) = defs[value.index()] {
                let node = &f.insts[inst.index()];
                if dead[inst.index()] || !removable(f, &node.data) || node.results.iter().any(|r| uses[r.index()] != 0) {
                    continue;
                }
                dead[inst.index()] = true;
                dead_count += 1;
                for arg in node.data.args() {
                    uses[arg.index()] -= 1;
                    if uses[arg.index()] == 0 { work.push(arg); }
                }
            } else if let Some(&(block, index)) = param_of.get(&value) {
                if dead_params[block.index()][index] { continue; }
                dead_params[block.index()][index] = true;
                // The argument each predecessor passes for it dies with it.
                for &pred in &preds[block.index()] {
                    let last = terminator(f, pred);
                    for edge in f.insts[last.index()].data.edges() {
                        if edge.block != block { continue; }
                        let arg = edge.args[index];
                        uses[arg.index()] -= 1;
                        if uses[arg.index()] == 0 { work.push(arg); }
                    }
                }
            }
        }
        let removed_params = dead_params.iter().flatten().filter(|&&d| d).count();
        if dead_count == 0 && removed_params == 0 {
            return false;
        }
        for block in &mut f.blocks {
            block.insts.retain(|inst| !dead[inst.index()]);
        }
        if removed_params > 0 {
            for (block, flags) in dead_params.iter().enumerate() {
                if !flags.contains(&true) { continue; }
                let mut index = 0;
                f.blocks[block].params.retain(|_| { let keep = !flags[index]; index += 1; keep });
            }
            for block in 0..f.blocks.len() {
                let Some(&last) = f.blocks[block].insts.last() else { continue };
                for edge in f.insts[last.index()].data.edges_mut() {
                    let flags = &dead_params[edge.block.index()];
                    if !flags.contains(&true) { continue; }
                    let mut index = 0;
                    edge.args.retain(|_| { let keep = !flags[index]; index += 1; keep });
                }
            }
        }
        true
    }
}

// ============================================================================
// ColdPropagation / Compact
// ============================================================================

/// A block all of whose predecessors are cold is cold too (out-of-line
/// layout and unlikely branch weights reach the whole cold region).
struct ColdPropagation;

impl LirOptimization for ColdPropagation {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let entry_block = entry(f);
        let mut changed = false;
        loop {
            let mut grew = false;
            for &block in &cfg.rpo {
                if block == entry_block || f.blocks[block.index()].cold { continue; }
                let preds = &cfg.preds[block.index()];
                if !preds.is_empty() && preds.iter().all(|p| f.blocks[p.index()].cold) {
                    f.blocks[block.index()].cold = true;
                    grew = true;
                }
            }
            if !grew { break; }
            changed = true;
        }
        changed
    }
}

/// Drop unreachable blocks and renumber the rest in reverse postorder.
struct Compact;

impl LirOptimization for Compact {
    fn run(&self, f: &mut Function, _analyses: &mut Analyses) -> bool {
        let before = f.blocks.len();
        compact(f);
        f.blocks.len() != before
    }

    fn invalidates_cfg(&self) -> bool { true }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;
    use super::*;

    fn host(params: &[Type], returns: &[Type]) -> Signature { Signature::new(params, returns, CallConv::Host) }

    /// Run `passes` once (verified after each), then check SSA dominance.
    fn run(passes: &[&dyn LirOptimization], func: &mut Function) {
        Optimize { phases: &[Phase { passes, max_rounds: 1, after_change: false }], verify_each: true }
            .run(func)
            .unwrap_or_else(|error| panic!("{error}\n{func}"));
        verify_dominance(func).unwrap_or_else(|error| panic!("{error}\n{func}"));
    }

    /// Placed instructions matching `pred`.
    fn count(func: &Function, pred: impl Fn(&InstData) -> bool) -> usize {
        func.blocks.iter().flat_map(|b| &b.insts).filter(|i| pred(&func.insts[i.index()].data)).count()
    }

    fn trusted() -> MemFlagsData { MemFlagsData::trusted() }

    #[test]
    fn folds_constants_and_dominated_guards() {
        // x < 10 checked twice: the second check folds; the constant branch
        // and the unreachable cold block disappear.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let ok = b.create_block();
        let again = b.create_block();
        let cold = b.create_block();
        b.set_cold_block(cold);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let in_range = b.ins().icmp_imm(IntCC::UnsignedLessThan, x, 10);
        b.ins().brif(in_range, ok, &[], cold, &[]);
        b.switch_to_block(ok);
        let in_range2 = b.ins().icmp_imm(IntCC::UnsignedLessThan, x, 20);
        b.ins().brif(in_range2, again, &[], cold, &[]);
        b.switch_to_block(again);
        let two = b.ins().iconst(types::I64, 2);
        let three = b.ins().iconst(types::I64, 3);
        let five = b.ins().iadd(two, three);
        let sum = b.ins().iadd(x, five);
        b.ins().return_(&[sum]);
        b.switch_to_block(cold);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().return_(&[zero]);
        let mut guards = func.clone();
        optimize(&mut func).unwrap();
        assert_eq!(count(&func, |d| matches!(d, InstData::Brif { .. })), 1, "{func}");
        assert!(count(&func, |d| matches!(d, InstData::IntBinImm { op: IntBinOp::Iadd, imm: 5, .. })) == 1, "{func}");
        // Each of the two guard passes decides it on its own.
        let mut ranges = guards.clone();
        run(&[&GuardFolding, &SimplifyCfg], &mut guards);
        run(&[&SparseValueRangePropagation, &SimplifyCfg], &mut ranges);
        for func in [guards, ranges] {
            assert_eq!(count(&func, |d| matches!(d, InstData::Brif { .. })), 1, "{func}");
        }
    }

    #[test]
    fn jump_threading_keeps_parameters_the_target_uses() {
        // J only jumps to K, but K reads J's parameter: threading A/B straight
        // to K would leave that use without a dominating definition.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (left, right, join, target) = (b.create_block(), b.create_block(), b.create_block(), b.create_block());
        let p = b.append_block_param(join, types::I64);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let positive = b.ins().icmp_imm(IntCC::SignedGreaterThan, x, 0);
        b.ins().brif(positive, left, &[], right, &[]);
        b.switch_to_block(left);
        let one = b.ins().iconst(types::I64, 1);
        b.ins().jump(join, &[BlockArg::Value(one)]);
        b.switch_to_block(right);
        let two = b.ins().iconst(types::I64, 2);
        b.ins().jump(join, &[BlockArg::Value(two)]);
        b.switch_to_block(join);
        b.ins().jump(target, &[]);
        b.switch_to_block(target);
        let sum = b.ins().iadd(p, x);
        b.ins().return_(&[sum]);
        optimize(&mut func).unwrap();
        verify_dominance(&func).unwrap_or_else(|error| panic!("{error}\n{func}"));
    }

    #[test]
    fn forwards_register_bank_stores_and_drops_redundant_ones() {
        // store r1; load r1 (forwarded); store r1 again with the same value
        // (redundant); a store to another region does not interfere.
        let mut func = Function::new("f", host(&[types::I64, types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (bank, value) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let r1 = trusted().with_alias_region(Some(1));
        let r2 = trusted().with_alias_region(Some(2));
        b.ins().store(r1, value, bank, 8);
        b.ins().store(r2, value, bank, 16);
        let loaded = b.ins().load(types::I64, r1, bank, 8);
        b.ins().store(r1, loaded, bank, 8);
        b.ins().return_(&[loaded]);
        let mut local = func.clone();
        optimize(&mut func).unwrap();
        run(&[&MemoryForwarding, &DeadCode], &mut local);
        for func in [func, local] {
            let stores = count(&func, |d| matches!(d, InstData::Store { .. }));
            let loads = count(&func, |d| matches!(d, InstData::Load { .. }));
            assert_eq!((stores, loads), (2, 0), "{func}");
        }
    }

    #[test]
    fn promotes_non_escaping_stack_slots_and_builds_ssa() {
        // A stack slot only stored and loaded becomes SSA; a variable joined
        // at a merge becomes a block parameter.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let then = b.create_block();
        let join = b.create_block();
        let slot = b.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, 8, 3));
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let addr = b.ins().stack_addr(types::I64, slot, 0);
        b.ins().store(trusted(), x, addr, 0);
        let positive = b.ins().icmp_imm(IntCC::SignedGreaterThan, x, 0);
        b.ins().brif(positive, then, &[], join, &[]);
        b.switch_to_block(then);
        let one = b.ins().iconst(types::I64, 1);
        b.ins().store(trusted(), one, addr, 0);
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        let read = b.ins().load(types::I64, trusted(), addr, 0);
        b.ins().return_(&[read]);
        optimize(&mut func).unwrap();
        assert_eq!(count(&func, |d| matches!(d, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), 0, "{func}");
    }

    #[test]
    fn division_by_an_exact_power_of_two_becomes_a_multiplication() {
        for exponent in -1000..=1000 {
            let divisor = 2.0_f64.powi(exponent);
            for signed in [divisor, -divisor] {
                let Some(reciprocal) = exact_power_of_two_reciprocal(signed) else {
                    assert!(!(1.0 / signed).is_normal(), "{signed:?}");
                    continue;
                };
                for numerator in [-0.0, 0.0, -3.0, 3.25, f64::MIN_POSITIVE, f64::from_bits(1), f64::MAX, f64::NEG_INFINITY, f64::INFINITY] {
                    assert_eq!((numerator / signed).to_bits(), (numerator * reciprocal).to_bits(), "{numerator:?} / {signed:?}");
                }
            }
        }
        for not_a_power in [0.0, -0.0, 3.0, -6.0, f64::INFINITY, f64::NAN, f64::from_bits(1)] {
            assert!(exact_power_of_two_reciprocal(not_a_power).is_none());
        }
        let mut func = Function::new("f", host(&[types::F64], &[types::F64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let four = b.ins().f64const(4.0);
        let quarter = b.ins().fdiv(x, four);
        let three = b.ins().f64const(3.0);
        let third = b.ins().fdiv(quarter, three);
        b.ins().return_(&[third]);
        run(&[&InstCombine, &AggressiveDeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::FloatBin { op: FloatBinOp::Fdiv, .. })), 1, "{func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::F64const { bits } if f64::from_bits(*bits) == 0.25)), 1, "{func}");
    }

    #[test]
    fn sccp_propagates_constants_through_parameters_and_drops_dead_edges() {
        // The branch on a constant leaves only one edge into J: p is 5, q is
        // 6, the comparison on p is true and L is never reached.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (a, other, join, k, l) = (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
        let p = b.append_block_param(join, types::I64);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let one = b.ins().iconst(types::I8, 1);
        b.ins().brif(one, a, &[], other, &[]);
        b.switch_to_block(a);
        let five = b.ins().iconst(types::I64, 5);
        b.ins().jump(join, &[BlockArg::Value(five)]);
        b.switch_to_block(other);
        b.ins().jump(join, &[BlockArg::Value(x)]);
        b.switch_to_block(join);
        let q = b.ins().iadd_imm(p, 1);
        let is_five = b.ins().icmp_imm(IntCC::Equal, p, 5);
        b.ins().brif(is_five, k, &[], l, &[]);
        b.switch_to_block(k);
        b.ins().return_(&[q]);
        b.switch_to_block(l);
        b.ins().return_(&[x]);
        run(&[&Sccp], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Brif { .. })), 0, "{func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::Iconst { imm: 6, .. })), 1, "{func}");
    }

    #[test]
    fn known_bits_drop_masks_and_decide_comparisons() {
        // (x << 8) & 0xff is 0; (x & 15) & 255 is x & 15; (x & 15) > 15 is false.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let shifted = b.ins().ishl_imm(x, 8);
        let low = b.ins().band_imm(shifted, 0xFF);
        let nibble = b.ins().band_imm(x, 15);
        let byte = b.ins().band_imm(nibble, 0xFF);
        let big = b.ins().icmp_imm(IntCC::UnsignedGreaterThan, nibble, 15);
        let wide = b.ins().uextend(types::I64, big);
        let sum = b.ins().iadd(low, byte);
        let total = b.ins().iadd(sum, wide);
        b.ins().return_(&[total]);
        run(&[&KnownBitsSimplification, &AggressiveDeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::IntBinImm { op: IntBinOp::Band, imm: 0xFF, .. })), 0, "{func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::IcmpImm { .. })), 0, "{func}");
    }

    #[test]
    fn demanded_bits_drop_operations_on_unobserved_bits() {
        // Only the low byte of (x | 0x100) is observed: the `or` is dead.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let set = b.ins().bor_imm(x, 0x100);
        let byte = b.ins().ireduce(types::I8, set);
        let back = b.ins().uextend(types::I64, byte);
        b.ins().return_(&[back]);
        run(&[&DemandedBitsSimplification, &AggressiveDeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::IntBinImm { op: IntBinOp::Bor, .. })), 0, "{func}");
    }

    #[test]
    fn address_canonicalization_folds_constant_offsets() {
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let p = b.block_params(entry)[0];
        let field = b.ins().iadd_imm(p, 16);
        let value = b.ins().load(types::I64, trusted(), field, 8);
        b.ins().return_(&[value]);
        run(&[&AddressCanonicalization], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Load { addr, offset: 24, .. } if *addr == p)), 1, "{func}");
    }

    #[test]
    fn global_memory_forwarding_joins_stores_and_crosses_loops() {
        // Both arms store the register; the load after the join reads a new
        // block parameter. The register is not written in the loop, so the
        // load inside it is forwarded from before the loop.
        let mut func = Function::new("f", host(&[types::I64, types::I64, types::I64, types::I8], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (left, right, join, header, exit) = (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
        let i = b.append_block_param(header, types::I64);
        let acc = b.append_block_param(header, types::I64);
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let (bank, x, y, c) = (params[0], params[1], params[2], params[3]);
        b.ins().brif(c, left, &[], right, &[]);
        b.switch_to_block(left);
        b.ins().store(trusted(), x, bank, 8);
        b.ins().jump(join, &[]);
        b.switch_to_block(right);
        b.ins().store(trusted(), y, bank, 8);
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        let joined = b.ins().load(types::I64, trusted(), bank, 8);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().jump(header, &[BlockArg::Value(zero), BlockArg::Value(joined)]);
        b.switch_to_block(header);
        let again = b.ins().load(types::I64, trusted(), bank, 8);
        let sum = b.ins().iadd(acc, again);
        let next = b.ins().iadd_imm(i, 1);
        let more = b.ins().icmp_imm(IntCC::SignedLessThan, next, 10);
        b.ins().brif(more, header, &[BlockArg::Value(next), BlockArg::Value(sum)], exit, &[]);
        b.switch_to_block(exit);
        b.ins().return_(&[sum]);
        run(&[&GlobalMemoryForwarding, &DeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Load { .. })), 0, "{func}");
    }

    #[test]
    fn global_dead_store_elimination_needs_every_path_to_overwrite() {
        // The first store is overwritten on both paths before any read; the
        // second function reads it on one path, so it stays.
        for read_on_one_path in [false, true] {
            let mut func = Function::new("f", host(&[types::I64, types::I64, types::I64, types::I8], &[]));
            let mut b = FunctionBuilder::new(&mut func);
            let entry = b.create_block();
            b.append_block_params_for_function_params(entry);
            let (left, right) = (b.create_block(), b.create_block());
            b.switch_to_block(entry);
            let params = b.block_params(entry).to_vec();
            let (bank, x, y, c) = (params[0], params[1], params[2], params[3]);
            b.ins().store(trusted(), x, bank, 8);
            b.ins().brif(c, left, &[], right, &[]);
            b.switch_to_block(left);
            b.ins().store(trusted(), y, bank, 8);
            b.ins().return_(&[]);
            b.switch_to_block(right);
            if read_on_one_path {
                let seen = b.ins().load(types::I64, trusted(), bank, 8);
                b.ins().store(trusted(), seen, bank, 16);
            }
            b.ins().store(trusted(), y, bank, 8);
            b.ins().return_(&[]);
            run(&[&GlobalDeadStoreElimination], &mut func);
            let first_kept = func.blocks[0].insts.iter().any(|i| matches!(func.insts[i.index()].data, InstData::Store { .. }));
            assert_eq!(first_kept, read_on_one_path, "{func}");
        }
    }

    #[test]
    fn aggressive_dead_code_removes_branches_nothing_needs() {
        // Both arms only feed a parameter nobody reads: the branch, the arms
        // and the parameter all go.
        let mut func = Function::new("f", host(&[types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (left, right, join) = (b.create_block(), b.create_block(), b.create_block());
        let unused = b.append_block_param(join, types::I64);
        b.switch_to_block(entry);
        let x = b.block_params(entry)[0];
        let positive = b.ins().icmp_imm(IntCC::SignedGreaterThan, x, 0);
        b.ins().brif(positive, left, &[], right, &[]);
        b.switch_to_block(left);
        let a = b.ins().iadd_imm(x, 1);
        b.ins().jump(join, &[BlockArg::Value(a)]);
        b.switch_to_block(right);
        let c = b.ins().imul_imm(x, 3);
        b.ins().jump(join, &[BlockArg::Value(c)]);
        b.switch_to_block(join);
        let _ = unused;
        b.ins().return_(&[x]);
        run(&[&AggressiveDeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Brif { .. } | InstData::IcmpImm { .. })), 0, "{func}");
        assert!(func.blocks.iter().all(|b| b.params.len() <= 1), "{func}");
    }

    /// `header(i)`: `body(i)` (built by `body`), `i + 1 < n` loops back.
    fn counted_loop(params: &[Type], body: impl FnOnce(&mut FunctionBuilder, Value, &[Value]) -> Value) -> Function {
        let mut func = Function::new("f", host(params, &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (header, exit) = (b.create_block(), b.create_block());
        let i = b.append_block_param(header, types::I64);
        let acc = b.append_block_param(header, types::I64);
        b.switch_to_block(entry);
        let args = b.block_params(entry).to_vec();
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().jump(header, &[BlockArg::Value(zero), BlockArg::Value(zero)]);
        b.switch_to_block(header);
        let value = body(&mut b, i, &args);
        let sum = b.ins().iadd(acc, value);
        let next = b.ins().iadd_imm(i, 1);
        let more = b.ins().icmp(IntCC::SignedLessThan, next, args[0]);
        b.ins().brif(more, header, &[BlockArg::Value(next), BlockArg::Value(sum)], exit, &[]);
        b.switch_to_block(exit);
        b.ins().return_(&[sum]);
        func
    }

    /// `entry(n, p) → header(i)`: reads the writable slot at `p`; when
    /// `i == 7` leaves to a cold side exit; otherwise adds `i`, stores it back
    /// (after `between`, which may emit a call) and loops while `i + 1 < n`.
    fn slot_loop(writable: bool, between: impl FnOnce(&mut FunctionBuilder)) -> Function {
        let mut func = Function::new("f", host(&[types::I64, types::I64], &[types::I64]));
        let region = func.declare_alias_region(None);
        let flags = MemFlagsData::trusted().with_alias_region(Some(region)).with_writable(writable);
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (header, side, body, exit) = (b.create_block(), b.create_block(), b.create_block(), b.create_block());
        b.set_cold_block(side);
        let i = b.append_block_param(header, types::I64);
        b.switch_to_block(entry);
        let args = b.block_params(entry).to_vec();
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().jump(header, &[BlockArg::Value(zero)]);
        b.switch_to_block(header);
        let current = b.ins().load(types::I64, flags, args[1], 0);
        let seven = b.ins().icmp_imm(IntCC::Equal, i, 7);
        b.ins().brif(seven, side, &[], body, &[]);
        b.switch_to_block(side);
        b.ins().return_(&[current]);
        b.switch_to_block(body);
        let sum = b.ins().iadd(current, i);
        between(&mut b);
        b.ins().store(flags, sum, args[1], 0);
        let next = b.ins().iadd_imm(i, 1);
        let more = b.ins().icmp(IntCC::SignedLessThan, next, args[0]);
        b.ins().brif(more, header, &[BlockArg::Value(next)], exit, &[]);
        b.switch_to_block(exit);
        b.ins().return_(&[sum]);
        func
    }

    #[test]
    fn loop_scalar_promotion_keeps_a_writable_slot_in_ssa_and_stores_on_exits() {
        let mut func = slot_loop(true, |_| {});
        run(&[&LoopScalarPromotion], &mut func);
        let cfg = Cfg::new(&func);
        let loops = natural_loops(&cfg);
        let [lp] = loops.as_slice() else { panic!("one loop: {func}") };
        let accesses_in_loop = lp.blocks.iter().flat_map(|block| &func.blocks[block.index()].insts)
            .filter(|inst| matches!(func.insts[inst.index()].data, InstData::Load { .. } | InstData::Store { .. }))
            .count();
        assert_eq!(accesses_in_loop, 0, "{func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::Load { .. })), 1, "one load, in the preheader: {func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::Store { .. })), 2, "a store on each exit: {func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::UseVar { .. } | InstData::DefVar { .. })), 0, "SSA: {func}");
    }

    #[test]
    fn loop_scalar_promotion_needs_writable_memory_untouched_by_calls() {
        let mut plain = slot_loop(false, |_| {});
        run(&[&LoopScalarPromotion], &mut plain);
        assert_eq!(count(&plain, |d| matches!(d, InstData::Store { .. })), 1, "{plain}");
        let mut called = slot_loop(true, |b| {
            let callee = b.import_function(ExtFuncData {
                name: "effect".into(),
                signature: host(&[], &[]),
                target: FuncTarget::Address(0x1000),
                pure: false,
            });
            b.ins().call(callee, &[]);
        });
        run(&[&LoopScalarPromotion], &mut called);
        assert_eq!(count(&called, |d| matches!(d, InstData::Store { .. })), 1, "{called}");
    }

    #[test]
    fn licm_hoists_invariant_code_to_the_preheader() {
        let mut func = counted_loop(&[types::I64, types::I64], |b, i, args| {
            let invariant = b.ins().imul_imm(args[1], 3);
            b.ins().iadd(i, invariant)
        });
        run(&[&LoopInvariantCodeMotion], &mut func);
        let preheader = &func.blocks[0];
        assert!(preheader.insts.iter().any(|i| matches!(func.insts[i.index()].data, InstData::IntBinImm { op: IntBinOp::Imul, .. })), "{func}");
    }

    #[test]
    fn reassociation_folds_constants_across_a_chain() {
        // (x + 1) + (y + 2) is (x + y) + 3.
        let mut func = Function::new("f", host(&[types::I64, types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (x, y) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let a = b.ins().iadd_imm(x, 1);
        let c = b.ins().iadd_imm(y, 2);
        let sum = b.ins().iadd(a, c);
        b.ins().return_(&[sum]);
        run(&[&Reassociation, &AggressiveDeadCode], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::IntBinImm { op: IntBinOp::Iadd, imm: 3, .. })), 1, "{func}");
        assert_eq!(count(&func, |d| matches!(d, InstData::IntBinImm { .. } | InstData::IntBin { .. })), 2, "{func}");
    }

    #[test]
    fn no_signed_wrap_marks_survive_only_the_same_operation() {
        // x + iconst 3 (marked) becomes x + 3 and stays marked; (y + 1) + 2
        // (outer marked) becomes y + 3, which the mark says nothing about.
        let mut func = Function::new("f", host(&[types::I32, types::I32], &[types::I32]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        b.switch_to_block(entry);
        let (x, y) = (b.block_params(entry)[0], b.block_params(entry)[1]);
        let three = b.ins().iconst(types::I32, 3);
        let stepped = b.ins().iadd(x, three);
        let inner = b.ins().iadd_imm(y, 1);
        let outer = b.ins().iadd_imm(inner, 2);
        let sum = b.ins().isub(stepped, outer);
        b.ins().return_(&[sum]);
        func.no_signed_wrap.extend([stepped, outer]);
        run(&[&InstCombine, &Reassociation, &AggressiveDeadCode], &mut func);
        assert!(matches!(
            func.insts.iter().find(|node| node.results.first() == Some(&stepped)).map(|node| &node.data),
            Some(InstData::IntBinImm { op: IntBinOp::Iadd, imm: 3, .. })
        ), "{func}");
        assert!(func.no_signed_wrap.contains(&stepped), "{func}");
        assert!(!func.no_signed_wrap.contains(&outer), "{func}");
    }

    #[test]
    fn select_simplification_tests_values_directly() {
        // select(x != 0, a, b) tests x; brif !(c1 | c2) swaps its edges.
        let mut func = Function::new("f", host(&[types::I64, types::I64, types::I64], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (yes, no) = (b.create_block(), b.create_block());
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let (x, a, c) = (params[0], params[1], params[2]);
        let nonzero = b.ins().icmp_imm(IntCC::NotEqual, x, 0);
        let chosen = b.ins().select(nonzero, a, c);
        let low = b.ins().icmp_imm(IntCC::SignedLessThan, x, 5);
        let high = b.ins().icmp_imm(IntCC::SignedGreaterThan, x, 9);
        let outside = b.ins().bor(low, high);
        let inside = b.ins().bxor_imm(outside, 1);
        b.ins().brif(inside, yes, &[], no, &[]);
        b.switch_to_block(yes);
        b.ins().return_(&[chosen]);
        b.switch_to_block(no);
        b.ins().return_(&[a]);
        run(&[&SelectSimplification], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Select { condition, .. } if *condition == x)), 1, "{func}");
        // The swapped branch now leads to `no` (which returns `a`) when outside.
        let _ = (yes, no);
        let returns_a = |block: Block| matches!(&func.insts[terminator(&func, block).index()].data, InstData::Return { values } if values.as_slice() == [a]);
        assert_eq!(count(&func, |d| matches!(d, InstData::Brif { condition, then, .. } if *condition == outside && returns_a(then.block))), 1, "{func}");
    }

    #[test]
    fn value_ranges_decide_bounds_inside_a_counted_loop() {
        // i runs over [0, 100): `i <u 1000` always holds inside the loop.
        let mut func = Function::new("f", host(&[], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (header, body, next, cold, exit) = (b.create_block(), b.create_block(), b.create_block(), b.create_block(), b.create_block());
        b.set_cold_block(cold);
        let i = b.append_block_param(header, types::I64);
        b.switch_to_block(entry);
        let zero = b.ins().iconst(types::I64, 0);
        b.ins().jump(header, &[BlockArg::Value(zero)]);
        b.switch_to_block(header);
        let more = b.ins().icmp_imm(IntCC::SignedLessThan, i, 100);
        b.ins().brif(more, body, &[], exit, &[]);
        b.switch_to_block(body);
        let in_bounds = b.ins().icmp_imm(IntCC::UnsignedLessThan, i, 1000);
        b.ins().brif(in_bounds, next, &[], cold, &[]);
        b.switch_to_block(next);
        let step = b.ins().iadd_imm(i, 1);
        b.ins().jump(header, &[BlockArg::Value(step)]);
        b.switch_to_block(cold);
        b.ins().return_(&[zero]);
        b.switch_to_block(exit);
        b.ins().return_(&[i]);
        run(&[&SparseValueRangePropagation], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::Brif { .. })), 1, "{func}");
    }

    #[test]
    fn induction_variables_merge_widen_and_strength_reduce() {
        // j duplicates i; `sextend(k)` of an i32 counter bounded by a constant
        // gets an i64 counter; `i * 12` becomes an induction variable.
        let mut func = Function::new("f", host(&[], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (header, latch, exit) = (b.create_block(), b.create_block(), b.create_block());
        let i = b.append_block_param(header, types::I64);
        let j = b.append_block_param(header, types::I64);
        let k = b.append_block_param(header, types::I32);
        let acc = b.append_block_param(header, types::I64);
        b.switch_to_block(entry);
        let zero = b.ins().iconst(types::I64, 0);
        let zero32 = b.ins().iconst(types::I32, 0);
        b.ins().jump(header, &[BlockArg::Value(zero), BlockArg::Value(zero), BlockArg::Value(zero32), BlockArg::Value(zero)]);
        b.switch_to_block(header);
        let more = b.ins().icmp_imm(IntCC::SignedLessThan, k, 1000);
        b.ins().brif(more, latch, &[], exit, &[]);
        b.switch_to_block(latch);
        let scaled = b.ins().imul_imm(i, 12);
        let wide = b.ins().sextend(types::I64, k);
        let t = b.ins().iadd(scaled, wide);
        let t2 = b.ins().iadd(t, j);
        let sum = b.ins().iadd(acc, t2);
        let (i2, j2, k2) = (b.ins().iadd_imm(i, 1), b.ins().iadd_imm(j, 1), b.ins().iadd_imm(k, 1));
        b.ins().jump(header, &[BlockArg::Value(i2), BlockArg::Value(j2), BlockArg::Value(k2), BlockArg::Value(sum)]);
        b.switch_to_block(exit);
        b.ins().return_(&[acc]);
        run(&[&InductionVariableSimplification, &LoopStrengthReduction, &AggressiveDeadCode], &mut func);
        let in_loop = |pred: &dyn Fn(&InstData) -> bool| {
            func.blocks.iter().skip(1).flat_map(|b| &b.insts).filter(|i| pred(&func.insts[i.index()].data)).count()
        };
        assert_eq!(in_loop(&|d| matches!(d, InstData::IntBinImm { op: IntBinOp::Imul, .. })), 0, "{func}");
        assert_eq!(in_loop(&|d| matches!(d, InstData::Conv { op: ConvOp::Sextend, .. })), 0, "{func}");
        assert!(!func.blocks.iter().any(|b| b.params.contains(&j)), "{func}");
    }

    #[test]
    fn pre_turns_a_partial_redundancy_into_a_block_parameter() {
        // x * y is computed on one arm and again after the join: the other
        // arm computes it, the join receives it.
        let mut func = Function::new("f", host(&[types::I64, types::I64, types::I64, types::I8], &[types::I64]));
        let mut b = FunctionBuilder::new(&mut func);
        let entry = b.create_block();
        b.append_block_params_for_function_params(entry);
        let (left, right, join) = (b.create_block(), b.create_block(), b.create_block());
        b.switch_to_block(entry);
        let params = b.block_params(entry).to_vec();
        let (bank, x, y, c) = (params[0], params[1], params[2], params[3]);
        b.ins().brif(c, left, &[], right, &[]);
        b.switch_to_block(left);
        let early = b.ins().imul(x, y);
        b.ins().store(trusted(), early, bank, 8);
        b.ins().jump(join, &[]);
        b.switch_to_block(right);
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        let late = b.ins().imul(x, y);
        b.ins().return_(&[late]);
        run(&[&PartialRedundancyElimination], &mut func);
        assert_eq!(count(&func, |d| matches!(d, InstData::IntBin { op: IntBinOp::Imul, .. })), 2, "{func}");
        let _ = join;
        assert_eq!(func.blocks.iter().skip(1).filter(|b| b.params.len() == 1).count(), 1, "{func}");
    }
}
