//! LIR optimization passes (see `napalm_lir_optimizer.rs` for the analyses).
//!
//! LIR only knows loads, stores, arithmetic, branches and calls, so these are
//! the optimizations decidable at that level, for every tier at once:
//! - `StackScalarReplacement`: escape analysis of stack slots; a slot whose
//!   address only feeds its own loads and stores becomes variables.
//! - `SsaConstruction`: variables become SSA values and block parameters.
//! - `InstCombine`: constant folding, algebraic identities, immediate forms
//!   and bit-level boxing round trips (`unbox(box(x))`, boolean re-tests).
//! - `GlobalValueNumbering`: dominator-scoped CSE of pure instructions.
//! - `MemoryForwarding`: store-to-load and load-to-load forwarding plus dead
//!   and redundant store elimination, using alias regions (the VM register
//!   bank gets one region per GPR) and disjoint stack slots.
//! - `GuardFolding`: branches and comparisons decided by dominating branch
//!   conditions, with unsigned/signed value ranges (repeated bounds checks).
//! - `SimplifyCfg`: constant and same-target branches, jump threading and
//!   merging of single-predecessor blocks.
//! - `DeadCode`: unused side-effect-free instructions and block parameters.
//! - `ColdPropagation`: blocks reachable only from cold blocks are cold.
//!
//! Language-level optimizations (object escape analysis, guard semantics,
//! contracts, inlining) live in the front-end IRs; loop vectorization and
//! versioning in the backends.
//!
//! `NAPALM_LIR_OPT=0` skips the pipeline.

use super::optimizer::*;
use super::*;
use std::collections::HashMap;

/// Optimize one LIR function in place.
pub fn optimize(f: &mut Function) -> Result<(), String> {
    if !enabled() {
        return Ok(());
    }
    Optimize {
        once: &[&StackScalarReplacement, &SsaConstruction],
        repeat: &[&InstCombine, &GlobalValueNumbering, &MemoryForwarding, &GuardFolding, &SimplifyCfg, &DeadCode],
        finish: &[&ColdPropagation, &Compact],
        max_rounds: 4,
        verify_each: cfg!(debug_assertions),
    }
    .run(f)
}

fn enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NAPALM_LIR_OPT").ok().as_deref() != Some("0"))
}

// ============================================================================
// Shared helpers
// ============================================================================

/// The defining instruction of every value produced by a reachable
/// instruction (`None` for block parameters).
fn defs(f: &Function, cfg: &Cfg) -> Vec<Option<Inst>> {
    let mut defs = vec![None; f.value_types.len()];
    for &block in &cfg.rpo {
        for &inst in &f.blocks[block.index()].insts {
            for &result in &f.insts[inst.index()].results {
                defs[result.index()] = Some(inst);
            }
        }
    }
    defs
}

fn mask(ty: Type) -> u64 {
    if ty.bits() >= 64 { u64::MAX } else { (1u64 << ty.bits()) - 1 }
}

/// `value` truncated to `ty` and sign-extended back (LIR's immediate form).
fn normalize(ty: Type, value: i64) -> i64 {
    let bits = ty.bits();
    if bits >= 64 { return value; }
    let shift = 64 - bits;
    (value << shift) >> shift
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Const {
    Int(Type, i64),
    F64(u64),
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

/// The value is an I8 0/1 produced by a comparison.
fn is_boolean(f: &Function, defs: &[Option<Inst>], value: Value) -> bool {
    matches!(def_data(f, defs, value), Some(InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::Fcmp { .. }))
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
    let (ul, ur) = (lhs as u64 & mask(ty), rhs as u64 & mask(ty));
    let (sl, sr) = (normalize(ty, lhs), normalize(ty, rhs));
    match cc {
        IntCC::Equal => ul == ur,
        IntCC::NotEqual => ul != ur,
        IntCC::SignedLessThan => sl < sr,
        IntCC::SignedLessThanOrEqual => sl <= sr,
        IntCC::SignedGreaterThan => sl > sr,
        IntCC::SignedGreaterThanOrEqual => sl >= sr,
        IntCC::UnsignedLessThan => ul < ur,
        IntCC::UnsignedLessThanOrEqual => ul <= ur,
        IntCC::UnsignedGreaterThan => ul > ur,
        IntCC::UnsignedGreaterThanOrEqual => ul >= ur,
    }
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

/// Remove parameter `index` of `block` and the matching argument of every
/// edge into it.
fn remove_block_param(f: &mut Function, _cfg: &Cfg, block: Block, index: usize) {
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

/// Remove the instructions in `dead` from their blocks.
fn remove_insts(f: &mut Function, dead: &[Inst]) {
    if dead.is_empty() { return; }
    let mut is_dead = vec![false; f.insts.len()];
    for inst in dead { is_dead[inst.index()] = true; }
    for block in &mut f.blocks {
        block.insts.retain(|inst| !is_dead[inst.index()]);
    }
}

/// Iterative dominator-tree walk: `enter` runs before a block's children and
/// returns a token handed back to `exit` after them.
fn walk_dominators<T>(cfg: &Cfg, root: Block, mut enter: impl FnMut(Block) -> T, mut exit: impl FnMut(Block, T)) {
    enum Step<T> { Enter(Block), Exit(Block, T) }
    let mut stack = vec![Step::Enter(root)];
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
        let mut derived: HashMap<Value, (usize, i64)> = HashMap::new();
        let mut accesses: Vec<Vec<(Inst, i64, Type)>> = vec![Vec::new(); slot_count];
        let mut escaped = vec![false; slot_count];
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
        let mut def_blocks: Vec<Vec<Block>> = vec![Vec::new(); var_count];
        let mut used = vec![false; var_count];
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
        let mut converted = vec![false; var_count];
        let mut added: Vec<Vec<(Variable, Value)>> = vec![Vec::new(); f.blocks.len()];
        for var in 0..var_count {
            if !used[var] { continue; }
            let mut has_param = vec![false; f.blocks.len()];
            let mut work: Vec<Block> = def_blocks[var].clone();
            let mut queued = vec![false; f.blocks.len()];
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
        let mut zeros: HashMap<Type, Value> = HashMap::new();
        let mut zero = |f: &mut Function, ty: Type| -> Value {
            *zeros.entry(ty).or_insert_with(|| {
                let data = if ty == types::F64 { InstData::F64const { bits: 0 } } else { InstData::Iconst { ty, imm: 0 } };
                let (inst, results) = new_inst(f, entry_block, data, &[ty]);
                insert_inst(f, entry_block, 0, inst);
                results[0]
            })
        };

        // Renaming.
        let mut stacks: Vec<Vec<Value>> = vec![Vec::new(); var_count];
        let mut aliases: Vec<Option<Value>> = vec![None; f.value_types.len()];
        let mut dead: Vec<Inst> = Vec::new();
        let cfg_children = cfg.dom_children.clone();
        let rpo_root = entry_block;
        enum Step { Enter(Block), Exit(Vec<usize>) }
        let mut stack = vec![Step::Enter(rpo_root)];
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
                        let edge = &mut f.insts[last.index()].data.edges_mut()[slot].args;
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
        let cfg = Cfg::new(f);
        remove_block_param(f, &cfg, block, position);
        let mut aliases = vec![None; f.value_types.len()];
        aliases[param.index()] = Some(value);
        replace_uses(f, &aliases);
        candidates.swap_remove(index);
        analyses.invalidate();
    }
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
/// - immediate forms (`iadd(x, c)` -> `iadd_imm`) and nested immediates;
/// - boxing round trips: `bitcast_f64(select(fcmp_uno(x, x), NaN, bitcast_i64(x)))`
///   is `x` (only the NaN payload differs, and boxing re-canonicalizes it),
///   and `icmp_imm ne b, 0` of a comparison result is the comparison itself.
struct InstCombine;

impl LirOptimization for InstCombine {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let insts: Vec<Inst> = cfg.rpo.iter().flat_map(|b| f.blocks[b.index()].insts.iter().copied()).collect();
        let mut aliases: Vec<Option<Value>> = vec![None; f.value_types.len()];
        let mut changed = false;
        for inst in insts {
            let node = &f.insts[inst.index()];
            let Some(&result) = node.results.first() else { continue };
            let result_ty = f.value_type(result);
            let resolve = |value: Value, aliases: &[Option<Value>]| aliases[value.index()].unwrap_or(value);
            let data = node.data.clone();
            let mut data = data;
            data.for_each_value_mut(|value| *value = resolve(*value, &aliases));
            let replacement: Option<Result<InstData, Value>> = match &data {
                InstData::IntBin { op, lhs, rhs } => {
                    match (int_constant(f, &defs, *lhs), int_constant(f, &defs, *rhs)) {
                        (Some(a), Some(b)) => Some(Ok(InstData::Iconst { ty: result_ty, imm: eval_int_bin(*op, result_ty, a, b) })),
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
                    }
                }
                InstData::IntBinImm { op, lhs, imm } => {
                    let imm = normalize(result_ty, *imm);
                    let all_ones = normalize(result_ty, -1);
                    if let Some(a) = int_constant(f, &defs, *lhs) {
                        Some(Ok(InstData::Iconst { ty: result_ty, imm: eval_int_bin(*op, result_ty, a, imm) }))
                    } else {
                        match (op, imm) {
                            (IntBinOp::Iadd | IntBinOp::Isub | IntBinOp::Bor | IntBinOp::Bxor | IntBinOp::Ishl | IntBinOp::Ushr | IntBinOp::Sshr, 0) => Some(Err(*lhs)),
                            (IntBinOp::Imul, 1) => Some(Err(*lhs)),
                            (IntBinOp::Band, i) if i == all_ones => Some(Err(*lhs)),
                            (IntBinOp::Band | IntBinOp::Imul, 0) => Some(Ok(InstData::Iconst { ty: result_ty, imm: 0 })),
                            _ => match def_data(f, &defs, *lhs) {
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
                }
                InstData::Ineg { arg } => int_constant(f, &defs, *arg)
                    .map(|a| Ok(InstData::Iconst { ty: result_ty, imm: normalize(result_ty, a.wrapping_neg()) })),
                InstData::Icmp { cc, lhs, rhs } => {
                    let ty = f.value_type(*lhs);
                    match (int_constant(f, &defs, *lhs), int_constant(f, &defs, *rhs)) {
                        (Some(a), Some(b)) => Some(Ok(InstData::Iconst { ty: types::I8, imm: i64::from(eval_icmp(*cc, ty, a, b)) })),
                        (_, Some(b)) => Some(Ok(InstData::IcmpImm { cc: *cc, lhs: *lhs, imm: b })),
                        _ if lhs == rhs => Some(Ok(InstData::Iconst { ty: types::I8, imm: i64::from(eval_icmp(*cc, ty, 0, 0)) })),
                        _ => None,
                    }
                }
                InstData::IcmpImm { cc, lhs, imm } => {
                    let ty = f.value_type(*lhs);
                    if let Some(a) = int_constant(f, &defs, *lhs) {
                        Some(Ok(InstData::Iconst { ty: types::I8, imm: i64::from(eval_icmp(*cc, ty, a, *imm)) }))
                    } else if *cc == IntCC::NotEqual && *imm == 0 && is_boolean(f, &defs, *lhs) {
                        Some(Err(*lhs))
                    } else {
                        None
                    }
                }
                InstData::Fcmp { cc, lhs, rhs } => match (constant(f, &defs, *lhs), constant(f, &defs, *rhs)) {
                    (Some(Const::F64(a)), Some(Const::F64(b))) => Some(Ok(InstData::Iconst {
                        ty: types::I8, imm: i64::from(eval_fcmp(*cc, f64::from_bits(a), f64::from_bits(b))),
                    })),
                    _ => None,
                },
                InstData::FloatBin { op, lhs, rhs } => match (constant(f, &defs, *lhs), constant(f, &defs, *rhs)) {
                    (Some(Const::F64(a)), Some(Const::F64(b))) => {
                        let (a, b) = (f64::from_bits(a), f64::from_bits(b));
                        let value = match op {
                            FloatBinOp::Fadd => Some(a + b),
                            FloatBinOp::Fsub => Some(a - b),
                            FloatBinOp::Fmul => Some(a * b),
                            FloatBinOp::Fdiv => Some(a / b),
                            // NaN and signed-zero rules are backend-specific: keep.
                            FloatBinOp::Fmin | FloatBinOp::Fmax => None,
                        };
                        value.filter(|v| !v.is_nan()).map(|v| Ok(InstData::F64const { bits: v.to_bits() }))
                    }
                    _ => None,
                },
                InstData::FloatUn { op, arg } => match constant(f, &defs, *arg) {
                    Some(Const::F64(bits)) => {
                        let a = f64::from_bits(bits);
                        let value = match op {
                            FloatUnOp::Fneg => -a,
                            FloatUnOp::Fabs => a.abs(),
                            FloatUnOp::Floor => a.floor(),
                            FloatUnOp::Ceil => a.ceil(),
                            FloatUnOp::Trunc => a.trunc(),
                            FloatUnOp::Nearest => a.round_ties_even(),
                            FloatUnOp::Sqrt => a.sqrt(),
                        };
                        (!value.is_nan() || matches!(op, FloatUnOp::Fneg | FloatUnOp::Fabs))
                            .then(|| Ok(InstData::F64const { bits: value.to_bits() }))
                    }
                    _ => None,
                },
                InstData::Select { condition, if_true, if_false } => {
                    if if_true == if_false {
                        Some(Err(*if_true))
                    } else {
                        int_constant(f, &defs, *condition).map(|c| Err(if c != 0 { *if_true } else { *if_false }))
                    }
                }
                InstData::Conv { op, ty, arg } => {
                    let from = f.value_type(*arg);
                    match (op, constant(f, &defs, *arg)) {
                        (ConvOp::Uextend, Some(Const::Int(_, a))) => Some(Ok(InstData::Iconst { ty: *ty, imm: normalize(*ty, (a as u64 & mask(from)) as i64) })),
                        (ConvOp::Sextend, Some(Const::Int(_, a))) => Some(Ok(InstData::Iconst { ty: *ty, imm: normalize(*ty, normalize(from, a)) })),
                        (ConvOp::Ireduce, Some(Const::Int(_, a))) => Some(Ok(InstData::Iconst { ty: *ty, imm: normalize(*ty, a) })),
                        (ConvOp::Bitcast, Some(Const::Int(_, a))) if *ty == types::F64 => Some(Ok(InstData::F64const { bits: a as u64 })),
                        (ConvOp::Bitcast, Some(Const::F64(bits))) if *ty == types::I64 => Some(Ok(InstData::Iconst { ty: types::I64, imm: bits as i64 })),
                        (ConvOp::FcvtFromSint, Some(Const::Int(_, a))) => Some(Ok(InstData::F64const { bits: (normalize(from, a) as f64).to_bits() })),
                        _ => match (op, def_data(f, &defs, *arg)) {
                            (ConvOp::Bitcast, Some(InstData::Conv { op: ConvOp::Bitcast, arg: inner, .. })) if f.value_type(*inner) == *ty => Some(Err(*inner)),
                            (ConvOp::Ireduce, Some(InstData::Conv { op: ConvOp::Uextend | ConvOp::Sextend, arg: inner, .. })) if f.value_type(*inner) == *ty => Some(Err(*inner)),
                            (ConvOp::Bitcast, Some(InstData::Select { condition, if_true, if_false })) if *ty == types::F64 => {
                                unbox_round_trip(f, &defs, *condition, *if_true, *if_false).map(Err)
                            }
                            _ => None,
                        },
                    }
                }
                _ => None,
            };
            match replacement {
                Some(Ok(new_data)) if new_data != f.insts[inst.index()].data => {
                    f.insts[inst.index()].data = new_data;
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
        | InstData::StackAddr { .. } => data.clone(),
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
        let table: std::cell::RefCell<HashMap<InstData, Value>> = std::cell::RefCell::new(HashMap::new());
        let mut aliases: Vec<Option<Value>> = vec![None; f.value_types.len()];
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
// MemoryForwarding
// ============================================================================

/// Store-to-load and load-to-load forwarding with dead and redundant store
/// elimination, along dominator-tree paths of single-predecessor blocks.
///
/// Two accesses may alias unless their alias regions differ, they use the
/// same base with disjoint byte ranges, or their bases are different stack
/// slots. Any call that is not `pure` may read or write any memory. Stores
/// are only removed when overwritten in the same block before any possible
/// read, or when they write the value the location is known to hold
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

fn may_alias(slots: &HashMap<Value, StackSlot>, a: (Value, i32, u32, Option<u32>), b: (Value, i32, u32, Option<u32>)) -> bool {
    if let (Some(ra), Some(rb)) = (a.3, b.3)
        && ra != rb
    {
        return false;
    }
    if a.0 == b.0 {
        let (a_end, b_end) = (i64::from(a.1) + i64::from(a.2), i64::from(b.1) + i64::from(b.2));
        return i64::from(a.1) < b_end && i64::from(b.1) < a_end;
    }
    !matches!((slots.get(&a.0), slots.get(&b.0)), (Some(sa), Some(sb)) if sa != sb)
}

impl LirOptimization for MemoryForwarding {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let mut slots: HashMap<Value, StackSlot> = HashMap::new();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                if let InstData::StackAddr { slot, offset: 0 } = f.insts[inst.index()].data {
                    slots.insert(f.insts[inst.index()].results[0], slot);
                }
            }
        }
        let f_ref = &*f;
        let mut aliases: Vec<Option<Value>> = vec![None; f.value_types.len()];
        let mut dead: Vec<Inst> = Vec::new();
        let mut states: Vec<Option<Vec<MemEntry>>> = vec![None; f.blocks.len()];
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
                            if may_alias(&slots, key, (entry.base, entry.offset, entry.size, entry.region)) {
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
                        if let Some(index) = exact && state[index].value == value {
                            // The location already holds this value.
                            dead.push(inst);
                            continue;
                        }
                        if let Some(index) = exact && let Some(previous) = state[index].pending_store {
                            // Overwritten before anything could read it.
                            dead.push(previous);
                        }
                        state.retain(|e| !may_alias(&slots, key, (e.base, e.offset, e.size, e.region)));
                        state.push(MemEntry { base, offset: *offset, size: ty.bytes(), ty, region: flags.alias_region,
                            value, pending_store: Some(inst) });
                    }
                    InstData::Call { func, .. } if !f_ref.ext_funcs[func.index()].pure => state.clear(),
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

#[derive(Clone, Copy, Debug)]
struct Range {
    ulo: u64,
    uhi: u64,
    slo: i64,
    shi: i64,
}

impl Range {
    fn full(ty: Type) -> Self {
        let bits = ty.bits();
        let (slo, shi) = if bits >= 64 { (i64::MIN, i64::MAX) } else { (-(1i64 << (bits - 1)), (1i64 << (bits - 1)) - 1) };
        Self { ulo: 0, uhi: mask(ty), slo, shi }
    }

    /// Narrow by `x cc imm == truth`; `None` when the fact is contradictory.
    fn narrow(mut self, ty: Type, cc: IntCC, imm: i64, truth: bool) -> Option<Self> {
        let u = imm as u64 & mask(ty);
        let s = normalize(ty, imm);
        let cc = if truth { cc } else { negate(cc) };
        match cc {
            IntCC::Equal => {
                self.ulo = self.ulo.max(u); self.uhi = self.uhi.min(u);
                self.slo = self.slo.max(s); self.shi = self.shi.min(s);
            }
            IntCC::NotEqual => {
                if self.ulo == u { self.ulo = self.ulo.checked_add(1)?; }
                if self.uhi == u { self.uhi = self.uhi.checked_sub(1)?; }
                if self.slo == s { self.slo = self.slo.checked_add(1)?; }
                if self.shi == s { self.shi = self.shi.checked_sub(1)?; }
            }
            IntCC::UnsignedLessThan => self.uhi = self.uhi.min(u.checked_sub(1)?),
            IntCC::UnsignedLessThanOrEqual => self.uhi = self.uhi.min(u),
            IntCC::UnsignedGreaterThan => self.ulo = self.ulo.max(u.checked_add(1)?),
            IntCC::UnsignedGreaterThanOrEqual => self.ulo = self.ulo.max(u),
            IntCC::SignedLessThan => self.shi = self.shi.min(s.checked_sub(1)?),
            IntCC::SignedLessThanOrEqual => self.shi = self.shi.min(s),
            IntCC::SignedGreaterThan => self.slo = self.slo.max(s.checked_add(1)?),
            IntCC::SignedGreaterThanOrEqual => self.slo = self.slo.max(s),
        }
        (self.ulo <= self.uhi && self.slo <= self.shi).then_some(self)
    }

    /// `x cc imm` when every value of the range agrees.
    fn decide(&self, ty: Type, cc: IntCC, imm: i64) -> Option<bool> {
        let u = imm as u64 & mask(ty);
        let s = normalize(ty, imm);
        match cc {
            IntCC::Equal => {
                if self.ulo == self.uhi && self.ulo == u { Some(true) }
                else if u < self.ulo || u > self.uhi || s < self.slo || s > self.shi { Some(false) }
                else { None }
            }
            IntCC::NotEqual => self.decide(ty, IntCC::Equal, imm).map(|equal| !equal),
            IntCC::UnsignedLessThan => if self.uhi < u { Some(true) } else if self.ulo >= u { Some(false) } else { None },
            IntCC::UnsignedLessThanOrEqual => if self.uhi <= u { Some(true) } else if self.ulo > u { Some(false) } else { None },
            IntCC::UnsignedGreaterThan => if self.ulo > u { Some(true) } else if self.uhi <= u { Some(false) } else { None },
            IntCC::UnsignedGreaterThanOrEqual => if self.ulo >= u { Some(true) } else if self.uhi < u { Some(false) } else { None },
            IntCC::SignedLessThan => if self.shi < s { Some(true) } else if self.slo >= s { Some(false) } else { None },
            IntCC::SignedLessThanOrEqual => if self.shi <= s { Some(true) } else if self.slo > s { Some(false) } else { None },
            IntCC::SignedGreaterThan => if self.slo > s { Some(true) } else if self.shi <= s { Some(false) } else { None },
            IntCC::SignedGreaterThanOrEqual => if self.slo >= s { Some(true) } else if self.shi < s { Some(false) } else { None },
        }
    }
}

fn negate(cc: IntCC) -> IntCC {
    match cc {
        IntCC::Equal => IntCC::NotEqual,
        IntCC::NotEqual => IntCC::Equal,
        IntCC::SignedLessThan => IntCC::SignedGreaterThanOrEqual,
        IntCC::SignedLessThanOrEqual => IntCC::SignedGreaterThan,
        IntCC::SignedGreaterThan => IntCC::SignedLessThanOrEqual,
        IntCC::SignedGreaterThanOrEqual => IntCC::SignedLessThan,
        IntCC::UnsignedLessThan => IntCC::UnsignedGreaterThanOrEqual,
        IntCC::UnsignedLessThanOrEqual => IntCC::UnsignedGreaterThan,
        IntCC::UnsignedGreaterThan => IntCC::UnsignedLessThanOrEqual,
        IntCC::UnsignedGreaterThanOrEqual => IntCC::UnsignedLessThan,
    }
}

/// Facts valid in the current dominator subtree. Entering a block records
/// what it changes in `undo`; leaving it rolls those changes back.
#[derive(Default)]
struct Facts {
    truth: HashMap<Value, bool>,
    ranges: HashMap<Value, Range>,
    undo: Vec<Undo>,
}

enum Undo {
    Truth(Value, Option<bool>),
    Range(Value, Option<Range>),
}

impl Facts {
    /// Record `value != 0 == truth`, following comparisons to ranges.
    fn set_truth(&mut self, value: Value, truth: bool) {
        let previous = self.truth.insert(value, truth);
        self.undo.push(Undo::Truth(value, previous));
    }

    fn set_range(&mut self, value: Value, range: Range) {
        let previous = self.ranges.insert(value, range);
        self.undo.push(Undo::Range(value, previous));
    }

    fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().unwrap() {
                Undo::Truth(value, Some(old)) => { self.truth.insert(value, old); }
                Undo::Truth(value, None) => { self.truth.remove(&value); }
                Undo::Range(value, Some(old)) => { self.ranges.insert(value, old); }
                Undo::Range(value, None) => { self.ranges.remove(&value); }
            }
        }
    }

    fn assume(&mut self, f: &Function, defs: &[Option<Inst>], value: Value, truth: bool, depth: u32) {
        self.set_truth(value, truth);
        if depth > 4 { return; }
        match def_data(f, defs, value) {
            Some(InstData::IcmpImm { cc, lhs, imm }) => {
                if *cc == IntCC::NotEqual && *imm == 0 && is_boolean(f, defs, *lhs) {
                    self.assume(f, defs, *lhs, truth, depth + 1);
                }
                let ty = f.value_type(*lhs);
                let current = self.ranges.get(lhs).copied().unwrap_or_else(|| Range::full(ty));
                if let Some(narrowed) = current.narrow(ty, *cc, *imm, truth) {
                    self.set_range(*lhs, narrowed);
                }
            }
            Some(InstData::Icmp { cc, lhs, rhs }) => {
                if let Some(imm) = int_constant(f, defs, *rhs) {
                    let ty = f.value_type(*lhs);
                    let current = self.ranges.get(lhs).copied().unwrap_or_else(|| Range::full(ty));
                    if let Some(narrowed) = current.narrow(ty, *cc, imm, truth) {
                        self.set_range(*lhs, narrowed);
                    }
                }
            }
            _ => {}
        }
    }

    fn decide(&self, f: &Function, defs: &[Option<Inst>], value: Value, depth: u32) -> Option<bool> {
        if let Some(&truth) = self.truth.get(&value) { return Some(truth); }
        if depth > 4 { return None; }
        match def_data(f, defs, value)? {
            InstData::IcmpImm { cc, lhs, imm } => {
                if *cc == IntCC::NotEqual && *imm == 0 && is_boolean(f, defs, *lhs)
                    && let Some(truth) = self.decide(f, defs, *lhs, depth + 1)
                {
                    return Some(truth);
                }
                self.ranges.get(lhs)?.decide(f.value_type(*lhs), *cc, *imm)
            }
            InstData::Icmp { cc, lhs, rhs } => {
                let imm = int_constant(f, defs, *rhs)?;
                self.ranges.get(lhs)?.decide(f.value_type(*lhs), *cc, imm)
            }
            _ => None,
        }
    }
}

impl LirOptimization for GuardFolding {
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool {
        let cfg = analyses.cfg(f);
        let defs = defs(f, cfg);
        let f_ref = &*f;
        let facts = std::cell::RefCell::new(Facts::default());
        let mut decided_branches: Vec<(Inst, bool)> = Vec::new();
        let mut decided_values: Vec<(Inst, bool)> = Vec::new();
        walk_dominators(cfg, entry(f_ref), |block| {
            let mut facts = facts.borrow_mut();
            let mark = facts.undo.len();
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
            f.insts[inst.index()].data = InstData::Iconst { ty: types::I8, imm: i64::from(truth) };
        }
        for (inst, truth) in decided_branches {
            let InstData::Brif { then, otherwise, .. } = f.insts[inst.index()].data.clone() else { continue };
            f.insts[inst.index()].data = InstData::Jump { dest: if truth { then } else { otherwise } };
        }
        changed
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
        let forwarding: Vec<Option<(Vec<Value>, Edge)>> = f.blocks.iter().enumerate().map(|(index, data)| {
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
                    let mapped: Vec<Value> = dest.args.iter().map(|arg| {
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
        let mut merged = vec![false; f.blocks.len()];
        let mut aliases: Vec<Option<Value>> = vec![None; f.value_types.len()];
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
                let (stub, _) = new_inst(f, target, InstData::Return { values: vec![] }, &[]);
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
        let mut dead = vec![false; f.insts.len()];
        let mut dead_count = 0usize;
        // Block parameter -> (block, index) for parameters of reachable blocks.
        let mut param_of: HashMap<Value, (Block, usize)> = HashMap::new();
        for &block in &blocks {
            if block == entry_block { continue; }
            for (index, &param) in f.blocks[block.index()].params.iter().enumerate() {
                param_of.insert(param, (block, index));
            }
        }
        let mut dead_params: Vec<Vec<bool>> = f.blocks.iter().map(|b| vec![false; b.params.len()]).collect();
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
    use super::*;

    fn host(params: &[Type], returns: &[Type]) -> Signature { Signature::new(params, returns, CallConv::Host) }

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
        optimize(&mut func).unwrap();
        let brifs = func.blocks.iter().flat_map(|b| &b.insts)
            .filter(|i| matches!(func.insts[i.index()].data, InstData::Brif { .. })).count();
        assert_eq!(brifs, 1, "{func}");
        assert!(func.insts.iter().any(|n| matches!(n.data, InstData::IntBinImm { op: IntBinOp::Iadd, imm: 5, .. })), "{func}");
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
        let r1 = MemFlagsData::trusted().with_alias_region(Some(1));
        let r2 = MemFlagsData::trusted().with_alias_region(Some(2));
        b.ins().store(r1, value, bank, 8);
        b.ins().store(r2, value, bank, 16);
        let loaded = b.ins().load(types::I64, r1, bank, 8);
        b.ins().store(r1, loaded, bank, 8);
        b.ins().return_(&[loaded]);
        optimize(&mut func).unwrap();
        let block = &func.blocks[0];
        let stores = block.insts.iter().filter(|i| matches!(func.insts[i.index()].data, InstData::Store { .. })).count();
        let loads = block.insts.iter().filter(|i| matches!(func.insts[i.index()].data, InstData::Load { .. })).count();
        assert_eq!((stores, loads), (2, 0), "{func}");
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
        b.ins().store(MemFlagsData::trusted(), x, addr, 0);
        let positive = b.ins().icmp_imm(IntCC::SignedGreaterThan, x, 0);
        b.ins().brif(positive, then, &[], join, &[]);
        b.switch_to_block(then);
        let one = b.ins().iconst(types::I64, 1);
        b.ins().store(MemFlagsData::trusted(), one, addr, 0);
        b.ins().jump(join, &[]);
        b.switch_to_block(join);
        let read = b.ins().load(types::I64, MemFlagsData::trusted(), addr, 0);
        b.ins().return_(&[read]);
        optimize(&mut func).unwrap();
        assert!(!func.insts.iter().enumerate().any(|(i, n)| func.blocks.iter().any(|b| b.insts.contains(&Inst(i as u32)))
            && matches!(n.data, InstData::Load { .. } | InstData::Store { .. } | InstData::StackAddr { .. })), "{func}");
        assert!(func.blocks.iter().any(|b| b.params.len() == 1) || func.blocks.len() < 3, "{func}");
    }
}
