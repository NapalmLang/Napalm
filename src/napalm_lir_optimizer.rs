//! LIR pass infrastructure and analyses: CFG, dominators and post-dominators,
//! natural loops and preheaders, known and demanded bits, sparse value
//! ranges, use counts, value rewriting, instruction insertion, compaction and
//! verified pass scheduling. The passes themselves live in
//! `napalm_lir_optimizing.rs`.

use crate::napalm_arena::ScratchVec as Vec;
use super::{ValueList, Block, BlockData, ConvOp, Edge, Function, Inst, InstData, InstNode, IntBinOp, IntCC, Type, Value, types};
use crate::napalm_arena::ScratchMap as HashMap;

/// A LIR optimization pass. Passes that add or remove CFG edges must say so,
/// so the cached CFG/dominator analyses are rebuilt.
pub trait LirOptimization {
    /// Run once; true when the function changed.
    fn run(&self, f: &mut Function, analyses: &mut Analyses) -> bool;
    fn invalidates_cfg(&self) -> bool { false }
    fn name(&self) -> &'static str {
        let full = std::any::type_name::<Self>();
        full.rsplit("::").next().unwrap_or(full)
    }
}

/// One pipeline phase: its passes repeat, in order, until a round changes
/// nothing or `max_rounds` rounds ran.
pub struct Phase<'a> {
    pub passes: &'a [&'a dyn LirOptimization],
    pub max_rounds: usize,
    /// Run only when the previous phase changed the function.
    pub after_change: bool,
}

/// A pipeline of phases.
pub struct Optimize<'a> {
    pub phases: &'a [Phase<'a>],
    pub verify_each: bool,
}

impl Optimize<'_> {
    pub fn run(&self, f: &mut Function) -> Result<(), String> {
        let _scratch = crate::napalm_arena::StageArena::enter("lir-optimization");
        f.verify()?;
        // Passes only see reachable blocks; drop the others up front.
        compact(f);
        let mut analyses = Analyses::in_stage();
        // Each pass allocates in this arena, which is reclaimed when the pass
        // ends; cached analyses live in the stage arena (see `Analyses::cfg`).
        let mut steps = crate::napalm_arena::StepArena::new();
        let profile = std::env::var_os("NAPALM_JIT_PASS_EVENTS").is_some();
        let verify = self.verify_each || verify_env();
        let mut run_pass = |pass: &dyn LirOptimization, f: &mut Function, analyses: &mut Analyses| -> Result<bool, String> {
            let _step = steps.enter();
            let started = std::time::Instant::now();
            let changed = pass.run(f, analyses);
            if changed && pass.invalidates_cfg() {
                // Never let unreachable blocks linger: their stale edges would
                // not be kept in sync by later passes.
                compact(f);
                analyses.invalidate();
            }
            if profile {
                eprintln!("[napalm-lir] {} {} changed={changed} us={}", f.name, pass.name(), started.elapsed().as_micros());
            }
            if verify && changed {
                f.verify().map_err(|error| format!("LIR invalid after {}: {error}", pass.name()))?;
                verify_dominance(f).map_err(|error| format!("LIR SSA broken after {}: {error}", pass.name()))?;
            }
            Ok(changed)
        };
        let mut previous_changed = true;
        for phase in self.phases {
            if phase.after_change && !previous_changed { continue; }
            let mut phase_changed = false;
            for _ in 0..phase.max_rounds {
                let mut changed = false;
                for pass in phase.passes {
                    changed |= run_pass(*pass, f, &mut analyses)?;
                }
                phase_changed |= changed;
                if !changed { break; }
            }
            previous_changed = phase_changed;
        }
        f.verify()
    }
}

/// `NAPALM_LIR_VERIFY=1`: verify structure and SSA dominance after every pass
/// that changed something, also in release builds.
fn verify_env() -> bool {
    static VERIFY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *VERIFY.get_or_init(|| std::env::var_os("NAPALM_LIR_VERIFY").is_some())
}

/// Cached analyses of the current CFG.
#[derive(Default)]
pub struct Analyses {
    cfg: Option<Cfg>,
    /// Arena the cached analyses are built in: they outlive the pass that
    /// first asks for them, whose own scratch arena is reclaimed when it ends.
    home: Option<std::rc::Rc<bumpalo::Bump>>,
}

impl Analyses {
    /// Analyses cached in the scratch arena that is current now.
    pub fn in_stage() -> Self {
        Self { cfg: None, home: Some(crate::napalm_arena::bump()) }
    }

    pub fn cfg(&mut self, f: &Function) -> &Cfg {
        if self.cfg.is_none() {
            self.cfg = Some(match &self.home {
                Some(home) => crate::napalm_arena::with_arena(home, || Cfg::new(f)),
                None => Cfg::new(f),
            });
        }
        self.cfg.as_ref().unwrap()
    }
    pub fn invalidate(&mut self) { self.cfg = None; }
}

/// The function's entry block.
pub fn entry(f: &Function) -> Block { f.entry.unwrap_or(Block(0)) }

/// Successor blocks of `block`, one per edge (duplicates kept).
pub fn successors(f: &Function, block: Block) -> Vec<Block> {
    f.blocks[block.index()].insts.last()
        .map(|last| f.insts[last.index()].data.edges().iter().map(|edge| edge.block).collect())
        .unwrap_or_default()
}

// ============================================================================
// CFG, dominators, post-dominators
// ============================================================================

/// Control-flow graph with reverse postorder and dominators of the blocks
/// reachable from the entry.
pub struct Cfg {
    pub preds: Vec<Vec<Block>>,
    pub succs: Vec<Vec<Block>>,
    /// Reachable blocks in reverse postorder.
    pub rpo: Vec<Block>,
    /// Position in `rpo`, `u32::MAX` when unreachable.
    pub rpo_index: Vec<u32>,
    /// Immediate dominator (the entry has none).
    pub idom: Vec<Option<Block>>,
    /// Dominator-tree children, in reverse postorder.
    pub dom_children: Vec<Vec<Block>>,
}

impl Cfg {
    pub fn new(f: &Function) -> Self {
        let count = f.blocks.len();
        let succs: Vec<Vec<Block>> = (0..count).map(|index| successors(f, Block(index as u32))).collect();
        let entry = entry(f);
        // Iterative DFS postorder.
        let mut visited = crate::scratch_vec![false; count];
        let mut postorder = Vec::with_capacity(count);
        let mut stack = crate::scratch_vec![(entry, 0usize)];
        visited[entry.index()] = true;
        while let Some(&mut (block, ref mut next)) = stack.last_mut() {
            if let Some(&successor) = succs[block.index()].get(*next) {
                *next += 1;
                if !visited[successor.index()] {
                    visited[successor.index()] = true;
                    stack.push((successor, 0));
                }
            } else {
                postorder.push(block);
                stack.pop();
            }
        }
        let rpo: Vec<Block> = postorder.into_iter().rev().collect();
        let mut rpo_index = crate::scratch_vec![u32::MAX; count];
        for (position, block) in rpo.iter().enumerate() {
            rpo_index[block.index()] = position as u32;
        }
        let mut preds = crate::scratch_vec![Vec::new(); count];
        for &block in &rpo {
            for &successor in &succs[block.index()] {
                if !preds[successor.index()].contains(&block) {
                    preds[successor.index()].push(block);
                }
            }
        }
        // Cooper, Harvey and Kennedy: "A Simple, Fast Dominance Algorithm".
        let mut idom: Vec<Option<Block>> = crate::scratch_vec![None; count];
        idom[entry.index()] = Some(entry);
        let intersect = |idom: &[Option<Block>], mut a: Block, mut b: Block| {
            while a != b {
                while rpo_index[a.index()] > rpo_index[b.index()] { a = idom[a.index()].unwrap(); }
                while rpo_index[b.index()] > rpo_index[a.index()] { b = idom[b.index()].unwrap(); }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &block in rpo.iter().skip(1) {
                let mut new_idom = None;
                for &pred in &preds[block.index()] {
                    if idom[pred.index()].is_none() { continue; }
                    new_idom = Some(match new_idom {
                        None => pred,
                        Some(current) => intersect(&idom, pred, current),
                    });
                }
                if new_idom.is_some() && idom[block.index()] != new_idom {
                    idom[block.index()] = new_idom;
                    changed = true;
                }
            }
        }
        idom[entry.index()] = None;
        let mut dom_children = crate::scratch_vec![Vec::new(); count];
        for &block in &rpo {
            if let Some(parent) = idom[block.index()] {
                dom_children[parent.index()].push(block);
            }
        }
        Self { preds, succs, rpo, rpo_index, idom, dom_children }
    }

    pub fn reachable(&self, block: Block) -> bool { self.rpo_index[block.index()] != u32::MAX }

    /// `a` dominates `b` (reflexive).
    pub fn dominates(&self, a: Block, mut b: Block) -> bool {
        loop {
            if a == b { return true; }
            match self.idom[b.index()] {
                Some(parent) => b = parent,
                None => return false,
            }
        }
    }

    /// The edge `pred -> block` goes backwards in reverse postorder (a back
    /// edge, or a retreating edge of an irreducible region).
    pub fn retreating(&self, pred: Block, block: Block) -> bool {
        self.rpo_index[pred.index()] >= self.rpo_index[block.index()]
    }

    /// Dominance frontier of every reachable block.
    pub fn frontiers(&self) -> Vec<Vec<Block>> {
        let mut frontiers = crate::scratch_vec![Vec::new(); self.preds.len()];
        for &block in &self.rpo {
            let preds = &self.preds[block.index()];
            if preds.len() < 2 { continue; }
            let Some(idom) = self.idom[block.index()] else { continue };
            for &pred in preds {
                let mut runner = pred;
                while runner != idom {
                    if !frontiers[runner.index()].contains(&block) {
                        frontiers[runner.index()].push(block);
                    }
                    match self.idom[runner.index()] {
                        Some(next) => runner = next,
                        None => break,
                    }
                }
            }
        }
        frontiers
    }
}

/// Post-dominators over a virtual exit that every returning block reaches,
/// and control dependences (the reverse dominance frontiers).
pub struct PostDominators {
    /// The virtual exit node (`f.blocks.len()`).
    pub exit: usize,
    /// Immediate post-dominator (a block index or `exit`); `usize::MAX` for
    /// blocks from which no return is reachable.
    pub ipdom: Vec<usize>,
    /// `control[b]`: the blocks whose branch decides whether `b` runs.
    pub control: Vec<Vec<Block>>,
}

impl PostDominators {
    pub fn new(f: &Function, cfg: &Cfg) -> Self {
        let count = f.blocks.len();
        let exit = count;
        let returns: Vec<usize> = cfg.rpo.iter()
            .filter(|block| matches!(f.insts[terminator(f, **block).index()].data, InstData::Return { .. }))
            .map(|block| block.index())
            .collect();
        // Reverse graph: exit -> returning blocks, block -> its predecessors.
        let reverse_succs = |node: usize| -> Vec<usize> {
            if node == exit { returns.clone() } else { cfg.preds[node].iter().map(|b| b.index()).collect() }
        };
        let mut visited = crate::scratch_vec![false; count + 1];
        let mut postorder = Vec::new();
        let mut stack = crate::scratch_vec![(exit, reverse_succs(exit), 0usize)];
        visited[exit] = true;
        while let Some((node, succs, next)) = stack.last_mut() {
            if let Some(&succ) = succs.get(*next) {
                *next += 1;
                if !visited[succ] {
                    visited[succ] = true;
                    let succs = reverse_succs(succ);
                    stack.push((succ, succs, 0));
                }
            } else {
                postorder.push(*node);
                stack.pop();
            }
        }
        let order: Vec<usize> = postorder.into_iter().rev().collect();
        let mut index = crate::scratch_vec![usize::MAX; count + 1];
        for (position, &node) in order.iter().enumerate() { index[node] = position; }
        // Reverse-graph predecessors: original successors (+ exit for returns).
        let reverse_preds = |node: usize| -> Vec<usize> {
            let mut preds: Vec<usize> = cfg.succs[node].iter().map(|b| b.index()).filter(|&b| index[b] != usize::MAX).collect();
            if returns.contains(&node) { preds.push(exit); }
            preds.dedup();
            preds
        };
        let mut ipdom = crate::scratch_vec![usize::MAX; count + 1];
        ipdom[exit] = exit;
        let intersect = |ipdom: &[usize], mut a: usize, mut b: usize| {
            while a != b {
                while index[a] > index[b] { a = ipdom[a]; }
                while index[b] > index[a] { b = ipdom[b]; }
            }
            a
        };
        let mut changed = true;
        while changed {
            changed = false;
            for &node in order.iter().skip(1) {
                let mut new = usize::MAX;
                for pred in reverse_preds(node) {
                    if ipdom[pred] == usize::MAX { continue; }
                    new = if new == usize::MAX { pred } else { intersect(&ipdom, pred, new) };
                }
                if new != usize::MAX && ipdom[node] != new {
                    ipdom[node] = new;
                    changed = true;
                }
            }
        }
        // Control dependences: `b` is control dependent on every branch `x`
        // whose successors reach `b`'s post-dominator chain without `b`
        // post-dominating `x`.
        let mut control = crate::scratch_vec![Vec::new(); count];
        for &node in &order {
            if node == exit { continue; }
            let preds = reverse_preds(node);
            if preds.len() < 2 { continue; }
            for pred in preds {
                let mut runner = pred;
                while runner != ipdom[node] && runner != exit && runner != usize::MAX {
                    if !control[runner].contains(&Block(node as u32)) {
                        control[runner].push(Block(node as u32));
                    }
                    runner = ipdom[runner];
                }
            }
        }
        ipdom.truncate(count);
        Self { exit, ipdom, control }
    }

    /// Some return is reachable from `block`.
    pub fn reaches_exit(&self, block: Block) -> bool { self.ipdom[block.index()] != usize::MAX }
}

// ============================================================================
// Natural loops
// ============================================================================

/// A natural loop: every back edge into `header` (a block dominating its
/// source), with the blocks that reach those sources without the header.
pub struct Loop {
    pub header: Block,
    /// Member blocks (the header included), in reverse postorder.
    pub blocks: Vec<Block>,
    member: Vec<bool>,
    /// Sources of the back edges.
    pub latches: Vec<Block>,
}

impl Loop {
    pub fn contains(&self, block: Block) -> bool { self.member.get(block.index()).copied().unwrap_or(false) }
}

/// Natural loops, one per header, innermost (smallest) first.
pub fn natural_loops(cfg: &Cfg) -> Vec<Loop> {
    let count = cfg.preds.len();
    let mut loops = Vec::new();
    for &header in &cfg.rpo {
        let latches: Vec<Block> = cfg.preds[header.index()].iter().copied()
            .filter(|&pred| cfg.dominates(header, pred))
            .collect();
        if latches.is_empty() { continue; }
        let mut member = crate::scratch_vec![false; count];
        member[header.index()] = true;
        let mut stack = latches.clone();
        while let Some(block) = stack.pop() {
            if member[block.index()] { continue; }
            member[block.index()] = true;
            stack.extend(cfg.preds[block.index()].iter().copied());
        }
        let blocks = cfg.rpo.iter().copied().filter(|b| member[b.index()]).collect();
        loops.push(Loop { header, blocks, member, latches });
    }
    loops.sort_by_key(|lp| lp.blocks.len());
    loops
}

/// The loop's preheader: the header's only predecessor outside the loop,
/// ending in a jump to the header. With `create`, a missing one is made (a
/// new block with the header's parameter types that the outside edges now
/// target): the CFG changes and the second result is true. `None` when the
/// header is the entry block or there is no preheader and `create` is false.
pub fn preheader(f: &mut Function, cfg: &Cfg, lp: &Loop, create: bool) -> Option<(Block, bool)> {
    let header = lp.header;
    if header == entry(f) { return None; }
    let outside: Vec<Block> = cfg.preds[header.index()].iter().copied().filter(|p| !lp.contains(*p)).collect();
    if let [single] = outside.as_slice() {
        let last = terminator(f, *single);
        if matches!(&f.insts[last.index()].data, InstData::Jump { dest } if dest.block == header) {
            return Some((*single, false));
        }
    }
    if !create || outside.is_empty() { return None; }
    let types: Vec<Type> = f.blocks[header.index()].params.iter().map(|&p| f.value_type(p)).collect();
    f.blocks.push(BlockData::default());
    let pre = Block(f.blocks.len() as u32 - 1);
    let params: ValueList = types.iter().map(|&ty| f.new_value(ty)).collect();
    f.blocks[pre.index()].params = params.clone();
    f.blocks[pre.index()].cold = outside.iter().all(|p| f.blocks[p.index()].cold);
    let (jump, _) = new_inst(f, pre, InstData::Jump { dest: Edge { block: header, args: params } }, &[]);
    f.blocks[pre.index()].insts.push(jump);
    for pred in outside {
        let last = terminator(f, pred);
        for edge in f.insts[last.index()].data.edges_mut() {
            if edge.block == header { edge.block = pre; }
        }
    }
    Some((pre, true))
}

// ============================================================================
// Values: definitions, uses, rewriting
// ============================================================================

/// The defining instruction of every value produced by a reachable
/// instruction (`None` for block parameters).
pub fn defs(f: &Function, cfg: &Cfg) -> Vec<Option<Inst>> {
    let mut defs = crate::scratch_vec![None; f.value_types.len()];
    for &block in &cfg.rpo {
        for &inst in &f.blocks[block.index()].insts {
            for &result in &f.insts[inst.index()].results {
                defs[result.index()] = Some(inst);
            }
        }
    }
    defs
}

/// The block defining every value of a reachable block (parameters
/// included).
pub fn def_blocks(f: &Function, cfg: &Cfg) -> Vec<Option<Block>> {
    let mut blocks = crate::scratch_vec![None; f.value_types.len()];
    for &block in &cfg.rpo {
        for &param in &f.blocks[block.index()].params { blocks[param.index()] = Some(block); }
        for &inst in &f.blocks[block.index()].insts {
            for &result in &f.insts[inst.index()].results { blocks[result.index()] = Some(block); }
        }
    }
    blocks
}

/// Uses of every value in reachable blocks (edge arguments included).
pub fn use_counts(f: &Function, cfg: &Cfg) -> Vec<u32> {
    let mut counts = crate::scratch_vec![0u32; f.value_types.len()];
    for &block in &cfg.rpo {
        for &inst in &f.blocks[block.index()].insts {
            for arg in f.insts[inst.index()].data.args() {
                counts[arg.index()] += 1;
            }
        }
    }
    counts
}

/// Rewrite every operand through `aliases` (followed transitively).
pub fn replace_uses(f: &mut Function, aliases: &[Option<Value>]) {
    let resolve = |mut value: Value| {
        let mut steps = 0;
        while let Some(Some(next)) = aliases.get(value.index()) {
            if *next == value || steps > aliases.len() { break; }
            value = *next;
            steps += 1;
        }
        value
    };
    for node in &mut f.insts {
        node.data.for_each_value_mut(|value| *value = resolve(*value));
    }
}

/// Create an instruction node (not yet placed in any block's list) with
/// fresh result values.
pub fn new_inst(f: &mut Function, block: Block, data: InstData, result_types: &[Type]) -> (Inst, ValueList) {
    let results: ValueList = result_types.iter().map(|&ty| f.new_value(ty)).collect();
    let inst = Inst(f.insts.len() as u32);
    f.insts.push(InstNode { data, results: results.clone(), block });
    (inst, results)
}

/// A new value of `ty` (block parameters).
pub fn new_value(f: &mut Function, ty: Type) -> Value { f.new_value(ty) }

/// Insert `inst` into `block` before position `position`.
pub fn insert_inst(f: &mut Function, block: Block, position: usize, inst: Inst) {
    f.insts[inst.index()].block = block;
    f.blocks[block.index()].insts.insert(position, inst);
}

/// A new single-result instruction placed just before `block`'s terminator.
pub fn insert_before_terminator(f: &mut Function, block: Block, data: InstData, ty: Type) -> Value {
    let (inst, results) = new_inst(f, block, data, &[ty]);
    let position = f.blocks[block.index()].insts.len() - 1;
    insert_inst(f, block, position, inst);
    results[0]
}

/// The terminator instruction of `block`.
pub fn terminator(f: &Function, block: Block) -> Inst {
    *f.blocks[block.index()].insts.last().expect("LIR block without terminator")
}

/// Append `value` to every edge from `pred` to `block` (a new parameter of
/// `block` was added).
pub fn push_edge_arg(f: &mut Function, pred: Block, block: Block, value: Value) {
    let last = terminator(f, pred);
    for edge in f.insts[last.index()].data.edges_mut() {
        if edge.block == block { edge.args.push(value); }
    }
}

/// The arguments `pred` passes to `block`; `None` when two edges from `pred`
/// into `block` pass different ones.
pub fn edge_args(f: &Function, pred: Block, block: Block) -> Option<ValueList> {
    let last = terminator(f, pred);
    let mut found: Option<ValueList> = None;
    for edge in f.insts[last.index()].data.edges() {
        if edge.block != block { continue; }
        match &found {
            None => found = Some(edge.args.clone()),
            Some(args) if *args == edge.args => {}
            Some(_) => return None,
        }
    }
    found
}

/// Remove the blocks unreachable from the entry and renumber the rest
/// (in reverse postorder, the entry first).
pub fn compact(f: &mut Function) {
    let cfg = Cfg::new(f);
    if cfg.rpo.len() == f.blocks.len() && cfg.rpo.iter().enumerate().all(|(i, b)| b.index() == i) {
        return;
    }
    let mut remap = crate::scratch_vec![None; f.blocks.len()];
    for (position, &block) in cfg.rpo.iter().enumerate() {
        remap[block.index()] = Some(Block(position as u32));
    }
    let old_blocks = std::mem::take(&mut f.blocks);
    let mut blocks: Vec<BlockData> = Vec::with_capacity(cfg.rpo.len());
    for &block in &cfg.rpo {
        blocks.push(old_blocks[block.index()].clone());
    }
    for (index, data) in blocks.iter().enumerate() {
        for &inst in &data.insts {
            let node = &mut f.insts[inst.index()];
            node.block = Block(index as u32);
            for edge in node.data.edges_mut() {
                edge.block = remap[edge.block.index()].expect("edge into an unreachable block");
            }
        }
    }
    f.blocks = blocks.into_vec();
    f.entry = Some(Block(0));
}

/// SSA dominance: every operand of a reachable instruction is defined by an
/// instruction or block parameter that dominates the use (earlier in the same
/// block, or in a dominating block). Edge arguments are uses in the branching
/// block. Variables (`UseVar`/`DefVar`) are not SSA values and are skipped.
pub fn verify_dominance(f: &Function) -> Result<(), String> {
    let cfg = Cfg::new(f);
    // Definition site: (block, position in block; params at usize::MAX-free 0).
    let mut site: Vec<Option<(Block, usize)>> = crate::scratch_vec![None; f.value_types.len()];
    for &block in &cfg.rpo {
        for &param in &f.blocks[block.index()].params {
            site[param.index()] = Some((block, 0));
        }
        for (position, &inst) in f.blocks[block.index()].insts.iter().enumerate() {
            for &result in &f.insts[inst.index()].results {
                site[result.index()] = Some((block, position + 1));
            }
        }
    }
    for &block in &cfg.rpo {
        for (position, &inst) in f.blocks[block.index()].insts.iter().enumerate() {
            for arg in f.insts[inst.index()].data.args() {
                let Some((def_block, def_position)) = site[arg.index()] else {
                    return Err(format!("{inst} in {block} uses {arg}, defined nowhere reachable"));
                };
                let dominated = if def_block == block {
                    def_position <= position
                } else {
                    cfg.dominates(def_block, block)
                };
                if !dominated {
                    return Err(format!("{inst} in {block} uses {arg} defined in {def_block}, which does not dominate it"));
                }
            }
        }
    }
    Ok(())
}

/// Replace the operation of `inst` in place. Its results lose any
/// no-signed-wrap mark: the proof was about the old operation (e.g.
/// `(a + 1) + 2` without signed wrap says nothing about `a + 3`).
/// The mark survives the same operation with a constant operand written as
/// an immediate (`x + iconst c` -> `x + c`).
pub fn rewrite_inst(f: &mut Function, inst: Inst, data: InstData) {
    let marked = f.insts[inst.index()].results.first().is_some_and(|result| f.no_signed_wrap.contains(result));
    if marked && !same_arithmetic(f, &f.insts[inst.index()].data, &data) {
        let result = f.insts[inst.index()].results[0];
        f.no_signed_wrap.remove(&result);
    }
    f.insts[inst.index()].data = data;
}

/// `new` computes `old`'s operation on the same operands (an operand
/// constant may become the immediate, either side of a commutative op).
fn same_arithmetic(f: &Function, old: &InstData, new: &InstData) -> bool {
    if old == new { return true; }
    let constant = |value: Value| f.insts.iter().find(|node| node.results.first() == Some(&value)).and_then(|node| match node.data {
        InstData::Iconst { imm, .. } => Some(imm),
        _ => None,
    });
    match (old, new) {
        (InstData::IntBin { op, lhs, rhs }, InstData::IntBinImm { op: new_op, lhs: new_lhs, imm }) if op == new_op => {
            let ty = f.value_type(*new_lhs);
            let same_const = |value: Value| constant(value).is_some_and(|c| normalize(ty, c) == normalize(ty, *imm));
            (lhs == new_lhs && same_const(*rhs))
                || (matches!(op, IntBinOp::Iadd | IntBinOp::Imul) && rhs == new_lhs && same_const(*lhs))
        }
        _ => false,
    }
}

/// Instructions without side effects whose result may be dropped when unused.
pub fn removable(f: &Function, data: &InstData) -> bool {
    match data {
        InstData::Iconst { .. } | InstData::F64const { .. } | InstData::IntBin { .. } | InstData::IntBinImm { .. }
        | InstData::Ineg { .. } | InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::FloatBin { .. }
        | InstData::FloatUn { .. } | InstData::Fcmp { .. } | InstData::Select { .. } | InstData::Conv { .. }
        | InstData::StackAddr { .. } | InstData::UseVar { .. } | InstData::IntOverflow { .. } => true,
        // Undefined on a zero divisor, which the front end guards: an unused
        // division may go.
        InstData::IntDiv { .. } => true,
        // A trusted load never traps; an untrusted one may (keep it).
        InstData::Load { flags, .. } => flags.trusted,
        InstData::Call { func, .. } => f.ext_funcs[func.index()].pure,
        _ => false,
    }
}

/// May read or write any memory: an impure or indirect call.
pub fn clobbers_memory(f: &Function, data: &InstData) -> bool {
    match data {
        InstData::Call { func, .. } => !f.ext_funcs[func.index()].pure,
        InstData::CallIndirect { .. } => true,
        _ => false,
    }
}

// ============================================================================
// Memory locations
// ============================================================================

/// A memory access: base address value, byte offset, size and alias region.
pub type Location = (Value, i32, u32, Option<u32>);

/// What decides whether two accesses may overlap: the stack slot each base
/// starts (`stack_addr ss, 0`) and the alias region hierarchy.
pub struct MemoryModel {
    slots: HashMap<Value, super::StackSlot>,
    parents: Vec<Option<u32>>,
}

impl MemoryModel {
    pub fn new(f: &Function, cfg: &Cfg) -> Self {
        let mut slots = HashMap::default();
        for &block in &cfg.rpo {
            for &inst in &f.blocks[block.index()].insts {
                if let InstData::StackAddr { slot, offset: 0 } = f.insts[inst.index()].data {
                    slots.insert(f.insts[inst.index()].results[0], slot);
                }
            }
        }
        Self { slots, parents: f.alias_parents.as_slice().into() }
    }

    /// inner is outer or one of its descendants.
    pub fn contains(&self, outer: u32, mut inner: u32) -> bool {
        loop {
            if inner == outer { return true; }
            match self.parents.get(inner as usize).copied().flatten() {
                Some(parent) => inner = parent,
                None => return false,
            }
        }
    }

    /// Two accesses may overlap unless their alias regions are disjoint
    /// (neither contains the other), they use the same base with disjoint
    /// byte ranges, or their bases are different stack slots.
    pub fn may_alias(&self, a: Location, b: Location) -> bool {
        if let (Some(ra), Some(rb)) = (a.3, b.3)
            && !self.contains(ra, rb)
            && !self.contains(rb, ra)
        {
            return false;
        }
        if a.0 == b.0 {
            let (a_end, b_end) = (i64::from(a.1) + i64::from(a.2), i64::from(b.1) + i64::from(b.2));
            return i64::from(a.1) < b_end && i64::from(b.1) < a_end;
        }
        !matches!((self.slots.get(&a.0), self.slots.get(&b.0)), (Some(sa), Some(sb)) if sa != sb)
    }
}

/// The location an access instruction reads or writes.
pub fn access_location(f: &Function, data: &InstData) -> Option<Location> {
    match data {
        InstData::Load { ty, flags, addr, offset } => Some((*addr, *offset, ty.bytes(), flags.alias_region)),
        InstData::Store { flags, value, addr, offset } => Some((*addr, *offset, f.value_type(*value).bytes(), flags.alias_region)),
        _ => None,
    }
}

/// What a loop may write: the regions each memory-clobbering call leaves
/// untouched (empty: it may touch anything), and the locations it stores to.
pub struct LoopMemory {
    pub calls: Vec<Vec<u32>>,
    pub stores: Vec<Location>,
}

impl LoopMemory {
    pub fn new(f: &Function, lp: &Loop) -> Self {
        let mut memory = Self { calls: Vec::new(), stores: Vec::new() };
        for &block in &lp.blocks {
            for &inst in &f.blocks[block.index()].insts {
                let data = &f.insts[inst.index()].data;
                match data {
                    InstData::Store { .. } => memory.stores.push(access_location(f, data).unwrap()),
                    _ if clobbers_memory(f, data) => memory.calls.push(f.call_untouched.get(&inst).map(|v| Vec::from(v.as_slice())).unwrap_or_default()),
                    _ => {}
                }
            }
        }
        memory
    }

    /// Nothing in the loop may write `location`.
    pub fn preserves(&self, memory: &MemoryModel, location: Location) -> bool {
        let untouched = |regions: &Vec<u32>| location.3.is_some_and(|region| regions.iter().any(|&outer| memory.contains(outer, region)));
        self.calls.iter().all(untouched) && self.stores.iter().all(|&store| !memory.may_alias(store, location))
    }
}

// ============================================================================
// Integer helpers
// ============================================================================

pub fn mask(ty: Type) -> u64 {
    if ty.bits() >= 64 { u64::MAX } else { (1u64 << ty.bits()) - 1 }
}

/// `value` truncated to `ty` and sign-extended back (LIR's immediate form).
pub fn normalize(ty: Type, value: i64) -> i64 {
    let bits = ty.bits();
    if bits >= 64 { return value; }
    let shift = 64 - bits;
    (value << shift) >> shift
}

pub fn signed_min(ty: Type) -> i64 { normalize(ty, 1i64 << (ty.bits() - 1)) }
pub fn signed_max(ty: Type) -> i64 { (mask(ty) >> 1) as i64 }

/// Every bit at or below the highest set bit of `x`.
fn smear(x: u64) -> u64 {
    if x == 0 { 0 } else { u64::MAX >> x.leading_zeros() }
}

pub fn negate(cc: IntCC) -> IntCC {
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

/// `a cc b` is `b swap(cc) a`.
pub fn swap(cc: IntCC) -> IntCC {
    match cc {
        IntCC::SignedLessThan => IntCC::SignedGreaterThan,
        IntCC::SignedLessThanOrEqual => IntCC::SignedGreaterThanOrEqual,
        IntCC::SignedGreaterThan => IntCC::SignedLessThan,
        IntCC::SignedGreaterThanOrEqual => IntCC::SignedLessThanOrEqual,
        IntCC::UnsignedLessThan => IntCC::UnsignedGreaterThan,
        IntCC::UnsignedLessThanOrEqual => IntCC::UnsignedGreaterThanOrEqual,
        IntCC::UnsignedGreaterThan => IntCC::UnsignedLessThan,
        IntCC::UnsignedGreaterThanOrEqual => IntCC::UnsignedLessThanOrEqual,
        cc => cc,
    }
}

// ============================================================================
// Value ranges
// ============================================================================

/// The values an integer may hold, as an unsigned and a signed interval of
/// its type (both always valid, each tightened from the other).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Range {
    pub ulo: u64,
    pub uhi: u64,
    pub slo: i64,
    pub shi: i64,
}

impl Range {
    pub fn full(ty: Type) -> Self {
        Self { ulo: 0, uhi: mask(ty), slo: signed_min(ty), shi: signed_max(ty) }
    }

    pub fn constant(ty: Type, imm: i64) -> Self {
        let (u, s) = (imm as u64 & mask(ty), normalize(ty, imm));
        Self { ulo: u, uhi: u, slo: s, shi: s }
    }

    pub fn unsigned(ty: Type, lo: u64, hi: u64) -> Self {
        Self { ulo: lo, uhi: hi, ..Self::full(ty) }.tighten(ty)
    }

    pub fn signed(ty: Type, lo: i64, hi: i64) -> Self {
        Self { slo: lo, shi: hi, ..Self::full(ty) }.tighten(ty)
    }

    fn valid(&self) -> bool { self.ulo <= self.uhi && self.slo <= self.shi }

    pub fn single(&self) -> Option<u64> { (self.ulo == self.uhi).then_some(self.ulo) }

    pub fn union(self, other: Self) -> Self {
        Self {
            ulo: self.ulo.min(other.ulo),
            uhi: self.uhi.max(other.uhi),
            slo: self.slo.min(other.slo),
            shi: self.shi.max(other.shi),
        }
    }

    pub fn intersect(self, ty: Type, other: Self) -> Option<Self> {
        let range = Self {
            ulo: self.ulo.max(other.ulo),
            uhi: self.uhi.min(other.uhi),
            slo: self.slo.max(other.slo),
            shi: self.shi.min(other.shi),
        };
        range.valid().then(|| range.tighten(ty)).filter(Range::valid)
    }

    /// Each interval narrowed by what the other says (when the unsigned
    /// interval lies in one signed half, and vice versa).
    pub fn tighten(mut self, ty: Type) -> Self {
        if !self.valid() { return self; }
        let smax = signed_max(ty) as u64;
        let m = mask(ty);
        if self.uhi <= smax {
            self.slo = self.slo.max(self.ulo as i64);
            self.shi = self.shi.min(self.uhi as i64);
        } else if self.ulo > smax {
            self.slo = self.slo.max(normalize(ty, self.ulo as i64));
            self.shi = self.shi.min(normalize(ty, self.uhi as i64));
        }
        if self.slo >= 0 {
            self.ulo = self.ulo.max(self.slo as u64);
            self.uhi = self.uhi.min(self.shi as u64);
        } else if self.shi < 0 {
            self.ulo = self.ulo.max(self.slo as u64 & m);
            self.uhi = self.uhi.min(self.shi as u64 & m);
        }
        self
    }

    /// Narrow by `self cc other` holding; `None` when that is impossible.
    pub fn narrow_against(mut self, ty: Type, cc: IntCC, other: &Range) -> Option<Self> {
        match cc {
            IntCC::Equal => return self.intersect(ty, *other),
            IntCC::NotEqual => {
                if let Some(u) = other.single() {
                    let s = other.slo;
                    if self.ulo == u { self.ulo = u.checked_add(1)?; }
                    if self.uhi == u { self.uhi = u.checked_sub(1)?; }
                    if self.slo == s { self.slo = s.checked_add(1)?; }
                    if self.shi == s { self.shi = s.checked_sub(1)?; }
                }
            }
            IntCC::UnsignedLessThan => self.uhi = self.uhi.min(other.uhi.checked_sub(1)?),
            IntCC::UnsignedLessThanOrEqual => self.uhi = self.uhi.min(other.uhi),
            IntCC::UnsignedGreaterThan => self.ulo = self.ulo.max(other.ulo.checked_add(1)?),
            IntCC::UnsignedGreaterThanOrEqual => self.ulo = self.ulo.max(other.ulo),
            IntCC::SignedLessThan => self.shi = self.shi.min(other.shi.checked_sub(1)?),
            IntCC::SignedLessThanOrEqual => self.shi = self.shi.min(other.shi),
            IntCC::SignedGreaterThan => self.slo = self.slo.max(other.slo.checked_add(1)?),
            IntCC::SignedGreaterThanOrEqual => self.slo = self.slo.max(other.slo),
        }
        // A bound pushed past the type's end leaves the interval empty.
        self.valid().then(|| self.tighten(ty)).filter(Range::valid)
    }

    /// `x cc imm == truth`, narrowed.
    pub fn narrow(self, ty: Type, cc: IntCC, imm: i64, truth: bool) -> Option<Self> {
        let cc = if truth { cc } else { negate(cc) };
        self.narrow_against(ty, cc, &Range::constant(ty, imm))
    }

    /// `self cc other` when every pair of values agrees.
    pub fn compare(&self, cc: IntCC, other: &Range) -> Option<bool> {
        let disjoint = self.uhi < other.ulo || other.uhi < self.ulo || self.shi < other.slo || other.shi < self.slo;
        match cc {
            IntCC::Equal => {
                if disjoint { Some(false) }
                else if self.single().is_some() && self.single() == other.single() { Some(true) }
                else { None }
            }
            IntCC::NotEqual => self.compare(IntCC::Equal, other).map(|equal| !equal),
            IntCC::UnsignedLessThan => if self.uhi < other.ulo { Some(true) } else if self.ulo >= other.uhi { Some(false) } else { None },
            IntCC::UnsignedLessThanOrEqual => if self.uhi <= other.ulo { Some(true) } else if self.ulo > other.uhi { Some(false) } else { None },
            IntCC::SignedLessThan => if self.shi < other.slo { Some(true) } else if self.slo >= other.shi { Some(false) } else { None },
            IntCC::SignedLessThanOrEqual => if self.shi <= other.slo { Some(true) } else if self.slo > other.shi { Some(false) } else { None },
            cc => other.compare(swap(cc), self),
        }
    }

    /// `self cc imm` when every value agrees.
    pub fn decide(&self, ty: Type, cc: IntCC, imm: i64) -> Option<bool> {
        self.compare(cc, &Range::constant(ty, imm))
    }

    /// Unsigned and signed widening of `old` towards `new` (loop parameters).
    fn widen(self, ty: Type, new: Self) -> Self {
        let full = Self::full(ty);
        Self {
            ulo: if new.ulo < self.ulo { full.ulo } else { self.ulo },
            uhi: if new.uhi > self.uhi { full.uhi } else { self.uhi },
            slo: if new.slo < self.slo { full.slo } else { self.slo },
            shi: if new.shi > self.shi { full.shi } else { self.shi },
        }
    }
}

/// The range of `op` applied to operands in `a` and `b`.
fn int_op_range(op: IntBinOp, ty: Type, a: Range, b: Range) -> Range {
    let m = mask(ty);
    let (smin, smax) = (i128::from(signed_min(ty)), i128::from(signed_max(ty)));
    let signed = |lo: i128, hi: i128| -> Option<(i64, i64)> {
        (lo >= smin && hi <= smax).then_some((lo as i64, hi as i64))
    };
    let build = |unsigned: Option<(u64, u64)>, signed: Option<(i64, i64)>| -> Range {
        let mut range = Range::full(ty);
        if let Some((lo, hi)) = unsigned { range.ulo = lo; range.uhi = hi; }
        if let Some((lo, hi)) = signed { range.slo = lo; range.shi = hi; }
        range.tighten(ty)
    };
    let shift = b.single().map(|k| (k & u64::from(ty.bits() - 1)) as u32);
    match op {
        IntBinOp::Iadd => build(
            a.uhi.checked_add(b.uhi).filter(|&hi| hi <= m).map(|hi| (a.ulo + b.ulo, hi)),
            signed(i128::from(a.slo) + i128::from(b.slo), i128::from(a.shi) + i128::from(b.shi)),
        ),
        IntBinOp::Isub => build(
            (a.ulo >= b.uhi).then(|| (a.ulo - b.uhi, a.uhi - b.ulo)),
            signed(i128::from(a.slo) - i128::from(b.shi), i128::from(a.shi) - i128::from(b.slo)),
        ),
        IntBinOp::Imul => {
            let corners = [
                i128::from(a.slo) * i128::from(b.slo), i128::from(a.slo) * i128::from(b.shi),
                i128::from(a.shi) * i128::from(b.slo), i128::from(a.shi) * i128::from(b.shi),
            ];
            build(
                a.uhi.checked_mul(b.uhi).filter(|&hi| hi <= m).map(|hi| (a.ulo * b.ulo, hi)),
                signed(*corners.iter().min().unwrap(), *corners.iter().max().unwrap()),
            )
        }
        IntBinOp::Band => build(Some((0, a.uhi.min(b.uhi))), None),
        IntBinOp::Bor => build(Some((a.ulo.max(b.ulo), smear(a.uhi | b.uhi) & m)), None),
        IntBinOp::Bxor => build(Some((0, smear(a.uhi | b.uhi) & m)), None),
        IntBinOp::Ushr => match shift {
            Some(k) => build(Some((a.ulo >> k, a.uhi >> k)), None),
            None => build(Some((0, a.uhi)), None),
        },
        IntBinOp::Sshr => match shift {
            Some(k) => build(None, Some((a.slo >> k, a.shi >> k))),
            None => Range::full(ty),
        },
        IntBinOp::Ishl => match shift {
            Some(k) if a.uhi <= m >> k => build(Some((a.ulo << k, a.uhi << k)), None),
            _ => Range::full(ty),
        },
    }
}

/// The range of an instruction's integer result from its operands' ranges.
pub fn inst_range(f: &Function, data: &InstData, ty: Type, get: &dyn Fn(Value) -> Range) -> Range {
    match data {
        InstData::Iconst { imm, .. } => Range::constant(ty, *imm),
        InstData::IntBin { op, lhs, rhs } => int_op_range(*op, ty, get(*lhs), get(*rhs)),
        InstData::IntBinImm { op, lhs, imm } => int_op_range(*op, ty, get(*lhs), Range::constant(ty, *imm)),
        InstData::Ineg { arg } => int_op_range(IntBinOp::Isub, ty, Range::constant(ty, 0), get(*arg)),
        InstData::Icmp { cc, lhs, rhs } => match get(*lhs).compare(*cc, &get(*rhs)) {
            Some(truth) => Range::constant(types::I8, i64::from(truth)),
            None => Range::unsigned(types::I8, 0, 1),
        },
        InstData::IcmpImm { cc, lhs, imm } => match get(*lhs).decide(f.value_type(*lhs), *cc, *imm) {
            Some(truth) => Range::constant(types::I8, i64::from(truth)),
            None => Range::unsigned(types::I8, 0, 1),
        },
        InstData::Fcmp { .. } => Range::unsigned(types::I8, 0, 1),
        InstData::Select { if_true, if_false, .. } => get(*if_true).union(get(*if_false)),
        InstData::Conv { op, ty: to, arg } => {
            let range = get(*arg);
            match op {
                ConvOp::Uextend => Range::unsigned(*to, range.ulo, range.uhi),
                ConvOp::Sextend => Range::signed(*to, range.slo, range.shi),
                ConvOp::Ireduce => {
                    if range.uhi <= mask(*to) { Range::unsigned(*to, range.ulo, range.uhi) }
                    else if range.slo >= signed_min(*to) && range.shi <= signed_max(*to) { Range::signed(*to, range.slo, range.shi) }
                    else { Range::full(*to) }
                }
                _ => Range::full(ty),
            }
        }
        _ => Range::full(ty),
    }
}

/// The value is an `I8` 0/1: a comparison, a constant 0/1, or a bitwise
/// combination or negation of such values.
pub fn is_boolean(f: &Function, defs: &[Option<Inst>], value: Value) -> bool {
    fn walk(f: &Function, defs: &[Option<Inst>], value: Value, depth: u32) -> bool {
        if f.value_type(value) != types::I8 || depth > 6 { return false; }
        let Some(inst) = defs.get(value.index()).copied().flatten() else { return false };
        match &f.insts[inst.index()].data {
            InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::Fcmp { .. } => true,
            InstData::Iconst { imm, .. } => *imm == 0 || *imm == 1,
            InstData::IntBin { op: IntBinOp::Band | IntBinOp::Bor | IntBinOp::Bxor, lhs, rhs } => {
                walk(f, defs, *lhs, depth + 1) && walk(f, defs, *rhs, depth + 1)
            }
            InstData::IntBinImm { op: IntBinOp::Bxor | IntBinOp::Band | IntBinOp::Bor, lhs, imm } => {
                (*imm == 0 || *imm == 1) && walk(f, defs, *lhs, depth + 1)
            }
            InstData::Select { if_true, if_false, .. } => walk(f, defs, *if_true, depth + 1) && walk(f, defs, *if_false, depth + 1),
            _ => false,
        }
    }
    walk(f, defs, value, 0)
}

/// The normalized integer constant `value` is defined as.
pub fn constant_int(f: &Function, defs: &[Option<Inst>], value: Value) -> Option<i64> {
    let inst = defs.get(value.index()).copied().flatten()?;
    match f.insts[inst.index()].data {
        InstData::Iconst { ty, imm } => Some(normalize(ty, imm)),
        _ => None,
    }
}

/// Facts valid in the current dominator subtree: the truth of branch
/// conditions, and ranges of values compared with constants. Entering a
/// block records changes in an undo log; leaving it rolls them back.
#[derive(Default)]
pub struct TruthFacts {
    truth: HashMap<Value, bool>,
    ranges: HashMap<Value, Range>,
    undo: Vec<TruthUndo>,
}

enum TruthUndo {
    Truth(Value, Option<bool>),
    Range(Value, Option<Range>),
}

impl TruthFacts {
    pub fn mark(&self) -> usize { self.undo.len() }

    pub fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            match self.undo.pop().unwrap() {
                TruthUndo::Truth(value, Some(old)) => { self.truth.insert(value, old); }
                TruthUndo::Truth(value, None) => { self.truth.remove(&value); }
                TruthUndo::Range(value, Some(old)) => { self.ranges.insert(value, old); }
                TruthUndo::Range(value, None) => { self.ranges.remove(&value); }
            }
        }
    }

    fn set_truth(&mut self, value: Value, truth: bool) {
        let previous = self.truth.insert(value, truth);
        self.undo.push(TruthUndo::Truth(value, previous));
    }

    fn narrow(&mut self, f: &Function, value: Value, cc: IntCC, imm: i64, truth: bool) {
        let ty = f.value_type(value);
        let current = self.ranges.get(&value).copied().unwrap_or_else(|| Range::full(ty));
        if let Some(narrowed) = current.narrow(ty, cc, imm, truth) {
            let previous = self.ranges.insert(value, narrowed);
            self.undo.push(TruthUndo::Range(value, previous));
        }
    }

    /// Record `value != 0 == truth`, following comparisons to ranges.
    pub fn assume(&mut self, f: &Function, defs: &[Option<Inst>], value: Value, truth: bool, depth: u32) {
        self.set_truth(value, truth);
        if depth > 4 { return; }
        let Some(inst) = defs.get(value.index()).copied().flatten() else { return };
        match f.insts[inst.index()].data {
            InstData::IcmpImm { cc, lhs, imm } => {
                if cc == IntCC::NotEqual && imm == 0 && is_boolean(f, defs, lhs) {
                    self.assume(f, defs, lhs, truth, depth + 1);
                }
                self.narrow(f, lhs, cc, imm, truth);
            }
            InstData::Icmp { cc, lhs, rhs } => {
                if let Some(imm) = constant_int(f, defs, rhs) { self.narrow(f, lhs, cc, imm, truth); }
            }
            _ => {}
        }
    }

    /// The truth of `value != 0` when the facts decide it.
    pub fn decide(&self, f: &Function, defs: &[Option<Inst>], value: Value, depth: u32) -> Option<bool> {
        if let Some(&truth) = self.truth.get(&value) { return Some(truth); }
        if depth > 4 { return None; }
        let inst = defs.get(value.index()).copied().flatten()?;
        match f.insts[inst.index()].data {
            InstData::IcmpImm { cc, lhs, imm } => {
                if cc == IntCC::NotEqual && imm == 0 && is_boolean(f, defs, lhs)
                    && let Some(truth) = self.decide(f, defs, lhs, depth + 1)
                {
                    return Some(truth);
                }
                self.ranges.get(&lhs)?.decide(f.value_type(lhs), cc, imm)
            }
            InstData::Icmp { cc, lhs, rhs } => {
                let imm = constant_int(f, defs, rhs)?;
                self.ranges.get(&lhs)?.decide(f.value_type(lhs), cc, imm)
            }
            _ => None,
        }
    }
}

/// Facts valid in the current dominator subtree: the refined range of some
/// values. Entering a block records changes in an undo log; leaving it rolls
/// them back.
#[derive(Default)]
pub struct RangeFacts {
    refined: HashMap<Value, Range>,
    undo: Vec<(Value, Option<Range>)>,
}

impl RangeFacts {
    pub fn mark(&self) -> usize { self.undo.len() }

    pub fn rollback(&mut self, mark: usize) {
        while self.undo.len() > mark {
            let (value, old) = self.undo.pop().unwrap();
            match old {
                Some(range) => { self.refined.insert(value, range); }
                None => { self.refined.remove(&value); }
            }
        }
    }

    fn refine(&mut self, value: Value, range: Range) {
        let old = self.refined.insert(value, range);
        self.undo.push((value, old));
    }
}

/// Sparse value range propagation: a range for every integer value, from its
/// definition and the branch conditions dominating it. Ranges at loop
/// parameters are found by optimistic iteration with widening, then one
/// narrowing walk; a function that does not stabilize gets no ranges.
pub struct ValueRanges {
    /// Range at the definition (`None`: a float, or unknown).
    base: Vec<Option<Range>>,
    /// For every block parameter: the range each predecessor passes, by the
    /// predecessor's position in `cfg.preds`.
    incoming: Vec<Vec<Option<Range>>>,
    /// Position of `pred` among `block`'s predecessors, by `(pred, block)`.
    pred_position: HashMap<(Block, Block), usize>,
}

impl ValueRanges {
    pub fn compute(f: &Function, cfg: &Cfg, defs: &[Option<Inst>]) -> Option<Self> {
        let pred_position = cfg.rpo.iter()
            .flat_map(|&block| cfg.preds[block.index()].iter().enumerate().map(move |(position, &pred)| ((pred, block), position)))
            .collect();
        let mut ranges = Self { base: crate::scratch_vec![None; f.value_types.len()], incoming: crate::scratch_vec![Vec::new(); f.value_types.len()], pred_position };
        let has_loops = cfg.rpo.iter().any(|&b| cfg.preds[b.index()].iter().any(|&p| cfg.retreating(p, b)));
        let mut stable = false;
        for iteration in 0..12 {
            let changed = ranges.walk(f, cfg, defs, iteration >= 3, &mut |_, _| {});
            if !changed || !has_loops {
                stable = true;
                break;
            }
        }
        stable.then_some(ranges)
    }

    /// The range of `value` at its definition.
    pub fn range(&self, f: &Function, value: Value) -> Range {
        self.base[value.index()].unwrap_or_else(|| Range::full(f.value_type(value)))
    }

    /// One walk over the dominator tree, children in reverse postorder (every
    /// forward predecessor before its successor). Recomputes every range;
    /// `visit` sees each instruction with refined operand ranges. True when a
    /// range changed.
    pub fn walk(&mut self, f: &Function, cfg: &Cfg, defs: &[Option<Inst>], widen: bool,
                visit: &mut dyn FnMut(Inst, &dyn Fn(Value) -> Range)) -> bool {
        let mut facts = RangeFacts::default();
        let mut changed = false;
        enum Step { Enter(Block), Exit(usize) }
        let mut stack = crate::scratch_vec![Step::Enter(entry(f))];
        while let Some(step) = stack.pop() {
            let block = match step {
                Step::Exit(mark) => { facts.rollback(mark); continue; }
                Step::Enter(block) => block,
            };
            let mark = facts.mark();
            stack.push(Step::Exit(mark));
            for &child in cfg.dom_children[block.index()].iter().rev() {
                stack.push(Step::Enter(child));
            }
            // A branch condition is known in a successor it alone leads to.
            if let [pred] = cfg.preds[block.index()].as_slice() {
                let last = terminator(f, *pred);
                if let InstData::Brif { condition, then, otherwise } = &f.insts[last.index()].data
                    && then.block != otherwise.block
                {
                    self.assume(f, defs, &mut facts, *condition, then.block == block, 0);
                }
            }
            if block != entry(f) {
                for &param in &f.blocks[block.index()].params {
                    let ty = f.value_type(param);
                    if ty.is_float() { continue; }
                    let new = self.incoming[param.index()].iter().flatten().copied().reduce(Range::union);
                    let Some(mut new) = new else { continue };
                    if widen && let Some(old) = self.base[param.index()] {
                        new = old.widen(ty, new.union(old));
                    }
                    if self.base[param.index()] != Some(new) {
                        self.base[param.index()] = Some(new);
                        changed = true;
                    }
                }
            }
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                {
                    let get = |value: Value| self.refined(f, &facts, value);
                    visit(inst, &get);
                }
                if node.data.is_terminator() {
                    // What each edge passes, with the edge's own condition.
                    let edges = node.data.edges();
                    let same_target = edges.len() == 2 && edges[0].block == edges[1].block;
                    for (slot, edge) in edges.iter().enumerate() {
                        let edge_mark = facts.mark();
                        if let InstData::Brif { condition, .. } = &node.data && !same_target {
                            self.assume(f, defs, &mut facts, *condition, slot == 0, 0);
                        }
                        let params = &f.blocks[edge.block.index()].params;
                        let position = self.pred_position[&(block, edge.block)];
                        let pred_count = cfg.preds[edge.block.index()].len();
                        for (&param, &arg) in params.iter().zip(&edge.args) {
                            if f.value_type(arg).is_float() { continue; }
                            let range = self.refined(f, &facts, arg);
                            let incoming = &mut self.incoming[param.index()];
                            if incoming.len() < pred_count { incoming.resize(pred_count, None); }
                            let entry = &mut incoming[position];
                            *entry = match *entry {
                                // Two edges into one block: their union.
                                Some(existing) if slot == 1 && same_target => Some(existing.union(range)),
                                _ => Some(range),
                            };
                        }
                        facts.rollback(edge_mark);
                    }
                    continue;
                }
                let [result] = node.results.as_slice() else { continue };
                let ty = f.value_type(*result);
                if ty.is_float() { continue; }
                let get = |value: Value| self.refined(f, &facts, value);
                let range = inst_range(f, &node.data, ty, &get);
                if self.base[result.index()] != Some(range) {
                    self.base[result.index()] = Some(range);
                    changed = true;
                }
            }
        }
        changed
    }

    fn refined(&self, f: &Function, facts: &RangeFacts, value: Value) -> Range {
        facts.refined.get(&value).copied().unwrap_or_else(|| self.range(f, value))
    }

    fn refine(&self, f: &Function, facts: &mut RangeFacts, value: Value, range: Option<Range>) {
        if let Some(range) = range
            && let Some(narrowed) = self.refined(f, facts, value).intersect(f.value_type(value), range)
        {
            facts.refine(value, narrowed);
        }
    }

    /// Record `value != 0 == truth`, following comparisons and boolean
    /// combinations to the values they constrain.
    fn assume(&self, f: &Function, defs: &[Option<Inst>], facts: &mut RangeFacts, value: Value, truth: bool, depth: u32) {
        let ty = f.value_type(value);
        if ty.is_float() { return; }
        let own = self.refined(f, facts, value).narrow(ty, IntCC::NotEqual, 0, truth);
        self.refine(f, facts, value, own);
        if depth > 6 { return; }
        let Some(inst) = defs.get(value.index()).copied().flatten() else { return };
        match &f.insts[inst.index()].data {
            InstData::IcmpImm { cc, lhs, imm } => {
                let lty = f.value_type(*lhs);
                let narrowed = self.refined(f, facts, *lhs).narrow(lty, *cc, *imm, truth);
                self.refine(f, facts, *lhs, narrowed);
                match (cc, imm) {
                    (IntCC::NotEqual, 0) => self.assume(f, defs, facts, *lhs, truth, depth + 1),
                    (IntCC::Equal, 0) => self.assume(f, defs, facts, *lhs, !truth, depth + 1),
                    _ => {}
                }
            }
            InstData::Icmp { cc, lhs, rhs } => {
                let lty = f.value_type(*lhs);
                let cc = if truth { *cc } else { negate(*cc) };
                let (left, right) = (self.refined(f, facts, *lhs), self.refined(f, facts, *rhs));
                self.refine(f, facts, *lhs, left.narrow_against(lty, cc, &right));
                self.refine(f, facts, *rhs, right.narrow_against(lty, swap(cc), &left));
            }
            // x & y != 0 needs both non-zero; x | y == 0 needs both zero.
            InstData::IntBin { op: IntBinOp::Band, lhs, rhs } if truth => {
                self.assume(f, defs, facts, *lhs, true, depth + 1);
                self.assume(f, defs, facts, *rhs, true, depth + 1);
            }
            InstData::IntBin { op: IntBinOp::Bor, lhs, rhs } if !truth => {
                self.assume(f, defs, facts, *lhs, false, depth + 1);
                self.assume(f, defs, facts, *rhs, false, depth + 1);
            }
            InstData::IntBinImm { op: IntBinOp::Bxor, lhs, imm: 1 } if is_boolean(f, defs, *lhs) => {
                self.assume(f, defs, facts, *lhs, !truth, depth + 1);
            }
            InstData::Conv { op: ConvOp::Uextend | ConvOp::Sextend, arg, .. } => {
                self.assume(f, defs, facts, *arg, truth, depth + 1);
            }
            _ => {}
        }
    }
}

// ============================================================================
// Known bits
// ============================================================================

/// Bits of an integer known to be zero or one (within its type).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct KnownBits {
    pub zero: u64,
    pub one: u64,
}

impl KnownBits {
    pub fn constant(ty: Type, imm: i64) -> Self {
        let value = imm as u64 & mask(ty);
        Self { zero: !value & mask(ty), one: value }
    }

    /// The value when every bit is known.
    pub fn value(&self, ty: Type) -> Option<i64> {
        (self.zero | self.one == mask(ty)).then(|| normalize(ty, self.one as i64))
    }

    pub fn meet(self, other: Self) -> Self { Self { zero: self.zero & other.zero, one: self.one & other.one } }

    /// The range these bits allow.
    pub fn range(&self, ty: Type) -> Range { Range::unsigned(ty, self.one, !self.zero & mask(ty)) }

    /// Bits that may be one.
    pub fn maybe_one(&self, ty: Type) -> u64 { !self.zero & mask(ty) }

    fn trailing_zeros(&self) -> u32 { self.zero.trailing_ones() }
}

/// `a + b + carry` (LLVM's `KnownBits::computeForAddCarry`).
fn add_known(ty: Type, a: KnownBits, b: KnownBits, carry_zero: bool, carry_one: bool) -> KnownBits {
    let m = mask(ty);
    let possible_zero = (!a.zero & m).wrapping_add(!b.zero & m).wrapping_add(u64::from(!carry_zero)) & m;
    let possible_one = a.one.wrapping_add(b.one).wrapping_add(u64::from(carry_one)) & m;
    let carry_known_zero = !(possible_zero ^ a.zero ^ b.zero) & m;
    let carry_known_one = (possible_one ^ a.one ^ b.one) & m;
    let known = (a.zero | a.one) & (b.zero | b.one) & (carry_known_zero | carry_known_one);
    KnownBits { zero: !possible_zero & known & m, one: possible_one & known }
}

fn int_op_known(op: IntBinOp, ty: Type, a: KnownBits, b: KnownBits, b_const: Option<i64>) -> KnownBits {
    let m = mask(ty);
    let shift = b_const.map(|k| (k as u64 & u64::from(ty.bits() - 1)) as u32);
    match op {
        IntBinOp::Band => KnownBits { zero: a.zero | b.zero, one: a.one & b.one },
        IntBinOp::Bor => KnownBits { zero: a.zero & b.zero, one: a.one | b.one },
        IntBinOp::Bxor => KnownBits { zero: (a.zero & b.zero) | (a.one & b.one), one: (a.zero & b.one) | (a.one & b.zero) },
        IntBinOp::Iadd => add_known(ty, a, b, true, false),
        // a - b = a + !b + 1
        IntBinOp::Isub => add_known(ty, a, KnownBits { zero: b.one, one: b.zero }, false, true),
        IntBinOp::Imul => {
            let low = (a.trailing_zeros() + b.trailing_zeros()).min(ty.bits());
            let mut known = KnownBits { zero: if low >= 64 { u64::MAX } else { (1u64 << low) - 1 } & m, one: 0 };
            let width = |k: &KnownBits| 64 - k.maybe_one(ty).leading_zeros();
            let bits = width(&a) + width(&b);
            if bits < ty.bits() { known.zero |= !((1u64 << bits) - 1) & m; }
            known
        }
        IntBinOp::Ishl => match shift {
            Some(k) => KnownBits { zero: ((a.zero << k) | ((1u64 << k) - 1)) & m, one: (a.one << k) & m },
            None => KnownBits::default(),
        },
        IntBinOp::Ushr => match shift {
            Some(k) => KnownBits { zero: ((a.zero >> k) | !(m >> k)) & m, one: a.one >> k },
            None => KnownBits::default(),
        },
        IntBinOp::Sshr => match shift {
            Some(k) => {
                let sign = 1u64 << (ty.bits() - 1);
                let high = !(m >> k) & m;
                KnownBits {
                    zero: (a.zero >> k) | if a.zero & sign != 0 { high } else { 0 },
                    one: (a.one >> k) | if a.one & sign != 0 { high } else { 0 },
                }
            }
            None => KnownBits::default(),
        },
    }
}

fn inst_known(f: &Function, data: &InstData, ty: Type, get: &dyn Fn(Value) -> KnownBits) -> KnownBits {
    match data {
        InstData::Iconst { imm, .. } => KnownBits::constant(ty, *imm),
        InstData::IntBin { op, lhs, rhs } => int_op_known(*op, ty, get(*lhs), get(*rhs), get(*rhs).value(ty)),
        InstData::IntBinImm { op, lhs, imm } => int_op_known(*op, ty, get(*lhs), KnownBits::constant(ty, *imm), Some(*imm)),
        InstData::Ineg { arg } => int_op_known(IntBinOp::Isub, ty, KnownBits::constant(ty, 0), get(*arg), None),
        InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::Fcmp { .. } => KnownBits { zero: 0xFE, one: 0 },
        InstData::Select { if_true, if_false, .. } => get(*if_true).meet(get(*if_false)),
        InstData::Conv { op, ty: to, arg } => {
            let from = f.value_type(*arg);
            if from.is_float() { return KnownBits::default(); }
            let known = get(*arg);
            let high = mask(*to) & !mask(from);
            match op {
                ConvOp::Uextend => KnownBits { zero: known.zero | high, one: known.one },
                ConvOp::Sextend => {
                    let sign = 1u64 << (from.bits() - 1);
                    KnownBits {
                        zero: known.zero | if known.zero & sign != 0 { high } else { 0 },
                        one: known.one | if known.one & sign != 0 { high } else { 0 },
                    }
                }
                ConvOp::Ireduce => KnownBits { zero: known.zero & mask(*to), one: known.one & mask(*to) },
                _ => KnownBits::default(),
            }
        }
        _ => KnownBits::default(),
    }
}

/// Known bits of every integer value: one pass in reverse postorder, block
/// parameters met over their incoming arguments, repeated until stable (an
/// unstable function gets nothing known).
pub fn known_bits(f: &Function, cfg: &Cfg) -> Vec<KnownBits> {
    let count = f.value_types.len();
    // `None`: not yet seen (optimistic for loop parameters).
    let mut known: Vec<Option<KnownBits>> = crate::scratch_vec![None; count];
    for &param in &f.blocks[entry(f).index()].params { known[param.index()] = Some(KnownBits::default()); }
    let mut stable = false;
    for _ in 0..8 {
        let mut changed = false;
        for &block in &cfg.rpo {
            if block != entry(f) {
                for (index, &param) in f.blocks[block.index()].params.iter().enumerate() {
                    if f.value_type(param).is_float() { continue; }
                    let mut met: Option<KnownBits> = None;
                    for &pred in &cfg.preds[block.index()] {
                        let last = terminator(f, pred);
                        for edge in f.insts[last.index()].data.edges() {
                            if edge.block != block { continue; }
                            if let Some(arg) = known[edge.args[index].index()] {
                                met = Some(met.map_or(arg, |m| m.meet(arg)));
                            }
                        }
                    }
                    if met.is_some() && known[param.index()] != met {
                        known[param.index()] = met;
                        changed = true;
                    }
                }
            }
            for &inst in &f.blocks[block.index()].insts {
                let node = &f.insts[inst.index()];
                let [result] = node.results.as_slice() else { continue };
                let ty = f.value_type(*result);
                if ty.is_float() { continue; }
                let get = |value: Value| known[value.index()].unwrap_or_default();
                let new = Some(inst_known(f, &node.data, ty, &get));
                if known[result.index()] != new {
                    known[result.index()] = new;
                    changed = true;
                }
            }
        }
        if !changed { stable = true; break; }
    }
    if !stable { return crate::scratch_vec![KnownBits::default(); count]; }
    known.into_iter().map(Option::unwrap_or_default).collect()
}

/// Demanded bits: the bits of every integer value some use can observe.
/// Bitwise operations, shifts, extensions and the low bits of additions and
/// multiplications pass on only what their own result's users demand; every
/// other use demands every bit.
pub fn demanded_bits(f: &Function, cfg: &Cfg, defs: &[Option<Inst>], known: &[KnownBits]) -> Vec<u64> {
    let count = f.value_types.len();
    let mut demanded = crate::scratch_vec![0u64; count];
    let mut work: Vec<Value> = Vec::new();
    let mut param_of: HashMap<Value, (Block, usize)> = HashMap::default();
    for &block in &cfg.rpo {
        if block == entry(f) { continue; }
        for (index, &param) in f.blocks[block.index()].params.iter().enumerate() {
            param_of.insert(param, (block, index));
        }
    }
    let demand = |demanded: &mut Vec<u64>, work: &mut Vec<Value>, value: Value, bits: u64| {
        let bits = bits & mask(f.value_type(value));
        if demanded[value.index()] | bits != demanded[value.index()] {
            demanded[value.index()] |= bits;
            work.push(value);
        }
    };
    let full = |value: Value| mask(f.value_type(value));
    // Uses that demand every bit.
    for &block in &cfg.rpo {
        for &inst in &f.blocks[block.index()].insts {
            let data = &f.insts[inst.index()].data;
            match data {
                InstData::IntBin { .. } | InstData::IntBinImm { .. } | InstData::Ineg { .. } | InstData::Jump { .. } => {}
                InstData::Conv { op: ConvOp::Uextend | ConvOp::Sextend | ConvOp::Ireduce, .. } => {}
                InstData::Select { condition, .. } => demand(&mut demanded, &mut work, *condition, full(*condition)),
                InstData::Brif { condition, .. } => demand(&mut demanded, &mut work, *condition, full(*condition)),
                other => {
                    for arg in other.args() {
                        if f.value_type(arg).is_int() { demand(&mut demanded, &mut work, arg, full(arg)); }
                    }
                }
            }
        }
    }
    let low = |bits: u64| smear(bits);
    while let Some(value) = work.pop() {
        let bits = demanded[value.index()];
        if let Some(inst) = defs[value.index()] {
            let ty = f.value_type(value);
            match &f.insts[inst.index()].data {
                InstData::IntBin { op, lhs, rhs } => {
                    let shift = known[rhs.index()].value(ty).map(|k| (k as u64 & u64::from(ty.bits() - 1)) as u32);
                    let (dl, dr) = binary_demand(*op, ty, bits, known[lhs.index()], known[rhs.index()], shift, &low);
                    demand(&mut demanded, &mut work, *lhs, dl);
                    demand(&mut demanded, &mut work, *rhs, dr);
                }
                InstData::IntBinImm { op, lhs, imm } => {
                    let shift = Some((*imm as u64 & u64::from(ty.bits() - 1)) as u32);
                    let (dl, _) = binary_demand(*op, ty, bits, known[lhs.index()], KnownBits::constant(ty, *imm), shift, &low);
                    demand(&mut demanded, &mut work, *lhs, dl);
                }
                InstData::Ineg { arg } => demand(&mut demanded, &mut work, *arg, low(bits)),
                InstData::Select { if_true, if_false, .. } => {
                    demand(&mut demanded, &mut work, *if_true, bits);
                    demand(&mut demanded, &mut work, *if_false, bits);
                }
                InstData::Conv { op, arg, .. } => {
                    let from = f.value_type(*arg);
                    let narrow = mask(from);
                    let sign = 1u64 << (from.bits() - 1);
                    let wanted = match op {
                        ConvOp::Uextend | ConvOp::Ireduce => bits & narrow,
                        ConvOp::Sextend => (bits & narrow) | if bits & !narrow != 0 { sign } else { 0 },
                        _ => full(*arg),
                    };
                    demand(&mut demanded, &mut work, *arg, wanted);
                }
                _ => {}
            }
        } else if let Some(&(block, index)) = param_of.get(&value) {
            for &pred in &cfg.preds[block.index()] {
                let last = terminator(f, pred);
                for edge in f.insts[last.index()].data.edges() {
                    if edge.block == block {
                        demand(&mut demanded, &mut work, edge.args[index], bits);
                    }
                }
            }
        }
    }
    demanded
}

/// Demanded bits of the operands of `lhs op rhs` whose result has `bits`
/// demanded.
fn binary_demand(op: IntBinOp, ty: Type, bits: u64, lhs: KnownBits, rhs: KnownBits, shift: Option<u32>,
                 low: &dyn Fn(u64) -> u64) -> (u64, u64) {
    let m = mask(ty);
    match op {
        // A bit known zero (and) or one (or) on one side decides the result.
        IntBinOp::Band => (bits & !rhs.zero, bits & !lhs.zero),
        IntBinOp::Bor => (bits & !rhs.one, bits & !lhs.one),
        IntBinOp::Bxor => (bits, bits),
        // Carries only move upwards.
        IntBinOp::Iadd | IntBinOp::Isub | IntBinOp::Imul => (low(bits), low(bits)),
        IntBinOp::Ishl => match shift { Some(k) => ((bits >> k) & m, m), None => (m, m) },
        IntBinOp::Ushr => match shift { Some(k) => ((bits << k) & m, m), None => (m, m) },
        IntBinOp::Sshr => match shift {
            Some(k) => {
                let sign = 1u64 << (ty.bits() - 1);
                let top = !(m >> k) & m;
                (((bits << k) & m) | if bits & top != 0 { sign } else { 0 }, m)
            }
            None => (m, m),
        },
    }
}
