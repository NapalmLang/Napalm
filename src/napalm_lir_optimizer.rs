//! LIR pass infrastructure: CFG and dominator analyses, use counts, value
//! rewriting, instruction insertion, compaction and verified pass scheduling.
//! The passes themselves live in `napalm_lir_optimizing.rs`.

use super::{Block, BlockData, Function, Inst, InstData, InstNode, Type, Value};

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

/// A pipeline: `once` passes run first, then `rounds` repeats `repeat` until
/// nothing changes.
pub struct Optimize<'a> {
    pub once: &'a [&'a dyn LirOptimization],
    pub repeat: &'a [&'a dyn LirOptimization],
    pub finish: &'a [&'a dyn LirOptimization],
    pub max_rounds: usize,
    pub verify_each: bool,
}

impl Optimize<'_> {
    pub fn run(&self, f: &mut Function) -> Result<(), String> {
        f.verify()?;
        // Passes only see reachable blocks; drop the others up front.
        compact(f);
        let mut analyses = Analyses::default();
        let profile = std::env::var_os("NAPALM_JIT_PASS_EVENTS").is_some();
        let mut run_pass = |pass: &dyn LirOptimization, f: &mut Function, analyses: &mut Analyses| -> Result<bool, String> {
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
            if (self.verify_each || verify_env()) && changed {
                f.verify().map_err(|error| format!("LIR invalid after {}: {error}", pass.name()))?;
                verify_dominance(f).map_err(|error| format!("LIR SSA broken after {}: {error}", pass.name()))?;
            }
            Ok(changed)
        };
        for pass in self.once {
            run_pass(*pass, f, &mut analyses)?;
        }
        for _ in 0..self.max_rounds {
            let mut changed = false;
            for pass in self.repeat {
                changed |= run_pass(*pass, f, &mut analyses)?;
            }
            if !changed { break; }
        }
        for pass in self.finish {
            run_pass(*pass, f, &mut analyses)?;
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
}

impl Analyses {
    pub fn cfg(&mut self, f: &Function) -> &Cfg {
        self.cfg.get_or_insert_with(|| Cfg::new(f))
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
    pub dom_children: Vec<Vec<Block>>,
}

impl Cfg {
    pub fn new(f: &Function) -> Self {
        let count = f.blocks.len();
        let succs: Vec<Vec<Block>> = (0..count).map(|index| successors(f, Block(index as u32))).collect();
        let entry = entry(f);
        // Iterative DFS postorder.
        let mut visited = vec![false; count];
        let mut postorder = Vec::with_capacity(count);
        let mut stack = vec![(entry, 0usize)];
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
        let mut rpo_index = vec![u32::MAX; count];
        for (position, block) in rpo.iter().enumerate() {
            rpo_index[block.index()] = position as u32;
        }
        let mut preds = vec![Vec::new(); count];
        for &block in &rpo {
            for &successor in &succs[block.index()] {
                if !preds[successor.index()].contains(&block) {
                    preds[successor.index()].push(block);
                }
            }
        }
        // Cooper, Harvey and Kennedy: "A Simple, Fast Dominance Algorithm".
        let mut idom: Vec<Option<Block>> = vec![None; count];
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
        let mut dom_children = vec![Vec::new(); count];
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

    /// Dominance frontier of every reachable block.
    pub fn frontiers(&self) -> Vec<Vec<Block>> {
        let mut frontiers = vec![Vec::new(); self.preds.len()];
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

/// Uses of every value in reachable blocks (edge arguments included).
pub fn use_counts(f: &Function, cfg: &Cfg) -> Vec<u32> {
    let mut counts = vec![0u32; f.value_types.len()];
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
pub fn new_inst(f: &mut Function, block: Block, data: InstData, result_types: &[Type]) -> (Inst, Vec<Value>) {
    let results: Vec<Value> = result_types.iter().map(|&ty| f.new_value(ty)).collect();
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

/// The terminator instruction of `block`.
pub fn terminator(f: &Function, block: Block) -> Inst {
    *f.blocks[block.index()].insts.last().expect("LIR block without terminator")
}

/// Remove the blocks unreachable from the entry and renumber the rest
/// (in reverse postorder, the entry first).
pub fn compact(f: &mut Function) {
    let cfg = Cfg::new(f);
    if cfg.rpo.len() == f.blocks.len() && cfg.rpo.iter().enumerate().all(|(i, b)| b.index() == i) {
        return;
    }
    let mut remap = vec![None; f.blocks.len()];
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
    f.blocks = blocks;
    f.entry = Some(Block(0));
}

/// SSA dominance: every operand of a reachable instruction is defined by an
/// instruction or block parameter that dominates the use (earlier in the same
/// block, or in a dominating block). Edge arguments are uses in the branching
/// block. Variables (`UseVar`/`DefVar`) are not SSA values and are skipped.
pub fn verify_dominance(f: &Function) -> Result<(), String> {
    let cfg = Cfg::new(f);
    // Definition site: (block, position in block; params at usize::MAX-free 0).
    let mut site: Vec<Option<(Block, usize)>> = vec![None; f.value_types.len()];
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

/// Instructions without side effects whose result may be dropped when unused.
pub fn removable(f: &Function, data: &InstData) -> bool {
    match data {
        InstData::Iconst { .. } | InstData::F64const { .. } | InstData::IntBin { .. } | InstData::IntBinImm { .. }
        | InstData::Ineg { .. } | InstData::Icmp { .. } | InstData::IcmpImm { .. } | InstData::FloatBin { .. }
        | InstData::FloatUn { .. } | InstData::Fcmp { .. } | InstData::Select { .. } | InstData::Conv { .. }
        | InstData::StackAddr { .. } | InstData::UseVar { .. } => true,
        // A trusted load never traps; an untrusted one may (keep it).
        InstData::Load { flags, .. } => flags.trusted,
        InstData::Call { func, .. } => f.ext_funcs[func.index()].pure,
        _ => false,
    }
}
