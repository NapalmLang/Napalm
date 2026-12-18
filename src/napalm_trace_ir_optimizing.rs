//! Trace optimization passes. The default list is shared by root and side traces.
//!
//! A trace has one linear body, side exits, and (for loops) a backedge. PRE
//! therefore performs phi translation across that backedge; it does not invent
//! an arbitrary branch CFG or move effects across runtime synchronization.

use crate::napalm_arena::ScratchVec as Vec;
use crate::napalm_ir::{CmpKind, F64BinOp, IntBinOp, IntUnaryOp};
use crate::napalm_trace_ir::*;
use crate::napalm_trace_ir_optimizer::{
    Optimize as TraceOptimize, TraceOptimization, alias_value, append_preheader,
    canonicalize_references,
};

// Keep the historical `Optimize` name visible to optimization submodules that
// import `super::*`, while the public pipeline signatures use an unambiguous
// Trace-specific name.
pub(crate) type Optimize = TraceOptimize;
use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet};

mod advanced;
mod allocation_sinking;
pub use allocation_sinking::AllocationSinking;
pub use advanced::*;
mod boolean_optimizations;
pub use boolean_optimizations::*;
mod memory_optimizations;
pub use memory_optimizations::*;
mod snapshot_optimizations;
pub use snapshot_optimizations::*;
mod peephole;
pub use peephole::*;

// Conventional optimization names used by the higher-level optimizer API.
// Trace IR is linear-with-guards, so "branch folding" is predicate/guard folding.
pub use PredicateSimplification as BranchFold;
pub use SparseConditionalConstantPropagation as ConstantFolding;

pub fn optimization_passes() -> TraceOptimize {
    passes(true)
}

pub fn conservative_optimization_passes() -> TraceOptimize {
    passes(false)
}

fn passes(promote_loop_representations: bool) -> TraceOptimize {
    TraceOptimize::new()
        // Establish compact representations and remove recorder-level boxing noise.
        .with_pass(TraceCanonicalization {
            promote_loop_representations,
            promote_integer_induction: false,
        })
        .with_pass(SparseConditionalConstantPropagation)
        .with_pass(ConversionSimplification)
        // Remove non-escaping trace allocations before the loop and memory
        // passes, which then see their fields as plain SSA values.
        // Module variables first become loop phis, so allocation sinking sees
        // an object carried in one (`acc = acc.add(v)` at top level) like a
        // register's; exits materialize it into the slot. The last
        // canonicalization unboxes the new numeric phis.
        .with_pass(AbsoluteSlotPromotion)
        .with_pass(AllocationSinking)
        // Integer IV speculation needs the folded + 1.0 step, so it runs after
        // constant propagation and before the induction/range passes.
        .with_pass(TraceCanonicalization {
            promote_loop_representations: false,
            promote_integer_induction: promote_loop_representations,
        })
        .with_pass(PredicateSimplification)
        .with_pass(BooleanMaterializationElimination)
        .with_pass(CommutativeCanonicalization)
        .with_pass(IntegerCanonicalization)
        .with_pass(AlgebraicSimplification)
        // Propagate successful-path facts before global value numbering.
        .with_pass(InductionVariableSimplification)
        .with_pass(ClassTypePropagation)
        .with_pass(HeapFactPropagation)
        .with_pass(GuardCoalescing)
        .with_pass(RedundantGuardElimination)
        .with_pass(ArchitecturalLoadForwarding)
        .with_pass(DeadStoreElimination)
        .with_pass(DominatorTreeGVN)
        // Loop transforms expose additional canonical expressions and memory PRE.
        .with_pass(LoopInvariantCodeMotion)
        .with_pass(PartialRedundancyElimination)
        .with_pass(StrengthReduction)
        .with_pass(IntegerCanonicalization)
        .with_pass(RangeAnalysis)
        .with_pass(RedundantLoadElimination)
        .with_pass(DeadStoreElimination)
        .with_pass(RedundantLoadElimination)
        .with_pass(LoopInvariantGuardHoisting)
        .with_pass(LoopUnswitching)
        .with_pass(LoopInvariantCodeMotion)
        // Reads whose operands only became invariant through guard hoisting
        // (e.g. `s[i - 1]` inside a loop over j) can now leave the loop too.
        .with_pass(LoopInvariantLoadHoisting)
        // Late fixed-point cleanup after the structural loop transforms.
        .with_pass(ConversionSimplification)
        .with_pass(TraceCanonicalization {
            promote_loop_representations: false,
            promote_integer_induction: false,
        })
        .with_pass(PredicateSimplification)
        .with_pass(BooleanMaterializationElimination)
        .with_pass(CommutativeCanonicalization)
        .with_pass(IntegerCanonicalization)
        .with_pass(AlgebraicSimplification)
        .with_pass(HeapFactPropagation)
        .with_pass(GuardCoalescing)
        .with_pass(RedundantGuardElimination)
        .with_pass(GlobalValueNumbering)
        // Late memory round: GVN has just merged index computations that only
        // became equal once RangeAnalysis dropped their overflow checks (e.g.
        // two `j - 1`), so repeated reads now share one key, and loop-carried
        // reuse (`cur[j - 1]` = last iteration's `cur[j]`) is visible.
        .with_pass(RedundantLoadElimination)
        .with_pass(LoopCarriedGuardElimination)
        // Unbox the loop-carried memory phis it introduced (same rules as the
        // first canonicalization; nothing else is new to it).
        .with_pass(TraceCanonicalization {
            promote_loop_representations,
            promote_integer_induction: false,
        })
        .with_pass(RedundantGuardElimination)
        .with_pass(GlobalValueNumbering)
        .with_pass(SparseConditionalConstantPropagation)
        .with_pass(SnapshotConstantPropagation)
        .with_pass(DeadCodeElimination)
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
struct Expression {
    kind: TraceInst,
    ty: TraceType,
    rep: TraceRep,
}

fn expression(trace: &Trace, node: usize) -> Option<Expression> {
    let node = &trace.nodes[node];
    if !node.kind.is_speculatable() {
        return None;
    }
    let [result] = node.results.as_slice() else {
        return None;
    };
    let value = trace.value(*result)?;
    // Raw addresses cannot survive a synchronization boundary. These passes
    // intentionally optimize scalar/tagged expressions only.
    if matches!(value.rep, TraceRep::RawPtr | TraceRep::HeapHandle) {
        return None;
    }
    let mut kind = node.kind.clone();
    let mut scalar = true;
    kind.visit_operands(|v| {
        *v = trace.canonical_value(*v);
        scalar &= trace
            .value(*v)
            .is_some_and(|v| !matches!(v.rep, TraceRep::RawPtr | TraceRep::HeapHandle));
    });
    scalar.then_some(Expression {
        kind,
        ty: value.ty,
        rep: value.rep,
    })
}

fn preheader_values(trace: &Trace) -> HashSet<TraceValueId> {
    let mut available: HashSet<_> = trace
        .values
        .iter()
        .filter(|v| {
            matches!(
                v.origin,
                TraceValueOrigin::EntrySlot { .. }
                    | TraceValueOrigin::Constant(_)
                    | TraceValueOrigin::GuardedEntry { .. }
            )
        })
        .map(|v| v.id)
        .collect();
    for &id in &trace.preheader {
        if !matches!(trace.nodes[id].kind, TraceInst::Nop) {
            available.extend(trace.nodes[id].results.iter().copied());
        }
    }
    available
}

/// Snapshot membership test for `trace.preheader`. Node ids are dense arena
/// indices, so a byte mask replaces the hashed set the passes used to build:
/// one zeroed allocation and a single load per query. Like a collected set it
/// is a snapshot: nodes appended afterwards (including new preheader nodes)
/// read as absent.
pub(crate) struct PreheaderMask {
    bits: Vec<bool>,
    empty: bool,
}

impl PreheaderMask {
    pub(crate) fn new(trace: &Trace) -> Self {
        let mut bits = crate::scratch_vec![false; trace.nodes.len()];
        for &id in &trace.preheader {
            if let Some(bit) = bits.get_mut(id) {
                *bit = true;
            }
        }
        Self { bits, empty: trace.preheader.is_empty() }
    }

    #[inline]
    pub(crate) fn contains(&self, id: &usize) -> bool {
        self.bits.get(*id).copied().unwrap_or(false)
    }

    #[inline]
    pub(crate) fn is_empty(&self) -> bool {
        self.empty
    }
}

fn native_loop(trace: &Trace) -> bool {
    matches!(trace.anchor.kind, TraceKind::Loop)
        && matches!(trace.terminator, TraceTerminator::LoopBack)
        && !trace
            .nodes
            .iter()
            // A computed commit rewrites hidden instance slots that no store
            // describes: loop-carried heap reasoning must not see past it.
            .any(|n| matches!(n.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }
                | TraceInst::ReactiveComputedCommit { .. }))
}

/// Value numbering across the complete linear trace, including its preheader.
/// Constants are interned by their exact bits; float operands remain ordered.
/// Runtime calls clear expression availability; loads and guards are excluded.
#[derive(Default)]
pub struct GlobalValueNumbering;

/// The trace dominator tree is a chain (preheader then each successful guard),
/// with side exits as leaves. Walking execution order is its preorder traversal.
pub use GlobalValueNumbering as DominatorTreeGVN;
pub use GlobalValueNumbering as CommonSubexpressionElimination;

impl TraceOptimization for GlobalValueNumbering {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        let mut changed = false;
        let mut constants = HashMap::default();
        for index in 0..trace.values.len() {
            let value = &trace.values[index];
            let TraceValueOrigin::Constant(constant) = value.origin else {
                continue;
            };
            let key = (constant, value.ty, value.rep);
            if let Some(&existing) = constants.get(&key) {
                let id = value.id;
                alias_value(trace, id, existing);
                changed = true;
            } else {
                constants.insert(key, value.id);
            }
        }
        let preheader = PreheaderMask::new(trace);
        let order: Vec<_> = trace
            .preheader
            .iter()
            .copied()
            .chain((0..trace.nodes.len()).filter(|id| !preheader.contains(id)))
            .collect();
        let mut values = HashMap::<Expression, TraceValueId>::default();
        for id in order {
            if matches!(trace.nodes[id].kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }) {
                values.clear();
                continue;
            }
            let Some(key) = expression(trace, id) else {
                continue;
            };
            let result = trace.nodes[id].results[0];
            if let Some(&existing) = values.get(&key) {
                alias_value(trace, result, existing);
                trace.nodes[id].kind = TraceInst::Nop;
                trace.stats.gvn_eliminated += 1;
                changed = true;
            } else {
                values.insert(key, result);
            }
        }
        changed
    }
}

/// Hoist total, effect-free scalar computations with invariant operands.
/// Guards, checked arithmetic, memory operations and runtime loops stay put.
#[derive(Default)]
pub struct LoopInvariantCodeMotion;
pub use LoopInvariantCodeMotion as LICM;

impl TraceOptimization for LoopInvariantCodeMotion {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        if !native_loop(trace) {
            return false;
        }
        let mut available = preheader_values(trace);
        let preheader = PreheaderMask::new(trace);
        let mut changed = false;
        for id in 0..trace.nodes.len() {
            if preheader.contains(&id) {
                continue;
            }
            let Some(mut key) = expression(trace, id) else {
                continue;
            };
            let mut invariant = true;
            key.kind
                .visit_operands(|v| invariant &= available.contains(v));
            if invariant {
                trace.preheader.push(id);
                available.insert(trace.nodes[id].results[0]);
                trace.stats.licm_hoisted += 1;
                changed = true;
            }
        }
        changed
    }
}

/// Loop-edge PRE: for e(phi), reuse an existing e(backedge) on later iterations
/// and compute only the missing e(initial) on the entry edge. A synthetic phi
/// joins the two. No work is added to the loop body or to a side-exit path.
#[derive(Default)]
pub struct PartialRedundancyElimination;

impl TraceOptimization for PartialRedundancyElimination {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        if !native_loop(trace) {
            return false;
        }
        let mut changed = false;
        let preheader = PreheaderMask::new(trace);
        let body: Vec<_> = (0..trace.nodes.len())
            .filter(|id| !preheader.contains(id))
            .collect();
        // `preheader_values` scans every value. It depends only on the trace,
        // which changes solely at the end of a successful elimination below,
        // so recompute it lazily after a change instead of once per body node.
        let mut available_cache = None;
        // Bounded to the original nodes. Newly introduced phis may enable a
        // later pipeline pass, but cannot grow this pass's candidate set.
        for &id in &body {
            let Some(key) = expression(trace, id) else {
                continue;
            };
            let available = &*available_cache.get_or_insert_with(|| preheader_values(trace));
            let mut initial = key.clone();
            let mut backedge = key.clone();
            let mut has_phi = false;
            let mut valid = true;
            let mut guarded_inputs = Vec::new();
            initial.kind.visit_operands(|v| {
                if let Some(phi) = trace.loop_phis.iter().find(|phi| phi.value == *v) {
                    has_phi = true;
                    let source = trace.canonical_value(phi.initial);
                    valid &= available.contains(&source);
                    if let Some(exit) = phi.entry_exit {
                        // The existing entry guard already executes before the
                        // loop. Reuse its exit only when it needs no body state.
                        valid &= trace.exits.get(exit.0 as usize).is_some_and(|exit| {
                            exit.writes_nothing()
                        });
                        if !guarded_inputs
                            .iter()
                            .any(|p: &LoopPhi| p.value == phi.value)
                        {
                            guarded_inputs.push(phi.clone());
                        }
                    } else {
                        *v = source;
                    }
                } else {
                    valid &= available.contains(v);
                }
            });
            if !valid || !has_phi {
                continue;
            }
            backedge.kind.visit_operands(|v| {
                if let Some(phi) = trace.loop_phis.iter().find(|phi| phi.value == *v) {
                    if let Some(next) = phi.backedge {
                        *v = trace.canonical_value(next);
                    } else {
                        valid = false;
                    }
                }
            });
            if !valid {
                continue;
            }
            let Some(redundant) = body
                .iter()
                .copied()
                .find(|&other| other != id && expression(trace, other).as_ref() == Some(&backedge))
            else {
                continue;
            };
            let next = trace.nodes[redundant].results[0];
            let source = trace.nodes[id].source;
            available_cache = None;
            for phi in guarded_inputs {
                let exit = phi.entry_exit.unwrap();
                let value = TraceValueId(trace.values.len() as u32);
                trace.values.push(TraceValue {
                    id: value,
                    ty: trace.value(phi.value).unwrap().ty,
                    rep: phi.rep,
                    origin: TraceValueOrigin::GuardedEntry {
                        value: phi.initial,
                        exit,
                    },
                });
                initial.kind.replace_operand(phi.value, value);
            }
            let start = append_preheader(trace, initial.kind, key.ty, key.rep, source);
            let value = TraceValueId(trace.values.len() as u32);
            trace.values.push(TraceValue {
                id: value,
                ty: key.ty,
                rep: key.rep,
                origin: TraceValueOrigin::LoopTemporary,
            });
            trace.loop_phis.push(LoopPhi {
                value,
                initial: start,
                backedge: Some(next),
                rep: key.rep,
                entry_exit: None,
            });
            let result = trace.nodes[id].results[0];
            alias_value(trace, result, value);
            trace.nodes[id].kind = TraceInst::Nop;
            trace.stats.pre_eliminated += 1;
            changed = true;
        }
        changed
    }
}

/// Existing box/guard cancellation and loop representation specialization.
pub struct TraceCanonicalization {
    pub promote_loop_representations: bool,
    /// Integer induction-variable speculation (see promote_integer_induction).
    pub promote_integer_induction: bool,
}

impl TraceOptimization for TraceCanonicalization {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        let before = (
            trace.stats.eliminated_guards,
            trace.stats.eliminated_boxes,
            trace.stats.eliminated_copies,
            trace.stats.promoted_f64_loop_phis,
            trace.stats.promoted_i32_loop_phis,
            trace.stats.promoted_u32_loop_phis,
            trace.stats.peephole_simplified,
        );
        let has_runtime = trace
            .nodes
            .iter()
            .any(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }));
        self.cancel_box_guard_pairs(trace);
        if !has_runtime {
            self.hoist_invariant_numeric_guards(trace);
            if self.promote_loop_representations {
                self.promote_loop_representations(trace);
            }
            if self.promote_integer_induction {
                self.promote_integer_induction(trace);
            }
            self.cancel_box_guard_pairs(trace);
        }
        self.remove_trivial_copies(trace);
        self.remove_dead_box_nodes(trace);
        canonicalize_references(trace);
        before
            != (
                trace.stats.eliminated_guards,
                trace.stats.eliminated_boxes,
                trace.stats.eliminated_copies,
                trace.stats.promoted_f64_loop_phis,
                trace.stats.promoted_i32_loop_phis,
                trace.stats.promoted_u32_loop_phis,
                trace.stats.peephole_simplified,
            )
    }
}

impl TraceCanonicalization {
    fn producer(trace: &Trace, value: TraceValueId) -> Option<(usize, TraceInst)> {
        let value = trace.canonical_value(value);
        let node = match &trace.value(value)?.origin {
            TraceValueOrigin::InstResult { node } => *node,
            _ => return None,
        };
        Some((node, trace.nodes.get(node)?.kind.clone()))
    }

    fn cancel_box_guard_pairs(&self, trace: &mut Trace) {
        // Iterate to a small fixed point because eliminating one pair can expose
        // another around a loop backedge.
        for _ in 0..4 {
            let mut changed = false;
            for index in 0..trace.nodes.len() {
                let kind = trace.nodes[index].kind.clone();
                let Some(result) = trace.nodes[index].results.first().copied() else {
                    continue;
                };
                match kind {
                    TraceInst::GuardF64 { value, .. } => {
                        if let Some((_, producer)) = Self::producer(trace, value) {
                            match producer {
                                TraceInst::BoxF64 { value: raw } => {
                                    alias_value(trace, result, raw);
                                    trace.nodes[index].kind = TraceInst::Nop;
                                    trace.stats.eliminated_guards += 1;
                                    changed = true;
                                }
                                TraceInst::BoxInt32 { value: raw } => {
                                    trace.nodes[index].kind = TraceInst::Int32ToF64 { value: raw };
                                    trace.stats.eliminated_guards += 1;
                                    changed = true;
                                }
                                TraceInst::BoxUInt32 { value: raw } => {
                                    trace.nodes[index].kind = TraceInst::UInt32ToF64 { value: raw };
                                    trace.stats.eliminated_guards += 1;
                                    changed = true;
                                }
                                _ => {}
                            }
                        }
                    }
                    TraceInst::GuardInt32 { value, exit } => match Self::producer(trace, value) {
                        Some((_, TraceInst::BoxInt32 { value: raw })) => {
                            alias_value(trace, result, raw);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_guards += 1;
                            changed = true;
                        }
                        // A boxed f64 is an exact Int32 Number exactly when the
                        // raw f64 converts exactly (same check, no tag test).
                        Some((_, TraceInst::BoxF64 { value: raw })) => {
                            trace.nodes[index].kind = TraceInst::F64ToInt32 { value: raw, exit };
                            trace.stats.peephole_simplified += 1;
                            changed = true;
                        }
                        _ => {}
                    },
                    TraceInst::GuardUInt32 { value, exit } => match Self::producer(trace, value) {
                        Some((_, TraceInst::BoxUInt32 { value: raw })) => {
                            alias_value(trace, result, raw);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_guards += 1;
                            changed = true;
                        }
                        // As for Int32: the raw f64's exact UInt32 conversion.
                        Some((_, TraceInst::BoxF64 { value: raw })) => {
                            trace.nodes[index].kind = TraceInst::F64ToUInt32 { value: raw, exit };
                            trace.stats.peephole_simplified += 1;
                            changed = true;
                        }
                        Some((_, TraceInst::BoxInt32 { value: raw })) => {
                            trace.nodes[index].kind = TraceInst::Int32ToUInt32 { value: raw, exit };
                            trace.stats.peephole_simplified += 1;
                            changed = true;
                        }
                        _ => {}
                    },
                    // An Int32 viewed as f64 converts back exactly: only its
                    // sign decides (an integer IV used by a bitwise operator).
                    TraceInst::F64ToUInt32 { value, exit } => match Self::producer(trace, value) {
                        Some((_, TraceInst::Int32ToF64 { value: raw })) => {
                            trace.nodes[index].kind = TraceInst::Int32ToUInt32 { value: raw, exit };
                            trace.stats.peephole_simplified += 1;
                            changed = true;
                        }
                        Some((_, TraceInst::UInt32ToF64 { value: raw })) => {
                            alias_value(trace, result, raw);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_guards += 1;
                            changed = true;
                        }
                        _ => {}
                    },
                    // The wrapping coercion of an integer is its 32 bits: an
                    // Int32 (negative included) reinterprets, a UInt32 is itself.
                    TraceInst::F64ToUInt32Wrap { value, .. } => match Self::producer(trace, value) {
                        Some((_, TraceInst::Int32ToF64 { value: raw })) => {
                            trace.nodes[index].kind = TraceInst::Reinterpret { value: raw };
                            trace.stats.eliminated_guards += 1;
                            changed = true;
                        }
                        Some((_, TraceInst::UInt32ToF64 { value: raw })) => {
                            alias_value(trace, result, raw);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_guards += 1;
                            changed = true;
                        }
                        _ => {}
                    },
                    TraceInst::BoxF64 { value } => {
                        if let Some((_, TraceInst::GuardF64 { value: tagged, .. })) =
                            Self::producer(trace, value)
                        {
                            alias_value(trace, result, tagged);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_boxes += 1;
                            changed = true;
                        }
                    }
                    TraceInst::BoxInt32 { value } => {
                        if let Some((_, TraceInst::GuardInt32 { value: tagged, .. })) =
                            Self::producer(trace, value)
                        {
                            alias_value(trace, result, tagged);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_boxes += 1;
                            changed = true;
                        }
                    }
                    TraceInst::BoxUInt32 { value } => {
                        if let Some((_, TraceInst::GuardUInt32 { value: tagged, .. })) =
                            Self::producer(trace, value)
                        {
                            alias_value(trace, result, tagged);
                            trace.nodes[index].kind = TraceInst::Nop;
                            trace.stats.eliminated_boxes += 1;
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }
    }

    fn hoist_invariant_numeric_guards(&self, trace: &mut Trace) {
        #[derive(Clone, Copy)]
        struct GuardCandidate {
            node: usize,
            result: TraceValueId,
            source: TraceValueId,
            rep: TraceRep,
        }

        let mut candidates = Vec::new();
        for (node_index, node) in trace.nodes.iter().enumerate() {
            let Some(result) = node.results.first().copied() else {
                continue;
            };
            let (source, rep) = match &node.kind {
                TraceInst::GuardF64 { value, .. } => (trace.canonical_value(*value), TraceRep::F64),
                TraceInst::GuardInt32 { value, .. } => {
                    (trace.canonical_value(*value), TraceRep::Int32)
                }
                TraceInst::GuardUInt32 { value, .. } => {
                    (trace.canonical_value(*value), TraceRep::UInt32)
                }
                _ => continue,
            };
            let Some(source_value) = trace.value(source) else {
                continue;
            };
            if !matches!(&source_value.origin, TraceValueOrigin::EntrySlot { frame, .. } if frame.0 == 0)
            {
                continue;
            }
            if source_value.rep != TraceRep::Tagged {
                continue;
            }
            candidates.push(GuardCandidate {
                node: node_index,
                result,
                source,
                rep,
            });
        }

        let mut hoisted = HashMap::<(TraceValueId, TraceRep), TraceValueId>::default();
        for candidate in candidates {
            let key = (candidate.source, candidate.rep);
            let guarded = if let Some(value) = hoisted.get(&key).copied() {
                value
            } else {
                let exit = SideExitId(trace.exits.len() as u32);
                trace.exits.push(SideExit {
                    id: exit,
                    target: ExitTarget::Interpreter(trace.anchor.location),
                    frames: std::vec![FrameSnapshot {
                        disposition: FrameDisposition::Existing { depth_from_top: 0 },
                        writes: std::vec::Vec::new(),
                    }],
                    linked_trace: None,
                    virtuals: std::vec::Vec::new(), absolute_writes: std::vec::Vec::new(),
                });
                let id = TraceValueId(trace.values.len() as u32);
                trace.values.push(TraceValue {
                    id,
                    ty: match candidate.rep {
                        TraceRep::F64 => TraceType::F64,
                        TraceRep::Int32 => TraceType::Int32,
                        TraceRep::UInt32 => TraceType::UInt32,
                        _ => unreachable!(),
                    },
                    rep: candidate.rep,
                    origin: TraceValueOrigin::GuardedEntry {
                        value: candidate.source,
                        exit,
                    },
                });
                hoisted.insert(key, id);
                id
            };

            alias_value(trace, candidate.result, guarded);
            trace.nodes[candidate.node].kind = TraceInst::Nop;
            trace.stats.eliminated_guards += 1;
        }
    }

    fn promote_loop_representations(&self, trace: &mut Trace) {
        #[derive(Clone, Copy)]
        struct Candidate {
            phi_index: usize,
            phi_value: TraceValueId,
            boxed_backedge: TraceValueId,
            raw_backedge: TraceValueId,
            rep: TraceRep,
            /// The backedge is a Box of `raw_backedge` (exits may then box the
            /// raw value themselves); otherwise it is a tagged value that a
            /// body guard unboxed to `raw_backedge`.
            boxed: bool,
        }

        let preheader = PreheaderMask::new(trace);
        let mut candidates = Vec::new();
        for (phi_index, phi) in trace.loop_phis.iter().enumerate() {
            if phi.rep != TraceRep::Tagged || phi.entry_exit.is_some() {
                continue;
            }
            let Some(backedge) = phi.backedge.map(|v| trace.canonical_value(v)) else {
                continue;
            };
            let boxed_raw = match Self::producer(trace, backedge) {
                Some((_, TraceInst::BoxF64 { value })) => Some((trace.canonical_value(value), TraceRep::F64)),
                Some((_, TraceInst::BoxInt32 { value })) => Some((trace.canonical_value(value), TraceRep::Int32)),
                Some((_, TraceInst::BoxUInt32 { value })) => Some((trace.canonical_value(value), TraceRep::UInt32)),
                _ => None,
            };
            // A tagged backedge (e.g. a loop-carried memory phi whose next
            // value is a heap read) that a body guard unboxes: every body node
            // runs before the backedge, so that guard's raw result is the
            // backedge's value on every iteration that reaches it.
            let guarded_raw = || trace.nodes.iter().find_map(|node| {
                if preheader.contains(&node.id) {
                    return None;
                }
                let rep = match node.kind {
                    TraceInst::GuardF64 { value, .. } if trace.canonical_value(value) == backedge => TraceRep::F64,
                    TraceInst::GuardInt32 { value, .. } if trace.canonical_value(value) == backedge => TraceRep::Int32,
                    _ => return None,
                };
                node.results.first().map(|&result| (trace.canonical_value(result), rep))
            });
            let boxed = boxed_raw.is_some();
            let Some((raw_backedge, rep)) = boxed_raw.or_else(guarded_raw) else {
                continue;
            };
            if trace.value(raw_backedge).map(|v| v.rep) != Some(rep) {
                continue;
            }

            // Every hot-path use of the tagged phi must be the matching unbox
            // guard. Snapshot uses are fine: they remember target_rep=Tagged and
            // are re-boxed only when the side exit is actually taken. Another
            // phi's backedge is not (`a = b` in a loop: a's next value must
            // stay a tagged word).
            let feeds_phi = trace.loop_phis.iter().enumerate().any(|(other, entry)| {
                other != phi_index && entry.backedge.is_some_and(|value| trace.canonical_value(value) == phi.value)
            });
            if feeds_phi {
                continue;
            }
            let mut compatible = true;
            for node in &trace.nodes {
                let mut saw = false;
                let mut cloned = node.kind.clone();
                cloned.visit_operands(|operand| {
                    if trace.canonical_value(*operand) == phi.value {
                        saw = true;
                    }
                });
                if !saw {
                    continue;
                }
                compatible &= match (&node.kind, rep) {
                    (TraceInst::GuardF64 { value, .. }, TraceRep::F64) => {
                        trace.canonical_value(*value) == phi.value
                    }
                    // A Num induction variable that is also used as an index
                    // (`i < n` in f64, `list[i]` in i32). Once the phi is raw F64
                    // the tag check is the phi's entry guard; the remaining
                    // GuardInt32 checks (-0, range, exactness) are exactly
                    // F64ToInt32, which replaces it below.
                    (TraceInst::GuardInt32 { value, .. }, TraceRep::F64) => {
                        trace.canonical_value(*value) == phi.value
                    }
                    (TraceInst::GuardInt32 { value, .. }, TraceRep::Int32) => {
                        trace.canonical_value(*value) == phi.value
                    }
                    // A Num loop variable also used by a bitwise operator
                    // (`i & 3`): F64ToUInt32 replaces the guard below.
                    (TraceInst::GuardUInt32 { value, .. }, TraceRep::UInt32 | TraceRep::F64) => {
                        trace.canonical_value(*value) == phi.value
                    }
                    _ => false,
                };
                if !compatible {
                    break;
                }
            }
            if !compatible {
                continue;
            }

            candidates.push(Candidate {
                phi_index,
                phi_value: phi.value,
                boxed_backedge: backedge,
                raw_backedge,
                rep,
                boxed,
            });
        }

        for candidate in candidates {
            // A guard failure before the first native iteration has not mutated
            // architectural state, so the correct resume point is simply the root
            // trace header and no register reconstruction is required.
            let entry_exit = SideExitId(trace.exits.len() as u32);
            trace.exits.push(SideExit {
                id: entry_exit,
                target: ExitTarget::Interpreter(trace.anchor.location),
                frames: std::vec![FrameSnapshot {
                    disposition: FrameDisposition::Existing { depth_from_top: 0 },
                    writes: std::vec::Vec::new(),
                }],
                linked_trace: None,
                virtuals: std::vec::Vec::new(), absolute_writes: std::vec::Vec::new(),
            });

            {
                let phi = &mut trace.loop_phis[candidate.phi_index];
                phi.rep = candidate.rep;
                phi.backedge = Some(candidate.raw_backedge);
                phi.entry_exit = Some(entry_exit);
            }
            if let Some(value) = trace.value_mut(candidate.phi_value) {
                value.rep = candidate.rep;
                value.ty = match candidate.rep {
                    TraceRep::F64 => TraceType::F64,
                    TraceRep::Int32 => TraceType::Int32,
                    TraceRep::UInt32 => TraceType::UInt32,
                    _ => value.ty,
                };
            }

            // Remove the per-iteration guard/unbox. The entry guard installed on
            // the LoopPhi establishes the invariant once.
            for index in 0..trace.nodes.len() {
                let kind = trace.nodes[index].kind.clone();
                let Some(result) = trace.nodes[index].results.first().copied() else {
                    continue;
                };
                let matches = match kind {
                    TraceInst::GuardF64 { value, .. } if candidate.rep == TraceRep::F64 => {
                        trace.canonical_value(value) == candidate.phi_value
                    }
                    TraceInst::GuardInt32 { value, .. } if candidate.rep == TraceRep::Int32 => {
                        trace.canonical_value(value) == candidate.phi_value
                    }
                    TraceInst::GuardUInt32 { value, .. } if candidate.rep == TraceRep::UInt32 => {
                        trace.canonical_value(value) == candidate.phi_value
                    }
                    _ => false,
                };
                if matches {
                    alias_value(trace, result, candidate.phi_value);
                    trace.nodes[index].kind = TraceInst::Nop;
                    trace.stats.eliminated_guards += 1;
                    continue;
                }
                // Integer view of the now-raw F64 phi: same exit, same checks
                // minus the (already proven) Num tag test.
                if candidate.rep == TraceRep::F64 {
                    match kind {
                        TraceInst::GuardInt32 { value, exit } if trace.canonical_value(value) == candidate.phi_value => {
                            trace.nodes[index].kind = TraceInst::F64ToInt32 { value: candidate.phi_value, exit };
                            trace.stats.peephole_simplified += 1;
                        }
                        TraceInst::GuardUInt32 { value, exit } if trace.canonical_value(value) == candidate.phi_value => {
                            trace.nodes[index].kind = TraceInst::F64ToUInt32 { value: candidate.phi_value, exit };
                            trace.stats.peephole_simplified += 1;
                        }
                        _ => {}
                    }
                }
            }

            // Any exit that used the boxed backedge can materialize the raw value
            // directly into its original Tagged target representation. (A
            // guarded tagged backedge keeps its exact word in exits.)
            if !candidate.boxed {
                match candidate.rep {
                    TraceRep::F64 => trace.stats.promoted_f64_loop_phis += 1,
                    TraceRep::Int32 => trace.stats.promoted_i32_loop_phis += 1,
                    _ => {}
                }
                continue;
            }
            let canonical_values: Vec<_> = (0..trace.values.len())
                .map(|index| trace.canonical_value(TraceValueId(index as u32)))
                .collect();
            for exit in &mut trace.exits {
                for frame in &mut exit.frames {
                    for write in &mut frame.writes {
                        if let SnapshotValue::Value(value) = write.value {
                            if canonical_values[value.0 as usize] == candidate.boxed_backedge {
                                write.value = SnapshotValue::Value(candidate.raw_backedge);
                            }
                        }
                    }
                }
                // VM slots hold tagged words: native exit code boxes the raw
                // value on that cold path.
                for write in &mut exit.absolute_writes {
                    if let SnapshotValue::Value(value) = write.value {
                        if canonical_values[value.0 as usize] == candidate.boxed_backedge {
                            write.value = SnapshotValue::Value(candidate.raw_backedge);
                        }
                    }
                }
            }

            match candidate.rep {
                TraceRep::F64 => trace.stats.promoted_f64_loop_phis += 1,
                TraceRep::Int32 => trace.stats.promoted_i32_loop_phis += 1,
                TraceRep::UInt32 => trace.stats.promoted_u32_loop_phis += 1,
                _ => {}
            }
        }
    }

    /// Integer induction-variable speculation (`for (i = a; i < n; i++)`,
    /// `for (i = n - 1; i >= 0; i--)`, `i += 4`, ...).
    ///
    /// Applies to an F64 loop phi `P` (already unboxed by
    /// `promote_loop_representations`) whose backedge is `P + c` or `P - c` for
    /// an integral constant step, that a guard executed earlier in the same
    /// iteration bounds against `X` (an Int32 converted to F64, or an integral
    /// constant in the i32 range) tightly enough to prove that the step cannot
    /// leave the i32 range, and that is also used as an i32 (`F64ToInt32`, i.e.
    /// the recording saw an exact integer). `P` becomes an Int32 phi:
    ///
    /// * entry: the phi's entry guard becomes GuardInt32. Rejecting a non-integer
    ///   entry value only means not entering the trace (the exit resumes at the
    ///   header with untouched state), which is always correct;
    /// * every `F64Compare` of `P` (or of the stepped value) against an integer
    ///   bound becomes `IntCompare`: exact, both conversions are lossless and no
    ///   operand can be NaN;
    /// * the step becomes `IntBinary` Add/Sub, recorded in `no_signed_wrap`:
    ///   it cannot overflow because of the dominating guard (see `step_is_safe`),
    ///   and `f64(P) ± c == f64(P ± c)` for every such `P`;
    /// * `F64ToInt32` of either value becomes the value itself (it could never
    ///   fail on an exact Int32);
    /// * any other body use of `P` (`a[i] * i`, `a[i + 1]`) reads one
    ///   `Int32ToF64(P)` placed in a recycled Nop slot preceding all of them;
    /// * snapshots box the Int32 to the same Napalm number. -0 cannot appear:
    ///   the entry guard rejects it and an exact integer step yields +0 in both
    ///   domains (`-1 + 1`, `1 - 1`).
    ///
    /// Loop condition and index then share one integer domain, so both backends
    /// can relate `i < len` to the list bounds guards.
    fn promote_integer_induction(&self, trace: &mut Trace) {
        #[derive(Clone, Copy)]
        enum Operand {
            Value(TraceValueId),
            Const(i32),
            /// An F64 trace-entry value (`GuardedEntry` of this tagged entry
            /// word); its Int32 form is a stricter entry guard on the same word.
            Entry(TraceValueId),
        }
        /// Relation of P to X on the path that continues past the guard.
        #[derive(Clone, Copy)]
        enum Relation {
            Lt,
            Le,
            Gt,
            Ge,
        }
        const MAX_STEP: i64 = 1 << 30;

        /// An exit for checks executed at trace entry: resume at the loop header
        /// with the untouched frame (like hoisted entry guards).
        fn entry_exit(trace: &mut Trace) -> SideExitId {
            let exit = SideExitId(trace.exits.len() as u32);
            trace.exits.push(SideExit {
                id: exit,
                target: ExitTarget::Interpreter(trace.anchor.location),
                frames: std::vec![FrameSnapshot {
                    disposition: FrameDisposition::Existing { depth_from_top: 0 },
                    writes: std::vec::Vec::new(),
                }],
                linked_trace: None,
                virtuals: std::vec::Vec::new(), absolute_writes: std::vec::Vec::new(),
            });
            exit
        }
        /// `GuardedEntry` Int32 view of a tagged entry word (shared if present).
        fn entry_int32(trace: &mut Trace, source: TraceValueId) -> TraceValueId {
            let existing = trace.values.iter().find(|value| {
                value.rep == TraceRep::Int32
                    && matches!(value.origin, TraceValueOrigin::GuardedEntry { value: other, .. }
                        if trace.canonical_value(other) == source)
            });
            if let Some(existing) = existing {
                return existing.id;
            }
            let exit = entry_exit(trace);
            let id = TraceValueId(trace.values.len() as u32);
            trace.values.push(TraceValue {
                id,
                ty: TraceType::Int32,
                rep: TraceRep::Int32,
                origin: TraceValueOrigin::GuardedEntry { value: source, exit },
            });
            id
        }

        let preheader = PreheaderMask::new(trace);
        let integral_constant = |trace: &Trace, value: TraceValueId| -> Option<i64> {
            match &trace.value(trace.canonical_value(value))?.origin {
                TraceValueOrigin::Constant(TraceConstant::F64Bits(bits)) => {
                    let number = f64::from_bits(*bits);
                    (number.fract() == 0.0 && number.abs() <= (1u64 << 53) as f64).then_some(number as i64)
                }
                _ => None,
            }
        };
        let int_operand = |trace: &Trace, value: TraceValueId| -> Option<Operand> {
            let value = trace.canonical_value(value);
            if let Some(number) = integral_constant(trace, value) {
                return i32::try_from(number).ok().map(Operand::Const);
            }
            let info = trace.value(value)?;
            if let TraceValueOrigin::GuardedEntry { value: source, .. } = info.origin {
                return (info.rep == TraceRep::F64).then_some(Operand::Entry(trace.canonical_value(source)));
            }
            match Self::producer(trace, value)? {
                (_, TraceInst::Int32ToF64 { value: source }) => {
                    let source = trace.canonical_value(source);
                    (trace.value(source)?.rep == TraceRep::Int32).then_some(Operand::Value(source))
                }
                _ => None,
            }
        };
        // Variable bounds the preheader can re-check once per trace entry. (A
        // constant that fails `step_is_safe` would fail that check every time.)
        let entry_available = |trace: &Trace, bound: Operand| match bound {
            Operand::Const(_) => false,
            Operand::Entry(_) => true,
            Operand::Value(value) => match trace.value(trace.canonical_value(value)).map(|info| &info.origin) {
                Some(TraceValueOrigin::EntrySlot { .. } | TraceValueOrigin::GuardedEntry { .. } | TraceValueOrigin::Constant(_)) => true,
                Some(TraceValueOrigin::InstResult { node }) => preheader.contains(node),
                _ => false,
            },
        };
        // The entry check `X cmp limit` that makes the step safe for a bound
        // that is not provably far enough from the i32 limits.
        let entry_limit = |relation: Relation, step: i64| -> Option<(CmpKind, i32)> {
            let (max, min) = (i32::MAX as i64, i32::MIN as i64);
            let (op, limit) = match relation {
                Relation::Lt if step > 0 => (CmpKind::Le, max - step + 1),
                Relation::Le if step > 0 => (CmpKind::Le, max - step),
                Relation::Gt if step < 0 => (CmpKind::Ge, min - step - 1),
                Relation::Ge if step < 0 => (CmpKind::Ge, min - step),
                _ => return None,
            };
            i32::try_from(limit).ok().map(|limit| (op, limit))
        };
        // Can `P + step` leave the i32 range when P satisfies `P rel X`? A
        // non-constant X is any Int32, so the worst case is X = MAX (upper
        // bounds) or X = MIN (lower bounds).
        let step_is_safe = |relation: Relation, bound: Operand, step: i64| -> bool {
            let (max, min) = (i32::MAX as i64, i32::MIN as i64);
            if step > 0 {
                let x = match bound { Operand::Const(x) => x as i64, Operand::Value(_) | Operand::Entry(_) => max };
                let upper = match relation { Relation::Lt => x - 1, Relation::Le => x, _ => return false };
                upper + step <= max
            } else {
                let x = match bound { Operand::Const(x) => x as i64, Operand::Value(_) | Operand::Entry(_) => min };
                let lower = match relation { Relation::Gt => x + 1, Relation::Ge => x, _ => return false };
                lower + step >= min
            }
        };

        for phi_index in 0..trace.loop_phis.len() {
            let phi = trace.loop_phis[phi_index].clone();
            if phi.rep != TraceRep::F64 || phi.entry_exit.is_none() {
                continue;
            }
            let p = trace.canonical_value(phi.value);
            let Some(backedge) = phi.backedge.map(|value| trace.canonical_value(value)) else { continue };

            // Backedge: P + c, c + P or P - c with an integral constant c != 0.
            let Some((add_node, TraceInst::F64Binary { op, lhs, rhs })) = Self::producer(trace, backedge) else {
                continue;
            };
            if preheader.contains(&add_node) {
                continue;
            }
            let (lhs, rhs) = (trace.canonical_value(lhs), trace.canonical_value(rhs));
            let (int_op, constant) = match op {
                F64BinOp::Add if lhs == p => (IntBinOp::Add, integral_constant(trace, rhs)),
                F64BinOp::Add if rhs == p => (IntBinOp::Add, integral_constant(trace, lhs)),
                F64BinOp::Sub if lhs == p => (IntBinOp::Sub, integral_constant(trace, rhs)),
                _ => continue,
            };
            let Some(constant) = constant.filter(|c| *c != 0 && c.abs() <= MAX_STEP) else { continue };
            let step = if int_op == IntBinOp::Add { constant } else { -constant };

            // A body guard on P preceding the step that bounds it tightly enough,
            // or, failing that, one whose invariant bound an entry check can
            // keep away from the i32 limits (`i <= n`, `i < n; i += 2`).
            let mut proof: Option<(Relation, Operand, Option<(CmpKind, i32)>)> = None;
            for node in &trace.nodes[..add_node] {
                if preheader.contains(&node.id) {
                    continue;
                }
                let TraceInst::GuardSwitch { tag, observed: TraceSwitchGuard::Case(case @ (0 | 1)), .. } = &node.kind
                else {
                    continue;
                };
                let Some((_, TraceInst::F64Compare { op, lhs, rhs })) = Self::producer(trace, *tag) else { continue };
                let (lhs, rhs) = (trace.canonical_value(lhs), trace.canonical_value(rhs));
                let (relation, other) = match (op, lhs == p, rhs == p) {
                    (CmpKind::Lt, true, false) => (Relation::Lt, rhs),
                    (CmpKind::Le, true, false) => (Relation::Le, rhs),
                    (CmpKind::Gt, true, false) => (Relation::Gt, rhs),
                    (CmpKind::Ge, true, false) => (Relation::Ge, rhs),
                    // `X op P` == `P flipped(op) X`.
                    (CmpKind::Lt, false, true) => (Relation::Gt, lhs),
                    (CmpKind::Le, false, true) => (Relation::Ge, lhs),
                    (CmpKind::Gt, false, true) => (Relation::Lt, lhs),
                    (CmpKind::Ge, false, true) => (Relation::Le, lhs),
                    _ => continue,
                };
                // Case(0) continues when the comparison is false. Neither side
                // can be NaN (P is an exact integer, X an integer bound), so the
                // negation is exact.
                let relation = if *case == 1 {
                    relation
                } else {
                    match relation {
                        Relation::Lt => Relation::Ge,
                        Relation::Le => Relation::Gt,
                        Relation::Gt => Relation::Le,
                        Relation::Ge => Relation::Lt,
                    }
                };
                let Some(bound) = int_operand(trace, other) else { continue };
                if step_is_safe(relation, bound, step) {
                    proof = Some((relation, bound, None));
                    break;
                }
                if proof.is_none() && entry_available(trace, bound) {
                    if let Some(check) = entry_limit(relation, step) {
                        proof = Some((relation, bound, Some(check)));
                    }
                }
            }
            let Some((_, proof_bound, entry_check)) = proof else {
                continue;
            };

            // Every hot-path use of P and of the stepped value must be one we
            // rewrite exactly; anything else keeps the F64 phi.
            let is_iv = |trace: &Trace, value: TraceValueId| {
                let value = trace.canonical_value(value);
                value == p || value == backedge
            };
            // Any other body use of P itself (`a[i] * i`, `a[i + 1]`, ...) only
            // needs P's f64 value, which `Int32ToF64(P)` reproduces exactly; it
            // is materialized in a recycled body slot that runs before all of
            // them (see below). The stepped value has no such slot after the
            // step, so its uses must all be rewritable.
            let mut integer_uses = 0usize;
            let mut compatible = true;
            let mut float_uses = Vec::new();
            for node in &trace.nodes {
                if node.id == add_node || matches!(node.kind, TraceInst::Nop) {
                    continue;
                }
                let (mut uses_p, mut uses_backedge) = (false, false);
                let mut operands = node.kind.clone();
                operands.visit_operands(|operand| {
                    let operand = trace.canonical_value(*operand);
                    uses_p |= operand == p;
                    uses_backedge |= operand == backedge;
                });
                if !uses_p && !uses_backedge {
                    continue;
                }
                let rewritable = match &node.kind {
                    TraceInst::F64ToInt32 { .. } => {
                        integer_uses += 1;
                        true
                    }
                    // `i & 3`: the recording also saw an exact integer. It reads
                    // `Int32ToF64(P)` like any f64 use; canonicalization then
                    // folds `F64ToUInt32(Int32ToF64(P))` to `Int32ToUInt32(P)`.
                    // Likewise `F64ToUInt32Wrap(Int32ToF64(P))` folds to a
                    // reinterpret of P (a negative counter included).
                    TraceInst::F64ToUInt32 { .. } | TraceInst::F64ToUInt32Wrap { .. } => {
                        integer_uses += 1;
                        false
                    }
                    TraceInst::BoxF64 { .. } => true,
                    TraceInst::F64Compare { lhs, rhs, .. } => [*lhs, *rhs]
                        .into_iter()
                        .all(|operand| is_iv(trace, operand) || int_operand(trace, operand).is_some()),
                    _ => false,
                };
                if !rewritable {
                    if uses_backedge || preheader.contains(&node.id) {
                        compatible = false;
                        break;
                    }
                    float_uses.push(node.id);
                }
            }
            for (index, other) in trace.loop_phis.iter().enumerate() {
                if index != phi_index && (is_iv(trace, other.initial) || other.backedge.is_some_and(|value| is_iv(trace, value))) {
                    compatible = false;
                }
            }
            if !compatible || integer_uses == 0 {
                continue;
            }
            // Slot for `Int32ToF64(P)`: a body node before the first f64 use
            // that is (or is about to become, `F64ToInt32` of the IV) a Nop.
            // Body order is node order, so it dominates every such use.
            let float_slot = match float_uses.first() {
                None => None,
                Some(&first) => {
                    let slot = (0..first).rev().find(|&index| {
                        !preheader.contains(&index)
                            && index != add_node
                            && match trace.nodes[index].kind {
                                // No stale result may still name this node.
                                TraceInst::Nop => trace.nodes[index].results.iter().all(|&result| {
                                    matches!(trace.value(result).map(|value| &value.origin),
                                        Some(TraceValueOrigin::Alias(_)))
                                }),
                                TraceInst::F64ToInt32 { value, .. } => is_iv(trace, value),
                                _ => false,
                            }
                    });
                    match slot {
                        Some(slot) => Some(slot),
                        None => continue,
                    }
                }
            };

            // Rewrite.
            let mut constants = HashMap::<i32, TraceValueId>::default();
            let mut constant_value = |trace: &mut Trace, value: i32| {
                *constants.entry(value).or_insert_with(|| {
                    let id = TraceValueId(trace.values.len() as u32);
                    trace.values.push(TraceValue {
                        id,
                        ty: TraceType::Int32,
                        rep: TraceRep::Int32,
                        origin: TraceValueOrigin::Constant(TraceConstant::Int32(value)),
                    });
                    id
                })
            };

            trace.loop_phis[phi_index].rep = TraceRep::Int32;
            for value in [p, backedge] {
                if let Some(value) = trace.value_mut(value) {
                    value.rep = TraceRep::Int32;
                    value.ty = TraceType::Int32;
                }
            }
            let step_value = constant_value(trace, constant as i32);
            trace.nodes[add_node].kind = TraceInst::IntBinary { op: int_op, lhs: p, rhs: step_value };
            trace.no_signed_wrap.push(crate::napalm_trace_ir::NoSignedWrap { node: add_node, op: int_op, lhs: p, rhs: step_value });

            // Entry check keeping an invariant bound away from the i32 limits.
            if let Some((cmp, limit)) = entry_check {
                let bound = match proof_bound {
                    Operand::Value(value) => value,
                    Operand::Const(value) => constant_value(trace, value),
                    Operand::Entry(source) => entry_int32(trace, source),
                };
                let limit = constant_value(trace, limit);
                let exit = entry_exit(trace);
                let source = trace.nodes[add_node].source;
                let compare_node = trace.nodes.len();
                let condition = TraceValueId(trace.values.len() as u32);
                trace.values.push(TraceValue {
                    id: condition,
                    ty: TraceType::Bool,
                    rep: TraceRep::Bool,
                    origin: TraceValueOrigin::InstResult { node: compare_node },
                });
                trace.nodes.push(TraceNode {
                    id: compare_node,
                    kind: TraceInst::IntCompare { op: cmp, lhs: bound, rhs: limit },
                    results: smallvec::smallvec![condition],
                    source,
                });
                trace.preheader.push(compare_node);
                let guard_node = trace.nodes.len();
                trace.nodes.push(TraceNode {
                    id: guard_node,
                    kind: TraceInst::GuardSwitch { tag: condition, observed: TraceSwitchGuard::Case(1), exit },
                    results: smallvec::smallvec![],
                    source,
                });
                trace.preheader.push(guard_node);
            }

            // Index facts at entry that cannot cost a loop that would otherwise
            // run: an increasing P used as a list index fails its first bounds
            // check when it starts negative, a decreasing one when it starts at
            // or past the (invariant) length. Checking once at entry gives
            // RangeAnalysis P's monotone range.
            let initial = trace.canonical_value(phi.initial);
            let tagged_entry = trace.value(initial).is_some_and(|info| {
                info.rep == TraceRep::Tagged && matches!(info.origin, TraceValueOrigin::EntrySlot { .. })
            });
            if tagged_entry {
                let lengths: Vec<TraceValueId> = trace
                    .nodes
                    .iter()
                    .filter(|node| !preheader.contains(&node.id))
                    .filter_map(|node| match node.kind {
                        TraceInst::GuardBounds { index, length, .. } if trace.canonical_value(index) == p => {
                            Some(trace.canonical_value(length))
                        }
                        _ => None,
                    })
                    .collect();
                let check = if step > 0 && !lengths.is_empty() {
                    Some((CmpKind::Ge, constant_value(trace, 0)))
                } else if step < 0 {
                    lengths
                        .iter()
                        .copied()
                        .find(|&length| entry_available(trace, Operand::Value(length)))
                        .map(|length| (CmpKind::Lt, length))
                } else {
                    None
                };
                if let Some((cmp, rhs)) = check {
                    let start = entry_int32(trace, initial);
                    let exit = entry_exit(trace);
                    let source = trace.nodes[add_node].source;
                    let compare_node = trace.nodes.len();
                    let condition = TraceValueId(trace.values.len() as u32);
                    trace.values.push(TraceValue {
                        id: condition,
                        ty: TraceType::Bool,
                        rep: TraceRep::Bool,
                        origin: TraceValueOrigin::InstResult { node: compare_node },
                    });
                    trace.nodes.push(TraceNode {
                        id: compare_node,
                        kind: TraceInst::IntCompare { op: cmp, lhs: start, rhs },
                        results: smallvec::smallvec![condition],
                        source,
                    });
                    trace.preheader.push(compare_node);
                    let guard_node = trace.nodes.len();
                    trace.nodes.push(TraceNode {
                        id: guard_node,
                        kind: TraceInst::GuardSwitch { tag: condition, observed: TraceSwitchGuard::Case(1), exit },
                        results: smallvec::smallvec![],
                        source,
                    });
                    trace.preheader.push(guard_node);
                }
            }

            // Derived indices: `F64ToInt32(P ± c)` fails exactly when the exact
            // integer `P ± c` leaves i32 (an f64 sum of integers this small is
            // exact and never -0), which is what checked integer arithmetic
            // reports through the same exit.
            for index in 0..trace.nodes.len() {
                if preheader.contains(&index) {
                    continue;
                }
                let TraceInst::F64ToInt32 { value, exit } = trace.nodes[index].kind else { continue };
                let Some((_, TraceInst::F64Binary { op, lhs, rhs })) = Self::producer(trace, value) else {
                    continue;
                };
                let (lhs, rhs) = (trace.canonical_value(lhs), trace.canonical_value(rhs));
                let (derived_op, offset) = match op {
                    F64BinOp::Add if lhs == p => (IntBinOp::Add, integral_constant(trace, rhs)),
                    F64BinOp::Add if rhs == p => (IntBinOp::Add, integral_constant(trace, lhs)),
                    F64BinOp::Sub if lhs == p => (IntBinOp::Sub, integral_constant(trace, rhs)),
                    _ => continue,
                };
                let Some(offset) = offset.and_then(|offset| i32::try_from(offset).ok()) else { continue };
                let offset = constant_value(trace, offset);
                trace.nodes[index].kind = TraceInst::IntBinaryChecked { op: derived_op, lhs: p, rhs: offset, exit };
                trace.stats.peephole_simplified += 1;
            }

            if let Some(slot) = float_slot {
                if let TraceInst::F64ToInt32 { .. } = trace.nodes[slot].kind {
                    if let Some(result) = trace.nodes[slot].results.first().copied() {
                        alias_value(trace, result, p);
                    }
                    trace.stats.eliminated_guards += 1;
                }
                let float = TraceValueId(trace.values.len() as u32);
                trace.values.push(TraceValue {
                    id: float,
                    ty: TraceType::F64,
                    rep: TraceRep::F64,
                    origin: TraceValueOrigin::InstResult { node: slot },
                });
                trace.nodes[slot].kind = TraceInst::Int32ToF64 { value: p };
                trace.nodes[slot].results = smallvec::smallvec![float];
                for &index in &float_uses {
                    let mut kind = trace.nodes[index].kind.clone();
                    kind.visit_operands(|operand| {
                        if trace.canonical_value(*operand) == p {
                            *operand = float;
                        }
                    });
                    trace.nodes[index].kind = kind;
                }
            }

            for index in 0..trace.nodes.len() {
                if index == add_node {
                    continue;
                }
                let kind = trace.nodes[index].kind.clone();
                match kind {
                    TraceInst::F64ToInt32 { value, .. } if is_iv(trace, value) => {
                        let value = trace.canonical_value(value);
                        if let Some(result) = trace.nodes[index].results.first().copied() {
                            alias_value(trace, result, value);
                        }
                        trace.nodes[index].kind = TraceInst::Nop;
                        trace.stats.eliminated_guards += 1;
                    }
                    TraceInst::BoxF64 { value } if is_iv(trace, value) => {
                        trace.nodes[index].kind = TraceInst::BoxInt32 { value: trace.canonical_value(value) };
                    }
                    TraceInst::F64Compare { op, lhs, rhs } if is_iv(trace, lhs) || is_iv(trace, rhs) => {
                        let mut map = |trace: &mut Trace, operand: TraceValueId| {
                            if is_iv(trace, operand) {
                                return trace.canonical_value(operand);
                            }
                            match int_operand(trace, operand) {
                                Some(Operand::Value(value)) => value,
                                Some(Operand::Const(value)) => constant_value(trace, value),
                                Some(Operand::Entry(source)) => entry_int32(trace, source),
                                None => unreachable!("compatibility check accepted only integer bounds"),
                            }
                        };
                        let (lhs, rhs) = (map(trace, lhs), map(trace, rhs));
                        trace.nodes[index].kind = TraceInst::IntCompare { op, lhs, rhs };
                    }
                    _ => {}
                }
            }
            trace.stats.promoted_i32_loop_phis += 1;
        }
    }

    fn remove_trivial_copies(&self, trace: &mut Trace) {
        for index in 0..trace.nodes.len() {
            let kind = trace.nodes[index].kind.clone();
            let Some(result) = trace.nodes[index].results.first().copied() else {
                continue;
            };
            match kind {
                TraceInst::Copy { value } => {
                    let value = trace.canonical_value(value);
                    if trace.value(value).map(|v| v.rep) == trace.value(result).map(|v| v.rep) {
                        alias_value(trace, result, value);
                        trace.nodes[index].kind = TraceInst::Nop;
                        trace.stats.eliminated_copies += 1;
                    }
                }
                TraceInst::Reinterpret { value } => {
                    let value = trace.canonical_value(value);
                    if trace.value(value).map(|v| v.rep) == trace.value(result).map(|v| v.rep) {
                        alias_value(trace, result, value);
                        trace.nodes[index].kind = TraceInst::Nop;
                        trace.stats.eliminated_copies += 1;
                    }
                }
                _ => {}
            }
        }
    }

    /// Dense used-value mask indexed by canonical value id. It grows on demand
    /// so a malformed out-of-range reference still counts as a use (the
    /// verifier reports it) exactly as the former hashed set did.
    fn used_values(trace: &Trace) -> Vec<bool> {
        let mut used = crate::scratch_vec![false; trace.values.len()];
        let mut mark = |value: TraceValueId| {
            let index = trace.canonical_value(value).0 as usize;
            if index >= used.len() {
                used.resize(index + 1, false);
            }
            used[index] = true;
        };
        for node in &trace.nodes {
            let mut kind = node.kind.clone();
            kind.visit_operands(|value| mark(*value));
        }
        for exit in &trace.exits {
            exit.for_each_value(&mut mark);
        }
        for phi in &trace.loop_phis {
            mark(phi.initial);
            if let Some(backedge) = phi.backedge {
                mark(backedge);
            }
        }
        used
    }

    fn remove_dead_box_nodes(&self, trace: &mut Trace) {
        let used = Self::used_values(trace);
        let is_used = |value: TraceValueId| used.get(value.0 as usize).copied().unwrap_or(false);
        let canonical_values: Vec<_> = (0..trace.values.len())
            .map(|index| trace.canonical_value(TraceValueId(index as u32)))
            .collect();
        let mut eliminated_boxes = 0usize;
        for node in &mut trace.nodes {
            let Some(result) = node.results.first().copied() else {
                continue;
            };
            if is_used(canonical_values[result.0 as usize]) {
                continue;
            }
            if matches!(
                &node.kind,
                TraceInst::BoxF64 { .. }
                    | TraceInst::BoxInt32 { .. }
                    | TraceInst::BoxUInt32 { .. }
                    | TraceInst::Copy { .. }
                    | TraceInst::Reinterpret { .. }
            ) {
                if matches!(
                    &node.kind,
                    TraceInst::BoxF64 { .. }
                        | TraceInst::BoxInt32 { .. }
                        | TraceInst::BoxUInt32 { .. }
                ) {
                    eliminated_boxes += 1;
                }
                node.kind = TraceInst::Nop;
            }
        }
        // As in DeadCodeElimination: a dead alias (a forwarded load of the box
        // just removed) must not keep declaring a value whose producer no
        // longer runs.
        for node in &mut trace.nodes {
            if matches!(node.kind, TraceInst::Nop) {
                node.results.retain(|value| is_used(canonical_values[value.0 as usize])
                    || !matches!(trace.values[value.0 as usize].origin, TraceValueOrigin::Alias(_)));
            }
        }
        trace.stats.eliminated_boxes += eliminated_boxes;
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use std::vec::Vec;
    use super::*;
    use crate::napalm_bytecode::{BytecodePc, Reg};
    use crate::napalm_ir::{CmpKind, F64BinOp, FuncId};

    fn builder(kind: TraceKind) -> TraceBuilder {
        TraceBuilder::new(
            TraceId(0),
            TraceAnchor {
                kind,
                location: TraceLocation::new(FuncId(0), BytecodePc(10)),
            },
        )
    }

    fn binary(
        b: &mut TraceBuilder,
        op: IntBinOp,
        lhs: TraceValueId,
        rhs: TraceValueId,
    ) -> TraceValueId {
        b.emit1(
            TraceInst::IntBinary { op, lhs, rhs },
            TraceType::Int32,
            TraceRep::Int32,
        )
    }

    /// A loop with separate examples for all three passes and live exit state.
    /// Shared with the native backend differential regression.
    pub(crate) fn loop_trace(tagged: bool) -> Trace {
        let mut b = builder(TraceKind::Loop);
        let slot = FrameSlot::General(Reg(0));
        let (ty, rep) = if tagged {
            (TraceType::Num, TraceRep::Tagged)
        } else {
            (TraceType::Int32, TraceRep::Int32)
        };
        let initial = b.read_slot(slot, ty, rep);
        let phi = b.add_loop_phi(slot, initial, ty, rep);
        let raw = if tagged {
            let exit = b.add_side_exit(ExitReason::GuardInteger, BytecodePc(10));
            b.emit1(
                TraceInst::GuardInt32 { value: phi, exit },
                TraceType::Int32,
                TraceRep::Int32,
            )
        } else {
            phi
        };
        let invariant = b.read_slot(
            FrameSlot::General(Reg(1)),
            TraceType::Int32,
            TraceRep::Int32,
        );
        let one = b.constant(TraceConstant::Int32(1));
        let two = b.constant(TraceConstant::Int32(2));
        let six = b.constant(TraceConstant::Int32(6));
        let inv = binary(&mut b, IntBinOp::Add, invariant, one);
        let chained = binary(&mut b, IntBinOp::Mul, inv, two);
        let current = binary(&mut b, IntBinOp::Mul, raw, two);
        let duplicate = binary(&mut b, IntBinOp::Mul, raw, two);
        let next = binary(&mut b, IntBinOp::Add, raw, one);
        let future = binary(&mut b, IntBinOp::Mul, next, two);
        let next_phi = if tagged {
            b.emit1(
                TraceInst::BoxInt32 { value: next },
                TraceType::Num,
                TraceRep::Tagged,
            )
        } else {
            next
        };
        b.write_slot(slot, next_phi);
        for (slot, value) in [(2, current), (3, duplicate), (4, future), (5, chained)] {
            b.write_slot(FrameSlot::General(Reg(slot)), value);
        }
        b.set_loop_backedge(phi, next_phi).unwrap();
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(20));
        let condition = b.emit1(
            TraceInst::IntCompare {
                op: CmpKind::Lt,
                lhs: next,
                rhs: six,
            },
            TraceType::Bool,
            TraceRep::Bool,
        );
        let if_true = b.constant(TraceConstant::Bool(true));
        let if_false = b.constant(TraceConstant::Bool(false));
        let condition = b.emit1(
            TraceInst::Select {
                condition,
                if_true,
                if_false,
            },
            TraceType::Bool,
            TraceRep::Tagged,
        );
        b.emit0(TraceInst::GuardTruthy {
            value: condition,
            exit,
        });
        b.add_native_budget_exit(BytecodePc(10));
        b.set_terminator(TraceTerminator::LoopBack);
        b.finish().unwrap()
    }

    #[test]
    fn default_pipeline_runs_gvn_licm_and_loop_pre() {
        for tagged in [false, true] {
            let mut trace = loop_trace(tagged);
            let phis = trace.loop_phis.len();
            optimization_passes().optimize_trace(&mut trace).unwrap();
            assert!(trace.stats.gvn_eliminated >= 1);
            assert!(trace.stats.licm_hoisted >= 2);
            assert_eq!(trace.stats.pre_eliminated, 1);
            assert_eq!(trace.loop_phis.len(), phis + 1);
            assert!(trace.preheader.len() >= 3);
            let temporary = trace.loop_phis.last().unwrap().value;
            assert!(
                trace
                    .exits
                    .iter()
                    .flat_map(|exit| &exit.frames)
                    .flat_map(|frame| &frame.writes)
                    .any(|write| write.value == SnapshotValue::Value(temporary))
            );
            let before = (trace.stats.pre_eliminated, trace.preheader.len());
            optimization_passes().optimize_trace(&mut trace).unwrap();
            assert_eq!((trace.stats.pre_eliminated, trace.preheader.len()), before);
        }
    }

    #[test]
    fn gvn_keeps_float_bits_and_result_representations_distinct() {
        let mut b = builder(TraceKind::Side);
        let x = b.read_slot(FrameSlot::General(Reg(0)), TraceType::F64, TraceRep::F64);
        let positive = b.constant(TraceConstant::F64Bits(0.0f64.to_bits()));
        let negative = b.constant(TraceConstant::F64Bits((-0.0f64).to_bits()));
        let duplicate = b.constant(TraceConstant::F64Bits(0.0f64.to_bits()));
        let mut results = Vec::new();
        for rhs in [positive, negative, duplicate] {
            results.push(b.emit1(
                TraceInst::F64Binary {
                    op: F64BinOp::Add,
                    lhs: x,
                    rhs,
                },
                TraceType::F64,
                TraceRep::F64,
            ));
        }
        let left_nan = b.constant(TraceConstant::F64Bits(0x7ff8_0000_0000_0001));
        let right_nan = b.constant(TraceConstant::F64Bits(0x7ff8_0000_0000_0002));
        let nans = [left_nan, right_nan].map(|v| {
            b.emit1(
                TraceInst::BoxF64 { value: v },
                TraceType::Num,
                TraceRep::Tagged,
            )
        });
        let raw = b.constant(TraceConstant::Int32(-1));
        let signed = b.emit1(
            TraceInst::Reinterpret { value: raw },
            TraceType::Int32,
            TraceRep::Int32,
        );
        let unsigned = b.emit1(
            TraceInst::Reinterpret { value: raw },
            TraceType::UInt32,
            TraceRep::UInt32,
        );
        for (i, value) in results
            .iter()
            .chain(&nans)
            .chain([&signed, &unsigned])
            .enumerate()
        {
            b.write_slot(FrameSlot::General(Reg(i as u8)), *value);
        }
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(20));
        b.set_terminator(TraceTerminator::Exit(exit));
        let mut trace = b.finish().unwrap();
        TraceOptimize::new()
            .with_pass(GlobalValueNumbering)
            .optimize_trace(&mut trace)
            .unwrap();
        assert_eq!(
            trace.canonical_value(results[0]),
            trace.canonical_value(results[2])
        );
        assert_ne!(
            trace.canonical_value(results[0]),
            trace.canonical_value(results[1])
        );
        assert_ne!(
            trace.canonical_value(nans[0]),
            trace.canonical_value(nans[1])
        );
        assert_ne!(
            trace.canonical_value(signed),
            trace.canonical_value(unsigned)
        );
    }

    #[test]
    fn runtime_is_a_barrier_and_loads_guards_and_traps_stay_in_body() {
        let mut b = builder(TraceKind::Loop);
        let x = b.read_slot(
            FrameSlot::General(Reg(0)),
            TraceType::Int32,
            TraceRep::Int32,
        );
        let one = b.constant(TraceConstant::Int32(1));
        let zero = b.constant(TraceConstant::Int32(0));
        let a = binary(&mut b, IntBinOp::Add, x, one);
        let division = binary(&mut b, IntBinOp::DivS, x, zero);
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(20));
        let checked = b.emit1(
            TraceInst::IntBinaryChecked {
                op: IntBinOp::Add,
                lhs: x,
                rhs: one,
                exit,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        b.runtime(
            TraceLocation::new(FuncId(0), BytecodePc(11)),
            BytecodePc(12),
            false,
        );
        let b_value = binary(&mut b, IntBinOp::Add, x, one);
        let loads = [0, 0].map(|r| {
            b.emit1(
                TraceInst::LoadFrameSlot {
                    slot: FrameSlot::General(Reg(r)),
                },
                TraceType::Int32,
                TraceRep::Int32,
            )
        });
        for (i, value) in [a, division, checked, b_value, loads[0], loads[1]]
            .into_iter()
            .enumerate()
        {
            b.write_slot(FrameSlot::General(Reg(i as u8)), value);
        }
        b.set_terminator(TraceTerminator::LoopBack);
        let mut trace = b.finish().unwrap();
        TraceOptimize::new()
            .with_pass(GlobalValueNumbering)
            .with_pass(LoopInvariantCodeMotion)
            .with_pass(PartialRedundancyElimination)
            .optimize_trace(&mut trace)
            .unwrap();
        assert!(trace.preheader.is_empty());
        assert_ne!(trace.canonical_value(a), trace.canonical_value(b_value));
        assert_ne!(
            trace.canonical_value(loads[0]),
            trace.canonical_value(loads[1])
        );
        assert!(trace.nodes.iter().any(|n| matches!(
            n.kind,
            TraceInst::IntBinary {
                op: IntBinOp::DivS,
                ..
            }
        )));
        assert!(
            trace
                .nodes
                .iter()
                .any(|n| matches!(n.kind, TraceInst::IntBinaryChecked { .. }))
        );
    }

    #[test]
    fn licm_does_not_speculate_trapping_or_checked_operations() {
        let mut b = builder(TraceKind::Loop);
        let x = b.constant(TraceConstant::Int32(1));
        let zero = b.constant(TraceConstant::Int32(0));
        binary(&mut b, IntBinOp::DivS, x, zero);
        binary(&mut b, IntBinOp::RemS, x, zero);
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(20));
        b.emit1(
            TraceInst::IntBinaryChecked {
                op: IntBinOp::Add,
                lhs: x,
                rhs: zero,
                exit,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        b.set_terminator(TraceTerminator::LoopBack);
        let mut trace = b.finish().unwrap();
        TraceOptimize::new()
            .with_pass(LoopInvariantCodeMotion)
            .optimize_trace(&mut trace)
            .unwrap();
        assert!(trace.preheader.is_empty());
    }

    #[test]
    fn pre_requires_available_backedge_expression_and_a_loop() {
        let mut trace = loop_trace(false);
        // With no loop edge there is nowhere to reuse a previous computation.
        trace.anchor.kind = TraceKind::Side;
        let before = trace.values.len();
        assert!(!PartialRedundancyElimination.optimize_trace(&mut trace));
        assert_eq!(trace.values.len(), before);
        let mut b = builder(TraceKind::Loop);
        let initial = b.constant(TraceConstant::Int32(0));
        let phi = b.add_loop_phi(
            FrameSlot::General(Reg(0)),
            initial,
            TraceType::Int32,
            TraceRep::Int32,
        );
        let one = b.constant(TraceConstant::Int32(1));
        let next = binary(&mut b, IntBinOp::Add, phi, one);
        b.set_loop_backedge(phi, next).unwrap();
        b.set_terminator(TraceTerminator::LoopBack);
        let mut trace = b.finish().unwrap();
        assert!(!PartialRedundancyElimination.optimize_trace(&mut trace));
        assert!(trace.preheader.is_empty());
    }

    #[test]
    fn verifier_rejects_preheader_phi_uses_effects_and_late_initializers() {
        let trace = loop_trace(false);
        let id = trace
            .nodes
            .iter()
            .position(|n| {
                matches!(n.kind, TraceInst::IntBinary {
            op: IntBinOp::Mul, lhs, .. } if lhs == trace.loop_phis[0].value)
            })
            .unwrap();
        let mut invalid = trace.clone();
        invalid.preheader.push(id);
        assert!(verify_trace(&invalid).is_err());
        let mut invalid = trace.clone();
        invalid.loop_phis[0].initial = invalid.nodes[id].results[0];
        assert!(verify_trace(&invalid).is_err());
        let mut invalid = trace;
        let guard = invalid
            .nodes
            .iter()
            .position(|n| n.kind.exit().is_some())
            .unwrap();
        invalid.preheader.push(guard);
        assert!(verify_trace(&invalid).is_err());
    }
}
