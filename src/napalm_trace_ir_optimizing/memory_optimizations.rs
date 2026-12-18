//! Architectural-memory value forwarding for Trace IR.
//!
//! Heap accesses are handled by `LoadStorePRE` in `advanced.rs`. This pass covers
//! VM frame slots and lifetime-stable absolute Value slots, whose aliasing rules
//! are much simpler and therefore permit stronger forwarding.

use crate::napalm_arena::ScratchVec as Vec;
use super::*;
use crate::napalm_arena::{ScratchSmallMap as SmallMap, ScratchSmallSet as SmallSet};

fn execution_order(trace: &Trace) -> Vec<usize> {
    let preheader = PreheaderMask::new(trace);
    trace
        .preheader
        .iter()
        .copied()
        .chain((0..trace.nodes.len()).filter(|id| !preheader.contains(id)))
        .collect()
}

#[inline]
fn replace_result(trace: &mut Trace, node: usize, value: TraceValueId) {
    let Some(&result) = trace.nodes[node].results.first() else {
        return;
    };
    alias_value(trace, result, value);
    trace.nodes[node].kind = TraceInst::Nop;
}

/// Forward synchronized architectural loads within one runtime epoch.
///
/// Rules:
/// - a `CommitFrameSlot` establishes the exact value subsequently visible from
///   that slot for the same representation;
/// - a `StoreAbsoluteValue` establishes the exact value at that stable address;
/// - `Runtime` and `RuntimeCall` invalidate both maps because runtime code may
///   mutate registers, globals, module state, or switch the active frame;
/// - `ReactiveFieldWritten` / `ReactiveNative` invalidate the absolute map: they change the VM's
///   reactive hit epoch, which computed-hit fast paths read as an absolute slot;
/// - heap stores do not alias either namespace.
#[derive(Default)]
pub struct ArchitecturalLoadForwarding;

impl TraceOptimization for ArchitecturalLoadForwarding {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        let mut frames = SmallMap::<(FrameSlot, TraceRep), TraceValueId>::default();
        let mut absolute = SmallMap::<u64, TraceValueId>::default();
        let mut changed = false;

        // A preheader fact reaches the top of every iteration only if the
        // body never writes that slot/address: the body's writes follow their
        // consumers in this linear order but precede them on the next
        // iteration. (The verifier keeps frame/absolute accesses out of the
        // preheader today; this keeps the walk correct if that changes.)
        let preheader = PreheaderMask::new(trace);
        let looping = !preheader.is_empty() && matches!(trace.terminator, TraceTerminator::LoopBack);
        let mut body_barrier = false;
        let mut body_absolute_barrier = false;
        let mut body_slots = SmallSet::<FrameSlot>::default();
        let mut body_addresses = SmallSet::<u64>::default();
        if looping {
            for node in trace.nodes.iter().filter(|node| !preheader.contains(&node.id)) {
                match &node.kind {
                    TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } => body_barrier = true,
                    TraceInst::ReactiveFieldWritten { .. } | TraceInst::ReactiveNative { .. } => body_absolute_barrier = true,
                    TraceInst::CommitFrameSlot { slot, .. } => { body_slots.insert(*slot); }
                    TraceInst::StoreAbsoluteValue { address, .. } => { body_addresses.insert(*address); }
                    _ => {}
                }
            }
        }
        let mut in_body = preheader.is_empty();

        for id in execution_order(trace) {
            if !in_body && !preheader.contains(&id) {
                in_body = true;
                if looping {
                    if body_barrier {
                        frames.clear();
                        absolute.clear();
                    } else {
                        frames.retain(|(slot, _), _| !body_slots.contains(slot));
                        if body_absolute_barrier {
                            absolute.clear();
                        } else {
                            absolute.retain(|address, _| !body_addresses.contains(address));
                        }
                    }
                }
            }
            let kind = trace.nodes[id].kind.clone();
            match kind {
                TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } => {
                    frames.clear();
                    absolute.clear();
                }
                TraceInst::ReactiveFieldWritten { .. } | TraceInst::ReactiveNative { .. } => absolute.clear(),
                TraceInst::CommitFrameSlot { slot, value } => {
                    let value = trace.canonical_value(value);
                    frames.retain(|(known_slot, _), _| *known_slot != slot);
                    if let Some(rep) = trace.value(value).map(|value| value.rep) {
                        frames.insert((slot, rep), value);
                    }
                }
                TraceInst::LoadFrameSlot { slot } => {
                    let Some(&result) = trace.nodes[id].results.first() else {
                        continue;
                    };
                    let Some(rep) = trace.value(result).map(|value| value.rep) else {
                        continue;
                    };
                    if let Some(&known) = frames.get(&(slot, rep)) {
                        replace_result(trace, id, known);
                        trace.stats.forwarded_loads += 1;
                        changed = true;
                    } else {
                        frames.insert((slot, rep), result);
                    }
                }
                TraceInst::StoreAbsoluteValue { address, value } => {
                    absolute.insert(address, trace.canonical_value(value));
                }
                TraceInst::LoadAbsoluteValue { address } => {
                    let Some(&result) = trace.nodes[id].results.first() else {
                        continue;
                    };
                    if let Some(&known) = absolute.get(&address) {
                        if trace.value(known).map(|value| value.rep)
                            == trace.value(result).map(|value| value.rep)
                        {
                            replace_result(trace, id, known);
                            trace.stats.forwarded_loads += 1;
                            changed = true;
                        }
                    } else {
                        absolute.insert(address, result);
                    }
                }
                _ => {}
            }
        }

        changed
    }
}


/// Loop-carried module variables live in loop phis, like registers.
///
/// A loop that reads and writes an absolute VM slot (a module or static
/// variable) otherwise loads, unboxes, reboxes and stores it every iteration.
/// Here the slot's value becomes a `LoopTemporary` phi: one load in the
/// preheader, its stores become the phi's backedge and its loads the current
/// value, and every exit of the body writes the value current at that exit
/// back to the slot (`SideExit::absolute_writes`). The final representation
/// promotion then unboxes the phi like any Num loop variable.
///
/// Requirements: a loop-back trace without runtime calls (they may read or
/// write module state); no store to the slot in the preheader; every body
/// exit sees one value of the slot (an exit shared by guards on both sides of
/// a store has two); no entry exit (taken before the loop starts, when the
/// phi does not exist) also serves the body.
#[derive(Default)]
pub struct AbsoluteSlotPromotion;

/// What promoting one slot changes.
struct SlotPromotion {
    address: u64,
    /// Body loads and the value current at each (`None`: the phi).
    loads: Vec<(usize, Option<TraceValueId>)>,
    stores: Vec<usize>,
    /// Value current at each exit the body takes.
    exits: SmallMap<SideExitId, Option<TraceValueId>>,
    backedge: TraceValueId,
}

fn slot_promotion(trace: &Trace, preheader: &PreheaderMask, entry_exits: &SmallSet<SideExitId>, address: u64) -> Option<SlotPromotion> {
    let mut plan = SlotPromotion { address, loads: Vec::new(), stores: Vec::new(), exits: SmallMap::default(), backedge: TraceValueId(0) };
    let mut current: Option<TraceValueId> = None;
    let mut see_exit = |plan: &mut SlotPromotion, exit: SideExitId, value: Option<TraceValueId>| -> bool {
        if entry_exits.contains(&exit) { return false; }
        match plan.exits.get(&exit) {
            Some(&seen) => seen == value,
            None => { plan.exits.insert(exit, value); true }
        }
    };
    for node in trace.nodes.iter().filter(|node| !preheader.contains(&node.id)) {
        match node.kind {
            TraceInst::LoadAbsoluteValue { address: a } if a == address => {
                plan.loads.push((node.id, current.map(|value| trace.canonical_value(value))));
            }
            TraceInst::StoreAbsoluteValue { address: a, value } if a == address => {
                plan.stores.push(node.id);
                current = Some(trace.canonical_value(value));
            }
            _ => {}
        }
        if let Some(exit) = node.kind.exit() {
            let value = current.map(|value| trace.canonical_value(value));
            if !see_exit(&mut plan, exit, value) { return None; }
        }
    }
    if let Some(exit) = trace.native_budget_exit {
        if !see_exit(&mut plan, exit, current) { return None; }
    }
    let backedge = current?;
    // Storing back what the iteration loaded at its start: the phi would feed
    // itself (no progress, rejected by the backend). Nothing to carry.
    if plan.loads.iter().any(|&(load, at)| at.is_none() && trace.nodes[load].results.first().map(|&r| trace.canonical_value(r)) == Some(backedge)) {
        return None;
    }
    plan.backedge = backedge;
    Some(plan)
}

impl TraceOptimization for AbsoluteSlotPromotion {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        if !matches!(trace.terminator, TraceTerminator::LoopBack)
            || trace.nodes.iter().any(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
        {
            return false;
        }
        let preheader = PreheaderMask::new(trace);
        // Exits taken before the loop starts (entry guards, hoisted checks).
        let mut entry_exits = SmallSet::<SideExitId>::default();
        for &id in &trace.preheader {
            if let Some(exit) = trace.nodes.get(id).and_then(|node| node.kind.exit()) { entry_exits.insert(exit); }
        }
        for phi in &trace.loop_phis {
            if let Some(exit) = phi.entry_exit { entry_exits.insert(exit); }
        }
        for value in &trace.values {
            if let TraceValueOrigin::GuardedEntry { exit, .. } = value.origin { entry_exits.insert(exit); }
        }
        let mut stored = SmallSet::<u64>::default();
        let mut stored_in_preheader = SmallSet::<u64>::default();
        for node in &trace.nodes {
            if let TraceInst::StoreAbsoluteValue { address, .. } = node.kind {
                if preheader.contains(&node.id) { stored_in_preheader.insert(address); } else { stored.insert(address); }
            }
        }
        let mut addresses: Vec<u64> = stored.iter().copied().filter(|address| !stored_in_preheader.contains(address)).collect();
        addresses.sort_unstable();
        let plans: Vec<SlotPromotion> = addresses.into_iter()
            .filter_map(|address| slot_promotion(trace, &preheader, &entry_exits, address))
            .collect();
        if plans.is_empty() { return false; }

        let source = trace.anchor.location;
        for plan in plans {
            // The slot's value on entry, read once before the loop.
            let node = trace.nodes.len();
            let initial = TraceValueId(trace.values.len() as u32);
            trace.values.push(TraceValue { id: initial, ty: TraceType::Any, rep: TraceRep::Tagged, origin: TraceValueOrigin::InstResult { node } });
            trace.nodes.push(TraceNode {
                id: node,
                kind: TraceInst::LoadAbsoluteValue { address: plan.address },
                results: smallvec::smallvec![initial],
                source,
            });
            trace.preheader.push(node);
            let phi = TraceValueId(trace.values.len() as u32);
            trace.values.push(TraceValue { id: phi, ty: TraceType::Any, rep: TraceRep::Tagged, origin: TraceValueOrigin::LoopTemporary });
            trace.loop_phis.push(LoopPhi { value: phi, initial, backedge: Some(plan.backedge), rep: TraceRep::Tagged, entry_exit: None });
            let current = |value: Option<TraceValueId>| value.unwrap_or(phi);
            for (exit, value) in plan.exits.iter() {
                trace.exits[exit.0 as usize].absolute_writes.push(AbsoluteWrite {
                    address: plan.address,
                    value: SnapshotValue::Value(current(*value)),
                });
            }
            for &store in &plan.stores {
                trace.nodes[store].kind = TraceInst::Nop;
            }
            for &(load, value) in &plan.loads {
                replace_result(trace, load, current(value));
            }
            trace.stats.promoted_absolute_slots += 1;
        }
        true
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum DeadStoreKey {
    Frame(FrameSlot),
    Absolute(u64),
}

#[inline]
fn dead_store_key(kind: &TraceInst) -> Option<DeadStoreKey> {
    match kind {
        TraceInst::CommitFrameSlot { slot, .. } => Some(DeadStoreKey::Frame(*slot)),
        TraceInst::StoreAbsoluteValue { address, .. } => Some(DeadStoreKey::Absolute(*address)),
        _ => None,
    }
}

/// Remove an earlier architectural store when it is overwritten before any
/// operation can observe it.
///
/// This pass intentionally limits classic store-over-store DSE to non-trapping
/// VM frame and absolute-value stores. Heap stores carry validation exits and GC
/// write barriers, so deleting the earlier heap store would also delete an
/// observable side exit/barrier. `LoadStorePRE` already removes the safe case of
/// a later *identical* heap store after the first store performed validation.
#[derive(Default)]
pub struct DeadStoreElimination;

impl TraceOptimization for DeadStoreElimination {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        let mut pending = SmallMap::<DeadStoreKey, usize>::default();
        let mut changed = false;

        for id in execution_order(trace) {
            let kind = trace.nodes[id].kind.clone();
            if matches!(kind, TraceInst::Nop) {
                continue;
            }

            // A side exit can expose architectural/global state to the
            // interpreter. Runtime and read-barrier boundaries are even stronger
            // observation points, so never move DSE facts across them.
            if kind.exit().is_some()
                || matches!(
                    kind,
                    TraceInst::Runtime { .. }
                        | TraceInst::RuntimeCall { .. }
                        | TraceInst::ReadBarrier { .. }
                )
            {
                pending.clear();
            }

            match &kind {
                TraceInst::LoadFrameSlot { slot } => {
                    pending.remove(&DeadStoreKey::Frame(*slot));
                }
                TraceInst::LoadAbsoluteValue { address } => {
                    pending.remove(&DeadStoreKey::Absolute(*address));
                }
                _ => {}
            }

            let Some(key) = dead_store_key(&kind) else {
                continue;
            };

            if let Some(previous) = pending.insert(key, id) {
                if !matches!(trace.nodes[previous].kind, TraceInst::Nop) {
                    trace.nodes[previous].kind = TraceInst::Nop;
                    trace.stats.eliminated_stores += 1;
                    changed = true;
                }
            }
        }

        changed
    }
}

/// Complete redundant-load elimination for the two memory namespaces modeled
/// by Trace IR: heap/container loads (`LoadStorePRE`, including loop-carried
/// reuse across the backedge) and architectural VM/global loads
/// (`ArchitecturalLoadForwarding`).
///
/// Both linear walks run preheader then body; facts cross the loop header only
/// when no body store can change them, so the pass is valid at any point of
/// the pipeline, including after guard/load hoisting has filled the preheader.
#[derive(Default)]
pub struct RedundantLoadElimination;

impl TraceOptimization for RedundantLoadElimination {
    fn optimize_trace(&mut self, trace: &mut Trace) -> bool {
        let mut heap = LoadStorePRE;
        let mut architectural = ArchitecturalLoadForwarding;
        let heap_changed = heap.optimize_trace(trace);
        let architectural_changed = architectural.optimize_trace(trace);
        heap_changed || architectural_changed
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;
    use super::*;
    use crate::napalm_bytecode::{BytecodePc, Reg};
    use crate::napalm_ir::{CmpKind, F64BinOp, FuncId};

    fn side_builder() -> TraceBuilder {
        TraceBuilder::new(
            TraceId(0),
            TraceAnchor {
                kind: TraceKind::Side,
                location: TraceLocation::new(FuncId(0), BytecodePc(0)),
            },
        )
    }

    /// A loop trace over module variable `address`: load, guard (exit
    /// `before`), add one, store, then a guard (exit `after`) on another
    /// register; optionally a runtime call; a watchdog exit; loop back.
    fn global_loop(address: u64, runtime: bool, shared: bool) -> (Trace, SideExitId, SideExitId, SideExitId) {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = TraceBuilder::new(TraceId(7), TraceAnchor { kind: TraceKind::Loop, location: anchor });
        let other = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Any, TraceRep::Tagged);
        let loaded = builder.emit1(TraceInst::LoadAbsoluteValue { address }, TraceType::Any, TraceRep::Tagged);
        let before = builder.add_side_exit(ExitReason::GuardNumber, BytecodePc(1));
        let raw = builder.emit1(TraceInst::GuardF64 { value: loaded, exit: before }, TraceType::F64, TraceRep::F64);
        let one = builder.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
        let sum = builder.emit1(TraceInst::F64Binary { op: F64BinOp::Add, lhs: raw, rhs: one }, TraceType::F64, TraceRep::F64);
        let boxed = builder.emit1(TraceInst::BoxF64 { value: sum }, TraceType::Num, TraceRep::Tagged);
        builder.emit0(TraceInst::StoreAbsoluteValue { address, value: boxed });
        let after = if shared { before } else { builder.add_side_exit(ExitReason::GuardNumber, BytecodePc(2)) };
        builder.emit1(TraceInst::GuardF64 { value: other, exit: after }, TraceType::F64, TraceRep::F64);
        if runtime {
            builder.runtime(TraceLocation::new(FuncId(0), BytecodePc(3)), BytecodePc(4), false);
        }
        let budget = builder.add_native_budget_exit(BytecodePc(0));
        builder.set_terminator(TraceTerminator::LoopBack);
        (builder.finish().expect("valid global loop"), before, after, budget)
    }

    fn absolute_write(trace: &Trace, exit: SideExitId) -> Option<TraceValueId> {
        trace.exits[exit.0 as usize].absolute_writes.iter().find_map(|write| match write.value {
            SnapshotValue::Value(value) => Some(trace.canonical_value(value)),
            _ => None,
        })
    }

    #[test]
    fn absolute_slot_promotion_carries_a_module_variable_in_a_phi() {
        let (mut trace, before, after, budget) = global_loop(0x3000, false, false);
        Optimize::new().with_pass(AbsoluteSlotPromotion).optimize_trace(&mut trace).unwrap();
        verify_trace(&trace).unwrap();
        assert_eq!(trace.stats.promoted_absolute_slots, 1);
        let phi = trace.loop_phis.iter().find(|phi| matches!(trace.value(phi.value).map(|v| &v.origin), Some(TraceValueOrigin::LoopTemporary)))
            .expect("module variable phi");
        // The body no longer touches the slot; the preheader reads it once.
        let preheader = PreheaderMask::new(&trace);
        for node in &trace.nodes {
            let slot_access = matches!(node.kind, TraceInst::LoadAbsoluteValue { .. } | TraceInst::StoreAbsoluteValue { .. });
            assert!(!slot_access || preheader.contains(&node.id), "body access {:?}", node.kind);
        }
        // Each exit writes the value current there: the phi before the
        // store, the stored value after it and at the end of the iteration.
        let stored = trace.canonical_value(phi.backedge.unwrap());
        assert_eq!(absolute_write(&trace, before), Some(phi.value));
        assert_eq!(absolute_write(&trace, after), Some(stored));
        assert_eq!(absolute_write(&trace, budget), Some(stored));
    }

    #[test]
    fn absolute_slot_promotion_unboxes_the_phi_in_the_full_pipeline() {
        let (mut trace, _, _, budget) = global_loop(0x3000, false, false);
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut trace).unwrap();
        verify_trace(&trace).unwrap();
        assert_eq!(trace.stats.promoted_absolute_slots, 1);
        assert!(trace.stats.promoted_f64_loop_phis >= 1, "{:?}", trace.stats);
        // The watchdog exit boxes the raw value itself (no per-iteration box).
        let written = absolute_write(&trace, budget).expect("watchdog writes the slot");
        assert_eq!(trace.value(written).map(|value| value.rep), Some(TraceRep::F64));
        assert!(!trace.nodes.iter().any(|node| matches!(node.kind, TraceInst::BoxF64 { .. })), "box left in the loop");
    }

    /// A read of the variable after its store (`s = ...; if (s > k)`) is
    /// forwarded from the stored box; unboxing the phi then kills that box.
    /// Every intermediate trace must still verify (the dead alias goes too).
    #[test]
    fn absolute_slot_promotion_survives_box_removal_after_a_forwarded_read() {
        let address = 0x3000;
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = TraceBuilder::new(TraceId(8), TraceAnchor { kind: TraceKind::Loop, location: anchor });
        let loaded = builder.emit1(TraceInst::LoadAbsoluteValue { address }, TraceType::Any, TraceRep::Tagged);
        let exit = builder.add_side_exit(ExitReason::GuardNumber, BytecodePc(1));
        let raw = builder.emit1(TraceInst::GuardF64 { value: loaded, exit }, TraceType::F64, TraceRep::F64);
        let one = builder.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
        let sum = builder.emit1(TraceInst::F64Binary { op: F64BinOp::Add, lhs: raw, rhs: one }, TraceType::F64, TraceRep::F64);
        let boxed = builder.emit1(TraceInst::BoxF64 { value: sum }, TraceType::Num, TraceRep::Tagged);
        builder.emit0(TraceInst::StoreAbsoluteValue { address, value: boxed });
        let reread = builder.emit1(TraceInst::LoadAbsoluteValue { address }, TraceType::Any, TraceRep::Tagged);
        let check = builder.add_side_exit(ExitReason::GuardNumber, BytecodePc(2));
        let again = builder.emit1(TraceInst::GuardF64 { value: reread, exit: check }, TraceType::F64, TraceRep::F64);
        let limit = builder.constant(TraceConstant::F64Bits(5000.0f64.to_bits()));
        let below = builder.emit1(TraceInst::F64Compare { op: CmpKind::Lt, lhs: again, rhs: limit }, TraceType::Bool, TraceRep::Bool);
        let stop = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(3));
        builder.emit0(TraceInst::GuardTruthy { value: below, exit: stop });
        builder.add_native_budget_exit(BytecodePc(0));
        builder.set_terminator(TraceTerminator::LoopBack);
        let mut trace = builder.finish().expect("valid loop");
        crate::napalm_trace_ir_optimizing::optimization_passes()
            .verify_after_each_pass(true)
            .optimize_trace(&mut trace)
            .unwrap();
        assert_eq!(trace.stats.promoted_absolute_slots, 1);
        assert!(trace.stats.promoted_f64_loop_phis >= 1, "{:?}", trace.stats);
    }

    #[test]
    fn absolute_slot_promotion_needs_no_runtime_call_and_one_value_per_exit() {
        for (runtime, shared) in [(true, false), (false, true)] {
            let (mut trace, ..) = global_loop(0x3000, runtime, shared);
            Optimize::new().with_pass(AbsoluteSlotPromotion).optimize_trace(&mut trace).unwrap();
            assert_eq!(trace.stats.promoted_absolute_slots, 0, "runtime {runtime}, shared exit {shared}");
            assert!(trace.exits.iter().all(|exit| exit.absolute_writes.is_empty()));
        }
    }

    #[test]
    fn forwards_frame_and_absolute_loads_but_not_across_runtime() {
        let mut builder = side_builder();
        let slot = FrameSlot::General(Reg(0));
        let value = builder.constant(TraceConstant::NumBits(3.0f64.to_bits()));
        builder.emit0(TraceInst::CommitFrameSlot { slot, value });
        let frame = builder.emit1(
            TraceInst::LoadFrameSlot { slot },
            TraceType::Num,
            TraceRep::Tagged,
        );

        let address = 0x1000;
        builder.emit0(TraceInst::StoreAbsoluteValue { address, value });
        let absolute = builder.emit1(
            TraceInst::LoadAbsoluteValue { address },
            TraceType::Any,
            TraceRep::Tagged,
        );

        builder.runtime(
            TraceLocation::new(FuncId(0), BytecodePc(1)),
            BytecodePc(2),
            false,
        );
        let after_runtime = builder.emit1(
            TraceInst::LoadAbsoluteValue { address },
            TraceType::Any,
            TraceRep::Tagged,
        );
        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(3));
        builder.emit0(TraceInst::GuardEq {
            lhs: after_runtime,
            rhs: after_runtime,
            exit,
        });
        builder.set_terminator(TraceTerminator::Exit(exit));
        let mut trace = builder.finish().unwrap();

        Optimize::new()
            .with_pass(ArchitecturalLoadForwarding)
            .optimize_trace(&mut trace)
            .unwrap();

        assert_eq!(trace.canonical_value(frame), value);
        assert_eq!(trace.canonical_value(absolute), value);
        assert_eq!(trace.canonical_value(after_runtime), after_runtime);
        assert_eq!(trace.stats.forwarded_loads, 2);
    }

    #[test]
    fn eliminates_overwritten_architectural_stores_before_observation() {
        let mut builder = side_builder();
        let slot = FrameSlot::General(Reg(0));
        let first = builder.constant(TraceConstant::NumBits(1.0f64.to_bits()));
        let second = builder.constant(TraceConstant::NumBits(2.0f64.to_bits()));

        builder.emit0(TraceInst::CommitFrameSlot { slot, value: first });
        let one = builder.constant(TraceConstant::Int32(1));
        let two = builder.constant(TraceConstant::Int32(2));
        builder.emit1(
            TraceInst::IntBinary {
                op: crate::napalm_ir::IntBinOp::Add,
                lhs: one,
                rhs: two,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        builder.emit0(TraceInst::CommitFrameSlot { slot, value: second });

        let address = 0x2000;
        builder.emit0(TraceInst::StoreAbsoluteValue { address, value: first });
        builder.emit0(TraceInst::StoreAbsoluteValue { address, value: second });

        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(4));
        builder.set_terminator(TraceTerminator::Exit(exit));
        let mut trace = builder.finish().unwrap();

        Optimize::new()
            .with_pass(DeadStoreElimination)
            .optimize_trace(&mut trace)
            .unwrap();

        assert!(matches!(trace.nodes[0].kind, TraceInst::Nop));
        assert!(matches!(trace.nodes[2].kind, TraceInst::CommitFrameSlot { .. }));
        assert!(matches!(trace.nodes[3].kind, TraceInst::Nop));
        assert!(matches!(trace.nodes[4].kind, TraceInst::StoreAbsoluteValue { .. }));
        assert_eq!(trace.stats.eliminated_stores, 2);
    }

    #[test]
    fn dead_store_elimination_stops_at_side_exits_and_reads() {
        let mut builder = side_builder();
        let slot = FrameSlot::General(Reg(0));
        let first = builder.constant(TraceConstant::NumBits(1.0f64.to_bits()));
        let second = builder.constant(TraceConstant::NumBits(2.0f64.to_bits()));

        builder.emit0(TraceInst::CommitFrameSlot { slot, value: first });
        let guard_exit = builder.add_side_exit(ExitReason::GuardTruthy, BytecodePc(1));
        let truth = builder.constant(TraceConstant::Bool(true));
        builder.emit0(TraceInst::GuardTruthy {
            value: truth,
            exit: guard_exit,
        });
        builder.emit0(TraceInst::CommitFrameSlot { slot, value: second });
        builder.emit1(
            TraceInst::LoadFrameSlot { slot },
            TraceType::Any,
            TraceRep::Tagged,
        );
        builder.emit0(TraceInst::CommitFrameSlot { slot, value: first });

        let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(5));
        builder.set_terminator(TraceTerminator::Exit(exit));
        let mut trace = builder.finish().unwrap();

        Optimize::new()
            .with_pass(DeadStoreElimination)
            .optimize_trace(&mut trace)
            .unwrap();

        assert!(matches!(trace.nodes[0].kind, TraceInst::CommitFrameSlot { .. }));
        assert!(matches!(trace.nodes[1].kind, TraceInst::GuardTruthy { .. }));
        assert!(matches!(trace.nodes[2].kind, TraceInst::CommitFrameSlot { .. }));
        assert!(matches!(trace.nodes[3].kind, TraceInst::LoadFrameSlot { .. }));
        assert!(matches!(trace.nodes[4].kind, TraceInst::CommitFrameSlot { .. }));
        assert_eq!(trace.stats.eliminated_stores, 0);
    }

}
