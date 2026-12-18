//! Trace IR -> LIR lowering, shared by both native tiers of the tracing JIT
//! (Cranelift through `napalm_lir::cranelift`, LLVM through
//! `napalm_lir::llvm`). One trace, or a trace-tree region of several member
//! traces, becomes one LIR function `(activation, links) -> result code`.

use crate::{napalm_arena::{ScratchVec as Vec, ScratchMap as HashMap, ScratchSet as HashSet, ScratchSmallMap as SmallMap, ScratchSmallMap16 as SmallMap16, ScratchSmallSet as SmallSet, ScratchSmallSet16 as SmallSet16}};
use super::*;
use crate::napalm_lir::{
    self as lir, Block, BlockArg, FloatCC, FunctionBuilder, IntCC, MemFlagsData, SigRef, Type as ClifType, Value,
    Variable, types,
};
pub(crate) struct CraneliftTraceCompiler<'a> {
    trace: &'a Trace,
    options: &'a TracingJitOptions,
    exit_plans: std::vec::Vec<CompiledExitPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum ForwardedHeapLocation {
    Field { entry: Value, slot: u32 },
    Cell { entry: Value },
    Indexed { entry: Value, index: Value },
    ShapedMap { entry: Value, slot: u32 },
}

/// An unordered pair of identity roots, as a proof key.
fn identity_pair(a: TraceValueId, b: TraceValueId) -> (TraceValueId, TraceValueId) {
    if a.0 < b.0 { (a, b) } else { (b, a) }
}

impl ForwardedHeapLocation {
    fn entry(&self) -> Value {
        match *self {
            Self::Field { entry, .. } | Self::Cell { entry } | Self::Indexed { entry, .. } | Self::ShapedMap { entry, .. } => entry,
        }
    }

    /// A write to `write` may change this location. Distinct physical slots
    /// are distinct even through two values naming the same object, and a
    /// heap kind guard separates kinds within an epoch; distinct entry values
    /// alone never prove distinct objects.
    fn may_alias(&self, write: &Self) -> bool {
        match (self, write) {
            (Self::Field { slot: a, .. }, Self::Field { slot: b, .. })
            | (Self::ShapedMap { slot: a, .. }, Self::ShapedMap { slot: b, .. }) => a == b,
            (Self::Cell { .. }, Self::Cell { .. }) | (Self::Indexed { .. }, Self::Indexed { .. }) => true,
            _ => false,
        }
    }
}

/// A heap access family: a verified heap kind and physical slot. Two
/// accesses of one family through different objects never overlap.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum IdentityAccess {
    Instance(u32),
    ShapedMap(u32),
    Cell,
    List,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SeenIdentityAccess {
    root: TraceValueId,
    entry: Value,
    writes: bool,
}

/// A proven inequality of two invariant heap handles in one epoch, with an
/// alias scope per handle: accesses through one are disjoint from the other's.
#[derive(Clone, Copy, Debug)]
pub(crate) struct IdentityDisjointProof {
    a: TraceValueId,
    b: TraceValueId,
    epoch: u64,
    a_scope: u32,
    b_scope: u32,
}

pub(crate) struct CraneliftLoweringState<'a, 'p> {
    builder: FunctionBuilder<'a>,
    trace: &'p Trace,
    activation: Value,
    /// Per-trace child-link table passed directly by the native dispatcher.
    /// Keeping it in SSA removes a TraceActivation store/load on every stitched edge.
    current_links: Value,
    pointer_type: ClifType,
    runtime_signature: SigRef,
    factory_probe_signature: SigRef,
    factory_commit_signature: SigRef,
    heap_barrier_signature: SigRef,
    /// `TraceActivation::list_push`: (runtime, list, value, entry, object) -> status.
    list_push_signature: SigRef,
    /// `TraceActivation::new_object`: (runtime, tag, id, count, values) -> object.
    new_object_signature: SigRef,
    /// `TraceActivation::reactive_field`: (runtime, object, slot, mode, old).
    reactive_field_signature: SigRef,
    /// `TraceActivation::reactive_probe`: (runtime, object, cache slot) -> status.
    reactive_probe_signature: SigRef,
    /// `TraceActivation::reactive_commit`: (runtime, object, cache slot, value, deps, count).
    reactive_commit_signature: SigRef,
    /// `TraceActivation::reactive_native`: (runtime, code) -> word.
    reactive_native_signature: SigRef,
    /// Direct CLIF references to JITModule-imported scalar helpers.
    scalar_helper_refs: SmallMap16<usize, lir::FuncRef>,
    values: &'p mut [Option<Value>],
    /// Current moving-object address for a GuardHeapObject result. Valid only
    /// until the next full runtime/GC epoch. This is a backend-local lowering
    /// cache, not a Trace IR optimization pass.
    heap_addresses: &'p mut [Option<Value>],
    /// Dominating kind/liveness proofs for tagged operands within a GC epoch.
    /// Metadata is reloaded separately because promise state can change.
    heap_entries: SmallMap<(TraceValueId, u32), (Value, Value)>,
    /// Generic epoch-local proof that a tagged TraceValue is a live heap handle.
    /// This sits below kind-specific proofs so GuardClass/IsInstance/GuardHeapObject
    /// can share the expensive tag -> handle -> chunk -> entry -> liveness chain.
    heap_live_entries: SmallMap<TraceValueId, (Value, Value)>,
    /// Epoch-local sidecar field cache. These fields are immutable for native
    /// operations that do not cross a full runtime boundary; list/map structural
    /// mutations go through Runtime and therefore invalidate the cache.
    heap_data: SmallMap<Value, Value>,
    heap_len: SmallMap<Value, Value>,
    heap_metadata: SmallMap<Value, Value>,
    heap_receiver_class: SmallMap<Value, Value>,
    /// Successful normalized list indices. Native element stores preserve length;
    /// all runtime calls invalidate these facts, including non-GC leaf calls.
    list_indices: SmallMap<(TraceValueId, TraceValueId), Value>,
    list_lengths: SmallMap<TraceValueId, TraceValueId>,
    /// Pure numeric bounds facts already proven in this trace. These are keyed by
    /// canonical SSA values, so duplicate GuardBounds nodes can disappear even if
    /// an earlier Trace IR pass failed to CSE them.
    bounds_proofs: HashSet<(TraceValueId, TraceValueId)>,
    /// Constant-index bounds facts over one epoch-local length SSA value.
    /// Repeated fixed field/shape slot accesses therefore pay the guard once.
    constant_index_proofs: SmallSet16<(Value, u32)>,
    /// Typed shape proofs are valid until a runtime/GC epoch boundary. Native
    /// shaped stores update existing slots only, so they preserve the shape.
    map_shape_proofs: SmallSet16<(TraceValueId, u32)>,
    /// Canonical property-key content proofs. This is intentionally keyed by SSA
    /// value plus bytes, not by the recyclable heap handle.
    string_key_proofs: SmallSet16<(TraceValueId, Vec<u8>)>,
    /// Shared cold stubs for exits whose snapshots contain no dynamic SSA values.
    /// The current watchdog SSA value is part of the key so preheader and loop-body
    /// exits never accidentally share different native-iteration accounting.
    shared_constant_exit_blocks: HashMap<(u32, Option<Value>), Block>,
    /// Alias-safe load forwarding. Every heap store kills all old heap load facts
    /// before publishing its own exact location.
    forwarded_heap_loads: SmallMap<ForwardedHeapLocation, Value>,
    /// Absolute VM slots have stable, exact addresses and can therefore be
    /// forwarded precisely until a full runtime boundary.
    forwarded_absolute_loads: SmallMap<u64, Value>,
    /// Dense compile-time map from a VM-local raw word to the slot that the
    /// dispatcher will expose through TraceActivation::vm_bindings.
    vm_binding_slots: VmBindingSlots,
    vm_binding_values: SmallMap<u32, Value>,
    vm_bindings_base: Option<Value>,
    /// TraceActivation fields that are invariant for one native entry. Caching
    /// them explicitly keeps indirect-call and sidecar plumbing out of hot loops
    /// even when backend alias analysis must conservatively forget loads across
    /// calls. `heap_chunks_base` is epoch-local and is invalidated after any full
    /// runtime/GC boundary because the chunk-pointer array may be refreshed.
    runtime_context: Option<Value>,
    execute_callee: Option<Value>,
    heap_barrier_callee: Option<Value>,
    list_push_callee: Option<Value>,
    reactive_field_callee: Option<Value>,
    heap_chunks_base: Option<Value>,
    method_epoch_value: Option<Value>,
    exit_plans: &'p [CompiledExitPlan],
    /// Current loop budget block parameter. The manager derives completed native
    /// iterations from it only when a side exit is materialized.
    native_budget_remaining: Option<Value>,
    native_budget_initial: u32,
    /// Set while lowering a member of a trace-tree region.
    region: Option<CraneliftRegion>,
    /// Alias regions of the function's memory classes.
    memory: TraceMemory,
    /// Physical-slot alias regions, shared by every member of the function
    /// (one physical slot must never get two regions).
    slot_regions: rclite::Rc<std::cell::RefCell<HashMap<(bool, u32), u32>>>,
    /// Alias region of each absolute VM value slot, shared like slot_regions.
    absolute_regions: rclite::Rc<std::cell::RefCell<HashMap<u64, u32>>>,
    /// The member's profile (a guard runs once per entry in the preheader,
    /// once per iteration in the body).
    profile: Option<&'p TraceProfile>,
    in_preheader: bool,
    /// Lowering for the LLVM tier: emit facts only LLVM uses (`assume`) and
    /// speculative identity guards that buy alias scopes.
    for_llvm: bool,
    /// Identity proofs (alias scopes on heap accesses, precise store
    /// forwarding), kept apart across runtime/GC epochs: after a runtime
    /// call a handle can be recycled.
    identity_epoch: u64,
    active_identity_proofs: HashSet<(TraceValueId, TraceValueId)>,
    identity_proofs: Vec<IdentityDisjointProof>,
    seen_identity_accesses: HashMap<IdentityAccess, Vec<SeenIdentityAccess>>,
    entry_identity_roots: SmallMap<Value, TraceValueId>,
    /// Speculative inequality guards (`NAPALM_LLVM_NOALIAS_GUARDS=0` turns
    /// them off), at most 8 per epoch.
    speculative_noalias: bool,
    speculative_guards: usize,
}

/// The memory classes trace code accesses, as LIR alias regions (TBAA in the
/// LLVM tier, root regions in Cranelift). Distinct classes are distinct
/// storage: `TraceActivation` fields, register banks, the handle sidecars
/// (whose fields never overlap each other), GC payload (whose kinds a kind
/// guard separates), VM value vectors, profile counters, string bytes, the
/// relocation table and the link table. A generic class (`sidecar`, `heap`)
/// contains its specific children.
#[derive(Clone, Copy)]
pub(crate) struct TraceMemory {
    pub(crate) act: u32,
    pub(crate) reg: u32,
    pub(crate) sidecar: u32,
    pub(crate) sidecar_contract: u32,
    pub(crate) sidecar_address: u32,
    pub(crate) sidecar_kind: u32,
    pub(crate) sidecar_receiver_class: u32,
    pub(crate) sidecar_data: u32,
    pub(crate) sidecar_len: u32,
    pub(crate) sidecar_promise_value: u32,
    pub(crate) heap: u32,
    pub(crate) map: u32,
    pub(crate) instance: u32,
    pub(crate) list: u32,
    pub(crate) cell: u32,
    pub(crate) capture: u32,
    pub(crate) vm_value: u32,
    pub(crate) profile: u32,
    pub(crate) str: u32,
    pub(crate) binding: u32,
    pub(crate) links: u32,
    /// No member crosses a runtime/GC epoch or grows a List: string bytes
    /// and closure captures cannot change (or be recycled) while it runs.
    pub(crate) epoch_free: bool,
}

impl TraceMemory {
    fn declare(builder: &mut FunctionBuilder<'_>, epoch_free: bool) -> Self {
        let mut root = || builder.declare_alias_region(None);
        let (act, reg, sidecar, heap, vm_value, profile, str, binding, links) =
            (root(), root(), root(), root(), root(), root(), root(), root(), root());
        let mut child = |parent: u32| builder.declare_alias_region(Some(parent));
        Self {
            act, reg, sidecar, heap, vm_value, profile, str, binding, links,
            sidecar_contract: child(sidecar),
            sidecar_address: child(sidecar),
            sidecar_kind: child(sidecar),
            sidecar_receiver_class: child(sidecar),
            sidecar_data: child(sidecar),
            sidecar_len: child(sidecar),
            sidecar_promise_value: child(sidecar),
            map: child(heap),
            instance: child(heap),
            list: child(heap),
            cell: child(heap),
            capture: child(heap),
            epoch_free,
        }
    }
}

/// Whether `trace` may change heap metadata while it runs: a runtime/GC
/// boundary, or a native `list.push` (List length and element buffer).
fn trace_mutates_heap_metadata(trace: &Trace) -> bool {
    trace.nodes.iter().any(|node| matches!(
        node.kind,
        TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } | TraceInst::ReadBarrier { .. }
            | TraceInst::HeapListPush { .. }
    ))
}

#[inline]
pub(crate) fn trace_value_available_in_preheader(
    trace: &Trace,
    mut value: TraceValueId,
    preheader_nodes: &[bool],
) -> bool {
    for _ in 0..trace.values.len() {
        let Some(info) = trace.value(value) else { return false; };
        match &info.origin {
            TraceValueOrigin::EntrySlot { .. }
            | TraceValueOrigin::GuardedEntry { .. }
            | TraceValueOrigin::Constant(_) => return true,
            TraceValueOrigin::Alias(next) => value = *next,
            TraceValueOrigin::InstResult { node } => {
                return preheader_nodes.get(*node).copied().unwrap_or(false);
            }
            TraceValueOrigin::LoopPhi { .. } | TraceValueOrigin::LoopTemporary => return false,
        }
    }
    false
}

pub(crate) fn trace_inst_available_in_preheader(
    trace: &Trace,
    inst: &TraceInst,
    preheader_nodes: &[bool],
) -> bool {
    let mut inst = inst.clone();
    let mut available = true;
    inst.visit_operands(|value| {
        if available && !trace_value_available_in_preheader(trace, *value, preheader_nodes) {
            available = false;
        }
    });
    available
}

pub(crate) fn trace_exit_available_in_preheader(
    trace: &Trace,
    exit: SideExitId,
    preheader_nodes: &[bool],
) -> bool {
    let Some(exit) = trace.exits.get(exit.0 as usize) else { return false; };
    let mut available = true;
    exit.for_each_value(|value| {
        available &= trace_value_available_in_preheader(trace, value, preheader_nodes);
    });
    available
}

pub(crate) fn push_vm_binding(
    words: &mut std::vec::Vec<u64>,
    keys: &mut std::vec::Vec<VmBindingKey>,
    slots: &mut VmBindingSlots,
    key: VmBindingKey,
) {
    if slots.contains_key(&key) {
        return;
    }
    let slot = words.len() as u32;
    words.push(key.raw);
    keys.push(key);
    slots.insert(key, slot);
}

/// Collect every recording-time value whose physical representation belongs to
/// one Interpreter. Native code receives only the resulting slot numbers. The
/// category is part of the key even when two bindings currently contain the same
/// raw word; future per-VM rebinding is allowed to resolve them differently.
pub(crate) fn collect_vm_bindings(
    trace: &Trace,
) -> (Box<[u64]>, Box<[VmBindingKey]>, VmBindingSlots) {
    let mut words = std::vec::Vec::new();
    let mut keys = std::vec::Vec::new();
    let mut slots = VmBindingSlots::default();
    let mut add = |kind: VmBindingKind, raw: u64| {
        push_vm_binding(
            &mut words,
            &mut keys,
            &mut slots,
            VmBindingKey::new(kind, raw),
        )
    };

    for value in &trace.values {
        if let TraceValueOrigin::Constant(TraceConstant::StableTagged(word)) = &value.origin {
            add(VmBindingKind::StableTagged, *word);
        }
    }
    for exit in &trace.exits {
        for frame in &exit.frames {
            for write in &frame.writes {
                if let SnapshotValue::Constant(TraceConstant::StableTagged(word)) = write.value {
                    add(VmBindingKind::StableTagged, word);
                }
            }
        }
        for object in &exit.virtuals {
            let (kind, raw) = object_kind_binding(object.kind);
            add(kind, raw);
        }
        for write in &exit.absolute_writes {
            add(VmBindingKind::ValueAddress, write.address);
            if let SnapshotValue::Constant(TraceConstant::StableTagged(word)) = write.value {
                add(VmBindingKind::StableTagged, word);
            }
        }
    }

    for node in &trace.nodes {
        use TraceInst::*;
        match &node.kind {
            NewObject { kind, .. } => {
                let (kind, raw) = object_kind_binding(*kind);
                add(kind, raw);
            }
            Runtime { direct_call: Some(call), .. } => {
                add(VmBindingKind::PreparedFunctionIndex, call.function_index as u64)
            }
            LoadAbsoluteValue { address } | StoreAbsoluteValue { address, .. } => {
                add(VmBindingKind::ValueAddress, *address)
            }
            IncrementProfileCounter { address } => {
                add(VmBindingKind::ProfileCounterAddress, *address)
            }
            IsInstanceObserved {
                expected_class,
                instance_classes,
                known_classes,
                ..
            } => {
                add(VmBindingKind::ClassKey, *expected_class);
                for &class in instance_classes { add(VmBindingKind::ClassKey, class); }
                for &class in known_classes { add(VmBindingKind::ClassKey, class); }
            }
            GuardClass { classes, .. } => {
                for &class in classes { add(VmBindingKind::ClassKey, class); }
            }
            GuardMethodEpoch { expected, .. } => add(VmBindingKind::MethodEpoch, *expected),
            GuardClosure { function_index, .. } => {
                add(VmBindingKind::PreparedFunctionIndex, *function_index as u64)
            }
            HeapLoadField { slot, .. } | HeapStoreField { slot, .. } | ReactiveFieldWritten { slot, .. } => {
                add(VmBindingKind::FieldSlot, *slot as u64)
            }
            ReactiveTrackField { slot, epoch_address, .. } => {
                add(VmBindingKind::FieldSlot, *slot as u64);
                add(VmBindingKind::ValueAddress, *epoch_address);
            }
            ReactiveComputedProbe { cache_slot, .. } | ReactiveComputedTrack { cache_slot, .. } => {
                add(VmBindingKind::FieldSlot, *cache_slot as u64)
            }
            ReactiveComputedCommit { cache_slot, deps, .. } => {
                add(VmBindingKind::FieldSlot, *cache_slot as u64);
                for dep in deps { add(VmBindingKind::FieldSlot, dep.slot as u64); }
            }
            HeapMapGetShaped { shape, slot, .. }
            | HeapMapSetShaped { shape, slot, .. } => {
                add(VmBindingKind::ShapeId, *shape as u64);
                add(VmBindingKind::DenseSlot, *slot as u64);
            }
            HeapMapGetPic { entries, .. } => {
                for entry in entries {
                    add(VmBindingKind::ShapeId, entry.shape as u64);
                    add(VmBindingKind::DenseSlot, entry.slot as u64);
                }
            }
            _ => {}
        }
    }
    // Last slot: placeholder for the worker-local profile counter address,
    // patched by `install_profile_counters` once the counters exist.
    add(VmBindingKind::ProfileCounters, 0);

    drop(add);
    (words.into_boxed_slice(), keys.into_boxed_slice(), slots)
}

impl<'a> CraneliftTraceCompiler<'a> {
    pub(crate) fn new(trace: &'a Trace, options: &'a TracingJitOptions) -> Result<Self, TracingJitError> {
        verify_trace(trace).map_err(|errors| {
            TracingJitError::TraceVerification(
                errors.into_iter().map(|error| error.to_string()).collect(),
            )
        })?;

        // A loop phi whose backedge canonicalizes to itself cannot make
        // architectural progress. Reject it before native code generation rather
        // than relying on the watchdog to discover a non-advancing loop at run
        // time. `install_loop_phis` normally never creates such a phi; this also
        // protects us from an optimizer accidentally collapsing the update.
        for phi in &trace.loop_phis {
            if let Some(backedge) = phi.backedge {
                if trace.canonical_value(backedge) == trace.canonical_value(phi.value) {
                    return Err(TracingJitError::CraneliftLowering {
                        trace: trace.id,
                        message: format!(
                            "loop phi {:?} has a self backedge and cannot make progress",
                            phi.value
                        ),
                    });
                }
            }
        }

        let mut exit_plans = std::vec::Vec::with_capacity(trace.exits.len());
        for exit in &trace.exits {
            exit_plans.push(CompiledExitPlan::from_exit(trace, exit)?);
        }

        Ok(Self {
            trace,
            options,
            exit_plans,
        })
    }

    pub(crate) fn compile(self, backend: &mut CraneliftBackend) -> Result<CompiledTrace, TracingJitError> {
        let trace_id = self.trace.id;
        let dispatcher = backend.dispatcher;
        let (mut vm_bindings, vm_binding_keys, vm_binding_slots) = collect_vm_bindings(self.trace);
        let profile = install_profile_counters(&mut vm_bindings, &vm_binding_keys, self.exit_plans.len());
        let member = CraneliftFunctionMember { trace: self.trace, exit_plans: &self.exit_plans, vm_binding_slots, profile: None };
        let (code_ptr, debug_text) = compile_trace_function(std::slice::from_ref(&member), self.options, backend)?;
        let entry: NativeTraceFn = unsafe { std::mem::transmute(code_ptr) };

        Ok(CompiledTrace {
            trace: self.trace.clone(),
            code_ptr,
            entry,
            dispatcher,
            vm_bindings,
            vm_binding_keys,
            exit_hits: std::vec![0; self.exit_plans.len()],
            side_trace_attempted: std::vec![false; self.exit_plans.len()],
            native_links: std::vec![u32::MAX; self.exit_plans.len()].into_boxed_slice(),
            root_trace: trace_id,
            tree_depth: 0,
            shared_trace: None,
            _shared_code: None,
            _shared_repository_owner: None,
            exits: self.exit_plans,
            short_exit_streak: 0,
            activations: 0,
            activation_iterations: 0,
            debug_text,
            tier_visits: 0,
            llvm: LlvmTierState::Cold,
            llvm_has_code: false,
            llvm_region_failed: false,
            profile,
        })
    }
}

/// One trace lowered into a Cranelift function: alone, or as a member of a
/// trace-tree region (see `compile_trace_function`).
pub(crate) struct CraneliftFunctionMember<'p> {
    pub(crate) trace: &'p Trace,
    pub(crate) exit_plans: &'p [CompiledExitPlan],
    /// Must match the member's installed VM-binding table slot for slot.
    pub(crate) vm_binding_slots: VmBindingSlots,
    /// Counts of the instrumented tier (LLVM tier only): branch weights.
    pub(crate) profile: Option<&'p TraceProfile>,
}

/// Region context of the member being lowered.
#[derive(Clone)]
pub(crate) struct CraneliftRegion {
    /// Start block of every member, by trace id.
    starts: HashMap<TraceId, Block>,
    /// `TraceActivation::tier_up_pending` (function entry block).
    tier_up: Value,
    /// `TraceActivation::trace_vm_bindings` (function entry block).
    binding_tables: Value,
    /// General frame slots whose architectural word lives in a Cranelift
    /// `Variable` for the whole region invocation: every slot an internal link
    /// writes. All reads and writes of such a slot use the variable (entry
    /// reads, LoadFrameSlot, link/exit writes, commits) and every return
    /// flushes all of them to the frame in `exit`, so the frame is exact
    /// whenever anything outside this function can observe it. In between
    /// nothing can: deferral requires that no member crosses a runtime/GC
    /// boundary, and General slots are words of the fiber's register stack,
    /// disjoint from the other banks. A link then stores nothing to memory and
    /// the child reads the parent's SSA values directly.
    /// `NAPALM_CRANELIFT_REGION_DEFER=0` disables it (A/B measurements).
    deferred: Vec<(FrameSlot, Variable)>,
    /// With deferred slots, every return jumps here (param: result code).
    exit: Option<Block>,
    /// Type-guarded entry reads of every member that internal links pass
    /// unboxed (see `CraneliftTypedEntry`).
    /// `NAPALM_CRANELIFT_REGION_TYPED=0` disables it (A/B measurements).
    typed: HashMap<TraceId, Vec<CraneliftTypedEntry>>,
}

/// An entry slot that a region member reads through a type guard
/// (`GuardedEntry` or a promoted loop phi's entry guard), passed unboxed by
/// internal links in the variable `value`.
///
/// A non-head member is entered only through internal links. A link that can
/// pass the value defines it and sets `known`, otherwise clears `known`; the
/// member guards the boxed word only when `known` is clear.
///
/// The head is also entered by the function entry. A merged flag there would
/// put control flow on the outer cycle's header, so the head only takes slots
/// that *every* internal link can pass (`known` is None): its region prologue
/// performs the guard on the function-entry edge alone.
#[derive(Clone)]
pub(crate) struct CraneliftTypedEntry {
    slot: FrameSlot,
    rep: TraceRep,
    exit: SideExitId,
    value: Variable,
    known: Option<Variable>,
}

/// What a link can pass for a child entry read as `rep` from `slot`: exactly
/// the value the child's guard would produce from the written word, when the
/// guard is statically certain to pass. Only words written as Tagged qualify.
#[derive(Clone, Copy)]
pub(crate) enum RegionPass {
    /// A trace value of `rep` (a box is looked through). `boxed`: the child
    /// sees it through a box, which canonicalizes NaN; an untouched slot is
    /// seen as the very same raw word.
    Value { value: TraceValueId, rep: TraceRep, boxed: bool },
    /// A reconstructible numeric constant (already valid for the child rep).
    Number(f64),
}

/// `(slot, rep, exit)` of every type-guarded entry read of `trace`.
pub(crate) fn region_typed_entry_slots(trace: &Trace) -> Vec<(FrameSlot, TraceRep, SideExitId)> {
    let entry_slot = |value: TraceValueId| {
        let value = trace.canonical_value(value);
        match trace.value(value).map(|info| &info.origin) {
            Some(TraceValueOrigin::EntrySlot { frame, slot }) if frame.0 == 0 => Some(*slot),
            _ => None,
        }
    };
    let guarded = trace.values.iter().filter_map(|info| match info.origin {
        TraceValueOrigin::GuardedEntry { value, exit } => entry_slot(value).map(|slot| (slot, info.rep, exit)),
        _ => None,
    });
    let phis = trace.loop_phis.iter().filter_map(|phi| {
        let exit = phi.entry_exit?;
        entry_slot(phi.initial).map(|slot| (slot, phi.rep, exit))
    });
    let mut slots = Vec::new();
    for entry in guarded.chain(phis) {
        if matches!(entry.1, TraceRep::F64 | TraceRep::Int32 | TraceRep::UInt32) && !slots.contains(&entry) {
            slots.push(entry);
        }
    }
    slots
}

pub(crate) fn trace_crosses_epoch(trace: &Trace) -> bool {
    trace.nodes.iter().any(|node| matches!(
        node.kind,
        TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } | TraceInst::ReadBarrier { .. }
    ))
}

/// See `RegionPass`; `plan` is an exit of `trace` linked to the child.
pub(crate) fn region_pass(trace: &Trace, plan: &CompiledExitPlan, slot: FrameSlot, rep: TraceRep) -> Option<RegionPass> {
    let Some(write) = plan.writes.iter().rev().find(|write| write.slot == slot) else {
        // An unwritten slot still holds the parent's entry word, unless a
        // runtime helper rewrote the frame meanwhile. If the parent already
        // guarded that word, its unboxed entry value is exactly what the
        // child's guard would produce, for compatible representations (a
        // UInt32 guard accepts -0.0, so it does not determine the F64 value).
        // Never the guard this exit belongs to: it failed, so the word is not
        // of its rep (and lowering it in the stub re-enters the stub). Whether
        // another guard ran before the exit is only known while lowering
        // (`pass_typed_entries`).
        if trace_crosses_epoch(trace) {
            return None;
        }
        return trace.values.iter().find_map(|info| {
            let TraceValueOrigin::GuardedEntry { value: source, exit } = info.origin else { return None; };
            if exit == plan.id {
                return None;
            }
            let source = trace.canonical_value(source);
            let reads_slot = matches!(
                trace.value(source).map(|source| &source.origin),
                Some(TraceValueOrigin::EntrySlot { frame, slot: read }) if frame.0 == 0 && *read == slot
            );
            let compatible = matches!(
                (info.rep, rep),
                (TraceRep::F64 | TraceRep::Int32, TraceRep::F64)
                    | (TraceRep::Int32, TraceRep::Int32)
                    | (TraceRep::UInt32, TraceRep::UInt32)
            );
            (reads_slot && compatible && trace.canonical_value(info.id) == info.id)
                .then_some(RegionPass::Value { value: info.id, rep: info.rep, boxed: false })
        });
    };
    if write.target_rep != TraceRep::Tagged {
        return None;
    }
    match write.source {
        ExitWriteSource::Virtual(_) => None,
        ExitWriteSource::Dynamic(index) => {
            let dynamic = plan.dynamic_values.get(index as usize)?;
            let mut value = trace.canonical_value(dynamic.value);
            if let Some(TraceValueOrigin::InstResult { node }) = trace.value(value).map(|info| &info.origin) {
                if let Some(TraceInst::BoxF64 { value: inner } | TraceInst::BoxInt32 { value: inner }
                    | TraceInst::BoxUInt32 { value: inner }) = trace.nodes.get(*node).map(|node| &node.kind)
                {
                    value = trace.canonical_value(*inner);
                }
            }
            let source = trace.value(value)?.rep;
            let compatible = matches!(
                (source, rep),
                (TraceRep::F64 | TraceRep::Int32 | TraceRep::UInt32, TraceRep::F64)
                    | (TraceRep::Int32, TraceRep::Int32)
                    | (TraceRep::UInt32, TraceRep::UInt32)
            );
            compatible.then_some(RegionPass::Value { value, rep: source, boxed: true })
        }
        ExitWriteSource::Constant(constant) => {
            let number = match constant {
                TraceConstant::Int32(value) => value as f64,
                TraceConstant::F64Bits(bits) => {
                    let value = f64::from_bits(bits);
                    if value.is_nan() { f64::from_bits(CANONICAL_NAN) } else { value }
                }
                TraceConstant::NumBits(bits) => word_num(RegisterWord(bits))?,
                _ => return None,
            };
            let representable = match rep {
                TraceRep::F64 => true,
                TraceRep::Int32 => number.to_bits() != (-0.0f64).to_bits() && number == (number as i32) as f64,
                TraceRep::UInt32 => number == (number as u32) as f64,
                _ => false,
            };
            representable.then_some(RegionPass::Number(number))
        }
    }
}

/// Compile one Cranelift function for `members`: a single trace, or a
/// trace-tree region whose head is `members[0]`.
///
/// A region (the same lowering in both tiers, `trace_lir`): every member is lowered
/// by its own `CraneliftLoweringState` (value numbering, heap caches and
/// proofs are member-local) into its own `start` block, and an exit that is
/// stitched to another member becomes a direct jump to that member's start
/// block (`materialize_region_link`) instead of returning `TRACE_RESULT_LINK`
/// for the dispatcher to indirect-call the child. The link still writes the
/// child's entry state to the frame and honors the dispatcher protocol (link
/// budget, pending tier-up, `next_trace`/`vm_bindings` of the running member),
/// so returns from any member look exactly like returns of that member alone.
/// Members are entered only through the head or internal links, so each
/// member's start block dominates all of its code.
pub(crate) fn compile_trace_function(
    members: &[CraneliftFunctionMember<'_>],
    options: &TracingJitOptions,
    backend: &mut CraneliftBackend,
) -> Result<(*const u8, Option<String>), TracingJitError> {
    let _scratch = crate::napalm_arena::StageArena::enter("cranelift-trace");
    let head = members.first().map(|member| member.trace.id).ok_or_else(|| TracingJitError::Activation(
        "empty Cranelift trace function".to_owned(),
    ))?;
    let function_lir = trace_lir(members, options, false)?;
    let function_lir = if cranelift_trace_lir_passes() { lir::optimizing::optimized(function_lir) } else { function_lir };
    let CraneliftBackend { module, context, function_context, scalar_helpers, .. } = backend;
    context.clear();
    let host = module.target_config().default_call_conv;
    let signature = lir::cranelift::cl_signature(&function_lir.signature, host);
    let function = module
        .declare_anonymous_function(&signature)
        .map_err(|error| TracingJitError::CraneliftLowering {
            trace: head,
            message: format!("cannot declare native trace: {error}"),
        })?;
    context.func.signature = signature;
    context.func.name = UserFuncName::user(0, function.as_u32());
    context.set_disasm(options.cranelift_dump_disassembly);
    {
        let mut builder = cranelift::frontend::FunctionBuilder::new(&mut context.func, function_context);
        lir::cranelift::emit(&function_lir, &mut builder, host, |_, data, b| {
            let (lir::FuncTarget::Address(address) | lir::FuncTarget::Symbol(address)) = data.target else {
                unreachable!("native traces only call helpers by address ({})", data.name)
            };
            let id = *scalar_helpers.get(&address).unwrap_or_else(|| panic!("unregistered scalar helper {}", data.name));
            module.declare_func_in_func(id, b.func)
        });
        builder.finalize(module.target_config());
    }
    finish_trace_function(head, function, options, module, context)
}

/// The Cranelift tier replays trace LIR without the LIR passes
/// (`NAPALM_LIR_TRACE_OPT=1` runs them). Trace IR optimization and
/// Cranelift's egraph already cover straight-line traces: measured on
/// Cranelift-only trace kernels the passes changed steady state by -4..+4%
/// (noise), while their compile time made short scripts 50-60% slower
/// (lexer/parser smoke). The LLVM tier runs them.
fn cranelift_trace_lir_passes() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NAPALM_LIR_TRACE_OPT").ok().as_deref() == Some("1"))
}

/// Signature of every native trace function: `(activation, links) -> result code`.
fn trace_signature() -> lir::Signature {
    lir::Signature::new(&[types::I64, types::I64], &[types::I32], lir::CallConv::Host)
}

/// Lower `members` (one trace, or a trace-tree region headed by
/// `members[0]`) to one LIR function with the native trace signature.
/// `for_llvm` adds what only the LLVM tier uses (assumptions, speculative
/// identity guards, opt-in FMA contraction).
pub(crate) fn trace_lir(
    members: &[CraneliftFunctionMember<'_>],
    options: &TracingJitOptions,
    for_llvm: bool,
) -> Result<lir::Function, TracingJitError> {
    let _scratch = crate::napalm_arena::StageArena::enter("trace-lir");
    let head = members.first().map(|member| member.trace.id).ok_or_else(|| TracingJitError::Activation(
        "empty Cranelift trace function".to_owned(),
    ))?;
    let arena = crate::napalm_arena::bump();
    let pointer_type = types::I64;
    let host = |params: &[ClifType], returns: &[ClifType]| lir::Signature::new(params, returns, lir::CallConv::Host);
    let mut function = lir::Function::new("napalm_trace", trace_signature());
    {
        let mut builder = FunctionBuilder::new(&mut function);
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        let activation = builder.block_params(entry_block)[0];
        let current_links = builder.block_params(entry_block)[1];
        let (i32_, i64_) = (types::I32, types::I64);
        let runtime_signature = builder.import_signature(host(&[i64_, i32_, i32_, i32_], &[i32_]));
        let factory_probe_signature = builder.import_signature(host(&[i64_, i32_, i32_], &[i32_]));
        let factory_commit_signature = builder.import_signature(host(&[i64_, i32_, i32_, i32_, i64_], &[i32_]));
        let heap_barrier_signature = builder.import_signature(host(&[i64_, i64_, i64_], &[]));
        let list_push_signature = builder.import_signature(host(&[i64_, i64_, i64_, i64_, i64_], &[i32_]));
        let new_object_signature = builder.import_signature(host(&[i64_, i32_, i64_, i32_, i64_], &[i64_]));
        let reactive_field_signature = builder.import_signature(host(&[i64_, i64_, i64_, i64_, i64_], &[]));
        let reactive_probe_signature = builder.import_signature(host(&[i64_, i64_, i64_], &[i32_]));
        let reactive_commit_signature = builder.import_signature(host(&[i64_, i64_, i64_, i64_, i64_, i64_], &[]));
        let reactive_native_signature = builder.import_signature(host(&[i64_, i64_], &[i64_]));
        // Pure math (libm-style, no observable state), registered with LLVM
        // by name (`llvm_symbol_table`).
        let scalar_helper_refs: SmallMap16<usize, lir::FuncRef> = scalar_helper_symbols()
            .iter()
            .map(|&(name, address, arity)| {
                let params = crate::scratch_vec![types::F64; arity];
                let func = builder.import_function(lir::ExtFuncData {
                    name: name.into(),
                    signature: host(&params, &[types::F64]),
                    target: lir::FuncTarget::Symbol(address),
                    pure: true,
                });
                (address, func)
            })
            .collect();

        // Region: a start block per member, and the activation tables that
        // internal links need, loaded once here so they dominate every member.
        let region = if members.len() > 1 {
            let starts: HashMap<TraceId, Block> =
                members.iter().map(|member| (member.trace.id, builder.create_block())).collect();
            let load = |builder: &mut FunctionBuilder<'_>, offset: usize| {
                builder.ins().load(pointer_type, MemFlagsData::trusted(), activation, offset as i32)
            };
            let tier_up = load(&mut builder, offset_of!(TraceActivation, tier_up_pending));
            let link_tables = load(&mut builder, offset_of!(TraceActivation, trace_link_tables));
            let binding_tables = load(&mut builder, offset_of!(TraceActivation, trace_vm_bindings));
            let epoch_free = members.iter().all(|member| !member.trace.nodes.iter().any(|node| matches!(
                node.kind,
                TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } | TraceInst::ReadBarrier { .. }
            )));
            let mut deferred: Vec<(FrameSlot, Variable)> = Vec::new();
            if epoch_free && std::env::var("NAPALM_CRANELIFT_REGION_DEFER").ok().as_deref() != Some("0") {
                for member in members {
                    for plan in member.exit_plans {
                        let internal = plan.native_linkable
                            && matches!(plan.target, ExitTarget::Trace(child) if starts.contains_key(&child));
                        if !internal {
                            continue;
                        }
                        for write in &plan.writes {
                            if matches!(write.slot, FrameSlot::General(_))
                                && !deferred.iter().any(|(slot, _)| *slot == write.slot)
                            {
                                deferred.push((write.slot, builder.declare_var(types::I64)));
                            }
                        }
                    }
                }
                // The region starts from the frame's current words.
                if !deferred.is_empty() {
                    let general = load(&mut builder, offset_of!(TraceActivation, general));
                    for &(slot, variable) in &deferred {
                        let FrameSlot::General(reg) = slot else { unreachable!() };
                        let offset = reg.0 as i32 * std::mem::size_of::<RegisterWord>() as i32;
                        let word = builder.ins().load(types::I64, MemFlagsData::trusted(), general, offset);
                        builder.def_var(variable, word);
                    }
                }
            }
            let exit = (!deferred.is_empty()).then(|| {
                let exit = builder.create_block();
                builder.append_block_param(exit, types::I32);
                exit
            });

            // Typed entries: links pass unboxed values in variables. Every
            // variable starts defined (zero / not known) on the entry edge.
            let mut typed: HashMap<TraceId, Vec<CraneliftTypedEntry>> = HashMap::default();
            if std::env::var("NAPALM_CRANELIFT_REGION_TYPED").ok().as_deref() != Some("0") {
                let links_into = |child: TraceId| {
                    members
                        .iter()
                        .flat_map(move |member| member.exit_plans.iter().map(move |plan| (member.trace, plan)))
                        .filter(move |(_, plan)| {
                            plan.native_linkable && matches!(plan.target, ExitTarget::Trace(target) if target == child)
                        })
                };
                for member in members {
                    let id = member.trace.id;
                    let mut entries = Vec::new();
                    for (slot, rep, exit) in region_typed_entry_slots(member.trace) {
                        let head_entry = id == head;
                        if head_entry {
                            // Guarded once in the prologue, passed by every link.
                            let prologue_safe = member.exit_plans.get(exit.0 as usize).is_some_and(|plan| plan.writes.is_empty() && plan.absolute_writes.is_empty());
                            if !prologue_safe || !links_into(id).all(|(trace, plan)| region_pass(trace, plan, slot, rep).is_some()) {
                                continue;
                            }
                        }
                        let value = builder.declare_var(clif_type(rep));
                        let zero = match rep {
                            TraceRep::F64 => builder.ins().f64const(0.0),
                            _ => builder.ins().iconst(types::I32, 0),
                        };
                        builder.def_var(value, zero);
                        let known = (!head_entry).then(|| {
                            let known = builder.declare_var(types::I8);
                            let clear = builder.ins().iconst(types::I8, 0);
                            builder.def_var(known, clear);
                            known
                        });
                        entries.push(CraneliftTypedEntry { slot, rep, exit, value, known });
                    }
                    typed.insert(id, entries);
                }
            }
            let prologue = typed.get(&head).is_some_and(|entries| !entries.is_empty()).then(|| builder.create_block());
            builder.ins().jump(prologue.unwrap_or(starts[&head]), &[]);
            Some((CraneliftRegion { starts, tier_up, binding_tables, deferred, exit, typed }, link_tables, prologue))
        } else {
            None
        };

        let epoch_free = members.iter().all(|member| !trace_mutates_heap_metadata(member.trace));
        let shared = CraneliftFunctionShared {
            activation,
            pointer_type,
            runtime_signature,
            factory_probe_signature,
            factory_commit_signature,
            heap_barrier_signature,
            list_push_signature,
            new_object_signature,
            reactive_field_signature,
            reactive_probe_signature,
            reactive_commit_signature,
            reactive_native_signature,
            scalar_helper_refs,
            memory: TraceMemory::declare(&mut builder, epoch_free),
            slot_regions: Default::default(),
            absolute_regions: Default::default(),
            for_llvm,
        };
        let mut builder = Some(builder);
        for member in members {
            let mut member_builder = builder.take().expect("builder is returned by every member");
            let links = match &region {
                None => current_links,
                Some((region, link_tables, _)) => {
                    member_builder.switch_to_block(region.starts[&member.trace.id]);
                    if member.trace.id == head {
                        // The dispatcher passes the head's table; internal links
                        // into the head keep running the head.
                        current_links
                    } else {
                        let offset = i32::try_from(member.trace.id.0 as usize * std::mem::size_of::<usize>())
                            .map_err(|_| TracingJitError::CraneliftLowering {
                                trace: member.trace.id,
                                message: "trace id exceeds the region link-table offset range".to_owned(),
                            })?;
                        member_builder.ins().load(pointer_type, MemFlagsData::trusted(), *link_tables, offset)
                    }
                }
            };
            let region_context = region.as_ref().map(|(region, _, _)| region.clone());
            // The head's prologue (function-entry edge only) is lowered by a
            // throwaway state: nothing it caches may leak into the head body,
            // which internal links enter without passing through it.
            if let Some((region, _, Some(prologue))) = &region {
                if member.trace.id == head {
                    member_builder.switch_to_block(*prologue);
                    let mut state = new_lowering_state(member_builder, member, &shared, links, &arena, options, region_context.clone());
                    state.emit_region_prologue(region.starts[&head])?;
                    member_builder = state.builder;
                }
            }
            let mut state = new_lowering_state(member_builder, member, &shared, links, &arena, options, region_context);
            lower_trace_member(&mut state, options, &arena)?;
            builder = Some(state.builder);
        }
        let mut builder = builder.expect("builder is returned by every member");
        // The single return of a region with deferred slots: flush them once,
        // then return the code of whichever exit jumped here.
        if let Some((CraneliftRegion { deferred, exit: Some(exit), .. }, _, _)) = &region {
            builder.switch_to_block(*exit);
            let result = builder.block_params(*exit)[0];
            let general = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, general) as i32,
            );
            for &(slot, variable) in deferred {
                let FrameSlot::General(reg) = slot else { unreachable!() };
                let offset = reg.0 as i32 * std::mem::size_of::<RegisterWord>() as i32;
                let word = builder.use_var(variable);
                builder.ins().store(MemFlagsData::trusted(), word, general, offset);
            }
            builder.ins().return_(&[result]);
        }
        builder.seal_all_blocks();
        builder.finalize();
    }
    let _ = head;
    function.entry_count = members[0].profile.map(|profile| profile.entries).filter(|&entries| entries > 0);
    function.hot = true;
    // Contraction may change the final rounding: only when the application
    // accepts that.
    function.allow_fp_contract = for_llvm && std::env::var("NAPALM_LLVM_ALLOW_FMA").ok().as_deref() == Some("1");
    // The dispatcher always passes a live, aligned TraceActivation.
    function.pointer_params.push(lir::PointerParam {
        index: 0,
        align: std::mem::align_of::<TraceActivation>().max(16) as u32,
        dereferenceable: std::mem::size_of::<TraceActivation>() as u32,
    });
    Ok(function)
}

/// Define the function built in `context` and return its code (and the
/// requested CLIF or disassembly dump).
fn finish_trace_function(
    head: TraceId,
    function: ClifFuncId,
    options: &TracingJitOptions,
    module: &mut JITModule,
    context: &mut codegen::Context,
) -> Result<(*const u8, Option<String>), TracingJitError> {
    let _scratch = crate::napalm_arena::StageArena::enter("cranelift-trace");
    let clif_text = options
        .cranelift_dump_ir
        .then(|| context.func.display().to_string());
    if let Some(text) = &clif_text {
        eprintln!("{text}");
    }

    module
        .define_function(function, context)
        .map_err(|error| TracingJitError::CraneliftLowering {
            trace: head,
            message: format!("native code generation failed: {error:?}"),
        })?;

    let disassembly = if options.cranelift_dump_disassembly {
        context
            .compiled_code()
            .and_then(|compiled| compiled.vcode.clone())
    } else {
        None
    };
    if let Some(text) = &disassembly {
        eprintln!("{text}");
    }

    module
        .finalize_definitions()
        .map_err(|error| TracingJitError::CraneliftLowering {
            trace: head,
            message: format!("cannot finalize native trace: {error}"),
        })?;

    Ok((module.get_finalized_function(function), disassembly.or(clif_text)))
}

/// Function-level values every member's lowering state shares.
pub(crate) struct CraneliftFunctionShared {
    activation: Value,
    pointer_type: ClifType,
    runtime_signature: SigRef,
    factory_probe_signature: SigRef,
    factory_commit_signature: SigRef,
    heap_barrier_signature: SigRef,
    list_push_signature: SigRef,
    new_object_signature: SigRef,
    reactive_field_signature: SigRef,
    reactive_probe_signature: SigRef,
    reactive_commit_signature: SigRef,
    reactive_native_signature: SigRef,
    scalar_helper_refs: SmallMap16<usize, lir::FuncRef>,
    memory: TraceMemory,
    slot_regions: rclite::Rc<std::cell::RefCell<HashMap<(bool, u32), u32>>>,
    absolute_regions: rclite::Rc<std::cell::RefCell<HashMap<u64, u32>>>,
    for_llvm: bool,
}

/// A fresh lowering state for `member` (all caches empty).
pub(crate) fn new_lowering_state<'a, 'p>(
    builder: FunctionBuilder<'a>,
    member: &'p CraneliftFunctionMember<'p>,
    shared: &CraneliftFunctionShared,
    current_links: Value,
    arena: &'p bumpalo::Bump,
    options: &TracingJitOptions,
    region: Option<CraneliftRegion>,
) -> CraneliftLoweringState<'a, 'p> {
    CraneliftLoweringState {
        builder,
        trace: member.trace,
        activation: shared.activation,
        current_links,
        pointer_type: shared.pointer_type,
        runtime_signature: shared.runtime_signature,
        factory_probe_signature: shared.factory_probe_signature,
        factory_commit_signature: shared.factory_commit_signature,
        heap_barrier_signature: shared.heap_barrier_signature,
        list_push_signature: shared.list_push_signature,
        new_object_signature: shared.new_object_signature,
        reactive_field_signature: shared.reactive_field_signature,
        reactive_probe_signature: shared.reactive_probe_signature,
        reactive_commit_signature: shared.reactive_commit_signature,
        reactive_native_signature: shared.reactive_native_signature,
        scalar_helper_refs: shared.scalar_helper_refs.clone(),
        values: arena.alloc_slice_fill_copy(member.trace.values.len(), None),
        heap_addresses: arena.alloc_slice_fill_copy(member.trace.values.len(), None),
        heap_entries: Default::default(),
        heap_live_entries: Default::default(),
        heap_data: Default::default(),
        heap_len: Default::default(),
        heap_metadata: Default::default(),
        heap_receiver_class: Default::default(),
        list_indices: Default::default(),
        list_lengths: Default::default(),
        bounds_proofs: HashSet::default(),
        constant_index_proofs: Default::default(),
        map_shape_proofs: Default::default(),
        string_key_proofs: Default::default(),
        shared_constant_exit_blocks: HashMap::default(),
        forwarded_heap_loads: Default::default(),
        forwarded_absolute_loads: Default::default(),
        vm_binding_slots: member.vm_binding_slots.clone(),
        vm_binding_values: Default::default(),
        vm_bindings_base: None,
        runtime_context: None,
        execute_callee: None,
        heap_barrier_callee: None,
        list_push_callee: None,
        reactive_field_callee: None,
        heap_chunks_base: None,
        method_epoch_value: None,
        exit_plans: member.exit_plans,
        native_budget_remaining: None,
        native_budget_initial: options.native_loop_iteration_budget,
        region,
        memory: shared.memory,
        slot_regions: shared.slot_regions.clone(),
        absolute_regions: shared.absolute_regions.clone(),
        profile: member.profile.filter(|profile| profile.entries > 0),
        in_preheader: true,
        for_llvm: shared.for_llvm,
        identity_epoch: 0,
        active_identity_proofs: HashSet::default(),
        identity_proofs: Vec::new(),
        seen_identity_accesses: HashMap::default(),
        entry_identity_roots: Default::default(),
        speculative_noalias: shared.for_llvm && std::env::var("NAPALM_LLVM_NOALIAS_GUARDS").ok().as_deref() != Some("0"),
        speculative_guards: 0,
    }
}

/// Lower one trace (entry values, preheader, loop body, terminator) starting
/// in the builder's current block.
pub(crate) fn lower_trace_member(
    state: &mut CraneliftLoweringState<'_, '_>,
    options: &TracingJitOptions,
    arena: &bumpalo::Bump,
) -> Result<(), TracingJitError> {
    let trace = state.trace;
    let loop_block = state.builder.create_block();
    let native_budget_enabled = options.native_loop_iteration_budget != 0
        && matches!(trace.terminator, TraceTerminator::LoopBack);

    state.preload_invocation_invariants();
    // Instrumented tier: count native entries for the LLVM tier's PGO.
    let one = state.builder.ins().iconst(types::I64, 1);
    state.profile_add(PROFILE_ENTRIES, one);

    // Entry loads/constants are invariant unless represented by a LoopPhi.
    // Walk by index so lowering does not require a temporary Vec<TraceValueId>.
    for index in 0..trace.values.len() {
        let value = &trace.values[index];
        let id = value.id;
        let should_lower = matches!(
            &value.origin,
            TraceValueOrigin::EntrySlot { .. }
                | TraceValueOrigin::GuardedEntry { .. }
                | TraceValueOrigin::Constant(_)
        );
        if should_lower {
            let _ = state.lower_value(id)?;
        }
    }

    let preheader_nodes = arena.alloc_slice_fill_copy(trace.nodes.len(), false);
    for &id in &trace.preheader {
        preheader_nodes[id] = true;
        let node = &trace.nodes[id];
        if !matches!(node.kind, TraceInst::Nop) {
            state.lower_node(node)?;
        }
    }

    // Backend safety-net LICM for an invariant guard prefix. Trace-IR
    // optimization normally performs this, but keeping this conservative
    // fallback here ensures missed monomorphic entry guards never become
    // per-iteration work. We preserve guard order, require snapshots to be
    // materializable before the loop, and forbid the transform across any
    // runtime/GC epoch that could invalidate an entry observation.
    let epoch_free_loop = matches!(trace.terminator, TraceTerminator::LoopBack)
        && !trace.nodes.iter().any(|node| matches!(
            node.kind,
            TraceInst::Runtime { .. }
                | TraceInst::RuntimeCall { .. }
                | TraceInst::ReadBarrier { .. }
        ));
    if epoch_free_loop {
        for node in &trace.nodes {
            if preheader_nodes[node.id] || matches!(node.kind, TraceInst::Nop) {
                continue;
            }
            let Some(exit) = node.kind.exit() else { break; };
            if !node.kind.is_entry_guard()
                || !trace_inst_available_in_preheader(trace, &node.kind, &preheader_nodes)
                || !trace_exit_available_in_preheader(trace, exit, &preheader_nodes)
            {
                break;
            }
            state.lower_node(node)?;
            preheader_nodes[node.id] = true;
        }

        // A shaped-map load at the very start of the loop body can have its
        // kind/shape checks hoisted without reordering prior guards or
        // stores: the map is a preheader-invariant value and the exit
        // snapshot is materializable before the loop. Specialized stores
        // change slot values, never the map's shape. Later accesses stay:
        // their side exit would skip earlier operations.
        if let Some(first) = trace.nodes.iter().find(|node| !preheader_nodes[node.id] && !matches!(node.kind, TraceInst::Nop))
            && let TraceInst::HeapMapGetShaped { map, shape, exit, .. } = &first.kind
            && trace_value_available_in_preheader(trace, *map, preheader_nodes)
            && trace_exit_available_in_preheader(trace, *exit, preheader_nodes)
        {
            let (_, _, metadata) = state.heap_entry_with_metadata_for_value(*map, TraceHeapKind::Map, *exit)?;
            state.guard_map_shape_once(*map, metadata, *shape, *exit)?;
        }

        // Load the sidecar `data` pointer once for objects whose entry
        // and kind the preheader already proved: without a runtime
        // boundary a List/String/Cell buffer cannot be reallocated. The
        // per-epoch caches carry the value into the loop body; no guard
        // is added and no exit is reordered.
        for node in &trace.nodes {
            if preheader_nodes[node.id] {
                continue;
            }
            let (value, kind) = match &node.kind {
                TraceInst::HeapListGet { list, .. } | TraceInst::HeapListSet { list, .. } => {
                    (*list, TraceHeapKind::List)
                }
                TraceInst::HeapLoadCell { cell, .. } | TraceInst::HeapStoreCell { cell, .. } => {
                    (*cell, TraceHeapKind::Cell)
                }
                TraceInst::HeapStringAsciiCodePointAt { string, .. }
                | TraceInst::HeapStringCodePointAt { string, .. }
                | TraceInst::HeapStringCharAt { string, .. } => (*string, TraceHeapKind::String),
                _ => continue,
            };
            let key = (trace.canonical_value(value), kind as u32);
            if let Some(&(entry, _)) = state.heap_entries.get(&key) {
                let _ = state.heap_entry_data(entry);
            }
        }
    }

    // Mirror the old B3 backend exactly: loop-carried values are mutable
    // frontend variables. Cranelift's frontend SSA builder inserts and
    // wires the required block parameters itself when `use_var` sees a
    // value with definitions from the preheader and backedge. This avoids
    // maintaining a second, hand-written phi/BlockArg implementation in
    // the tracing tier.
    let mut phi_vars = Vec::with_capacity(trace.loop_phis.len());
    for phi in &trace.loop_phis {
        let variable = state.builder.declare_var(clif_type(phi.rep));
        let mut initial = state.lower_value(phi.initial)?;
        if let Some(exit) = phi.entry_exit {
            initial = match state.region_typed_entry(phi.initial, phi.rep, exit)? {
                Some(passed) => passed,
                None => match phi.rep {
                TraceRep::F64 => state.guard_numeric(initial, exit)?,
                TraceRep::Int32 => state.guard_int32_numeric(initial, exit)?,
                TraceRep::UInt32 => state.guard_uint32_numeric(initial, exit)?,
                _ => {
                    return Err(TracingJitError::CraneliftLowering {
                        trace: trace.id,
                        message: format!(
                            "unsupported promoted LoopPhi representation {:?}",
                            phi.rep
                        ),
                    });
                }
                },
            };
        }
        state.builder.def_var(variable, initial);
        phi_vars.push(variable);
    }

    // Treat the watchdog counter as loop-carried state too. Keeping it in
    // the same SSA mechanism makes it impossible for the explicit block
    // argument list to get out of sync with the Trace IR phi list.
    let budget_var = if native_budget_enabled {
        let variable = state.builder.declare_var(types::I64);
        let initial = state.builder.ins().iconst(
            types::I64,
            options.native_loop_iteration_budget as i64,
        );
        state.builder.def_var(variable, initial);
        Some(variable)
    } else {
        None
    };

    state.builder.ins().jump(loop_block, &[]);
    state.builder.switch_to_block(loop_block);
    state.in_preheader = false;

    // A runtime operation in the body may invalidate preheader proofs on
    // the backedge, even though it follows their first body consumer.
    if trace.nodes.iter().any(|node| matches!(node.kind,
        TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } | TraceInst::ReadBarrier { .. }))
    {
        state.invalidate_heap_proofs();
    }
    // Forwarded *contents* are facts of the preheader's single execution:
    // a body store executed on the previous iteration (it follows the
    // consumer in program order, so the linear cache never saw it) may
    // have changed them. Kind/address proofs above stay valid.
    state.forwarded_heap_loads.clear();
    state.forwarded_absolute_loads.clear();
    // A body `list.push` of the previous iteration may have moved element
    // buffers and changed lengths that the preheader cached.
    if trace.nodes.iter().any(|node| matches!(node.kind, TraceInst::HeapListPush { .. })) {
        state.invalidate_list_views();
    }

    for (phi, variable) in trace.loop_phis.iter().zip(phi_vars.iter().copied()) {
        let value = state.builder.use_var(variable);
        state.cache_value(phi.value, value);
    }
    state.native_budget_remaining = budget_var.map(|variable| state.builder.use_var(variable));

    for node in &trace.nodes {
        if !preheader_nodes[node.id] && !matches!(node.kind, TraceInst::Nop) {
            state.lower_node(node)?;
        }
    }

    match &trace.terminator {
        TraceTerminator::RuntimeReturn => {
            let result = state
                .builder
                .ins()
                .iconst(types::I32, TRACE_RESULT_RUNTIME as i64);
            state.emit_return(result);
        }
        TraceTerminator::LoopBack => {
            // Define every loop-carried variable with the value produced by
            // this iteration. `use_var` at the top of `loop_block` then
            // observes the appropriate SSA phi on the next iteration.
            for (phi, variable) in trace.loop_phis.iter().zip(phi_vars.iter().copied()) {
                let backedge = phi.backedge.ok_or_else(|| {
                    TracingJitError::CraneliftLowering {
                        trace: trace.id,
                        message: format!("{:?} has no backedge", phi.value),
                    }
                })?;
                let value = state.lower_value(backedge)?;
                state.builder.def_var(variable, value);
            }

            if let Some(variable) = budget_var {
                let budget = state
                    .native_budget_remaining
                    .ok_or_else(|| TracingJitError::CraneliftLowering {
                        trace: trace.id,
                        message: "native loop budget variable has no current SSA value".to_owned(),
                    })?;
                let next_budget = state.builder.ins().iadd_imm(budget, -1);
                state.builder.def_var(variable, next_budget);
                let exhausted = state.builder.ins().icmp_imm(
                    IntCC::Equal,
                    next_budget,
                    0,
                );
                let exhausted = state.bool32(exhausted);
                let stop = state.builder.create_block();
                state.builder.set_cold_block(stop);
                let latch = state.builder.ins().brif(
                    exhausted,
                    stop,
                    &[],
                    loop_block,
                    &[],
                );
                // PGO: the latch counts encode the measured trip count (LLVM's
                // estimated trip count drives unrolling and vectorization).
                if let (Some(profile), Some(exit)) = (state.profile, trace.native_budget_exit) {
                    let exhausted_hits = profile.exit_hits.get(exit.0 as usize).copied().unwrap_or(0);
                    state.builder.func.set_branch_weights(latch, exhausted_hits, profile.iterations.max(1));
                }
                state.builder.switch_to_block(stop);
                let exit = trace.native_budget_exit.ok_or_else(|| {
                    TracingJitError::CraneliftLowering {
                        trace: trace.id,
                        message: "native loop budget enabled without watchdog side exit".to_owned(),
                    }
                })?;
                state.native_budget_remaining = Some(next_budget);
                state.emit_unconditional_side_exit(exit)?;
            } else {
                state.builder.ins().jump(loop_block, &[]);
            }
        }
        TraceTerminator::Exit(exit) => {
            state.emit_unconditional_side_exit(*exit)?;
        }
        TraceTerminator::Return => {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: "native Return terminator is not enabled in the first loop tier"
                    .to_owned(),
            });
        }
        TraceTerminator::Link => {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: "direct native trace links are installed after compilation"
                    .to_owned(),
            });
        }
        TraceTerminator::Unreachable => {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: "trace has unreachable terminator".to_owned(),
            });
        }
    }
    Ok(())
}

impl CraneliftLoweringState<'_, '_> {
    #[inline(always)]
    fn cached_value(&self, id: TraceValueId) -> Option<Value> {
        self.values.get(id.0 as usize).and_then(|value| *value)
    }

    #[inline(always)]
    fn cache_value(&mut self, id: TraceValueId, value: Value) {
        let slot = self.values.get_mut(id.0 as usize).expect("trace value id out of range");
        *slot = Some(value);
    }

    #[inline]
    fn trusted_mem() -> MemFlagsData {
        MemFlagsData::trusted()
    }

    /// A trusted access in alias region `region` (see `TraceMemory`).
    #[inline]
    fn mem(region: u32) -> MemFlagsData {
        MemFlagsData::trusted().with_alias_region(Some(region))
    }

    /// The StickyImmix probable-write callback (a non-safepointing GC
    /// post-barrier) never touches the VM's and the JIT's own buffers: the
    /// activation, register banks, handle sidecars, profile counters, VM
    /// value vectors, string bytes, relocation and link tables, closure
    /// captures. It may write GC headers, log bits and collector metadata,
    /// so GC payload stays clobbered.
    fn mark_gc_barrier(&mut self, call: lir::Inst) {
        let m = self.memory;
        let untouched = crate::scratch_vec![m.act, m.reg, m.sidecar, m.profile, m.vm_value, m.str, m.binding, m.links, m.capture];
        self.builder.func.call_untouched.insert(call, untouched.into_vec());
    }

    /// The alias region of physical slot `slot` of a shaped Map (`shaped`)
    /// or an Instance: slots never overlap each other, whatever shape or
    /// class selected them.
    fn slot_region(&mut self, slot: u32, shaped: bool) -> u32 {
        if let Some(&region) = self.slot_regions.borrow().get(&(shaped, slot)) {
            return region;
        }
        let parent = if shaped { self.memory.map } else { self.memory.instance };
        let region = self.builder.declare_alias_region(Some(parent));
        self.slot_regions.borrow_mut().insert((shaped, slot), region);
        region
    }

    /// Flags of an access to the VM value slot at absolute `address` (a
    /// module or static field): its own alias region (distinct addresses are
    /// distinct slots), and `writable`, since the slot lives as long as the
    /// VM and only this thread's runtime calls read it while a trace runs.
    fn absolute_mem(&mut self, address: u64) -> MemFlagsData {
        let existing = self.absolute_regions.borrow().get(&address).copied();
        let region = existing.unwrap_or_else(|| {
            let region = self.builder.declare_alias_region(Some(self.memory.vm_value));
            self.absolute_regions.borrow_mut().insert(address, region);
            region
        });
        Self::mem(region).with_writable(true)
    }

    #[inline]
    fn plain_mem() -> MemFlagsData {
        MemFlagsData::new()
    }

    #[inline(always)]
    fn vm_bindings_base(&mut self) -> Value {
        if let Some(value) = self.vm_bindings_base {
            return value;
        }
        let value = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.act),
            self.activation,
            offset_of!(TraceActivation, vm_bindings) as i32,
        );
        self.vm_bindings_base = Some(value);
        value
    }

    /// Load one VM-owned relocation word. The raw word is used only as a
    /// compile-time lookup key and never reaches Cranelift as an immediate.
    fn vm_binding_word(
        &mut self,
        kind: VmBindingKind,
        raw: u64,
    ) -> Result<Value, TracingJitError> {
        let key = VmBindingKey::new(kind, raw);
        let slot = *self
            .vm_binding_slots
            .get(&key)
            .ok_or_else(|| self.error(format!("missing VM binding {kind:?} for {raw:#x}")))?;
        if let Some(&value) = self.vm_binding_values.get(&slot) {
            return Ok(value);
        }
        let byte_offset = (slot as usize)
            .checked_mul(std::mem::size_of::<u64>())
            .ok_or_else(|| self.error("VM binding offset overflow"))?;
        let offset = i32::try_from(byte_offset)
            .map_err(|_| self.error("VM binding table exceeds Cranelift offset range"))?;
        let base = self.vm_bindings_base();
        let value = self.builder.ins().load(
            types::I64,
            Self::mem(self.memory.binding).with_invariant(true),
            base,
            offset,
        );
        self.vm_binding_values.insert(slot, value);
        Ok(value)
    }

    #[inline]
    fn vm_binding_i32(
        &mut self,
        kind: VmBindingKind,
        raw: u32,
    ) -> Result<Value, TracingJitError> {
        let word = self.vm_binding_word(kind, raw as u64)?;
        Ok(self.builder.ins().ireduce(types::I32, word))
    }

    #[inline(always)]
    fn cached_activation_pointer(
        &mut self,
        cached: Option<Value>,
        offset: i32,
    ) -> Value {
        cached.unwrap_or_else(|| {
            self.builder.ins().load(
                self.pointer_type,
                Self::mem(self.memory.act),
                self.activation,
                offset,
            )
        })
    }

    #[inline(always)]
    fn runtime_context(&mut self) -> Value {
        if let Some(value) = self.runtime_context {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.runtime_context,
            offset_of!(TraceActivation, runtime) as i32,
        );
        self.runtime_context = Some(value);
        value
    }

    #[inline(always)]
    fn execute_callee(&mut self) -> Value {
        if let Some(value) = self.execute_callee {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.execute_callee,
            offset_of!(TraceActivation, execute) as i32,
        );
        self.execute_callee = Some(value);
        value
    }

    #[inline(always)]
    fn heap_barrier_callee(&mut self) -> Value {
        if let Some(value) = self.heap_barrier_callee {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.heap_barrier_callee,
            offset_of!(TraceActivation, heap_write_barrier) as i32,
        );
        self.heap_barrier_callee = Some(value);
        value
    }

    fn reactive_field_callee(&mut self) -> Value {
        if let Some(value) = self.reactive_field_callee {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.reactive_field_callee,
            offset_of!(TraceActivation, reactive_field) as i32,
        );
        self.reactive_field_callee = Some(value);
        value
    }

    /// Call `TraceActivation::reactive_field`. `clobbers_vm_values`: the call
    /// may write VM value slots (a write bumps the reactive hit epoch); it
    /// never touches GC payload, sidecars or any JIT buffer.
    fn call_reactive_field(&mut self, args: &[Value; 5], clobbers_vm_values: bool) {
        let callee = self.reactive_field_callee();
        let call = self.builder.ins().call_indirect(self.reactive_field_signature, callee, args);
        let m = self.memory;
        let mut untouched = crate::scratch_vec![m.act, m.reg, m.sidecar, m.heap, m.profile, m.str, m.binding, m.links];
        if !clobbers_vm_values {
            untouched.push(m.vm_value);
        }
        self.builder.func.call_untouched.insert(call, untouched.into_vec());
    }

    fn list_push_callee(&mut self) -> Value {
        if let Some(value) = self.list_push_callee {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.list_push_callee,
            offset_of!(TraceActivation, list_push) as i32,
        );
        self.list_push_callee = Some(value);
        value
    }

    /// After a native `list.push`: List element buffers may have moved and
    /// lengths changed, so every cached data pointer, length and normalized
    /// index is stale. Kind/liveness proofs and element values stay valid.
    fn invalidate_list_views(&mut self) {
        self.heap_data.clear();
        self.heap_len.clear();
        self.list_indices.clear();
        self.list_lengths.clear();
    }

    #[inline(always)]
    fn heap_chunks_base(&mut self) -> Value {
        if let Some(value) = self.heap_chunks_base {
            return value;
        }
        let value = self.cached_activation_pointer(
            self.heap_chunks_base,
            offset_of!(TraceActivation, heap_chunks) as i32,
        );
        self.heap_chunks_base = Some(value);
        value
    }

    /// `profile[index] += amount` (i64) in this trace's worker-local counters.
    /// The counter address is a preloaded VM binding, so this is valid in any
    /// block. Plain (non-atomic) updates: the counters belong to one worker.
    fn profile_add(&mut self, index: usize, amount: Value) {
        if !self
            .vm_binding_slots
            .contains_key(&VmBindingKey::new(VmBindingKind::ProfileCounters, 0))
        {
            return;
        }
        let Ok(base) = self.vm_binding_word(VmBindingKind::ProfileCounters, 0) else { return; };
        let offset = (index * std::mem::size_of::<u64>()) as i32;
        let current = self.builder.ins().load(types::I64, Self::mem(self.memory.profile), base, offset);
        let next = self.builder.ins().iadd(current, amount);
        self.builder.ins().store(Self::mem(self.memory.profile), next, base, offset);
    }

    /// Count one taken exit plus the native iterations completed before it.
    fn profile_exit(&mut self, exit: SideExitId, completed: Value) {
        let completed = self.builder.ins().uextend(types::I64, completed);
        self.profile_add(PROFILE_ITERATIONS, completed);
        let one = self.builder.ins().iconst(types::I64, 1);
        self.profile_add(PROFILE_EXIT_BASE + exit.0 as usize, one);
    }

    /// Define every per-invocation cached value in the entry block. These caches
    /// are path-insensitive, and their first use can sit in a conditional block
    /// (write-barrier slow path, IsInstance heap path, cold exit stubs) that does
    /// not dominate later uses; a lazily created definition there is invalid CLIF.
    fn preload_invocation_invariants(&mut self) {
        let trace = self.trace;
        let (mut runtime, mut barrier, mut epoch) = (false, false, false);
        for node in &trace.nodes {
            match node.kind {
                TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } => runtime = true,
                TraceInst::HeapListPush { .. } => {
                    self.runtime_context();
                    self.list_push_callee();
                }
                TraceInst::ReactiveTrackField { .. } | TraceInst::ReactiveFieldWritten { .. } => {
                    self.runtime_context();
                    self.reactive_field_callee();
                }
                TraceInst::ReactiveComputedProbe { .. }
                | TraceInst::ReactiveComputedTrack { .. }
                | TraceInst::ReactiveComputedCommit { .. }
                | TraceInst::ReactiveNative { .. } => {
                    self.runtime_context();
                }
                TraceInst::HeapStoreField { .. }
                | TraceInst::HeapStoreCell { .. }
                | TraceInst::HeapListSet { .. }
                | TraceInst::HeapMapSetShaped { .. }
                | TraceInst::HeapWriteBarrier { .. } => barrier = true,
                TraceInst::GuardMethodEpoch { .. } => epoch = true,
                _ => {}
            }
        }
        if runtime {
            self.execute_callee();
        }
        if barrier {
            self.runtime_context();
            self.heap_barrier_callee();
        }
        if epoch {
            self.method_epoch_value();
        }
        let mut bindings: Vec<(u32, VmBindingKey)> =
            self.vm_binding_slots.iter().map(|(key, slot)| (*slot, *key)).collect();
        bindings.sort_unstable_by_key(|(slot, _)| *slot);
        for (_, key) in bindings {
            let _ = self.vm_binding_word(key.kind, key.raw);
        }
        self.heap_chunks_base();
    }

    #[inline(always)]
    fn method_epoch_value(&mut self) -> Value {
        if let Some(value) = self.method_epoch_value {
            return value;
        }
        let value = self.builder.ins().load(
            types::I64,
            Self::mem(self.memory.act),
            self.activation,
            offset_of!(TraceActivation, method_epoch) as i32,
        );
        self.method_epoch_value = Some(value);
        value
    }

    fn error(&self, message: impl Into<String>) -> TracingJitError {
        TracingJitError::CraneliftLowering {
            trace: self.trace.id,
            message: message.into(),
        }
    }

    fn value_rep(&self, value: TraceValueId) -> Result<TraceRep, TracingJitError> {
        self.trace
            .value(value)
            .map(|value| value.rep)
            .ok_or_else(|| self.error(format!("unknown trace value {value:?}")))
    }

    fn lower_value(&mut self, value: TraceValueId) -> Result<Value, TracingJitError> {
        let value = self.trace.canonical_value(value);
        if let Some(existing) = self.cached_value(value) {
            return Ok(existing);
        }

        let (origin, value_rep) = {
            let trace_value = self
                .trace
                .value(value)
                .ok_or_else(|| self.error(format!("unknown trace value {value:?}")))?;
            (trace_value.origin.clone(), trace_value.rep)
        };

        let lowered = match origin {
            TraceValueOrigin::EntrySlot { frame, slot } => {
                if frame.0 != 0 {
                    return Err(self.error(
                        "Cranelift tier cannot load recreated inlined frames yet",
                    ));
                }
                self.load_frame_slot(slot, value_rep)
            }
            TraceValueOrigin::GuardedEntry {
                value: source,
                exit,
            } => {
                if let Some(passed) = self.region_typed_entry(source, value_rep, exit)? {
                    self.cache_value(value, passed);
                    return Ok(passed);
                }
                let tagged = self.lower_value(source)?;
                match value_rep {
                    TraceRep::F64 => self.guard_numeric(tagged, exit)?,
                    TraceRep::Int32 => self.guard_int32_numeric(tagged, exit)?,
                    TraceRep::UInt32 => self.guard_uint32_numeric(tagged, exit)?,
                    _ => {
                        return Err(self.error(format!(
                            "unsupported guarded-entry representation {value_rep:?}"
                        )));
                    }
                }
            }
            TraceValueOrigin::Constant(constant) => self.lower_constant(constant)?,
            TraceValueOrigin::InstResult { .. } => {
                return Err(self.error(format!(
                    "instruction result {value:?} requested before producer was lowered"
                )));
            }
            TraceValueOrigin::LoopPhi { .. } | TraceValueOrigin::LoopTemporary => {
                return Err(self.error(format!(
                    "loop value {value:?} has no Cranelift block parameter"
                )));
            }
            TraceValueOrigin::Alias(alias) => return self.lower_value(alias),
        };

        self.cache_value(value, lowered);
        Ok(lowered)
    }

    fn base_for_slot(&mut self, slot: FrameSlot) -> (Value, i32) {
        let (bank_offset, slot_offset) = match slot {
            FrameSlot::General(reg) => (
                offset_of!(TraceActivation, general),
                reg.0 as i32 * std::mem::size_of::<RegisterWord>() as i32,
            ),
            FrameSlot::Argument(reg) => (
                offset_of!(TraceActivation, arguments),
                reg.0 as i32 * std::mem::size_of::<RegisterWord>() as i32,
            ),
            FrameSlot::Return(reg) => (
                offset_of!(TraceActivation, returns),
                reg.0 as i32 * std::mem::size_of::<RegisterWord>() as i32,
            ),
            FrameSlot::Special(reg) => (
                offset_of!(TraceActivation, special),
                reg as u8 as i32 * std::mem::size_of::<RegisterWord>() as i32,
            ),
        };

        // Runtime helpers may replace the active frame/fiber and refresh these
        // pointers in TraceActivation. Reload the bank pointer for every access.
        let base = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.act),
            self.activation,
            bank_offset as i32,
        );
        (base, slot_offset)
    }

    /// The region variable holding a deferred frame slot (see `CraneliftRegion`).
    #[inline]
    fn deferred_slot(&self, slot: FrameSlot) -> Option<Variable> {
        self.region.as_ref()?.deferred.iter().find(|(deferred, _)| *deferred == slot).map(|(_, variable)| *variable)
    }

    /// Return `result` to the dispatcher; in a region with deferred slots,
    /// through the region's single flushing exit block.
    fn emit_return(&mut self, result: Value) {
        match self.region.as_ref().and_then(|region| region.exit) {
            Some(exit) => {
                self.builder.ins().jump(exit, &[result.into()]);
            }
            None => {
                self.builder.ins().return_(&[result]);
            }
        }
    }

    fn load_frame_slot(&mut self, slot: FrameSlot, rep: TraceRep) -> Value {
        let raw = if let Some(variable) = self.deferred_slot(slot) {
            self.builder.use_var(variable)
        } else {
            let (base, offset) = self.base_for_slot(slot);
            self.builder.ins().load(types::I64, Self::mem(self.memory.reg), base, offset)
        };

        match rep {
            TraceRep::Tagged | TraceRep::HeapHandle | TraceRep::RawPtr => raw,
            TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => self.builder.ins().ireduce(types::I32, raw),
            TraceRep::F64 => self
                .builder
                .ins()
                .bitcast(types::F64, Self::plain_mem(), raw),
        }
    }

    fn store_frame_slot(&mut self, slot: FrameSlot, value: Value, rep: TraceRep) {
        let raw = self.normalize_to_word(value, rep);
        self.store_frame_word(slot, raw);
    }

    #[inline]
    fn store_frame_word(&mut self, slot: FrameSlot, word: Value) {
        if let Some(variable) = self.deferred_slot(slot) {
            self.builder.def_var(variable, word);
            return;
        }
        let (base, offset) = self.base_for_slot(slot);
        self.builder
            .ins()
            .store(Self::mem(self.memory.reg), word, base, offset);
    }

    fn lower_constant(&mut self, constant: TraceConstant) -> Result<Value, TracingJitError> {
        Ok(match constant {
            TraceConstant::Null => self.builder.ins().iconst(types::I64, TAG_NULL as i64),
            TraceConstant::Bool(value) => self.builder.ins().iconst(
                types::I64,
                if value { TAG_TRUE } else { TAG_FALSE } as i64,
            ),
            TraceConstant::NumBits(bits) => self.builder.ins().iconst(types::I64, bits as i64),
            TraceConstant::Int32(value) => {
                self.builder.ins().iconst(types::I32, value as i64)
            }
            TraceConstant::F64Bits(bits) => self
                .builder
                .ins()
                .f64const(f64::from_bits(bits)),
            TraceConstant::StableTagged(bits) => self.vm_binding_word(VmBindingKind::StableTagged, bits)?,
            TraceConstant::String(_) | TraceConstant::BuiltinClass(_) => {
                return Err(self.error("runtime-owned constant reached native tier"));
            }
        })
    }

    fn normalize_to_word(&mut self, value: Value, rep: TraceRep) -> Value {
        match rep {
            TraceRep::Tagged | TraceRep::HeapHandle | TraceRep::RawPtr => value,
            TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => self.builder.ins().uextend(types::I64, value),
            TraceRep::F64 => self
                .builder
                .ins()
                .bitcast(types::I64, Self::plain_mem(), value),
        }
    }

    fn materialize_exit_word(
        &mut self,
        value: Value,
        source_rep: TraceRep,
        target_rep: TraceRep,
    ) -> Result<Value, TracingJitError> {
        if source_rep == target_rep {
            return Ok(self.normalize_to_word(value, source_rep));
        }

        Ok(match (source_rep, target_rep) {
            (TraceRep::F64, TraceRep::Tagged) => self.box_f64(value),
            (TraceRep::Int32, TraceRep::Tagged) => {
                let number = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number)
            }
            (TraceRep::UInt32, TraceRep::Tagged) => {
                let wide = self.builder.ins().uextend(types::I64, value);
                // Zero-extended: below 2^32, so the (single-instruction) signed
                // conversion is exact.
                let number = self.builder.ins().fcvt_from_sint(types::F64, wide);
                self.builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number)
            }
            (TraceRep::Bool, TraceRep::Tagged) => self.box_bool(value),
            (TraceRep::HeapHandle, TraceRep::Tagged) => {
                let tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
                self.builder.ins().bor(value, tag)
            }
            (TraceRep::Int32, TraceRep::F64) => {
                let number = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number)
            }
            (TraceRep::UInt32, TraceRep::F64) => {
                let wide = self.builder.ins().uextend(types::I64, value);
                // Zero-extended: below 2^32, so the (single-instruction) signed
                // conversion is exact.
                let number = self.builder.ins().fcvt_from_sint(types::F64, wide);
                self.builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number)
            }
            (TraceRep::Bool, TraceRep::Int32) => self.builder.ins().uextend(types::I64, value),
            (TraceRep::Tagged, TraceRep::HeapHandle) => {
                let payload = self
                    .builder
                    .ins()
                    .iconst(types::I64, PAYLOAD_MASK as i64);
                self.builder.ins().band(value, payload)
            }
            _ => {
                return Err(self.error(format!(
                    "cannot materialize side-exit value from {source_rep:?} to {target_rep:?}"
                )));
            }
        })
    }

    #[inline]
    fn bool32(&mut self, value: Value) -> Value {
        let ty = self.builder.func.value_type(value);
        if ty == types::I32 {
            value
        } else {
            self.builder.ins().uextend(types::I32, value)
        }
    }

    fn bool_not(&mut self, value: Value) -> Value {
        let equal = self.builder.ins().icmp_imm_s(IntCC::Equal, value, 0);
        self.bool32(equal)
    }

    fn bool_and(&mut self, lhs: Value, rhs: Value) -> Value {
        self.builder.ins().band(lhs, rhs)
    }

    fn bool_or(&mut self, lhs: Value, rhs: Value) -> Value {
        self.builder.ins().bor(lhs, rhs)
    }

    fn int_compare(&mut self, op: CmpKind, lhs: Value, rhs: Value) -> Value {
        let cond = match op {
            CmpKind::Eq => IntCC::Equal,
            CmpKind::Ne => IntCC::NotEqual,
            CmpKind::Lt => IntCC::SignedLessThan,
            CmpKind::Le => IntCC::SignedLessThanOrEqual,
            CmpKind::Gt => IntCC::SignedGreaterThan,
            CmpKind::Ge => IntCC::SignedGreaterThanOrEqual,
        };
        let result = self.builder.ins().icmp(cond, lhs, rhs);
        self.bool32(result)
    }

    fn f64_compare(&mut self, op: CmpKind, lhs: Value, rhs: Value) -> Value {
        let cond = match op {
            CmpKind::Eq => FloatCC::Equal,
            CmpKind::Ne => FloatCC::NotEqual,
            CmpKind::Lt => FloatCC::LessThan,
            CmpKind::Le => FloatCC::LessThanOrEqual,
            CmpKind::Gt => FloatCC::GreaterThan,
            CmpKind::Ge => FloatCC::GreaterThanOrEqual,
        };
        let result = self.builder.ins().fcmp(cond, lhs, rhs);
        self.bool32(result)
    }

    fn tagged_is_num(&mut self, bits: Value) -> Value {
        let mask = self.builder.ins().iconst(types::I64, TAG_MASK as i64);
        let base = self.builder.ins().iconst(types::I64, TAG_BASE as i64);
        let masked = self.builder.ins().band(bits, mask);
        let not_tag = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, masked, base);
        let not_tag = self.bool32(not_tag);

        let heap_mask = self
            .builder
            .ins()
            .iconst(types::I64, TAG_HEAP_MASK as i64);
        let heap_tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
        let heap_masked = self.builder.ins().band(bits, heap_mask);
        let not_heap = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, heap_masked, heap_tag);
        let not_heap = self.bool32(not_heap);

        self.bool_and(not_tag, not_heap)
    }

    fn tagged_falsey(&mut self, bits: Value) -> Value {
        // TAG_NULL and TAG_FALSE are consecutive. Subtracting TAG_NULL and doing
        // one unsigned range check recognizes exactly those two values; every
        // other tagged/number bit-pattern wraps or lands above 1.
        let shifted = self.builder.ins().iadd_imm(bits, -(TAG_NULL as i64));
        let falsey = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, shifted, 1);
        self.bool32(falsey)
    }

    fn box_bool(&mut self, condition: Value) -> Value {
        let bit = self.builder.ins().uextend(types::I64, condition);
        let base = self.builder.ins().iconst(types::I64, TAG_FALSE as i64);
        self.builder.ins().iadd(base, bit)
    }

    fn box_f64(&mut self, value: Value) -> Value {
        let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
        let bits = self
            .builder
            .ins()
            .bitcast(types::I64, Self::plain_mem(), value);
        let canonical = self
            .builder
            .ins()
            .iconst(types::I64, CANONICAL_NAN as i64);
        self.builder.ins().select(is_nan, canonical, bits)
    }

    fn f64_remainder(&mut self, lhs: Value, rhs: Value, constant: Option<f64>) -> Value {
        let Some(divisor) = constant.map(f64::abs)
            .filter(|n| n.fract() == 0.0 && (1.0..=i32::MAX as f64).contains(n))
        else {
            if constant.is_some() {
                return self.call_scalar_helper(native_frem as usize, &[lhs, rhs]);
            }
            return self.f64_remainder_dynamic(lhs, rhs);
        };
        // x % (+/-1) is the signed fractional part of x for every finite
        // value; infinities and NaN give NaN, as fmod does.
        if divisor == 1.0 {
            let magnitude = self.builder.ins().fabs(lhs);
            let integral = self.builder.ins().trunc(magnitude);
            let fractional = self.builder.ins().fsub(magnitude, integral);
            return self.builder.ins().fcopysign(fractional, lhs);
        }

        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.append_block_param(done, types::F64);
        let magnitude = self.builder.ins().fabs(lhs);
        let limit = self.builder.ins().f64const(i32::MAX as f64);
        let in_range = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, magnitude, limit);
        self.builder.ins().brif(in_range, fast, &[], slow, &[]);

        self.builder.switch_to_block(fast);
        // For integral d, floor(x / d) == floor(x) / d. All products fit
        // signed i32 here, so subtracting the converted multiple is exact.
        // Constant integer division lowers to multiply/shift rather than idiv.
        // The ordered range check above excludes NaN and out-of-range values,
        // so the plain conversion is exact (a saturating one costs min/max).
        let integer = self.builder.ins().fcvt_to_sint(types::I32, magnitude);
        let quotient = self.builder.ins().udiv_imm(integer, divisor as i64);
        let multiple = self.builder.ins().imul_imm(quotient, divisor as i64);
        let multiple = self.builder.ins().fcvt_from_sint(types::F64, multiple);
        let remainder = self.builder.ins().fsub(magnitude, multiple);
        let result = self.builder.ins().fcopysign(remainder, lhs);
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);

        self.builder.switch_to_block(slow);
        let result = self.call_scalar_helper(native_frem as usize, &[lhs, rhs]);
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    /// `x % y` for a runtime divisor. When |x| <= i32::MAX and |y| is an integer
    /// in 1..=i32::MAX, the same exact identity as the constant path applies
    /// (fmod's result has x's sign and is |x| - trunc(|x|) div |y| * |y|);
    /// everything else (NaN, infinities, fractional or huge operands, zero
    /// divisor) calls fmod.
    fn f64_remainder_dynamic(&mut self, lhs: Value, rhs: Value) -> Value {
        let fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.set_cold_block(slow);
        self.builder.append_block_param(done, types::F64);
        let magnitude = self.builder.ins().fabs(lhs);
        let divisor = self.builder.ins().fabs(rhs);
        let one = self.builder.ins().f64const(1.0);
        let limit = self.builder.ins().f64const(i32::MAX as f64);
        let x_in_range = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, magnitude, limit);
        let d_low = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, divisor, one);
        let d_high = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, divisor, limit);
        let truncated = self.builder.ins().trunc(divisor);
        let d_integral = self.builder.ins().fcmp(FloatCC::Equal, truncated, divisor);
        let ok = self.builder.ins().band(x_in_range, d_low);
        let ok = self.builder.ins().band(ok, d_high);
        let ok = self.builder.ins().band(ok, d_integral);
        self.builder.ins().brif(ok, fast, &[], slow, &[]);

        self.builder.switch_to_block(fast);
        // Both operands passed the ordered range checks above.
        let integer = self.builder.ins().fcvt_to_sint(types::I32, magnitude);
        let d = self.builder.ins().fcvt_to_sint(types::I32, divisor);
        let quotient = self.builder.ins().udiv(integer, d);
        let multiple = self.builder.ins().imul(quotient, d);
        let multiple = self.builder.ins().fcvt_from_sint(types::F64, multiple);
        let remainder = self.builder.ins().fsub(magnitude, multiple);
        let result = self.builder.ins().fcopysign(remainder, lhs);
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);

        self.builder.switch_to_block(slow);
        let result = self.call_scalar_helper(native_frem as usize, &[lhs, rhs]);
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    fn guard_numeric(
        &mut self,
        tagged: Value,
        exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let ok = self.tagged_is_num(tagged);
        let failure = self.bool_not(ok);
        self.emit_side_exit(exit, failure)?;
        Ok(self
            .builder
            .ins()
            .bitcast(types::F64, Self::plain_mem(), tagged))
    }

    fn guard_int32_numeric(
        &mut self,
        tagged: Value,
        exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let number = self.guard_numeric(tagged, exit)?;

        let negative_zero = self
            .builder
            .ins()
            .iconst(types::I64, (-0.0f64).to_bits() as i64);
        let is_negative_zero = self
            .builder
            .ins()
            .icmp(IntCC::Equal, tagged, negative_zero);
        let is_negative_zero = self.bool32(is_negative_zero);

        let min = self
            .builder
            .ins()
            .f64const(f64::from_bits((i32::MIN as f64).to_bits()));
        let max = self
            .builder
            .ins()
            .f64const(f64::from_bits((i32::MAX as f64).to_bits()));
        let ge_min = self
            .builder
            .ins()
            .fcmp(FloatCC::GreaterThanOrEqual, number, min);
        let le_max = self
            .builder
            .ins()
            .fcmp(FloatCC::LessThanOrEqual, number, max);
        let ge_min = self.bool32(ge_min);
        let le_max = self.bool32(le_max);
        let in_range = self.bool_and(ge_min, le_max);
        let out_of_range = self.bool_not(in_range);
        let failure = self.bool_or(is_negative_zero, out_of_range);
        self.emit_side_exit(exit, failure)?;

        // This conversion is non-trapping on the surviving path because the
        // preceding ordered range checks reject NaN and out-of-range values.
        let i64_value = self.builder.ins().fcvt_to_sint(types::I64, number);
        let back = self
            .builder
            .ins()
            .fcvt_from_sint(types::F64, i64_value);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, number, back);
        let exact = self.bool32(exact);
        let not_exact = self.bool_not(exact);
        self.emit_side_exit(exit, not_exact)?;

        Ok(self.builder.ins().ireduce(types::I32, i64_value))
    }

    fn guard_uint32_numeric(
        &mut self,
        tagged: Value,
        exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let number = self.guard_numeric(tagged, exit)?;
        self.f64_to_uint32(number, exit)
    }

    /// `number` as a UInt32, exiting unless it is an exact integer in
    /// [0, 2^32) (-0 converts to 0, as ToUInt32 does).
    fn f64_to_uint32(&mut self, number: Value, exit: SideExitId) -> Result<Value, TracingJitError> {
        let zero = self.builder.ins().f64const(f64::from_bits(0.0f64.to_bits()));
        let max = self.builder.ins().f64const(f64::from_bits((u32::MAX as f64).to_bits()));
        let ge_zero = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, number, zero);
        let le_max = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, number, max);
        let ge_zero = self.bool32(ge_zero);
        let le_max = self.bool32(le_max);
        let in_range = self.bool_and(ge_zero, le_max);
        let failure = self.bool_not(in_range);
        self.emit_side_exit(exit, failure)?;

        // In [0, 2^32) the signed 64-bit conversions are exact and equal the
        // unsigned ones, and are single instructions on x86-64 (unsigned
        // 64-bit conversions are multi-instruction sequences there). Verify
        // the round-trip so fractional values side-exit to Napalm's full
        // ToUInt32 path.
        let wide = self.builder.ins().fcvt_to_sint(types::I64, number);
        let back = self.builder.ins().fcvt_from_sint(types::F64, wide);
        let exact = self.builder.ins().fcmp(FloatCC::Equal, number, back);
        let exact = self.bool32(exact);
        let not_exact = self.bool_not(exact);
        self.emit_side_exit(exit, not_exact)?;

        Ok(self.builder.ins().ireduce(types::I32, wide))
    }

    fn emit_side_exit(
        &mut self,
        exit_id: SideExitId,
        failure_condition: Value,
    ) -> Result<(), TracingJitError> {
        self.emit_conditional_side_exit(exit_id, failure_condition, true)
    }

    fn emit_conditional_side_exit(
        &mut self,
        exit_id: SideExitId,
        condition: Value,
        exit_when_true: bool,
    ) -> Result<(), TracingJitError> {
        let exit_plans = self.exit_plans;
        let plan = exit_plans
            .get(exit_id.0 as usize)
            .ok_or_else(|| self.error(format!("unknown side exit {exit_id:?}")))?;

        let resume = self.builder.create_block();

        // If the snapshot contains no dynamic SSA values, every guard using this
        // exit can share one cold materialization stub. This removes duplicated
        // side-exit code without introducing block parameters or extending live
        // ranges on the hot path.
        if plan.dynamic_values.is_empty() {
            let key = (exit_id.0, self.native_budget_remaining);
            if let Some(&stop) = self.shared_constant_exit_blocks.get(&key) {
                let (if_true, if_false) = if exit_when_true { (stop, resume) } else { (resume, stop) };
                let brif = self.builder.ins().brif(condition, if_true, &[], if_false, &[]);
                self.weigh_exit_branch(brif, exit_id, exit_when_true);
                self.builder.switch_to_block(resume);
                return Ok(());
            }

            let stop = self.builder.create_block();
            self.builder.set_cold_block(stop);
            self.shared_constant_exit_blocks.insert(key, stop);
            let (if_true, if_false) = if exit_when_true { (stop, resume) } else { (resume, stop) };
            let brif = self.builder.ins().brif(condition, if_true, &[], if_false, &[]);
            self.weigh_exit_branch(brif, exit_id, exit_when_true);

            self.builder.switch_to_block(stop);
            self.materialize_exit_or_native_link(&plan)?;
            self.builder.switch_to_block(resume);
            return Ok(());
        }

        let stop = self.builder.create_block();
        self.builder.set_cold_block(stop);
        let (if_true, if_false) = if exit_when_true { (stop, resume) } else { (resume, stop) };
        let brif = self.builder.ins().brif(condition, if_true, &[], if_false, &[]);
        self.weigh_exit_branch(brif, exit_id, exit_when_true);

        self.builder.switch_to_block(stop);
        self.materialize_exit_or_native_link(&plan)?;

        self.builder.switch_to_block(resume);
        Ok(())
    }

    /// PGO: the measured counts of side exit `exit` on the `brif` guarding
    /// it. A preheader guard runs once per native entry, a body guard once
    /// per iteration (completed iterations plus the final one per entry).
    fn weigh_exit_branch(&mut self, brif: lir::Inst, exit: SideExitId, exit_when_true: bool) {
        let Some(profile) = self.profile else { return };
        let taken = profile.exit_hits.get(exit.0 as usize).copied().unwrap_or(0);
        let executions = if self.in_preheader { profile.entries } else { profile.iterations.saturating_add(profile.entries) }.max(taken);
        let continued = executions.saturating_sub(taken).max(1);
        let (then_count, else_count) = if exit_when_true { (taken, continued) } else { (continued, taken) };
        self.builder.func.set_branch_weights(brif, then_count, else_count);
    }

    fn emit_unconditional_side_exit(
        &mut self,
        exit_id: SideExitId,
    ) -> Result<(), TracingJitError> {
        let exit_plans = self.exit_plans;
        let plan = exit_plans
            .get(exit_id.0 as usize)
            .ok_or_else(|| self.error(format!("unknown side exit {exit_id:?}")))?;
        self.materialize_exit_or_native_link(&plan)
    }

    /// Materialize an exit either into a stitched child trace or back to Rust.
    /// This is shared by conditional guard exits and unconditional terminators so
    /// hot branch side traces get the same native-to-native path as loop tails.
    fn materialize_exit_or_native_link(
        &mut self,
        plan: &CompiledExitPlan,
    ) -> Result<(), TracingJitError> {
        // An exit stub ends in a return or a jump to another member: it
        // dominates nothing that follows. A value first lowered while
        // materializing it (an entry value only its snapshot names) must not
        // stay cached for the hot path.
        let saved_values = self.values.to_vec();
        let saved_addresses = self.heap_addresses.to_vec();
        let result = self.materialize_exit_stub(plan);
        self.values.copy_from_slice(&saved_values);
        self.heap_addresses.copy_from_slice(&saved_addresses);
        result
    }

    fn materialize_exit_stub(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
        if !plan.native_linkable {
            return self.materialize_side_exit(plan);
        }
        // A link to another member of this region is a direct jump.
        if let ExitTarget::Trace(child) = plan.target {
            if let Some(start) = self.region.as_ref().and_then(|region| region.starts.get(&child).copied()) {
                return self.materialize_region_link(plan, child, start);
            }
        }

        // Stitching updates a stable per-trace u32 child table. Generated code
        // probes its own exit slot directly; u32::MAX means the edge still needs
        // manager-level processing. Once stitched, frame state is materialized and
        // TRACE_RESULT_LINK returns to the native dispatcher, not to Rust.
        let child = self.builder.ins().load(
            types::I32,
            Self::mem(self.memory.links),
            self.current_links,
            (plan.id.0 as i32).saturating_mul(std::mem::size_of::<u32>() as i32),
        );
        let linked = self.builder.ins().icmp_imm(IntCC::NotEqual, child, -1);
        let linked_block = self.builder.create_block();
        let slow_exit = self.builder.create_block();
        // A nested native-link stub must not split an otherwise contiguous hot loop.
        if self.builder.current_block().is_some_and(|block| self.builder.func.blocks[block.index()].cold) {
            self.builder.set_cold_block(linked_block);
        }
        self.builder.set_cold_block(slow_exit);
        self.builder.ins().brif(linked, linked_block, &[], slow_exit, &[]);

        self.builder.switch_to_block(linked_block);
        self.materialize_native_link(plan, child)?;

        self.builder.switch_to_block(slow_exit);
        self.materialize_side_exit(plan)
    }

    fn materialize_native_link(
        &mut self,
        plan: &CompiledExitPlan,
        child: Value,
    ) -> Result<(), TracingJitError> {
        let completed = if let Some(remaining) = self.native_budget_remaining {
            let initial = self.builder.ins().iconst(
                types::I64,
                self.native_budget_initial as i64,
            );
            let completed = self.builder.ins().isub(initial, remaining);
            self.builder.ins().ireduce(types::I32, completed)
        } else {
            self.builder.ins().iconst(types::I32, 0)
        };
        self.builder.ins().store(
            Self::mem(self.memory.act),
            completed,
            self.activation,
            offset_of!(TraceActivation, native_iterations) as i32,
        );
        self.profile_exit(plan.id, completed);
        self.store_link_writes(plan)?;

        self.builder.ins().store(
            Self::mem(self.memory.act),
            child,
            self.activation,
            offset_of!(TraceActivation, next_trace) as i32,
        );
        let result = self.builder.ins().iconst(types::I32, TRACE_RESULT_LINK as i64);
        self.emit_return(result);
        Ok(())
    }

    /// For each typed entry of `child`: define the value its guard would
    /// produce from the word this link just wrote, and set its `known` flag;
    /// clear the flag when the link cannot pass it.
    fn pass_typed_entries(
        &mut self,
        plan: &CompiledExitPlan,
        child: TraceId,
        region: &CraneliftRegion,
    ) -> Result<(), TracingJitError> {
        let Some(entries) = region.typed.get(&child) else { return Ok(()); };
        for typed in entries {
            let passed = match region_pass(self.trace, plan, typed.slot, typed.rep) {
                // An unwritten slot passes one of this member's own guarded
                // entries: only if its guard already ran on the way to this
                // exit (it is cached exactly when it dominates the stub).
                // Lowering it here would run that guard inside the stub, whose
                // failure can lead back into the same shared stub: a native
                // cycle that never makes progress.
                Some(RegionPass::Value { value, boxed: false, .. })
                    if self.cached_value(self.trace.canonical_value(value)).is_none() => None,
                Some(RegionPass::Value { value, rep: source, boxed }) => {
                    let value = self.lower_value(value)?;
                    Some(match (source, typed.rep) {
                        (TraceRep::F64, TraceRep::F64) if boxed => {
                            // Boxing canonicalizes NaN; so does the unboxed pass.
                            let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
                            let canonical = self.builder.ins().f64const(f64::from_bits(CANONICAL_NAN));
                            self.builder.ins().select(is_nan, canonical, value)
                        }
                        (TraceRep::F64, TraceRep::F64) => value,
                        (TraceRep::Int32, TraceRep::F64) => self.builder.ins().fcvt_from_sint(types::F64, value),
                        (TraceRep::UInt32, TraceRep::F64) => self.builder.ins().fcvt_from_uint(types::F64, value),
                        _ => value,
                    })
                }
                Some(RegionPass::Number(number)) => Some(match typed.rep {
                    TraceRep::F64 => self.builder.ins().f64const(number),
                    TraceRep::UInt32 => self.builder.ins().iconst(types::I32, number as u32 as i32 as i64),
                    _ => self.builder.ins().iconst(types::I32, number as i32 as i64),
                }),
                None => None,
            };
            match (passed, typed.known) {
                (Some(value), known) => {
                    self.builder.def_var(typed.value, value);
                    if let Some(known) = known {
                        let set = self.builder.ins().iconst(types::I8, 1);
                        self.builder.def_var(known, set);
                    }
                }
                (None, Some(known)) => {
                    let clear = self.builder.ins().iconst(types::I8, 0);
                    self.builder.def_var(known, clear);
                }
                (None, None) => {
                    return Err(self.error("region link cannot pass an always-known head entry"));
                }
            }
        }
        Ok(())
    }

    /// The head's region prologue, on the function-entry edge only: guard and
    /// unbox every always-known entry straight from the frame word. Those
    /// guards' exits write nothing and resume at the anchor, so performing them
    /// before the head's other entry checks preserves semantics. Ends in the
    /// head's start block.
    fn emit_region_prologue(&mut self, start: Block) -> Result<(), TracingJitError> {
        let entries = self
            .region
            .as_ref()
            .and_then(|region| region.typed.get(&self.trace.id).cloned())
            .unwrap_or_default();
        // Exit stubs below cache relocation words; define them here, where
        // they dominate every stub of the prologue.
        self.preload_invocation_invariants();
        for typed in entries.iter().filter(|typed| typed.known.is_none()) {
            // Not cached: this block does not dominate the head's body.
            let word = self.load_frame_slot(typed.slot, TraceRep::Tagged);
            let value = match typed.rep {
                TraceRep::F64 => self.guard_numeric(word, typed.exit)?,
                TraceRep::Int32 => self.guard_int32_numeric(word, typed.exit)?,
                TraceRep::UInt32 => self.guard_uint32_numeric(word, typed.exit)?,
                other => return Err(self.error(format!("unsupported typed region entry {other:?}"))),
            };
            self.builder.def_var(typed.value, value);
        }
        self.builder.ins().jump(start, &[]);
        self.builder.switch_to_block(start);
        Ok(())
    }

    /// Entry read of a type-guarded slot inside a region: the unboxed value an
    /// internal link passed, or the ordinary guard when the edge (a link that
    /// only had a boxed word) passed nothing. None outside regions or for
    /// entries links do not pass.
    fn region_typed_entry(
        &mut self,
        source: TraceValueId,
        rep: TraceRep,
        exit: SideExitId,
    ) -> Result<Option<Value>, TracingJitError> {
        let Some(region) = self.region.as_ref() else { return Ok(None); };
        let source = self.trace.canonical_value(source);
        let slot = match self.trace.value(source).map(|info| &info.origin) {
            Some(TraceValueOrigin::EntrySlot { frame, slot }) if frame.0 == 0 => *slot,
            _ => return Ok(None),
        };
        let Some(typed) = region
            .typed
            .get(&self.trace.id)
            .and_then(|entries| entries.iter().find(|typed| typed.slot == slot && typed.rep == rep && typed.exit == exit))
            .cloned()
        else {
            return Ok(None);
        };
        let Some(known) = typed.known else {
            // Every edge into the head defined it: the prologue or a link.
            return Ok(Some(self.builder.use_var(typed.value)));
        };
        // The boxed word stays read unconditionally: other users (exit
        // snapshots) may need it, and it must dominate them.
        let tagged = self.lower_value(source)?;
        let flag = self.builder.use_var(known);
        let passed = self.builder.use_var(typed.value);
        let check = self.builder.create_block();
        let have = self.builder.create_block();
        // Only an edge that could not pass the value guards it.
        self.builder.set_cold_block(check);
        self.builder.append_block_param(have, clif_type(rep));
        self.builder.ins().brif(flag, have, &[passed.into()], check, &[]);
        self.builder.switch_to_block(check);
        let guarded = match rep {
            TraceRep::F64 => self.guard_numeric(tagged, exit)?,
            TraceRep::Int32 => self.guard_int32_numeric(tagged, exit)?,
            TraceRep::UInt32 => self.guard_uint32_numeric(tagged, exit)?,
            other => return Err(self.error(format!("unsupported typed region entry {other:?}"))),
        };
        self.builder.ins().jump(have, &[guarded.into()]);
        self.builder.switch_to_block(have);
        Ok(Some(self.builder.block_params(have)[0]))
    }

    /// Store the module variables the loop kept in phis back to their VM
    /// slots. Exit blocks are cold: the slot address is read from the current
    /// relocation table, never from (or into) the binding cache.
    /// Sunk objects and runtime-owned constants are left to Rust.
    fn store_absolute_writes(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
        for &(address, source) in &plan.absolute_writes {
            let word = match source {
                ExitWriteSource::Dynamic(index) => {
                    let dynamic = plan
                        .dynamic_values
                        .get(index as usize)
                        .copied()
                        .ok_or_else(|| self.error("side-exit dynamic value index out of bounds"))?;
                    let source_rep = self.value_rep(dynamic.value)?;
                    let value = self.lower_value(dynamic.value)?;
                    self.materialize_exit_word(value, source_rep, TraceRep::Tagged)?
                }
                ExitWriteSource::Constant(constant) => {
                    let source_rep = match constant {
                        TraceConstant::Int32(_) => TraceRep::Int32,
                        TraceConstant::F64Bits(_) => TraceRep::F64,
                        TraceConstant::Null | TraceConstant::Bool(_) | TraceConstant::NumBits(_)
                        | TraceConstant::StableTagged(_) => TraceRep::Tagged,
                        TraceConstant::String(_) | TraceConstant::BuiltinClass(_) => continue,
                    };
                    let value = self.lower_constant(constant)?;
                    self.materialize_exit_word(value, source_rep, TraceRep::Tagged)?
                }
                ExitWriteSource::Virtual(_) => continue,
            };
            let pointer = self.vm_binding_word_uncached(VmBindingKind::ValueAddress, address)?;
            let flags = self.absolute_mem(address);
            self.builder.ins().store(flags, word, pointer, 0);
        }
        Ok(())
    }

    /// Frame writes that turn this exit's state into the linked child's entry
    /// state (dynamic values and reconstructible constants).
    fn store_link_writes(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
        self.store_absolute_writes(plan)?;
        for write in &plan.writes {
            let word = match write.source {
                ExitWriteSource::Dynamic(index) => {
                    let dynamic = plan
                        .dynamic_values
                        .get(index as usize)
                        .copied()
                        .ok_or_else(|| self.error("side-exit dynamic value index out of bounds"))?;
                    let source_rep = self.value_rep(dynamic.value)?;
                    let value = self.lower_value(dynamic.value)?;
                    self.materialize_exit_word(value, source_rep, dynamic.target_rep)?
                }
                ExitWriteSource::Constant(constant) => {
                    let source_rep = match constant {
                        TraceConstant::Int32(_) => TraceRep::Int32,
                        TraceConstant::F64Bits(_) => TraceRep::F64,
                        TraceConstant::Null | TraceConstant::Bool(_) | TraceConstant::NumBits(_)
                        | TraceConstant::StableTagged(_) => TraceRep::Tagged,
                        TraceConstant::String(_) | TraceConstant::BuiltinClass(_) => {
                            return Err(self.error("runtime-owned constant reached native trace link"));
                        }
                    };
                    let value = self.lower_constant(constant)?;
                    self.materialize_exit_word(value, source_rep, write.target_rep)?
                }
                ExitWriteSource::Virtual(_) => {
                    return Err(self.error("sunk object reached a native trace link"));
                }
            };
            self.store_frame_word(write.slot, word);
        }
        Ok(())
    }

    /// Stage the words Rust needs to materialize this exit's sunk objects.
    /// Runs in a cold exit block, so nothing loaded here may enter a cache.
    fn store_exit_virtual_words(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
        if plan.virtual_words.is_empty() {
            return Ok(());
        }
        let buffer = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.act),
            self.activation,
            offset_of!(TraceActivation, exit_virtual_words) as i32,
        );
        for &(index, word) in &plan.virtual_words {
            let value = match word {
                ExitVirtualWord::Kind(kind) => {
                    let (binding, raw) = object_kind_binding(kind);
                    self.vm_binding_word_uncached(binding, raw)?
                }
                ExitVirtualWord::Dynamic(dynamic) => {
                    let dynamic = plan
                        .dynamic_values
                        .get(dynamic as usize)
                        .copied()
                        .ok_or_else(|| self.error("side-exit dynamic value index out of bounds"))?;
                    let source_rep = self.value_rep(dynamic.value)?;
                    let value = self.lower_value(dynamic.value)?;
                    self.materialize_exit_word(value, source_rep, TraceRep::Tagged)?
                }
            };
            self.builder.ins().store(
                Self::trusted_mem(),
                value,
                buffer,
                index as i32 * std::mem::size_of::<u64>() as i32,
            );
        }
        Ok(())
    }

    /// `vm_binding_word` for code off the main path: no cached base or word.
    fn vm_binding_word_uncached(&mut self, kind: VmBindingKind, raw: u64) -> Result<Value, TracingJitError> {
        let slot = *self
            .vm_binding_slots
            .get(&VmBindingKey::new(kind, raw))
            .ok_or_else(|| self.error(format!("missing VM binding {kind:?} for {raw:#x}")))?;
        let table = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.act),
            self.activation,
            offset_of!(TraceActivation, vm_bindings) as i32,
        );
        Ok(self.builder.ins().load(types::I64, Self::mem(self.memory.binding).with_invariant(true), table, slot as i32 * 8))
    }

    /// A native link to another member of this region: materialize the child's
    /// entry state, honor the dispatcher's tier-up and link-budget protocol,
    /// then jump to the member's start block instead of returning to the
    /// dispatcher. Exactly what the dispatcher would do, minus the return, the
    /// indirect call and the child's prologue.
    fn materialize_region_link(
        &mut self,
        plan: &CompiledExitPlan,
        child: TraceId,
        start: Block,
    ) -> Result<(), TracingJitError> {
        let region = self.region.clone().ok_or_else(|| self.error("region link outside a region"))?;
        let completed = if let Some(remaining) = self.native_budget_remaining {
            let initial = self.builder.ins().iconst(types::I64, self.native_budget_initial as i64);
            let completed = self.builder.ins().isub(initial, remaining);
            self.builder.ins().ireduce(types::I32, completed)
        } else {
            self.builder.ins().iconst(types::I32, 0)
        };
        self.profile_exit(plan.id, completed);
        self.store_link_writes(plan)?;
        self.pass_typed_entries(plan, child, &region)?;

        let fuel = self.builder.create_block();
        let spend = self.builder.create_block();
        let decrement = self.builder.create_block();
        let enter = self.builder.create_block();
        let yield_to_dispatcher = self.builder.create_block();
        self.builder.set_cold_block(yield_to_dispatcher);
        // A link taken from a cold exit stub (a guard failing inside a loop
        // body) must not split that otherwise contiguous hot loop: keep the
        // whole link path out of line with its stub.
        if self.builder.current_block().is_some_and(|block| self.builder.func.blocks[block.index()].cold) {
            for block in [fuel, spend, decrement, enter] {
                self.builder.set_cold_block(block);
            }
        }
        let remaining_offset = offset_of!(TraceActivation, dispatch_links_remaining) as i32;

        // Upgraded code is waiting: yield with the child state materialized.
        let pending = self.builder.ins().load(types::I32, Self::trusted_mem(), region.tier_up, 0);
        self.builder.ins().brif(pending, yield_to_dispatcher, &[], fuel, &[]);

        self.builder.switch_to_block(fuel);
        let remaining = self.builder.ins().load(types::I32, Self::mem(self.memory.act), self.activation, remaining_offset);
        let unlimited = self.builder.ins().icmp_imm(IntCC::Equal, remaining, -1);
        self.builder.ins().brif(unlimited, enter, &[], spend, &[]);

        // The link that would exhaust the budget is not spent here: returning
        // TRACE_RESULT_LINK makes the dispatcher spend it (1 -> 0) and yield.
        // Spending it here as well would wrap 0 to u32::MAX (unlimited).
        self.builder.switch_to_block(spend);
        let exhausted = self.builder.ins().icmp_imm(IntCC::UnsignedLessThanOrEqual, remaining, 1);
        self.builder.ins().brif(exhausted, yield_to_dispatcher, &[], decrement, &[]);

        self.builder.switch_to_block(decrement);
        let left = self.builder.ins().iadd_imm(remaining, -1);
        self.builder.ins().store(Self::mem(self.memory.act), left, self.activation, remaining_offset);
        self.builder.ins().jump(enter, &[]);

        // The child runs as if the dispatcher had entered it: its id names
        // later returns, its relocation table is the current one.
        self.builder.switch_to_block(enter);
        let child_id = self.builder.ins().iconst(types::I32, child.0 as i64);
        self.builder.ins().store(
            Self::mem(self.memory.act),
            child_id,
            self.activation,
            offset_of!(TraceActivation, next_trace) as i32,
        );
        let offset = i32::try_from(child.0 as usize * std::mem::size_of::<usize>())
            .map_err(|_| self.error("trace id exceeds the region binding-table offset range"))?;
        let bindings = self.builder.ins().load(self.pointer_type, Self::trusted_mem(), region.binding_tables, offset);
        self.builder.ins().store(
            Self::mem(self.memory.act),
            bindings,
            self.activation,
            offset_of!(TraceActivation, vm_bindings) as i32,
        );
        self.builder.ins().jump(start, &[]);

        // Exactly what the dispatcher sees after a materialized link.
        self.builder.switch_to_block(yield_to_dispatcher);
        self.builder.ins().store(
            Self::mem(self.memory.act),
            completed,
            self.activation,
            offset_of!(TraceActivation, native_iterations) as i32,
        );
        let child_id = self.builder.ins().iconst(types::I32, child.0 as i64);
        self.builder.ins().store(
            Self::mem(self.memory.act),
            child_id,
            self.activation,
            offset_of!(TraceActivation, next_trace) as i32,
        );
        let result = self.builder.ins().iconst(types::I32, TRACE_RESULT_LINK as i64);
        self.emit_return(result);
        Ok(())
    }

    fn materialize_side_exit(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
        // Preserve a cheap measure of how much useful native work this entry did.
        // The counter stays in SSA; only cold side exits write it to activation.
        let completed = if let Some(remaining) = self.native_budget_remaining {
            let initial = self.builder.ins().iconst(
                types::I64,
                self.native_budget_initial as i64,
            );
            let completed = self.builder.ins().isub(initial, remaining);
            self.builder.ins().ireduce(types::I32, completed)
        } else {
            self.builder.ins().iconst(types::I32, 0)
        };
        self.builder.ins().store(
            Self::mem(self.memory.act),
            completed,
            self.activation,
            offset_of!(TraceActivation, native_iterations) as i32,
        );
        self.profile_exit(plan.id, completed);

        // Dynamic snapshot values are already available in native SSA. Commit
        // them directly to the architectural register banks on the cold exit path
        // instead of bouncing through TraceActivation::exit_values and copying them
        // again in Rust. Runtime-owned constants remain a Rust-side concern.
        for write in &plan.writes {
            let ExitWriteSource::Dynamic(index) = write.source else { continue; };
            let dynamic = plan
                .dynamic_values
                .get(index as usize)
                .copied()
                .ok_or_else(|| self.error("side-exit dynamic value index out of bounds"))?;
            let source_rep = self.value_rep(dynamic.value)?;
            let value = self.lower_value(dynamic.value)?;
            let word = self.materialize_exit_word(value, source_rep, dynamic.target_rep)?;
            self.store_frame_word(write.slot, word);
        }
        self.store_absolute_writes(plan)?;
        self.store_exit_virtual_words(plan)?;

        let id = self
            .builder
            .ins()
            .iconst(types::I32, plan.id.0 as i64);
        self.builder.ins().store(
            Self::mem(self.memory.act),
            id,
            self.activation,
            offset_of!(TraceActivation, exit_id) as i32,
        );
        let result = self
            .builder
            .ins()
            .iconst(types::I32, TRACE_RESULT_SIDE_EXIT as i64);
        self.emit_return(result);
        Ok(())
    }

    fn call_scalar_helper(&mut self, address: usize, args: &[Value]) -> Value {
        let func_ref = *self
            .scalar_helper_refs
            .get(&address)
            .unwrap_or_else(|| panic!("unregistered scalar helper at {address:#x}"));
        let call = self.builder.ins().call(func_ref, args);
        self.builder.inst_results(call)[0]
    }

    fn trace_value_may_be_heap(&self, value: TraceValueId) -> Result<bool, TracingJitError> {
        let value = self.trace.value(value).ok_or_else(|| self.error("unknown heap-store value"))?;
        Ok(matches!(value.ty, TraceType::Any))
    }

    /// Guard a tagged Napalm value as a particular JIT-visible heap kind and return
    /// `(entry_ptr, current_gc_object_address, packed_metadata)`. The handle-table
    /// entry is stable; the MMTk object address itself is reloaded on every native
    /// operation.
    fn guard_heap_entry_kind(
        &mut self,
        entry: Value,
        expected: TraceHeapKind,
        exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let metadata = self.heap_entry_metadata(
            entry,
            expected != TraceHeapKind::Promise,
        );
        let kind_mask = self
            .builder
            .ins()
            .iconst(types::I32, TRACE_HEAP_KIND_MASK as i64);
        let kind = self.builder.ins().band(metadata, kind_mask);
        let wrong_kind = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::NotEqual, kind, expected as i64);
        self.emit_side_exit(exit, wrong_kind)?;
        Ok(metadata)
    }

    fn guard_heap_entry_with_metadata(
        &mut self,
        tagged: Value,
        expected: TraceHeapKind,
        exit: SideExitId,
    ) -> Result<(Value, Value, Value), TracingJitError> {
        let (entry, address) = self.guard_live_heap_entry(tagged, exit)?;
        let metadata = self.guard_heap_entry_kind(entry, expected, exit)?;
        Ok((entry, address, metadata))
    }

    fn guard_heap_entry(
        &mut self,
        tagged: Value,
        expected: TraceHeapKind,
        exit: SideExitId,
    ) -> Result<(Value, Value), TracingJitError> {
        let (entry, address, _) =
            self.guard_heap_entry_with_metadata(tagged, expected, exit)?;
        Ok((entry, address))
    }

    #[inline]
    pub(crate) fn runtime_heap_kind(kind: TraceHeapObjectKind) -> TraceHeapKind {
        match kind {
            TraceHeapObjectKind::String => TraceHeapKind::String,
            TraceHeapObjectKind::List => TraceHeapKind::List,
            TraceHeapObjectKind::Map => TraceHeapKind::Map,
            TraceHeapObjectKind::Cell => TraceHeapKind::Cell,
            TraceHeapObjectKind::Instance => TraceHeapKind::Instance,
            TraceHeapObjectKind::Promise => TraceHeapKind::Promise,
            TraceHeapObjectKind::Range => TraceHeapKind::Range,
            TraceHeapObjectKind::Closure => TraceHeapKind::Closure,
            TraceHeapObjectKind::Fiber => TraceHeapKind::Fiber,
            TraceHeapObjectKind::Module => TraceHeapKind::Module,
            TraceHeapObjectKind::Class => TraceHeapKind::Class,
            TraceHeapObjectKind::Foreign => TraceHeapKind::Foreign,
        }
    }

    fn proven_heap_entry_kind(&self, value: TraceValueId) -> Option<TraceHeapObjectKind> {
        let value = self.trace.canonical_value(value);
        let TraceValueOrigin::InstResult { node } = &self.trace.value(value)?.origin else {
            return None;
        };
        match &self.trace.nodes.get(*node)?.kind {
            TraceInst::GuardHeapObject { kind, .. } => Some(*kind),
            _ => None,
        }
    }

    /// Resolve only the generic heap proof for a TraceValue. Kind-specific users
    /// layer their own proof on top of this cache. This avoids repeating tag tests,
    /// handle-table addressing and the liveness load when the same dynamic value is
    /// consumed by GuardClass, IsInstance and a concrete heap operation.
    fn live_heap_entry_for_value(
        &mut self,
        value: TraceValueId,
        exit: SideExitId,
    ) -> Result<(Value, Value), TracingJitError> {
        let canonical = self.trace.canonical_value(value);
        if let Some(&entry) = self.heap_live_entries.get(&canonical) {
            return Ok(entry);
        }

        // A GuardHeapObject result is itself the stable TraceHeapEntry pointer.
        if self.proven_heap_entry_kind(canonical).is_some() {
            let entry = self.lower_value(canonical)?;
            let address = if let Some(address) = self
                .heap_addresses
                .get(canonical.0 as usize)
                .and_then(|address| *address)
            {
                address
            } else {
                let address = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.sidecar_address),
                    entry,
                    offset_of!(TraceHeapEntry, address) as i32,
                );
                let dead = self.builder.ins().icmp_imm_u(IntCC::Equal, address, 0);
                self.emit_side_exit(exit, dead)?;
                address
            };
            let result = (entry, address);
            self.heap_live_entries.insert(canonical, result);
            return Ok(result);
        }

        let tagged = self.lower_value(canonical)?;
        let result = self.guard_live_heap_entry(tagged, exit)?;
        self.heap_live_entries.insert(canonical, result);
        Ok(result)
    }

    /// Resolve a heap operand that may already be a stable sidecar entry produced
    /// by GuardHeapObject. The backend may reuse the current moving address inside
    /// one GC epoch; every full runtime/call boundary invalidates that local cache.
    fn heap_entry_for_value(
        &mut self,
        value: TraceValueId,
        expected: TraceHeapKind,
        exit: SideExitId,
    ) -> Result<(Value, Value), TracingJitError> {
        let canonical = self.trace.canonical_value(value);
        if let Some(&entry) = self.heap_entries.get(&(canonical, expected as u32)) {
            return Ok(entry);
        }

        let proven = self
            .proven_heap_entry_kind(canonical)
            .map(Self::runtime_heap_kind)
            == Some(expected);
        let (entry, address) = self.live_heap_entry_for_value(canonical, exit)?;
        if !proven {
            let _ = self.guard_heap_entry_kind(entry, expected, exit)?;
        }
        let result = (entry, address);
        self.heap_entries.insert((canonical, expected as u32), result);
        Ok(result)
    }

    fn heap_entry_with_metadata_for_value(
        &mut self,
        value: TraceValueId,
        expected: TraceHeapKind,
        exit: SideExitId,
    ) -> Result<(Value, Value, Value), TracingJitError> {
        let (entry, address) = self.heap_entry_for_value(value, expected, exit)?;
        let metadata = self.heap_entry_metadata(
            entry,
            expected != TraceHeapKind::Promise,
        );
        Ok((entry, address, metadata))
    }

    /// Resolve a value already proven to carry the heap tag. The returned
    /// sidecar entry is stable, while `address` is valid only until the next full
    /// runtime/GC epoch.
    fn live_heap_entry_from_heap_tagged(
        &mut self,
        tagged: Value,
        exit: SideExitId,
    ) -> Result<(Value, Value), TracingJitError> {
        let payload_mask = self.builder.ins().iconst(types::I64, PAYLOAD_MASK as i64);
        let handle = self.builder.ins().band(tagged, payload_mask);
        let chunk_index = self
            .builder
            .ins()
            .ushr_imm_u(handle, TRACE_HEAP_CHUNK_BITS as i64);
        let entry_index_mask = self
            .builder
            .ins()
            .iconst(types::I64, TRACE_HEAP_CHUNK_MASK as i64);
        let entry_index = self.builder.ins().band(handle, entry_index_mask);

        // 64-bit hosts are required by this JIT. Make the addressing-mode
        // strength reduction explicit instead of relying on backend legalization.
        let chunk_offset = self.builder.ins().ishl_imm(chunk_index, 3);
        let chunks = self.heap_chunks_base();
        let chunk_slot = self.builder.ins().iadd(chunks, chunk_offset);
        let chunk = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.sidecar),
            chunk_slot,
            0,
        );

        let entry_offset = if std::mem::size_of::<TraceHeapEntry>() == 48 {
            // entry * 48 == entry * (32 + 16). This maps directly to two shifts
            // and an add on every supported 64-bit backend.
            let x32 = self.builder.ins().ishl_imm(entry_index, 5);
            let x16 = self.builder.ins().ishl_imm(entry_index, 4);
            self.builder.ins().iadd(x32, x16)
        } else {
            let stride = self.builder.ins().iconst(
                types::I64,
                std::mem::size_of::<TraceHeapEntry>() as i64,
            );
            self.builder.ins().imul(entry_index, stride)
        };
        let entry = self.builder.ins().iadd(chunk, entry_offset);
        // A heap-tagged word always names an entry of an installed handle
        // chunk, and chunks are never freed or moved while the VM lives.
        // Stated, it lets LLVM hoist conditional sidecar loads out of loops.
        if self.for_llvm {
            self.builder.ins().assume_dereferenceable(
                entry,
                std::mem::size_of::<TraceHeapEntry>() as u32,
                std::mem::align_of::<TraceHeapEntry>() as u32,
            );
        }

        let address = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.sidecar_address),
            entry,
            offset_of!(TraceHeapEntry, address) as i32,
        );
        let dead = self.builder.ins().icmp_imm_u(IntCC::Equal, address, 0);
        let dead = self.bool32(dead);
        self.emit_side_exit(exit, dead)?;

        Ok((entry, address))
    }

    fn guard_live_heap_entry(
        &mut self,
        tagged: Value,
        exit: SideExitId,
    ) -> Result<(Value, Value), TracingJitError> {
        let heap_mask = self.builder.ins().iconst(types::I64, TAG_HEAP_MASK as i64);
        let heap_tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
        let masked = self.builder.ins().band(tagged, heap_mask);
        let is_heap = self.builder.ins().icmp(IntCC::Equal, masked, heap_tag);
        let is_heap = self.bool32(is_heap);
        let not_heap = self.bool_not(is_heap);
        self.emit_side_exit(exit, not_heap)?;

        self.live_heap_entry_from_heap_tagged(tagged, exit)
    }

    #[inline(always)]
    fn heap_metadata_payload(&mut self, metadata: Value) -> Value {
        self.builder
            .ins()
            .ushr_imm_u(metadata, TRACE_HEAP_METADATA_SHIFT as i64)
    }

    fn guard_uncontracted_store(&mut self, entry: Value, exit: SideExitId) -> Result<(), TracingJitError> {
        let contract = self.builder.ins().load(types::I32, Self::mem(self.memory.sidecar_contract), entry,
            offset_of!(TraceHeapEntry, has_contract) as i32);
        let invalid = self.builder.ins().icmp_imm(IntCC::NotEqual, contract, 0);
        self.emit_side_exit(exit, invalid)
    }

    /// The List's contracts are all `List<Num>` (see TRACE_LIST_ELEMENTS_NUMBER).
    /// Read uncached: installing a contract republishes the metadata.
    fn guard_numeric_list_store(&mut self, entry: Value, exit: SideExitId) -> Result<(), TracingJitError> {
        let metadata = self.heap_entry_metadata(entry, false);
        let payload = self.heap_metadata_payload(metadata);
        let invalid = self
            .builder
            .ins()
            .icmp_imm(IntCC::NotEqual, payload, TRACE_LIST_ELEMENTS_NUMBER as i64);
        self.emit_side_exit(exit, invalid)
    }

    fn guard_map_shape_metadata(
        &mut self,
        metadata: Value,
        expected: u32,
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        let shape = self.heap_metadata_payload(metadata);
        let expected = self.vm_binding_i32(VmBindingKind::ShapeId, expected)?;
        let fail = self
            .builder
            .ins()
            .icmp(IntCC::NotEqual, shape, expected);
        self.emit_side_exit(exit, fail)
    }

    fn guard_map_shape_once(
        &mut self,
        map: TraceValueId,
        metadata: Value,
        expected: u32,
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        let key = (self.trace.canonical_value(map), expected);
        if self.map_shape_proofs.contains(&key) {
            return Ok(());
        }
        let shape = self.heap_metadata_payload(metadata);
        let expected_shape = self.vm_binding_i32(VmBindingKind::ShapeId, expected)?;
        let fail = self.builder.ins().icmp(IntCC::NotEqual, shape, expected_shape);
        self.emit_side_exit(exit, fail)?;
        // Path-sensitive: dominated by the guard. It never claims the shape
        // survives a runtime call.
        if self.for_llvm {
            let matched = self.builder.ins().icmp(IntCC::Equal, shape, expected_shape);
            self.builder.ins().assume(matched);
        }
        self.map_shape_proofs.insert(key);
        Ok(())
    }

    fn guard_string_bytes_once(
        &mut self,
        key_value: TraceValueId,
        tagged: Value,
        expected: &[u8],
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        let key_value = self.trace.canonical_value(key_value);
        // LoadConst strings are materialized by the recorder as StableTagged VM
        // roots. `expected` was obtained from this exact key on the recorded path,
        // so replaying a byte-by-byte equality guard would prove a compile-time
        // identity again on every native iteration.
        if self.trace.value(key_value).is_some_and(|value| {
            matches!(
                &value.origin,
                TraceValueOrigin::Constant(TraceConstant::StableTagged(_))
            )
        }) {
            return Ok(());
        }

        let proof = (key_value, Vec::from(expected));
        if self.string_key_proofs.contains(&proof) {
            return Ok(());
        }
        self.guard_string_bytes(tagged, expected, exit)?;
        self.string_key_proofs.insert(proof);
        Ok(())
    }

    /// Guard a dynamic Napalm String against canonical shape-key bytes. The heap
    /// handle itself is deliberately not compared: handles are recyclable. The
    /// String sidecar packs UTF-8 byte length in the metadata high bits and keeps
    /// an Arc-backed stable data pointer, so the guard is exact and GC-safe.
    fn guard_string_bytes(
        &mut self,
        tagged: Value,
        expected: &[u8],
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        debug_assert!(expected.len() <= 64);
        let (entry, _, metadata) =
            self.guard_heap_entry_with_metadata(tagged, TraceHeapKind::String, exit)?;
        let byte_len = self.heap_metadata_payload(metadata);
        let wrong_len = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::NotEqual, byte_len, expected.len() as i64);
        self.emit_side_exit(exit, wrong_len)?;

        // Fold the complete key comparison into one integer mismatch accumulator:
        //     mismatch |= load(chunk) ^ expected(chunk)
        // followed by one cold branch. This avoids one icmp + boolean AND per
        // chunk and gives Cranelift a compact straight-line sequence to schedule.
        let data = self.heap_entry_data(entry);
        let mut mismatch: Option<Value> = None;
        let mut offset = 0usize;

        let mut accumulate = |state: &mut Self, diff: Value| {
            mismatch = Some(match mismatch {
                Some(previous) => state.builder.ins().bor(previous, diff),
                None => diff,
            });
        };

        while offset + 8 <= expected.len() {
            let mut chunk = [0u8; 8];
            chunk.copy_from_slice(&expected[offset..offset + 8]);
            let actual = self.builder.ins().load(
                types::I64,
                Self::mem(self.memory.str).with_invariant(self.memory.epoch_free),
                data,
                offset as i32,
            );
            let wanted = self
                .builder
                .ins()
                .iconst(types::I64, u64::from_ne_bytes(chunk) as i64);
            let diff = self.builder.ins().bxor(actual, wanted);
            accumulate(self, diff);
            offset += 8;
        }

        if offset + 4 <= expected.len() {
            let mut chunk = [0u8; 4];
            chunk.copy_from_slice(&expected[offset..offset + 4]);
            let actual = self.builder.ins().load(
                types::I32,
                Self::mem(self.memory.str).with_invariant(self.memory.epoch_free),
                data,
                offset as i32,
            );
            let actual = self.builder.ins().uextend(types::I64, actual);
            let wanted = self
                .builder
                .ins()
                .iconst(types::I64, u32::from_ne_bytes(chunk) as i64);
            let diff = self.builder.ins().bxor(actual, wanted);
            accumulate(self, diff);
            offset += 4;
        }

        if offset + 2 <= expected.len() {
            let mut chunk = [0u8; 2];
            chunk.copy_from_slice(&expected[offset..offset + 2]);
            let actual = self.builder.ins().load(
                types::I16,
                Self::mem(self.memory.str).with_invariant(self.memory.epoch_free),
                data,
                offset as i32,
            );
            let actual = self.builder.ins().uextend(types::I64, actual);
            let wanted = self
                .builder
                .ins()
                .iconst(types::I64, u16::from_ne_bytes(chunk) as i64);
            let diff = self.builder.ins().bxor(actual, wanted);
            accumulate(self, diff);
            offset += 2;
        }

        if offset < expected.len() {
            let actual = self.builder.ins().load(
                types::I8,
                Self::mem(self.memory.str).with_invariant(self.memory.epoch_free),
                data,
                offset as i32,
            );
            let actual = self.builder.ins().uextend(types::I64, actual);
            let wanted = self
                .builder
                .ins()
                .iconst(types::I64, expected[offset] as i64);
            let diff = self.builder.ins().bxor(actual, wanted);
            accumulate(self, diff);
        }

        if let Some(mismatch) = mismatch {
            let failure = self
                .builder
                .ins()
                .icmp_imm(IntCC::NotEqual, mismatch, 0);
            self.emit_side_exit(exit, failure)?;
        }
        Ok(())
    }

    fn heap_entry_data(&mut self, entry: Value) -> Value {
        if let Some(&value) = self.heap_data.get(&entry) {
            return value;
        }
        let value = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.sidecar_data),
            entry,
            offset_of!(TraceHeapEntry, data) as i32,
        );
        self.heap_data.insert(entry, value);
        value
    }

    /// Resolve a shaped-Map dense-value pointer. Shapes with up to four slots
    /// keep values inline and encode `data` as a tagged byte offset from the
    /// current GC object address (no interior pointer can go stale when
    /// StickyImmix moves the owner); larger shapes publish their stable spilled
    /// buffer as an absolute pointer (bit 0 clear). Dictionary maps never reach
    /// shaped native operations. Same branch-free decode as Instance fields.
    fn heap_entry_map_data(&mut self, entry: Value, owner_address: Value) -> Value {
        self.heap_entry_instance_data(entry, owner_address)
    }

    /// Resolve an Instance field-array pointer. Inline fields (<= 4) live in
    /// the moving GC object and publish a tagged owner-relative offset; boxed
    /// fields publish their stable absolute pointer (bit 0 clear). Branch-free:
    /// `data = (encoded & !1) + (owner & -(encoded & 1))`.
    fn heap_entry_instance_data(&mut self, entry: Value, owner_address: Value) -> Value {
        let encoded = self.heap_entry_data(entry);
        let relative = self.builder.ins().band_imm(encoded, TRACE_HEAP_DATA_RELATIVE_MASK as i64);
        let owner_mask = self.builder.ins().ineg(relative);
        let base = self.builder.ins().band(owner_address, owner_mask);
        let offset = self.builder.ins().band_imm(encoded, !(TRACE_HEAP_DATA_RELATIVE_MASK as u64) as i64);
        self.builder.ins().iadd(base, offset)
    }

    fn heap_entry_len(&mut self, entry: Value) -> Value {
        if let Some(&value) = self.heap_len.get(&entry) {
            return value;
        }
        let value = self.builder.ins().load(
            self.pointer_type,
            Self::mem(self.memory.sidecar_len),
            entry,
            offset_of!(TraceHeapEntry, len) as i32,
        );
        self.heap_len.insert(entry, value);
        value
    }

    fn heap_entry_metadata(&mut self, entry: Value, cacheable: bool) -> Value {
        if cacheable {
            if let Some(&value) = self.heap_metadata.get(&entry) {
                return value;
            }
        }
        let value = self.builder.ins().load(
            types::I32,
            Self::mem(self.memory.sidecar_kind),
            entry,
            offset_of!(TraceHeapEntry, kind) as i32,
        );
        if cacheable {
            self.heap_metadata.insert(entry, value);
        }
        value
    }

    fn heap_entry_receiver_class(&mut self, entry: Value) -> Value {
        if let Some(&value) = self.heap_receiver_class.get(&entry) {
            return value;
        }
        let value = self.builder.ins().load(
            types::I64,
            Self::mem(self.memory.sidecar_receiver_class),
            entry,
            offset_of!(TraceHeapEntry, receiver_class) as i32,
        );
        self.heap_receiver_class.insert(entry, value);
        value
    }

    fn heap_entry_promise_value(&mut self, entry: Value) -> Value {
        self.builder.ins().load(
            types::I64,
            Self::mem(self.memory.sidecar_promise_value),
            entry,
            offset_of!(TraceHeapEntry, promise_value) as i32,
        )
    }

    fn guard_constant_index(
        &mut self,
        len: Value,
        index: u32,
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        if !self.constant_index_proofs.insert((len, index)) {
            return Ok(());
        }
        let failure = self
            .builder
            .ins()
            .icmp_imm_u(IntCC::UnsignedLessThanOrEqual, len, index as i64);
        self.emit_side_exit(exit, failure)?;
        if self.for_llvm {
            let in_range = self.builder.ins().icmp_imm_u(IntCC::UnsignedGreaterThan, len, index as i64);
            self.builder.ins().assume(in_range);
        }
        Ok(())
    }

    fn normalize_list_index(
        &mut self,
        index: Value,
        len: Value,
        exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let index = self.builder.ins().sextend(types::I64, index);
        let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, index, 0);
        let from_end = self.builder.ins().iadd(len, index);
        let normalized = self.builder.ins().select(negative, from_end, index);

        // One unsigned comparison checks both conditions: a still-negative
        // normalized index appears as a huge u64 and therefore also fails < len.
        let fail = self
            .builder
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, normalized, len);
        self.emit_side_exit(exit, fail)?;
        if self.for_llvm {
            let in_range = self.builder.ins().icmp(IntCC::UnsignedLessThan, normalized, len);
            self.builder.ins().assume(in_range);
        }
        Ok(normalized)
    }

    #[inline]
    fn forwarded_heap_load(&self, location: ForwardedHeapLocation) -> Option<Value> {
        self.forwarded_heap_loads.get(&location).copied()
    }

    #[inline]
    fn remember_heap_load(&mut self, location: ForwardedHeapLocation, value: Value) {
        self.forwarded_heap_loads.insert(location, value);
    }

    /// Kill only the forwarded loads the store may overlap: same family, and
    /// objects not proven distinct handles.
    fn publish_heap_store(&mut self, location: ForwardedHeapLocation, value: Value) {
        let writer = self.entry_identity_roots.get(&location.entry()).copied();
        let roots = &self.entry_identity_roots;
        let distinct = &self.active_identity_proofs;
        self.forwarded_heap_loads.retain(|read, _| {
            if !read.may_alias(&location) { return true; }
            let Some(writer) = writer else { return false };
            let Some(reader) = roots.get(&read.entry()).copied() else { return false };
            distinct.contains(&identity_pair(reader, writer))
        });
        self.forwarded_heap_loads.insert(location, value);
    }

    /// Stable identity, not object address: the GC may move payloads, but a
    /// tagged heap handle names its sidecar until the next runtime epoch.
    /// Loop phis and post-runtime loads are excluded: one alias scope may
    /// cover different loop iterations.
    fn invariant_identity_root(&self, value: TraceValueId) -> Option<TraceValueId> {
        let mut value = self.trace.canonical_value(value);
        for _ in 0..24 {
            let info = self.trace.value(value)?;
            match &info.origin {
                TraceValueOrigin::EntrySlot { frame, .. }
                    if frame.0 == 0 && matches!(info.rep, TraceRep::Tagged | TraceRep::HeapHandle) => return Some(value),
                TraceValueOrigin::Constant(TraceConstant::StableTagged(word)) if *word & TAG_HEAP_MASK == TAG_HEAP => {
                    return Some(value);
                }
                TraceValueOrigin::InstResult { node } => {
                    let source = match &self.trace.nodes.get(*node)?.kind {
                        TraceInst::GuardHeapObject { value, .. }
                        | TraceInst::TaggedToHeapHandle { value, .. }
                        | TraceInst::Copy { value }
                        | TraceInst::GuardType { value, .. }
                        | TraceInst::GuardClass { value, .. } => *value,
                        _ => return None,
                    };
                    value = self.trace.canonical_value(source);
                }
                _ => return None,
            }
        }
        None
    }

    /// The passing side of a guard proved `a != b`. Each epoch gets fresh
    /// scopes. Not in regions: members are re-entered with new entry values
    /// within one invocation, so an entry root is no longer invariant.
    fn prove_distinct(&mut self, a: TraceValueId, b: TraceValueId) {
        if self.region.is_some() {
            return;
        }
        let (a, b) = identity_pair(a, b);
        if a == b || !self.active_identity_proofs.insert((a, b)) {
            return;
        }
        let domain = self.builder.func.declare_alias_scope_domain();
        let a_scope = self.builder.func.declare_alias_scope(domain);
        let b_scope = self.builder.func.declare_alias_scope(domain);
        self.identity_proofs.push(IdentityDisjointProof { a, b, epoch: self.identity_epoch, a_scope, b_scope });
    }

    /// The operands of a tagged `RefEq` (raw, or as its tagged
    /// `Select(true, false)` form) whose result is `value`.
    fn refeq_operands(&self, value: TraceValueId) -> Option<(TraceValueId, TraceValueId)> {
        let value = self.trace.canonical_value(value);
        let TraceValueOrigin::InstResult { node } = &self.trace.value(value)?.origin else { return None };
        match &self.trace.nodes.get(*node)?.kind {
            TraceInst::RefEq { lhs, rhs } => {
                let rep = |v: TraceValueId| self.trace.value(self.trace.canonical_value(v)).map(|v| v.rep);
                (rep(*lhs)? == TraceRep::Tagged && rep(*rhs)? == TraceRep::Tagged).then_some((*lhs, *rhs))
            }
            TraceInst::Select { condition, if_true, if_false } => {
                let is_boolean = |v: TraceValueId, expected: bool| matches!(
                    self.trace.value(self.trace.canonical_value(v)).map(|v| &v.origin),
                    Some(TraceValueOrigin::Constant(TraceConstant::Bool(b))) if *b == expected
                );
                if is_boolean(*if_true, true) && is_boolean(*if_false, false) { self.refeq_operands(*condition) } else { None }
            }
            TraceInst::Copy { value } => self.refeq_operands(*value),
            _ => None,
        }
    }

    /// An executed `RefEq` == false guard is an exact inequality proof.
    fn prove_refeq_false(&mut self, value: TraceValueId) {
        let Some((a, b)) = self.refeq_operands(value) else { return };
        if let (Some(a), Some(b)) = (self.invariant_identity_root(a), self.invariant_identity_root(b)) {
            self.prove_distinct(a, b);
        }
    }

    fn is_i32_zero(&self, value: TraceValueId) -> bool {
        matches!(
            self.trace.value(self.trace.canonical_value(value)).map(|v| &v.origin),
            Some(TraceValueOrigin::Constant(TraceConstant::Int32(0)))
        )
    }

    /// Record an access of family `access` through `owner` (sidecar entry
    /// `entry`). With another invariant object seen in the same family and
    /// a write involved, the LLVM tier may guard that the two differ (the
    /// access's own exit resumes the interpreter before anything happens)
    /// and so prove them distinct. Bounded: repeated accesses only, 8
    /// guards per epoch.
    fn observe_identity_access(
        &mut self,
        owner: TraceValueId,
        entry: Value,
        access: IdentityAccess,
        writes: bool,
        exit: SideExitId,
    ) -> Result<(), TracingJitError> {
        let Some(root) = self.invariant_identity_root(owner) else { return Ok(()) };
        self.entry_identity_roots.insert(entry, root);
        let previous = self.seen_identity_accesses.get(&access).cloned().unwrap_or_default();
        for seen in &previous {
            if seen.root == root || self.active_identity_proofs.contains(&identity_pair(root, seen.root)) {
                continue;
            }
            if !self.speculative_noalias
                || !(writes || seen.writes)
                || self.speculative_guards >= 8
                || self.region.is_some()
                || !self.trace_has_repeated_identity_access(root, seen.root, access)
            {
                continue;
            }
            // Live handles have distinct sidecar entries; both passed their
            // kind/liveness guards.
            let equal = self.builder.ins().icmp(IntCC::Equal, entry, seen.entry);
            self.emit_side_exit(exit, equal)?;
            self.prove_distinct(root, seen.root);
            self.speculative_guards += 1;
        }
        let seen = self.seen_identity_accesses.entry(access).or_default();
        if let Some(old) = seen.iter_mut().find(|old| old.root == root) {
            old.writes |= writes;
        } else if seen.len() < 16 {
            seen.push(SeenIdentityAccess { root, entry, writes });
        }
        Ok(())
    }

    /// Both roots access `access` in the trace, at least three times in
    /// all, with a write: a guard pays for itself.
    fn trace_has_repeated_identity_access(&self, a: TraceValueId, b: TraceValueId, access: IdentityAccess) -> bool {
        let (mut a_count, mut b_count, mut any_write) = (0, 0, false);
        for node in &self.trace.nodes {
            let item = match &node.kind {
                TraceInst::HeapLoadField { object, slot, .. } => Some((*object, IdentityAccess::Instance(*slot), false)),
                TraceInst::HeapStoreField { object, slot, .. } => Some((*object, IdentityAccess::Instance(*slot), true)),
                TraceInst::HeapLoadCell { cell, .. } => Some((*cell, IdentityAccess::Cell, false)),
                TraceInst::HeapStoreCell { cell, .. } => Some((*cell, IdentityAccess::Cell, true)),
                TraceInst::HeapListGet { list, .. } => Some((*list, IdentityAccess::List, false)),
                TraceInst::HeapListSet { list, .. } => Some((*list, IdentityAccess::List, true)),
                TraceInst::HeapMapGetShaped { map, slot, .. } => Some((*map, IdentityAccess::ShapedMap(*slot), false)),
                TraceInst::HeapMapSetShaped { map, slot, .. } => Some((*map, IdentityAccess::ShapedMap(*slot), true)),
                TraceInst::HeapMapGetPic { map, entries, .. } => entries
                    .first()
                    .filter(|head| entries.iter().all(|item| item.slot == head.slot))
                    .map(|head| (*map, IdentityAccess::ShapedMap(head.slot), false)),
                _ => None,
            };
            let Some((owner, family, store)) = item else { continue };
            if access != family { continue; }
            let Some(root) = self.invariant_identity_root(owner) else { continue };
            if root == a { a_count += 1; any_write |= store; }
            if root == b { b_count += 1; any_write |= store; }
        }
        a_count >= 1 && b_count >= 1 && a_count + b_count >= 3 && any_write
    }

    /// Put the access just emitted through `owner` in the alias scopes of
    /// the identity proofs of this epoch that involve it (disjoint from the
    /// other side). Accesses without a proven root keep ordinary aliasing.
    fn scope_owned_access(&mut self, owner: TraceValueId) {
        let Some(root) = self.invariant_identity_root(owner) else { return };
        let (mut within, mut disjoint) = (Vec::new(), Vec::new());
        for proof in &self.identity_proofs {
            if proof.epoch != self.identity_epoch || !self.active_identity_proofs.contains(&identity_pair(proof.a, proof.b)) {
                continue;
            }
            if root == proof.a {
                within.push(proof.a_scope);
                disjoint.push(proof.b_scope);
            } else if root == proof.b {
                within.push(proof.b_scope);
                disjoint.push(proof.a_scope);
            }
        }
        if within.is_empty() { return; }
        let inst = self.builder.last_inst().expect("the access was just emitted");
        self.builder.func.access_scopes.insert(inst, (within.into_vec(), disjoint.into_vec()));
    }

    /// `load` of `owner`'s memory at `address`, in its identity scopes.
    fn load_owned(&mut self, region: u32, address: Value, owner: TraceValueId) -> Value {
        let value = self.builder.ins().load(types::I64, Self::mem(region), address, 0);
        self.scope_owned_access(owner);
        value
    }

    /// `store` to `owner`'s memory at `address`, in its identity scopes.
    fn store_owned(&mut self, region: u32, value: Value, address: Value, owner: TraceValueId) {
        self.builder.ins().store(Self::mem(region), value, address, 0);
        self.scope_owned_access(owner);
    }

    fn invalidate_heap_proofs(&mut self) {
        self.heap_addresses.fill(None);
        self.heap_entries.clear();
        self.heap_live_entries.clear();
        self.heap_data.clear();
        self.heap_len.clear();
        self.heap_metadata.clear();
        self.heap_receiver_class.clear();
        self.list_indices.clear();
        self.list_lengths.clear();
        self.map_shape_proofs.clear();
        self.string_key_proofs.clear();
        self.forwarded_heap_loads.clear();
        self.forwarded_absolute_loads.clear();
        self.identity_epoch = self.identity_epoch.wrapping_add(1);
        self.active_identity_proofs.clear();
        self.seen_identity_accesses.clear();
        self.entry_identity_roots.clear();
        self.speculative_guards = 0;
        // Reload eagerly: every invalidation point is on the trace's main path,
        // so this definition dominates all later (possibly conditional) uses.
        self.heap_chunks_base = None;
        self.heap_chunks_base();
    }

    fn validated_list_index(
        &mut self, list: TraceValueId, index: TraceValueId, entry: Value, exit: SideExitId,
    ) -> Result<Value, TracingJitError> {
        let key = (self.trace.canonical_value(list), self.trace.canonical_value(index));
        if let Some(&normalized) = self.list_indices.get(&key) {
            return Ok(normalized);
        }
        let value = self.lower_value(index)?;
        let len = self.heap_entry_len(entry);
        let normalized = self.normalize_list_index(value, len, exit)?;
        self.list_indices.insert(key, normalized);
        Ok(normalized)
    }

    fn heap_element_address(&mut self, data: Value, index: Value) -> Value {
        let offset = if std::mem::size_of::<RegisterWord>() == 8 {
            self.builder.ins().ishl_imm(index, 3)
        } else {
            let scale = self.builder.ins().iconst(
                types::I64,
                std::mem::size_of::<RegisterWord>() as i64,
            );
            self.builder.ins().imul(index, scale)
        };
        self.builder.ins().iadd(data, offset)
    }

    /// Emit the StickyImmix probable-write barrier only when a tagged value is a
    /// heap reference. Known scalar trace types elide the barrier completely.
    fn emit_heap_write_barrier(
        &mut self,
        owner_address: Value,
        value_id: TraceValueId,
        tagged: Value,
    ) -> Result<(), TracingJitError> {
        if !self.trace_value_may_be_heap(value_id)? {
            return Ok(());
        }

        let mask = self.builder.ins().iconst(types::I64, TAG_HEAP_MASK as i64);
        let tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
        let masked = self.builder.ins().band(tagged, mask);
        let is_heap = self.builder.ins().icmp(IntCC::Equal, masked, tag);

        let barrier = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.ins().brif(is_heap, barrier, &[], done, &[]);

        self.builder.switch_to_block(barrier);
        let callee = self.heap_barrier_callee();
        let runtime = self.runtime_context();
        let call = self.builder.ins().call_indirect(
            self.heap_barrier_signature,
            callee,
            &[runtime, owner_address, tagged],
        );
        self.mark_gc_barrier(call);
        self.builder.ins().jump(done, &[]);

        self.builder.switch_to_block(done);
        Ok(())
    }

    /// Emit the Immix TLAB bump operation in generated machine code. This is
    /// shared by all factory opcodes; the no-GC commit callback only installs the
    /// already-reserved object and its GC handle. The ordinary VM factory is
    /// preserved as a cold fallback for polymorphic shapes and allocations with
    /// external storage or unknown layouts.
    fn native_factory_runtime_status(
        &mut self, function_id: u32, pc_word: u32, encoded_next: u32,
    ) -> Value {
        let function = self.builder.ins().iconst(types::I32, function_id as i64);
        let pc = self.builder.ins().iconst(types::I32, pc_word as i64);
        let next = self.builder.ins().iconst(types::I32, encoded_next as i64);
        let probe_callee = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_probe) as i32);
        let probe = self.builder.ins().call_indirect(self.factory_probe_signature, probe_callee,
            &[self.activation, function, pc]);
        let allowed = self.builder.inst_results(probe)[0];

        let try_fast = self.builder.create_block();
        let slow = self.builder.create_block();
        let commit = self.builder.create_block();
        let done = self.builder.create_block();
        self.builder.append_block_param(commit, self.pointer_type);
        self.builder.append_block_param(done, types::I32);
        let permitted = self.builder.ins().icmp_imm(IntCC::NotEqual, allowed, 0);
        self.builder.ins().brif(permitted, try_fast, &[], slow, &[]);

        self.builder.switch_to_block(try_fast);
        let cursor_addr = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_cursor) as i32);
        let limit_addr = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_limit) as i32);
        let alignment = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_alignment) as i32);
        let bytes = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_bytes) as i32);
        let cursor = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.heap), cursor_addr, 0);
        let limit = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.heap), limit_addr, 0);
        let one = self.builder.ins().iconst(self.pointer_type, 1);
        let align_minus_one = self.builder.ins().isub(alignment, one);
        let biased = self.builder.ins().iadd(cursor, align_minus_one);
        let neg_alignment = self.builder.ins().ineg(alignment);
        let aligned = self.builder.ins().band(biased, neg_alignment);
        let new_cursor = self.builder.ins().iadd(aligned, bytes);
        let fits = self.builder.ins().icmp(IntCC::UnsignedLessThanOrEqual, new_cursor, limit);
        let no_overflow = self.builder.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, new_cursor, aligned);
        let alignment_ok = self.builder.ins().icmp(IntCC::UnsignedGreaterThanOrEqual, biased, cursor);
        let valid = self.builder.ins().band(fits, no_overflow);
        let valid = self.builder.ins().band(valid, alignment_ok);
        self.builder.ins().brif(valid, commit, &[BlockArg::Value(aligned)], slow, &[]);

        self.builder.switch_to_block(commit);
        let address = self.builder.block_params(commit)[0];
        let new_cursor = self.builder.ins().iadd(address, bytes);
        self.builder.ins().store(Self::mem(self.memory.heap), new_cursor, cursor_addr, 0);
        let commit_callee = self.builder.ins().load(self.pointer_type, Self::mem(self.memory.act),
            self.activation, offset_of!(TraceActivation, factory_commit) as i32);
        let call = self.builder.ins().call_indirect(self.factory_commit_signature, commit_callee,
            &[self.activation, function, pc, next, address]);
        let result = self.builder.inst_results(call)[0];
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);

        self.builder.switch_to_block(slow);
        let callee = self.execute_callee();
        let call = self.builder.ins().call_indirect(self.runtime_signature, callee,
            &[self.activation, function, pc, next]);
        let result = self.builder.inst_results(call)[0];
        self.builder.ins().jump(done, &[BlockArg::Value(result)]);

        self.builder.seal_block(try_fast);
        self.builder.seal_block(slow);
        self.builder.seal_block(commit);
        self.builder.seal_block(done);
        self.builder.switch_to_block(done);
        self.builder.block_params(done)[0]
    }

    fn lower_node(
        &mut self,
        node: &crate::napalm_trace_ir::TraceNode,
    ) -> Result<(), TracingJitError> {
        use TraceInst::*;

        let one_result = |node: &crate::napalm_trace_ir::TraceNode| -> Result<TraceValueId, TracingJitError> {
            if node.results.len() == 1 {
                Ok(node.results[0])
            } else {
                Err(TracingJitError::CraneliftLowering {
                    trace: self.trace.id,
                    message: format!("trace node {} expected exactly one result", node.id),
                })
            }
        };

        match &node.kind {
            Nop => {}

            Runtime {
                location,
                next,
                terminal,
                direct_call,
            } => {
                // A full runtime boundary may collect and move objects. Do not let
                // any backend-local moving address flow past this epoch.
                self.invalidate_heap_proofs();

                let encoded_next = if let Some(direct) = direct_call {
                    if *terminal || next.0 & TRACE_RUNTIME_MODE_MASK != 0
                        || direct.args.len() > MAX_NAPALM_ARITY
                    {
                        return Err(self.error("invalid direct bytecode call runtime payload"));
                    }
                    // The optimized closure path stages only the stable capture-array
                    // pointer, never the capture words themselves. This removes the old
                    // capture -> TraceActivation -> frame double copy. A non-empty
                    // capture array needs one free scratch slot after the arguments.
                    let stage_captures = direct.closure_guard_exit.is_some()
                        && direct.closure_capture_count != 0
                        && direct.args.len() < MAX_NAPALM_ARITY;
                    let mut staged_capture_ptr = None;
                    if direct.closure_guard_exit.is_none() && direct.closure_capture_count != 0 {
                        return Err(self.error("non-closure direct call carries capture metadata"));
                    }
                    if let Some(exit) = direct.closure_guard_exit {
                        // Closure function identity and capture count are immutable and
                        // published in the stable sidecar. Guard both before exposing
                        // the external capture-array pointer to the runtime helper.
                        let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                            direct.receiver,
                            TraceHeapKind::Closure,
                            exit,
                        )?;
                        let actual_function = self.heap_entry_len(entry);
                        let expected_function = self.vm_binding_word(VmBindingKind::PreparedFunctionIndex, direct.function_index as u64)?;
                        let mismatch = self.builder.ins().icmp(
                            IntCC::NotEqual,
                            actual_function,
                            expected_function,
                        );
                        let mismatch = self.bool32(mismatch);
                        self.emit_side_exit(exit, mismatch)?;

                        if stage_captures {
                            let actual_count = self.heap_metadata_payload(metadata);
                            let count_mismatch = self.builder.ins().icmp_imm_u(
                                IntCC::NotEqual,
                                actual_count,
                                direct.closure_capture_count as i64,
                            );
                            let count_mismatch = self.bool32(count_mismatch);
                            self.emit_side_exit(exit, count_mismatch)?;
                            staged_capture_ptr = Some(self.heap_entry_data(entry));
                        }
                    }

                    let store_i32 = |state: &mut Self, offset: i32, value: u32| {
                        let value = state.builder.ins().iconst(types::I32, value as i64);
                        state.builder.ins().store(
                            Self::mem(state.memory.act),
                            value,
                            state.activation,
                            offset,
                        );
                    };
                    let direct_function = self.vm_binding_i32(VmBindingKind::PreparedFunctionIndex, direct.function_index)?;
                    self.builder.ins().store(
                        Self::mem(self.memory.act),
                        direct_function,
                        self.activation,
                        offset_of!(TraceActivation, direct_call_function) as i32,
                    );
                    store_i32(
                        self,
                        offset_of!(TraceActivation, direct_call_destination) as i32,
                        direct.destination.0 as u32,
                    );
                    store_i32(
                        self,
                        offset_of!(TraceActivation, direct_call_arity) as i32,
                        direct.args.len() as u32,
                    );
                    store_i32(
                        self,
                        offset_of!(TraceActivation, direct_call_reserved) as i32,
                        if direct.closure_guard_exit.is_some() {
                            TRACE_DIRECT_CALL_FLAG_CLOSURE
                                | if stage_captures { TRACE_DIRECT_CALL_FLAG_STAGED_CAPTURES } else { 0 }
                        } else {
                            0
                        },
                    );
                    let receiver = self.lower_value(direct.receiver)?;
                    self.builder.ins().store(
                        Self::mem(self.memory.act),
                        receiver,
                        self.activation,
                        offset_of!(TraceActivation, direct_call_receiver) as i32,
                    );
                    let args_base = offset_of!(TraceActivation, direct_call_args) as i32;
                    for (index, argument) in direct.args.iter().copied().enumerate() {
                        let argument = self.lower_value(argument)?;
                        self.builder.ins().store(
                            Self::mem(self.memory.act),
                            argument,
                            self.activation,
                            args_base + (index * std::mem::size_of::<RegisterWord>()) as i32,
                        );
                    }
                    if let Some(captures_ptr) = staged_capture_ptr {
                        // Scratch is not scanned as GC roots. The helper consumes this
                        // pointer immediately and performs no collection before copying
                        // the capture words into the precise callee frame.
                        let scratch_index = direct.args.len();
                        self.builder.ins().store(
                            Self::mem(self.memory.act),
                            captures_ptr,
                            self.activation,
                            args_base + (scratch_index * std::mem::size_of::<RegisterWord>()) as i32,
                        );
                    }
                    next.0 | TRACE_RUNTIME_MODE_DIRECT_CALL
                } else {
                    next.0
                };

                let status = if encoded_next & TRACE_RUNTIME_MODE_MASK == TRACE_RUNTIME_MODE_OBJECT_FACTORY {
                    self.native_factory_runtime_status(location.function.0, location.pc.0, encoded_next)
                } else {
                    let callee = self.execute_callee();
                    let function = self.builder.ins().iconst(types::I32, location.function.0 as i64);
                    let pc = self.builder.ins().iconst(types::I32, location.pc.0 as i64);
                    let next = self.builder.ins().iconst(types::I32, encoded_next as i64);
                    let call = self.builder.ins().call_indirect(self.runtime_signature, callee,
                        &[self.activation, function, pc, next]);
                    self.builder.inst_results(call)[0]
                };
                // A runtime helper may allocate/collect or refresh the heap-chunk
                // pointer array. Any proof created while staging a direct call is
                // therefore dead on the successful continuation as well.
                self.invalidate_heap_proofs();

                let stop = self.builder.create_block();
                let resume = self.builder.create_block();
                self.builder.set_cold_block(stop);
                if *terminal {
                    self.builder.ins().jump(stop, &[]);
                } else {
                    self.builder.ins().brif(status, stop, &[], resume, &[]);
                }

                self.builder.switch_to_block(stop);
                let result = self
                    .builder
                    .ins()
                    .iconst(types::I32, TRACE_RESULT_RUNTIME as i64);
                self.emit_return(result);

                // Keep a construction block even for terminal runtime steps. It is
                // unreachable in that case, but lets the trace terminator close the
                // CLIF function without appending to an already-terminated block.
                self.builder.switch_to_block(resume);
            }

            RuntimeCall { location, next } => {
                // Calls may allocate/collect even when they synchronously return to
                // the same Napalm frame, so moving addresses die at this boundary.
                self.invalidate_heap_proofs();
                if next.0 & TRACE_RUNTIME_MODE_MASK != 0
                    && next.0 & TRACE_RUNTIME_MODE_MASK != TRACE_RUNTIME_MODE_CONSTRUCTOR_FACTORY
                {
                    return Err(self.error("RuntimeCall continuation PC uses reserved runtime-mode bits"));
                }
                if next.0 & TRACE_RUNTIME_MODE_MASK == TRACE_RUNTIME_MODE_CONSTRUCTOR_FACTORY {
                    let status = self.native_factory_runtime_status(location.function.0, location.pc.0, next.0);
                    self.invalidate_heap_proofs();
                    let stop = self.builder.create_block();
                    let resume = self.builder.create_block();
                    self.builder.set_cold_block(stop);
                    self.builder.ins().brif(status, stop, &[], resume, &[]);
                    self.builder.switch_to_block(stop);
                    let result = self.builder.ins().iconst(types::I32, TRACE_RESULT_RUNTIME as i64);
                    self.emit_return(result);
                    self.builder.switch_to_block(resume);
                    return Ok(());
                }
                let callee = self.execute_callee();
                let function = self.builder.ins().iconst(types::I32, location.function.0 as i64);
                let pc = self.builder.ins().iconst(types::I32, location.pc.0 as i64);
                let next = self.builder.ins().iconst(
                    types::I32,
                    (next.0 | TRACE_RUNTIME_MODE_CALL) as i64,
                );
                let call = self.builder.ins().call_indirect(
                    self.runtime_signature,
                    callee,
                    &[self.activation, function, pc, next],
                );
                let status = self.builder.inst_results(call)[0];
                // A runtime helper may allocate/collect or refresh the heap-chunk
                // pointer array. Any proof created while staging a direct call is
                // therefore dead on the successful continuation as well.
                self.invalidate_heap_proofs();

                let stop = self.builder.create_block();
                let resume = self.builder.create_block();
                self.builder.set_cold_block(stop);
                self.builder.ins().brif(status, stop, &[], resume, &[]);

                self.builder.switch_to_block(stop);
                let result = self.builder.ins().iconst(types::I32, TRACE_RESULT_RUNTIME as i64);
                self.emit_return(result);

                self.builder.switch_to_block(resume);
            }

            LoadAbsoluteValue { address } => {
                let value = if let Some(&value) = self.forwarded_absolute_loads.get(address) {
                    value
                } else {
                    let pointer = self.vm_binding_word(VmBindingKind::ValueAddress, *address)?;
                    let flags = self.absolute_mem(*address);
                    let value = self.builder.ins().load(types::I64, flags, pointer, 0);
                    self.forwarded_absolute_loads.insert(*address, value);
                    value
                };
                self.cache_value(one_result(node)?, value);
            }

            StoreAbsoluteValue { address, value } => {
                let value = self.lower_value(*value)?;
                let pointer = self.vm_binding_word(VmBindingKind::ValueAddress, *address)?;
                let flags = self.absolute_mem(*address);
                self.builder.ins().store(flags, value, pointer, 0);
                self.forwarded_absolute_loads.insert(*address, value);
            }

            IncrementProfileCounter { address } => {
                let pointer = self.vm_binding_word(VmBindingKind::ProfileCounterAddress, *address)?;
                let current = self.builder.ins().load(types::I64, Self::mem(self.memory.profile), pointer, 0);
                let saturated = self.builder.ins().icmp_imm(IntCC::Equal, current, -1);
                let incremented = self.builder.ins().iadd_imm(current, 1);
                let next = self.builder.ins().select(saturated, current, incremented);
                self.builder.ins().store(Self::mem(self.memory.profile), next, pointer, 0);
            }

            IsInstanceObserved {
                value,
                class,
                expected_class,
                instance_classes,
                known_classes,
                exit,
            } => {
                // First guard the dynamic class operand against the class object
                // observed while recording. If it changes, baseline owns the
                // full dynamic semantics.
                let (class_entry, _) = self.live_heap_entry_for_value(*class, *exit)?;
                let class_key = self.heap_entry_receiver_class(class_entry);
                let expected_class = self.vm_binding_word(VmBindingKind::ClassKey, *expected_class)?;
                let wrong_class = self.builder.ins().icmp(
                    IntCC::NotEqual,
                    class_key,
                    expected_class,
                );
                self.emit_side_exit(*exit, wrong_class)?;

                let tagged = self.lower_value(*value)?;
                let heap_mask = self
                    .builder
                    .ins()
                    .iconst(types::I64, TAG_HEAP_MASK as i64);
                let heap_tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
                let masked = self.builder.ins().band(tagged, heap_mask);
                let is_heap = self.builder.ins().icmp(IntCC::Equal, masked, heap_tag);
                let is_heap = self.bool32(is_heap);

                let heap_block = self.builder.create_block();
                let non_heap_block = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.append_block_param(done, types::I64);
                self.builder
                    .ins()
                    .brif(is_heap, heap_block, &[], non_heap_block, &[]);

                self.builder.switch_to_block(non_heap_block);
                let false_value = self.builder.ins().iconst(types::I64, TAG_FALSE as i64);
                self.builder.ins().jump(done, &[false_value.into()]);

                self.builder.switch_to_block(heap_block);
                // Do not publish this proof into the path-insensitive lowering cache:
                // the non-heap branch reaches `done` without defining `entry`.
                let (entry, _) = self.live_heap_entry_from_heap_tagged(tagged, *exit)?;
                let actual = self.heap_entry_receiver_class(entry);
                let mut candidates = instance_classes.iter().copied();
                let mut matches = if let Some(candidate) = candidates.next() {
                    let candidate = self.vm_binding_word(VmBindingKind::ClassKey, candidate)?;
                    let equal = self.builder.ins().icmp(
                        IntCC::Equal,
                        actual,
                        candidate,
                    );
                    self.bool32(equal)
                } else {
                    self.builder.ins().iconst(types::I32, 0)
                };
                for candidate in candidates {
                    let candidate = self.vm_binding_word(VmBindingKind::ClassKey, candidate)?;
                    let equal = self.builder.ins().icmp(
                        IntCC::Equal,
                        actual,
                        candidate,
                    );
                    let equal = self.bool32(equal);
                    matches = self.bool_or(matches, equal);
                }

                // Existing finalized classes have immutable superclass links. If
                // a class is linked after recording, its receiver-class key is not
                // in `known_classes`; side-exit rather than returning a stale false.
                let mut known_candidates = known_classes.iter().copied();
                let mut known = if let Some(candidate) = known_candidates.next() {
                    let candidate = self.vm_binding_word(VmBindingKind::ClassKey, candidate)?;
                    let equal = self.builder.ins().icmp(
                        IntCC::Equal,
                        actual,
                        candidate,
                    );
                    self.bool32(equal)
                } else {
                    self.builder.ins().iconst(types::I32, 0)
                };
                for candidate in known_candidates {
                    let candidate = self.vm_binding_word(VmBindingKind::ClassKey, candidate)?;
                    let equal = self.builder.ins().icmp(
                        IntCC::Equal,
                        actual,
                        candidate,
                    );
                    let equal = self.bool32(equal);
                    known = self.bool_or(known, equal);
                }
                let kind = self.builder.ins().ushr_imm_u(actual, 56);
                let instance_kind = self.builder.ins().icmp_imm_u(IntCC::Equal, kind, 1);
                let foreign_kind = self.builder.ins().icmp_imm_u(IntCC::Equal, kind, 4);
                let instance_kind = self.bool32(instance_kind);
                let foreign_kind = self.bool32(foreign_kind);
                let dynamic_instance = self.bool_or(instance_kind, foreign_kind);
                let not_known = self.bool_not(known);
                let unknown = self.bool_and(dynamic_instance, not_known);
                self.emit_side_exit(*exit, unknown)?;

                let boxed = self.box_bool(matches);
                self.builder.ins().jump(done, &[boxed.into()]);

                self.builder.switch_to_block(done);
                let result = self.builder.block_params(done)[0];
                self.cache_value(one_result(node)?, result);
            }

            Copy { value } => {
                let result = one_result(node)?;
                let value = self.lower_value(*value)?;
                self.cache_value(result, value);
            }

            Reinterpret { value } => {
                let result = one_result(node)?;
                let source_rep = self.value_rep(*value)?;
                let target_rep = self.value_rep(result)?;
                let value = self.lower_value(*value)?;
                let word = self.normalize_to_word(value, source_rep);
                let value = match target_rep {
                    TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => {
                        self.builder.ins().ireduce(types::I32, word)
                    }
                    TraceRep::F64 => self
                        .builder
                        .ins()
                        .bitcast(types::F64, Self::plain_mem(), word),
                    _ => word,
                };
                self.cache_value(result, value);
            }

            LoadFrameSlot { slot } => {
                let result = one_result(node)?;
                let rep = self.value_rep(result)?;
                let value = self.load_frame_slot(*slot, rep);
                self.cache_value(result, value);
            }

            CommitFrameSlot { slot, value } => {
                let rep = self.value_rep(*value)?;
                let value = self.lower_value(*value)?;
                self.store_frame_slot(*slot, value, rep);
            }

            GuardTruthy { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let failure = self.tagged_falsey(tagged);
                self.emit_side_exit(*exit, failure)?;
            }

            GuardFalsey { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let falsey = self.tagged_falsey(tagged);
                let failure = self.bool_not(falsey);
                self.emit_side_exit(*exit, failure)?;
                self.prove_refeq_false(*value);
            }

            GuardNotNull { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let failure = self.builder.ins().icmp_imm_s(IntCC::Equal, tagged, TAG_NULL as i64);
                let failure = self.bool32(failure);
                self.emit_side_exit(*exit, failure)?;
                if let Some(result) = node.results.first().copied() {
                    self.cache_value(result, tagged);
                }
            }

            GuardF64 { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let raw = self.guard_numeric(tagged, *exit)?;
                self.cache_value(one_result(node)?, raw);
            }

            GuardInt32 { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let raw = self.guard_int32_numeric(tagged, *exit)?;
                self.cache_value(one_result(node)?, raw);
            }

            GuardUInt32 { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let raw = self.guard_uint32_numeric(tagged, *exit)?;
                self.cache_value(one_result(node)?, raw);
            }

            GuardBounds {
                index,
                length,
                exit,
            } => {
                let index_id = self.trace.canonical_value(*index);
                let length_id = self.trace.canonical_value(*length);
                let index_value = self.lower_value(*index)?;
                let length_value = self.lower_value(*length)?;

                if self.bounds_proofs.insert((index_id, length_id)) {
                    let negative = self
                        .builder
                        .ins()
                        .icmp_imm_s(IntCC::SignedLessThan, index_value, 0);
                    let too_large = self.builder.ins().icmp(
                        IntCC::SignedGreaterThanOrEqual,
                        index_value,
                        length_value,
                    );
                    let negative = self.bool32(negative);
                    let too_large = self.bool32(too_large);
                    let failure = self.bool_or(negative, too_large);
                    self.emit_side_exit(*exit, failure)?;
                    if self.for_llvm {
                        let nonnegative = self.builder.ins().icmp_imm_s(IntCC::SignedGreaterThanOrEqual, index_value, 0);
                        let below_length = self.builder.ins().icmp(IntCC::SignedLessThan, index_value, length_value);
                        let in_bounds = self.builder.ins().band(nonnegative, below_length);
                        self.builder.ins().assume(in_bounds);
                    }
                }

                if let Some(&list) = self.list_lengths.get(&length_id) {
                    let normalized = self.builder.ins().uextend(types::I64, index_value);
                    self.list_indices.insert((list, index_id), normalized);
                }
            }

            GuardEq { lhs, rhs, exit } => {
                let lhs_value = self.lower_value(*lhs)?;
                let rhs_value = self.lower_value(*rhs)?;
                let rep = self.value_rep(*lhs)?;
                let failure = if rep == TraceRep::F64 {
                    self.f64_compare(CmpKind::Ne, lhs_value, rhs_value)
                } else {
                    self.builder
                        .ins()
                        .icmp(IntCC::NotEqual, lhs_value, rhs_value)
                };
                self.emit_side_exit(*exit, failure)?;
                if self.is_i32_zero(*rhs) { self.prove_refeq_false(*lhs); }
                if self.is_i32_zero(*lhs) { self.prove_refeq_false(*rhs); }
            }

            GuardSwitch {
                tag,
                observed,
                exit,
            } => {
                let tag_value = self.lower_value(*tag)?;
                let rep = self.value_rep(*tag)?;
                if !matches!(rep, TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool) {
                    return Err(self.error("tagged Switch lowering is not enabled"));
                }

                match observed {
                    // Keep the comparison as a branch condition instead of
                    // materializing it as an integer and comparing it again.
                    TraceSwitchGuard::Case(0) if rep == TraceRep::Bool => {
                        let condition = self.builder.ins().ireduce(types::I8, tag_value);
                        self.emit_side_exit(*exit, condition)?;
                        self.prove_refeq_false(*tag);
                    }
                    TraceSwitchGuard::Case(1) if rep == TraceRep::Bool => {
                        let condition = self.builder.ins().ireduce(types::I8, tag_value);
                        self.emit_conditional_side_exit(*exit, condition, false)?;
                    }
                    TraceSwitchGuard::Case(case) => {
                        let failure = self.builder.ins().icmp_imm_s(
                            IntCC::NotEqual,
                            tag_value,
                            *case,
                        );
                        self.emit_side_exit(*exit, failure)?;
                        if *case == 0 { self.prove_refeq_false(*tag); }
                    }
                    TraceSwitchGuard::Default { excluded } => {
                        let mut matches_any = self.builder.ins().iconst(types::I32, 0);
                        for case in excluded {
                            let equal = self.builder.ins().icmp_imm_s(
                                IntCC::Equal,
                                tag_value,
                                *case,
                            );
                            let equal = self.bool32(equal);
                            matches_any = self.bool_or(matches_any, equal);
                        }
                        self.emit_side_exit(*exit, matches_any)?;
                        if rep == TraceRep::Bool && excluded.contains(&1) {
                            self.prove_refeq_false(*tag);
                        }
                    }
                }
            }

            GuardType {
                value,
                expected,
                exit,
            } => {
                let value = self.lower_value(*value)?;
                match expected {
                    TraceType::Any => {}
                    TraceType::Num => {
                        let ok = self.tagged_is_num(value);
                        let failure = self.bool_not(ok);
                        self.emit_side_exit(*exit, failure)?;
                    }
                    TraceType::Null => {
                        let failure = self.builder.ins().icmp_imm_s(
                            IntCC::NotEqual,
                            value,
                            TAG_NULL as i64,
                        );
                        self.emit_side_exit(*exit, failure)?;
                    }
                    TraceType::Bool => {
                        // TAG_FALSE/TAG_TRUE are consecutive; one unsigned range
                        // check replaces two equality tests plus an OR.
                        let shifted = self.builder.ins().iadd_imm(value, -(TAG_FALSE as i64));
                        let failure = self.builder.ins().icmp_imm_u(
                            IntCC::UnsignedGreaterThan,
                            shifted,
                            1,
                        );
                        self.emit_side_exit(*exit, failure)?;
                    }
                    _ => {
                        return Err(self.error(format!(
                            "unsupported native GuardType {expected:?}"
                        )));
                    }
                }

                if let Some(result) = node.results.first().copied() {
                    self.cache_value(result, value);
                }
            }

            GuardClass { value, classes, exit } => {
                let (entry, _) = self.live_heap_entry_for_value(*value, *exit)?;
                let value = self.lower_value(*value)?;
                let class = self.heap_entry_receiver_class(entry);
                if classes.len() == 1 {
                    let expected = self.vm_binding_word(VmBindingKind::ClassKey, classes[0])?;
                    let failure = self.builder.ins().icmp(
                        IntCC::NotEqual,
                        class,
                        expected,
                    );
                    self.emit_side_exit(*exit, failure)?;
                } else {
                    let mut classes = classes.iter().copied();
                    let mut matches = if let Some(expected) = classes.next() {
                        let expected = self.vm_binding_word(VmBindingKind::ClassKey, expected)?;
                        let equal = self.builder.ins().icmp(
                            IntCC::Equal,
                            class,
                            expected,
                        );
                        self.bool32(equal)
                    } else {
                        self.builder.ins().iconst(types::I32, 0)
                    };
                    for expected in classes {
                        let expected = self.vm_binding_word(VmBindingKind::ClassKey, expected)?;
                        let equal = self.builder.ins().icmp(
                            IntCC::Equal,
                            class,
                            expected,
                        );
                        let equal = self.bool32(equal);
                        matches = self.bool_or(matches, equal);
                    }
                    let failure = self.bool_not(matches);
                    self.emit_side_exit(*exit, failure)?;
                }
                self.cache_value(one_result(node)?, value);
            }

            GuardMethodEpoch { expected, exit } => {
                let epoch = self.method_epoch_value();
                let expected = self.vm_binding_word(VmBindingKind::MethodEpoch, *expected)?;
                let failure = self.builder.ins().icmp(IntCC::NotEqual, epoch, expected);
                self.emit_side_exit(*exit, failure)?;
            }

            IntUnary { op, value } => {
                let value = self.lower_value(*value)?;
                let result = match op {
                    IntUnaryOp::Neg => self.builder.ins().ineg(value),
                    IntUnaryOp::BitNot => self.builder.ins().bnot(value),
                };
                self.cache_value(one_result(node)?, result);
            }

            IntBinary { op, lhs, rhs } => {
                let lhs = self.lower_value(*lhs)?;
                let mut rhs = self.lower_value(*rhs)?;
                let result = match op {
                    IntBinOp::Add => self.builder.ins().iadd(lhs, rhs),
                    IntBinOp::Sub => self.builder.ins().isub(lhs, rhs),
                    IntBinOp::Mul => self.builder.ins().imul(lhs, rhs),
                    IntBinOp::BitAnd => self.builder.ins().band(lhs, rhs),
                    IntBinOp::BitOr => self.builder.ins().bor(lhs, rhs),
                    IntBinOp::BitXor => self.builder.ins().bxor(lhs, rhs),
                    IntBinOp::Shl => {
                        let mask = self.builder.ins().iconst(types::I32, 31);
                        rhs = self.builder.ins().band(rhs, mask);
                        self.builder.ins().ishl(lhs, rhs)
                    }
                    IntBinOp::ShrU => {
                        let mask = self.builder.ins().iconst(types::I32, 31);
                        rhs = self.builder.ins().band(rhs, mask);
                        self.builder.ins().ushr(lhs, rhs)
                    }
                    IntBinOp::Sar => {
                        let mask = self.builder.ins().iconst(types::I32, 31);
                        rhs = self.builder.ins().band(rhs, mask);
                        self.builder.ins().sshr(lhs, rhs)
                    }
                    IntBinOp::DivS | IntBinOp::RemS => {
                        return Err(self.error(
                            "unchecked integer division/remainder disabled",
                        ));
                    }
                };
                // Trace IR proved this exact operation never wraps (LLVM `nsw`).
                if matches!(op, IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul) && self.trace.proven_no_signed_wrap(node) {
                    self.builder.func.no_signed_wrap.insert(result);
                }
                self.cache_value(one_result(node)?, result);
            }

            IntBinaryChecked {
                op,
                lhs,
                rhs,
                exit,
            } => {
                let lhs = self.lower_value(*lhs)?;
                let rhs = self.lower_value(*rhs)?;
                let result = match op {
                    IntBinOp::Add => {
                        let (result, overflow) = self.builder.ins().sadd_overflow(lhs, rhs);
                        self.emit_side_exit(*exit, overflow)?;
                        result
                    }
                    IntBinOp::Sub => {
                        let (result, overflow) = self.builder.ins().ssub_overflow(lhs, rhs);
                        self.emit_side_exit(*exit, overflow)?;
                        result
                    }
                    IntBinOp::Mul => {
                        let (result, overflow) = self.builder.ins().smul_overflow(lhs, rhs);
                        self.emit_side_exit(*exit, overflow)?;
                        result
                    }
                    IntBinOp::DivS | IntBinOp::RemS => {
                        let zero = self.builder.ins().icmp_imm_s(IntCC::Equal, rhs, 0);
                        let zero = self.bool32(zero);
                        self.emit_side_exit(*exit, zero)?;

                        let is_min = self.builder.ins().icmp_imm_s(
                            IntCC::Equal,
                            lhs,
                            i32::MIN as i64,
                        );
                        let is_minus_one = self.builder.ins().icmp_imm_s(IntCC::Equal, rhs, -1);
                        let is_min = self.bool32(is_min);
                        let is_minus_one = self.bool32(is_minus_one);
                        let overflow = self.bool_and(is_min, is_minus_one);
                        self.emit_side_exit(*exit, overflow)?;

                        if matches!(op, IntBinOp::DivS) {
                            self.builder.ins().sdiv(lhs, rhs)
                        } else {
                            self.builder.ins().srem(lhs, rhs)
                        }
                    }
                    _ => {
                        return Err(self.error(format!(
                            "checked {op:?} is not meaningful for this integer operation"
                        )));
                    }
                };
                self.cache_value(one_result(node)?, result);
            }

            F64Unary { op, value } => {
                let value = self.lower_value(*value)?;
                let result = match op {
                    F64UnaryOp::Neg => self.builder.ins().fneg(value),
                };
                self.cache_value(one_result(node)?, result);
            }

            F64Math { op, value } => {
                let value = self.lower_value(*value)?;
                let result = match op {
                    TraceMathOp::Abs => self.builder.ins().fabs(value),
                    TraceMathOp::Floor => self.builder.ins().floor(value),
                    TraceMathOp::Ceil => self.builder.ins().ceil(value),
                    TraceMathOp::Sqrt => self.builder.ins().sqrt(value),
                    _ => {
                        let helper: extern "C" fn(f64) -> f64 = match op {
                            TraceMathOp::Round => native_round,
                            TraceMathOp::Sin => native_sin,
                            TraceMathOp::Cos => native_cos,
                            TraceMathOp::Tan => native_tan,
                            TraceMathOp::Log => native_log,
                            TraceMathOp::Exp => native_exp,
                            _ => unreachable!(),
                        };
                        self.call_scalar_helper(helper as usize, &[value])
                    }
                };
                self.cache_value(one_result(node)?, result);
            }

            F64Binary { op, lhs, rhs } => {
                let divisor = self.trace.value(self.trace.canonical_value(*rhs))
                    .and_then(|value| match value.origin {
                        TraceValueOrigin::Constant(TraceConstant::F64Bits(bits)) => Some(f64::from_bits(bits)),
                        _ => None,
                    });
                let lhs = self.lower_value(*lhs)?;
                let rhs = self.lower_value(*rhs)?;
                let result = match op {
                    F64BinOp::Add => self.builder.ins().fadd(lhs, rhs),
                    F64BinOp::Sub => self.builder.ins().fsub(lhs, rhs),
                    F64BinOp::Mul => self.builder.ins().fmul(lhs, rhs),
                    F64BinOp::Div => self.builder.ins().fdiv(lhs, rhs),
                    F64BinOp::Rem => {
                        self.f64_remainder(lhs, rhs, divisor)
                    }
                };
                self.cache_value(one_result(node)?, result);
            }

            IntCompare { op, lhs, rhs } => {
                let lhs = self.lower_value(*lhs)?;
                let rhs = self.lower_value(*rhs)?;
                let result = self.int_compare(*op, lhs, rhs);
                self.cache_value(one_result(node)?, result);
            }

            F64Compare { op, lhs, rhs } => {
                let lhs = self.lower_value(*lhs)?;
                let rhs = self.lower_value(*rhs)?;
                let result = self.f64_compare(*op, lhs, rhs);
                self.cache_value(one_result(node)?, result);
            }

            RefEq { lhs, rhs } => {
                let lhs = self.lower_value(*lhs)?;
                let rhs = self.lower_value(*rhs)?;
                let result = self.builder.ins().icmp(IntCC::Equal, lhs, rhs);
                let result = self.bool32(result);
                self.cache_value(one_result(node)?, result);
            }

            IsNull { value } => {
                let value = self.lower_value(*value)?;
                let result = self.builder.ins().icmp_imm_s(IntCC::Equal, value, TAG_NULL as i64);
                let result = self.bool32(result);
                self.cache_value(one_result(node)?, result);
            }

            Select {
                condition,
                if_true,
                if_false,
            } => {
                let condition = self.lower_value(*condition)?;
                let if_true = self.lower_value(*if_true)?;
                let if_false = self.lower_value(*if_false)?;
                let result = self.builder.ins().select(condition, if_true, if_false);
                self.cache_value(one_result(node)?, result);
            }

            BoxInt32 { value } => {
                let value = self.lower_value(*value)?;
                let number = self.builder.ins().fcvt_from_sint(types::F64, value);
                let tagged = self
                    .builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number);
                self.cache_value(one_result(node)?, tagged);
            }

            BoxUInt32 { value } => {
                let value = self.lower_value(*value)?;
                let wide = self.builder.ins().uextend(types::I64, value);
                // Zero-extended: below 2^32, so the (single-instruction) signed
                // conversion is exact.
                let number = self.builder.ins().fcvt_from_sint(types::F64, wide);
                let tagged = self
                    .builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number);
                self.cache_value(one_result(node)?, tagged);
            }

            BoxF64 { value } => {
                let value = self.lower_value(*value)?;
                let tagged = self.box_f64(value);
                self.cache_value(one_result(node)?, tagged);
            }

            Int32ToF64 { value } => {
                let value = self.lower_value(*value)?;
                let number = self.builder.ins().fcvt_from_sint(types::F64, value);
                self.cache_value(one_result(node)?, number);
            }

            UInt32ToF64 { value } => {
                let value = self.lower_value(*value)?;
                let wide = self.builder.ins().uextend(types::I64, value);
                // Zero-extended: below 2^32, so the (single-instruction) signed
                // conversion is exact.
                let number = self.builder.ins().fcvt_from_sint(types::F64, wide);
                self.cache_value(one_result(node)?, number);
            }

            F64ToUInt32 { value, exit } => {
                let number = self.lower_value(*value)?;
                let result = self.f64_to_uint32(number, *exit)?;
                self.cache_value(one_result(node)?, result);
            }

            F64ToUInt32Wrap { value } => {
                // `num_to_u32`: in [-2^63, 2^63) truncation to i64 and its low
                // 32 bits are exactly ToUInt32. Anything else (NaN fails both
                // compares) takes the exact helper on a cold path.
                let number = self.lower_value(*value)?;
                let low = self.builder.ins().f64const(-9_223_372_036_854_775_808.0);
                let high = self.builder.ins().f64const(9_223_372_036_854_775_808.0);
                let ge_low = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, number, low);
                let lt_high = self.builder.ins().fcmp(FloatCC::LessThan, number, high);
                let ge_low = self.bool32(ge_low);
                let lt_high = self.bool32(lt_high);
                let in_range = self.bool_and(ge_low, lt_high);
                let fast = self.builder.create_block();
                let slow = self.builder.create_block();
                let join = self.builder.create_block();
                self.builder.set_cold_block(slow);
                if self.builder.current_block().is_some_and(|block| self.builder.func.blocks[block.index()].cold) {
                    self.builder.set_cold_block(fast);
                    self.builder.set_cold_block(join);
                }
                self.builder.append_block_param(join, types::I32);
                self.builder.ins().brif(in_range, fast, &[], slow, &[]);

                self.builder.switch_to_block(fast);
                let wide = self.builder.ins().fcvt_to_sint(types::I64, number);
                let low_bits = self.builder.ins().ireduce(types::I32, wide);
                self.builder.ins().jump(join, &[low_bits.into()]);

                self.builder.switch_to_block(slow);
                let exact = self.call_scalar_helper(native_to_uint32 as usize, &[number]);
                // An integer in [0, 2^32): the signed 64-bit conversion is exact.
                let wide = self.builder.ins().fcvt_to_sint(types::I64, exact);
                let wrapped = self.builder.ins().ireduce(types::I32, wide);
                self.builder.ins().jump(join, &[wrapped.into()]);

                self.builder.switch_to_block(join);
                let result = self.builder.block_params(join)[0];
                self.cache_value(one_result(node)?, result);
            }

            Int32ToUInt32 { value, exit } => {
                let integer = self.lower_value(*value)?;
                let negative = self.builder.ins().icmp_imm_s(IntCC::SignedLessThan, integer, 0);
                self.emit_side_exit(*exit, negative)?;
                // Same bits: a non-negative Int32 is that UInt32.
                self.cache_value(one_result(node)?, integer);
            }

            F64ToInt32 { value, exit } => {
                let number = self.lower_value(*value)?;

                let bits = self
                    .builder
                    .ins()
                    .bitcast(types::I64, Self::plain_mem(), number);
                let negative_zero = self
                    .builder
                    .ins()
                    .iconst(types::I64, (-0.0f64).to_bits() as i64);
                let is_negative_zero = self
                    .builder
                    .ins()
                    .icmp(IntCC::Equal, bits, negative_zero);
                let is_negative_zero = self.bool32(is_negative_zero);
                self.emit_side_exit(*exit, is_negative_zero)?;

                let min = self
                    .builder
                    .ins()
                    .f64const(f64::from_bits((i32::MIN as f64).to_bits()));
                let max = self
                    .builder
                    .ins()
                    .f64const(f64::from_bits((i32::MAX as f64).to_bits()));
                let ge = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::GreaterThanOrEqual, number, min);
                let le = self
                    .builder
                    .ins()
                    .fcmp(FloatCC::LessThanOrEqual, number, max);
                let ge = self.bool32(ge);
                let le = self.bool32(le);
                let in_range = self.bool_and(ge, le);
                let fail = self.bool_not(in_range);
                self.emit_side_exit(*exit, fail)?;

                let wide = self.builder.ins().fcvt_to_sint(types::I64, number);
                let back = self
                    .builder
                    .ins()
                    .fcvt_from_sint(types::F64, wide);
                let exact = self.builder.ins().fcmp(FloatCC::Equal, number, back);
                let exact = self.bool32(exact);
                let not_exact = self.bool_not(exact);
                self.emit_side_exit(*exit, not_exact)?;

                let result = self.builder.ins().ireduce(types::I32, wide);
                self.cache_value(one_result(node)?, result);
            }

            TaggedToHeapHandle { value, exit } => {
                let tagged = self.lower_value(*value)?;
                let mask = self
                    .builder
                    .ins()
                    .iconst(types::I64, TAG_HEAP_MASK as i64);
                let expected = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
                let masked = self.builder.ins().band(tagged, mask);
                let is_heap = self.builder.ins().icmp(IntCC::Equal, masked, expected);
                let is_heap = self.bool32(is_heap);
                let fail = self.bool_not(is_heap);
                self.emit_side_exit(*exit, fail)?;

                let payload = self
                    .builder
                    .ins()
                    .iconst(types::I64, PAYLOAD_MASK as i64);
                let handle = self.builder.ins().band(tagged, payload);
                self.cache_value(one_result(node)?, handle);
            }

            GuardHeapObject { value, kind, exit } => {
                let (entry, address) = self.heap_entry_for_value(
                    *value,
                    Self::runtime_heap_kind(*kind),
                    *exit,
                )?;
                let result = one_result(node)?;
                self.cache_value(result, entry);
                self.heap_addresses[result.0 as usize] = Some(address);
            }

            HeapLoadField { object, slot, exit } => {
                let (entry, owner_address) = self.heap_entry_for_value(*object, TraceHeapKind::Instance, *exit)?;
                let len = self.heap_entry_len(entry);
                self.guard_constant_index(len, *slot, *exit)?;
                self.observe_identity_access(*object, entry, IdentityAccess::Instance(*slot), false, *exit)?;
                let location = ForwardedHeapLocation::Field { entry, slot: *slot };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_instance_data(entry, owner_address);
                    let index = self.vm_binding_word(VmBindingKind::FieldSlot, *slot as u64)?;
                    let address = self.heap_element_address(data, index);
                    let region = self.slot_region(*slot, false);
                    let value = self.load_owned(region, address, *object);
                    self.remember_heap_load(location, value);
                    value
                };
                self.cache_value(one_result(node)?, result);
            }

            HeapStoreField { object, value, slot, exit } => {
                let tagged_value = self.lower_value(*value)?;
                let (entry, owner_address) =
                    self.heap_entry_for_value(*object, TraceHeapKind::Instance, *exit)?;
                let len = self.heap_entry_len(entry);
                self.guard_constant_index(len, *slot, *exit)?;
                let data = self.heap_entry_instance_data(entry, owner_address);
                let index = self.vm_binding_word(VmBindingKind::FieldSlot, *slot as u64)?;
                let address = self.heap_element_address(data, index);
                self.observe_identity_access(*object, entry, IdentityAccess::Instance(*slot), true, *exit)?;
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                let region = self.slot_region(*slot, false);
                self.store_owned(region, tagged_value, address, *object);
                self.publish_heap_store(
                    ForwardedHeapLocation::Field { entry, slot: *slot },
                    tagged_value,
                );
            }

            HeapLoadCell { cell, exit } => {
                let (entry, _) = self.heap_entry_for_value(*cell, TraceHeapKind::Cell, *exit)?;
                self.observe_identity_access(*cell, entry, IdentityAccess::Cell, false, *exit)?;
                let location = ForwardedHeapLocation::Cell { entry };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_data(entry);
                    let value = self.load_owned(self.memory.cell, data, *cell);
                    self.remember_heap_load(location, value);
                    value
                };
                self.cache_value(one_result(node)?, result);
            }

            GuardClosure { value, function_index, capture_count, exit } => {
                // Closure function identity and capture count are immutable and
                // published in the stable sidecar (len / metadata payload).
                let (entry, _, metadata) =
                    self.heap_entry_with_metadata_for_value(*value, TraceHeapKind::Closure, *exit)?;
                let actual = self.heap_entry_len(entry);
                let expected = self.vm_binding_word(VmBindingKind::PreparedFunctionIndex, *function_index as u64)?;
                let wrong_function = self.builder.ins().icmp(IntCC::NotEqual, actual, expected);
                self.emit_side_exit(*exit, wrong_function)?;
                let count = self.heap_metadata_payload(metadata);
                let wrong_count = self.builder.ins().icmp_imm_u(IntCC::NotEqual, count, *capture_count as i64);
                self.emit_side_exit(*exit, wrong_count)?;
            }

            ClosureCapture { closure, index, exit } => {
                let (entry, _, metadata) =
                    self.heap_entry_with_metadata_for_value(*closure, TraceHeapKind::Closure, *exit)?;
                let count = self.heap_metadata_payload(metadata);
                let out_of_range = self.builder.ins().icmp_imm_u(
                    IntCC::UnsignedLessThanOrEqual,
                    count,
                    *index as i64,
                );
                self.emit_side_exit(*exit, out_of_range)?;
                let captures = self.heap_entry_data(entry);
                let value = self.builder.ins().load(
                    types::I64,
                    Self::mem(self.memory.capture).with_invariant(self.memory.epoch_free),
                    captures,
                    (*index as i32) * std::mem::size_of::<RegisterWord>() as i32,
                );
                self.cache_value(one_result(node)?, value);
            }

            HeapStoreCell { cell, value, exit } => {
                let tagged_value = self.lower_value(*value)?;
                let (entry, owner_address) =
                    self.heap_entry_for_value(*cell, TraceHeapKind::Cell, *exit)?;
                let data = self.heap_entry_data(entry);
                self.observe_identity_access(*cell, entry, IdentityAccess::Cell, true, *exit)?;
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.store_owned(self.memory.cell, tagged_value, data, *cell);
                self.publish_heap_store(
                    ForwardedHeapLocation::Cell { entry },
                    tagged_value,
                );
            }

            HeapWriteBarrier { object, value, exit } => {
                if self.trace_value_may_be_heap(*value)? {
                    let tagged_value = self.lower_value(*value)?;
                    let mask = self.builder.ins().iconst(types::I64, TAG_HEAP_MASK as i64);
                    let tag = self.builder.ins().iconst(types::I64, TAG_HEAP as i64);
                    let masked = self.builder.ins().band(tagged_value, mask);
                    let is_heap = self.builder.ins().icmp(IntCC::Equal, masked, tag);

                    let barrier = self.builder.create_block();
                    let done = self.builder.create_block();
                    self.builder.ins().brif(is_heap, barrier, &[], done, &[]);

                    self.builder.switch_to_block(barrier);
                    // This block is conditional on the *stored value* being a heap
                    // reference. Keep the owner proof local: publishing it into the
                    // path-insensitive cache would make a branch-local SSA value
                    // visible after `done` when the barrier branch was not taken.
                    let tagged_object = self.lower_value(*object)?;
                    let (_, owner_address) = self.guard_live_heap_entry(tagged_object, *exit)?;
                    let callee = self.heap_barrier_callee();
                    let runtime = self.runtime_context();
                    let call = self.builder.ins().call_indirect(
                        self.heap_barrier_signature,
                        callee,
                        &[runtime, owner_address, tagged_value],
                    );
                    self.mark_gc_barrier(call);
                    self.builder.ins().jump(done, &[]);
                    self.builder.switch_to_block(done);
                }
            }

            ReactiveTrackField { object, slot, epoch_address } => {
                // Lower every operand on the main path: values first lowered
                // in the conditional block would not dominate later uses.
                let tagged = self.lower_value(*object)?;
                let index = self.vm_binding_word(VmBindingKind::FieldSlot, *slot as u64)?;
                let runtime = self.runtime_context();
                let pointer = self.vm_binding_word(VmBindingKind::ValueAddress, *epoch_address)?;
                let flags = self.absolute_mem(*epoch_address);
                let epoch = self.builder.ins().load(types::I64, flags, pointer, 0);
                let collecting = self.builder.ins().icmp_imm(IntCC::Equal, epoch, 0);
                let track = self.builder.create_block();
                let done = self.builder.create_block();
                self.builder.ins().brif(collecting, track, &[], done, &[]);
                self.builder.switch_to_block(track);
                let mode = self.builder.ins().iconst(types::I64, TRACE_REACTIVE_TRACK as i64);
                let old = self.builder.ins().iconst(types::I64, 0);
                self.call_reactive_field(&[runtime, tagged, index, mode, old], false);
                self.builder.ins().jump(done, &[]);
                self.builder.switch_to_block(done);
            }

            ReactiveFieldWritten { object, slot, old } => {
                let tagged = self.lower_value(*object)?;
                let index = self.vm_binding_word(VmBindingKind::FieldSlot, *slot as u64)?;
                let runtime = self.runtime_context();
                // Forwarding may have replaced the old word with an unboxed
                // value; then every write notifies (only ever extra work).
                let known = self.trace.value(self.trace.canonical_value(*old)).is_some_and(|value| value.rep == TraceRep::Tagged);
                let (mode, old) = if known {
                    (TRACE_REACTIVE_WRITTEN | TRACE_REACTIVE_OLD_KNOWN, self.lower_value(*old)?)
                } else {
                    (TRACE_REACTIVE_WRITTEN, self.builder.ins().iconst(types::I64, 0))
                };
                let mode = self.builder.ins().iconst(types::I64, mode as i64);
                self.call_reactive_field(&[runtime, tagged, index, mode, old], true);
                // The hit epoch may have changed.
                self.forwarded_absolute_loads.clear();
            }

            ReactiveComputedProbe { receiver, cache_slot, exit }
            | ReactiveComputedTrack { receiver, cache_slot, exit, .. } => {
                let tagged = self.lower_value(*receiver)?;
                let slot = self.vm_binding_word(VmBindingKind::FieldSlot, *cache_slot as u64)?;
                // Track mode: the value must be current; report the edge.
                let slot = match &node.kind {
                    ReactiveComputedTrack { nested, .. } => {
                        let mode = TRACE_REACTIVE_PROBE_TRACK | if *nested { TRACE_REACTIVE_PROBE_NESTED } else { 0 };
                        let mode = self.builder.ins().iconst(types::I64, mode as i64);
                        self.builder.ins().bor(slot, mode)
                    }
                    _ => slot,
                };
                let runtime = self.runtime_context();
                let callee = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.act),
                    self.activation,
                    offset_of!(TraceActivation, reactive_probe) as i32,
                );
                let call = self.builder.ins().call_indirect(self.reactive_probe_signature, callee, &[runtime, tagged, slot]);
                // Validation only stamps observer records (Rust-owned).
                let m = self.memory;
                self.builder.func.call_untouched.insert(
                    call,
                    std::vec![m.act, m.reg, m.sidecar, m.heap, m.vm_value, m.profile, m.str, m.binding, m.links],
                );
                let status = self.builder.inst_results(call)[0];
                // Zero: the cached value is current; the exit replays the read.
                let current = self.builder.ins().icmp_imm(IntCC::Equal, status, 0);
                self.emit_side_exit(*exit, current)?;
            }

            ReactiveNative { native, exit } => {
                let runtime = self.runtime_context();
                let code = self.builder.ins().iconst(types::I64, *native as i64);
                let callee = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.act),
                    self.activation,
                    offset_of!(TraceActivation, reactive_native) as i32,
                );
                let call = self.builder.ins().call_indirect(self.reactive_native_signature, callee, &[runtime, code]);
                // Collector and queue state are Rust-owned; the hit epoch is a
                // VM value slot.
                let m = self.memory;
                self.builder.func.call_untouched.insert(
                    call,
                    std::vec![m.act, m.reg, m.sidecar, m.heap, m.profile, m.str, m.binding, m.links],
                );
                let result = self.builder.inst_results(call)[0];
                let failed = self.builder.ins().icmp_imm(IntCC::Equal, result, TRACE_REACTIVE_NATIVE_FAILED as i64);
                self.emit_side_exit(*exit, failed)?;
                self.forwarded_absolute_loads.clear();
                self.cache_value(one_result(node)?, result);
            }

            ReactiveComputedCommit { receiver, cache_slot, function, value, deps, nested } => {
                let base = offset_of!(TraceActivation, direct_call_args) as i32;
                let word = std::mem::size_of::<u64>() as i32;
                for (index, dep) in deps.iter().enumerate() {
                    let object = self.lower_value(dep.object)?;
                    let slot = self.vm_binding_word(VmBindingKind::FieldSlot, dep.slot as u64)?;
                    let slot = if dep.computed {
                        let flag = self.builder.ins().iconst(types::I64, TRACE_REACTIVE_DEP_COMPUTED as i64);
                        self.builder.ins().bor(slot, flag)
                    } else {
                        slot
                    };
                    let at = base + 2 * index as i32 * word;
                    self.builder.ins().store(Self::mem(self.memory.act), object, self.activation, at);
                    self.builder.ins().store(Self::mem(self.memory.act), slot, self.activation, at + word);
                }
                let tagged = self.lower_value(*receiver)?;
                let slot = self.vm_binding_word(VmBindingKind::FieldSlot, *cache_slot as u64)?;
                let rep = self.value_rep(*value)?;
                let value = self.lower_value(*value)?;
                let value = self.normalize_to_word(value, rep);
                let pointer = self.builder.ins().iadd_imm(self.activation, base as i64);
                let flags = deps.len() as u64
                    | if *nested { TRACE_REACTIVE_COMMIT_NESTED } else { 0 }
                    | (function.0 as u64) << TRACE_REACTIVE_COMMIT_FUNCTION_SHIFT;
                let packed = self.builder.ins().iconst(types::I64, flags as i64);
                let runtime = self.runtime_context();
                let callee = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.act),
                    self.activation,
                    offset_of!(TraceActivation, reactive_commit) as i32,
                );
                let call = self.builder.ins().call_indirect(
                    self.reactive_commit_signature,
                    callee,
                    &[runtime, tagged, slot, value, pointer, packed],
                );
                // Reads the staged edges; writes hidden instance slots (cached
                // value, validation epoch, observer index).
                let m = self.memory;
                self.builder.func.call_untouched.insert(
                    call,
                    std::vec![m.reg, m.sidecar, m.vm_value, m.profile, m.str, m.binding, m.links],
                );
                self.forwarded_heap_loads.clear();
            }

            HeapListLen { list, exit } => {
                let (entry, _) = self.heap_entry_for_value(*list, TraceHeapKind::List, *exit)?;
                let len = self.heap_entry_len(entry);
                let len = self.builder.ins().ireduce(types::I32, len);
                self.cache_value(one_result(node)?, len);
                self.list_lengths.insert(one_result(node)?, self.trace.canonical_value(*list));
            }

            HeapListGet { list, index, exit } => {
                let (entry, _) = self.heap_entry_for_value(*list, TraceHeapKind::List, *exit)?;
                let index = self.validated_list_index(*list, *index, entry, *exit)?;
                self.observe_identity_access(*list, entry, IdentityAccess::List, false, *exit)?;
                let location = ForwardedHeapLocation::Indexed { entry, index };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_data(entry);
                    let address = self.heap_element_address(data, index);
                    let value = self.load_owned(self.memory.list, address, *list);
                    self.remember_heap_load(location, value);
                    value
                };
                self.cache_value(one_result(node)?, result);
            }

            GuardNoContract { value, kind, exit } => {
                let heap_kind = match kind {
                    TraceHeapObjectKind::List => TraceHeapKind::List,
                    TraceHeapObjectKind::Map => TraceHeapKind::Map,
                    _ => return Err(self.error("invalid contract guard kind".to_owned())),
                };
                let (entry, _) = self.heap_entry_for_value(*value, heap_kind, *exit)?;
                self.guard_uncontracted_store(entry, *exit)?;
            }

            HeapListSet { list, index, value, exit, numeric } => {
                let tagged_value = self.lower_value(*value)?;
                let (entry, owner_address) =
                    self.heap_entry_for_value(*list, TraceHeapKind::List, *exit)?;
                if *numeric {
                    self.guard_numeric_list_store(entry, *exit)?;
                } else {
                    self.guard_uncontracted_store(entry, *exit)?;
                }
                let index = self.validated_list_index(*list, *index, entry, *exit)?;
                let data = self.heap_entry_data(entry);
                let address = self.heap_element_address(data, index);
                self.observe_identity_access(*list, entry, IdentityAccess::List, true, *exit)?;
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.store_owned(self.memory.list, tagged_value, address, *list);
                self.publish_heap_store(
                    ForwardedHeapLocation::Indexed { entry, index },
                    tagged_value,
                );
            }

            NewObject { kind, fields, exit } => {
                let result = one_result(node)?;
                let values = offset_of!(TraceActivation, direct_call_args) as i32;
                for (index, field) in fields.iter().enumerate() {
                    let rep = self.value_rep(*field)?;
                    let value = self.lower_value(*field)?;
                    let word = self.normalize_to_word(value, rep);
                    self.builder.ins().store(
                        Self::mem(self.memory.act),
                        word,
                        self.activation,
                        values + (index * std::mem::size_of::<u64>()) as i32,
                    );
                }
                let (binding, raw) = object_kind_binding(*kind);
                let id = self.vm_binding_word(binding, raw)?;
                let tag = match kind {
                    TraceObjectKind::ShapedMap { .. } => TRACE_NEW_OBJECT_SHAPED_MAP,
                    TraceObjectKind::Instance { .. } => TRACE_NEW_OBJECT_INSTANCE,
                };
                let tag = self.builder.ins().iconst(types::I32, tag as i64);
                let count = self.builder.ins().iconst(types::I32, fields.len() as i64);
                let pointer = self.builder.ins().iadd_imm(self.activation, values as i64);
                let callee = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.act),
                    self.activation,
                    offset_of!(TraceActivation, new_object) as i32,
                );
                let runtime = self.runtime_context();
                let call = self.builder.ins().call_indirect(
                    self.new_object_signature,
                    callee,
                    &[runtime, tag, id, count, pointer],
                );
                let object = self.builder.inst_results(call)[0];
                // Zero: nothing was allocated; the exit replays the bytecode.
                let failed = self.builder.ins().icmp_imm(IntCC::Equal, object, 0);
                self.emit_side_exit(*exit, failed)?;
                self.cache_value(result, object);
            }

            StringConcat { left, right, exit } => {
                let left = self.lower_value(*left)?;
                let right = self.lower_value(*right)?;
                let callee = self.builder.ins().load(
                    self.pointer_type,
                    Self::mem(self.memory.act),
                    self.activation,
                    offset_of!(TraceActivation, string_concat) as i32,
                );
                let signature = self.builder.import_signature(lir::Signature::new(
                    &[self.pointer_type, types::I64, types::I64],
                    &[types::I64],
                    lir::CallConv::Host,
                ));
                let runtime = self.runtime_context();
                let call = self.builder.ins().call_indirect(signature, callee, &[runtime, left, right]);
                let string = self.builder.inst_results(call)[0];
                // Zero: nothing was published; the exit replays the bytecode.
                let failed = self.builder.ins().icmp_imm(IntCC::Equal, string, 0);
                self.emit_side_exit(*exit, failed)?;
                self.cache_value(one_result(node)?, string);
            }

            HeapListPush { list, value, exit } => {
                let tagged_list = self.lower_value(*list)?;
                let tagged_value = self.lower_value(*value)?;
                // Plain-List proof (shared Lists publish an invalid kind); the
                // helper gets the resolved entry and object (no handle lookups).
                let (entry, owner_address) = self.heap_entry_for_value(*list, TraceHeapKind::List, *exit)?;
                let callee = self.list_push_callee();
                let runtime = self.runtime_context();
                let call = self.builder.ins().call_indirect(
                    self.list_push_signature,
                    callee,
                    &[runtime, tagged_list, tagged_value, entry, owner_address],
                );
                let status = self.builder.inst_results(call)[0];
                // Nonzero: nothing happened; the exit replays the Invoke.
                self.emit_side_exit(*exit, status)?;
                self.invalidate_list_views();
            }

            HeapMapLen { map, exit } => {
                let (entry, _) = self.heap_entry_for_value(*map, TraceHeapKind::Map, *exit)?;
                let len = self.heap_entry_len(entry);
                let len = self.builder.ins().ireduce(types::I32, len);
                self.cache_value(one_result(node)?, len);
            }

            HeapMapGetShaped { map, key, expected_key, shape, slot, exit } => {
                let tagged_key = self.lower_value(*key)?;
                let (entry, owner_address, metadata) =
                    self.heap_entry_with_metadata_for_value(*map, TraceHeapKind::Map, *exit)?;
                self.guard_map_shape_once(*map, metadata, *shape, *exit)?;
                self.guard_string_bytes_once(*key, tagged_key, expected_key, *exit)?;
                // `slot` was resolved from this exact immutable shape while
                // recording. A successful shape guard therefore proves the dense
                // value array contains that slot; a second length/bounds guard is
                // redundant. Shape-changing operations are runtime boundaries and
                // invalidate `map_shape_proofs` before control can continue.
                self.observe_identity_access(*map, entry, IdentityAccess::ShapedMap(*slot), false, *exit)?;
                let location = ForwardedHeapLocation::ShapedMap { entry, slot: *slot };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_map_data(entry, owner_address);
                    let index = self.vm_binding_word(VmBindingKind::DenseSlot, *slot as u64)?;
                    let address = self.heap_element_address(data, index);
                    let region = self.slot_region(*slot, true);
                    let value = self.load_owned(region, address, *map);
                    self.remember_heap_load(location, value);
                    value
                };
                self.cache_value(one_result(node)?, result);
            }

            HeapMapGetPic { map, key, expected_key, entries, exit } => {
                debug_assert!(!entries.is_empty() && entries.len() <= 4);
                let tagged_key = self.lower_value(*key)?;
                let (entry, owner_address, metadata) =
                    self.heap_entry_with_metadata_for_value(*map, TraceHeapKind::Map, *exit)?;
                self.guard_string_bytes_once(*key, tagged_key, expected_key, *exit)?;

                let shape = self.heap_metadata_payload(metadata);
                // Family members may have different shapes but the same
                // physical slot. Then no per-alternative slot select is needed,
                // and the load gets the exact slot's region and forwarding.
                let uniform_slot = entries.first().map(|first| first.slot)
                    .filter(|&slot| entries.iter().all(|candidate| candidate.slot == slot));
                let mut matched = self.builder.ins().iconst(types::I32, 0);
                let mut selected_slot = self.builder.ins().iconst(types::I64, 0);
                for candidate in entries {
                    let expected_shape = self.vm_binding_i32(VmBindingKind::ShapeId, candidate.shape)?;
                    let is_shape = self.builder.ins().icmp(
                        IntCC::Equal,
                        shape,
                        expected_shape,
                    );
                    let is_shape32 = self.bool32(is_shape);
                    matched = self.builder.ins().bor(matched, is_shape32);
                    if uniform_slot.is_none() {
                        let slot = self.vm_binding_word(VmBindingKind::DenseSlot, candidate.slot as u64)?;
                        selected_slot = self.builder.ins().select(is_shape, slot, selected_slot);
                    }
                }
                let miss = self.builder.ins().icmp_imm(IntCC::Equal, matched, 0);
                self.emit_side_exit(*exit, miss)?;

                // Every selected slot came from an exact family-member shape, so
                // the shape match proves both property existence and dense bounds.
                let value = if let Some(slot) = uniform_slot {
                    self.observe_identity_access(*map, entry, IdentityAccess::ShapedMap(slot), false, *exit)?;
                    let location = ForwardedHeapLocation::ShapedMap { entry, slot };
                    if let Some(value) = self.forwarded_heap_load(location) {
                        value
                    } else {
                        let data = self.heap_entry_map_data(entry, owner_address);
                        let index = self.vm_binding_word(VmBindingKind::DenseSlot, slot as u64)?;
                        let address = self.heap_element_address(data, index);
                        let region = self.slot_region(slot, true);
                        let value = self.load_owned(region, address, *map);
                        self.remember_heap_load(location, value);
                        value
                    }
                } else {
                    // Out of single-slot forwarding: the physical slot is chosen
                    // dynamically and may differ between family members.
                    let data = self.heap_entry_map_data(entry, owner_address);
                    let address = self.heap_element_address(data, selected_slot);
                    self.load_owned(self.memory.map, address, *map)
                };
                self.cache_value(one_result(node)?, value);
            }

            HeapMapSetShaped { map, key, value, expected_key, shape, slot, exit } => {
                let tagged_key = self.lower_value(*key)?;
                let tagged_value = self.lower_value(*value)?;
                let (entry, owner_address, metadata) =
                    self.heap_entry_with_metadata_for_value(*map, TraceHeapKind::Map, *exit)?;
                // A shaped store is contract-safe: installing any contract that
                // changes existing-slot semantics moves the map to a typed shape
                // (or dictionary fallback), so the shape guard is the epoch check.
                self.guard_map_shape_once(*map, metadata, *shape, *exit)?;
                self.guard_string_bytes_once(*key, tagged_key, expected_key, *exit)?;
                // Exact shape identity also proves this existing dense slot is in
                // range. Shaped native stores never append/remove properties.
                let data = self.heap_entry_map_data(entry, owner_address);
                let index = self.vm_binding_word(VmBindingKind::DenseSlot, *slot as u64)?;
                let address = self.heap_element_address(data, index);
                self.observe_identity_access(*map, entry, IdentityAccess::ShapedMap(*slot), true, *exit)?;
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                let region = self.slot_region(*slot, true);
                self.store_owned(region, tagged_value, address, *map);
                self.publish_heap_store(
                    ForwardedHeapLocation::ShapedMap { entry, slot: *slot },
                    tagged_value,
                );
            }

            HeapStringLen { string, valid_utf8, exit } => {
                let entry = if *valid_utf8 {
                    let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                        *string,
                        TraceHeapKind::String,
                        *exit,
                    )?;
                    let byte_len32 = self.heap_metadata_payload(metadata);
                    let invalid = self.builder.ins().icmp_imm_u(
                        IntCC::Equal,
                        byte_len32,
                        TRACE_STRING_INVALID_UTF8 as i64,
                    );
                    let invalid = self.bool32(invalid);
                    self.emit_side_exit(*exit, invalid)?;
                    entry
                } else {
                    self.heap_entry_for_value(*string, TraceHeapKind::String, *exit)?.0
                };
                let len = self.heap_entry_len(entry);
                let len = self.builder.ins().ireduce(types::I32, len);
                self.cache_value(one_result(node)?, len);
            }

            HeapStringAsciiCodePointAt { string, index, exit } => {
                let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                    *string,
                    TraceHeapKind::String,
                    *exit,
                )?;
                // String sidecars store code-point count in len and UTF-8 byte
                // length in metadata. Equality proves every code point is one byte.
                let code_points = self.heap_entry_len(entry);
                let byte_len32 = self.heap_metadata_payload(metadata);
                let byte_len = self.builder.ins().uextend(types::I64, byte_len32);
                let same_length = self.builder.ins().icmp(
                    IntCC::Equal,
                    code_points,
                    byte_len,
                );
                // Metadata saturates below 24 bits. A saturated byte length cannot
                // prove ASCII because a non-ASCII string may have exactly that many
                // code points while occupying more UTF-8 bytes. Invalid UTF-8 (whose
                // stray bytes also count one code point each) is excluded too.
                let metadata_exact = self.builder.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    byte_len32,
                    TRACE_STRING_BYTES_SATURATED as i64,
                );
                let same_length = self.bool32(same_length);
                let metadata_exact = self.bool32(metadata_exact);
                let ascii = self.builder.ins().band(same_length, metadata_exact);
                let not_ascii = self.bool_not(ascii);
                self.emit_side_exit(*exit, not_ascii)?;

                let index = self.lower_value(*index)?;
                let index = self.normalize_list_index(index, byte_len, *exit)?;
                let data = self.heap_entry_data(entry);
                let address = self.builder.ins().iadd(data, index);
                let byte = self.builder.ins().load(
                    types::I8,
                    Self::mem(self.memory.str).with_invariant(self.memory.epoch_free),
                    address,
                    0,
                );
                let code_point = self.builder.ins().uextend(types::I32, byte);
                self.cache_value(one_result(node)?, code_point);
            }

            HeapStringCodePointAt { string, index, exit } => {
                let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                    *string,
                    TraceHeapKind::String,
                    *exit,
                )?;
                let byte_len32 = self.heap_metadata_payload(metadata);
                // Saturated lengths are inexact; invalid UTF-8 replays in the
                // interpreter, which decodes stray bytes byte-wise.
                let exact = self.builder.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    byte_len32,
                    TRACE_STRING_BYTES_SATURATED as i64,
                );
                let exact = self.bool32(exact);
                let saturated = self.bool_not(exact);
                self.emit_side_exit(*exit, saturated)?;

                let byte_len = self.builder.ins().uextend(types::I64, byte_len32);
                let index = self.lower_value(*index)?;
                let index = self.normalize_list_index(index, byte_len, *exit)?;
                let data = self.heap_entry_data(entry);

                let signature = self.builder.import_signature(lir::Signature::new(
                    &[self.pointer_type, self.pointer_type, self.pointer_type],
                    &[types::I32],
                    lir::CallConv::Host,
                ));
                let callee = self.builder.ins().iconst(
                    self.pointer_type,
                    native_decode_napalm_code_point as *const () as usize as i64,
                );
                let call = self.builder.ins().call_indirect(
                    signature,
                    callee,
                    &[data, byte_len, index],
                );
                let result = self.builder.inst_results(call)[0];
                self.cache_value(one_result(node)?, result);
            }

            HeapStringCharAt { string, index, exit } => {
                let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                    *string,
                    TraceHeapKind::String,
                    *exit,
                )?;
                // Exact byte lengths only (valid UTF-8 below the saturation
                // point); the helper needs the view's true extent.
                let byte_len32 = self.heap_metadata_payload(metadata);
                let exact = self.builder.ins().icmp_imm_u(
                    IntCC::UnsignedLessThan,
                    byte_len32,
                    TRACE_STRING_BYTES_SATURATED as i64,
                );
                let exact = self.bool32(exact);
                let inexact = self.bool_not(exact);
                self.emit_side_exit(*exit, inexact)?;

                let byte_len = self.builder.ins().uextend(types::I64, byte_len32);
                let code_points = self.heap_entry_len(entry);
                let index = self.lower_value(*index)?;
                let index = self.normalize_list_index(index, code_points, *exit)?;
                let data = self.heap_entry_data(entry);

                let signature = self.builder.import_signature(lir::Signature::new(
                    &[self.pointer_type, self.pointer_type, self.pointer_type, self.pointer_type],
                    &[types::I32],
                    lir::CallConv::Host,
                ));
                let callee = self.builder.ins().iconst(
                    self.pointer_type,
                    crate::napalm_interpreter::native_string_char_at as *const () as usize as i64,
                );
                let call = self.builder.ins().call_indirect(
                    signature,
                    callee,
                    &[data, byte_len, code_points, index],
                );
                let result = self.builder.inst_results(call)[0];
                self.cache_value(one_result(node)?, result);
            }

            HeapAwaitFulfilled { promise, exit } => {
                let (entry, _, metadata) = self.heap_entry_with_metadata_for_value(
                    *promise,
                    TraceHeapKind::Promise,
                    *exit,
                )?;
                let state = self.heap_metadata_payload(metadata);
                let not_fulfilled = self.builder.ins().icmp_imm_u(
                    IntCC::NotEqual,
                    state,
                    TRACE_PROMISE_FULFILLED as i64,
                );
                self.emit_side_exit(*exit, not_fulfilled)?;
                let value = self.heap_entry_promise_value(entry);
                self.cache_value(one_result(node)?, value);
            }

            ReadBarrier { value } => {
                self.invalidate_heap_proofs();
                let value = self.lower_value(*value)?;
                self.cache_value(one_result(node)?, value);
            }
        }

        Ok(())
    }
}

pub(crate) fn clif_type(rep: TraceRep) -> ClifType {
    match rep {
        TraceRep::Tagged | TraceRep::HeapHandle | TraceRep::RawPtr => types::I64,
        TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => types::I32,
        TraceRep::F64 => types::F64,
    }
}

#[cfg(test)]
mod tests {
    use std::vec::Vec;
    use super::*;

    #[test]
    fn shape_aware_forwarding_only_invalidates_overlapping_locations() {
        let (a, b) = (Value(1), Value(2));
        let map0 = ForwardedHeapLocation::ShapedMap { entry: a, slot: 0 };
        let map1 = ForwardedHeapLocation::ShapedMap { entry: a, slot: 1 };
        let instance0 = ForwardedHeapLocation::Field { entry: a, slot: 0 };
        let instance1 = ForwardedHeapLocation::Field { entry: b, slot: 1 };
        let cell = ForwardedHeapLocation::Cell { entry: a };
        let list = ForwardedHeapLocation::Indexed { entry: a, index: Value(3) };
        // One physical slot may be reached through different values: distinct
        // values never prove distinct objects.
        assert!(map0.may_alias(&ForwardedHeapLocation::ShapedMap { entry: b, slot: 0 }));
        assert!(instance0.may_alias(&ForwardedHeapLocation::Field { entry: b, slot: 0 }));
        assert!(cell.may_alias(&ForwardedHeapLocation::Cell { entry: b }));
        assert!(list.may_alias(&ForwardedHeapLocation::Indexed { entry: b, index: Value(4) }));
        // Distinct physical slots and guarded kinds never overlap.
        assert!(!map0.may_alias(&map1));
        assert!(!instance0.may_alias(&instance1));
        assert!(!map0.may_alias(&instance0));
        assert!(!map0.may_alias(&cell));
        assert!(!map0.may_alias(&list));
    }

    /// Straight-line `pc`-anchored side trace: reads R1 as a UInt32 (`R1 | 1`
    /// into R0), so its optimized form has a UInt32 `GuardedEntry` of R1.
    fn uint32_entry_trace(id: u32) -> Trace {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Side, location: TraceLocation::new(FuncId(0), BytecodePc(4)) };
        let mut builder = TraceBuilder::new(TraceId(id), anchor);
        let word = builder.read_slot(FrameSlot::General(Reg(1)), TraceType::Any, TraceRep::Tagged);
        let guard = builder.add_side_exit(ExitReason::GuardUnsignedInteger, BytecodePc(4));
        let unsigned = builder.emit1(TraceInst::GuardUInt32 { value: word, exit: guard }, TraceType::UInt32, TraceRep::UInt32);
        let one = builder.constant(TraceConstant::Int32(1));
        let one = builder.emit1(TraceInst::Reinterpret { value: one }, TraceType::UInt32, TraceRep::UInt32);
        let or = builder.emit1(TraceInst::IntBinary { op: IntBinOp::BitOr, lhs: unsigned, rhs: one }, TraceType::UInt32, TraceRep::UInt32);
        let boxed = builder.emit1(TraceInst::BoxUInt32 { value: or }, TraceType::Num, TraceRep::Tagged);
        builder.write_slot(FrameSlot::General(Reg(0)), boxed);
        let end = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(9));
        builder.set_terminator(TraceTerminator::Exit(end));
        let mut trace = builder.finish().expect("valid side trace");
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut trace).unwrap();
        trace
    }

    /// The exit of the UInt32 entry guard of `trace`.
    fn uint32_entry_exit(trace: &Trace) -> SideExitId {
        region_typed_entry_slots(trace)
            .into_iter()
            .find(|&(slot, rep, _)| slot == FrameSlot::General(Reg(1)) && rep == TraceRep::UInt32)
            .map(|(_, _, exit)| exit)
            .expect("a UInt32 GuardedEntry of R1")
    }

    /// Region H -> A -> B where A's failing UInt32 entry guard links to B,
    /// which has the same typed entry. That link must not pass A's guarded
    /// value (its guard just failed): lowering it inside the guard's shared
    /// stub re-ran the guard, whose failure jumped back into that same stub.
    /// Every member here is straight-line, so the region's CFG must be
    /// acyclic; that cycle hung forever at run time.
    #[test]
    fn region_link_from_a_failed_entry_guard_never_reenters_its_stub() {
        use crate::napalm_trace_ir::{ExitReason, TraceAnchor, TraceBuilder, TraceKind, TraceTerminator};
        let anchor = TraceAnchor { kind: TraceKind::Loop, location: TraceLocation::new(FuncId(0), BytecodePc(0)) };
        let mut builder = TraceBuilder::new(TraceId(0), anchor);
        let to_a = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(4));
        builder.set_terminator(TraceTerminator::Exit(to_a));
        let head = builder.finish().expect("valid head");
        let (a, b) = (uint32_entry_trace(1), uint32_entry_trace(2));
        let link = |trace: &Trace, exit: SideExitId, child: TraceId| {
            let mut plans = trace.exits.iter().map(|exit| CompiledExitPlan::from_exit(trace, exit).unwrap()).collect::<Vec<_>>();
            plans[exit.0 as usize].target = ExitTarget::Trace(child);
            plans[exit.0 as usize].native_linkable = true;
            plans
        };
        let head_plans = link(&head, to_a, a.id);
        let a_plans = link(&a, uint32_entry_exit(&a), b.id);
        let b_plans = b.exits.iter().map(|exit| CompiledExitPlan::from_exit(&b, exit).unwrap()).collect::<Vec<_>>();
        let member = |trace: &'static Trace, exit_plans: &'static [CompiledExitPlan]| CraneliftFunctionMember {
            trace,
            exit_plans,
            vm_binding_slots: collect_vm_bindings(trace).2,
            profile: None,
        };
        let leak = |trace: Trace| -> &'static Trace { Box::leak(Box::new(trace)) };
        let plans = |plans: Vec<CompiledExitPlan>| -> &'static [CompiledExitPlan] { Box::leak(plans.into_boxed_slice()) };
        let members = [
            member(leak(head), plans(head_plans)),
            member(leak(a), plans(a_plans)),
            member(leak(b), plans(b_plans)),
        ];
        let function = trace_lir(&members, &TracingJitOptions::default(), false).expect("region lowering");

        // Depth-first search for a back edge (gray successor).
        let successors = |block: usize| -> Vec<usize> {
            function.blocks[block].insts.last().map_or_else(Vec::new, |&inst| {
                function.insts[inst.index()].data.edges().iter().map(|edge| edge.block.index()).collect()
            })
        };
        let mut state = vec![0u8; function.blocks.len()];
        let mut stack = vec![(0usize, 0usize)];
        state[0] = 1;
        while let Some(&mut (block, ref mut next)) = stack.last_mut() {
            let succ = successors(block);
            if let Some(&target) = succ.get(*next) {
                *next += 1;
                assert_ne!(state[target], 1, "region CFG cycle through block {target}: a stub re-enters itself");
                if state[target] == 0 {
                    state[target] = 1;
                    stack.push((target, 0));
                }
            } else {
                state[block] = 2;
                stack.pop();
            }
        }
    }
}