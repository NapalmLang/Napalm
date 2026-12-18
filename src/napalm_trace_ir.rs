//! Trace SSA, architectural snapshots, and the runtime synchronization boundary.
//! Full runtime calls commit registers before invoking the VM. Values read afterwards
//! are fresh loads: no heap or register assumption survives a full runtime call.
//! Non-GC leaf runtime calls are also supported: they synchronize dirty architectural
//! registers but preserve unaffected SSA values across the call. Runtime-written result
//! slots are explicitly reloaded afterwards.

use crate::napalm_arena::{ScratchMap as HashMap, ScratchSet as HashSet, ScratchSmallMap as SmallMap, ScratchSmallSet as SmallSet};
use crate::napalm_bytecode::{ArgReg, BytecodePc, Reg, RegisterKind, ReturnReg, SpecialReg, MAX_NAPALM_ARITY};
use crate::napalm_ir::{BuiltinId, CmpKind, F64BinOp, F64UnaryOp, FuncId, IntBinOp, IntUnaryOp, StringId, Type};

macro_rules! id {
    ($($name:ident),*) => {$(
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        pub struct $name(pub u32);
    )*};
}
id!(TraceId, TraceValueId, SideExitId, TraceFrameId);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TraceLocation { pub function: FuncId, pub pc: BytecodePc }
impl TraceLocation {
    pub const fn new(function: FuncId, pc: BytecodePc) -> Self { Self { function, pc } }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum FrameSlot { General(Reg), Argument(ArgReg), Return(ReturnReg), Special(SpecialReg) }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceRep { Tagged, Int32, UInt32, F64, Bool, HeapHandle, RawPtr }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceType { Any, Null, Bool, Num, Int32, UInt32, F64 }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceClass { Builtin(BuiltinId) }

/// One hidden-shape alternative in a structural-property PIC.
/// `slot` is the physical dense-map slot selected when `shape` matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TraceShapeSlot {
    pub shape: u32,
    pub slot: u32,
}

/// Heap kind proven by GuardHeapObject. Kept in backend-neutral Trace IR so
/// recorder and backend can share the proof without depending on the runtime
/// sidecar's concrete enum definition. Cross-node guard optimization is left to
/// the dedicated Trace IR optimization pass work.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceHeapObjectKind {
    String,
    List,
    Map,
    Cell,
    Instance,
    Promise,
    Range,
    Closure,
    Fiber,
    Module,
    Class,
    Foreign,
}
/// Layout of an object allocated by the trace itself (`TraceInst::NewObject`),
/// or kept virtual by allocation sinking (`TraceVirtualObject`).
///
/// Ids are recording-time metadata: native code relocates them through the
/// VM-binding table (`ShapeId` / `ClassKey`), never as immediates.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceObjectKind {
    /// Shaped Map with `len` (<= 4) inline dense value slots.
    ShapedMap { shape: u32, len: u8 },
    /// Class instance (receiver-class key) with `fields` fields, all stored
    /// inline (<= 4).
    Instance { class: u64, fields: u8 },
}

impl TraceObjectKind {
    /// Number of dense value slots (`NewObject::fields` has exactly this many).
    pub fn slots(self) -> usize {
        match self {
            Self::ShapedMap { len, .. } => len as usize,
            Self::Instance { fields, .. } => fields as usize,
        }
    }

    pub fn heap_kind(self) -> TraceHeapObjectKind {
        match self {
            Self::ShapedMap { .. } => TraceHeapObjectKind::Map,
            Self::Instance { .. } => TraceHeapObjectKind::Instance,
        }
    }
}

/// Inline capacity shared by shaped Maps and class instances.
pub const TRACE_OBJECT_MAX_SLOTS: usize = 4;

/// An allocation removed by allocation sinking that a side exit still needs.
/// The exit materializes it (with these field values) before resuming the
/// interpreter. A field may reference another virtual object of the same exit.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TraceVirtualObject {
    pub kind: TraceObjectKind,
    pub fields: Vec<SnapshotValue>,
    /// Loop-carried objects only: `(flag, object)`. While `flag` is true (the
    /// first iteration) the carried value is still the real object the loop was
    /// entered with, so the exit writes `object` itself instead of a copy.
    pub initial: Option<(SnapshotValue, SnapshotValue)>,
}

impl TraceVirtualObject {
    /// Snapshot values read by this object: fields, then flag and initial object.
    pub fn values(&self) -> impl Iterator<Item = &SnapshotValue> {
        self.fields.iter().chain(self.initial.iter().flat_map(|(flag, object)| [flag, object]))
    }

    pub fn values_mut(&mut self) -> impl Iterator<Item = &mut SnapshotValue> {
        self.fields.iter_mut().chain(self.initial.iter_mut().flat_map(|(flag, object)| [flag, object]))
    }

    /// Words this object takes in a side exit's materialization buffer.
    pub fn words(&self) -> usize {
        1 + self.kind.slots() + if self.initial.is_some() { 2 } else { 0 }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceConstant {
    Null,
    Bool(bool),
    NumBits(u64),
    Int32(i32),
    F64Bits(u64),
    /// VM-lifetime-stable tagged value materialized while recording. This raw
    /// word is trace metadata only: native lowering must route it through the
    /// current TraceActivation VM-binding table instead of embedding it in code.
    /// Persistent roots (for example interned strings/builtin objects) therefore
    /// remain valid across GC while the machine code stays VM-relocatable.
    StableTagged(u64),
    String(StringId),
    BuiltinClass(BuiltinId),
}
impl TraceConstant {
    pub(crate) fn layout(self) -> (TraceType, TraceRep) {
        match self {
            Self::Null => (TraceType::Null, TraceRep::Tagged),
            Self::Bool(_) => (TraceType::Bool, TraceRep::Tagged),
            Self::NumBits(_) => (TraceType::Num, TraceRep::Tagged),
            Self::Int32(_) => (TraceType::Int32, TraceRep::Int32),
            Self::F64Bits(_) => (TraceType::F64, TraceRep::F64),
            _ => (TraceType::Any, TraceRep::Tagged),
        }
    }
}
#[derive(Clone, Debug)]
pub enum TraceValueOrigin {
    EntrySlot { frame: TraceFrameId, slot: FrameSlot },
    /// Value guarded/unboxed once in the native preheader. This is used for
    /// invariant loop inputs that would otherwise repeat GuardF64/GuardInt32/GuardUInt32.
    GuardedEntry { value: TraceValueId, exit: SideExitId },
    Constant(TraceConstant),
    InstResult { node: usize }, LoopPhi { slot: FrameSlot },
    /// Optimizer-created loop state without an architectural register slot.
    LoopTemporary,
    Alias(TraceValueId),
}
#[derive(Clone, Debug)]
pub struct TraceValue { pub id: TraceValueId, pub ty: TraceType, pub rep: TraceRep, pub origin: TraceValueOrigin }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TraceSwitchGuard { Case(i64), Default { excluded: Vec<i64> } }
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TraceMathOp { Abs, Floor, Ceil, Sqrt, Round, Sin, Cos, Tan, Log, Exp }
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct TraceDirectCall {
    /// Prepared bytecode-function index resolved while recording. It is stable for
    /// the lifetime of the Interpreter/JIT instance that owns this trace.
    pub function_index: u32,
    pub destination: Reg,
    /// Dynamic call subject. Method ABI calls store the receiver here; closure
    /// ABI calls store the closure value itself (explicit CallClosure or a proven
    /// ordinary Invoke("call")).
    pub receiver: TraceValueId,
    pub args: Vec<TraceValueId>,
    /// Number of closure captures associated with this known target. Generated
    /// code may stage the stable sidecar capture-array pointer when a scratch slot
    /// is available. Zero for non-closure ABI calls.
    pub closure_capture_count: u16,
    /// Closure ABI calls specialize an immutable closure function identity. The
    /// side exit replays the original source opcode if heap kind or function index
    /// no longer matches the observation used to build this trace.
    pub closure_guard_exit: Option<SideExitId>,
}

/// One dependency read by a natively recomputed `computed` body: field `slot`
/// of the tagged instance `object`, or (`computed`) the computed whose hidden
/// cache slot is `slot`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TraceReactiveDep {
    pub object: TraceValueId,
    pub slot: u32,
    pub computed: bool,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum TraceInst {
    Nop,
    Copy { value: TraceValueId },
    Reinterpret { value: TraceValueId },
    LoadFrameSlot { slot: FrameSlot },
    CommitFrameSlot { slot: FrameSlot, value: TraceValueId },
    /// Executes one synchronized runtime boundary. `direct_call` is used after
    /// dynamic dispatch has been specialized to a known synchronous bytecode
    /// target. Generated code has already guarded the method-table epoch and
    /// receiver class set (plus exact List arity for InvokeSpread), then materializes
    /// receiver/arguments directly into TraceActivation scratch storage.
    Runtime {
        location: TraceLocation,
        next: BytecodePc,
        terminal: bool,
        direct_call: Option<TraceDirectCall>,
    },
    /// Executes a call-like bytecode and, on the successful synchronous path,
    /// runs the callee until control returns to the same caller frame at `next`.
    /// This is a full GC/memory epoch: no heap address or cached register value
    /// may survive it, but it avoids bouncing through the tiering manager merely
    /// because a call pushed a temporary bytecode frame.
    RuntimeCall { location: TraceLocation, next: BytecodePc },
    /// Access to a VM-owned, lifetime-stable tagged Value slot. `address` is
    /// recording metadata only; native lowering resolves it through the current
    /// TraceActivation VM-binding table so no Interpreter address is baked into
    /// machine code.
    LoadAbsoluteValue { address: u64 },
    StoreAbsoluteValue { address: u64, value: TraceValueId },
    /// Saturating increment of a lifetime-stable u64 profile counter. The raw
    /// address is likewise relocation metadata, never a native immediate.
    IncrementProfileCounter { address: u64 },
    /// Specialized `IsInstance`: the class operand is guarded against the
    /// observed class object and the tested value is compared against the
    /// immutable runtime receiver-class keys of that class and its subclasses.
    IsInstanceObserved {
        value: TraceValueId,
        class: TraceValueId,
        expected_class: u64,
        instance_classes: Vec<u64>,
        /// Finalized runtime classes known when recording. A future/dynamically
        /// linked class outside this set side-exits instead of returning a stale
        /// false result.
        known_classes: Vec<u64>,
        exit: SideExitId,
    },
    GuardTruthy { value: TraceValueId, exit: SideExitId },
    GuardFalsey { value: TraceValueId, exit: SideExitId },
    GuardNotNull { value: TraceValueId, exit: SideExitId },
    GuardF64 { value: TraceValueId, exit: SideExitId },
    GuardInt32 { value: TraceValueId, exit: SideExitId },
    GuardUInt32 { value: TraceValueId, exit: SideExitId },
    GuardBounds { index: TraceValueId, length: TraceValueId, exit: SideExitId },
    GuardEq { lhs: TraceValueId, rhs: TraceValueId, exit: SideExitId },
    GuardSwitch { tag: TraceValueId, observed: TraceSwitchGuard, exit: SideExitId },
    GuardType { value: TraceValueId, expected: TraceType, exit: SideExitId },
    /// Runtime class keys in the stable heap sidecar (independent of Rust layout).
    GuardClass { value: TraceValueId, classes: Vec<u64>, exit: SideExitId },
    /// Method-table version captured by speculative inlining/devirtualization.
    GuardMethodEpoch { expected: u64, exit: SideExitId },
    IntUnary { op: IntUnaryOp, value: TraceValueId },
    IntBinary { op: IntBinOp, lhs: TraceValueId, rhs: TraceValueId },
    IntBinaryChecked { op: IntBinOp, lhs: TraceValueId, rhs: TraceValueId, exit: SideExitId },
    F64Unary { op: F64UnaryOp, value: TraceValueId },
    F64Math { op: TraceMathOp, value: TraceValueId },
    F64Binary { op: F64BinOp, lhs: TraceValueId, rhs: TraceValueId },
    IntCompare { op: CmpKind, lhs: TraceValueId, rhs: TraceValueId },
    F64Compare { op: CmpKind, lhs: TraceValueId, rhs: TraceValueId },
    RefEq { lhs: TraceValueId, rhs: TraceValueId },
    IsNull { value: TraceValueId },
    Select { condition: TraceValueId, if_true: TraceValueId, if_false: TraceValueId },
    BoxInt32 { value: TraceValueId }, BoxUInt32 { value: TraceValueId }, BoxF64 { value: TraceValueId },
    Int32ToF64 { value: TraceValueId }, UInt32ToF64 { value: TraceValueId }, F64ToInt32 { value: TraceValueId, exit: SideExitId },
    /// `value` (F64) as a UInt32: exits unless it is an exact integer in
    /// [0, 2^32) (-0 converts to 0). `GuardUInt32` minus the tag test.
    F64ToUInt32 { value: TraceValueId, exit: SideExitId },
    /// `value` (Int32) as a UInt32 with the same bits: exits when negative.
    Int32ToUInt32 { value: TraceValueId, exit: SideExitId },
    /// Napalm's bitwise coercion (`num_to_u32`) of `value` (F64): truncates
    /// toward zero and wraps modulo 2^32 (NaN and infinities give 0). Total:
    /// every operand stays native. Unlike `F64ToUInt32` the result is not
    /// `value` itself.
    F64ToUInt32Wrap { value: TraceValueId },
    TaggedToHeapHandle { value: TraceValueId, exit: SideExitId },
    /// Prove heap tag, liveness and semantic heap kind once and return the stable
    /// TraceHeapEntry pointer. The moving object address is deliberately *not* the
    /// result; native heap operations reload it from this sidecar after each epoch.
    GuardHeapObject { value: TraceValueId, kind: TraceHeapObjectKind, exit: SideExitId },
    HeapLoadField { object: TraceValueId, slot: u32, exit: SideExitId },
    HeapStoreField { object: TraceValueId, value: TraceValueId, slot: u32, exit: SideExitId },
    HeapLoadCell { cell: TraceValueId, exit: SideExitId },
    /// Prove a Closure of one immutable prepared function with exactly
    /// `capture_count` captures (no result). Used by closure inlining; a
    /// mismatch replays the original call.
    GuardClosure { value: TraceValueId, function_index: u32, capture_count: u16, exit: SideExitId },
    /// Read capture `index` of a Closure. The backend validates Closure kind and
    /// `index < capture count` itself, so the read stays safe if it is hoisted
    /// above GuardClosure. Capture arrays are immutable; mutable captured
    /// variables are Cells, accessed through HeapLoadCell/HeapStoreCell.
    ClosureCapture { closure: TraceValueId, index: u16, exit: SideExitId },
    HeapStoreCell { cell: TraceValueId, value: TraceValueId, exit: SideExitId },
    /// Explicit GC post-barrier. Non-heap values are a native no-op; a heap value
    /// validates the owner handle before invoking the non-allocating barrier.
    HeapWriteBarrier { object: TraceValueId, value: TraceValueId, exit: SideExitId },
    /// Reactive VM: a read of field `slot` of the tagged instance `object`. While
    /// a dependency collector runs (the VM hit epoch at `epoch_address` reads 0)
    /// the read is reported to it, exactly like the baseline field handlers;
    /// otherwise this costs one compare. Keeps a trace recorded outside any
    /// computed valid when it later runs inside one.
    ReactiveTrackField { object: TraceValueId, slot: u32, epoch_address: u64 },
    /// Reactive VM: field `slot` of the tagged instance `object` was just stored.
    /// `old` is the field's previous tagged word; a different current word bumps
    /// the reactive epoch and notifies subscribers. Clobbers the hit epoch.
    ReactiveFieldWritten { object: TraceValueId, slot: u32, old: TraceValueId },
    /// Start of a `computed` getter body the trace recomputes natively: exits
    /// (replaying the read) unless the computed of tagged instance `receiver`
    /// with hidden cache slot `cache_slot` must run. Changes nothing visible.
    ReactiveComputedProbe { receiver: TraceValueId, cache_slot: u32, exit: SideExitId },
    /// A read of a `computed` whose cached value must be current (exits
    /// otherwise, replaying the read), reported as an edge to the collector
    /// running at that moment unless `nested` (an enclosing recomputed body
    /// records it). The cached value itself is an ordinary field load.
    ReactiveComputedTrack { receiver: TraceValueId, cache_slot: u32, nested: bool, exit: SideExitId },
    /// A zero-argument internal `__Reactive` entry point of the reactive
    /// prelude's effect machinery (`native` is a `ReactiveNative` code): no
    /// Napalm code, no GC. Exits, replaying the call, when the baseline must
    /// raise its error.
    ReactiveNative { native: u8, exit: SideExitId },
    /// End of that body: publish `value` as the computed's cached value, with
    /// `deps` (every field and computed the body read, in order) as its edges,
    /// exactly like the baseline collector. `nested`: read by an enclosing
    /// recomputed body, whose own commit records this computed as a dependency;
    /// otherwise a dependency collector running at that moment observes it.
    /// Writes hidden instance slots (a heap barrier for forwarding).
    ReactiveComputedCommit {
        receiver: TraceValueId,
        cache_slot: u32,
        /// The getter (program-wide id), recorded on the computed's record.
        function: FuncId,
        value: TraceValueId,
        deps: Vec<TraceReactiveDep>,
        nested: bool,
    },
    HeapListLen { list: TraceValueId, exit: SideExitId },
    HeapListGet { list: TraceValueId, index: TraceValueId, exit: SideExitId },
    /// Keep the contract check explicit so dead-store elimination cannot erase a failing write.
    GuardNoContract { value: TraceValueId, kind: TraceHeapObjectKind, exit: SideExitId },
    /// `numeric`: the list must publish `TRACE_LIST_ELEMENTS_NUMBER` (every
    /// contract is `List<Num>`) and `value` is already proven a Number; when
    /// false the list must carry no contract at all.
    HeapListSet { list: TraceValueId, index: TraceValueId, value: TraceValueId, exit: SideExitId, numeric: bool },
    /// `list.push(value)` (the stock builtin) through `TraceActivation::list_push`,
    /// without a runtime boundary. `exit` (taken before any effect) replays the
    /// Invoke for anything but a plain List the helper accepts. A push changes
    /// the List's length and may move its element buffer: it clobbers every
    /// List length/element fact and every backend cache of List data/length.
    HeapListPush { list: TraceValueId, value: TraceValueId, exit: SideExitId },
    HeapMapLen { map: TraceValueId, exit: SideExitId },
    /// Direct access to the dense value array of a shape-backed Map. Dynamic
    /// keys are guarded by exact UTF-8 content, never by recyclable heap handle.
    HeapMapGetShaped {
        map: TraceValueId,
        key: TraceValueId,
        expected_key: Vec<u8>,
        shape: u32,
        slot: u32,
        exit: SideExitId,
    },
    /// Polymorphic structural-property load. Every entry implements the same
    /// logical interface/record slot but may place it at a different physical
    /// hidden-shape offset. The shape comparison selects the physical slot.
    HeapMapGetPic {
        map: TraceValueId,
        key: TraceValueId,
        expected_key: Vec<u8>,
        entries: Vec<TraceShapeSlot>,
        exit: SideExitId,
    },
    HeapMapSetShaped {
        map: TraceValueId,
        key: TraceValueId,
        value: TraceValueId,
        expected_key: Vec<u8>,
        shape: u32,
        slot: u32,
        exit: SideExitId,
    },
    /// Code-point count of a String. `valid_utf8` adds the stock `length`
    /// rule that invalid UTF-8 is an error: such Strings take `exit` instead
    /// (the typed StringLen opcode counts them byte-wise and leaves it false).
    HeapStringLen { string: TraceValueId, valid_utf8: bool, exit: SideExitId },
    /// ASCII fast path for StringCodePointAt. Strings are immutable; generated
    /// code dynamically proves byte_len == code_point_len before loading one byte.
    HeapStringAsciiCodePointAt { string: TraceValueId, index: TraceValueId, exit: SideExitId },
    /// General UTF-8/byte-sequence code-point lookup. Generated code validates
    /// the String and byte offset, then calls a pure native decoder with no VM
    /// synchronization or GC boundary.
    HeapStringCodePointAt { string: TraceValueId, index: TraceValueId, exit: SideExitId },
    /// Stock `codePointAt` semantics on any valid UTF-8 String: the code point
    /// at a *code-point* index, resolved by a pure native helper through the
    /// buffer's code-point index. Invalid text, saturated byte lengths and
    /// out-of-range indices take `exit`.
    HeapStringCharAt { string: TraceValueId, index: TraceValueId, exit: SideExitId },
    /// `left + right` of two Strings as a fresh String, through the
    /// `TraceActivation::string_concat` helper. It allocates from the TLAB
    /// without a safepoint (no GC, no memory epoch); operands that are not
    /// Strings, or a heap that needs a collection, take `exit`, which replays
    /// the StringConcat bytecode.
    StringConcat { left: TraceValueId, right: TraceValueId, exit: SideExitId },
    /// Fast path for `await` when the observed Promise is already fulfilled.
    /// Pending/rejected/non-Promise values side-exit to the original Await opcode.
    HeapAwaitFulfilled { promise: TraceValueId, exit: SideExitId },
    ReadBarrier { value: TraceValueId },
    /// Allocate a complete, unpublished object without a runtime boundary:
    /// `fields` are its dense slot values (`kind.slots()` of them). Native code
    /// only uses the TLAB fast path, so this never collects; when the TLAB is
    /// exhausted (or the VM refuses) `exit` replays the allocating bytecode.
    /// Allocation sinking removes the node when the object does not escape.
    NewObject { kind: TraceObjectKind, fields: Vec<TraceValueId>, exit: SideExitId },
}
impl TraceInst {
    pub fn visit_operands(&mut self, mut f: impl FnMut(&mut TraceValueId)) {
        use TraceInst::*;
        match self {
            Runtime { direct_call: Some(call), .. } => {
                f(&mut call.receiver);
                for arg in &mut call.args { f(arg); }
            }
            NewObject { fields, .. } => {
                for field in fields { f(field); }
            }
            ReactiveComputedCommit { receiver, value, deps, .. } => {
                f(receiver);
                f(value);
                for dep in deps { f(&mut dep.object); }
            }
            Nop | LoadFrameSlot { .. } | Runtime { direct_call: None, .. } | RuntimeCall { .. }
            | LoadAbsoluteValue { .. } | IncrementProfileCounter { .. }
            | GuardMethodEpoch { .. } | ReactiveNative { .. } => {},
            Copy { value } | Reinterpret { value } | CommitFrameSlot { value, .. } | GuardTruthy { value, .. }
            | GuardFalsey { value, .. } | GuardNotNull { value, .. } | GuardF64 { value, .. }
            | GuardInt32 { value, .. } | GuardUInt32 { value, .. } | GuardType { value, .. } | GuardClass { value, .. } | IntUnary { value, .. }
            | F64Unary { value, .. } | F64Math { value, .. } | IsNull { value } | BoxInt32 { value } | BoxUInt32 { value } | BoxF64 { value }
            | Int32ToF64 { value } | UInt32ToF64 { value } | F64ToInt32 { value, .. } | F64ToUInt32 { value, .. } | Int32ToUInt32 { value, .. } | F64ToUInt32Wrap { value, .. } | TaggedToHeapHandle { value, .. } | GuardHeapObject { value, .. } | GuardNoContract { value, .. }
            | ReadBarrier { value }
            | StoreAbsoluteValue { value, .. }
            | HeapLoadField { object: value, .. }
            | ReactiveTrackField { object: value, .. }
            | ReactiveComputedProbe { receiver: value, .. }
            | ReactiveComputedTrack { receiver: value, .. }
            | HeapLoadCell { cell: value, .. }
            | GuardClosure { value, .. }
            | ClosureCapture { closure: value, .. }
            | HeapListLen { list: value, .. }
            | HeapMapLen { map: value, .. }
            | HeapStringLen { string: value, .. }
            | HeapAwaitFulfilled { promise: value, .. } => f(value),
            GuardBounds { index, length, .. } => { f(index); f(length); },
            GuardSwitch { tag, .. } => f(tag),
            GuardEq { lhs, rhs, .. } | IntBinary { lhs, rhs, .. } | IntBinaryChecked { lhs, rhs, .. }
            | F64Binary { lhs, rhs, .. } | IntCompare { lhs, rhs, .. } | F64Compare { lhs, rhs, .. }
            | RefEq { lhs, rhs }
            | IsInstanceObserved { value: lhs, class: rhs, .. }
            | HeapStoreField { object: lhs, value: rhs, .. }
            | HeapStoreCell { cell: lhs, value: rhs, .. }
            | HeapWriteBarrier { object: lhs, value: rhs, .. }
            | ReactiveFieldWritten { object: lhs, old: rhs, .. }
            | HeapListPush { list: lhs, value: rhs, .. }
            | HeapListGet { list: lhs, index: rhs, .. }
            | HeapMapGetShaped { map: lhs, key: rhs, .. }
            | HeapMapGetPic { map: lhs, key: rhs, .. }
            | HeapStringAsciiCodePointAt { string: lhs, index: rhs, .. }
            | HeapStringCodePointAt { string: lhs, index: rhs, .. }
            | HeapStringCharAt { string: lhs, index: rhs, .. }
            | StringConcat { left: lhs, right: rhs, .. } => { f(lhs); f(rhs); },
            HeapListSet { list, index, value, .. }
            | HeapMapSetShaped { map: list, key: index, value, .. } => { f(list); f(index); f(value); },
            Select { condition, if_true, if_false } => { f(condition); f(if_true); f(if_false); },
        }
    }
    pub fn replace_operand(&mut self, from: TraceValueId, to: TraceValueId) {
        self.visit_operands(|v| if *v == from { *v = to });
    }
    /// Pure, total operations that can execute before any body guard.
    /// Integer division/remainder may trap; loads, guards and barriers observe
    /// runtime state and must remain at their original execution point.
    pub fn is_speculatable(&self) -> bool {
        use TraceInst::*;
        matches!(self,
            Copy { .. } | Reinterpret { .. } | IntUnary { .. }
            | IntBinary { op: IntBinOp::Add | IntBinOp::Sub | IntBinOp::Mul
                | IntBinOp::BitAnd | IntBinOp::BitOr | IntBinOp::BitXor
                | IntBinOp::Shl | IntBinOp::ShrU | IntBinOp::Sar, .. }
            | F64Unary { .. } | F64Math { .. } | F64Binary { .. } | IntCompare { .. }
            | F64Compare { .. } | RefEq { .. } | IsNull { .. } | Select { .. }
            | BoxInt32 { .. } | BoxUInt32 { .. } | BoxF64 { .. }
            | Int32ToF64 { .. } | UInt32ToF64 { .. } | F64ToUInt32Wrap { .. })
    }

    pub fn exit(&self) -> Option<SideExitId> {
        use TraceInst::*;
        match self {
            Runtime { direct_call: Some(call), .. } if call.closure_guard_exit.is_some() => call.closure_guard_exit,
            GuardMethodEpoch { exit, .. } | GuardTruthy { exit, .. } | GuardFalsey { exit, .. } | GuardNotNull { exit, .. }
            | GuardF64 { exit, .. } | GuardInt32 { exit, .. } | GuardUInt32 { exit, .. } | GuardType { exit, .. } | GuardClass { exit, .. }
            | GuardBounds { exit, .. } | GuardSwitch { exit, .. } | GuardEq { exit, .. }
            | IntBinaryChecked { exit, .. } | F64ToInt32 { exit, .. } | F64ToUInt32 { exit, .. } | Int32ToUInt32 { exit, .. } | TaggedToHeapHandle { exit, .. } | GuardHeapObject { exit, .. } | GuardNoContract { exit, .. }
            | HeapLoadField { exit, .. } | HeapStoreField { exit, .. }
            | HeapLoadCell { exit, .. } | HeapStoreCell { exit, .. }
            | GuardClosure { exit, .. } | ClosureCapture { exit, .. }
            | HeapWriteBarrier { exit, .. }
            | ReactiveComputedProbe { exit, .. } | ReactiveComputedTrack { exit, .. } | ReactiveNative { exit, .. }
            | HeapListLen { exit, .. } | HeapListGet { exit, .. } | HeapListSet { exit, .. }
            | HeapListPush { exit, .. }
            | HeapMapLen { exit, .. } | HeapMapGetShaped { exit, .. } | HeapMapGetPic { exit, .. }
            | HeapMapSetShaped { exit, .. } | HeapStringLen { exit, .. }
            | HeapStringAsciiCodePointAt { exit, .. }
            | HeapStringCodePointAt { exit, .. } | HeapStringCharAt { exit, .. }
            | StringConcat { exit, .. }
            | HeapAwaitFulfilled { exit, .. } | IsInstanceObserved { exit, .. }
            | NewObject { exit, .. } => Some(*exit),
            _ => None,
        }
    }

    /// Pure checks permitted at entry with a fresh anchor snapshot. Heap class
    /// identity is stable in a native trace without runtime/GC synchronization.
    pub fn is_entry_guard(&self) -> bool {
        matches!(self, Self::GuardMethodEpoch { .. } | Self::GuardTruthy { .. } | Self::GuardFalsey { .. }
            | Self::GuardNotNull { .. } | Self::GuardType { .. } | Self::GuardClass { .. }
            | Self::GuardBounds { .. } | Self::GuardEq { .. } | Self::GuardSwitch { .. }
            | Self::GuardF64 { .. } | Self::GuardInt32 { .. } | Self::GuardUInt32 { .. }
            | Self::GuardHeapObject { .. } | Self::IsInstanceObserved { .. }
            | Self::GuardClosure { .. }
            // A pure range/exactness check of an f64 (no memory, no effect).
            | Self::F64ToInt32 { .. } | Self::F64ToUInt32 { .. } | Self::Int32ToUInt32 { .. }
            // Pure integer arithmetic whose only failure mode is its exit.
            | Self::IntBinaryChecked { .. })
    }

    pub fn is_heap_read(&self) -> bool {
        matches!(self, Self::HeapLoadField { .. } | Self::HeapLoadCell { .. } | Self::ClosureCapture { .. }
            | Self::HeapListLen { .. } | Self::HeapListGet { .. }
            | Self::HeapMapLen { .. } | Self::HeapMapGetShaped { .. } | Self::HeapMapGetPic { .. }
            | Self::HeapStringLen { .. } | Self::HeapStringAsciiCodePointAt { .. }
            | Self::HeapStringCodePointAt { .. } | Self::HeapStringCharAt { .. })
    }

    pub fn set_exit(&mut self, new: SideExitId) {
        use TraceInst::*;
        match self {
            Runtime { direct_call: Some(call), .. } if call.closure_guard_exit.is_some() => {
                call.closure_guard_exit = Some(new);
            }
            GuardMethodEpoch { exit, .. } | GuardTruthy { exit, .. } | GuardFalsey { exit, .. } | GuardNotNull { exit, .. }
            | GuardF64 { exit, .. } | GuardInt32 { exit, .. } | GuardUInt32 { exit, .. }
            | GuardType { exit, .. } | GuardClass { exit, .. } | GuardBounds { exit, .. }
            | GuardEq { exit, .. } | GuardSwitch { exit, .. }
            | GuardHeapObject { exit, .. } | GuardNoContract { exit, .. } | IsInstanceObserved { exit, .. }
            | HeapLoadField { exit, .. } | HeapLoadCell { exit, .. }
            | GuardClosure { exit, .. } | ClosureCapture { exit, .. }
            | HeapListLen { exit, .. } | HeapListGet { exit, .. }
            | HeapMapLen { exit, .. } | HeapMapGetShaped { exit, .. } | HeapMapGetPic { exit, .. }
            | HeapStringLen { exit, .. } | HeapStringAsciiCodePointAt { exit, .. }
            | HeapStringCodePointAt { exit, .. } | HeapStringCharAt { exit, .. } | F64ToInt32 { exit, .. }
            | F64ToUInt32 { exit, .. } | Int32ToUInt32 { exit, .. }
            | IntBinaryChecked { exit, .. } | NewObject { exit, .. } => *exit = new,
            _ => panic!("instruction does not support entry exit replacement"),
        }
    }
}
#[derive(Clone, Debug)]
pub struct TraceNode { pub id: usize, pub kind: TraceInst, pub results: smallvec::SmallVec<[TraceValueId; 1]>, pub source: TraceLocation }
#[derive(Clone, Copy, Debug)]
pub enum ExitReason { GuardTruthy, GuardFalsey, GuardValue, GuardNotNull, GuardInteger, GuardUnsignedInteger, GuardNumber, GuardBounds }
#[derive(Clone, Copy, Debug)]
pub enum ExitTarget { Interpreter(TraceLocation), Trace(TraceId), Return }
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SnapshotValue {
    Constant(TraceConstant),
    Value(TraceValueId),
    /// Index into the exit's `virtuals`: an object materialized on exit.
    Virtual(u32),
}
#[derive(Clone, Debug)]
pub struct SnapshotWrite {
    pub slot: FrameSlot,
    pub kind: RegisterKind,
    /// Representation expected by the architectural register at the resume PC.
    ///
    /// The optimized trace value may use a different representation. For example,
    /// a Napalm-visible Num can stay as raw F64 around a native loop while the
    /// interpreter expects a tagged Value when a guard exits. Native exit code
    /// materializes `value` into `target_rep` only on that cold path.
    pub target_rep: TraceRep,
    pub value: SnapshotValue,
}
#[derive(Clone, Debug)]
pub enum FrameDisposition { Existing { depth_from_top: u32 } }
#[derive(Clone, Debug)]
pub struct FrameSnapshot { pub disposition: FrameDisposition, pub writes: Vec<SnapshotWrite> }
/// A VM value slot an exit writes (`StoreAbsoluteValue` semantics, as a
/// tagged word): the state of a module variable the loop keeps in a phi
/// (`AbsoluteSlotPromotion`). A sunk object (`SnapshotValue::Virtual`) is
/// materialized first, like a frame write's.
#[derive(Clone, Debug)]
pub struct AbsoluteWrite {
    pub address: u64,
    pub value: SnapshotValue,
}

#[derive(Clone, Debug)]
pub struct SideExit {
    pub id: SideExitId,
    pub target: ExitTarget,
    pub frames: Vec<FrameSnapshot>,
    pub linked_trace: Option<TraceId>,
    /// Sunk allocations referenced (through `SnapshotValue::Virtual`) by this
    /// exit's writes. Empty for almost every exit.
    pub virtuals: Vec<TraceVirtualObject>,
    /// Absolute VM slots written on exit (promoted module variables).
    pub absolute_writes: Vec<AbsoluteWrite>,
}

impl SideExit {
    /// Every SSA value the exit reads: frame writes, absolute writes and
    /// virtual-object fields.
    pub fn for_each_value(&self, mut f: impl FnMut(TraceValueId)) {
        for frame in &self.frames {
            for write in &frame.writes {
                if let SnapshotValue::Value(value) = write.value { f(value); }
            }
        }
        for write in &self.absolute_writes {
            if let SnapshotValue::Value(value) = write.value { f(value); }
        }
        for object in &self.virtuals {
            for field in object.values() {
                if let SnapshotValue::Value(value) = *field { f(value); }
            }
        }
    }

    pub fn for_each_value_mut(&mut self, mut f: impl FnMut(&mut TraceValueId)) {
        for frame in &mut self.frames {
            for write in &mut frame.writes {
                if let SnapshotValue::Value(value) = &mut write.value { f(value); }
            }
        }
        for write in &mut self.absolute_writes {
            if let SnapshotValue::Value(value) = &mut write.value { f(value); }
        }
        for object in &mut self.virtuals {
            for field in object.values_mut() {
                if let SnapshotValue::Value(value) = field { f(value); }
            }
        }
    }

    /// The exit changes no architectural state: resuming through it leaves
    /// registers and VM slots exactly as they were.
    pub fn writes_nothing(&self) -> bool {
        self.frames.iter().all(|frame| frame.writes.is_empty()) && self.absolute_writes.is_empty()
    }
}
#[derive(Clone, Debug)]
pub struct LoopPhi {
    pub value: TraceValueId,
    pub initial: TraceValueId,
    pub backedge: Option<TraceValueId>,
    pub rep: TraceRep,
    /// Side exit used by a representation-promoted phi to guard/unbox its tagged
    /// entry value once, before entering the native loop. `None` means the entry
    /// value already has `rep`.
    pub entry_exit: Option<SideExitId>,
}
#[derive(Clone, Copy, Debug)]
pub enum TraceKind { Loop, Side, Entry }
#[derive(Clone, Debug)]
pub struct TraceAnchor { pub kind: TraceKind, pub location: TraceLocation }
#[derive(Clone, Debug)]
pub enum TraceTerminator { LoopBack, Exit(SideExitId), RuntimeReturn, Return, Link, Unreachable }
impl TraceTerminator { pub fn replace_operand(&mut self, _: TraceValueId, _: TraceValueId) {} }
#[derive(Clone, Debug, Default)]
pub struct TraceStats {
    pub recorded_bytecodes: usize,
    pub promoted_f64_loop_phis: usize,
    pub promoted_i32_loop_phis: usize,
    pub promoted_u32_loop_phis: usize,
    pub eliminated_guards: usize,
    pub eliminated_boxes: usize,
    pub eliminated_copies: usize,
    pub pruned_snapshot_writes: usize,
    pub gvn_eliminated: usize,
    pub licm_hoisted: usize,
    pub pre_eliminated: usize,
    pub sccp_folded: usize,
    pub simplified_inductions: usize,
    pub strength_reduced: usize,
    pub eliminated_bounds_checks: usize,
    pub eliminated_overflow_checks: usize,
    pub hoisted_guards: usize,
    pub unswitched_guards: usize,
    pub forwarded_loads: usize,
    pub eliminated_stores: usize,
    pub loop_loads_reused: usize,
    pub inlined_calls: usize,
    pub devirtualized_calls: usize,
    /// Trace allocations removed by allocation sinking (`AllocationSinking`).
    pub sunk_allocations: usize,
    /// Module variables a loop keeps in a phi (`AbsoluteSlotPromotion`).
    pub promoted_absolute_slots: usize,
    /// InvokeSpread sites specialized to an observed argument-list arity and
    /// successfully inlined as ordinary bytecode calls.
    pub spread_inlined_calls: usize,
    /// InvokeSpread sites whose observed arity/dispatch were specialized into a
    /// direct known-bytecode call because the callee could not be bounded-inline.
    pub spread_direct_calls: usize,
    /// Ordinary Invoke sites whose guarded receiver-class set resolves to one
    /// synchronous bytecode target and therefore bypasses dynamic dispatch even
    /// when the callee is too large or complex for bounded inlining.
    pub invoke_direct_calls: usize,
    /// InvokeSuper sites whose lexical super lookup is resolved while recording
    /// and replaced by a guarded direct bytecode call.
    pub invoke_super_direct_calls: usize,
    /// CallClosure sites specialized to one immutable closure function identity.
    /// Captures stay attached to the dynamic closure object and are installed by
    /// the normal bytecode frame builder. This also counts ordinary Invoke("call")
    /// sites devirtualized to the same closure direct-call machinery.
    pub closure_direct_calls: usize,
    /// Ordinary Invoke sites whose receiver was proven to be a Closure and whose
    /// resolved method target was the standard Fn.call builtin. These are rewritten
    /// inside the trace to guarded closure DirectBytecodeCall without changing
    /// frontend or bytecode semantics.
    pub invoke_closure_direct_calls: usize,
    /// Closure direct-call sites whose stable capture-array pointer is staged in
    /// the native call scratch, avoiding HeapObject reopening and a second copy.
    pub closure_capture_staged_calls: usize,
    pub peephole_simplified: usize,
    pub redundant_guards: usize,
    /// Reserved for the aggressive native backend passes. These counters make it
    /// possible to promote profitable backend discoveries into Trace IR passes
    /// later without changing the public stats shape again.
    pub coalesced_side_exit_stubs: usize,
    pub reused_bounds_proofs: usize,
    pub reused_constant_index_proofs: usize,
}
#[derive(Clone, Debug)]
pub struct Trace {
    pub id: TraceId, pub anchor: TraceAnchor, pub values: Vec<TraceValue>, pub nodes: Vec<TraceNode>,
    /// Stable node IDs executed once, in this order, before initializing loop phis.
    /// All other nodes execute in arena order in the trace body.
    pub preheader: Vec<usize>,
    pub exits: Vec<SideExit>, pub loop_phis: Vec<LoopPhi>,
    /// Synthetic side exit used by the native-loop execution budget. It resumes
    /// at the trace anchor with the end-of-iteration architectural state.
    pub native_budget_exit: Option<SideExitId>,
    pub terminator: TraceTerminator, pub stats: TraceStats,
    /// `IntBinary` nodes proven never to overflow i32 on any execution reaching
    /// them (induction steps bounded by a dominating guard, range-proven
    /// arithmetic). Backends may emit no-signed-wrap arithmetic for them; see
    /// `proven_no_signed_wrap`.
    pub no_signed_wrap: Vec<NoSignedWrap>,
}

/// One no-signed-wrap proof, pinned to the exact operation it was made for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NoSignedWrap {
    pub node: usize,
    pub op: IntBinOp,
    pub lhs: TraceValueId,
    pub rhs: TraceValueId,
}

impl Trace {
    /// Whether `node` is still exactly the body `IntBinary` a no-signed-wrap
    /// proof was made for. Proofs depend on the guards dominating the node, so
    /// a rewritten or preheader-hoisted node never inherits one.
    pub fn proven_no_signed_wrap(&self, node: &TraceNode) -> bool {
        let TraceInst::IntBinary { op, lhs, rhs } = node.kind else { return false };
        if self.preheader.contains(&node.id) {
            return false;
        }
        let (lhs, rhs) = (self.canonical_value(lhs), self.canonical_value(rhs));
        self.no_signed_wrap.iter().any(|proof| {
            proof.node == node.id
                && proof.op == op
                && self.canonical_value(proof.lhs) == lhs
                && self.canonical_value(proof.rhs) == rhs
        })
    }
    pub fn value(&self, v: TraceValueId) -> Option<&TraceValue> { self.values.get(v.0 as usize) }
    pub fn value_mut(&mut self, v: TraceValueId) -> Option<&mut TraceValue> { self.values.get_mut(v.0 as usize) }
    pub fn canonical_value(&self, mut v: TraceValueId) -> TraceValueId {
        for _ in 0..self.values.len() {
            match self.value(v).map(|v| &v.origin) {
                Some(TraceValueOrigin::Alias(next)) => v = *next,
                _ => break,
            }
        }
        v
    }
}

#[derive(Clone)]
pub struct TraceBuilder {
    trace: Trace, source: TraceLocation, slots: SmallMap<FrameSlot, TraceValueId>,
    /// Recorder-only semantic proofs. They intentionally stay out of TraceValue
    /// so optimizer submodules do not need to know about source-level typing.
    proven_types: HashMap<TraceValueId, Type>,
    /// Static (WIR) types of registers at the trace anchor. Napalm types are
    /// enforced contracts, so they are facts about every trace-entry value.
    entry_types: SmallMap<FrameSlot, Type>,
    /// Static types of registers at the resume PC of the latest runtime
    /// boundary. Cleared by every boundary and reinstalled by the recorder once
    /// it knows where the boundary resumes (`set_boundary_types`).
    boundary_types: SmallMap<FrameSlot, Type>,
    /// Registers reloaded after a boundary whose resume types are not yet known.
    pending_reloads: Vec<(FrameSlot, TraceValueId)>,
    boundary_open: bool,
    /// Ordered dirty slots for deterministic snapshots plus O(1) membership for
    /// the recorder's very hot write/reload paths.
    dirty: Vec<FrameSlot>, dirty_set: SmallSet<FrameSlot>, memory_epoch: bool,
}
impl TraceBuilder {
    pub fn new(id: TraceId, anchor: TraceAnchor) -> Self {
        Self { source: anchor.location, trace: Trace { id, anchor, values: vec![], nodes: vec![], preheader: vec![], exits: vec![],
            loop_phis: vec![], native_budget_exit: None, terminator: TraceTerminator::Unreachable, stats: TraceStats::default(),
            no_signed_wrap: Vec::new() },
            slots: SmallMap::default(), proven_types: HashMap::default(), entry_types: SmallMap::default(),
            boundary_types: SmallMap::default(), pending_reloads: Vec::new(), boundary_open: false,
            dirty: vec![], dirty_set: SmallSet::default(), memory_epoch: false }
    }

    /// Install the statically guaranteed register types at the trace anchor.
    /// Must be called before any slot is read.
    pub fn set_entry_types(&mut self, types: impl IntoIterator<Item = (FrameSlot, Type)>) {
        self.entry_types = types.into_iter().collect();
    }

    /// Static type of a slot's trace-entry value, if the anchor proves one.
    pub fn entry_type(&self, slot: FrameSlot) -> Option<&Type> {
        self.entry_types.get(&slot)
    }

    /// Install the statically guaranteed register types at the PC where the
    /// most recent runtime boundary resumes. Values reloaded since that boundary
    /// receive their facts now; later reloads in the same epoch use them too.
    /// A no-op unless a boundary happened since the previous installation, so a
    /// stale type set can never outlive the epoch it describes.
    pub fn set_boundary_types(&mut self, types: impl IntoIterator<Item = (FrameSlot, Type)>) {
        if !self.boundary_open {
            return;
        }
        self.boundary_open = false;
        self.boundary_types = types.into_iter().collect();
        for (slot, value) in std::mem::take(&mut self.pending_reloads) {
            // Only a reload that still is the slot's current value describes the
            // register at the resume PC.
            if self.slots.get(&slot) != Some(&value) || self.proven_types.contains_key(&value) {
                continue;
            }
            if let Some(ty) = self.boundary_types.get(&slot) {
                self.proven_types.insert(value, ty.clone());
            }
        }
    }

    fn begin_boundary(&mut self) {
        self.boundary_types.clear();
        self.pending_reloads.clear();
        self.boundary_open = true;
    }

    fn type_reloaded_slot(&mut self, slot: FrameSlot, value: TraceValueId) {
        if self.boundary_open {
            self.pending_reloads.push((slot, value));
        } else if let Some(ty) = self.boundary_types.get(&slot) {
            self.proven_types.entry(value).or_insert_with(|| ty.clone());
        }
    }

    fn entry_value(&mut self, slot: FrameSlot, ty: TraceType, rep: TraceRep) -> TraceValueId {
        let value = self.value(ty, rep, TraceValueOrigin::EntrySlot { frame: TraceFrameId(0), slot });
        if let Some(ty) = self.entry_types.get(&slot) {
            self.proven_types.entry(value).or_insert_with(|| ty.clone());
        }
        value
    }
    /// Reserve the arenas used by one bounded recording up front. Tracing is hot
    /// enough that repeated Vec/HashMap growth is measurable, while the reservation
    /// is temporary and released with the builder after compilation.
    pub fn reserve_for_recording(&mut self, max_steps: usize) {
        let steps = max_steps.max(16);
        self.trace.nodes.reserve(steps);
        self.trace.values.reserve(steps.saturating_mul(2));
        self.trace.exits.reserve((steps / 8).max(8));
        self.trace.preheader.reserve((steps / 16).max(8));
        self.proven_types.reserve(64);
        self.dirty.reserve(64);
    }
    pub fn trace(&self) -> &Trace { &self.trace }
    pub fn trace_mut(&mut self) -> &mut Trace { &mut self.trace }
    pub fn set_source(&mut self, source: TraceLocation) { self.source = source; }
    pub fn slot_value(&self, slot: FrameSlot) -> Option<TraceValueId> { self.slots.get(&slot).copied() }
    fn value(&mut self, ty: TraceType, rep: TraceRep, origin: TraceValueOrigin) -> TraceValueId {
        let id = TraceValueId(self.trace.values.len() as u32);
        self.trace.values.push(TraceValue { id, ty, rep, origin });
        let proven = match ty {
            TraceType::Null => Some(Type::Null),
            TraceType::Bool => Some(Type::Bool),
            TraceType::Num => Some(Type::Num),
            _ => None,
        };
        if let Some(proven) = proven {
            self.proven_types.insert(id, proven);
        }
        id
    }
    pub fn set_proven_type(&mut self, value: TraceValueId, ty: Type) {
        let value = self.trace.canonical_value(value);
        self.proven_types.insert(value, ty);
    }

    pub fn proven_type(&self, value: TraceValueId) -> Option<&Type> {
        let value = self.trace.canonical_value(value);
        self.proven_types.get(&value)
    }

    pub fn constant(&mut self, c: TraceConstant) -> TraceValueId {
        let (ty, rep) = c.layout(); self.value(ty, rep, TraceValueOrigin::Constant(c))
    }
    pub fn read_slot(&mut self, slot: FrameSlot, ty: TraceType, rep: TraceRep) -> TraceValueId {
        if let Some(v) = self.slot_value(slot) { return v; }
        let v = if self.memory_epoch {
            self.emit1(TraceInst::LoadFrameSlot { slot }, ty, rep)
        } else {
            self.entry_value(slot, ty, rep)
        };
        self.slots.insert(slot, v);
        if self.memory_epoch {
            self.type_reloaded_slot(slot, v);
        }
        v
    }
    pub fn write_slot(&mut self, slot: FrameSlot, v: TraceValueId) {
        self.slots.insert(slot, v);
        if self.dirty_set.insert(slot) { self.dirty.push(slot); }
    }
    pub fn emit0(&mut self, kind: TraceInst) {
        let id = self.trace.nodes.len();
        self.trace.nodes.push(TraceNode { id, kind, results: smallvec::smallvec![], source: self.source });
    }
    pub fn emit1(&mut self, kind: TraceInst, ty: TraceType, rep: TraceRep) -> TraceValueId {
        let node = self.trace.nodes.len();
        let v = self.value(ty, rep, TraceValueOrigin::InstResult { node });
        self.trace.nodes.push(TraceNode { id: node, kind, results: smallvec::smallvec![v], source: self.source }); v
    }
    pub fn add_side_exit(&mut self, _reason: ExitReason, pc: BytecodePc) -> SideExitId {
        let writes = self.dirty.iter().map(|slot| {
            let value = self.slots[slot];
            let rep = self.trace.value(value).unwrap().rep;
            let kind = match rep {
                TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => RegisterKind::Int32,
                TraceRep::F64 => RegisterKind::F64,
                _ => RegisterKind::Value,
            };
            SnapshotWrite { slot: *slot, kind, target_rep: rep, value: SnapshotValue::Value(value) }
        }).collect();
        let id = SideExitId(self.trace.exits.len() as u32);
        self.trace.exits.push(SideExit { id, target: ExitTarget::Interpreter(TraceLocation::new(self.source.function, pc)),
            frames: vec![FrameSnapshot { disposition: FrameDisposition::Existing { depth_from_top: 0 }, writes }], linked_trace: None,
            virtuals: Vec::new(), absolute_writes: Vec::new() }); id
    }
    /// Install a watchdog exit at the logical loop header. The snapshot is taken
    /// after recording the iteration, so it contains exactly the values that a
    /// normal interpreter backedge would expose at the next header execution.
    pub fn add_native_budget_exit(&mut self, pc: BytecodePc) -> SideExitId {
        let writes = self.dirty.iter().map(|slot| {
            let value = self.slots[slot];
            let rep = self.trace.value(value).unwrap().rep;
            let kind = match rep {
                TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => RegisterKind::Int32,
                TraceRep::F64 => RegisterKind::F64,
                _ => RegisterKind::Value,
            };
            SnapshotWrite {
                slot: *slot,
                kind,
                target_rep: rep,
                value: SnapshotValue::Value(value),
            }
        }).collect();

        let id = SideExitId(self.trace.exits.len() as u32);
        self.trace.exits.push(SideExit {
            id,
            target: ExitTarget::Interpreter(TraceLocation::new(self.source.function, pc)),
            frames: vec![FrameSnapshot {
                disposition: FrameDisposition::Existing { depth_from_top: 0 },
                writes,
            }],
            linked_trace: None,
            virtuals: Vec::new(), absolute_writes: Vec::new(),
        });
        self.trace.native_budget_exit = Some(id);
        id
    }
    pub fn add_loop_phi(&mut self, slot: FrameSlot, initial: TraceValueId, ty: TraceType, rep: TraceRep) -> TraceValueId {
        let value = self.value(ty, rep, TraceValueOrigin::LoopPhi { slot });
        self.trace.loop_phis.push(LoopPhi { value, initial, backedge: None, rep, entry_exit: None }); value
    }
    pub fn set_loop_backedge(&mut self, value: TraceValueId, backedge: TraceValueId) -> Result<(), String> {
        let phi = self.trace.loop_phis.iter_mut().find(|p| p.value == value).ok_or("unknown phi")?;
        phi.backedge = Some(backedge); Ok(())
    }
    pub fn commit(&mut self) {
        self.dirty_set.clear();
        for slot in std::mem::take(&mut self.dirty) {
            self.emit0(TraceInst::CommitFrameSlot { slot, value: self.slots[&slot] });
        }
    }

    /// Synchronize all currently dirty architectural registers without forgetting
    /// their SSA values. This is the boundary used by non-GC, non-frame-changing
    /// runtime leaf operations: an exceptional runtime return sees a coherent VM
    /// frame, while the successful native path can keep unaffected values live in
    /// native registers.
    pub fn commit_preserving_ssa(&mut self) {
        // Avoid cloning the dirty-slot vector at every leaf/runtime boundary.
        // FrameSlot is Copy, so take each slot by index before mutating the node arena.
        for index in 0..self.dirty.len() {
            let slot = self.dirty[index];
            let value = self.slots[&slot];
            self.emit0(TraceInst::CommitFrameSlot { slot, value });
        }
    }

    /// Emit a synchronized runtime call that is guaranteed by the recorder to be
    /// non-GC and non-frame-changing. Unlike `runtime`, this deliberately keeps
    /// the slot cache and loop-carried SSA state alive across the call.
    pub fn runtime_leaf(&mut self, location: TraceLocation, next: BytecodePc) {
        self.commit_preserving_ssa();
        self.emit0(TraceInst::Runtime { location, next, terminal: false, direct_call: None });
        self.begin_boundary();
    }

    /// Emit a synchronized same-frame runtime step which may allocate or collect,
    /// while preserving SSA values for architectural registers that the opcode does
    /// not modify. Heap/memory facts are still killed by the Runtime node itself.
    ///
    /// This is safe for opcodes such as collection spread/rest and allocation
    /// helpers whose bytecode contract guarantees that they return to the same
    /// frame. Registers first observed after this point are loaded from the
    /// refreshed activation instead of being treated as trace-entry values.
    pub fn runtime_gc_leaf(&mut self, location: TraceLocation, next: BytecodePc) {
        self.commit_preserving_ssa();
        self.emit0(TraceInst::Runtime { location, next, terminal: false, direct_call: None });
        self.memory_epoch = true;
        self.begin_boundary();
    }

    /// Reload a register written by `runtime_leaf` or `runtime_gc_leaf`.
    /// Runtime-owned results are architectural writes, so keep them in the logical
    /// dirty set for loop-phi construction and side-exit reconstruction even though
    /// memory is already synchronized at this point.
    pub fn reload_slot_after_runtime(
        &mut self,
        slot: FrameSlot,
        ty: TraceType,
        rep: TraceRep,
    ) -> TraceValueId {
        let value = self.emit1(TraceInst::LoadFrameSlot { slot }, ty, rep);
        self.slots.insert(slot, value);
        if self.dirty_set.insert(slot) {
            self.dirty.push(slot);
        }
        self.type_reloaded_slot(slot, value);
        value
    }

    /// Synchronized direct bytecode call used after Invoke/InvokeSuper/InvokeSpread has proven
    /// a concrete bytecode target. Unlike a generic RuntimeCall, caller register
    /// SSA survives because a synchronous callee cannot reassign caller locals.
    /// Heap/memory facts still die at the boundary, and the destination/return
    /// banks are reloaded from the refreshed activation after the call returns.
    pub fn runtime_direct_call(
        &mut self,
        location: TraceLocation,
        next: BytecodePc,
        function_index: u32,
        destination: Reg,
        receiver: TraceValueId,
        args: Vec<TraceValueId>,
    ) -> TraceValueId {
        self.commit_preserving_ssa();
        self.emit0(TraceInst::Runtime {
            location,
            next,
            terminal: false,
            direct_call: Some(TraceDirectCall {
                function_index,
                destination,
                receiver,
                args,
                closure_capture_count: 0,
                closure_guard_exit: None,
            }),
        });
        self.memory_epoch = true;
        self.begin_boundary();

        // The call writes the destination and the return bank. They are already
        // synchronized by the runtime helper, so discard any pre-call SSA view
        // before loading the actual result. Other caller locals remain valid SSA.
        let destination_slot = FrameSlot::General(destination);
        let return0 = FrameSlot::Return(ReturnReg(0));
        let return1 = FrameSlot::Return(ReturnReg(1));
        self.slots.remove(&destination_slot);
        self.slots.remove(&return0);
        self.slots.remove(&return1);
        self.dirty_set.remove(&destination_slot);
        self.dirty_set.remove(&return0);
        self.dirty_set.remove(&return1);
        self.dirty.retain(|dirty| {
            *dirty != destination_slot && *dirty != return0 && *dirty != return1
        });

        self.reload_slot_after_runtime(
            FrameSlot::General(destination),
            TraceType::Any,
            TraceRep::Tagged,
        )
    }

    /// Direct closure-call specialization. Distinct closure instances of the same
    /// bytecode function share the trace; generated code guards the sidecar's
    /// immutable prepared-function index before entering the common direct-call
    /// runtime boundary.
    pub fn runtime_direct_closure_call(
        &mut self,
        location: TraceLocation,
        next: BytecodePc,
        function_index: u32,
        destination: Reg,
        closure: TraceValueId,
        args: Vec<TraceValueId>,
        capture_count: u16,
        guard_exit: SideExitId,
    ) -> TraceValueId {
        self.commit_preserving_ssa();
        self.emit0(TraceInst::Runtime {
            location,
            next,
            terminal: false,
            direct_call: Some(TraceDirectCall {
                function_index,
                destination,
                receiver: closure,
                args,
                closure_capture_count: capture_count,
                closure_guard_exit: Some(guard_exit),
            }),
        });
        self.memory_epoch = true;
        self.begin_boundary();

        let destination_slot = FrameSlot::General(destination);
        let return0 = FrameSlot::Return(ReturnReg(0));
        let return1 = FrameSlot::Return(ReturnReg(1));
        self.slots.remove(&destination_slot);
        self.slots.remove(&return0);
        self.slots.remove(&return1);
        self.dirty_set.remove(&destination_slot);
        self.dirty_set.remove(&return0);
        self.dirty_set.remove(&return1);
        self.dirty.retain(|dirty| {
            *dirty != destination_slot && *dirty != return0 && *dirty != return1
        });

        self.reload_slot_after_runtime(
            FrameSlot::General(destination),
            TraceType::Any,
            TraceRep::Tagged,
        )
    }

    pub fn runtime(&mut self, location: TraceLocation, next: BytecodePc, terminal: bool) {
        self.commit();
        self.emit0(TraceInst::Runtime { location, next, terminal, direct_call: None });
        self.slots.clear();
        self.memory_epoch = true;
        self.begin_boundary();
    }


    /// Full synchronized call boundary which resumes the native trace only after
    /// a synchronous call has returned to the same caller frame. Like `runtime`,
    /// this invalidates all cached architectural and heap state.
    pub fn runtime_call(&mut self, location: TraceLocation, next: BytecodePc) {
        self.commit();
        self.emit0(TraceInst::RuntimeCall { location, next });
        self.slots.clear();
        self.memory_epoch = true;
        self.begin_boundary();
    }
    pub fn has_runtime_calls(&self) -> bool { self.memory_epoch }
    pub fn ensure_loop_entries(&mut self) {
        // Build the set once instead of rescanning the complete value arena for
        // every dirty slot. This matters for long traces with many SSA temporaries.
        let mut entry_slots: HashSet<FrameSlot> = self.trace.values.iter().filter_map(|value| {
            match &value.origin {
                TraceValueOrigin::EntrySlot { slot, .. } => Some(*slot),
                _ => None,
            }
        }).collect();
        for index in 0..self.dirty.len() {
            let slot = self.dirty[index];
            if entry_slots.insert(slot) {
                // A register written without being read still carries its previous
                // iteration value into exits which precede that write.
                self.entry_value(slot, TraceType::Any, TraceRep::Tagged);
            }
        }
    }
    /// Loops containing runtime calls reload entry registers on every iteration.
    /// This also prevents a value collected or changed by a helper from becoming
    /// a native-loop invariant in the JIT backend.
    pub fn prepare_memory_loop(&mut self) {
        self.commit();
        let entry_count = self.trace.values.iter().filter(|value| {
            matches!(&value.origin, TraceValueOrigin::EntrySlot { .. })
        }).count();
        let mut prefix = Vec::with_capacity(entry_count + self.trace.nodes.len());
        for value in &mut self.trace.values {
            let slot = match &value.origin {
                TraceValueOrigin::EntrySlot { slot, .. } => Some(*slot),
                _ => None,
            };
            if let Some(slot) = slot {
                value.origin = TraceValueOrigin::InstResult { node: prefix.len() };
                prefix.push(TraceNode { id: prefix.len(), kind: TraceInst::LoadFrameSlot { slot },
                    results: smallvec::smallvec![value.id], source: self.trace.anchor.location });
            }
        }
        prefix.append(&mut self.trace.nodes);
        for (id, node) in prefix.iter_mut().enumerate() {
            node.id = id;
            for value in &node.results { self.trace.values[value.0 as usize].origin = TraceValueOrigin::InstResult { node: id }; }
        }
        self.trace.nodes = prefix;
    }
    pub fn set_terminator(&mut self, term: TraceTerminator) { self.trace.terminator = term; }
    pub fn finish(self) -> Result<Trace, Vec<String>> { verify_trace(&self.trace)?; Ok(self.trace) }
}

/// Validate producers, use order, snapshots and loop representation boundaries
/// before handing a trace to the unsafe native backend.
pub fn verify_trace(t: &Trace) -> Result<(), Vec<String>> {
    let _scratch = crate::napalm_arena::StageArena::enter("trace-verification");
    let mut errors = vec![];
    let arena = crate::napalm_arena::bump();
    let mut available = arena.alloc_slice_fill_copy(t.values.len(), false);
    for (index, value) in t.values.iter().enumerate() {
        if value.id.0 as usize != index { errors.push("noncanonical value ID".into()); }
        available[index] = matches!(value.origin,
            TraceValueOrigin::EntrySlot { .. } | TraceValueOrigin::Constant(_));
        if let TraceValueOrigin::Alias(_) = value.origin {
            if t.value(t.canonical_value(value.id)).is_none_or(|v| matches!(v.origin, TraceValueOrigin::Alias(_))) {
                errors.push("cyclic or invalid value alias".into());
            }
        }
    }
    for (index, node) in t.nodes.iter().enumerate() {
        if node.id != index { errors.push("noncanonical node ID".into()); }
        match &node.kind {
            TraceInst::HeapMapGetPic { entries, expected_key, .. } => {
                if entries.len() < 2 || entries.len() > 4 {
                    errors.push("structural map PIC must contain 2..=4 entries".into());
                }
                if expected_key.len() > 64 {
                    errors.push("structural map PIC key exceeds shaped-key limit".into());
                }
                let mut shapes = HashSet::default();
                if entries.iter().any(|entry| !shapes.insert(entry.shape)) {
                    errors.push("structural map PIC contains duplicate shapes".into());
                }
                if entries.iter().any(|entry| entry.slot > u16::MAX as u32) {
                    errors.push("structural map PIC slot exceeds runtime slot width".into());
                }
            }
            TraceInst::NewObject { kind, fields, .. } => {
                if fields.len() != kind.slots() || kind.slots() > TRACE_OBJECT_MAX_SLOTS {
                    errors.push("NewObject field count does not match its layout".into());
                }
                if fields.iter().any(|field| {
                    t.value(t.canonical_value(*field)).is_some_and(|value| value.rep != TraceRep::Tagged)
                }) {
                    errors.push("NewObject fields must be tagged values".into());
                }
            }
            TraceInst::StringConcat { left, right, .. } => {
                if [left, right].into_iter().any(|operand| {
                    t.value(t.canonical_value(*operand)).is_some_and(|value| value.rep != TraceRep::Tagged)
                }) {
                    errors.push("StringConcat operands must be tagged values".into());
                }
            }
            TraceInst::HeapMapGetShaped { expected_key, slot, .. }
            | TraceInst::HeapMapSetShaped { expected_key, slot, .. } => {
                if expected_key.len() > 64 {
                    errors.push("shaped map key exceeds shaped-key limit".into());
                }
                if *slot > u16::MAX as u32 {
                    errors.push("shaped map slot exceeds runtime slot width".into());
                }
            }
            _ => {}
        }
        if let TraceInst::Runtime {
            next,
            terminal,
            direct_call: Some(call),
            ..
        } = &node.kind
        {
            if *terminal {
                errors.push("direct bytecode call cannot be terminal".into());
            }
            if call.args.len() > MAX_NAPALM_ARITY {
                errors.push("direct bytecode call exceeds argument ABI".into());
            }
            if call.closure_guard_exit.is_some_and(|exit| exit.0 as usize >= t.exits.len()) {
                errors.push("direct closure call references an unknown guard exit".into());
            }
            if call.closure_guard_exit.is_none() && call.closure_capture_count != 0 {
                errors.push("non-closure direct call carries capture metadata".into());
            }
            if t.value(t.canonical_value(call.receiver))
                .is_some_and(|value| value.rep != TraceRep::Tagged)
                || call.args.iter().any(|arg| {
                    t.value(t.canonical_value(*arg))
                        .is_some_and(|value| value.rep != TraceRep::Tagged)
                })
            {
                errors.push("direct bytecode call requires tagged receiver/arguments".into());
            }
            // Runtime mode flags are backend-private and must not be pre-encoded
            // into a direct call continuation by the recorder.
            if next.0 >= (1u32 << 28) {
                errors.push("direct bytecode call continuation uses reserved runtime bits".into());
            }
        }
    }
    let is_available = |v: TraceValueId, available: &[bool]| {
        available.get(t.canonical_value(v).0 as usize).copied().unwrap_or(false)
    };
    let check_exit = |id: SideExitId, available: &[bool], errors: &mut Vec<String>| {
        if let Some(exit) = t.exits.get(id.0 as usize) {
            exit.for_each_value(|v| {
                if !is_available(v, available) { errors.push(format!("exit {id:?} uses unavailable value {v:?}")); }
            });
            let virtual_ok = |value: &SnapshotValue| match *value {
                SnapshotValue::Virtual(index) => (index as usize) < exit.virtuals.len(),
                _ => true,
            };
            let writes_ok = exit.frames.iter().flat_map(|frame| &frame.writes).all(|write| virtual_ok(&write.value))
                && exit.absolute_writes.iter().all(|write| virtual_ok(&write.value));
            let objects_ok = exit.virtuals.iter().all(|object| {
                object.fields.len() == object.kind.slots()
                    && object.kind.slots() <= TRACE_OBJECT_MAX_SLOTS
                    && object.values().all(virtual_ok)
                    && object.initial.is_none_or(|(flag, initial)| {
                        !matches!(flag, SnapshotValue::Virtual(_)) && !matches!(initial, SnapshotValue::Virtual(_))
                    })
            });
            if !writes_ok || !objects_ok {
                errors.push(format!("exit {id:?} has an invalid virtual object"));
            }
        } else { errors.push(format!("unknown exit {id:?}")); }
    };
    // Entry guards and snapshots cannot depend on loop-body values or phis.
    for (index, value) in t.values.iter().enumerate() {
        if let TraceValueOrigin::GuardedEntry { value: source, exit } = value.origin {
            if is_available(source, &available)
                && t.value(t.canonical_value(source)).is_some_and(|v| v.rep == TraceRep::Tagged)
                && matches!(value.rep, TraceRep::F64 | TraceRep::Int32 | TraceRep::UInt32)
            {
                check_exit(exit, &available, &mut errors);
                available[index] = true;
            } else { errors.push("invalid guarded entry value".into()); }
        }
    }
    let check_node = |index: usize, available: &mut [bool], errors: &mut Vec<String>| {
        let node = &t.nodes[index];
        node.kind.clone().visit_operands(|v| {
            if !is_available(*v, available) { errors.push(format!("node {index} uses unavailable value {v:?}")); }
        });
        if let Some(exit) = node.kind.exit() { check_exit(exit, available, errors); }
        for result in &node.results {
            if let Some(v) = t.value(*result) {
                match &v.origin {
                    TraceValueOrigin::InstResult { node: producer } if *producer == index => {
                        // A dead producer must not make an uncomputed value usable.
                        available[result.0 as usize] = !matches!(node.kind, TraceInst::Nop);
                    }
                    TraceValueOrigin::Alias(target) => {
                        if !matches!(node.kind, TraceInst::Nop) {
                            errors.push("aliased result still has a live producer".into());
                        }
                        if !is_available(*target, available) {
                            errors.push(format!(
                                "aliased result targets unavailable value (node {index}, {result:?} -> {:?})",
                                t.canonical_value(*target)
                            ));
                        }
                    }
                    _ => errors.push("result has wrong producer".into()),
                }
            } else { errors.push("unknown result".into()); }
        }
    };
    let preheader = arena.alloc_slice_fill_copy(t.nodes.len(), false);
    for &id in &t.preheader {
        let Some(node) = t.nodes.get(id) else {
            errors.push("unknown preheader node".into());
            continue;
        };
        if std::mem::replace(&mut preheader[id], true) { errors.push("duplicate preheader node".into()); }
        let entry_guard = (node.kind.is_entry_guard() || node.kind.is_heap_read()) && node.kind.exit().is_some_and(|id| {
            t.exits.get(id.0 as usize).is_some_and(|exit|
                matches!(exit.target, ExitTarget::Interpreter(location) if location == t.anchor.location)
                && exit.writes_nothing())
        });
        // A VM slot read never traps (the slot lives as long as the VM); the
        // preheader reads promoted module variables (`AbsoluteSlotPromotion`).
        let slot_read = matches!(node.kind, TraceInst::LoadAbsoluteValue { .. });
        if !node.kind.is_speculatable() && !entry_guard && !slot_read && !matches!(node.kind, TraceInst::Nop) {
            errors.push("preheader operation may have effects or trap".into());
        }
        check_node(id, &mut available, &mut errors);
    }
    // Check all initial values before publishing any loop parameters. This
    // rejects body-only initializers even when the backedge could supply them.
    let mut phi_values = HashSet::default();
    for phi in &t.loop_phis {
        let initial_ok = is_available(phi.initial, &available)
            && t.value(t.canonical_value(phi.initial)).is_some_and(|v| {
                v.rep == phi.rep || (phi.entry_exit.is_some() && v.rep == TraceRep::Tagged
                    && matches!(phi.rep, TraceRep::F64 | TraceRep::Int32 | TraceRep::UInt32))
            });
        let value_ok = t.value(phi.value).is_some_and(|v| v.rep == phi.rep
            && matches!(v.origin, TraceValueOrigin::LoopPhi { .. } | TraceValueOrigin::LoopTemporary));
        if !initial_ok || !value_ok || !phi_values.insert(phi.value) {
            errors.push("invalid loop phi entry".into());
        }
        if let Some(exit) = phi.entry_exit { check_exit(exit, &available, &mut errors); }
    }
    for phi in &t.loop_phis {
        if let Some(slot) = available.get_mut(phi.value.0 as usize) { *slot = true; }
    }
    for (index, _) in t.nodes.iter().enumerate() {
        if !preheader[index] { check_node(index, &mut available, &mut errors); }
    }
    for phi in &t.loop_phis {
        if !phi.backedge.is_some_and(|v| is_available(v, &available)
            && t.value(t.canonical_value(v)).is_some_and(|v| v.rep == phi.rep)) {
            errors.push("invalid loop phi backedge".into());
        }
    }
    if let Some(id) = t.native_budget_exit {
        check_exit(id, &available, &mut errors);
        if !matches!(t.terminator, TraceTerminator::LoopBack) {
            errors.push("native budget exit is only valid for loop-back traces".into());
        }
    }
    match t.terminator {
        TraceTerminator::Exit(id) => check_exit(id, &available, &mut errors),
        TraceTerminator::Unreachable => errors.push("missing terminator".into()),
        _ => {},
    }
    if errors.is_empty() { Ok(()) } else { Err(errors) }
}

// Compatibility for callers using the original optimizer path.
pub use crate::napalm_trace_ir_optimizer::TraceOptimizer;

#[cfg(test)]
mod optimizer_tests {
    use super::*;

    #[test]
    fn promotes_tagged_numeric_loop_phi_to_f64() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(10));
        let mut builder = TraceBuilder::new(
            TraceId(0),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(0));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        let guard_exit = builder.add_side_exit(ExitReason::GuardNumber, anchor.pc);
        let raw = builder.emit1(
            TraceInst::GuardF64 { value: phi, exit: guard_exit },
            TraceType::F64,
            TraceRep::F64,
        );
        let one = builder.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
        let next = builder.emit1(
            TraceInst::F64Binary { op: F64BinOp::Add, lhs: raw, rhs: one },
            TraceType::F64,
            TraceRep::F64,
        );
        let boxed = builder.emit1(
            TraceInst::BoxF64 { value: next },
            TraceType::Num,
            TraceRep::Tagged,
        );
        builder.write_slot(slot, boxed);
        // A loop condition on the induction keeps it observable at an exit;
        // otherwise DCE rightly deletes the whole effect-free loop.
        let loop_exit = builder.add_side_exit(ExitReason::GuardValue, anchor.pc);
        builder.set_loop_backedge(phi, boxed).unwrap();
        let limit = builder.constant(TraceConstant::F64Bits(1.0e9f64.to_bits()));
        let keep_running = builder.emit1(
            TraceInst::F64Compare { op: CmpKind::Lt, lhs: next, rhs: limit },
            TraceType::Bool,
            TraceRep::Bool,
        );
        builder.emit0(TraceInst::GuardTruthy { value: keep_running, exit: loop_exit });
        builder.set_terminator(TraceTerminator::LoopBack);

        let mut trace = builder.finish().unwrap();
        TraceOptimizer::default().optimize(&mut trace).unwrap();

        let phi_desc = &trace.loop_phis[0];
        assert_eq!(phi_desc.rep, TraceRep::F64);
        assert!(phi_desc.entry_exit.is_some());
        assert_eq!(trace.value(phi).unwrap().rep, TraceRep::F64);
        assert_eq!(trace.canonical_value(phi_desc.backedge.unwrap()), next);
        assert!(trace.stats.promoted_f64_loop_phis >= 1);
        assert!(trace.stats.eliminated_guards >= 1);
        assert!(trace.stats.eliminated_boxes >= 1);

        let reconstructed = trace.exits.iter().flat_map(|exit| &exit.frames).flat_map(|frame| &frame.writes)
            .find(|write| write.slot == slot && write.value == SnapshotValue::Value(next));
        assert!(reconstructed.is_some());
        assert_eq!(reconstructed.unwrap().target_rep, TraceRep::Tagged);
    }

    #[test]
    fn promotes_tagged_integer_loop_phi_to_i32() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(20));
        let mut builder = TraceBuilder::new(
            TraceId(1),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(1));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        let guard_exit = builder.add_side_exit(ExitReason::GuardInteger, anchor.pc);
        let raw = builder.emit1(
            TraceInst::GuardInt32 { value: phi, exit: guard_exit },
            TraceType::Int32,
            TraceRep::Int32,
        );
        let one = builder.constant(TraceConstant::Int32(1));
        let next = builder.emit1(
            TraceInst::IntBinary { op: IntBinOp::Add, lhs: raw, rhs: one },
            TraceType::Int32,
            TraceRep::Int32,
        );
        let boxed = builder.emit1(
            TraceInst::BoxInt32 { value: next },
            TraceType::Num,
            TraceRep::Tagged,
        );
        builder.write_slot(slot, boxed);
        // Keep the induction observable (see promotes_tagged_numeric_loop_phi_to_f64).
        let loop_exit = builder.add_side_exit(ExitReason::GuardValue, anchor.pc);
        builder.set_loop_backedge(phi, boxed).unwrap();
        let limit = builder.constant(TraceConstant::Int32(1_000_000));
        let keep_running = builder.emit1(
            TraceInst::IntCompare { op: CmpKind::Lt, lhs: next, rhs: limit },
            TraceType::Bool,
            TraceRep::Bool,
        );
        builder.emit0(TraceInst::GuardTruthy { value: keep_running, exit: loop_exit });
        builder.set_terminator(TraceTerminator::LoopBack);

        let mut trace = builder.finish().unwrap();
        TraceOptimizer::default().optimize(&mut trace).unwrap();

        assert_eq!(trace.loop_phis[0].rep, TraceRep::Int32);
        assert!(trace.loop_phis[0].entry_exit.is_some());
        assert_eq!(trace.canonical_value(trace.loop_phis[0].backedge.unwrap()), next);
        assert!(trace.stats.promoted_i32_loop_phis >= 1);
    }

    #[test]
    fn promotes_tagged_unsigned_loop_phi_to_u32() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(25));
        let mut builder = TraceBuilder::new(
            TraceId(2),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(2));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        let guard_exit = builder.add_side_exit(ExitReason::GuardUnsignedInteger, anchor.pc);
        let raw = builder.emit1(
            TraceInst::GuardUInt32 { value: phi, exit: guard_exit },
            TraceType::UInt32,
            TraceRep::UInt32,
        );
        let one = builder.constant(TraceConstant::Int32(1));
        let next = builder.emit1(
            TraceInst::IntBinary { op: IntBinOp::BitXor, lhs: raw, rhs: one },
            TraceType::UInt32,
            TraceRep::UInt32,
        );
        let boxed = builder.emit1(
            TraceInst::BoxUInt32 { value: next },
            TraceType::Num,
            TraceRep::Tagged,
        );
        builder.write_slot(slot, boxed);
        // Keep the induction observable (see promotes_tagged_numeric_loop_phi_to_f64).
        let loop_exit = builder.add_side_exit(ExitReason::GuardValue, anchor.pc);
        builder.set_loop_backedge(phi, boxed).unwrap();
        let sentinel = builder.constant(TraceConstant::Int32(7));
        let keep_running = builder.emit1(
            TraceInst::IntCompare { op: CmpKind::Ne, lhs: next, rhs: sentinel },
            TraceType::Bool,
            TraceRep::Bool,
        );
        builder.emit0(TraceInst::GuardTruthy { value: keep_running, exit: loop_exit });
        builder.set_terminator(TraceTerminator::LoopBack);

        let mut trace = builder.finish().unwrap();
        TraceOptimizer::default().optimize(&mut trace).unwrap();

        assert_eq!(trace.loop_phis[0].rep, TraceRep::UInt32);
        assert!(trace.loop_phis[0].entry_exit.is_some());
        assert_eq!(trace.canonical_value(trace.loop_phis[0].backedge.unwrap()), next);
        assert!(trace.stats.promoted_u32_loop_phis >= 1);
    }

    #[test]
    fn native_budget_exit_snapshots_end_of_iteration_state() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(30));
        let mut builder = TraceBuilder::new(
            TraceId(2),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(2));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let one = builder.constant(TraceConstant::NumBits(1.0f64.to_bits()));
        builder.write_slot(slot, one);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        builder.set_loop_backedge(phi, one).unwrap();
        let exit = builder.add_native_budget_exit(anchor.pc);
        builder.set_terminator(TraceTerminator::LoopBack);

        let trace = builder.finish().unwrap();
        assert_eq!(trace.native_budget_exit, Some(exit));
        let write = trace.exits[exit.0 as usize].frames[0]
            .writes
            .iter()
            .find(|write| write.slot == slot)
            .expect("watchdog exit must reconstruct the dirty loop slot");
        assert_eq!(write.value, SnapshotValue::Value(one));
        assert_eq!(write.target_rep, TraceRep::Tagged);
    }


    #[test]
    fn numeric_phi_promotion_keeps_watchdog_snapshot_deoptimizable() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(40));
        let mut builder = TraceBuilder::new(
            TraceId(3),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(3));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        let guard_exit = builder.add_side_exit(ExitReason::GuardNumber, anchor.pc);
        let raw = builder.emit1(
            TraceInst::GuardF64 { value: phi, exit: guard_exit },
            TraceType::F64,
            TraceRep::F64,
        );
        let one = builder.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
        let next = builder.emit1(
            TraceInst::F64Binary { op: F64BinOp::Add, lhs: raw, rhs: one },
            TraceType::F64,
            TraceRep::F64,
        );
        let boxed = builder.emit1(
            TraceInst::BoxF64 { value: next },
            TraceType::Num,
            TraceRep::Tagged,
        );
        builder.write_slot(slot, boxed);
        builder.set_loop_backedge(phi, boxed).unwrap();
        let budget_exit = builder.add_native_budget_exit(anchor.pc);
        builder.set_terminator(TraceTerminator::LoopBack);

        let mut trace = builder.finish().unwrap();
        TraceOptimizer::default().optimize(&mut trace).unwrap();

        let write = trace.exits[budget_exit.0 as usize].frames[0]
            .writes
            .iter()
            .find(|write| write.slot == slot)
            .expect("watchdog snapshot must keep the promoted loop value");
        assert_eq!(write.value, SnapshotValue::Value(next));
        assert_eq!(write.target_rep, TraceRep::Tagged);
    }

    #[test]
    fn conservative_optimizer_keeps_tagged_loop_phi() {
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(50));
        let mut builder = TraceBuilder::new(
            TraceId(4),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(4));
        let initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let phi = builder.add_loop_phi(slot, initial, TraceType::Num, TraceRep::Tagged);
        let guard_exit = builder.add_side_exit(ExitReason::GuardNumber, anchor.pc);
        let raw = builder.emit1(
            TraceInst::GuardF64 { value: phi, exit: guard_exit },
            TraceType::F64,
            TraceRep::F64,
        );
        let one = builder.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
        let next = builder.emit1(
            TraceInst::F64Binary { op: F64BinOp::Add, lhs: raw, rhs: one },
            TraceType::F64,
            TraceRep::F64,
        );
        let boxed = builder.emit1(
            TraceInst::BoxF64 { value: next },
            TraceType::Num,
            TraceRep::Tagged,
        );
        builder.write_slot(slot, boxed);
        builder.set_loop_backedge(phi, boxed).unwrap();
        builder.set_terminator(TraceTerminator::LoopBack);

        let mut trace = builder.finish().unwrap();
        TraceOptimizer::default().optimize_conservative(&mut trace).unwrap();

        assert_eq!(trace.loop_phis[0].rep, TraceRep::Tagged);
        assert!(trace.loop_phis[0].entry_exit.is_none());
        assert_eq!(trace.value(phi).unwrap().rep, TraceRep::Tagged);
        assert_eq!(trace.stats.promoted_f64_loop_phis, 0);
    }

    #[test]
    fn runtime_leaf_commits_without_destroying_ssa_state() {
        let location = TraceLocation::new(FuncId(0), BytecodePc(7));
        let mut builder = TraceBuilder::new(
            TraceId(99),
            TraceAnchor { kind: TraceKind::Loop, location },
        );
        let input = FrameSlot::General(Reg(0));
        let output = FrameSlot::General(Reg(1));

        let value = builder.constant(TraceConstant::Int32(41));
        builder.write_slot(input, value);
        builder.runtime_leaf(location, BytecodePc(8));

        assert_eq!(builder.slot_value(input), Some(value));
        assert!(builder.dirty.contains(&input));
        assert!(!builder.has_runtime_calls());
        assert!(builder.trace.nodes.iter().any(|node| matches!(
            node.kind,
            TraceInst::CommitFrameSlot { slot, value: committed }
                if slot == input && committed == value
        )));
        assert!(builder.trace.nodes.iter().any(|node| matches!(
            node.kind,
            TraceInst::Runtime { location: at, next, terminal: false, direct_call: None }
                if at == location && next == BytecodePc(8)
        )));

        let loaded = builder.reload_slot_after_runtime(
            output,
            TraceType::Any,
            TraceRep::Tagged,
        );
        assert_eq!(builder.slot_value(output), Some(loaded));
        assert!(builder.dirty.contains(&output));
        assert!(matches!(
            builder.trace.value(loaded).map(|value| &value.origin),
            Some(TraceValueOrigin::InstResult { .. })
        ));
    }

    #[test]
    fn runtime_direct_call_preserves_unaffected_ssa_and_reloads_destination() {
        let location = TraceLocation::new(FuncId(0), BytecodePc(20));
        let mut builder = TraceBuilder::new(
            TraceId(101),
            TraceAnchor { kind: TraceKind::Loop, location },
        );
        let preserved_slot = FrameSlot::General(Reg(1));
        let destination = Reg(4);
        let preserved = builder.constant(TraceConstant::StableTagged(0x1234));
        let receiver = builder.constant(TraceConstant::StableTagged(0x5678));
        let argument = builder.constant(TraceConstant::StableTagged(0x9abc));
        builder.write_slot(preserved_slot, preserved);

        let result = builder.runtime_direct_call(
            location,
            BytecodePc(23),
            7,
            destination,
            receiver,
            vec![argument],
        );

        assert_eq!(builder.slot_value(preserved_slot), Some(preserved));
        assert_eq!(builder.slot_value(FrameSlot::General(destination)), Some(result));
        assert!(builder.has_runtime_calls());
        assert!(builder.trace.nodes.iter().any(|node| matches!(
            &node.kind,
            TraceInst::Runtime {
                location: at,
                next,
                terminal: false,
                direct_call: Some(call),
            } if *at == location
                && *next == BytecodePc(23)
                && call.function_index == 7
                && call.destination == destination
                && call.receiver == receiver
                && call.args == vec![argument]
                && call.closure_guard_exit.is_none()
        )));
        assert!(matches!(
            builder.trace.value(result).map(|value| &value.origin),
            Some(TraceValueOrigin::InstResult { .. })
        ));
    }

    #[test]
    fn runtime_direct_closure_call_records_function_guard_and_preserves_ssa() {
        let location = TraceLocation::new(FuncId(0), BytecodePc(30));
        let mut builder = TraceBuilder::new(
            TraceId(102),
            TraceAnchor { kind: TraceKind::Loop, location },
        );
        let preserved_slot = FrameSlot::General(Reg(1));
        let destination = Reg(5);
        let preserved = builder.constant(TraceConstant::StableTagged(0x1234));
        let closure = builder.constant(TraceConstant::StableTagged(0xfffc_0000_0000_0001));
        let argument = builder.constant(TraceConstant::StableTagged(0x9abc));
        builder.write_slot(preserved_slot, preserved);
        let guard_exit = builder.add_side_exit(ExitReason::GuardValue, location.pc);

        let result = builder.runtime_direct_closure_call(
            location,
            BytecodePc(33),
            9,
            destination,
            closure,
            vec![argument],
            2,
            guard_exit,
        );

        assert_eq!(builder.slot_value(preserved_slot), Some(preserved));
        assert_eq!(builder.slot_value(FrameSlot::General(destination)), Some(result));
        assert!(builder.has_runtime_calls());
        assert!(builder.trace.nodes.iter().any(|node| matches!(
            &node.kind,
            TraceInst::Runtime { direct_call: Some(call), .. }
                if call.function_index == 9
                    && call.receiver == closure
                    && call.closure_capture_count == 2
                    && call.closure_guard_exit == Some(guard_exit)
        )));
    }

    #[test]
    fn runtime_gc_leaf_preserves_known_ssa_but_starts_a_memory_epoch() {
        let location = TraceLocation::new(FuncId(0), BytecodePc(12));
        let mut builder = TraceBuilder::new(
            TraceId(100),
            TraceAnchor { kind: TraceKind::Entry, location },
        );
        let preserved = FrameSlot::General(Reg(2));
        let first_after_gc = FrameSlot::General(Reg(3));

        let value = builder.constant(TraceConstant::Int32(7));
        builder.write_slot(preserved, value);
        builder.runtime_gc_leaf(location, BytecodePc(13));

        assert_eq!(builder.slot_value(preserved), Some(value));
        assert!(builder.has_runtime_calls());

        let loaded = builder.read_slot(
            first_after_gc,
            TraceType::Any,
            TraceRep::Tagged,
        );
        assert!(matches!(
            builder.trace.value(loaded).map(|value| &value.origin),
            Some(TraceValueOrigin::InstResult { .. })
        ));
        assert!(builder.trace.nodes.iter().any(|node| matches!(
            node.kind,
            TraceInst::LoadFrameSlot { slot } if slot == first_after_gc
        )));
    }

}
