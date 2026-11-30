//! Napalm tracing JIT.
//!
//! This module connects the register interpreter to the backend-agnostic trace IR
//! (`napalm_trace_ir.rs`) and lowers optimized traces to Cranelift IR.
//!
//! The implementation deliberately separates four concerns:
//!
//! 1. `TraceRuntime` is the very small adapter the interpreter implements.
//!    `napalm_tracingjit` never reaches into private `Frame`, `FiberState` or heap
//!    structures directly.
//! 2. `TraceRecorder` observes exactly one execution of original (unfused)
//!    bytecode and builds a linear SSA `Trace`.
//! 3. `CraneliftTraceCompiler` lowers that trace to native code. Napalm architectural
//!    registers remain virtual while native code runs.
//! 4. `TracingJit` owns hotness, compiled-code lifetime, side-exit accounting and
//!    future trace-stitching metadata.
//!
//! Important ABI property:
//!
//! Native traces receive one pointer, `*mut TraceActivation`.  The structure
//! contains pointers to the current Napalm register banks plus a compact side-exit
//! result area. Cold Cranelift side-exit blocks materialize *only* values needed
//! by the failing exit into that area, return to Rust, and Rust writes the sparse
//! snapshot back to the interpreter frame.
//!
//! Consequently, a loop such as:
//!
//! ```text
//!   sum = sum + i
//!   i   = i + 1
//! ```
//!
//! can keep `sum` and `i` in native registers for the whole native loop.  There is
//! no per-iteration store back to Napalm R-registers.
//!
//! Numeric/control-flow operations lower directly to Cranelift. Non-GC heap/module/
//! container operations may use synchronized runtime leaf calls that preserve unrelated
//! SSA values across the call. Full runtime calls still form a memory epoch. Calls which
//! change frames/fibers terminate a trace AFTER executing the opcode; the manager can
//! compile the continuation.
//! No architectural register pointer or uncommitted GC root crosses such a call.

#![allow(clippy::too_many_arguments)]
#![allow(clippy::type_complexity)]
#![allow(dead_code)]

use crate::napalm_collections::{HashMap, HashSet, SmallMap, SmallMap16, SmallSet, SmallSet16};
use std::error::Error;
use std::ffi::c_void;
use std::fmt;
use std::mem::offset_of;
use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use parking_lot::Mutex;

mod inlining;
#[cfg(feature = "llvm-jit")]
pub(crate) mod llvm;
#[cfg(test)]
#[path = "tests/heap_proof_tests.rs"]
mod heap_proof_tests;

use cranelift::codegen::ir::{BlockArg, Type as ClifType, UserFuncName};
use cranelift::jit::{JITBuilder, JITModule};
use cranelift::module::{default_libcall_names, FuncId as ClifFuncId, Linkage, Module};
use cranelift::prelude::*;

use crate::napalm_bytecode::{
    instruction_word_len, ArgReg, BytecodeFunction, BytecodePc, BytecodeProgram, Opcode, Reg,
    RegisterKind, RegisterWord, ReturnReg, SpecialReg, MAX_NAPALM_ARITY,
};
use crate::napalm_ir::{
    ClassId, CmpKind, Constant, F64BinOp, F64UnaryOp, FuncId, IntBinOp, IntUnaryOp,
    MethodKind, MethodSymbol, ModuleId, PropertySlotId, StringId, StructuralLayoutId, Type,
};
use crate::napalm_trace_ir::{
    verify_trace, ExitReason, ExitTarget, FrameDisposition, FrameSlot,
    SnapshotValue, SideExit, SideExitId, Trace, TraceAnchor, TraceClass,
    TraceConstant, TraceHeapObjectKind, TraceId, TraceInst, TraceKind, TraceLocation, TraceShapeSlot,
    TraceRep, TraceSwitchGuard, TraceMathOp, TraceTerminator, TraceType, TraceValueId,
    TraceValueOrigin, TraceObjectKind, TraceVirtualObject, TRACE_OBJECT_MAX_SLOTS,
};

// =============================================================================
// Napalm NaN-box representation constants
// =============================================================================
//
// These deliberately mirror `napalm_interpreter::Value`. Keeping the bit-level
// constants here avoids making the Trace IR depend on the interpreter module and
// lets native guards reproduce `Value::is_num()` / Napalm truthiness exactly.

const TAG_BASE: u64 = 0x7ffc_0000_0000_0000;
const TAG_MASK: u64 = 0x7ffc_0000_0000_0000;
const TAG_NULL: u64 = TAG_BASE | 0x01;
const TAG_FALSE: u64 = TAG_BASE | 0x02;
const TAG_TRUE: u64 = TAG_BASE | 0x03;
const TAG_HEAP: u64 = 0xfffc_0000_0000_0000;
const TAG_HEAP_MASK: u64 = 0xffff_0000_0000_0000;
const PAYLOAD_MASK: u64 = 0x0000_ffff_ffff_ffff;
const CANONICAL_NAN: u64 = 0x7ff8_0000_0000_0000;

#[inline]
fn word_is_num(word: RegisterWord) -> bool {
    (word.0 & TAG_MASK) != TAG_BASE && (word.0 & TAG_HEAP_MASK) != TAG_HEAP
}

#[inline]
fn word_num(word: RegisterWord) -> Option<f64> {
    word_is_num(word).then(|| f64::from_bits(word.0))
}

#[inline]
fn word_exact_i32(word: RegisterWord) -> Option<i32> {
    let number = word_num(word)?;
    // Preserve Napalm/IEEE-754 signed-zero semantics. Integer speculation is only
    // valid when converting to i32 and back produces the identical numeric value.
    if number == 0.0 && number.to_bits() != 0.0f64.to_bits() {
        return None;
    }
    if !number.is_finite()
        || number.fract() != 0.0
        || number < i32::MIN as f64
        || number > i32::MAX as f64
    {
        return None;
    }
    Some(number as i32)
}

#[inline]
fn word_is_falsey(word: RegisterWord) -> bool {
    word.0 == TAG_FALSE || word.0 == TAG_NULL
}

#[inline]
fn int_word(value: i32) -> RegisterWord {
    RegisterWord(value as u32 as u64)
}

#[inline]
fn bool_word(value: bool) -> RegisterWord {
    RegisterWord(if value { TAG_TRUE } else { TAG_FALSE })
}

#[inline]
fn num_word(value: f64) -> RegisterWord {
    RegisterWord(if value.is_nan() {
        CANONICAL_NAN
    } else {
        value.to_bits()
    })
}

// Scalar-only helpers: these cannot allocate, access VM state or trigger GC.
extern "C" fn native_frem(lhs: f64, rhs: f64) -> f64 { lhs % rhs }
extern "C" fn native_round(value: f64) -> f64 { value.round() }
extern "C" fn native_sin(value: f64) -> f64 { value.sin() }
extern "C" fn native_cos(value: f64) -> f64 { value.cos() }
extern "C" fn native_tan(value: f64) -> f64 { value.tan() }
extern "C" fn native_log(value: f64) -> f64 { value.ln() }
extern "C" fn native_exp(value: f64) -> f64 { value.exp() }

/// Pure helper for Napalm's byte-indexed StringCodePointAt semantics. The caller
/// proves index < len and pins the immutable String buffer for this native epoch.
unsafe extern "C" fn native_decode_napalm_code_point(
    data: *const u8,
    len: usize,
    index: usize,
) -> i32 {
    debug_assert!(!data.is_null());
    debug_assert!(index < len);
    let bytes = unsafe { std::slice::from_raw_parts(data, len) };
    let first = unsafe { *bytes.get_unchecked(index) };
    if first < 0x80 {
        return first as i32;
    }
    let (needed, mut code, min) = match first {
        0xC2..=0xDF => (2usize, (first & 0x1f) as u32, 0x80u32),
        0xE0..=0xEF => (3usize, (first & 0x0f) as u32, 0x800u32),
        0xF0..=0xF4 => (4usize, (first & 0x07) as u32, 0x10000u32),
        _ => return first as i32,
    };
    if index + needed > len {
        return first as i32;
    }
    for offset in 1..needed {
        let byte = unsafe { *bytes.get_unchecked(index + offset) };
        if (byte & 0xC0) != 0x80 {
            return first as i32;
        }
        code = (code << 6) | (byte & 0x3f) as u32;
    }
    if code < min || code > 0x10ffff || (0xd800..=0xdfff).contains(&code) {
        return first as i32;
    }
    code as i32
}

unsafe extern "C" fn noop_heap_write_barrier(_: *mut c_void, _: usize, _: u64) {}

// Unit-test-only callbacks for tests without a live VM heap.
#[cfg(test)]
unsafe extern "C" fn test_factory_probe(_: *mut TraceActivation, _: u32, _: u32) -> u32 { 0 }
#[cfg(test)]
unsafe extern "C" fn test_factory_commit(_: *mut TraceActivation, _: u32, _: u32, _: u32, _: u64) -> u32 { 1 }
/// Test harness `list_push`: always declines (the trace takes its exit).
#[cfg(test)]
unsafe extern "C" fn test_list_push(_: *mut c_void, _: u64, _: u64) -> u32 { 1 }


// =============================================================================
// Native trace ABI
// =============================================================================

pub const TRACE_RESULT_CONTINUE: u32 = 0;
pub const TRACE_RESULT_SIDE_EXIT: u32 = 1;
pub const TRACE_RESULT_RETURNED: u32 = 2;
pub const TRACE_RESULT_LINK: u32 = 3;
pub const TRACE_RESULT_RUNTIME: u32 = 4;
/// Runtime-helper mode bits encoded in the high portion of the `next` operand.
/// Bytecode PCs are word offsets and practical Napalm functions are many orders
/// of magnitude smaller than the reserved 28-bit PC range. Specialized collection
/// modes bypass baseline opcode dispatch while retaining Runtime synchronization
/// and memory-epoch semantics.
pub const TRACE_RUNTIME_MODE_SHIFT: u32 = 28;
pub const TRACE_RUNTIME_MODE_MASK: u32 = 0xf << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_CALL: u32 = 1 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_LIST_SPREAD: u32 = 2 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_MAP_SPREAD: u32 = 3 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_LIST_REST: u32 = 4 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_MAP_REST: u32 = 5 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_LIST_APPEND: u32 = 6 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_LIST_INSERT: u32 = 7 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_LIST_REMOVE: u32 = 8 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_MAP_REMOVE: u32 = 9 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_MAP_GET: u32 = 10 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_MAP_SET: u32 = 11 << TRACE_RUNTIME_MODE_SHIFT;
/// Known synchronous bytecode call. Receiver/arguments are materialized by
/// generated code into TraceActivation scratch storage; the runtime helper only
/// pushes the already-resolved callee and runs it back to the caller.
pub const TRACE_RUNTIME_MODE_DIRECT_CALL: u32 = 12 << TRACE_RUNTIME_MODE_SHIFT;
/// Fused small object-literal allocation. The runtime helper consumes the
/// prepared AllocMap + MapSet superinstruction and resumes after the complete
/// literal, so generated traces pay one GC/runtime boundary instead of N+1.
pub const TRACE_RUNTIME_MODE_SMALL_MAP_LITERAL: u32 = 13 << TRACE_RUNTIME_MODE_SHIFT;
/// Execute a verified structural-object factory directly through the prepared
/// allocation core, avoiding baseline bytecode redispatch in both JIT tiers.
pub const TRACE_RUNTIME_MODE_OBJECT_FACTORY: u32 = 14 << TRACE_RUNTIME_MODE_SHIFT;
pub const TRACE_RUNTIME_MODE_CONSTRUCTOR_FACTORY: u32 = 15 << TRACE_RUNTIME_MODE_SHIFT;

/// Direct-call scratch describes closure ABI rather than method/receiver ABI.
/// The source opcode may be CallClosure or an Invoke("call") proven to resolve
/// to the standard Fn.call builtin.
pub const TRACE_DIRECT_CALL_FLAG_CLOSURE: u32 = 1 << 0;
/// Generated code staged the stable Closure capture-array pointer from
/// TraceHeapEntry::data in direct_call_args[arity]. The runtime helper consumes
/// that pointer immediately, avoiding both HeapObject reopening and a second
/// capture copy through TraceActivation. The public bit name is retained for ABI
/// compatibility with existing integrations.
pub const TRACE_DIRECT_CALL_FLAG_STAGED_CAPTURES: u32 = 1 << 1;

/// Maximum number of distinct dynamic values one side-exit snapshot may
/// describe. Native exits now commit these values directly to architectural
/// register banks, so this is a structural verifier limit rather than a large
/// per-entry TraceActivation buffer.
pub const MAX_TRACE_EXIT_VALUES: usize = 768;

/// Handle-table geometry shared with the interpreter. A live heap Value can only
/// reference an already-installed chunk, and chunks are never relocated.
pub const TRACE_HEAP_CHUNK_BITS: u32 = 10;
pub const TRACE_HEAP_CHUNK_SIZE: usize = 1usize << TRACE_HEAP_CHUNK_BITS;
pub const TRACE_HEAP_CHUNK_MASK: u32 = (TRACE_HEAP_CHUNK_SIZE as u32) - 1;
pub const TRACE_HEAP_KIND_MASK: u32 = 0xff;
pub const TRACE_HEAP_METADATA_SHIFT: u32 = 8;
pub const TRACE_HEAP_METADATA_MAX: u32 = 0x00ff_ffff;
pub const TRACE_MAP_DICTIONARY_SHAPE: u32 = TRACE_HEAP_METADATA_MAX;

/// `TraceHeapEntry::data` normally stores a stable external pointer. Shaped Maps
/// keep their dense values inside the moving GC object, so they store a byte
/// offset from `TraceHeapEntry::address` tagged with this low bit instead.
/// Managed payloads and `Value` arrays are word-aligned, leaving bit zero free.
pub const TRACE_HEAP_DATA_RELATIVE_BIT: usize = 1;
pub const TRACE_HEAP_DATA_RELATIVE_MASK: usize = TRACE_HEAP_DATA_RELATIVE_BIT;

/// Element-contract summary packed into a List's TraceHeapEntry::kind metadata
/// bits: every contract on the list is `List<Num>`, so storing any Number is
/// valid and native code may write without a runtime contract check. Lists
/// without contracts (or with other element types) publish 0.
pub const TRACE_LIST_ELEMENTS_NUMBER: u32 = 1;

/// Promise state is packed into the high metadata bits of TraceHeapEntry::kind.
pub const TRACE_PROMISE_PENDING: u32 = 1;
pub const TRACE_PROMISE_FULFILLED: u32 = 2;
pub const TRACE_PROMISE_REJECTED: u32 = 3;
pub const TRACE_PROMISE_CANCELLED: u32 = 4;

/// Stable object kinds exposed to generated code. This is deliberately separate
/// from the Rust `HeapObject` enum: Cranelift must never depend on Rust enum layout.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceHeapKind {
    Invalid = 0,
    String = 1,
    List = 2,
    Map = 3,
    Cell = 4,
    Instance = 5,
    Promise = 6,
    Range = 7,
    Closure = 8,
    Fiber = 9,
    Module = 10,
    Class = 11,
    Foreign = 12,
}

/// Stable JIT-visible sidecar for one Napalm heap handle.
///
/// `address` is the moving MMTk object address and is rewritten by GC through the
/// existing precise handle slot. `data` normally points at stable external storage;
/// shaped Maps instead store a tagged byte offset from `address`, so generated code
/// reconstructs the interior pointer after every move without a GC patch callback.
/// Resolved data pointers are valid only until the next safepoint. `len` is normally the
/// logical collection/string length; for Closure it stores the immutable prepared
/// function index while `data` points at the capture array and packed metadata stores
/// the capture count. `receiver_class` is the immutable semantic class key (zero
/// means no Napalm class). All fields are atomics so the GC/handle machinery can
/// retain its existing shared handle-table representation.
#[repr(C)]
pub struct TraceHeapEntry {
    pub(crate) has_contract: AtomicU32,
    /// VmAdaptativeMutex word for objects reachable from shared collections
    /// (see `napalm_vm_mutex.rs`). Occupies the former padding after
    /// `has_contract`, so every JIT-visible offset is unchanged.
    pub(crate) sync: AtomicU32,
    pub(crate) address: AtomicUsize,
    pub(crate) next_free: AtomicU32,
    /// Packed metadata: low 8 bits are TraceHeapKind. The upper 24 bits are a
    /// type-specific payload: ShapeId for shaped Maps, UTF-8 byte length for
    /// Strings, settlement state for Promises, and capture count for Closures.
    /// Packing avoids extra sidecar fields for small type-specific metadata.
    pub(crate) kind: AtomicU32,
    pub(crate) receiver_class: AtomicU64,
    pub(crate) data: AtomicUsize,
    pub(crate) len: AtomicUsize,
    /// Settled Promise payload. For non-Promise objects with `has_contract != 0`,
    /// this word is reused by the interpreter as a stable thin pointer to the
    /// sidecar-owned structural-contract vector. Generated code only reads this
    /// field after proving Promise kind, so the representations cannot alias.
    pub(crate) promise_value: AtomicU64,
}

impl TraceHeapEntry {
    pub(crate) fn new(free_none: u32) -> Self {
        Self {
            address: AtomicUsize::new(0),
            next_free: AtomicU32::new(free_none),
            has_contract: AtomicU32::new(0),
            sync: AtomicU32::new(0),
            kind: AtomicU32::new(TraceHeapKind::Invalid as u32),
            receiver_class: AtomicU64::new(0),
            data: AtomicUsize::new(0),
            len: AtomicUsize::new(0),
            promise_value: AtomicU64::new(0),
        }
    }

    #[inline]
    pub(crate) fn clear_jit_view(&self) {
        self.has_contract.store(0, Ordering::Relaxed);
        self.sync.store(0, Ordering::Relaxed);
        self.kind.store(TraceHeapKind::Invalid as u32, Ordering::Relaxed);
        self.receiver_class.store(0, Ordering::Relaxed);
        self.data.store(0, Ordering::Relaxed);
        self.len.store(0, Ordering::Relaxed);
        self.promise_value.store(0, Ordering::Relaxed);
    }
}

/// `(runtime, owner object address, stored tagged value)`: the value lets the
/// runtime record just the stored young handle instead of the whole owner.
pub type HeapWriteBarrierFn = unsafe extern "C" fn(*mut c_void, usize, u64);

#[repr(C, align(16))]
pub struct TraceActivation {
    pub method_epoch: u64,
    /// Base of the current Napalm frame's contiguous GPR bank.
    pub general: *mut RegisterWord,
    pub arguments: *mut RegisterWord,
    pub returns: *mut RegisterWord,
    pub special: *mut RegisterWord,

    /// Interpreter pointer/context reserved for later runtime-helper calls.
    pub runtime: *mut c_void,
    pub execute: RuntimeTraceFn,
    /// Stable handle-table chunk array used by native heap fast paths.
    pub heap_chunks: *const *mut TraceHeapEntry,
    /// Non-allocating StickyImmix post-barrier slow path.
    pub heap_write_barrier: HeapWriteBarrierFn,

    /// VM-local relocation words for the currently executing trace. Generated
    /// code addresses this table only by compact slot index; it never embeds a
    /// heap handle, runtime class key, shape id, relocated slot or VM-owned
    /// address directly in machine code. The native dispatcher rewrites this
    /// pointer before entering each root/side trace.
    pub vm_bindings: *const u64,

    /// Scratch call frame used only by TRACE_RUNTIME_MODE_DIRECT_CALL. The values
    /// are not GC roots by themselves: the helper performs no collection between
    /// reading this scratch area and copying it into the freshly pushed callee
    /// frame, after which the normal precise stack map owns them.
    pub direct_call_function: u32,
    pub direct_call_destination: u32,
    pub direct_call_arity: u32,
    /// Reserved direct-call scratch word. TRACE_DIRECT_CALL_FLAG_* bits use it
    /// without changing the public TraceActivation layout.
    pub direct_call_reserved: u32,
    pub direct_call_receiver: RegisterWord,
    pub direct_call_args: [RegisterWord; MAX_NAPALM_ARITY],

    /// Dense native entry table and per-trace link-table pointers. The Cranelift
    /// dispatcher uses these to follow stitched trace-tree edges without returning
    /// to the Rust tiering manager. They remain stable for one dispatcher call.
    pub trace_entries: *const usize,
    pub trace_link_tables: *const usize,
    /// Dense TraceId -> VM binding-table pointer map parallel to trace_entries.
    pub trace_vm_bindings: *const usize,
    pub current_links: *const u32,
    pub trace_entries_len: u32,
    pub next_trace: u32,
    /// Link transitions left before the native dispatcher cooperatively yields.
    /// u32::MAX disables dispatcher-level yielding.
    pub dispatch_links_remaining: u32,

    /// Written only by native side exits.
    pub exit_id: u32,
    pub result_code: u32,
    /// Number of complete native loop iterations before the side exit. This is
    /// used only by the manager's anti-thrashing policy and is not architectural
    /// VM state.
    pub native_iterations: u32,
    /// Nonzero while upgraded (LLVM) code waits to be installed. The native
    /// dispatcher checks it on every trace link and yields to the manager, so
    /// trace trees that never leave the dispatcher still pick up the new tier.
    pub tier_up_pending: *const u32,
    /// Current Immix TLAB addresses for allocation fast paths. These are
    /// refreshed after every runtime boundary and before native trace entry.
    pub factory_cursor: *mut usize,
    pub factory_limit: *mut usize,
    pub factory_bytes: usize,
    pub factory_alignment: usize,
    /// Side-effect-free specialization probe, followed by non-safepoint commit.
    pub factory_probe: NativeFactoryProbeFn,
    pub factory_commit: NativeFactoryCommitFn,
    /// `list.push(value)` without a runtime boundary (see `TraceInst::HeapListPush`).
    /// Returns 0 once pushed; nonzero, with nothing changed, when the push needs
    /// the baseline Invoke (not a plain List, contract violation, shared list).
    pub list_push: NativeListPushFn,
    /// `TraceInst::NewObject`: allocate from the TLAB without a safepoint.
    /// Arguments: runtime, kind tag (0 shaped Map, 1 instance), relocated
    /// shape id / class key, slot count, pointer to the tagged slot values.
    /// Returns the new tagged object, or 0 (nothing allocated) to side-exit.
    pub new_object: NativeNewObjectFn,
    /// `TRACE_EXIT_VIRTUAL_WORDS` words, written only by native side exits that
    /// materialize sunk objects (see `ExitVirtualWord`). Owned by the manager,
    /// so entering a trace never initializes them. Not a GC root: Rust consumes
    /// them before any safepoint. (`NewObject` stages its slot values in
    /// `direct_call_args`: the allocation helper cannot collect.)
    pub exit_virtual_words: *mut u64,
}

/// Fallback `new_object` helper: always side-exits to the interpreter.
unsafe extern "C" fn unavailable_new_object(_: *mut c_void, _: u32, _: u64, _: u32, _: *const u64) -> u64 { 0 }

/// Default `tier_up_pending` target when no upgraded tier exists.
static NO_TIER_UP_PENDING: AtomicU32 = AtomicU32::new(0);

impl TraceActivation {
    pub fn new(inputs: TraceActivationInputs) -> Self {
        Self {
            method_epoch: 0,
            general: inputs.general,
            arguments: inputs.arguments,
            returns: inputs.returns,
            special: inputs.special,
            runtime: inputs.runtime,
            execute: inputs.execute,
            heap_chunks: inputs.heap_chunks,
            heap_write_barrier: inputs.heap_write_barrier,
            vm_bindings: std::ptr::null(),
            direct_call_function: u32::MAX,
            direct_call_destination: u32::MAX,
            direct_call_arity: 0,
            direct_call_reserved: 0,
            direct_call_receiver: RegisterWord(0),
            direct_call_args: [RegisterWord(0); MAX_NAPALM_ARITY],
            trace_entries: std::ptr::null(),
            trace_link_tables: std::ptr::null(),
            trace_vm_bindings: std::ptr::null(),
            current_links: std::ptr::null(),
            trace_entries_len: 0,
            next_trace: u32::MAX,
            dispatch_links_remaining: u32::MAX,
            exit_id: u32::MAX,
            result_code: TRACE_RESULT_CONTINUE,
            native_iterations: 0,
            tier_up_pending: NO_TIER_UP_PENDING.as_ptr() as *const u32,
            factory_cursor: inputs.factory_cursor,
            factory_limit: inputs.factory_limit,
            factory_bytes: inputs.factory_bytes,
            factory_alignment: inputs.factory_alignment,
            factory_probe: inputs.factory_probe,
            factory_commit: inputs.factory_commit,
            list_push: inputs.list_push,
            new_object: unavailable_new_object,
            exit_virtual_words: std::ptr::null_mut(),
        }
    }

    #[inline]
    pub fn reset_result(&mut self) {
        self.exit_id = u32::MAX;
        self.result_code = TRACE_RESULT_CONTINUE;
        self.native_iterations = 0;
    }
}

#[derive(Clone, Copy, Debug)]
pub struct TraceActivationInputs {
    pub general: *mut RegisterWord,
    pub arguments: *mut RegisterWord,
    pub returns: *mut RegisterWord,
    pub special: *mut RegisterWord,
    pub runtime: *mut c_void,
    pub execute: RuntimeTraceFn,
    pub heap_chunks: *const *mut TraceHeapEntry,
    pub heap_write_barrier: HeapWriteBarrierFn,
    pub factory_cursor: *mut usize,
    pub factory_limit: *mut usize,
    pub factory_bytes: usize,
    pub factory_alignment: usize,
    pub factory_probe: NativeFactoryProbeFn,
    pub factory_commit: NativeFactoryCommitFn,
    pub list_push: NativeListPushFn,
}

pub type NativeTraceFn = unsafe extern "C" fn(*mut TraceActivation, *const u32) -> u32;
pub type NativeDispatcherFn = unsafe extern "C" fn(*mut TraceActivation) -> u32;
pub type RuntimeTraceFn = unsafe extern "C" fn(*mut TraceActivation, u32, u32, u32) -> u32;
pub type NativeFactoryProbeFn = unsafe extern "C" fn(*mut TraceActivation, u32, u32) -> u32;
pub type NativeFactoryCommitFn = unsafe extern "C" fn(*mut TraceActivation, u32, u32, u32, u64) -> u32;
/// `(runtime, list word, value word) -> status`, see `TraceActivation::list_push`.
pub type NativeListPushFn = unsafe extern "C" fn(*mut c_void, u64, u64) -> u32;
pub type NativeNewObjectFn = unsafe extern "C" fn(*mut c_void, u32, u64, u32, *const u64) -> u64;

/// `TraceActivation::new_object` kind tags.
pub const TRACE_NEW_OBJECT_SHAPED_MAP: u32 = 0;
pub const TRACE_NEW_OBJECT_INSTANCE: u32 = 1;

/// What the trace may allocate for one allocating bytecode.
#[derive(Clone, Debug)]
pub struct TraceObjectLayout {
    pub kind: TraceObjectKind,
    /// Dense slot of each operand value, in bytecode operand order. Empty for
    /// objects created with all-null slots (instance shells, empty objects,
    /// NewObjectShape).
    pub operand_slots: smallvec::SmallVec<[u8; TRACE_OBJECT_MAX_SLOTS]>,
}

/// One field of an object materialized on a side exit.
#[derive(Clone, Copy, Debug)]
pub enum TraceMaterializedField {
    Word(RegisterWord),
    /// Another object of the same exit (index into the request).
    Object(u32),
}

/// A sunk object to allocate on a side exit. `id` is the VM-local shape id or
/// class key read back from the exit's relocated binding.
#[derive(Clone, Debug)]
pub struct TraceMaterializedObject {
    pub kind: TraceObjectKind,
    pub id: u64,
    pub fields: smallvec::SmallVec<[TraceMaterializedField; TRACE_OBJECT_MAX_SLOTS]>,
    /// Already-existing object to return instead of allocating (a carried
    /// object in its first iteration).
    pub existing: Option<RegisterWord>,
}

/// For executables: call once at startup. Background LLVM compiler workers are
/// then detached (not joined) when a VM is dropped, so program exit never waits
/// for an in-flight optimization. Pair with [`finish_process`].
pub fn use_fast_process_exit() {
    #[cfg(feature = "llvm-jit")]
    llvm::set_detached_shutdown(true);
}

/// For executables: call with the exit code after the VM has been dropped. When
/// LLVM was loaded, the process terminates right here without LLVM teardown;
/// otherwise the code is returned for a normal exit.
pub fn finish_process(code: u8) -> u8 {
    #[cfg(feature = "llvm-jit")]
    return llvm::finish_process(code);
    #[cfg(not(feature = "llvm-jit"))]
    code
}

#[inline]
unsafe fn invoke_native_trace(compiled: &CompiledTrace, activation: &mut TraceActivation) -> u32 {
    activation.vm_bindings = compiled.vm_bindings.as_ptr();
    let current_links = activation.current_links;
    unsafe { (compiled.entry)(activation, current_links) }
}

// =============================================================================
// Interpreter adapter
// =============================================================================

/// Result of executing exactly one original bytecode instruction while recording.
///
/// "Original" matters: the threaded interpreter may fuse two bytecodes into a
/// superinstruction, but a recorder needs the logical instruction boundary.
#[derive(Clone, Copy, Debug)]
pub struct TraceStep {
    pub before: TraceLocation,
    pub after: TraceLocation,
    /// True when the step pushed/popped/switched frames or fibers.
    pub frame_changed: bool,
    /// False if execution returned/suspended/failed instead of remaining runnable.
    pub running: bool,
}

impl TraceStep {
    pub const fn simple(before: TraceLocation, after: TraceLocation) -> Self {
        Self {
            before,
            after,
            frame_changed: false,
            running: true,
        }
    }
}

/// Runtime classification of a tagged value.
///
/// The recorder only requires heap classification when it wants to specialize a
/// heap operation. The initial numeric tier can classify Null/Bool/Num from bits
/// without asking the runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ObservedClass {
    Known(TraceClass),
    UnknownHeap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SmallMapLiteralTraceInfo {
    /// Number of MapSet bytecodes fused with the leading AllocMap.
    pub field_count: u8,
    /// Raw bytecode continuation after the whole literal.
    pub continuation: BytecodePc,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShapedMapAccess {
    pub shape: u32,
    pub slot: u16,
    /// Canonical shape-key bytes. Recording copies them into Trace IR; generated
    /// code never embeds the recyclable heap handle of the observed String.
    pub key_bytes: Vec<u8>,
    /// Guaranteed value type for this slot. `None` means source-level `any` or
    /// an untyped/open property and deliberately provides no guard-elision fact.
    pub read_type: Option<Type>,
    pub write_type: Option<Type>,
    pub readonly: bool,
    pub write_runtime_checked: bool,
}

/// Thin interface implemented by `napalm_interpreter::Interpreter`.
///
/// Keeping this trait here makes the JIT independently testable. The interpreter
/// implementation should:
///
/// - expose pointers for the *current* frame in `trace_activation_inputs`;
/// - execute `trace_execute_unfused_step` using the original opcode handler, not
///   an installed superinstruction;
/// - keep activation pointers stable between synchronized runtime boundaries.
///   Non-GC leaf calls preserve them; full/runtime-call boundaries may move the
///   register stack or heap and must refresh `TraceActivation` before native code
///   resumes.
/// Stock List methods whose fast path a trace replays natively.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceListMethod {
    /// `list.length`: the element count as a Num.
    Length,
    /// `list[i]` for an Int32 index in `0..len`; every other index (negative,
    /// out of range, fractional, Range, nested) replays the original Invoke.
    Subscript,
    /// `list[i] = value` for an Int32 index in `0..len` on a List with no
    /// contract or a numbers-only (`number[]`) contract with a Number value.
    /// Growth, other indices and other contracts replay the original Invoke.
    SubscriptSet,
    /// `list.push(value)` through the native helper (`HeapListPush`); shared
    /// Lists and contract violations replay the original Invoke.
    Push,
    /// `list.add(value)`: the same native push, evaluating to `value` itself.
    Add,
    /// `list.iterate(i)` for an integral `i` with `i + 1` in bounds: `i + 1`.
    /// (`iteratorValue(i)` maps to `Subscript`: identical for in-range `i`.)
    Iterate,
}

/// Stock Map subscript methods whose existing-key fast path a trace replays
/// natively through the map's hidden shape.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceMapMethod {
    /// `map[key]` with one key.
    Subscript,
    /// `map[key] = value` with one key (returns `value`).
    SubscriptSet,
}

/// Stock String methods a trace replays natively for ASCII receivers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TraceStringMethod {
    /// `string[i]`: an in-range Int32 index into an ASCII String yields the
    /// VM's shared one-character String (`trace_ascii_char_table`).
    Subscript,
    /// `a == b` / `a != b`, specialized only when both sides are characters
    /// produced by `Subscript` in the same trace (compared by code point).
    Eq,
    Ne,
}

pub trait TraceRuntime {
    type RuntimeError: Error + Send + Sync + 'static;

    fn trace_program(&self) -> &BytecodeProgram;

    /// Only specialize a numeric Invoke when its actual method target has the
    /// standard semantics. A method name alone is insufficient for host bindings.
    fn trace_standard_numeric_method(&self, _function: FuncId, _cache: u32) -> bool { false }

    /// Which stock List method an Invoke site resolves to for List receivers
    /// under the current method tables, if any.
    fn trace_standard_list_method(&self, _function: FuncId, _cache: u32) -> Option<TraceListMethod> { None }

    /// Receiver classes (the observed one first, plus PIC classes resolving to
    /// the same target) for which an ordinary Invoke site resolves to a stock
    /// host primitive. Primitives run against the heap only: they never execute
    /// bytecode or change frames, so the site can be a same-frame runtime leaf.
    fn trace_primitive_invoke_classes(&self, _function: FuncId, _cache: u32, _receiver: RegisterWord) -> Option<Vec<u64>> { None }

    /// Which stock Map subscript method an Invoke site resolves to for Map
    /// receivers under the current method tables, if any.
    fn trace_standard_map_method(&self, _function: FuncId, _cache: u32) -> Option<TraceMapMethod> { None }

    /// Which stock String method an Invoke site resolves to for String
    /// receivers under the current method tables, if any.
    fn trace_standard_string_method(&self, _function: FuncId, _cache: u32) -> Option<TraceStringMethod> { None }

    /// Stable word of the VM's internal List of the 128 one-character ASCII
    /// Strings: element `c` is exactly what stock `string[i]` returns for an
    /// ASCII character `c`. The List is never mutated or exposed.
    fn trace_ascii_char_table(&self) -> Option<RegisterWord> { None }

    /// Whether an observed value satisfies a *pure* type check (one that installs
    /// no persistent contract), e.g. `Instance<C>`. Such checks depend only on the
    /// value's receiver class, so a class guard can replay them natively.
    fn trace_value_satisfies_pure_type(&self, _value: RegisterWord, _ty: &Type) -> bool { false }

    fn trace_method_epoch(&self) -> u64 { 0 }

    /// Native helper behind `TraceInst::NewObject` (see `TraceActivation::new_object`).
    /// `None` keeps the fallback, which always side-exits.
    fn trace_new_object_helper(&self) -> Option<NativeNewObjectFn> { None }

    /// Layout of the object an allocating bytecode at `location` creates, when
    /// the trace may allocate it itself (`TraceInst::NewObject`): a small
    /// literal with stable keys, an empty object, or a class instance shell.
    /// The returned slots map each operand (in bytecode order) to its dense slot.
    fn trace_object_layout(&self, _location: TraceLocation) -> Option<TraceObjectLayout> { None }

    /// Allocate the sunk objects of one side exit, in order, and return their
    /// tagged words. Every frame write of the exit has already happened, so the
    /// frame is a precise root set; the field words must be rooted by the
    /// implementation across its own allocations.
    fn trace_materialize_objects(
        &mut self,
        _objects: &[TraceMaterializedObject],
    ) -> Result<Vec<RegisterWord>, Self::RuntimeError> {
        Err(self.trace_unsupported_constant_error(TraceConstant::Null))
    }

    /// Observe a prepared AllocMap + MapSet small-literal superinstruction.
    /// The recorder still validates the baseline bytecodes individually, while
    /// generated code can execute the equivalent allocation in one runtime call.
    fn trace_small_map_literal(
        &self,
        _function: FuncId,
        _pc: BytecodePc,
    ) -> Option<SmallMapLiteralTraceInfo> {
        None
    }

    /// Reactive class-field tracking is an interpreter/runtime side effect. When
    /// enabled, field bytecodes remain runtime leaves while surrounding arithmetic
    /// and control flow may still execute in native traces.
    fn trace_reactive_enabled(&self) -> bool { false }
    fn trace_reactive_tracking_active(&self) -> bool { false }
    /// A read of the `computed` getter `function` on `receiver` that would be
    /// answered from the instance right now: the absolute slot of its cached
    /// value (the validation epoch sits in the next slot) and the address of
    /// the VM word that epoch must equal.
    fn trace_computed_hit(&self, _function: FuncId, _receiver: RegisterWord) -> Option<(u32, usize)> { None }

    /// Convert one recording-time VM binding into a semantic descriptor which can
    /// be reconstructed inside another isolated Interpreter. Returning `None`
    /// makes the containing trace worker-private rather than risking cross-VM state.
    fn trace_describe_vm_binding(
        &self,
        _kind: VmBindingKind,
        _raw: u64,
    ) -> Option<VmBindingDescriptor> {
        None
    }

    /// Resolve a semantic repository binding into this Interpreter's local word.
    /// This is cold-path work performed only when adopting shared machine code.
    fn trace_resolve_vm_binding(&self, _binding: &VmBindingDescriptor) -> Option<u64> {
        None
    }
    /// Actual bytecode method selected for this receiver and inline-cache
    /// descriptor, plus up to four observed receiver classes sharing that target.
    /// The descriptor may represent ordinary Invoke or lexical InvokeSuper; the
    /// runtime must honor its home_class when present. Generated code guards both
    /// the class set and method-table epoch against rebinding.
    fn trace_inline_target(&self, _function: FuncId, _cache: u32, _receiver: RegisterWord) -> Option<(FuncId, Vec<u64>)> { None }

    /// Resolve a concrete method symbol without requiring an inline-cache slot.
    /// InvokeSpread uses this after specializing its runtime arity to a concrete
    /// MethodSymbol. `home_class` preserves lexical super-dispatch semantics.
    fn trace_inline_method_target(
        &self,
        _receiver: RegisterWord,
        _method: MethodSymbol,
        _home_class: Option<ClassId>,
    ) -> Option<(FuncId, Vec<u64>)> {
        None
    }

    /// Translate a stable FuncId to the interpreter's prepared-function index.
    /// This is recording-only metadata used by direct known-bytecode calls.
    fn trace_prepared_function_index(&self, _function: FuncId) -> Option<u32> { None }

    /// Observe the immutable bytecode function carried by a closure value. The
    /// generated trace must still guard the closure heap kind and exact prepared
    /// function index before reusing this recording-time observation.
    fn trace_closure_target(&self, _closure: RegisterWord) -> Option<FuncId> { None }

    /// Observe capture `index` of a closure while recording. Generated code must
    /// still read (and guard) the capture itself; this only lets the inliner
    /// resolve nested calls on captured closures/objects.
    fn trace_closure_capture_word(&self, _closure: RegisterWord, _index: u16) -> Option<RegisterWord> { None }

    /// Resolve an ordinary Invoke site to closure-call semantics only when the
    /// observed receiver is a Closure and the descriptor currently resolves to
    /// the VM's standard Fn.call builtin. Generated code must additionally guard
    /// method_epoch before bypassing method dispatch.
    fn trace_invoke_closure_target(
        &self,
        _function: FuncId,
        _cache: u32,
        _receiver: RegisterWord,
    ) -> Option<FuncId> {
        None
    }

    /// Observe the length of a List while recording. Generated code must still
    /// guard both List kind and exact length before reusing the observation.
    fn trace_list_len(&self, _value: RegisterWord) -> Option<usize> { None }

    /// Resolve a GuardClass descriptor to stable runtime receiver-class keys.
    fn trace_class_guard(&self, _function: FuncId, _guard: u32) -> Option<Vec<u64>> { None }
    fn trace_receiver_class(&self, _value: RegisterWord) -> Option<u64> { None }
    fn trace_is_loop_header(&self, _location: TraceLocation) -> bool { false }
    /// Field slots are relocated when a class is linked to its superclass.
    fn trace_field_slot(&self, _location: TraceLocation, local_slot: u32) -> u32 { local_slot }

    /// Guaranteed source type of one fixed instance slot for the observed object.
    fn trace_field_type(&self, _object: RegisterWord, _slot: u32) -> Option<Type> { None }

    /// Whether writes to this slot must be checked against per-instance
    /// generic arguments (a field typed with a class type parameter). Such
    /// stores stay runtime calls instead of native fast paths.
    fn trace_field_is_generic(&self, _object: RegisterWord, _slot: u32) -> bool { false }

    /// Receiver class of instances of `class` once its layout is finalized.
    /// Used for objects the trace allocates itself (NewClassInstance), whose
    /// exact class is known without observing a recording-time word.
    fn trace_instance_class(&self, _class: ClassId) -> Option<u64> { None }

    /// Class-based counterparts of `trace_field_type`/`trace_field_is_generic`
    /// for freshly allocated instances (`class` as returned by
    /// `trace_instance_class`). Conservative defaults: unknown type and
    /// "generic" (both make the inliner keep the call).
    fn trace_class_field_type(&self, _class: u64, _slot: u32) -> Option<Type> { None }
    fn trace_class_field_is_generic(&self, _class: u64, _slot: u32) -> bool { true }

    /// Stable address of the module-global slot referenced by this bytecode.
    /// Module variable arrays are fixed-size for the lifetime of an interpreter.
    fn trace_module_slot_address(&self, _location: TraceLocation) -> Option<usize> { None }

    /// Stable address of a profiling counter. Profile counter arrays are created
    /// at interpreter initialization and never resized.
    fn trace_profile_counter_address(
        &self,
        _function: FuncId,
        _counter: u32,
    ) -> Option<usize> {
        None
    }

    /// Resolve an ImportVariable against an observed module object. Runtime
    /// module variable arrays are fixed-size, so the returned slot address stays
    /// stable for the lifetime of the interpreter. The module word is guarded
    /// exactly before generated code dereferences the address.
    fn trace_import_variable_access(
        &self,
        _module: RegisterWord,
        _name: StringId,
    ) -> Option<(RegisterWord, usize)> {
        None
    }

    /// Observe one class static-field access. Returns the exact receiver-class
    /// key of the class object plus the lifetime-stable address of the slot.
    fn trace_static_field_access(
        &self,
        _class: RegisterWord,
        _slot: u32,
    ) -> Option<(u64, usize)> {
        None
    }

    fn trace_static_field_type(&self, _class: RegisterWord, _slot: u32) -> Option<Type> { None }

    /// Observe the class operand of IsInstance. The first element is the exact
    /// receiver-class key of the class object; the second contains every finalized
    /// instance/foreign receiver-class key accepted by that class, and the third
    /// contains every finalized instance/foreign receiver-class key currently known.
    /// Unknown future dynamic classes therefore side-exit instead of reusing a stale
    /// negative hierarchy observation.
    fn trace_is_instance_observation(
        &self,
        _class: RegisterWord,
    ) -> Option<(u64, Vec<u64>, Vec<u64>)> {
        None
    }

    fn trace_current_location(&self) -> TraceLocation;

    /// Shared operands must be handled by the interpreter's locking dispatch,
    /// including while recording. Check before inspecting mutable heap data.
    fn trace_current_op_touches_shared(&self) -> bool { false }

    fn trace_read_slot(&self, slot: FrameSlot) -> Result<RegisterWord, Self::RuntimeError>;

    fn trace_write_slot(
        &mut self,
        slot: FrameSlot,
        value: RegisterWord,
    ) -> Result<(), Self::RuntimeError>;

    fn trace_set_location(
        &mut self,
        location: TraceLocation,
    ) -> Result<(), Self::RuntimeError>;

    fn trace_execute_unfused_step(&mut self) -> Result<TraceStep, Self::RuntimeError>;

    /// Execute the call-like opcode at the current location and, for ordinary
    /// synchronous bytecode calls, continue the baseline interpreter until the
    /// callee returns to the same caller frame. Implementations must stop early
    /// if execution suspends/fails/switches fiber or otherwise cannot resume at
    /// the requested continuation.
    fn trace_execute_call_to_return(&mut self) -> Result<TraceStep, Self::RuntimeError>;

    fn trace_activation_inputs(
        &mut self,
    ) -> Result<TraceActivationInputs, Self::RuntimeError>;

    /// Observe the stable internal heap kind of a tagged value without mutating
    /// VM state. This lets syntax operations such as destructuring specialize the
    /// overwhelmingly common List/Map cases while side-exiting to baseline for
    /// generic iterables or other dynamic values.
    fn trace_heap_object_kind(&self, _value: RegisterWord) -> Option<TraceHeapObjectKind> {
        None
    }

    /// Recorder hint for the ASCII StringCodePointAt fast path. Generated code
    /// still rechecks ASCII dynamically using immutable String sidecar lengths.
    fn trace_string_is_ascii(&self, _value: RegisterWord) -> bool { false }

    /// Observe a Map/key pair without mutating VM state. Returning Some allows
    /// the recorder to specialize this site to shape+slot native code.
    fn trace_has_contract(&self, _value: RegisterWord) -> bool { false }

    /// Whether every contract on this List is `List<Num>` (`number[]`), i.e. it
    /// publishes `TRACE_LIST_ELEMENTS_NUMBER` and accepts any Number natively.
    fn trace_list_numeric(&self, _value: RegisterWord) -> bool { false }

    fn trace_shaped_map_access(
        &self,
        _map: RegisterWord,
        _key: RegisterWord,
    ) -> Option<ShapedMapAccess> {
        None
    }

    /// Observe an ordinary dynamic getter (arity 0) or setter (arity 1) that
    /// currently resolves to the Map property fallback. The runtime validates the
    /// actual method target, so the recorder may replace Invoke with a native
    /// shape/slot load or store guarded by the method epoch and observed shape.
    fn trace_map_property_access(
        &self,
        _function: FuncId,
        _cache: u32,
        _map: RegisterWord,
    ) -> Option<ShapedMapAccess> {
        None
    }

    /// Resolve a compiler-known structural property through the runtime shape
    /// family. Unlike `trace_shaped_map_access`, no key lookup is required.
    fn trace_structural_map_access(
        &self,
        _map: RegisterWord,
        _layout: StructuralLayoutId,
        _slot: PropertySlotId,
    ) -> Option<ShapedMapAccess> {
        None
    }

    /// Shape/physical-slot entries already learned by the baseline structural PIC
    /// for this bytecode site. The recorder may fold them into one native PIC.
    fn trace_structural_map_pic(
        &self,
        _location: TraceLocation,
        _layout: StructuralLayoutId,
        _slot: PropertySlotId,
    ) -> Vec<TraceShapeSlot> {
        Vec::new()
    }

    /// Observe an already-fulfilled Promise while recording `Await`. Pending and
    /// rejected Promises remain runtime boundaries because they can suspend/fail.
    fn trace_fulfilled_promise(
        &self,
        _value: RegisterWord,
    ) -> Result<Option<RegisterWord>, Self::RuntimeError> {
        Ok(None)
    }

    /// Resolve a heap object's semantic class if the recorder asks for one.
    fn trace_observe_heap_class(
        &self,
        _value: RegisterWord,
    ) -> Result<ObservedClass, Self::RuntimeError> {
        Ok(ObservedClass::UnknownHeap)
    }

    /// Materialize constants whose physical value is runtime-owned (notably
    /// interned strings and builtin class objects).
    fn trace_materialize_constant(
        &self,
        constant: TraceConstant,
    ) -> Result<RegisterWord, Self::RuntimeError> {
        match constant {
            TraceConstant::Null => Ok(RegisterWord(TAG_NULL)),
            TraceConstant::Bool(value) => Ok(bool_word(value)),
            TraceConstant::NumBits(bits) => Ok(RegisterWord(bits)),
            TraceConstant::Int32(value) => Ok(int_word(value)),
            TraceConstant::F64Bits(bits) => Ok(RegisterWord(bits)),
            TraceConstant::StableTagged(bits) => Ok(RegisterWord(bits)),
            TraceConstant::String(_) | TraceConstant::BuiltinClass(_) => {
                // Runtime-owned heap values need the interpreter's interning
                // tables. An implementation that allows them in traces should
                // override this method.
                Err(self.trace_unsupported_constant_error(constant))
            }
        }
    }

    /// This default is only used to make the previous method ergonomic. Runtime
    /// implementations should normally override `trace_materialize_constant`
    /// instead of this method.
    fn trace_unsupported_constant_error(
        &self,
        constant: TraceConstant,
    ) -> Self::RuntimeError;
}

// =============================================================================
// Configuration / diagnostics
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeOptLevel {
    None,
    Speed,
    SpeedAndSize,
}

impl NativeOptLevel {
    #[inline]
    const fn as_setting(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Speed => "speed",
            Self::SpeedAndSize => "speed_and_size",
        }
    }
}

#[derive(Clone, Debug)]
pub struct TracingJitOptions {
    /// Number of visits to a loop header before starting a recording.
    pub hot_loop_threshold: u32,
    /// Visits to a function entry/call continuation before recording. Zero disables this tier.
    pub hot_entry_threshold: u32,
    /// Do not install acyclic entry traces shorter than this. Tiny forwarding
    /// methods usually lose to the token-threaded baseline until native call
    /// linking/inlining removes the transition itself.
    pub min_entry_trace_bytecodes: u32,
    /// Hard recorder limit for one loop iteration.
    pub max_trace_steps: usize,
    /// Repeated recording/lowering failures before a loop is permanently ignored.
    pub max_failures_before_blacklist: u16,
    /// Start considering a side exit for a child trace after this many hits.
    pub hot_side_exit_threshold: u32,
    /// Maximum native loop iterations executed by one trace entry before a
    /// cooperative side exit. Zero disables the budget. Exhaustion resumes the
    /// interpreter at the header; the compiled trace remains available.
    pub native_loop_iteration_budget: u32,

    pub optimize_trace_ir: bool,
    /// Cranelift optimization mode for compiled traces.
    pub cranelift_opt_level: NativeOptLevel,
    /// Run Cranelift's verifier before native lowering. Recommended in development.
    pub cranelift_enable_verifier: bool,
    /// Print CLIF before native compilation and retain it for `disassembly()`.
    pub cranelift_dump_ir: bool,
    /// Ask Cranelift for post-regalloc VCode and retain/print it.
    pub cranelift_dump_disassembly: bool,

    /// Reject the generic full-state runtime fallback for unsupported opcodes.
    /// Explicitly whitelisted non-GC leaf operations use a small internal budget.
    pub no_runtime_calls_in_native_trace: bool,

    /// Second native tier. A Cranelift trace whose native visits (entries plus
    /// completed native loop iterations) reach this count is recompiled from its
    /// already optimized Trace IR by LLVM and its entry is swapped in place.
    /// Zero disables the LLVM tier (always zero without the `llvm-jit` feature).
    pub llvm_hot_threshold: u32,
    /// Compile LLVM traces on the background compiler thread. When false the
    /// manager blocks until the LLVM code is installed (deterministic; tests).
    pub llvm_background_compile: bool,
    /// LLVM new-pass-manager pipeline run over each trace module.
    pub llvm_pass_pipeline: String,
    /// Enable LLVM's SLP vectorizer (`NAPALM_LLVM_SLP=1`). Off by default: on
    /// trace loops it tends to pack independent loop-carried chains into one
    /// vector op, coupling a cheap induction to a long latency chain.
    pub llvm_slp_vectorize: bool,
    /// Feed the instrumented Cranelift tier's profile (entry counts, loop trip
    /// counts, per-exit frequencies) to LLVM as PGO metadata (`NAPALM_LLVM_PGO=0`
    /// disables it).
    pub llvm_pgo: bool,
    /// Compile a hot trace together with every trace it reaches through
    /// stitched native links (its trace-tree region) as one LLVM function, so
    /// links become direct branches (`NAPALM_LLVM_REGIONS=0` disables it).
    pub llvm_trace_regions: bool,
    /// Print the generated and the optimized LLVM IR.
    pub llvm_dump_ir: bool,
    /// Compile root/entry/side traces with Cranelift on a background thread
    /// instead of blocking the interpreter. The emitted machine code is
    /// identical (same compiler, trace and options); only the installation
    /// moment changes: baseline keeps running until the code is ready and the
    /// trace is entered on a later visit. Worker VMs sharing a repository keep
    /// the synchronous path. Off in unit tests for determinism
    /// (`NAPALM_CRANELIFT_ASYNC` forces it on, `NAPALM_CRANELIFT_SYNC` off).
    pub cranelift_background_compile: bool,
    /// Record allocating bytecodes as `TraceInst::NewObject` (TLAB fast path,
    /// sinkable) instead of factory runtime boundaries. `NAPALM_TRACE_ALLOC=0`
    /// disables it (A/B measurements).
    pub trace_allocation: bool,
}

/// LLVM pass pipeline tuned for traces. A trace is one call-free function whose
/// body is already optimized Trace IR, so the module/CGSCC half of `default<O3>`
/// (inliner, IPO, global passes) is pure compile time. This function pipeline
/// keeps every O3 function and loop transform that matters for traces and adds
/// trace-specific extras: aggressive LICM with speculation (loads from the
/// dereferenceable activation and invariant VM bindings), non-trivial loop
/// unswitching, loop distribution and runtime unrolling, plus a second
/// GVN/InstCombine/SimplifyCFG round after vectorization. Measured: equal or
/// better code than `default<O3>` at ~13% less compile time.
///
/// Textual `instcombine` verifies that it reached a fixpoint and otherwise
/// calls `report_fatal_error`, aborting the whole process (seen on a trace-tree
/// region). LLVM's own `default<On>` pipelines never verify; neither do we.
pub const NAPALM_TRACE_PIPELINE: &str = concat!(
    "function(",
    "sroa<modify-cfg>,early-cse<memssa>,instcombine<no-verify-fixpoint>,simplifycfg,",
    "correlated-propagation,jump-threading,instcombine<no-verify-fixpoint>,reassociate,",
    "loop-simplify,lcssa,",
    "loop-mssa(loop-rotate<header-duplication>,licm<allowspeculation>,simple-loop-unswitch<nontrivial>),",
    "indvars,loop-deletion,loop-unroll-full,sroa,gvn,sccp,bdce,instcombine<no-verify-fixpoint>,",
    "jump-threading,correlated-propagation,adce,memcpyopt,dse,",
    "loop-mssa(licm<allowspeculation>),",
    "simplifycfg<hoist-common-insts;sink-common-insts;speculate-blocks>,instcombine<no-verify-fixpoint>,",
    "loop-simplify,lcssa,loop-rotate,loop-distribute,loop-vectorize,loop-load-elim,",
    "instcombine<no-verify-fixpoint>,simplifycfg,loop-unroll<O3;runtime>,instcombine<no-verify-fixpoint>,",
    "loop-mssa(licm<allowspeculation>),alignment-from-assumptions,loop-sink,",
    "instsimplify,div-rem-pairs,simplifycfg",
    ")"
);

impl TracingJitOptions {
    /// Env overrides for the LLVM tier: `NAPALM_NO_LLVM`, `NAPALM_LLVM_THRESHOLD=<n>`,
    /// `NAPALM_LLVM_SYNC`, `NAPALM_LLVM_DUMP`, `NAPALM_LLVM_PASSES=<pipeline>`.
    fn default_llvm_hot_threshold() -> u32 {
        if !cfg!(feature = "llvm-jit") || std::env::var_os("NAPALM_NO_LLVM").is_some() {
            return 0;
        }
        std::env::var("NAPALM_LLVM_THRESHOLD")
            .ok()
            .and_then(|value| value.trim().parse().ok())
            .unwrap_or(100)
    }
}

impl Default for TracingJitOptions {
    fn default() -> Self {
        Self {
            hot_loop_threshold: 10,
            hot_entry_threshold: 10,
            min_entry_trace_bytecodes: 6,
            max_trace_steps: 4096,
            max_failures_before_blacklist: 8,
            hot_side_exit_threshold: 32,
            // Periodically return control to the interpreter so embedders retain
            // a cooperative safepoint even for a pure source-level infinite loop.
            native_loop_iteration_budget: 1 << 16,

            optimize_trace_ir: true,
            cranelift_opt_level: NativeOptLevel::Speed,
            cranelift_enable_verifier: cfg!(debug_assertions)
                || std::env::var_os("NAPALM_CRANELIFT_VERIFY").is_some(),
            cranelift_dump_ir: std::env::var_os("NAPALM_CRANELIFT_DUMP").is_some(),
            cranelift_dump_disassembly: std::env::var_os("NAPALM_CRANELIFT_DISASM").is_some(),

            // Until an opcode has a real native lowering, do not use the generic
            // full-state fallback. A small number of non-GC leaf helpers is still
            // profitable in mixed traces because unaffected SSA values stay native.
            no_runtime_calls_in_native_trace: true,

            llvm_hot_threshold: Self::default_llvm_hot_threshold(),
            llvm_background_compile: std::env::var_os("NAPALM_LLVM_SYNC").is_none(),
            llvm_pass_pipeline: std::env::var("NAPALM_LLVM_PASSES")
                .unwrap_or_else(|_| NAPALM_TRACE_PIPELINE.to_owned()),
            llvm_slp_vectorize: std::env::var_os("NAPALM_LLVM_SLP").is_some(),
            llvm_pgo: std::env::var("NAPALM_LLVM_PGO").ok().as_deref() != Some("0"),
            llvm_trace_regions: std::env::var("NAPALM_LLVM_REGIONS").ok().as_deref() != Some("0"),
            llvm_dump_ir: std::env::var_os("NAPALM_LLVM_DUMP").is_some(),
            cranelift_background_compile: std::env::var_os("NAPALM_CRANELIFT_SYNC").is_none()
                && (!cfg!(test) || std::env::var_os("NAPALM_CRANELIFT_ASYNC").is_some()),
            trace_allocation: std::env::var("NAPALM_TRACE_ALLOC").ok().as_deref() != Some("0"),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct TracingJitStats {
    pub inlined_calls: u64,
    /// Trace allocations removed by allocation sinking.
    pub sunk_allocations: u64,
    pub devirtualized_calls: u64,
    pub spread_inlined_calls: u64,
    pub spread_direct_calls: u64,
    pub invoke_direct_calls: u64,
    pub invoke_super_direct_calls: u64,
    pub closure_direct_calls: u64,
    /// Ordinary Invoke("call") sites proven to target the standard Fn.call
    /// builtin and lowered to the closure DirectBytecodeCall path.
    pub invoke_closure_direct_calls: u64,
    /// Closure direct-call sites whose stable capture-array pointer is staged
    /// natively instead of reopening HeapObject::Closure in Rust.
    pub closure_capture_staged_calls: u64,
    pub loop_header_hits: u64,
    pub entry_hits: u64,
    pub entry_traces_compiled: u64,
    pub entry_traces_too_small: u64,
    pub entry_native_entries: u64,
    pub blacklisted_entries: u64,
    pub recordings_started: u64,
    pub recordings_succeeded: u64,
    pub recordings_aborted: u64,
    pub traces_compiled: u64,
    pub native_entries: u64,
    pub side_exits: u64,
    /// Sunk allocations materialized by side exits.
    pub materialized_objects: u64,
    pub native_budget_exits: u64,
    /// Total complete loop iterations executed inside native traces.
    pub native_iterations: u64,
    /// Side exits taken before enough native work was done to amortize the
    /// interpreter -> JIT -> interpreter transition.
    pub short_native_exits: u64,
    /// Temporary cooldowns after repeated short native entries.
    pub trace_cooldowns: u64,
    pub blacklisted_loops: u64,
    pub stitched_exits: u64,
    pub side_traces_compiled: u64,
    pub side_recordings_aborted: u64,
    pub recorded_bytecodes: u64,
    pub promoted_f64_loop_phis: u64,
    pub promoted_i32_loop_phis: u64,
    pub promoted_u32_loop_phis: u64,
    pub pruned_snapshot_writes: u64,
    pub eliminated_trace_guards: u64,
    pub eliminated_trace_boxes: u64,
    pub eliminated_trace_copies: u64,
    pub trace_gvn_eliminated: u64,
    pub trace_licm_hoisted: u64,
    pub trace_pre_eliminated: u64,
    /// Cross-worker repository compile claims won by this worker.
    pub shared_repository_claims: u64,
    /// Compile attempts deferred because another worker currently owns the slot.
    pub shared_repository_deferrals: u64,
    /// Private compiled traces published into a shared repository slot.
    pub shared_repository_private_publications: u64,
    /// Native traces compiled exactly once by the repository compiler and published.
    pub shared_repository_shared_publications: u64,
    /// Published native traces rebound and installed by this worker without recording/compiling.
    pub shared_repository_shared_adoptions: u64,
    /// Published code rejected because one VM-local binding could not be reconstructed safely.
    pub shared_repository_rebind_rejections: u64,
    /// Repository-native compilation failures which fell back to a private compile.
    pub shared_repository_shared_compile_failures: u64,
    /// Traces queued for LLVM recompilation after reaching `llvm_hot_threshold`.
    pub llvm_traces_requested: u64,
    /// LLVM entries installed over their Cranelift code.
    pub llvm_traces_installed: u64,
    /// Of those, trace-tree regions (one function for several linked traces).
    pub llvm_regions_installed: u64,
    /// Traces compiled into installed regions, heads included.
    pub llvm_region_members: u64,
    /// Cranelift trace-tree regions installed (regrowths included).
    pub cranelift_regions_installed: u64,
    /// Traces compiled into installed Cranelift regions, heads included.
    pub cranelift_region_members: u64,
    /// LLVM lowering/compilation failures (the Cranelift code stays in use).
    pub llvm_failures: u64,
    /// Total LLVM optimization + code generation time.
    pub llvm_compile_micros: u64,
    pub last_llvm_error: Option<String>,
    pub last_abort: Option<String>,
}

#[derive(Debug)]
pub enum TracingJitError {
    Runtime(String),
    Decode {
        location: TraceLocation,
        message: String,
    },
    Record {
        location: TraceLocation,
        message: String,
    },
    TraceVerification(Vec<String>),
    CraneliftLowering {
        trace: TraceId,
        message: String,
    },
    InvalidSideExit {
        trace: TraceId,
        exit: u32,
    },
    Activation(String),
}

impl fmt::Display for TracingJitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Runtime(message) => write!(f, "trace runtime error: {message}"),
            Self::Decode { location, message } => write!(
                f,
                "trace decode error in {:?} at word {}: {message}",
                location.function, location.pc.0
            ),
            Self::Record { location, message } => write!(
                f,
                "trace recording error in {:?} at word {}: {message}",
                location.function, location.pc.0
            ),
            Self::TraceVerification(errors) => {
                writeln!(f, "trace verification failed")?;
                for error in errors {
                    writeln!(f, "  - {error}")?;
                }
                Ok(())
            }
            Self::CraneliftLowering { trace, message } => {
                write!(f, "Cranelift lowering failed for {trace:?}: {message}")
            }
            Self::InvalidSideExit { trace, exit } => {
                write!(f, "{trace:?} returned invalid side exit {exit}")
            }
            Self::Activation(message) => f.write_str(message),
        }
    }
}

impl Error for TracingJitError {}

fn runtime_error<E: Error>(error: E) -> TracingJitError {
    TracingJitError::Runtime(error.to_string())
}

#[derive(Clone, Debug)]
pub enum RecordingAbort {
    UnsupportedOpcode(Opcode),
    UnsupportedConstant,
    UnsupportedCall,
    FrameChanged,
    LeftFunction,
    PathDidNotClose,
    EnclosingLoop,
    /// The recording iteration left the loop body (its last iteration).
    LeftLoop,
    NestedCycle(TraceLocation),
    /// A callee's loop trace has no profile yet; decide later (not a failure).
    CalleeLoopWarming(FuncId),
    TraceTooLong,
    RepresentationConflict,
    InterpreterStopped,
    GuardFailedWhileRecording,
}

impl fmt::Display for RecordingAbort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnsupportedOpcode(op) => write!(f, "unsupported opcode {}", op.name()),
            Self::UnsupportedConstant => f.write_str("unsupported runtime-owned constant"),
            Self::UnsupportedCall => f.write_str("call cannot yet stay inside native trace"),
            Self::FrameChanged => f.write_str("bytecode step changed frame/fiber"),
            Self::LeftFunction => f.write_str("recorded path left the root function"),
            Self::PathDidNotClose => f.write_str("recorded path did not return to trace head"),
            Self::EnclosingLoop => f.write_str("recorded path took an enclosing loop backedge"),
            Self::LeftLoop => f.write_str("recorded path left the loop body (final iteration)"),
            Self::NestedCycle(location) => write!(
                f,
                "recording encountered nested/re-entrant cycle at {:?}:{} before returning to trace head",
                location.function,
                location.pc.0,
            ),
            Self::CalleeLoopWarming(function) => {
                write!(f, "callee {function:?} owns a loop trace without a profile yet")
            }
            Self::TraceTooLong => f.write_str("trace exceeded configured instruction limit"),
            Self::RepresentationConflict => {
                f.write_str("one loop-entry register requires incompatible representations")
            }
            Self::InterpreterStopped => f.write_str("interpreter stopped while recording"),
            Self::GuardFailedWhileRecording => {
                f.write_str("speculative bytecode guard failed on recording iteration")
            }
        }
    }
}

// =============================================================================
// Decoded bytecode view used by the recorder
// =============================================================================

#[derive(Clone, Debug)]
struct RecordedOp {
    location: TraceLocation,
    opcode: Opcode,
    a: u8,
    b: u8,
    c: u8,
    x: u32,
    y: u32,
    next_pc: BytecodePc,
    args: smallvec::SmallVec<[Reg; 4]>,
}

fn decode_at(
    program: &BytecodeProgram,
    location: TraceLocation,
) -> Result<RecordedOp, TracingJitError> {
    let function = program
        .function(location.function)
        .ok_or_else(|| TracingJitError::Decode {
            location,
            message: "unknown bytecode function".to_owned(),
        })?;

    let raw_pc = location.pc.0 as usize;
    let first = *function
        .chunk
        .code
        .get(raw_pc)
        .ok_or_else(|| TracingJitError::Decode {
            location,
            message: "program counter is outside bytecode".to_owned(),
        })?;

    let opcode = first.opcode().ok_or_else(|| TracingJitError::Decode {
        location,
        message: format!("invalid opcode {}", first.0 as u8),
    })?;

    let len = instruction_word_len(first).map_err(|error| TracingJitError::Decode {
        location,
        message: error.message,
    })?;

    if raw_pc + len > function.chunk.code.len() {
        return Err(TracingJitError::Decode {
            location,
            message: "truncated bytecode instruction".to_owned(),
        });
    }

    let x = if len >= 2 {
        function.chunk.code[raw_pc + 1].0
    } else {
        0
    };
    let y = if len >= 3 {
        function.chunk.code[raw_pc + 2].0
    } else {
        0
    };

    let mut args = smallvec::SmallVec::new();
    if matches!(
        opcode,
        Opcode::Invoke
            | Opcode::InvokeSuper
            | Opcode::CallDirect
            | Opcode::CallClosure
            | Opcode::Launch
            | Opcode::CallPrimitive
            | Opcode::CallForeign
            | Opcode::InvokeMethodDirect
            | Opcode::NewClassInstance
            | Opcode::NewInterfaceOrTypeObject
            | Opcode::NewObjectWithProperties
    ) {
        let count = first.c() as usize;
        args.reserve(count);
        for index in 0..count {
            let packed = function.chunk.code[raw_pc + 2 + index / 4].0;
            args.push(Reg(((packed >> ((index % 4) * 8)) & 0xff) as u8));
        }
    } else if opcode == Opcode::MakeClosure {
        let count = first.bx() as usize;
        args.reserve(count);
        for index in 0..count {
            let packed = function.chunk.code[raw_pc + 2 + index / 4].0;
            args.push(Reg(((packed >> ((index % 4) * 8)) & 0xff) as u8));
        }
    }

    // Field/method super-instructions are alternative encodings of existing
    // semantic operations. Decode them canonically here, once, so the recorder,
    // both inliners and every Invoke quick path see a single opcode. Guards and
    // runtime boundaries still replay *this* PC, which the VM executes with the
    // specialized handler (same semantics).
    let (opcode, x, y) = match opcode {
        Opcode::GetFieldClass | Opcode::SetFieldClass => {
            let Some(descriptor @ crate::napalm_bytecode::SpecializedDescriptor::FieldClass { local_slot, .. }) =
                function.chunk.specializations.get(x as usize)
            else {
                return Err(TracingJitError::Decode { location, message: "invalid FieldClass descriptor".to_owned() });
            };
            // trace_field_slot() resolves the relocated absolute slot from the
            // prepared op at this PC; the class-local slot is only its fallback.
            // Y keeps the compile-time FIELD_CLASS_* facts (a real LoadField /
            // StoreField decodes Y = 0: nothing proven).
            let canonical = if opcode == Opcode::GetFieldClass { Opcode::LoadField } else { Opcode::StoreField };
            (canonical, *local_slot, descriptor.field_class_flags())
        }
        Opcode::GetFieldShape | Opcode::SetFieldShape => {
            let Some(crate::napalm_bytecode::SpecializedDescriptor::FieldShape { layout, slot }) =
                function.chunk.specializations.get(x as usize)
            else {
                return Err(TracingJitError::Decode { location, message: "invalid FieldShape descriptor".to_owned() });
            };
            let canonical = if opcode == Opcode::GetFieldShape { Opcode::LoadProperty } else { Opcode::StoreProperty };
            (canonical, layout.0, slot.0 as u32)
        }
        Opcode::InvokeMethodDirect => {
            let Some(crate::napalm_bytecode::SpecializedDescriptor::DirectMethod { fallback_cache, .. }) =
                function.chunk.specializations.get(x as usize)
            else {
                return Err(TracingJitError::Decode { location, message: "invalid DirectMethod descriptor".to_owned() });
            };
            // The IC descriptor carries the method symbol; the existing Invoke
            // lowering guards class + method_epoch and may inline the target.
            (Opcode::Invoke, fallback_cache.0, 0)
        }
        _ => (opcode, x, y),
    };

    Ok(RecordedOp {
        location,
        opcode,
        a: first.a(),
        b: first.b(),
        c: first.c(),
        x,
        y,
        next_pc: BytecodePc(location.pc.0 + len as u32),
        args,
    })
}

/// The natural loop headed at `header`, as bytecode PCs: every instruction
/// reachable from the header (without passing through it again) from which
/// the header is reachable. Optimized bytecode lays loop blocks out of line
/// (e.g. a ternary arm after the backedge that jumps back into the body), so
/// the body is not a PC range. None when the CFG cannot be decoded exactly
/// (tables, oversized functions): no loop-exit check then.
fn static_loop_body(program: &BytecodeProgram, header: TraceLocation) -> Option<HashSet<u32>> {
    const MAX_OPS: usize = 1 << 15;
    let mut successors = HashMap::<u32, smallvec::SmallVec<[u32; 2]>>::default();
    let mut pc = BytecodePc(0);
    while successors.len() < MAX_OPS {
        let Ok(op) = decode_at(program, TraceLocation::new(header.function, pc)) else { break };
        let next = op.next_pc.0;
        let succ: smallvec::SmallVec<[u32; 2]> = match op.opcode {
            Opcode::Jump => smallvec::smallvec![relative_target(op.next_pc, op.x).0],
            Opcode::JumpIfFalse | Opcode::JumpIfTrue => smallvec::smallvec![next, relative_target(op.next_pc, op.x).0],
            Opcode::Return | Opcode::Return2 | Opcode::Trap | Opcode::Bailout => smallvec::SmallVec::new(),
            Opcode::Switch => return None,
            _ => smallvec::smallvec![next],
        };
        successors.insert(pc.0, succ);
        if next <= pc.0 {
            break;
        }
        pc = op.next_pc;
    }
    if successors.len() >= MAX_OPS || !successors.contains_key(&header.pc.0) {
        return None;
    }
    // Forward: reachable from the header without re-entering it.
    let mut forward = HashSet::<u32>::default();
    let mut pending = vec![header.pc.0];
    while let Some(pc) = pending.pop() {
        if !forward.insert(pc) {
            continue;
        }
        for &next in successors.get(&pc).into_iter().flatten() {
            if next != header.pc.0 {
                pending.push(next);
            }
        }
    }
    // Backward from the backedges, within the forward set.
    let mut predecessors = HashMap::<u32, smallvec::SmallVec<[u32; 2]>>::default();
    for (&pc, succ) in &successors {
        if forward.contains(&pc) {
            for &next in succ {
                predecessors.entry(next).or_default().push(pc);
            }
        }
    }
    let mut body = HashSet::<u32>::default();
    body.insert(header.pc.0);
    let mut pending: Vec<u32> = predecessors.get(&header.pc.0).map(|p| p.to_vec()).unwrap_or_default();
    while let Some(pc) = pending.pop() {
        if !body.insert(pc) {
            continue;
        }
        pending.extend(predecessors.get(&pc).into_iter().flatten().copied());
    }
    Some(body)
}

#[inline]
fn relative_target(next: BytecodePc, encoded_delta: u32) -> BytecodePc {
    let delta = encoded_delta as i32 as i64;
    BytecodePc((next.0 as i64 + delta) as u32)
}

fn deopt_resume(
    function: &BytecodeFunction,
    deopt: u32,
) -> Option<BytecodePc> {
    function
        .chunk
        .deopts
        .iter()
        .find(|point| point.id.0 == deopt)
        .map(|point| point.resume_pc)
}

/// InvokeSpread stores the syntactic method identity, while the explicit arity
/// is known only from the runtime argument List. Resolve that observation to the
/// same concrete MethodSymbol that the baseline handler would select. Metadata is
/// immutable, so this lookup is recording-only; native code guards the List
/// length and method-table epoch before using the specialization.
fn spread_method_for_arity(
    program: &BytecodeProgram,
    base: MethodSymbol,
    arity: usize,
) -> Option<MethodSymbol> {
    if arity > MAX_NAPALM_ARITY {
        return None;
    }
    let signature = program.metadata.method(base)?;
    program
        .metadata
        .methods
        .iter()
        .position(|candidate| {
            candidate.name == signature.name
                && candidate.kind == signature.kind
                && candidate.arity as usize == arity
        })
        .map(|index| MethodSymbol(index as u32))
}

// =============================================================================
// Recorder helpers
// =============================================================================

/// Reactive traces intentionally keep field accesses as precise runtime leaves
/// while allowing surrounding arithmetic/control flow to remain native. Deep
/// computed graphs can therefore contain substantially more leaf boundaries than
/// ordinary traces without falling back to baseline dispatch for the whole body.
const MAX_RUNTIME_LEAF_OPS_PER_TRACE: usize = 64;
/// GC-capable same-frame helpers are slightly more expensive but can still be
/// profitable inside collection-heavy traces because they preserve register SSA.
const MAX_RUNTIME_GC_LEAF_OPS_PER_TRACE: usize = 16;

struct TraceRecorder<'a> {
    options: &'a TracingJitOptions,
    trace_id: TraceId,
    anchor: TraceLocation,
    /// Functions owning loop traces, `true` when one does real work per entry.
    /// A call to such a function must not be buried inside this trace: callees
    /// of a native RuntimeCall run in the interpreter with the tracing manager
    /// checked out, so their own loops could never enter native code again.
    /// `false` means the loop has no profile yet (decide on a later attempt).
    native_loop_functions: SmallMap<FuncId, bool>,
    /// Root loops: the PCs of the natural loop (see `static_loop_body`).
    loop_body: Option<HashSet<u32>>,
}

#[derive(Clone, Copy)]
enum RecordingMode {
    RootLoop,
    Entry,
    Side { close_at: TraceLocation, link_to: TraceId },
}

impl<'a> TraceRecorder<'a> {
    fn new(
        options: &'a TracingJitOptions,
        trace_id: TraceId,
        anchor: TraceLocation,
    ) -> Self {
        Self {
            options,
            trace_id,
            anchor,
            native_loop_functions: SmallMap::default(),
            loop_body: None,
        }
    }

    fn with_loop_body(mut self, loop_body: Option<HashSet<u32>>) -> Self {
        self.loop_body = loop_body;
        self
    }

    fn with_native_loop_functions(mut self, functions: SmallMap<FuncId, bool>) -> Self {
        self.native_loop_functions = functions;
        self
    }

    /// The bytecode callee a call site currently resolves to, when cheaply known.
    fn observed_callee<R: TraceRuntime>(&self, runtime: &R, op: &RecordedOp) -> Option<FuncId> {
        match op.opcode {
            Opcode::CallDirect => Some(FuncId(op.x)),
            Opcode::Invoke => {
                let receiver = runtime.trace_read_slot(FrameSlot::General(Reg(op.b))).ok()?;
                runtime.trace_inline_target(op.location.function, op.x, receiver).map(|(callee, _)| callee)
                    // `f(x)` on a closure value is Invoke("call") resolving to Fn.call.
                    .or_else(|| runtime.trace_invoke_closure_target(op.location.function, op.x, receiver))
            }
            Opcode::CallClosure => {
                let closure = runtime.trace_read_slot(FrameSlot::General(Reg(op.b))).ok()?;
                runtime.trace_closure_target(closure)
            }
            _ => None,
        }
    }

    fn read_gpr(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        reg: u8,
        ty: TraceType,
        rep: TraceRep,
    ) -> Result<TraceValueId, RecordingAbort> {
        self.read_slot(builder, FrameSlot::General(Reg(reg)), ty, rep)
    }

    fn read_slot(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        slot: FrameSlot,
        ty: TraceType,
        rep: TraceRep,
    ) -> Result<TraceValueId, RecordingAbort> {
        if let Some(existing) = builder.slot_value(slot) {
            let canonical = builder.trace().canonical_value(existing);
            let (current_ty, current_rep, current_origin) = {
                let current = builder.trace().value(canonical).unwrap();
                (current.ty, current.rep, current.origin.clone())
            };

            if current_rep == rep
                && (current_ty == ty
                    || current_ty == TraceType::Any
                    || ty == TraceType::Any)
            {
                // Refine a still-generic entry value once an opcode tells us the
                // physical representation.
                if current_ty == TraceType::Any && ty != TraceType::Any {
                    let value = builder.trace_mut().value_mut(canonical).unwrap();
                    value.ty = ty;
                    value.rep = rep;
                }
                return Ok(existing);
            }

            // Entry values created through a bit-preserving Move may start as
            // Any/Tagged. If no opcode has specialized them yet, refine in-place.
            if matches!(
                current_origin,
                TraceValueOrigin::EntrySlot { .. }
            ) && current_ty == TraceType::Any
            {
                let value = builder.trace_mut().value_mut(canonical).unwrap();
                value.ty = ty;
                value.rep = rep;
                return Ok(existing);
            }

            // Register moves preserve physical bits, including internal i32/f64
            // words. A representation bridge must not numerically box them.
            return Ok(builder.emit1(TraceInst::Reinterpret { value: existing }, ty, rep));
        }

        Ok(builder.read_slot(slot, ty, rep))
    }

    fn write_gpr(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        reg: u8,
        value: TraceValueId,
    ) {
        builder.write_slot(FrameSlot::General(Reg(reg)), value);
    }

    fn semantic_trace_layout(ty: &Type) -> (TraceType, TraceRep) {
        match ty {
            Type::Null => (TraceType::Null, TraceRep::Tagged),
            Type::Bool => (TraceType::Bool, TraceRep::Tagged),
            Type::Num => (TraceType::Num, TraceRep::Tagged),
            Type::Int32 => (TraceType::Int32, TraceRep::Int32),
            Type::F64 => (TraceType::F64, TraceRep::F64),
            _ => (TraceType::Any, TraceRep::Tagged),
        }
    }

    fn semantic_heap_kind(ty: &Type) -> Option<TraceHeapObjectKind> {
        match ty {
            Type::String => Some(TraceHeapObjectKind::String),
            Type::List(_) => Some(TraceHeapObjectKind::List),
            Type::Map | Type::Interface(_) | Type::Record(_) => Some(TraceHeapObjectKind::Map),
            Type::Cell(_) => Some(TraceHeapObjectKind::Cell),
            Type::Range => Some(TraceHeapObjectKind::Range),
            Type::Closure(_) => Some(TraceHeapObjectKind::Closure),
            Type::Fiber => Some(TraceHeapObjectKind::Fiber),
            Type::Module => Some(TraceHeapObjectKind::Module),
            Type::Class(_) => Some(TraceHeapObjectKind::Class),
            Type::Instance(_) => Some(TraceHeapObjectKind::Instance),
            Type::Foreign(_) => Some(TraceHeapObjectKind::Foreign),
            _ => None,
        }
    }

    fn trace_value_proves_type(
        &self,
        builder: &crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        expected: &Type,
    ) -> bool {
        if matches!(expected, Type::Top) {
            return true;
        }
        let Some(proven) = builder.proven_type(value) else {
            return false;
        };
        expected.accepts(proven) || expected == proven
    }

    #[inline]
    fn semantic_type_definitely_non_null(ty: &Type) -> bool {
        match ty {
            Type::Top | Type::Null | Type::RawPtr => false,
            Type::Union(types) => !types.is_empty()
                && types.iter().all(Self::semantic_type_definitely_non_null),
            Type::Bottom => true,
            _ => true,
        }
    }

    #[inline]
    fn class_set_is_subset(actual: &crate::napalm_ir::ClassSet, expected: &crate::napalm_ir::ClassSet) -> bool {
        expected.is_unknown()
            || (!actual.is_unknown()
                && actual.as_slice().iter().all(|class| expected.contains(*class)))
    }

    fn intersect_class_sets(
        left: &crate::napalm_ir::ClassSet,
        right: &crate::napalm_ir::ClassSet,
    ) -> crate::napalm_ir::ClassSet {
        if left.is_unknown() {
            return right.clone();
        }
        if right.is_unknown() {
            return left.clone();
        }
        crate::napalm_ir::ClassSet::from_iter(
            left.as_slice().iter().copied().filter(|class| right.contains(*class)),
        )
    }

    fn semantic_type_proves_class(
        ty: &Type,
        expected: &crate::napalm_ir::ClassSet,
    ) -> bool {
        match ty {
            Type::Instance(actual) | Type::Class(actual) => {
                Self::class_set_is_subset(actual, expected)
            }
            Type::Foreign(Some(class)) => expected.is_unknown() || expected.contains(*class),
            Type::Union(types) => !types.is_empty()
                && types.iter().all(|ty| Self::semantic_type_proves_class(ty, expected)),
            _ => false,
        }
    }

    fn refined_class_type(
        prior: Option<&Type>,
        expected: &crate::napalm_ir::ClassSet,
        kind: Option<TraceHeapObjectKind>,
    ) -> Option<Type> {
        let refined_set = |actual: &crate::napalm_ir::ClassSet| {
            let intersection = Self::intersect_class_sets(actual, expected);
            if !actual.is_unknown() && !expected.is_unknown() && intersection.is_unknown() {
                // A disjoint prior proof and a successful physical class guard
                // cannot both be reachable. Keep the guard's conservative fact
                // instead of encoding the empty intersection as ClassSet::unknown.
                expected.clone()
            } else {
                intersection
            }
        };

        match prior {
            Some(Type::Instance(actual)) => Some(Type::Instance(refined_set(actual))),
            Some(Type::Class(actual)) => Some(Type::Class(refined_set(actual))),
            Some(Type::Foreign(Some(class))) if expected.is_unknown() || expected.contains(*class) => {
                Some(Type::Foreign(Some(*class)))
            }
            _ => match kind {
                Some(TraceHeapObjectKind::Instance) => Some(Type::Instance(expected.clone())),
                Some(TraceHeapObjectKind::Class) => Some(Type::Class(expected.clone())),
                Some(TraceHeapObjectKind::Foreign) if expected.as_slice().len() == 1 => {
                    Some(Type::Foreign(Some(expected.as_slice()[0])))
                }
                Some(TraceHeapObjectKind::Foreign) => Some(Type::Foreign(None)),
                _ => None,
            },
        }
    }

    fn guard_store_value(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        expected: &Type,
        pc: BytecodePc,
    ) -> Option<TraceValueId> {
        if self.trace_value_proves_type(builder, value, expected) {
            return Some(value);
        }
        let exit = builder.add_side_exit(ExitReason::GuardValue, pc);
        match expected {
            Type::Null | Type::Bool | Type::Num => {
                let (trace_ty, _) = Self::semantic_trace_layout(expected);
                let guarded = builder.emit1(
                    TraceInst::GuardType { value, expected: trace_ty, exit },
                    trace_ty,
                    TraceRep::Tagged,
                );
                builder.set_proven_type(guarded, expected.clone());
                Some(guarded)
            }
            Type::String
            | Type::List(None)
            | Type::Map
            | Type::Range
            | Type::Closure(None)
            | Type::Fiber
            | Type::Module
            | Type::Foreign(None) => {
                let kind = Self::semantic_heap_kind(expected)?;
                let _ = self.guard_heap_object(builder, value, kind, exit);
                builder.set_proven_type(value, expected.clone());
                Some(value)
            }
            Type::Class(classes) if classes.is_unknown() => {
                let _ = self.guard_heap_object(builder, value, TraceHeapObjectKind::Class, exit);
                builder.set_proven_type(value, expected.clone());
                Some(value)
            }
            Type::Instance(classes) if classes.is_unknown() => {
                let _ = self.guard_heap_object(builder, value, TraceHeapObjectKind::Instance, exit);
                builder.set_proven_type(value, expected.clone());
                Some(value)
            }
            // Structural contracts, typed containers, exact class/closure/foreign
            // identities and unions need the baseline checker unless already
            // proven by a typed slot or a previous guard.
            _ => None,
        }
    }

    #[inline]
    fn guard_heap_object(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        kind: TraceHeapObjectKind,
        exit: SideExitId,
    ) -> TraceValueId {
        let pointer = builder.emit1(
            TraceInst::GuardHeapObject { value, kind, exit },
            TraceType::Any,
            TraceRep::RawPtr,
        );
        let proven = match kind {
            TraceHeapObjectKind::String => Some(Type::String),
            TraceHeapObjectKind::List => Some(Type::List(None)),
            TraceHeapObjectKind::Map => Some(Type::Map),
            TraceHeapObjectKind::Cell => Some(Type::Cell(Box::new(Type::Top))),
            TraceHeapObjectKind::Instance => Some(Type::Instance(crate::napalm_ir::ClassSet::new())),
            TraceHeapObjectKind::Range => Some(Type::Range),
            TraceHeapObjectKind::Closure => Some(Type::Closure(None)),
            TraceHeapObjectKind::Fiber => Some(Type::Fiber),
            TraceHeapObjectKind::Module => Some(Type::Module),
            TraceHeapObjectKind::Class => Some(Type::Class(crate::napalm_ir::ClassSet::new())),
            TraceHeapObjectKind::Foreign => Some(Type::Foreign(None)),
            TraceHeapObjectKind::Promise => None,
        };
        if let Some(proven) = proven {
            // A physical heap-kind guard is usually broader than the semantic
            // fact already attached to a typed slot (Record/Interface, List<T>,
            // exact class, ...). Never erase that stronger proof merely because
            // an access also validated the underlying heap representation.
            let preserve_existing = builder
                .proven_type(value)
                .is_some_and(|existing| proven.accepts(existing));
            if !preserve_existing {
                builder.set_proven_type(value, proven);
            }
        }
        pointer
    }

    fn tagged_bool(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        condition: TraceValueId,
    ) -> TraceValueId {
        let t = builder.constant(TraceConstant::Bool(true));
        let f = builder.constant(TraceConstant::Bool(false));
        builder.emit1(
            TraceInst::Select {
                condition,
                if_true: t,
                if_false: f,
            },
            TraceType::Bool,
            TraceRep::Tagged,
        )
    }

    /// Recover the raw 0/1 comparison feeding a tagged Boolean produced by
    /// `tagged_bool`. Branch guards can use that value directly instead of
    /// re-decoding the NaN-boxed true/false representation.
    fn raw_recorded_bool(
        &self,
        builder: &crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
    ) -> Option<TraceValueId> {
        let trace = builder.trace();
        let value = trace.canonical_value(value);
        let node = match &trace.value(value)?.origin {
            TraceValueOrigin::InstResult { node } => *node,
            _ => return None,
        };
        let TraceInst::Select {
            condition,
            if_true,
            if_false,
        } = &trace.nodes.get(node)?.kind
        else {
            return None;
        };
        let condition = *condition;
        let if_true = *if_true;
        let if_false = *if_false;

        let is_bool_constant = |id: TraceValueId, expected: bool| {
            let id = trace.canonical_value(id);
            matches!(
                trace.value(id).map(|value| &value.origin),
                Some(TraceValueOrigin::Constant(TraceConstant::Bool(actual))) if *actual == expected
            )
        };

        if is_bool_constant(if_true, true) && is_bool_constant(if_false, false) {
            Some(trace.canonical_value(condition))
        } else {
            None
        }
    }

    fn num_to_f64_guard(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        resume: BytecodePc,
    ) -> TraceValueId {
        let exit = builder.add_side_exit(ExitReason::GuardNumber, resume);
        builder.emit1(
            TraceInst::GuardF64 { value, exit },
            TraceType::F64,
            TraceRep::F64,
        )
    }

    fn num_to_i32_guard(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        resume: BytecodePc,
    ) -> TraceValueId {
        let exit = builder.add_side_exit(ExitReason::GuardInteger, resume);
        builder.emit1(
            TraceInst::GuardInt32 { value, exit },
            TraceType::Int32,
            TraceRep::Int32,
        )
    }

    fn num_to_u32_guard(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        value: TraceValueId,
        resume: BytecodePc,
    ) -> TraceValueId {
        let exit = builder.add_side_exit(ExitReason::GuardUnsignedInteger, resume);
        builder.emit1(
            TraceInst::GuardUInt32 { value, exit },
            TraceType::UInt32,
            TraceRep::UInt32,
        )
    }

    /// Trace through a VM operation that is guaranteed by the bytecode contract
    /// to neither GC nor change frames. Dirty architectural registers are committed
    /// for precise exceptional state, but successful execution keeps unrelated SSA
    /// values alive across the helper call.
    fn runtime_leaf(
        &self,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        outputs: &[(Reg, TraceType, TraceRep)],
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode.may_gc() {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        let used = builder
            .trace()
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
            .count();
        if used >= MAX_RUNTIME_LEAF_OPS_PER_TRACE {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        builder.runtime_leaf(op.location, op.next_pc);
        for &(reg, ty, rep) in outputs {
            builder.reload_slot_after_runtime(FrameSlot::General(reg), ty, rep);
        }

        // Treat the recorded execution as a runtime step as well. On the hot
        // successful path it must advance to `next_pc`; if the opcode throws,
        // deoptimizes or otherwise changes control flow while recording, the
        // recorder ends the trace cleanly instead of reporting a path mismatch.
        Ok(ExpectedStep::Runtime { terminal: false })
    }

    /// Same-frame runtime boundary for an opcode that may allocate/collect but
    /// cannot switch frames or fibers. Unlike the generic full Runtime fallback,
    /// unaffected architectural registers stay in SSA/native registers. The
    /// Runtime node still acts as a complete heap/memory epoch, so no stale list,
    /// map or object-address proof can cross the call.
    fn runtime_gc_leaf(
        &self,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        outputs: &[(Reg, TraceType, TraceRep)],
    ) -> Result<ExpectedStep, RecordingAbort> {
        if !op.opcode.may_gc() {
            return self.runtime_leaf(op, builder, outputs);
        }

        let used = builder
            .trace()
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
            .count();
        if used >= MAX_RUNTIME_GC_LEAF_OPS_PER_TRACE {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        builder.runtime_gc_leaf(op.location, op.next_pc);
        for &(reg, ty, rep) in outputs {
            builder.reload_slot_after_runtime(FrameSlot::General(reg), ty, rep);
        }
        Ok(ExpectedStep::Runtime { terminal: false })
    }

    /// Allocate the object of a literal/instance-shell bytecode inside the
    /// trace (`TraceInst::NewObject`): no runtime boundary, so surrounding SSA
    /// and loop phis survive, and allocation sinking can remove it entirely.
    /// Returns the allocated value; `None` when the runtime cannot describe the
    /// object's layout (the caller keeps the factory/runtime path).
    fn emit_new_object<R: TraceRuntime>(
        &self,
        runtime: &R,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        exit: Option<SideExitId>,
    ) -> Result<Option<TraceValueId>, RecordingAbort> {
        let Some(layout) = runtime.trace_object_layout(op.location) else { return Ok(None) };
        if !layout.operand_slots.is_empty() && layout.operand_slots.len() != op.args.len() {
            return Ok(None);
        }
        let null = builder.constant(TraceConstant::Null);
        let mut fields = vec![null; layout.kind.slots()];
        // Source order: a duplicate key keeps its last value.
        for (&slot, reg) in layout.operand_slots.iter().zip(&op.args) {
            let value = self.read_gpr(builder, reg.0, TraceType::Any, TraceRep::Tagged)?;
            *fields.get_mut(slot as usize).ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))? = value;
        }
        let exit = exit.unwrap_or_else(|| builder.add_side_exit(ExitReason::GuardValue, op.location.pc));
        let object = builder.emit1(
            TraceInst::NewObject { kind: layout.kind, fields, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );
        Ok(Some(object))
    }

    /// Literal factories (`{a, b}`, empty and shape objects) as `NewObject`.
    fn record_new_object<R: TraceRuntime>(
        &self,
        runtime: &R,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<Option<ExpectedStep>, RecordingAbort> {
        if !self.options.trace_allocation || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0 {
            return Ok(None);
        }
        let Some(object) = self.emit_new_object(runtime, op, builder, None)? else { return Ok(None) };
        self.write_gpr(builder, op.a, object);
        Ok(Some(ExpectedStep::Exact(TraceLocation::new(op.location.function, op.next_pc))))
    }

    /// NewClassInstance as *allocation + inlined constructor*. The descriptor
    /// fixes the exact class, hence its complete (relocated) field layout and
    /// field contracts. The allocation is one native-factory runtime leaf that
    /// leaves the VM at this PC with A = the null-initialized instance; the
    /// constructor body is then inlined against that fresh instance, its field
    /// initializers becoming stores at known slots (no class guard, no lookup).
    /// Every inlined guard replays this PC, which re-executes the complete
    /// allocate-and-construct opcode in the VM (the unpublished trace instance
    /// is simply dropped). `Ok(None)` restores the builder: the caller emits the
    /// authoritative allocate-and-construct RuntimeCall instead.
    fn record_new_class_instance<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        function: &BytecodeFunction,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<Option<ExpectedStep>, RecordingAbort> {
        let Some(crate::napalm_bytecode::SpecializedDescriptor::Instance { class, constructor }) =
            function.chunk.specializations.get(op.x as usize)
        else { return Ok(None); };
        let Some(class_key) = runtime.trace_instance_class(*class) else { return Ok(None); };
        // The destination is written by the allocation, before the constructor
        // reads its arguments: an aliased argument register cannot be split.
        if op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.location.pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.args.len() != op.c as usize
            || op.args.contains(&Reg(op.a))
        {
            return Ok(None);
        }
        let checkpoint = builder.clone();
        // Trace-allocated shell (sinkable, no runtime boundary): any failure,
        // including the allocation's own TLAB exit, replays this PC.
        let native = if self.options.trace_allocation {
            self.emit_new_object(runtime, op, builder, None)?
        } else {
            None
        };
        if native.is_none() {
            let used = builder.trace().nodes.iter()
                .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
                .count();
            if used >= MAX_RUNTIME_GC_LEAF_OPS_PER_TRACE {
                return Ok(None);
            }
        }

        let Some(constructor) = *constructor else {
            if let Some(instance) = native {
                self.write_gpr(builder, op.a, instance);
                return Ok(Some(ExpectedStep::Exact(TraceLocation::new(op.location.function, op.next_pc))));
            }
            // No constructor: the factory leaf completes the opcode.
            builder.runtime_gc_leaf(op.location, BytecodePc(op.next_pc.0 | TRACE_RUNTIME_MODE_OBJECT_FACTORY));
            builder.reload_slot_after_runtime(FrameSlot::General(Reg(op.a)), TraceType::Any, TraceRep::Tagged);
            return Ok(Some(ExpectedStep::Runtime { terminal: false }));
        };

        let instance = match native {
            Some(instance) => {
                self.write_gpr(builder, op.a, instance);
                instance
            }
            None => {
                // Allocate-only: continuation == this PC (the VM does not advance).
                builder.runtime_gc_leaf(op.location, BytecodePc(op.location.pc.0 | TRACE_RUNTIME_MODE_OBJECT_FACTORY));
                builder.reload_slot_after_runtime(FrameSlot::General(Reg(op.a)), TraceType::Any, TraceRep::Tagged)
            }
        };

        let mut call = op.clone();
        call.opcode = Opcode::CallDirect;
        call.x = constructor.0;
        call.args = std::iter::once(Reg(op.a)).chain(op.args.iter().copied()).collect();
        call.c = call.args.len() as u8;
        match self.inline_constructor_call(runtime, program, &call, builder, class_key) {
            Ok(step @ ExpectedStep::Inlined { .. }) => {
                // The constructor's return value is discarded: A keeps the instance.
                self.write_gpr(builder, op.a, instance);
                Ok(Some(step))
            }
            Ok(_)
            | Err(RecordingAbort::UnsupportedCall
                | RecordingAbort::UnsupportedOpcode(_)
                | RecordingAbort::UnsupportedConstant
                | RecordingAbort::RepresentationConflict) => {
                *builder = checkpoint;
                Ok(None)
            }
            Err(error) => Err(error),
        }
    }

    /// Same synchronization contract as runtime_gc_leaf, but the compiled trace
    /// asks execute_trace_runtime for a dedicated helper instead of redispatching
    /// the original bytecode opcode. The recording run still executes baseline
    /// bytecode so path validation remains unchanged.
    fn runtime_gc_specialized(
        &self,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        mode_flag: u32,
        outputs: &[(Reg, TraceType, TraceRep)],
    ) -> Result<ExpectedStep, RecordingAbort> {
        if !op.opcode.may_gc()
            || !matches!(
                mode_flag,
                TRACE_RUNTIME_MODE_LIST_SPREAD
                    | TRACE_RUNTIME_MODE_MAP_SPREAD
                    | TRACE_RUNTIME_MODE_LIST_REST
                    | TRACE_RUNTIME_MODE_MAP_REST
                    | TRACE_RUNTIME_MODE_LIST_APPEND
                    | TRACE_RUNTIME_MODE_LIST_INSERT
                    | TRACE_RUNTIME_MODE_MAP_SET
                    | TRACE_RUNTIME_MODE_OBJECT_FACTORY
            )
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
        {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        let used = builder
            .trace()
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
            .count();
        if used >= MAX_RUNTIME_GC_LEAF_OPS_PER_TRACE {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        builder.runtime_gc_leaf(
            op.location,
            BytecodePc(op.next_pc.0 | mode_flag),
        );
        for &(reg, ty, rep) in outputs {
            builder.reload_slot_after_runtime(FrameSlot::General(reg), ty, rep);
        }
        Ok(ExpectedStep::Runtime { terminal: false })
    }

    /// Fuse a prepared AllocMap + MapSet small object literal into one generated
    /// runtime boundary. Recording still executes every original bytecode, so the
    /// optimization cannot hide an interpreter/JIT semantic mismatch.
    fn runtime_gc_small_map_literal(
        &self,
        op: &RecordedOp,
        info: SmallMapLiteralTraceInfo,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::AllocMap
            || info.field_count == 0
            || info.field_count > 4
            || info.continuation.0 & TRACE_RUNTIME_MODE_MASK != 0
        {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        let used = builder
            .trace()
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
            .count();
        if used >= MAX_RUNTIME_GC_LEAF_OPS_PER_TRACE {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        builder.runtime_gc_leaf(
            op.location,
            BytecodePc(info.continuation.0 | TRACE_RUNTIME_MODE_SMALL_MAP_LITERAL),
        );
        builder.reload_slot_after_runtime(
            FrameSlot::General(Reg(op.a)),
            TraceType::Any,
            TraceRep::Tagged,
        );
        Ok(ExpectedStep::RuntimeFused {
            next: TraceLocation::new(op.location.function, info.continuation),
            bytecodes: info.field_count as usize + 1,
        })
    }

    /// Non-GC counterpart of runtime_gc_specialized. This is useful for
    /// container mutations that require Rust Vec/hash-map bookkeeping but never
    /// allocate through the Napalm collector. The trace skips opcode redispatch
    /// while preserving unrelated SSA and precise non-GC leaf semantics.
    fn runtime_leaf_specialized(
        &self,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        mode_flag: u32,
        outputs: &[(Reg, TraceType, TraceRep)],
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode.may_gc()
            || !matches!(
                mode_flag,
                TRACE_RUNTIME_MODE_LIST_REMOVE
                    | TRACE_RUNTIME_MODE_MAP_REMOVE
                    | TRACE_RUNTIME_MODE_MAP_GET
            )
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
        {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        let used = builder
            .trace()
            .nodes
            .iter()
            .filter(|node| matches!(node.kind, TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. }))
            .count();
        if used >= MAX_RUNTIME_LEAF_OPS_PER_TRACE {
            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
        }

        builder.runtime_leaf(op.location, BytecodePc(op.next_pc.0 | mode_flag));
        for &(reg, ty, rep) in outputs {
            builder.reload_slot_after_runtime(FrameSlot::General(reg), ty, rep);
        }
        Ok(ExpectedStep::Runtime { terminal: false })
    }

    fn record_map_property_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        function: &BytecodeFunction,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        if op.opcode != Opcode::Invoke || op.c > 1 {
            return Ok(false);
        }
        let Some(descriptor) = function.chunk.inline_caches.get(op.x as usize) else {
            return Ok(false);
        };
        if descriptor.home_class.is_some() {
            return Ok(false);
        }
        let Some(signature) = program.metadata.method(descriptor.method) else {
            return Ok(false);
        };
        // `o.name` (getter, arity 0) or `o.name = value` (setter, arity 1).
        let setter = match (signature.kind, signature.arity, op.c) {
            (MethodKind::Getter, 0, 0) => false,
            (MethodKind::Setter, 1, 1) if op.args.len() == 1 && !runtime.trace_reactive_tracking_active() => true,
            _ => return Ok(false),
        };

        let map_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let Some(access) = runtime.trace_map_property_access(
            op.location.function,
            op.x,
            map_word,
        ) else {
            return Ok(false);
        };
        if setter && (access.readonly || access.write_runtime_checked) {
            return Ok(false);
        }

        let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let stored = if setter {
            let value = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
            match &access.write_type {
                // The slot contract is checked before any effect; a failure
                // replays the original Invoke, which reports the type error.
                Some(expected) => match self.guard_store_value(builder, value, expected, op.location.pc) {
                    Some(value) => Some(value),
                    None => return Ok(false),
                },
                None => Some(value),
            }
        } else {
            None
        };
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });
        let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
        // Interned strings are stable heap words; a raw String constant cannot
        // be lowered by the native backends.
        let key_word = runtime
            .trace_materialize_constant(TraceConstant::String(signature.name))
            .map_err(|_| RecordingAbort::UnsupportedConstant)?;
        let key = builder.constant(TraceConstant::StableTagged(key_word.0));
        if let Some(value) = stored {
            // Same effect as MapPropertySet on an existing slot: no structural
            // transition, the slot contract was guarded above, and the
            // backend's shaped store carries the write barrier. The Invoke
            // result is the assigned value.
            builder.emit0(TraceInst::HeapMapSetShaped {
                map,
                key,
                value,
                expected_key: access.key_bytes,
                shape: access.shape,
                slot: access.slot as u32,
                exit,
            });
            self.write_gpr(builder, op.a, value);
            return Ok(true);
        }
        let field_type = access.read_type.clone().unwrap_or(Type::Top);
        let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
        let result = builder.emit1(
            TraceInst::HeapMapGetShaped {
                map,
                key,
                expected_key: access.key_bytes,
                shape: access.shape,
                slot: access.slot as u32,
                exit,
            },
            trace_ty,
            trace_rep,
        );
        if !matches!(field_type, Type::Top) {
            builder.set_proven_type(result, field_type);
        }
        self.write_gpr(builder, op.a, result);
        Ok(true)
    }

    /// Native fast path for stock String Invokes on ASCII receivers:
    ///
    /// * `s[i]` -> `HeapStringAsciiCodePointAt` + a read of the VM's shared
    ///   one-character String List at that code point. This is exactly the
    ///   value stock `[]` returns (it hands out the same shared Strings), with
    ///   the same negative-index normalization; non-ASCII receivers and
    ///   out-of-range indices replay the original Invoke (which yields null).
    /// * `c == d` / `c != d` where both sides are such characters from this
    ///   trace -> integer comparison of their code points (stock String `==`
    ///   compares bytes, and one ASCII byte is one code point).
    fn record_string_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        if op.opcode != Opcode::Invoke || op.c != 1 || op.args.len() != 1 {
            return Ok(false);
        }
        let Some(method) = runtime.trace_standard_string_method(op.location.function, op.x) else {
            return Ok(false);
        };
        let Some(table_word) = runtime.trace_ascii_char_table() else {
            return Ok(false);
        };
        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        if runtime.trace_heap_object_kind(receiver_word) != Some(TraceHeapObjectKind::String) {
            return Ok(false);
        }
        // The code point behind a value produced by the Subscript path below.
        let code_point_of = |builder: &crate::napalm_trace_ir::TraceBuilder, value: TraceValueId| {
            let trace = builder.trace();
            let value = trace.canonical_value(value);
            let TraceValueOrigin::InstResult { node } = trace.value(value)?.origin else { return None };
            let TraceInst::HeapListGet { list, index, .. } = trace.nodes.get(node)?.kind else { return None };
            matches!(
                trace.value(trace.canonical_value(list))?.origin,
                TraceValueOrigin::Constant(TraceConstant::StableTagged(bits)) if bits == table_word.0
            )
            .then_some(index)
        };

        match method {
            TraceStringMethod::Subscript => {
                if !runtime.trace_string_is_ascii(receiver_word) {
                    return Ok(false);
                }
                let index_word = runtime
                    .trace_read_slot(FrameSlot::General(op.args[0]))
                    .map_err(|_| RecordingAbort::UnsupportedCall)?;
                if word_exact_i32(index_word).is_none() {
                    return Ok(false);
                }
                let string = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let index = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                builder.emit0(TraceInst::GuardMethodEpoch {
                    expected: runtime.trace_method_epoch(),
                    exit,
                });
                let index = builder.emit1(TraceInst::GuardInt32 { value: index, exit }, TraceType::Int32, TraceRep::Int32);
                let string = self.guard_heap_object(builder, string, TraceHeapObjectKind::String, exit);
                let code_point = builder.emit1(
                    TraceInst::HeapStringAsciiCodePointAt { string, index, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                let table = builder.constant(TraceConstant::StableTagged(table_word.0));
                let character = builder.emit1(
                    TraceInst::HeapListGet { list: table, index: code_point, exit },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                builder.set_proven_type(character, Type::String);
                self.write_gpr(builder, op.a, character);
                Ok(true)
            }
            TraceStringMethod::Eq | TraceStringMethod::Ne => {
                let lhs = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let rhs = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                let (Some(lhs), Some(rhs)) = (code_point_of(builder, lhs), code_point_of(builder, rhs)) else {
                    return Ok(false);
                };
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                builder.emit0(TraceInst::GuardMethodEpoch {
                    expected: runtime.trace_method_epoch(),
                    exit,
                });
                let op_kind = if method == TraceStringMethod::Eq { CmpKind::Eq } else { CmpKind::Ne };
                let condition = builder.emit1(
                    TraceInst::IntCompare { op: op_kind, lhs, rhs },
                    TraceType::Bool,
                    TraceRep::Bool,
                );
                let boxed = self.tagged_bool(builder, condition);
                self.write_gpr(builder, op.a, boxed);
                Ok(true)
            }
        }
    }

    /// Native fast path for reading a `computed` property whose cached value is
    /// current. The instance keeps the value and the reactive epoch at which
    /// it was validated in two hidden slots, so a hit is two field loads and
    /// one compare against the VM's hit epoch (which no field matches while
    /// dependencies are being collected). Speculated only for a read that hits
    /// while recording; any guard replays the original Invoke, which revalidates
    /// or recomputes.
    fn record_computed_hit<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        // Dynamic dispatch (Invoke) guards the receiver classes that resolve to
        // the getter; a statically devirtualized read (CallDirect, receiver as
        // the only source) already names it.
        let (receiver_reg, target, classes) = match op.opcode {
            Opcode::Invoke if op.c == 0 && op.args.is_empty() => {
                let Ok(receiver_word) = runtime.trace_read_slot(FrameSlot::General(Reg(op.b))) else {
                    return Ok(false);
                };
                let Some((target, classes)) =
                    runtime.trace_inline_target(op.location.function, op.x, receiver_word)
                else {
                    return Ok(false);
                };
                if classes.is_empty() {
                    return Ok(false);
                }
                (Reg(op.b), target, Some(classes))
            }
            Opcode::CallDirect if op.args.len() == 1 => (op.args[0], FuncId(op.x), None),
            _ => return Ok(false),
        };
        let reactive = program.function(target).is_some_and(|callee| {
            callee.memoization.is_reactive()
                && callee.frame.return_kind == RegisterKind::Value
                && crate::napalm_bytecode::function_kind_uses_this(callee.kind)
                && callee.arity == 0
        });
        if !reactive {
            return Ok(false);
        }
        let Ok(receiver_word) = runtime.trace_read_slot(FrameSlot::General(receiver_reg)) else {
            return Ok(false);
        };
        let Some((cache_slot, epoch_address)) = runtime.trace_computed_hit(target, receiver_word) else {
            if jit_events_enabled() {
                eprintln!(
                    "[napalm-jit] computed read at {:?}:{} is not current while recording; keeping the call",
                    op.location.function, op.location.pc.0
                );
            }
            return Ok(false);
        };

        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        let mut receiver = self.read_gpr(builder, receiver_reg.0, TraceType::Any, TraceRep::Tagged)?;
        if let Some(classes) = classes {
            builder.emit0(TraceInst::GuardMethodEpoch {
                expected: runtime.trace_method_epoch(),
                exit,
            });
            receiver = builder.emit1(
                TraceInst::GuardClass { value: receiver, classes, exit },
                TraceType::Any,
                TraceRep::Tagged,
            );
        }
        let object = self.guard_heap_object(builder, receiver, TraceHeapObjectKind::Instance, exit);
        let validated = builder.emit1(
            TraceInst::HeapLoadField { object, slot: cache_slot + 1, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );
        let current = builder.emit1(
            TraceInst::LoadAbsoluteValue { address: epoch_address as u64 },
            TraceType::Any,
            TraceRep::Tagged,
        );
        builder.emit0(TraceInst::GuardEq { lhs: validated, rhs: current, exit });
        let cached = builder.emit1(
            TraceInst::HeapLoadField { object, slot: cache_slot, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );
        self.write_gpr(builder, op.a, cached);
        builder.trace_mut().stats.devirtualized_calls += 1;
        Ok(true)
    }

    /// Native fast path for the stock `list.length` and `list[i]` Invokes. Every
    /// guard replays the original Invoke, so negative/out-of-range/fractional
    /// indices, ranges and rebound methods keep their baseline semantics. A
    /// statically typed `List<T>` receiver also proves the element type `T`
    /// (the list carries a persistent element contract).
    fn record_list_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        if op.opcode != Opcode::Invoke || runtime.trace_reactive_tracking_active() {
            return Ok(false);
        }
        let Some(method) = runtime.trace_standard_list_method(op.location.function, op.x) else {
            return Ok(false);
        };
        let arity = match method {
            TraceListMethod::Length => 0,
            TraceListMethod::Subscript | TraceListMethod::Push | TraceListMethod::Add
            | TraceListMethod::Iterate => 1,
            TraceListMethod::SubscriptSet => 2,
        };
        if op.c as usize != arity || op.args.len() != arity {
            return Ok(false);
        }
        // Validate every observation before emitting anything.
        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let Some(length) = runtime.trace_list_len(receiver_word) else {
            return Ok(false);
        };
        // Stores need a contract-free List or a `number[]` receiving a Number.
        let numeric_store = if method == TraceListMethod::SubscriptSet {
            if !runtime.trace_has_contract(receiver_word) {
                false
            } else if runtime.trace_list_numeric(receiver_word) {
                let value_word = runtime
                    .trace_read_slot(FrameSlot::General(op.args[1]))
                    .map_err(|_| RecordingAbort::UnsupportedCall)?;
                if word_num(value_word).is_none() {
                    return Ok(false);
                }
                true
            } else {
                return Ok(false);
            }
        } else {
            false
        };
        if matches!(method, TraceListMethod::Subscript | TraceListMethod::SubscriptSet) {
            let index_word = runtime
                .trace_read_slot(FrameSlot::General(op.args[0]))
                .map_err(|_| RecordingAbort::UnsupportedCall)?;
            let Some(index) = word_num(index_word) else {
                return Ok(false);
            };
            if !(index.fract() == 0.0 && index >= 0.0 && index < length as f64 && index <= i32::MAX as f64) {
                return Ok(false);
            }
        }
        if method == TraceListMethod::Iterate {
            // Only the steady state of `for (x of list)`: an integral iterator
            // whose successor is still in bounds. The first step (null) and the
            // final one (false) keep the Invoke.
            let iterator_word = runtime
                .trace_read_slot(FrameSlot::General(op.args[0]))
                .map_err(|_| RecordingAbort::UnsupportedCall)?;
            let Some(iterator) = word_num(iterator_word) else {
                return Ok(false);
            };
            let next = iterator + 1.0;
            if !(iterator.fract() == 0.0 && next >= 0.0 && next < length as f64 && next <= i32::MAX as f64) {
                return Ok(false);
            }
        }

        let list = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });
        let result = match method {
            TraceListMethod::Length => {
                let length = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                builder.emit1(TraceInst::BoxInt32 { value: length }, TraceType::Num, TraceRep::Tagged)
            }
            TraceListMethod::Subscript => {
                let element_type = match builder.proven_type(list) {
                    Some(Type::List(Some(element))) => (**element).clone(),
                    _ => Type::Top,
                };
                let index = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                let index = builder.emit1(
                    TraceInst::GuardInt32 { value: index, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                let length = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                builder.emit0(TraceInst::GuardBounds { index, length, exit });
                let (trace_ty, trace_rep) = Self::semantic_trace_layout(&element_type);
                let element = builder.emit1(
                    TraceInst::HeapListGet { list, index, exit },
                    trace_ty,
                    trace_rep,
                );
                if !matches!(element_type, Type::Top) {
                    builder.set_proven_type(element, element_type);
                }
                element
            }
            TraceListMethod::SubscriptSet => {
                let index = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                let index = builder.emit1(
                    TraceInst::GuardInt32 { value: index, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                let length = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                builder.emit0(TraceInst::GuardBounds { index, length, exit });
                let value = self.read_gpr(builder, op.args[1].0, TraceType::Any, TraceRep::Tagged)?;
                let value = if numeric_store {
                    // Guards replay the Invoke, which reports any violation.
                    let Some(value) = self.guard_store_value(builder, value, &Type::Num, op.location.pc) else {
                        return Err(RecordingAbort::UnsupportedCall);
                    };
                    value
                } else {
                    value
                };
                builder.emit0(TraceInst::HeapListSet { list, index, value, exit, numeric: numeric_store });
                // `list[i] = value` evaluates to the stored value.
                value
            }
            TraceListMethod::Push => {
                let value = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                builder.emit0(TraceInst::HeapListPush { list, value, exit });
                // `push` evaluates to the new length. Usually it is discarded
                // (`a.push(x)` as a statement): then read nothing. (The read
                // after the push cannot fail: `list` was just proven a List.)
                let result_live = runtime
                    .trace_program()
                    .function(op.location.function)
                    .and_then(|function| function.chunk.live_registers_at(op.next_pc))
                    .is_none_or(|live| live.general_is_live(Reg(op.a)));
                if !result_live {
                    return Ok(true);
                }
                let length = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                builder.emit1(TraceInst::BoxInt32 { value: length }, TraceType::Num, TraceRep::Tagged)
            }
            TraceListMethod::Add => {
                // Napalm-style `add` returns the added element: no length read.
                let value = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                builder.emit0(TraceInst::HeapListPush { list, value, exit });
                value
            }
            TraceListMethod::Iterate => {
                // `iterate(i)` = i + 1 while in bounds. Non-integral or
                // out-of-range iterators (including the final step, which
                // answers false) fail a guard and replay the Invoke. A wrapped
                // i32::MAX + 1 is negative and fails the bounds guard too.
                let iterator = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
                let iterator = builder.emit1(
                    TraceInst::GuardInt32 { value: iterator, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                let one = builder.constant(TraceConstant::Int32(1));
                let next = builder.emit1(
                    TraceInst::IntBinary { op: IntBinOp::Add, lhs: iterator, rhs: one },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                let length = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                builder.emit0(TraceInst::GuardBounds { index: next, length, exit });
                builder.emit1(TraceInst::BoxInt32 { value: next }, TraceType::Num, TraceRep::Tagged)
            }
        };
        self.write_gpr(builder, op.a, result);
        Ok(true)
    }

    /// Native fast path for the stock `map[key]` / `map[key] = value` Invokes on
    /// an existing key of a shaped Map: the same shape+slot access the MapGet /
    /// MapSet opcodes use. Missing keys, dictionary maps, nested subscripts,
    /// read-only or runtime-checked slots and rebound methods keep the Invoke.
    fn record_map_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        if op.opcode != Opcode::Invoke || runtime.trace_reactive_tracking_active() {
            return Ok(false);
        }
        let Some(method) = runtime.trace_standard_map_method(op.location.function, op.x) else {
            return Ok(false);
        };
        let arity = match method {
            TraceMapMethod::Subscript => 1,
            TraceMapMethod::SubscriptSet => 2,
        };
        if op.c as usize != arity || op.args.len() != arity {
            return Ok(false);
        }
        let map_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let key_word = runtime
            .trace_read_slot(FrameSlot::General(op.args[0]))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let Some(access) = runtime.trace_shaped_map_access(map_word, key_word) else {
            return Ok(false);
        };
        if method == TraceMapMethod::SubscriptSet && (access.readonly || access.write_runtime_checked) {
            return Ok(false);
        }

        let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let key = self.read_gpr(builder, op.args[0].0, TraceType::Any, TraceRep::Tagged)?;
        let stored = if method == TraceMapMethod::SubscriptSet {
            let value = self.read_gpr(builder, op.args[1].0, TraceType::Any, TraceRep::Tagged)?;
            match &access.write_type {
                // The slot contract is checked before any effect; a failure
                // replays the original Invoke, which reports the type error.
                Some(expected) => match self.guard_store_value(builder, value, expected, op.location.pc) {
                    Some(value) => Some(value),
                    None => return Ok(false),
                },
                None => Some(value),
            }
        } else {
            None
        };
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });
        let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
        let result = match stored {
            Some(value) => {
                builder.emit0(TraceInst::HeapMapSetShaped {
                    map,
                    key,
                    value,
                    expected_key: access.key_bytes,
                    shape: access.shape,
                    slot: access.slot as u32,
                    exit,
                });
                value
            }
            None => {
                let field_type = access.read_type.clone().unwrap_or(Type::Top);
                let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                let result = builder.emit1(
                    TraceInst::HeapMapGetShaped {
                        map,
                        key,
                        expected_key: access.key_bytes,
                        shape: access.shape,
                        slot: access.slot as u32,
                        exit,
                    },
                    trace_ty,
                    trace_rep,
                );
                if !matches!(field_type, Type::Top) {
                    builder.set_proven_type(result, field_type);
                }
                result
            }
        };
        self.write_gpr(builder, op.a, result);
        Ok(true)
    }

    fn record_num_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        function: &BytecodeFunction,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<bool, RecordingAbort> {
        if op.opcode != Opcode::Invoke {
            return Ok(false);
        }
        if !runtime.trace_standard_numeric_method(op.location.function, op.x) { return Ok(false); }

        let Some(ic) = function.chunk.inline_caches.get(op.x as usize) else {
            return Ok(false);
        };
        let Some(signature) = program.metadata.method(ic.method) else {
            return Ok(false);
        };
        let Some(name) = program.metadata.string(signature.name) else {
            return Ok(false);
        };
        // Arithmetic stays in f64, while Napalm bitwise operators use the exact
        // unsigned-u32 coercion domain. Out-of-domain values side-exit to baseline.
        if !matches!(name, "+" | "-" | "*" | "/" | "%" | "<" | "<=" | ">" | ">=" | "==" | "!="
            | "~" | "&" | "|" | "^" | "<<" | ">>"
            | "abs" | "floor" | "ceil" | "sqrt" | "round" | "sin" | "cos" | "tan" | "log" | "exp"
            | "isNan" | "isInfinity" | "isInteger") { return Ok(false); }

        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        if !word_is_num(receiver_word) {
            return Ok(false);
        }

        let receiver = self.read_gpr(
            builder,
            op.b,
            TraceType::Any,
            TraceRep::Tagged,
        )?;

        let resume = op.location.pc;

        match (signature.kind, signature.arity, name) {
            (MethodKind::Getter, 0, "abs" | "floor" | "ceil" | "sqrt" | "round"
                | "sin" | "cos" | "tan" | "log" | "exp") => {
                let math_op = match name {
                    "abs" => TraceMathOp::Abs,
                    "floor" => TraceMathOp::Floor,
                    "ceil" => TraceMathOp::Ceil,
                    "sqrt" => TraceMathOp::Sqrt,
                    "round" => TraceMathOp::Round,
                    "sin" => TraceMathOp::Sin,
                    "cos" => TraceMathOp::Cos,
                    "tan" => TraceMathOp::Tan,
                    "log" => TraceMathOp::Log,
                    "exp" => TraceMathOp::Exp,
                    _ => unreachable!(),
                };
                let value = self.num_to_f64_guard(builder, receiver, resume);
                let raw = builder.emit1(TraceInst::F64Math { op: math_op, value }, TraceType::F64, TraceRep::F64);
                let boxed = builder.emit1(TraceInst::BoxF64 { value: raw }, TraceType::Num, TraceRep::Tagged);
                self.write_gpr(builder, op.a, boxed);
                return Ok(true);
            }
            (MethodKind::Getter, 0, "isNan" | "isInfinity" | "isInteger") => {
                let raw = self.num_to_f64_guard(builder, receiver, resume);
                let condition = if name == "isNan" {
                    builder.emit1(TraceInst::F64Compare { op: CmpKind::Ne, lhs: raw, rhs: raw },
                        TraceType::Bool, TraceRep::Bool)
                } else {
                    let abs = builder.emit1(TraceInst::F64Math { op: TraceMathOp::Abs, value: raw },
                        TraceType::F64, TraceRep::F64);
                    let infinity = builder.constant(TraceConstant::F64Bits(f64::INFINITY.to_bits()));
                    if name == "isInfinity" {
                        builder.emit1(TraceInst::F64Compare { op: CmpKind::Eq, lhs: abs, rhs: infinity },
                            TraceType::Bool, TraceRep::Bool)
                    } else {
                        let finite = builder.emit1(TraceInst::F64Compare { op: CmpKind::Lt, lhs: abs, rhs: infinity },
                            TraceType::Bool, TraceRep::Bool);
                        let floor = builder.emit1(TraceInst::F64Math { op: TraceMathOp::Floor, value: raw },
                            TraceType::F64, TraceRep::F64);
                        let integral = builder.emit1(TraceInst::F64Compare { op: CmpKind::Eq, lhs: raw, rhs: floor },
                            TraceType::Bool, TraceRep::Bool);
                        let false_value = builder.emit1(TraceInst::F64Compare { op: CmpKind::Lt, lhs: raw, rhs: raw },
                            TraceType::Bool, TraceRep::Bool);
                        builder.emit1(TraceInst::Select { condition: finite, if_true: integral, if_false: false_value },
                            TraceType::Bool, TraceRep::Bool)
                    }
                };
                let boxed = self.tagged_bool(builder, condition);
                self.write_gpr(builder, op.a, boxed);
                return Ok(true);
            }
            // Unary numeric methods.
            (MethodKind::Method, 0, "-") => {
                let raw = self.num_to_f64_guard(builder, receiver, resume);
                let result = builder.emit1(
                    TraceInst::F64Unary {
                        op: F64UnaryOp::Neg,
                        value: raw,
                    },
                    TraceType::F64,
                    TraceRep::F64,
                );
                let boxed = builder.emit1(
                    TraceInst::BoxF64 { value: result },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, boxed);
                return Ok(true);
            }
            (MethodKind::Method, 0, "~") => {
                let raw = self.num_to_u32_guard(builder, receiver, resume);
                let result = builder.emit1(
                    TraceInst::IntUnary {
                        op: IntUnaryOp::BitNot,
                        value: raw,
                    },
                    TraceType::UInt32,
                    TraceRep::UInt32,
                );
                let boxed = builder.emit1(
                    TraceInst::BoxUInt32 { value: result },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, boxed);
                return Ok(true);
            }
            _ => {}
        }

        if signature.arity != 1 || op.args.len() != 1 {
            return Ok(false);
        }

        let rhs_word = runtime
            .trace_read_slot(FrameSlot::General(op.args[0]))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        if !word_is_num(rhs_word) {
            return Ok(false);
        }

        let rhs = self.read_gpr(
            builder,
            op.args[0].0,
            TraceType::Any,
            TraceRep::Tagged,
        )?;

        match name {
            "+" | "-" | "*" | "/" | "%" => {
                // Napalm-visible Num is semantically f64. Keep dynamic Invoke
                // specialization in that representation until the Cranelift tier
                // is proven correct with mixed Tagged/Int32 loop-carried values.
                // Typed I* bytecodes still use the integer native lowering below.
                let lhs = self.num_to_f64_guard(builder, receiver, resume);
                let rhs = self.num_to_f64_guard(builder, rhs, resume);
                let bin = match name {
                    "+" => F64BinOp::Add,
                    "-" => F64BinOp::Sub,
                    "*" => F64BinOp::Mul,
                    "/" => F64BinOp::Div,
                    "%" => F64BinOp::Rem,
                    _ => unreachable!(),
                };
                let raw = builder.emit1(
                    TraceInst::F64Binary { op: bin, lhs, rhs },
                    TraceType::F64,
                    TraceRep::F64,
                );
                let boxed = builder.emit1(
                    TraceInst::BoxF64 { value: raw },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, boxed);
                Ok(true)
            }

            "<" | "<=" | ">" | ">=" | "==" | "!=" => {
                let cmp = match name {
                    "<" => CmpKind::Lt,
                    "<=" => CmpKind::Le,
                    ">" => CmpKind::Gt,
                    ">=" => CmpKind::Ge,
                    "==" => CmpKind::Eq,
                    "!=" => CmpKind::Ne,
                    _ => unreachable!(),
                };

                // Use the source-language representation for dynamic Num
                // comparisons. This avoids changing a loop-carried Num between
                // Int32 and F64 depending on the values observed while recording.
                let lhs = self.num_to_f64_guard(builder, receiver, resume);
                let rhs = self.num_to_f64_guard(builder, rhs, resume);
                let condition = builder.emit1(
                    TraceInst::F64Compare { op: cmp, lhs, rhs },
                    TraceType::Bool,
                    TraceRep::Bool,
                );
                let boxed = self.tagged_bool(builder, condition);
                self.write_gpr(builder, op.a, boxed);
                Ok(true)
            }

            "&" | "|" | "^" | "<<" | ">>" => {
                let lhs = self.num_to_u32_guard(builder, receiver, resume);
                let rhs = self.num_to_u32_guard(builder, rhs, resume);
                let bin = match name {
                    "&" => IntBinOp::BitAnd,
                    "|" => IntBinOp::BitOr,
                    "^" => IntBinOp::BitXor,
                    "<<" => IntBinOp::Shl,
                    ">>" => IntBinOp::ShrU,
                    _ => unreachable!(),
                };
                let raw = builder.emit1(
                    TraceInst::IntBinary {
                        op: bin,
                        lhs,
                        rhs,
                    },
                    TraceType::UInt32,
                    TraceRep::UInt32,
                );
                let boxed = builder.emit1(
                    TraceInst::BoxUInt32 { value: raw },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, boxed);
                Ok(true)
            }

            _ => Ok(false),
        }
    }

    fn translate_op<R: TraceRuntime>(
        &self, runtime: &R, program: &BytecodeProgram, function: &BytecodeFunction,
        op: &RecordedOp, builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        // A speculative lowering may have emitted guards before discovering a
        // representation conflict. Roll back that attempt before using a helper.
        let checkpoint = (!self.options.no_runtime_calls_in_native_trace)
            .then(|| builder.clone());
        let attempt = self.translate_native(runtime, program, function, op, builder);
        match attempt {
            Ok(step) => Ok(step),
            Err(reason) if self.options.no_runtime_calls_in_native_trace => Err(reason),
            Err(_) => {
                *builder = checkpoint.unwrap();
                builder.set_source(op.location);
                let terminal = matches!(op.opcode,
                    Opcode::Trap | Opcode::Return | Opcode::Return2 | Opcode::Bailout
                    | Opcode::Switch | Opcode::Invoke | Opcode::InvokeSpread | Opcode::InvokeSuper
                    | Opcode::CallDirect | Opcode::CallClosure | Opcode::InvokeMethodDirect
                    | Opcode::Launch | Opcode::ImportModule
                    | Opcode::FiberCall | Opcode::FiberTry | Opcode::FiberTransfer
                    | Opcode::FiberTransferError | Opcode::FiberYield | Opcode::FiberSuspend
                    | Opcode::FiberAbort | Opcode::Await);
                builder.runtime(op.location, op.next_pc, terminal);
                Ok(ExpectedStep::Runtime { terminal })
            }
        }
    }

    /// Keep calls into functions with their own native loops on the baseline
    /// path (see `native_loop_functions`): a callee of a trace call runs in the
    /// interpreter with the tracing manager checked out, so its loops would
    /// never enter native code again; staying in the interpreter for the call
    /// keeps them native, which beats tracing this caller around them. Applies
    /// to every call shape whose callee the recorder can observe.
    fn reject_call_into_native_loop<R: TraceRuntime>(&self, runtime: &R, op: &RecordedOp) -> Result<(), RecordingAbort> {
        if let Some(callee) = self.observed_callee(runtime, op).filter(|&callee| callee != self.anchor.function) {
            match self.native_loop_functions.get(&callee) {
                Some(true) => return Err(RecordingAbort::NestedCycle(TraceLocation::new(callee, BytecodePc(0)))),
                Some(false) => return Err(RecordingAbort::CalleeLoopWarming(callee)),
                None => {}
            }
        }
        Ok(())
    }

    fn inline_or_runtime_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        self.reject_call_into_native_loop(runtime, op)?;
        // InvokeSuper's X operand is an inline-cache slot, not a FuncId. The
        // current bounded inliner only has explicit dynamic-dispatch support for
        // ordinary Invoke, so never let InvokeSuper fall through its generic
        // non-Invoke branch. Its direct-call tier still removes lexical lookup,
        // PIC probing and baseline dispatch from the native hot path.
        if op.opcode == Opcode::InvokeSuper {
            let checkpoint = builder.clone();
            match self.direct_dynamic_invoke_call(runtime, program, op, builder) {
                Ok(step) => return Ok(step),
                Err(
                    RecordingAbort::UnsupportedCall
                    | RecordingAbort::UnsupportedOpcode(_)
                    | RecordingAbort::UnsupportedConstant
                    | RecordingAbort::RepresentationConflict,
                ) => {
                    *builder = checkpoint;
                    builder.runtime_call(op.location, op.next_pc);
                    return Ok(ExpectedStep::RuntimeCall);
                }
                Err(error) => return Err(error),
            }
        }

        // A source-level closure call is still encoded as ordinary Invoke("call")
        // in current Napalm bytecode. Before generic method inlining/devirtualization,
        // recognize the exact standard Fn.call target and route it through the
        // closure direct-call ABI. The method-epoch guard preserves rebinding
        // semantics; closure kind/function guards preserve the dynamic callee.
        if op.opcode == Opcode::Invoke {
            // First choice: inline the closure body (captures included), which
            // removes the native -> runtime -> callee frame round trip entirely.
            let inline_checkpoint = builder.clone();
            if !runtime.trace_reactive_tracking_active() {
                match self.inline_closure_call(runtime, program, op, builder) {
                    Ok(step) => return Ok(step),
                    Err(
                        reason @ (RecordingAbort::UnsupportedCall
                        | RecordingAbort::UnsupportedOpcode(_)
                        | RecordingAbort::UnsupportedConstant
                        | RecordingAbort::RepresentationConflict),
                    ) => {
                        if jit_events_enabled() {
                            eprintln!(
                                "[napalm-jit] closure inline at {:?}:{} rejected: {reason}",
                                op.location.function, op.location.pc.0
                            );
                        }
                        *builder = inline_checkpoint;
                    }
                    Err(error) => return Err(error),
                }
            }
            let closure_checkpoint = builder.clone();
            match self.direct_invoke_closure_call(runtime, program, op, builder) {
                Ok(step) => return Ok(step),
                Err(
                    RecordingAbort::UnsupportedCall
                    | RecordingAbort::UnsupportedOpcode(_)
                    | RecordingAbort::UnsupportedConstant
                    | RecordingAbort::RepresentationConflict,
                ) => {
                    *builder = closure_checkpoint;
                }
                Err(error) => return Err(error),
            }
        }

        // Inlining is preferable, but it is speculative. Ordinary Invoke has a
        // second tier before generic RuntimeCall: when the observed receiver-class
        // set resolves to one synchronous bytecode target, keep dispatch native and
        // enter that prepared function directly even if bounded inlining refuses
        // the callee. CallDirect keeps its existing generic call fallback here; its
        // calling convention is intentionally handled separately.
        let checkpoint = builder.clone();
        // The inliner itself rejects reactive field loads while still allowing
        // scalar/pure callees to inline in a reactive VM.
        match self.inline_call(runtime, program, op, builder) {
            Ok(step) => Ok(step),
            Err(
                RecordingAbort::UnsupportedCall
                | RecordingAbort::UnsupportedOpcode(_)
                | RecordingAbort::UnsupportedConstant
                | RecordingAbort::RepresentationConflict,
            ) => {
                *builder = checkpoint.clone();
                if op.opcode == Opcode::Invoke {
                    match self.direct_dynamic_invoke_call(runtime, program, op, builder) {
                        Ok(step) => return Ok(step),
                        Err(
                            RecordingAbort::UnsupportedCall
                            | RecordingAbort::UnsupportedOpcode(_)
                            | RecordingAbort::UnsupportedConstant
                            | RecordingAbort::RepresentationConflict,
                        ) => {
                            *builder = checkpoint.clone();
                        }
                        Err(error) => return Err(error),
                    }
                } else {
                    *builder = checkpoint.clone();
                }
                if op.opcode == Opcode::Invoke {
                    match self.primitive_leaf_invoke(runtime, program, op, builder) {
                        Ok(step) => return Ok(step),
                        Err(
                            RecordingAbort::UnsupportedCall
                            | RecordingAbort::UnsupportedOpcode(_)
                            | RecordingAbort::UnsupportedConstant
                            | RecordingAbort::RepresentationConflict,
                        ) => {
                            *builder = checkpoint;
                        }
                        Err(error) => return Err(error),
                    }
                }
                // Plain call-to-return. Only NewClassInstance uses the factory
                // mode; probing here would add an indirect helper call to every
                // non-inlined call in a trace.
                builder.runtime_call(op.location, op.next_pc);
                Ok(ExpectedStep::RuntimeCall)
            }
            Err(error) => Err(error),
        }
    }

    /// Direct known-target fallback for ordinary Invoke and lexical InvokeSuper.
    /// Recording resolves the complete inline-cache descriptor, including
    /// home_class for super dispatch. Generated code then rechecks method_epoch and
    /// the observed receiver-class set before entering the prepared bytecode target.
    /// Arguments remain dynamic SSA values and are copied to TraceActivation scratch
    /// on every execution.
    /// An Invoke whose observed target is a stock host primitive (Map/String/
    /// List builtins without a native lowering, `map.keys` iteration...).
    /// Primitives only touch the heap and write the destination register, so
    /// instead of a full call-to-return boundary (which commits and forgets
    /// every register) the site becomes a same-frame GC leaf that keeps the
    /// trace's SSA values. Epoch + receiver-class guards keep the target fixed;
    /// a failing guard replays the Invoke before any effect.
    fn primitive_leaf_invoke<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::Invoke
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.c as usize != op.args.len()
            || runtime.trace_reactive_tracking_active()
        {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let descriptor = program
            .function(op.location.function)
            .and_then(|function| function.chunk.inline_caches.get(op.x as usize))
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if descriptor.home_class.is_some() {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let classes = runtime
            .trace_primitive_invoke_classes(op.location.function, op.x, receiver_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if classes.is_empty() {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });
        let receiver = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        builder.emit1(
            TraceInst::GuardClass { value: receiver, classes, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );
        self.runtime_gc_leaf(op, builder, &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)])
    }

    fn direct_dynamic_invoke_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if !matches!(op.opcode, Opcode::Invoke | Opcode::InvokeSuper)
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.args.len() > MAX_NAPALM_ARITY
            || op.c as usize != op.args.len()
        {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let descriptor = program
            .function(op.location.function)
            .and_then(|function| function.chunk.inline_caches.get(op.x as usize))
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if (op.opcode == Opcode::InvokeSuper) != descriptor.home_class.is_some() {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let (target, classes) = runtime
            .trace_inline_target(op.location.function, op.x, receiver_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if classes.is_empty() {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let callee = program.function(target).ok_or(RecordingAbort::UnsupportedCall)?;
        if callee.is_async || callee.is_concurrent
            || callee.capture_count != 0
            || callee.frame.return_kind != RegisterKind::Value
            || !crate::napalm_bytecode::function_kind_uses_this(callee.kind)
            || callee.arity as usize != op.args.len()
        {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let function_index = runtime
            .trace_prepared_function_index(target)
            .ok_or(RecordingAbort::UnsupportedCall)?;

        // All guards replay the original bytecode call before any callee effect.
        // In the super case baseline therefore repeats the exact lexical lookup
        // from descriptor.home_class if method tables or receiver shape changed.
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });
        let receiver = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let receiver = builder.emit1(
            TraceInst::GuardClass { value: receiver, classes, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );

        let mut args = Vec::with_capacity(op.args.len());
        for reg in &op.args {
            args.push(self.read_gpr(builder, reg.0, TraceType::Any, TraceRep::Tagged)?);
        }

        let result = builder.runtime_direct_call(
            op.location,
            op.next_pc,
            function_index,
            Reg(op.a),
            receiver,
            args,
        );
        self.write_gpr(builder, op.a, result);
        builder.trace_mut().stats.devirtualized_calls += 1;
        if op.opcode == Opcode::InvokeSuper {
            builder.trace_mut().stats.invoke_super_direct_calls += 1;
        } else {
            builder.trace_mut().stats.invoke_direct_calls += 1;
        }
        Ok(ExpectedStep::RuntimeCall)
    }

    /// Specialize CallClosure to the immutable function identity stored by the
    /// observed closure. Unlike method dispatch this needs no method-epoch guard:
    /// closure function identity never changes after allocation. Distinct closure
    /// instances of the same function therefore share one trace while retaining
    /// their own capture payloads.
    fn direct_closure_or_runtime_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        self.reject_call_into_native_loop(runtime, op)?;
        let checkpoint = builder.clone();
        match self.direct_closure_call(runtime, program, op, builder) {
            Ok(step) => Ok(step),
            Err(
                RecordingAbort::UnsupportedCall
                | RecordingAbort::UnsupportedOpcode(_)
                | RecordingAbort::UnsupportedConstant
                | RecordingAbort::RepresentationConflict,
            ) => {
                *builder = checkpoint;
                builder.runtime_call(op.location, op.next_pc);
                Ok(ExpectedStep::RuntimeCall)
            }
            Err(error) => Err(error),
        }
    }

    fn direct_closure_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::CallClosure
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.args.len() > MAX_NAPALM_ARITY
            || op.c as usize != op.args.len()
        {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let closure_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let target = runtime
            .trace_closure_target(closure_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        self.emit_direct_closure_call(runtime, program, op, builder, target, false)
    }

    /// Devirtualize ordinary Invoke("call") when the observed receiver is a
    /// Closure and the current descriptor resolves exactly to NativeBuiltin::FnCall.
    /// This keeps source/bytecode semantics unchanged while giving normal Napalm
    /// closure syntax the same fast path as explicit CallClosure bytecode.
    fn direct_invoke_closure_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::Invoke
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
            || op.args.len() > MAX_NAPALM_ARITY
            || op.c as usize != op.args.len()
        {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let closure_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let target = runtime
            .trace_invoke_closure_target(op.location.function, op.x, closure_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        self.emit_direct_closure_call(runtime, program, op, builder, target, true)
    }

    fn emit_direct_closure_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
        target: FuncId,
        guard_method_epoch: bool,
    ) -> Result<ExpectedStep, RecordingAbort> {
        let callee = program.function(target).ok_or(RecordingAbort::UnsupportedCall)?;
        if callee.is_async || callee.is_concurrent
            || crate::napalm_bytecode::function_kind_uses_this(callee.kind)
            || callee.arity as usize != op.args.len()
            || callee.frame.return_kind != RegisterKind::Value
        {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let function_index = runtime
            .trace_prepared_function_index(target)
            .ok_or(RecordingAbort::UnsupportedCall)?;

        let closure = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let mut args = Vec::with_capacity(op.args.len());
        for reg in &op.args {
            args.push(self.read_gpr(builder, reg.0, TraceType::Any, TraceRep::Tagged)?);
        }

        // One replay exit covers both method rebinding and closure identity. For
        // Invoke("call"), an epoch mismatch must replay the original Invoke so
        // a rebound Fn.call implementation is observed before any callee effect.
        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        if guard_method_epoch {
            builder.emit0(TraceInst::GuardMethodEpoch {
                expected: runtime.trace_method_epoch(),
                exit,
            });
        }
        let capture_count = callee.capture_count;
        let result = builder.runtime_direct_closure_call(
            op.location,
            op.next_pc,
            function_index,
            Reg(op.a),
            closure,
            args,
            capture_count,
            exit,
        );
        self.write_gpr(builder, op.a, result);
        builder.trace_mut().stats.devirtualized_calls += 1;
        builder.trace_mut().stats.closure_direct_calls += 1;
        // A non-empty capture array needs one scratch slot for its stable pointer.
        // Zero-capture closures bypass HeapObject reopening without using scratch.
        if capture_count != 0 && op.args.len() < MAX_NAPALM_ARITY {
            builder.trace_mut().stats.closure_capture_staged_calls += 1;
        }
        if guard_method_epoch {
            builder.trace_mut().stats.invoke_closure_direct_calls += 1;
        }
        Ok(ExpectedStep::RuntimeCall)
    }

    fn inline_spread_or_runtime_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        // InvokeSpread is profitable only when its argument List is stable enough
        // to recover a concrete call signature. Every emitted guard resumes at the
        // original spread call, so a changed arity/class/epoch simply replays full
        // baseline semantics before any inlined callee effect can become visible.
        let checkpoint = builder.clone();
        match self.inline_spread_call(runtime, program, op, builder) {
            Ok(step) => Ok(step),
            Err(
                RecordingAbort::UnsupportedCall
                | RecordingAbort::UnsupportedOpcode(_)
                | RecordingAbort::UnsupportedConstant
                | RecordingAbort::RepresentationConflict,
            ) => {
                // A large/complex synchronous bytecode callee still benefits from
                // observed-arity specialization. Roll back the failed bounded
                // inline, rebuild only the dispatch/arity guards and emit a direct
                // known-target call that bypasses h_invoke_spread entirely.
                *builder = checkpoint.clone();
                match self.direct_spread_call(runtime, program, op, builder) {
                    Ok(step) => Ok(step),
                    Err(
                        RecordingAbort::UnsupportedCall
                        | RecordingAbort::UnsupportedOpcode(_)
                        | RecordingAbort::UnsupportedConstant
                        | RecordingAbort::RepresentationConflict,
                    ) => {
                        *builder = checkpoint;
                        builder.runtime_call(op.location, op.next_pc);
                        Ok(ExpectedStep::RuntimeCall)
                    }
                    Err(error) => Err(error),
                }
            }
            Err(error) => Err(error),
        }
    }

    fn direct_spread_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::InvokeSpread
            || op.next_pc.0 & TRACE_RUNTIME_MODE_MASK != 0
        {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let argument_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.c)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let arity = runtime
            .trace_list_len(argument_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if arity > MAX_NAPALM_ARITY {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let method = spread_method_for_arity(program, MethodSymbol(op.x), arity)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let home_class = (op.y != u32::MAX).then_some(ClassId(op.y));
        let (target, classes) = runtime
            .trace_inline_method_target(receiver_word, method, home_class)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if classes.is_empty() {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let callee = program.function(target).ok_or(RecordingAbort::UnsupportedCall)?;
        if callee.is_async || callee.is_concurrent
            || callee.capture_count != 0
            || callee.frame.return_kind != RegisterKind::Value
            || !crate::napalm_bytecode::function_kind_uses_this(callee.kind)
            || callee.arity as usize != arity
        {
            return Err(RecordingAbort::UnsupportedCall);
        }
        let function_index = runtime
            .trace_prepared_function_index(target)
            .ok_or(RecordingAbort::UnsupportedCall)?;

        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });

        let receiver = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let receiver = builder.emit1(
            TraceInst::GuardClass { value: receiver, classes, exit },
            TraceType::Any,
            TraceRep::Tagged,
        );

        let arguments = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
        let arguments = self.guard_heap_object(
            builder,
            arguments,
            TraceHeapObjectKind::List,
            exit,
        );
        let length = builder.emit1(
            TraceInst::HeapListLen { list: arguments, exit },
            TraceType::Int32,
            TraceRep::Int32,
        );
        let observed_length = builder.constant(TraceConstant::Int32(arity as i32));
        builder.emit0(TraceInst::GuardEq { lhs: length, rhs: observed_length, exit });

        // Load the current elements every native execution. The specialization is
        // only on arity/dispatch; argument values remain fully dynamic.
        let mut args = Vec::with_capacity(arity);
        for index in 0..arity {
            let index = builder.constant(TraceConstant::Int32(index as i32));
            args.push(builder.emit1(
                TraceInst::HeapListGet { list: arguments, index, exit },
                TraceType::Any,
                TraceRep::Tagged,
            ));
        }

        let result = builder.runtime_direct_call(
            op.location,
            op.next_pc,
            function_index,
            Reg(op.a),
            receiver,
            args,
        );
        self.write_gpr(builder, op.a, result);
        builder.trace_mut().stats.devirtualized_calls += 1;
        builder.trace_mut().stats.spread_direct_calls += 1;
        Ok(ExpectedStep::RuntimeCall)
    }

    fn inline_spread_call<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        if op.opcode != Opcode::InvokeSpread {
            return Err(RecordingAbort::UnsupportedCall);
        }
        if runtime.trace_reactive_enabled() {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let argument_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.c)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let arity = runtime
            .trace_list_len(argument_word)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if arity > MAX_NAPALM_ARITY {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let method = spread_method_for_arity(program, MethodSymbol(op.x), arity)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        let receiver_word = runtime
            .trace_read_slot(FrameSlot::General(Reg(op.b)))
            .map_err(|_| RecordingAbort::UnsupportedCall)?;
        let home_class = (op.y != u32::MAX).then_some(ClassId(op.y));
        let (target, classes) = runtime
            .trace_inline_method_target(receiver_word, method, home_class)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if classes.is_empty() {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let callee = program
            .function(target)
            .ok_or(RecordingAbort::UnsupportedCall)?;
        if callee.is_async || callee.is_concurrent
            || callee.capture_count != 0
            || !callee.chunk.exception_handlers.is_empty()
            || callee.frame.return_kind != RegisterKind::Value
            || target == op.location.function
            || !crate::napalm_bytecode::function_kind_uses_this(callee.kind)
            || callee.arity as usize != arity
            || builder.trace().stats.inlined_calls >= 8
        {
            return Err(RecordingAbort::UnsupportedCall);
        }

        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
        builder.emit0(TraceInst::GuardMethodEpoch {
            expected: runtime.trace_method_epoch(),
            exit,
        });

        let receiver = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
        let receiver = builder.emit1(
            TraceInst::GuardClass {
                value: receiver,
                classes,
                exit,
            },
            TraceType::Any,
            TraceRep::Tagged,
        );

        let arguments = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
        let arguments = self.guard_heap_object(
            builder,
            arguments,
            TraceHeapObjectKind::List,
            exit,
        );
        let length = builder.emit1(
            TraceInst::HeapListLen {
                list: arguments,
                exit,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        let observed_length = builder.constant(TraceConstant::Int32(arity as i32));
        builder.emit0(TraceInst::GuardEq {
            lhs: length,
            rhs: observed_length,
            exit,
        });

        let mut args = Vec::with_capacity(arity);
        for index in 0..arity {
            let index = builder.constant(TraceConstant::Int32(index as i32));
            args.push(builder.emit1(
                TraceInst::HeapListGet {
                    list: arguments,
                    index,
                    exit,
                },
                TraceType::Any,
                TraceRep::Tagged,
            ));
        }

        let mut registers = vec![None; 256];
        for binding in &callee.frame.parameters {
            if binding.kind != RegisterKind::Value {
                return Err(RecordingAbort::UnsupportedCall);
            }
            let value = match binding.source {
                crate::napalm_bytecode::IncomingSource::This => Some(receiver),
                crate::napalm_bytecode::IncomingSource::Argument(argument) => {
                    args.get(argument.0 as usize).copied()
                }
            }
            .ok_or(RecordingAbort::UnsupportedCall)?;
            registers[binding.destination.0 as usize] = Some(value);
        }

        let mut pc = BytecodePc(0);
        for count in 1..=32 {
            let inst = decode_at(program, TraceLocation::new(target, pc))
                .map_err(|_| RecordingAbort::UnsupportedCall)?;
            let get = |reg: u8| {
                registers[reg as usize].ok_or(RecordingAbort::UnsupportedCall)
            };
            let scalar = |reg: u8, rep: TraceRep| {
                let value = get(reg)?;
                if builder
                    .trace()
                    .value(value)
                    .is_some_and(|value| value.rep == rep)
                {
                    Ok(value)
                } else {
                    Err(RecordingAbort::UnsupportedCall)
                }
            };

            use Opcode::*;
            let value = match inst.opcode {
                Nop | OsrPoint => {
                    pc = inst.next_pc;
                    continue;
                }
                Move => get(inst.b)?,
                LoadNull => builder.constant(TraceConstant::Null),
                LoadFalse | LoadTrue => {
                    builder.constant(TraceConstant::Bool(inst.opcode == LoadTrue))
                }
                LoadI8 => builder.constant(TraceConstant::Int32(inst.b as i8 as i32)),
                LoadI32 => builder.constant(TraceConstant::Int32(inst.x as i32)),
                LoadConst => {
                    let constant = match callee.chunk.constants.get(inst.x as usize) {
                        Some(Constant::Null) => TraceConstant::Null,
                        Some(Constant::Bool(value)) => TraceConstant::Bool(*value),
                        Some(Constant::Num(value)) => TraceConstant::NumBits(
                            if value.is_nan() { CANONICAL_NAN } else { value.to_bits() },
                        ),
                        Some(Constant::Int32(value)) => TraceConstant::Int32(*value),
                        Some(Constant::String(id)) => {
                            let word = runtime
                                .trace_materialize_constant(TraceConstant::String(*id))
                                .map_err(|_| RecordingAbort::UnsupportedConstant)?;
                            TraceConstant::StableTagged(word.0)
                        }
                        None => return Err(RecordingAbort::UnsupportedCall),
                    };
                    builder.constant(constant)
                }
                MoveFromArg => *args
                    .get(inst.b as usize)
                    .ok_or(RecordingAbort::UnsupportedCall)?,
                MoveFromSpecial if inst.b == SpecialReg::This as u8 => receiver,
                GuardNotNull => {
                    let value = scalar(inst.b, TraceRep::Tagged)?;
                    builder.emit1(
                        TraceInst::GuardNotNull { value, exit },
                        TraceType::Any,
                        TraceRep::Tagged,
                    )
                }
                LoadField => {
                    let object = scalar(inst.b, TraceRep::Tagged)?;
                    let slot = runtime.trace_field_slot(inst.location, inst.x);
                    builder.emit1(
                        TraceInst::HeapLoadField { object, slot, exit },
                        TraceType::Any,
                        TraceRep::Tagged,
                    )
                }
                LoadCell => {
                    let cell = scalar(inst.b, TraceRep::Tagged)?;
                    builder.emit1(
                        TraceInst::HeapLoadCell { cell, exit },
                        TraceType::Any,
                        TraceRep::Tagged,
                    )
                }
                ListLen => {
                    let list = scalar(inst.b, TraceRep::Tagged)?;
                    let list = self.guard_heap_object(
                        builder,
                        list,
                        TraceHeapObjectKind::List,
                        exit,
                    );
                    builder.emit1(
                        TraceInst::HeapListLen { list, exit },
                        TraceType::Int32,
                        TraceRep::Int32,
                    )
                }
                ListGet => {
                    let list = scalar(inst.b, TraceRep::Tagged)?;
                    let index = scalar(inst.c, TraceRep::Int32)?;
                    let list = self.guard_heap_object(
                        builder,
                        list,
                        TraceHeapObjectKind::List,
                        exit,
                    );
                    builder.emit1(
                        TraceInst::HeapListGet { list, index, exit },
                        TraceType::Any,
                        TraceRep::Tagged,
                    )
                }
                NumToF64 | GuardF64 => {
                    let value = scalar(inst.b, TraceRep::Tagged)?;
                    builder.emit1(
                        TraceInst::GuardF64 { value, exit },
                        TraceType::F64,
                        TraceRep::F64,
                    )
                }
                NumToInt32 | GuardInt32 => {
                    let value = scalar(inst.b, TraceRep::Tagged)?;
                    builder.emit1(
                        TraceInst::GuardInt32 { value, exit },
                        TraceType::Int32,
                        TraceRep::Int32,
                    )
                }
                Int32ToNum => {
                    let value = scalar(inst.b, TraceRep::Int32)?;
                    builder.emit1(
                        TraceInst::BoxInt32 { value },
                        TraceType::Num,
                        TraceRep::Tagged,
                    )
                }
                F64ToNum => {
                    let value = scalar(inst.b, TraceRep::F64)?;
                    builder.emit1(
                        TraceInst::BoxF64 { value },
                        TraceType::Num,
                        TraceRep::Tagged,
                    )
                }
                INeg | IBitNot => {
                    let value = scalar(inst.b, TraceRep::Int32)?;
                    let op = if inst.opcode == INeg {
                        IntUnaryOp::Neg
                    } else {
                        IntUnaryOp::BitNot
                    };
                    builder.emit1(
                        TraceInst::IntUnary { op, value },
                        TraceType::Int32,
                        TraceRep::Int32,
                    )
                }
                IAdd | ISub | IMul | IBitAnd | IBitOr | IBitXor | IShl | IShrU | ISar => {
                    let lhs = scalar(inst.b, TraceRep::Int32)?;
                    let rhs = scalar(inst.c, TraceRep::Int32)?;
                    let op = match inst.opcode {
                        IAdd => IntBinOp::Add,
                        ISub => IntBinOp::Sub,
                        IMul => IntBinOp::Mul,
                        IBitAnd => IntBinOp::BitAnd,
                        IBitOr => IntBinOp::BitOr,
                        IBitXor => IntBinOp::BitXor,
                        IShl => IntBinOp::Shl,
                        IShrU => IntBinOp::ShrU,
                        ISar => IntBinOp::Sar,
                        _ => unreachable!(),
                    };
                    builder.emit1(
                        TraceInst::IntBinary { op, lhs, rhs },
                        TraceType::Int32,
                        TraceRep::Int32,
                    )
                }
                IDivS | IRemS => {
                    let lhs = scalar(inst.b, TraceRep::Int32)?;
                    let rhs = scalar(inst.c, TraceRep::Int32)?;
                    let op = if inst.opcode == IDivS {
                        IntBinOp::DivS
                    } else {
                        IntBinOp::RemS
                    };
                    builder.emit1(
                        TraceInst::IntBinaryChecked { op, lhs, rhs, exit },
                        TraceType::Int32,
                        TraceRep::Int32,
                    )
                }
                FNeg => {
                    let value = scalar(inst.b, TraceRep::F64)?;
                    builder.emit1(
                        TraceInst::F64Unary {
                            op: F64UnaryOp::Neg,
                            value,
                        },
                        TraceType::F64,
                        TraceRep::F64,
                    )
                }
                FAdd | FSub | FMul | FDiv | FRem => {
                    let lhs = scalar(inst.b, TraceRep::F64)?;
                    let rhs = scalar(inst.c, TraceRep::F64)?;
                    let op = match inst.opcode {
                        FAdd => F64BinOp::Add,
                        FSub => F64BinOp::Sub,
                        FMul => F64BinOp::Mul,
                        FDiv => F64BinOp::Div,
                        FRem => F64BinOp::Rem,
                        _ => unreachable!(),
                    };
                    builder.emit1(
                        TraceInst::F64Binary { op, lhs, rhs },
                        TraceType::F64,
                        TraceRep::F64,
                    )
                }
                ICmpEq | ICmpNe | ICmpLt | ICmpLe | ICmpGt | ICmpGe => {
                    let lhs = scalar(inst.b, TraceRep::Int32)?;
                    let rhs = scalar(inst.c, TraceRep::Int32)?;
                    let raw = builder.emit1(
                        TraceInst::IntCompare {
                            op: cmp_from_opcode(inst.opcode),
                            lhs,
                            rhs,
                        },
                        TraceType::Bool,
                        TraceRep::Bool,
                    );
                    self.tagged_bool(builder, raw)
                }
                FCmpEq | FCmpNe | FCmpLt | FCmpLe | FCmpGt | FCmpGe => {
                    let lhs = scalar(inst.b, TraceRep::F64)?;
                    let rhs = scalar(inst.c, TraceRep::F64)?;
                    let raw = builder.emit1(
                        TraceInst::F64Compare {
                            op: cmp_from_opcode(inst.opcode),
                            lhs,
                            rhs,
                        },
                        TraceType::Bool,
                        TraceRep::Bool,
                    );
                    self.tagged_bool(builder, raw)
                }
                RefEq => {
                    let lhs = scalar(inst.b, TraceRep::Tagged)?;
                    let rhs = scalar(inst.c, TraceRep::Tagged)?;
                    let raw = builder.emit1(
                        TraceInst::RefEq { lhs, rhs },
                        TraceType::Bool,
                        TraceRep::Bool,
                    );
                    self.tagged_bool(builder, raw)
                }
                Invoke if runtime.trace_standard_numeric_method(target, inst.x) => {
                    let cache = callee
                        .chunk
                        .inline_caches
                        .get(inst.x as usize)
                        .ok_or(RecordingAbort::UnsupportedCall)?;
                    let signature = program
                        .metadata
                        .method(cache.method)
                        .ok_or(RecordingAbort::UnsupportedCall)?;
                    if signature.kind != MethodKind::Method
                        || signature.arity != 1
                        || inst.args.len() != 1
                    {
                        return Err(RecordingAbort::UnsupportedCall);
                    }
                    let op = match program.metadata.string(signature.name) {
                        Some("+") => F64BinOp::Add,
                        Some("-") => F64BinOp::Sub,
                        Some("*") => F64BinOp::Mul,
                        Some("/") => F64BinOp::Div,
                        Some("%") => F64BinOp::Rem,
                        _ => return Err(RecordingAbort::UnsupportedCall),
                    };
                    let left = scalar(inst.b, TraceRep::Tagged)?;
                    let right = scalar(inst.args[0].0, TraceRep::Tagged)?;
                    let lhs = builder.emit1(
                        TraceInst::GuardF64 { value: left, exit },
                        TraceType::F64,
                        TraceRep::F64,
                    );
                    let rhs = builder.emit1(
                        TraceInst::GuardF64 { value: right, exit },
                        TraceType::F64,
                        TraceRep::F64,
                    );
                    let result = builder.emit1(
                        TraceInst::F64Binary { op, lhs, rhs },
                        TraceType::F64,
                        TraceRep::F64,
                    );
                    builder.emit1(
                        TraceInst::BoxF64 { value: result },
                        TraceType::Num,
                        TraceRep::Tagged,
                    )
                }
                Return => {
                    let result = scalar(inst.a, TraceRep::Tagged)?;
                    self.write_gpr(builder, op.a, result);
                    builder.write_slot(FrameSlot::Return(ReturnReg(0)), result);
                    builder.trace_mut().stats.inlined_calls += 1;
                    builder.trace_mut().stats.devirtualized_calls += 1;
                    builder.trace_mut().stats.spread_inlined_calls += 1;
                    return Ok(ExpectedStep::Inlined {
                        next: TraceLocation::new(op.location.function, op.next_pc),
                        callee: target,
                        steps: count,
                    });
                }
                _ => return Err(RecordingAbort::UnsupportedCall),
            };

            registers[inst.a as usize] = Some(value);
            pc = inst.next_pc;
        }

        Err(RecordingAbort::UnsupportedCall)
    }

    fn translate_native<R: TraceRuntime>(
        &self,
        runtime: &R,
        program: &BytecodeProgram,
        function: &BytecodeFunction,
        op: &RecordedOp,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<ExpectedStep, RecordingAbort> {
        use Opcode::*;

        builder.set_source(op.location);

        let next = TraceLocation::new(op.location.function, op.next_pc);

        match op.opcode {
            MapLookupOrInsert => self.runtime_gc_leaf(
                op, builder, &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
            ),
            Nop | OsrPoint => Ok(ExpectedStep::Exact(next)),

            Move => {
                let src = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                self.write_gpr(builder, op.a, src);
                Ok(ExpectedStep::Exact(next))
            }

            Swap => {
                let a = self.read_gpr(
                    builder,
                    op.a,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let b = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                self.write_gpr(builder, op.a, b);
                self.write_gpr(builder, op.b, a);
                Ok(ExpectedStep::Exact(next))
            }

            LoadNull => {
                let value = builder.constant(TraceConstant::Null);
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }
            LoadFalse => {
                let value = builder.constant(TraceConstant::Bool(false));
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }
            LoadTrue => {
                let value = builder.constant(TraceConstant::Bool(true));
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }
            LoadI8 => {
                let value = builder.constant(TraceConstant::Int32(op.b as i8 as i32));
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }
            LoadI32 => {
                let value = builder.constant(TraceConstant::Int32(op.x as i32));
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }
            LoadConst => {
                let Some(constant) = function.chunk.constants.get(op.x as usize) else {
                    return Err(RecordingAbort::UnsupportedConstant);
                };
                let value = match constant {
                    Constant::Null => builder.constant(TraceConstant::Null),
                    Constant::Bool(value) => builder.constant(TraceConstant::Bool(*value)),
                    Constant::Num(value) => {
                        builder.constant(TraceConstant::NumBits(
                            if value.is_nan() { CANONICAL_NAN } else { value.to_bits() }
                        ))
                    }
                    Constant::Int32(value) => {
                        builder.constant(TraceConstant::Int32(*value))
                    }
                    Constant::String(id) => {
                        // Program strings are persistent VM roots. Materialize the
                        // stable tagged handle once while recording and embed it in
                        // native code instead of round-tripping through Runtime on
                        // every hot execution of this LoadConst.
                        let word = runtime
                            .trace_materialize_constant(TraceConstant::String(*id))
                            .map_err(|_| RecordingAbort::UnsupportedConstant)?;
                        builder.constant(TraceConstant::StableTagged(word.0))
                    }
                };
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }

            MoveFromArg => {
                let src = self.read_slot(
                    builder,
                    FrameSlot::Argument(ArgReg(op.b)),
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                self.write_gpr(builder, op.a, src);
                Ok(ExpectedStep::Exact(next))
            }
            MoveToArg => {
                let src = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                builder.write_slot(FrameSlot::Argument(ArgReg(op.a)), src);
                Ok(ExpectedStep::Exact(next))
            }
            MoveFromRet => {
                let src = self.read_slot(
                    builder,
                    FrameSlot::Return(ReturnReg(op.b)),
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                self.write_gpr(builder, op.a, src);
                Ok(ExpectedStep::Exact(next))
            }
            MoveToRet => {
                let src = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                builder.write_slot(FrameSlot::Return(ReturnReg(op.a)), src);
                Ok(ExpectedStep::Exact(next))
            }
            MoveFromSpecial => {
                let Some(special) = special_reg(op.b) else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };
                let src = self.read_slot(
                    builder,
                    FrameSlot::Special(special),
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                self.write_gpr(builder, op.a, src);
                Ok(ExpectedStep::Exact(next))
            }
            MoveToSpecial => {
                let Some(special) = special_reg(op.a) else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };
                let src = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                builder.write_slot(FrameSlot::Special(special), src);
                Ok(ExpectedStep::Exact(next))
            }

            Jump => {
                let target = TraceLocation::new(
                    op.location.function,
                    relative_target(op.next_pc, op.x),
                );
                Ok(ExpectedStep::Exact(target))
            }

            JumpIfFalse | JumpIfTrue => {
                let condition = self.read_gpr(
                    builder,
                    op.a,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                if self.options.optimize_trace_ir {
                    if let Some(raw_bool) = self.raw_recorded_bool(builder, condition) {
                        let checkpoint = builder.clone();
                        match self.inline_numeric_diamond(runtime, program, function, op, raw_bool, builder) {
                            Ok(step) => return Ok(step),
                            Err(_) => *builder = checkpoint,
                        }
                    }
                }
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let truthy = !word_is_falsey(physical);

                let branch_target = relative_target(op.next_pc, op.x);
                let taken = if op.opcode == JumpIfTrue {
                    truthy
                } else {
                    !truthy
                };
                let observed = if taken { branch_target } else { op.next_pc };
                let alternate = if taken { op.next_pc } else { branch_target };

                let exit = builder.add_side_exit(
                    if truthy {
                        ExitReason::GuardTruthy
                    } else {
                        ExitReason::GuardFalsey
                    },
                    alternate,
                );

                if let Some(raw_bool) = self.raw_recorded_bool(builder, condition) {
                    // Numeric comparisons in Napalm are recorded as raw Bool ->
                    // tagged Bool. Guard the raw comparison result directly. This
                    // keeps loop-exit control flow independent from boxing/select
                    // lowering and makes the backedge condition explicit in CLIF.
                    builder.emit0(TraceInst::GuardSwitch {
                        tag: raw_bool,
                        observed: TraceSwitchGuard::Case(if truthy { 1 } else { 0 }),
                        exit,
                    });
                } else if truthy {
                    builder.emit0(TraceInst::GuardTruthy {
                        value: condition,
                        exit,
                    });
                } else {
                    builder.emit0(TraceInst::GuardFalsey {
                        value: condition,
                        exit,
                    });
                }

                Ok(ExpectedStep::Exact(TraceLocation::new(
                    op.location.function,
                    observed,
                )))
            }

            Switch => {
                let slot = FrameSlot::General(Reg(op.a));
                let physical = runtime
                    .trace_read_slot(slot)
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;

                // A trace only needs to prove that the switch keeps taking the
                // recorded path. Guard the exact observed value instead of
                // reproducing the whole jump table in native code. This is both
                // cheaper and works for tagged and unboxed switch tags.
                let known = builder.slot_value(slot).and_then(|value| {
                    let value = builder.trace().canonical_value(value);
                    builder.trace().value(value).map(|desc| (desc.ty, desc.rep))
                });

                let (tag, observed_value, key) = match known {
                    Some((ty, TraceRep::Int32)) => {
                        let raw = physical.0 as u32 as i32;
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::Int32)?;
                        let constant = builder.constant(TraceConstant::Int32(raw));
                        (tag, constant, raw as i64)
                    }
                    Some((ty, TraceRep::UInt32)) => {
                        let raw = physical.0 as u32;
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::UInt32)?;
                        let constant = builder.constant(TraceConstant::Int32(raw as i32));
                        let constant = builder.emit1(
                            TraceInst::Reinterpret { value: constant },
                            TraceType::UInt32,
                            TraceRep::UInt32,
                        );
                        (tag, constant, raw as i64)
                    }
                    Some((ty, TraceRep::Bool)) => {
                        let raw = physical.0 as u32 as i32;
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::Bool)?;
                        let constant = builder.constant(TraceConstant::Int32(raw));
                        let constant = builder.emit1(
                            TraceInst::Reinterpret { value: constant },
                            TraceType::Bool,
                            TraceRep::Bool,
                        );
                        (tag, constant, raw as i64)
                    }
                    Some((ty, TraceRep::F64)) => {
                        let number = f64::from_bits(physical.0);
                        if number.is_nan() {
                            return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                        }
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::F64)?;
                        let constant = builder.constant(TraceConstant::F64Bits(physical.0));
                        (tag, constant, number as i64)
                    }
                    Some((ty, TraceRep::Tagged))
                        if matches!(ty, TraceType::Any | TraceType::Num) && word_is_num(physical) =>
                    {
                        let number = f64::from_bits(physical.0);
                        let tag = self.read_gpr(
                            builder,
                            op.a,
                            TraceType::Num,
                            TraceRep::Tagged,
                        )?;
                        let constant = builder.constant(TraceConstant::NumBits(physical.0));
                        (tag, constant, number as i64)
                    }
                    Some((ty, TraceRep::Tagged)) if physical.0 == TAG_NULL => {
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::Tagged)?;
                        let constant = builder.constant(TraceConstant::Null);
                        (tag, constant, physical.0 as u32 as i32 as i64)
                    }
                    Some((ty, TraceRep::Tagged))
                        if physical.0 == TAG_FALSE || physical.0 == TAG_TRUE =>
                    {
                        let tag = self.read_gpr(builder, op.a, ty, TraceRep::Tagged)?;
                        let constant = builder.constant(TraceConstant::Bool(physical.0 == TAG_TRUE));
                        (tag, constant, physical.0 as u32 as i32 as i64)
                    }
                    None if word_is_num(physical) => {
                        let number = f64::from_bits(physical.0);
                        let tag = self.read_gpr(
                            builder,
                            op.a,
                            TraceType::Num,
                            TraceRep::Tagged,
                        )?;
                        let constant = builder.constant(TraceConstant::NumBits(physical.0));
                        (tag, constant, number as i64)
                    }
                    None if physical.0 == TAG_NULL => {
                        let tag = self.read_gpr(builder, op.a, TraceType::Null, TraceRep::Tagged)?;
                        let constant = builder.constant(TraceConstant::Null);
                        (tag, constant, physical.0 as u32 as i32 as i64)
                    }
                    None if physical.0 == TAG_FALSE || physical.0 == TAG_TRUE => {
                        let tag = self.read_gpr(builder, op.a, TraceType::Bool, TraceRep::Tagged)?;
                        let constant = builder.constant(TraceConstant::Bool(physical.0 == TAG_TRUE));
                        (tag, constant, physical.0 as u32 as i32 as i64)
                    }
                    _ => return Err(RecordingAbort::UnsupportedOpcode(op.opcode)),
                };

                let Some(table) = function.chunk.switch_tables.get(op.x as usize) else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };

                let selected = table
                    .cases
                    .iter()
                    .find(|case| case.value == key)
                    .map(|case| case.target)
                    .unwrap_or(table.default_target);

                // On a different value, reexecute the original switch in baseline.
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                builder.emit0(TraceInst::GuardEq {
                    lhs: tag,
                    rhs: observed_value,
                    exit,
                });

                Ok(ExpectedStep::Exact(TraceLocation::new(
                    op.location.function,
                    selected,
                )))
            }

            GuardNotNull => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                if builder
                    .proven_type(source)
                    .is_some_and(Self::semantic_type_definitely_non_null)
                {
                    self.write_gpr(builder, op.a, source);
                    return Ok(ExpectedStep::Exact(next));
                }

                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if physical.0 == TAG_NULL {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                let resume = deopt_resume(function, op.x).unwrap_or(op.location.pc);
                let exit = builder.add_side_exit(ExitReason::GuardNotNull, resume);
                let result = builder.emit1(
                    TraceInst::GuardNotNull {
                        value: source,
                        exit,
                    },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                if let Some(proven) = builder.proven_type(source).cloned() {
                    builder.set_proven_type(result, proven);
                }
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            GuardInt32 => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some(number) = word_num(physical) else {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                };
                if !number.is_finite()
                    || number.fract() != 0.0
                    || number < i32::MIN as f64
                    || number > i32::MAX as f64
                {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }

                let resume = deopt_resume(function, op.x).unwrap_or(op.location.pc);
                let exit = builder.add_side_exit(ExitReason::GuardInteger, resume);
                let result = builder.emit1(
                    TraceInst::GuardInt32 {
                        value: source,
                        exit,
                    },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            GuardF64 => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if !word_is_num(physical) {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                let resume = deopt_resume(function, op.x).unwrap_or(op.location.pc);
                let exit = builder.add_side_exit(ExitReason::GuardNumber, resume);
                let result = builder.emit1(
                    TraceInst::GuardF64 {
                        value: source,
                        exit,
                    },
                    TraceType::F64,
                    TraceRep::F64,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            GuardBounds => {
                let index = self.read_gpr(
                    builder,
                    op.a,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let length = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;

                let i = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?
                    .0 as u32 as i32;
                let n = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?
                    .0 as u32 as i32;
                if i < 0 || i >= n {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }

                let resume = deopt_resume(function, op.x).unwrap_or(op.location.pc);
                let exit = builder.add_side_exit(ExitReason::GuardBounds, resume);
                builder.emit0(TraceInst::GuardBounds {
                    index,
                    length,
                    exit,
                });
                Ok(ExpectedStep::Exact(next))
            }

            GuardType => {
                let Some(descriptor) = function.chunk.type_guards.get(op.x as usize) else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };

                if let Some(source) = builder.slot_value(FrameSlot::General(Reg(op.b))) {
                    if self.trace_value_proves_type(builder, source, &descriptor.expected) {
                        self.write_gpr(builder, op.a, source);
                        return Ok(ExpectedStep::Exact(next));
                    }
                }

                // Generic Instance accepts both managed Instance and Foreign
                // objects. Specialize to the concrete kind observed at this site;
                // the alternate valid kind simply side-exits and can form its own
                // trace instead of paying a runtime type helper every iteration.
                if matches!(&descriptor.expected, Type::Instance(classes) if classes.is_unknown()) {
                    let physical = runtime
                        .trace_read_slot(FrameSlot::General(Reg(op.b)))
                        .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                    let observed_kind = runtime.trace_heap_object_kind(physical);
                    let kind = match observed_kind {
                        Some(TraceHeapObjectKind::Instance) => TraceHeapObjectKind::Instance,
                        Some(TraceHeapObjectKind::Foreign) => TraceHeapObjectKind::Foreign,
                        _ => return Err(RecordingAbort::GuardFailedWhileRecording),
                    };
                    let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let resume = deopt_resume(function, op.y).unwrap_or(op.location.pc);
                    let exit = builder.add_side_exit(ExitReason::GuardValue, resume);
                    let _ = self.guard_heap_object(builder, source, kind, exit);
                    let proven = match kind {
                        TraceHeapObjectKind::Instance => descriptor.expected.clone(),
                        TraceHeapObjectKind::Foreign => Type::Foreign(None),
                        _ => unreachable!(),
                    };
                    builder.set_proven_type(source, proven);
                    self.write_gpr(builder, op.a, source);
                    return Ok(ExpectedStep::Exact(next));
                }

                // The most common heap type guards can be replayed entirely in
                // native code. GuardHeapObject validates the tagged handle, live
                // sidecar entry and semantic heap kind; the architectural result
                // remains the original tagged value, exactly like h_guard_type.
                let heap_kind = match &descriptor.expected {
                    Type::String => Some(TraceHeapObjectKind::String),
                    // A heap-kind check proves only an unparameterized List.
                    // `List<T>` additionally requires its persistent element
                    // contract, just like Interface/Record below.
                    Type::List(None) => Some(TraceHeapObjectKind::List),
                    Type::Map => Some(TraceHeapObjectKind::Map),
                    Type::Range => Some(TraceHeapObjectKind::Range),
                    Type::Closure(None) => Some(TraceHeapObjectKind::Closure),
                    Type::Fiber => Some(TraceHeapObjectKind::Fiber),
                    Type::Module => Some(TraceHeapObjectKind::Module),
                    Type::Class(classes) if classes.is_unknown() => Some(TraceHeapObjectKind::Class),
                    Type::Foreign(None) => Some(TraceHeapObjectKind::Foreign),
                    _ => None,
                };
                if let Some(kind) = heap_kind {
                    let physical = runtime
                        .trace_read_slot(FrameSlot::General(Reg(op.b)))
                        .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                    if runtime.trace_heap_object_kind(physical) != Some(kind) {
                        return Err(RecordingAbort::GuardFailedWhileRecording);
                    }
                    let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let resume = deopt_resume(function, op.y).unwrap_or(op.location.pc);
                    let exit = builder.add_side_exit(ExitReason::GuardValue, resume);
                    let _ = self.guard_heap_object(builder, source, kind, exit);
                    builder.set_proven_type(source, descriptor.expected.clone());
                    self.write_gpr(builder, op.a, source);
                    return Ok(ExpectedStep::Exact(next));
                }

                let expected = match &descriptor.expected {
                    Type::Top => TraceType::Any,
                    Type::Null => TraceType::Null,
                    Type::Bool => TraceType::Bool,
                    Type::Num => TraceType::Num,
                    // Heap/reference guards still use the VM's private class
                    // representation, but GuardType itself is non-GC. Trace it
                    // through the synchronized leaf boundary and preserve the
                    // rest of the native SSA state on the successful path.
                    _ => {
                        let step = self.runtime_leaf(
                            op,
                            builder,
                            &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                        )?;
                        if let Some(result) = builder.slot_value(FrameSlot::General(Reg(op.a))) {
                            builder.set_proven_type(result, descriptor.expected.clone());
                        }
                        return Ok(step);
                    }
                };

                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let matches = match expected {
                    TraceType::Any => true,
                    TraceType::Null => physical.0 == TAG_NULL,
                    TraceType::Bool => physical.0 == TAG_FALSE || physical.0 == TAG_TRUE,
                    TraceType::Num => word_is_num(physical),
                    _ => false,
                };
                if !matches {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }

                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let result = if expected == TraceType::Any {
                    source
                } else {
                    let resume = deopt_resume(function, op.y).unwrap_or(op.location.pc);
                    let reason = match expected {
                        TraceType::Null | TraceType::Bool => ExitReason::GuardValue,
                        TraceType::Num => ExitReason::GuardNumber,
                        _ => ExitReason::GuardValue,
                    };
                    let exit = builder.add_side_exit(reason, resume);
                    builder.emit1(
                        TraceInst::GuardType { value: source, expected, exit },
                        expected,
                        TraceRep::Tagged,
                    )
                };
                builder.set_proven_type(result, descriptor.expected.clone());
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            GuardClass => {
                let semantic_classes = function
                    .chunk
                    .class_guards
                    .get(op.x as usize)
                    .map(|guard| guard.expected.clone())
                    .ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))?;

                if let Some(source) = builder.slot_value(FrameSlot::General(Reg(op.b))) {
                    if builder
                        .proven_type(source)
                        .is_some_and(|ty| Self::semantic_type_proves_class(ty, &semantic_classes))
                    {
                        self.write_gpr(builder, op.a, source);
                        return Ok(ExpectedStep::Exact(next));
                    }
                }

                let classes = runtime
                    .trace_class_guard(op.location.function, op.x)
                    .ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if !runtime
                    .trace_receiver_class(physical)
                    .is_some_and(|class| classes.contains(&class))
                {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                let observed_kind = runtime.trace_heap_object_kind(physical);
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let prior = builder.proven_type(value).cloned();
                // Replay the guard on failure so the VM owns deoptimization.
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let result = builder.emit1(
                    TraceInst::GuardClass { value, classes, exit },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                if let Some(refined) = Self::refined_class_type(
                    prior.as_ref(),
                    &semantic_classes,
                    observed_kind,
                ) {
                    builder.set_proven_type(result, refined);
                }
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            Bailout => Err(RecordingAbort::UnsupportedOpcode(op.opcode)),

            // The specialized bytecodes are alternative encodings of existing
            // semantic operations. Decode their immutable descriptors once while
            // recording, then feed the existing native Trace IR lowering. Its
            // shape/PIC guards, write barrier, read types and side exits remain
            // identical. In particular, a failed guard replays the *specialized*
            // opcode PC in the baseline VM, not a synthetic legacy PC.
            GetFieldClass | SetFieldClass => {
                let Some(crate::napalm_bytecode::SpecializedDescriptor::FieldClass { .. }) =
                    function.chunk.specializations.get(op.x as usize)
                else { return Err(RecordingAbort::UnsupportedOpcode(op.opcode)); };
                let mut equivalent = op.clone();
                equivalent.opcode = if op.opcode == GetFieldClass { LoadField } else { StoreField };
                // trace_field_slot consults the relocated PreparedOp at this PC.
                self.translate_native(runtime, program, function, &equivalent, builder)
            }
            GetFieldShape | SetFieldShape => {
                let Some(crate::napalm_bytecode::SpecializedDescriptor::FieldShape { layout, slot }) =
                    function.chunk.specializations.get(op.x as usize)
                else { return Err(RecordingAbort::UnsupportedOpcode(op.opcode)); };
                let mut equivalent = op.clone();
                equivalent.opcode = if op.opcode == GetFieldShape { LoadProperty } else { StoreProperty };
                equivalent.x = layout.0;
                equivalent.y = slot.0 as u32;
                self.translate_native(runtime, program, function, &equivalent, builder)
            }
            InvokeMethodDirect => {
                let Some(crate::napalm_bytecode::SpecializedDescriptor::DirectMethod {
                    fallback_cache, ..
                }) = function.chunk.specializations.get(op.x as usize)
                else { return Err(RecordingAbort::UnsupportedOpcode(op.opcode)); };
                let mut equivalent = op.clone();
                equivalent.opcode = Invoke;
                equivalent.x = fallback_cache.0;
                // Existing direct-call lowering checks the effective receiver
                // method, class and method_epoch, and may inline a known body.
                // If those proofs fail it records the exact dynamic fallback.
                self.translate_native(runtime, program, function, &equivalent, builder)
            }

            Invoke => {
                if self.record_num_invoke(runtime, program, function, op, builder)?
                    || self.record_computed_hit(runtime, program, op, builder)?
                    || self.record_list_invoke(runtime, op, builder)?
                    || self.record_map_invoke(runtime, op, builder)?
                    || self.record_map_property_invoke(runtime, program, function, op, builder)?
                    || self.record_string_invoke(runtime, op, builder)?
                {
                    Ok(ExpectedStep::Exact(next))
                } else {
                    self.inline_or_runtime_call(runtime, program, op, builder)
                }
            }
            InvokeSuper => self.inline_or_runtime_call(runtime, program, op, builder),
            CallDirect => {
                if self.record_computed_hit(runtime, program, op, builder)? {
                    Ok(ExpectedStep::Exact(next))
                } else {
                    self.inline_or_runtime_call(runtime, program, op, builder)
                }
            }

            // Specialized integer unary.
            INeg | IBitNot => {
                let value = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let unary = if op.opcode == INeg {
                    IntUnaryOp::Neg
                } else {
                    IntUnaryOp::BitNot
                };
                let result = builder.emit1(
                    TraceInst::IntUnary { op: unary, value },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            IAdd | ISub | IMul | IBitAnd | IBitOr | IBitXor | IShl | IShrU | ISar => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let bin = match op.opcode {
                    IAdd => IntBinOp::Add,
                    ISub => IntBinOp::Sub,
                    IMul => IntBinOp::Mul,
                    IBitAnd => IntBinOp::BitAnd,
                    IBitOr => IntBinOp::BitOr,
                    IBitXor => IntBinOp::BitXor,
                    IShl => IntBinOp::Shl,
                    IShrU => IntBinOp::ShrU,
                    ISar => IntBinOp::Sar,
                    _ => unreachable!(),
                };
                let result = builder.emit1(
                    TraceInst::IntBinary { op: bin, lhs, rhs },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            IDivS | IRemS => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let exit = builder.add_side_exit(ExitReason::GuardInteger, op.location.pc);
                let operation = if op.opcode == IDivS {
                    IntBinOp::DivS
                } else {
                    IntBinOp::RemS
                };
                let result = builder.emit1(
                    TraceInst::IntBinaryChecked {
                        op: operation,
                        lhs,
                        rhs,
                        exit,
                    },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            FNeg => {
                let value = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let result = builder.emit1(
                    TraceInst::F64Unary {
                        op: F64UnaryOp::Neg,
                        value,
                    },
                    TraceType::F64,
                    TraceRep::F64,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            FAdd | FSub | FMul | FDiv | FRem => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let bin = match op.opcode {
                    FAdd => F64BinOp::Add,
                    FSub => F64BinOp::Sub,
                    FMul => F64BinOp::Mul,
                    FDiv => F64BinOp::Div,
                    FRem => F64BinOp::Rem,
                    _ => unreachable!(),
                };
                let result = builder.emit1(
                    TraceInst::F64Binary { op: bin, lhs, rhs },
                    TraceType::F64,
                    TraceRep::F64,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            ICmpEq | ICmpNe | ICmpLt | ICmpLe | ICmpGt | ICmpGe => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let cmp = cmp_from_opcode(op.opcode);
                let raw = builder.emit1(
                    TraceInst::IntCompare { op: cmp, lhs, rhs },
                    TraceType::Bool,
                    TraceRep::Bool,
                );
                let boxed = self.tagged_bool(builder, raw);
                self.write_gpr(builder, op.a, boxed);
                Ok(ExpectedStep::Exact(next))
            }

            FCmpEq | FCmpNe | FCmpLt | FCmpLe | FCmpGt | FCmpGe => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let cmp = cmp_from_opcode(op.opcode);
                let raw = builder.emit1(
                    TraceInst::F64Compare { op: cmp, lhs, rhs },
                    TraceType::Bool,
                    TraceRep::Bool,
                );
                let boxed = self.tagged_bool(builder, raw);
                self.write_gpr(builder, op.a, boxed);
                Ok(ExpectedStep::Exact(next))
            }

            RefEq => {
                let lhs = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let rhs = self.read_gpr(
                    builder,
                    op.c,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let raw = builder.emit1(
                    TraceInst::RefEq { lhs, rhs },
                    TraceType::Bool,
                    TraceRep::Bool,
                );
                let boxed = self.tagged_bool(builder, raw);
                self.write_gpr(builder, op.a, boxed);
                Ok(ExpectedStep::Exact(next))
            }

            NumToInt32 => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some(number) = word_num(physical) else {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                };
                if !number.is_finite()
                    || number.fract() != 0.0
                    || number < i32::MIN as f64
                    || number > i32::MAX as f64
                {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                let exit = builder.add_side_exit(ExitReason::GuardInteger, op.location.pc);
                let result = builder.emit1(
                    TraceInst::GuardInt32 {
                        value: source,
                        exit,
                    },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            NumToF64 => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Any,
                    TraceRep::Tagged,
                )?;
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if !word_is_num(physical) {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                let exit = builder.add_side_exit(ExitReason::GuardNumber, op.location.pc);
                let result = builder.emit1(
                    TraceInst::GuardF64 {
                        value: source,
                        exit,
                    },
                    TraceType::F64,
                    TraceRep::F64,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            Int32ToNum => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::Int32,
                    TraceRep::Int32,
                )?;
                let result = builder.emit1(
                    TraceInst::BoxInt32 { value: source },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            F64ToNum => {
                let source = self.read_gpr(
                    builder,
                    op.b,
                    TraceType::F64,
                    TraceRep::F64,
                )?;
                let result = builder.emit1(
                    TraceInst::BoxF64 { value: source },
                    TraceType::Num,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            LoadField => {
                // Reactive VMs keep field loads on the exact runtime leaf so the
                // same compiled trace is valid both inside and outside dependency
                // collection. Arithmetic/control-flow around the load remains in
                // native code instead of disabling JIT entry for the whole computed.
                if runtime.trace_reactive_enabled() {
                    return self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    );
                }
                let object_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let slot = runtime.trace_field_slot(op.location, op.x);
                let field_type = runtime.trace_field_type(object_word, slot).unwrap_or(Type::Top);
                let object = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let object = self.guard_heap_object(builder, object, TraceHeapObjectKind::Instance, exit);
                let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                let result = builder.emit1(
                    TraceInst::HeapLoadField { object, slot, exit },
                    trace_ty,
                    trace_rep,
                );
                if !matches!(field_type, Type::Top) {
                    builder.set_proven_type(result, field_type);
                }
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            StoreField => {
                if runtime.trace_reactive_enabled() {
                    return self.runtime_leaf(op, builder, &[]);
                }
                let object_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let slot = runtime.trace_field_slot(op.location, op.x);
                // SetFieldClass whose value statically satisfies the field.
                let proven = op.y & crate::napalm_bytecode::FIELD_CLASS_UNCHECKED_STORE != 0;
                if !proven && runtime.trace_field_is_generic(object_word, slot) {
                    return self.runtime_leaf(op, builder, &[]);
                }
                let expected = if proven {
                    Type::Top
                } else {
                    runtime.trace_field_type(object_word, slot).unwrap_or(Type::Top)
                };
                let object = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let value = if matches!(expected, Type::Top) {
                    value
                } else if let Some(value) = self.guard_store_value(builder, value, &expected, op.location.pc) {
                    value
                } else {
                    return self.runtime_leaf(op, builder, &[]);
                };
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let object = self.guard_heap_object(builder, object, TraceHeapObjectKind::Instance, exit);
                builder.emit0(TraceInst::HeapStoreField { object, value, slot, exit });
                Ok(ExpectedStep::Exact(next))
            }

            LoadCell => {
                let cell = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let cell = self.guard_heap_object(builder, cell, TraceHeapObjectKind::Cell, exit);
                let result = builder.emit1(
                    TraceInst::HeapLoadCell { cell, exit },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            StoreCell => {
                let cell = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let cell = self.guard_heap_object(builder, cell, TraceHeapObjectKind::Cell, exit);
                builder.emit0(TraceInst::HeapStoreCell { cell, value, exit });
                Ok(ExpectedStep::Exact(next))
            }

            ListLen => {
                let list = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let list = self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                let result = builder.emit1(
                    TraceInst::HeapListLen { list, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            ListGet => {
                let list = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let index = self.read_gpr(builder, op.c, TraceType::Int32, TraceRep::Int32)?;
                let exit = builder.add_side_exit(ExitReason::GuardBounds, op.location.pc);
                let list = self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                let result = builder.emit1(
                    TraceInst::HeapListGet { list, index, exit },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            ListSet => {
                let owner = runtime.trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                if runtime.trace_has_contract(owner) {
                    // `number[]`: the only possible contract violation is a
                    // non-Number value, which a cheap guard rules out. Any other
                    // element contract keeps the checked runtime path.
                    if !runtime.trace_list_numeric(owner) {
                        return self.runtime_gc_leaf(op, builder, &[]);
                    }
                    let list = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                    let index = self.read_gpr(builder, op.b, TraceType::Int32, TraceRep::Int32)?;
                    let value = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                    let Some(value) = self.guard_store_value(builder, value, &Type::Num, op.location.pc) else {
                        return self.runtime_gc_leaf(op, builder, &[]);
                    };
                    let exit = builder.add_side_exit(ExitReason::GuardBounds, op.location.pc);
                    let list = self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                    builder.emit0(TraceInst::HeapListSet { list, index, value, exit, numeric: true });
                    return Ok(ExpectedStep::Exact(next));
                }
                let list = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let index = self.read_gpr(builder, op.b, TraceType::Int32, TraceRep::Int32)?;
                let value = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardBounds, op.location.pc);
                let list = self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                builder.emit0(TraceInst::GuardNoContract { value: list, kind: TraceHeapObjectKind::List, exit });
                builder.emit0(TraceInst::HeapListSet { list, index, value, exit, numeric: false });
                Ok(ExpectedStep::Exact(next))
            }

            MapLen => {
                let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                let result = builder.emit1(
                    TraceInst::HeapMapLen { map, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            LoadProperty => {
                let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let map_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let layout = StructuralLayoutId(op.x);
                let slot = PropertySlotId(op.y as u16);
                if let Some(access) = runtime.trace_structural_map_access(map_word, layout, slot) {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                    // A structural PIC may contain shapes carrying additional
                    // contracts. Use the logical layout's declared field type as
                    // the proof common to every family member; a narrower type
                    // observed on the current shape must not leak across the PIC.
                    let field_type = program
                        .metadata
                        .structural_layout(layout)
                        .and_then(|layout| layout.property(slot))
                        .map(|property| property.ty.clone())
                        .unwrap_or(Type::Top);
                    let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                    // The currently recorded shape must always be part of the native
                    // PIC. Baseline history is supplemental: if its four entries are
                    // already full, keep at most three of them rather than compiling
                    // a trace that immediately exits on the observation that created it.
                    let current = TraceShapeSlot {
                        shape: access.shape,
                        slot: access.slot as u32,
                    };
                    let mut entries = Vec::with_capacity(4);
                    entries.push(current);
                    for entry in runtime.trace_structural_map_pic(op.location, layout, slot) {
                        if entries.iter().any(|known| known.shape == entry.shape) {
                            continue;
                        }
                        entries.push(entry);
                        if entries.len() == 4 {
                            break;
                        }
                    }
                    let kind = if entries.len() > 1 {
                        TraceInst::HeapMapGetPic {
                            map,
                            key,
                            expected_key: access.key_bytes,
                            entries,
                            exit,
                        }
                    } else {
                        let entry = entries.first().copied().unwrap_or(TraceShapeSlot {
                            shape: access.shape,
                            slot: access.slot as u32,
                        });
                        TraceInst::HeapMapGetShaped {
                            map,
                            key,
                            expected_key: access.key_bytes,
                            shape: entry.shape,
                            slot: entry.slot,
                            exit,
                        }
                    };
                    let result = builder.emit1(kind, trace_ty, trace_rep);
                    if !matches!(field_type, Type::Top) {
                        builder.set_proven_type(result, field_type);
                    }
                    self.write_gpr(builder, op.a, result);
                    Ok(ExpectedStep::Exact(next))
                } else {
                    // Optional fields that are absent from the current family shape,
                    // dictionary Maps and unbound values preserve exact baseline semantics.
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            MapGet => {
                let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let map_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let key_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.c)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                if let Some(access) = runtime.trace_shaped_map_access(map_word, key_word) {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                    let field_type = access.read_type.clone().unwrap_or(Type::Top);
                    let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                    let result = builder.emit1(
                        TraceInst::HeapMapGetShaped {
                            map,
                            key,
                            expected_key: access.key_bytes,
                            shape: access.shape,
                            slot: access.slot as u32,
                            exit,
                        },
                        trace_ty,
                        trace_rep,
                    );
                    if !matches!(field_type, Type::Top) {
                        builder.set_proven_type(result, field_type);
                    }
                    self.write_gpr(builder, op.a, result);
                    Ok(ExpectedStep::Exact(next))
                } else if runtime.trace_heap_object_kind(map_word) == Some(TraceHeapObjectKind::Map) {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let _ = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                    self.runtime_leaf_specialized(
                        op,
                        builder,
                        TRACE_RUNTIME_MODE_MAP_GET,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                } else {
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            StorePropertyIfPresent => {
                // Generated only by PEA rematerialization of optional structural
                // fields. Escaping paths are cold by construction, so keep this
                // uncommon conditional insertion on the exact GC-capable runtime
                // path instead of bloating traces with presence branches.
                self.runtime_gc_leaf(op, builder, &[])
            }

            StoreProperty => {
                let map = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let map_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let layout = StructuralLayoutId(op.x);
                let slot = PropertySlotId(op.y as u16);
                let Some(access) = runtime.trace_structural_map_access(map_word, layout, slot) else {
                    // An optional field insertion may allocate and transitions to a new
                    // family member shape, so keep it on the GC-capable baseline path.
                    return self.runtime_gc_leaf(op, builder, &[]);
                };
                if access.readonly || access.write_runtime_checked {
                    return self.runtime_gc_leaf(op, builder, &[]);
                }
                let value = if let Some(expected) = &access.write_type {
                    let Some(value) = self.guard_store_value(builder, value, expected, op.location.pc) else {
                        return self.runtime_gc_leaf(op, builder, &[]);
                    };
                    value
                } else {
                    value
                };
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                builder.emit0(TraceInst::HeapMapSetShaped {
                    map,
                    key,
                    value,
                    expected_key: access.key_bytes,
                    shape: access.shape,
                    slot: access.slot as u32,
                    exit,
                });
                Ok(ExpectedStep::Exact(next))
            }

            MapSet => {
                let map = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let map_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let key_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let Some(access) = runtime.trace_shaped_map_access(map_word, key_word) else {
                    // Inserts, dictionary Maps and non-string keys can allocate or
                    // change representation, but they stay in the current frame.
                    if runtime.trace_heap_object_kind(map_word) == Some(TraceHeapObjectKind::Map) {
                        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                        let _ = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                        return self.runtime_gc_specialized(op, builder, TRACE_RUNTIME_MODE_MAP_SET, &[]);
                    }
                    return self.runtime_gc_leaf(op, builder, &[]);
                };
                if access.readonly || access.write_runtime_checked {
                    return self.runtime_leaf(op, builder, &[]);
                }
                let value = if let Some(expected) = &access.write_type {
                    let Some(value) = self.guard_store_value(builder, value, expected, op.location.pc) else {
                        return self.runtime_leaf(op, builder, &[]);
                    };
                    value
                } else {
                    value
                };
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let map = self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                // The shape id is itself the contract epoch for this slot. Installing
                // a stricter contract creates a new typed shape, so no separate
                // GuardNoContract is needed for existing-slot native stores.
                builder.emit0(TraceInst::HeapMapSetShaped {
                    map,
                    key,
                    value,
                    expected_key: access.key_bytes,
                    shape: access.shape,
                    slot: access.slot as u32,
                    exit,
                });
                Ok(ExpectedStep::Exact(next))
            }

            StringLen => {
                let string = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let string = self.guard_heap_object(builder, string, TraceHeapObjectKind::String, exit);
                let result = builder.emit1(
                    TraceInst::HeapStringLen { string, exit },
                    TraceType::Int32,
                    TraceRep::Int32,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            ReadBarrier => {
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let result = builder.emit1(
                    TraceInst::ReadBarrier { value },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            LoadModuleVar => {
                let address = runtime
                    .trace_module_slot_address(op.location)
                    .ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let value = builder.emit1(
                    TraceInst::LoadAbsoluteValue { address: address as u64 },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }

            StoreModuleVar => {
                let address = runtime
                    .trace_module_slot_address(op.location)
                    .ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))?;
                let value = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                builder.emit0(TraceInst::StoreAbsoluteValue {
                    address: address as u64,
                    value,
                });
                Ok(ExpectedStep::Exact(next))
            }

            LoadStaticField => {
                if runtime.trace_reactive_enabled() {
                    return self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    );
                }
                let class_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some((class_key, address)) = runtime
                    .trace_static_field_access(class_word, op.x)
                else {
                    return self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    );
                };
                let class = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let _guarded = builder.emit1(
                    TraceInst::GuardClass {
                        value: class,
                        classes: vec![class_key],
                        exit,
                    },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                let field_type = runtime.trace_static_field_type(class_word, op.x).unwrap_or(Type::Top);
                let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                let value = builder.emit1(
                    TraceInst::LoadAbsoluteValue { address: address as u64 },
                    trace_ty,
                    trace_rep,
                );
                if !matches!(field_type, Type::Top) {
                    builder.set_proven_type(value, field_type);
                }
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }

            StoreStaticField => {
                if runtime.trace_reactive_enabled() {
                    return self.runtime_leaf(op, builder, &[]);
                }
                let class_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some((class_key, address)) = runtime
                    .trace_static_field_access(class_word, op.x)
                else {
                    return self.runtime_leaf(op, builder, &[]);
                };
                let class = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let expected = runtime.trace_static_field_type(class_word, op.x).unwrap_or(Type::Top);
                let value = if matches!(expected, Type::Top) {
                    value
                } else if let Some(value) = self.guard_store_value(builder, value, &expected, op.location.pc) {
                    value
                } else {
                    return self.runtime_leaf(op, builder, &[]);
                };
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let _guarded = builder.emit1(
                    TraceInst::GuardClass {
                        value: class,
                        classes: vec![class_key],
                        exit,
                    },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                builder.emit0(TraceInst::StoreAbsoluteValue {
                    address: address as u64,
                    value,
                });
                Ok(ExpectedStep::Exact(next))
            }

            IsInstance => {
                let class_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.c)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some((expected_class, instance_classes, known_classes)) = runtime
                    .trace_is_instance_observation(class_word)
                else {
                    return self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Bool, TraceRep::Tagged)],
                    );
                };
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let class = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let result = builder.emit1(
                    TraceInst::IsInstanceObserved {
                        value,
                        class,
                        expected_class,
                        instance_classes,
                        known_classes,
                        exit,
                    },
                    TraceType::Bool,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, result);
                Ok(ExpectedStep::Exact(next))
            }

            DestructureCheck => {
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let expected = if op.c != 0 {
                    TraceHeapObjectKind::List
                } else {
                    TraceHeapObjectKind::Map
                };

                if runtime.trace_heap_object_kind(observed) == Some(expected) {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    // The guard proves the common already-materialized case. The
                    // validated source is the original tagged handle, not the raw
                    // sidecar pointer produced by GuardHeapObject.
                    let _ = self.guard_heap_object(builder, source, expected, exit);
                    self.write_gpr(builder, op.a, source);
                    Ok(ExpectedStep::Exact(next))
                } else {
                    // Invalid/dynamic values keep the exact baseline guard/error path.
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            DestructureGet => {
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let source_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let key_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.c)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;

                match runtime.trace_heap_object_kind(source_word) {
                    Some(TraceHeapObjectKind::List) if word_exact_i32(key_word).is_some() => {
                        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                        let list = self.guard_heap_object(
                            builder,
                            source,
                            TraceHeapObjectKind::List,
                            exit,
                        );
                        // Array destructuring keys are ordinary tagged Numbers in
                        // bytecode. Guard/unbox them once, then reuse the existing
                        // native ListGet path. Missing/out-of-range elements side
                        // exit to the original destructuring opcode, which returns
                        // Napalm null instead of raising.
                        let index = self.num_to_i32_guard(builder, key, op.location.pc);
                        let result = builder.emit1(
                            TraceInst::HeapListGet { list, index, exit },
                            TraceType::Any,
                            TraceRep::Tagged,
                        );
                        self.write_gpr(builder, op.a, result);
                        Ok(ExpectedStep::Exact(next))
                    }
                    Some(TraceHeapObjectKind::Map) => {
                        if let Some(access) = runtime.trace_shaped_map_access(source_word, key_word) {
                            let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                            let map = self.guard_heap_object(
                                builder,
                                source,
                                TraceHeapObjectKind::Map,
                                exit,
                            );
                            let field_type = access.read_type.clone().unwrap_or(Type::Top);
                            let (trace_ty, trace_rep) = Self::semantic_trace_layout(&field_type);
                            let result = builder.emit1(
                                TraceInst::HeapMapGetShaped {
                                    map,
                                    key,
                                    expected_key: access.key_bytes,
                                    shape: access.shape,
                                    slot: access.slot as u32,
                                    exit,
                                },
                                trace_ty,
                                trace_rep,
                            );
                            if !matches!(field_type, Type::Top) {
                                builder.set_proven_type(result, field_type);
                            }
                            self.write_gpr(builder, op.a, result);
                            Ok(ExpectedStep::Exact(next))
                        } else {
                            // Missing properties, dictionary Maps and non-string
                            // keys keep exact destructuring-null semantics in the
                            // non-GC leaf helper without destroying unrelated SSA.
                            self.runtime_leaf(
                                op,
                                builder,
                                &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                            )
                        }
                    }
                    _ => self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    ),
                }
            }

            ListRemoveAt => {
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if runtime.trace_heap_object_kind(observed) == Some(TraceHeapObjectKind::List) {
                    let list = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                    self.runtime_leaf_specialized(
                        op,
                        builder,
                        TRACE_RUNTIME_MODE_LIST_REMOVE,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                } else {
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            MapRemove => {
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if runtime.trace_heap_object_kind(observed) == Some(TraceHeapObjectKind::Map) {
                    let map = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    self.guard_heap_object(builder, map, TraceHeapObjectKind::Map, exit);
                    self.runtime_leaf_specialized(
                        op,
                        builder,
                        TRACE_RUNTIME_MODE_MAP_REMOVE,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                } else {
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            StringCodePointAt => {
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if runtime.trace_heap_object_kind(observed) != Some(TraceHeapObjectKind::String) {
                    return Err(RecordingAbort::GuardFailedWhileRecording);
                }
                if runtime.trace_string_is_ascii(observed) {
                    let string = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let index = self.read_gpr(builder, op.c, TraceType::Int32, TraceRep::Int32)?;
                    let exit = builder.add_side_exit(ExitReason::GuardBounds, op.location.pc);
                    let string = self.guard_heap_object(
                        builder,
                        string,
                        TraceHeapObjectKind::String,
                        exit,
                    );
                    let result = builder.emit1(
                        TraceInst::HeapStringAsciiCodePointAt { string, index, exit },
                        TraceType::Int32,
                        TraceRep::Int32,
                    );
                    self.write_gpr(builder, op.a, result);
                    Ok(ExpectedStep::Exact(next))
                } else {
                    let string = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let index = self.read_gpr(builder, op.c, TraceType::Int32, TraceRep::Int32)?;
                    let exit = builder.add_side_exit(ExitReason::GuardBounds, op.location.pc);
                    let string = self.guard_heap_object(
                        builder,
                        string,
                        TraceHeapObjectKind::String,
                        exit,
                    );
                    let result = builder.emit1(
                        TraceInst::HeapStringCodePointAt { string, index, exit },
                        TraceType::Int32,
                        TraceRep::Int32,
                    );
                    self.write_gpr(builder, op.a, result);
                    Ok(ExpectedStep::Exact(next))
                }
            }

            WriteBarrier => {
                let object = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                builder.emit0(TraceInst::HeapWriteBarrier { object, value, exit });
                Ok(ExpectedStep::Exact(next))
            }

            ProfileBlock | ProfileNumeric => {
                let address = runtime
                    .trace_profile_counter_address(op.location.function, op.x)
                    .ok_or(RecordingAbort::UnsupportedOpcode(op.opcode))?;
                builder.emit0(TraceInst::IncrementProfileCounter { address: address as u64 });
                Ok(ExpectedStep::Exact(next))
            }

            Await => {
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let Some(_fulfilled) = runtime
                    .trace_fulfilled_promise(observed)
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?
                else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };
                let promise = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                let promise = self.guard_heap_object(builder, promise, TraceHeapObjectKind::Promise, exit);
                let value = builder.emit1(
                    TraceInst::HeapAwaitFulfilled { promise, exit },
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                self.write_gpr(builder, op.a, value);
                Ok(ExpectedStep::Exact(next))
            }

            InvokeSpread => self.inline_spread_or_runtime_call(runtime, program, op, builder),

            Breakpoint => Err(RecordingAbort::UnsupportedOpcode(op.opcode)),

            // Full call boundaries remain inside the native trace. The runtime
            // helper executes a synchronous bytecode callee until it returns to
            // this frame, or reports a terminal/frame-changing condition. This
            // removes the tier-manager round trip without pretending that host
            // or foreign calls are pure or non-GC. CallDirect is handled above by
            // the bounded inliner and therefore does not belong in this fallback.
            CallClosure => self.direct_closure_or_runtime_call(runtime, program, op, builder),

            CallPrimitive | CallForeign | ImportModule => {
                builder.runtime_call(op.location, op.next_pc);
                Ok(ExpectedStep::RuntimeCall)
            }

            AllocMap => {
                if let Some(info) = runtime.trace_small_map_literal(op.location.function, op.location.pc) {
                    self.runtime_gc_small_map_literal(op, info, builder)
                } else {
                    self.runtime_gc_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            // Allocation/mutation helpers below may collect, but their bytecode
            // contract keeps execution in the same frame. Preserve unrelated SSA
            // values across the memory epoch and reload only architectural outputs.
            AllocCell | MakeClosure | AllocList | AllocListCap
            | StringConcat | StringSlice | MakeRange => {
                self.runtime_gc_leaf(
                    op,
                    builder,
                    &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                )
            }

            DestructureRest => {
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let key = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let source_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let key_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.c)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;

                match runtime.trace_heap_object_kind(source_word) {
                    Some(TraceHeapObjectKind::List) => {
                        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                        let _ = self.guard_heap_object(
                            builder,
                            source,
                            TraceHeapObjectKind::List,
                            exit,
                        );
                        self.runtime_gc_specialized(
                            op,
                            builder,
                            TRACE_RUNTIME_MODE_LIST_REST,
                            &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                        )
                    }
                    Some(TraceHeapObjectKind::Map)
                        if runtime.trace_heap_object_kind(key_word) == Some(TraceHeapObjectKind::List) =>
                    {
                        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                        let _ = self.guard_heap_object(
                            builder,
                            source,
                            TraceHeapObjectKind::Map,
                            exit,
                        );
                        let _ = self.guard_heap_object(
                            builder,
                            key,
                            TraceHeapObjectKind::List,
                            exit,
                        );
                        self.runtime_gc_specialized(
                            op,
                            builder,
                            TRACE_RUNTIME_MODE_MAP_REST,
                            &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                        )
                    }
                    _ => self.runtime_gc_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    ),
                }
            }

            // List -> List spread is hot enough to deserve a dedicated runtime
            // helper. The trace guards both operands as Lists, commits roots, then
            // calls the extracted Vec-extension body directly without redispatching
            // h_list_spread. The handled result is therefore a native constant.
            ListSpread => {
                let destination = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let source = self.read_gpr(builder, op.c, TraceType::Any, TraceRep::Tagged)?;
                let destination_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let source_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.c)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;

                if runtime.trace_heap_object_kind(destination_word) == Some(TraceHeapObjectKind::List)
                    && runtime.trace_heap_object_kind(source_word) == Some(TraceHeapObjectKind::List)
                {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let _ = self.guard_heap_object(
                        builder,
                        destination,
                        TraceHeapObjectKind::List,
                        exit,
                    );
                    let _ = self.guard_heap_object(
                        builder,
                        source,
                        TraceHeapObjectKind::List,
                        exit,
                    );
                    let step = self.runtime_gc_specialized(
                        op,
                        builder,
                        TRACE_RUNTIME_MODE_LIST_SPREAD,
                        &[],
                    )?;
                    let handled = builder.constant(TraceConstant::Bool(true));
                    self.write_gpr(builder, op.a, handled);
                    Ok(step)
                } else {
                    // Non-List sources intentionally return false so the lowerer can
                    // continue through the ordinary iterator protocol. Preserve that
                    // uncommon path exactly in the baseline helper.
                    self.runtime_gc_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Bool, TraceRep::Tagged)],
                    )
                }
            }

            // Object spread is similarly specialized for Map -> Map. Null source
            // is a pure no-op and needs no runtime boundary at all.
            MapSpread => {
                let destination = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                let destination_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.a)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let source_word = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;

                if source_word.0 == TAG_NULL {
                    let null = builder.constant(TraceConstant::Null);
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    builder.emit0(TraceInst::GuardEq { lhs: source, rhs: null, exit });
                    Ok(ExpectedStep::Exact(next))
                } else if runtime.trace_heap_object_kind(destination_word) == Some(TraceHeapObjectKind::Map)
                    && runtime.trace_heap_object_kind(source_word) == Some(TraceHeapObjectKind::Map)
                {
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let _ = self.guard_heap_object(
                        builder,
                        destination,
                        TraceHeapObjectKind::Map,
                        exit,
                    );
                    let _ = self.guard_heap_object(
                        builder,
                        source,
                        TraceHeapObjectKind::Map,
                        exit,
                    );
                    self.runtime_gc_specialized(
                        op,
                        builder,
                        TRACE_RUNTIME_MODE_MAP_SPREAD,
                        &[],
                    )
                } else {
                    self.runtime_gc_leaf(op, builder, &[])
                }
            }

            ListAppend | ListInsert => {
                let list_reg = Reg(op.a);
                let list_word = runtime
                    .trace_read_slot(FrameSlot::General(list_reg))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if runtime.trace_heap_object_kind(list_word) == Some(TraceHeapObjectKind::List) {
                    let list = self.read_gpr(builder, op.a, TraceType::Any, TraceRep::Tagged)?;
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    let _ = self.guard_heap_object(builder, list, TraceHeapObjectKind::List, exit);
                    if op.opcode == ListAppend && !runtime.trace_reactive_tracking_active() {
                        // ListAppend (list literals, comprehensions) has exactly
                        // the `list.push` semantics: contract check, barrier,
                        // Vec push and external-byte accounting, none of which
                        // can collect. The native push helper keeps the append
                        // inside the trace instead of a full GC-leaf runtime
                        // boundary; a declined push (shared list, contract
                        // violation) exits before any effect and replays here.
                        let value = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                        builder.emit0(TraceInst::HeapListPush { list, value, exit });
                        return Ok(ExpectedStep::Exact(next));
                    }
                    let mode = if op.opcode == ListAppend {
                        TRACE_RUNTIME_MODE_LIST_APPEND
                    } else {
                        TRACE_RUNTIME_MODE_LIST_INSERT
                    };
                    self.runtime_gc_specialized(op, builder, mode, &[])
                } else {
                    self.runtime_gc_leaf(op, builder, &[])
                }
            }

            Safepoint => self.runtime_gc_leaf(op, builder, &[]),

            // These allocators mutate runtime-owned heap/scheduler state but never
            // leave the current frame. A GC leaf preserves unrelated register SSA.
            AllocInstance | AllocForeign | MakeFiber => self.runtime_gc_leaf(
                op,
                builder,
                &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
            ),

            ImportVariable => {
                let observed = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                if let Some((expected_module, address)) =
                    runtime.trace_import_variable_access(observed, StringId(op.x))
                {
                    let module = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    let expected = builder.constant(TraceConstant::StableTagged(expected_module.0));
                    let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                    builder.emit0(TraceInst::GuardEq { lhs: module, rhs: expected, exit });
                    let value = builder.emit1(
                        TraceInst::LoadAbsoluteValue { address: address as u64 },
                        TraceType::Any,
                        TraceRep::Tagged,
                    );
                    self.write_gpr(builder, op.a, value);
                    Ok(ExpectedStep::Exact(next))
                } else {
                    self.runtime_leaf(
                        op,
                        builder,
                        &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                    )
                }
            }

            Catch => {
                // Catch may materialize a native RuntimeError into a new String and
                // always rewrites Special::Error in addition to A. Keep both slots
                // coherent while retaining every unrelated SSA value.
                let step = self.runtime_gc_leaf(
                    op,
                    builder,
                    &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                )?;
                builder.reload_slot_after_runtime(
                    FrameSlot::Special(SpecialReg::Error),
                    TraceType::Any,
                    TraceRep::Tagged,
                );
                Ok(step)
            }

            BindInterface => {
                let Some(descriptor) = function.chunk.type_guards.get(op.x as usize) else {
                    return Err(RecordingAbort::UnsupportedOpcode(op.opcode));
                };
                // Primitive bindings only validate a value; they install no
                // persistent heap contract. Keep them in native SSA instead of
                // synchronizing the frame and calling the interpreter on every
                // numeric assignment (e.g. twice per Mandelbrot iteration).
                if matches!(descriptor.expected, Type::Top | Type::Null | Type::Bool | Type::Num) {
                    let physical = runtime
                        .trace_read_slot(FrameSlot::General(Reg(op.b)))
                        .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                    let matches = match descriptor.expected {
                        Type::Top => true,
                        Type::Null => physical.0 == TAG_NULL,
                        Type::Bool => physical.0 == TAG_FALSE || physical.0 == TAG_TRUE,
                        Type::Num => word_is_num(physical),
                        _ => unreachable!(),
                    };
                    if !matches {
                        return Err(RecordingAbort::GuardFailedWhileRecording);
                    }
                    let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                    // A failed guard resumes at this binding so the ordinary
                    // checker still reports the original structural type error.
                    let result = self.guard_store_value(builder, source, &descriptor.expected, op.location.pc)
                        .expect("primitive bindings have native guards");
                    self.write_gpr(builder, op.a, result);
                    return Ok(ExpectedStep::Exact(next));
                }
                // Pure class checks (`Instance<C>`) install no contract and depend
                // only on the receiver class: guard the observed class natively. A
                // different class resumes at this binding, whose baseline handler
                // accepts or reports it exactly as before.
                let physical = runtime
                    .trace_read_slot(FrameSlot::General(Reg(op.b)))
                    .map_err(|_| RecordingAbort::GuardFailedWhileRecording)?;
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                if builder.proven_type(source) == Some(&descriptor.expected) {
                    self.write_gpr(builder, op.a, source);
                    return Ok(ExpectedStep::Exact(next));
                }
                if runtime.trace_value_satisfies_pure_type(physical, &descriptor.expected) {
                    if let Some(class) = runtime.trace_receiver_class(physical) {
                        let exit = builder.add_side_exit(ExitReason::GuardValue, op.location.pc);
                        let result = builder.emit1(
                            TraceInst::GuardClass { value: source, classes: vec![class], exit },
                            TraceType::Any,
                            TraceRep::Tagged,
                        );
                        builder.set_proven_type(result, descriptor.expected.clone());
                        self.write_gpr(builder, op.a, result);
                        return Ok(ExpectedStep::Exact(next));
                    }
                }
                let step = self.runtime_leaf(
                    op,
                    builder,
                    &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                )?;
                if let Some(result) = builder.slot_value(FrameSlot::General(Reg(op.a))) {
                    builder.set_proven_type(result, descriptor.expected.clone());
                }
                Ok(step)
            }

            // Structural installation is transactional in the VM. Creation
            // opcodes allocate complete, GC-rooted objects before publication;
            // the trace keeps its unrelated SSA values across one GC boundary.
            // LLVM uses the same TraceInst::Runtime GC-leaf ABI as Cranelift.
            ImplementInterfaceOrType => {
                let Some(crate::napalm_bytecode::SpecializedDescriptor::Contract { contract, .. }) =
                    function.chunk.specializations.get(op.x as usize)
                else { return Err(RecordingAbort::UnsupportedOpcode(op.opcode)); };
                // Rebinding an already installed identical contract is a no-op
                // at runtime (same rule as structural BindInterface above).
                let source = self.read_gpr(builder, op.b, TraceType::Any, TraceRep::Tagged)?;
                if builder.proven_type(source) == Some(contract) {
                    self.write_gpr(builder, op.a, source);
                    return Ok(ExpectedStep::Exact(next));
                }
                let step = self.runtime_gc_leaf(
                    op, builder, &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                )?;
                if let Some(result) = builder.slot_value(FrameSlot::General(Reg(op.a))) {
                    builder.set_proven_type(result, contract.clone());
                }
                Ok(step)
            }
            DefineArrayWithGenerics => self.runtime_gc_specialized(
                op, builder, TRACE_RUNTIME_MODE_OBJECT_FACTORY,
                &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
            ),
            NewObjectEmpty => match self.record_new_object(runtime, op, builder)? {
                Some(step) => Ok(step),
                // An empty Map gains nothing from the probe + TLAB + commit
                // protocol (two helper calls): keep AllocMap's runtime leaf.
                None => self.runtime_gc_leaf(
                    op, builder, &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                ),
            },
            NewInterfaceOrTypeObject | NewObjectShape
            | NewObjectWithProperties => match self.record_new_object(runtime, op, builder)? {
                Some(step) => Ok(step),
                None => self.runtime_gc_specialized(
                    op, builder, TRACE_RUNTIME_MODE_OBJECT_FACTORY,
                    &[(Reg(op.a), TraceType::Any, TraceRep::Tagged)],
                ),
            },
            NewClassInstance => {
                if let Some(step) = self.record_new_class_instance(runtime, program, function, op, builder)? {
                    return Ok(step);
                }
                // The constructor may grow the interpreter register stack.
                // RuntimeCall is the only safe trace boundary; its native mode
                // first attempts an inline Immix reservation and then executes
                // the constructor, refreshing the register pointers on return.
                builder.runtime_call(op.location,
                    BytecodePc(op.next_pc.0 | TRACE_RUNTIME_MODE_CONSTRUCTOR_FACTORY));
                Ok(ExpectedStep::RuntimeCall)
            }

            // Class creation/binding changes global layout or method-table epochs.
            // Keep those rare structural operations as full runtime boundaries.
            // Declarations are pure metadata assertions once BytecodeVerifier
            // has checked their canonical names/types. No native instruction or
            // runtime call is required in either Cranelift or LLVM.
            DefineInterface | DefineType => Ok(ExpectedStep::Exact(next)),

            CreateClass | BindMethod | BindForeignMethod
            | DefineClass | DefineDerivedClass
            | DefineClassWithImplements | DefineDerivedClassWithImplements => {
                // Class linking can relocate field slots and invalidate method
                // epochs. A full runtime transition preserves GC/deopt state and
                // is lowered by BOTH Cranelift and LLVM through TraceInst::Runtime.
                // The class definition itself is one interpreter dispatch and
                // one JIT runtime call; the absorbed method bindings are NOT
                // replayed as individual bytecodes.
                builder.runtime(op.location, op.next_pc, false);
                Ok(ExpectedStep::Runtime { terminal: false })
            }

            Return
            | Return2
            | Trap
            | FiberCall
            | FiberTry
            | FiberTransfer
            | FiberTransferError
            | FiberYield
            | FiberSuspend
            | Launch
            | FiberAbort => Err(RecordingAbort::UnsupportedOpcode(op.opcode)),

            // The remaining specialized opcodes are intentionally unrecordable
            // until their interpreter and trace semantics are implemented.
            _ => Err(RecordingAbort::UnsupportedOpcode(op.opcode)),
        }
    }

    fn install_loop_phis(
        &self,
        builder: &mut crate::napalm_trace_ir::TraceBuilder,
    ) -> Result<(), RecordingAbort> {
        builder.ensure_loop_entries();
        // Collect root-frame entry values first. We must not mutate the vector
        // while iterating it.
        let entries: Vec<(FrameSlot, TraceValueId, TraceType, TraceRep)> = builder
            .trace()
            .values
            .iter()
            .filter_map(|value| match &value.origin {
                TraceValueOrigin::EntrySlot { frame, slot } if frame.0 == 0 => {
                    Some((*slot, value.id, value.ty, value.rep))
                }
                _ => None,
            })
            .collect();

        for (slot, initial, ty, rep) in entries {
            let Some(final_value) = builder.slot_value(slot) else {
                continue;
            };
            let final_value = builder.trace().canonical_value(final_value);
            let initial_canonical = builder.trace().canonical_value(initial);
            if final_value == initial_canonical {
                continue;
            }

            let final_rep = builder.trace().value(final_value).unwrap().rep;
            if final_rep != rep {
                // Reinterpret preserves physical bits; it is not a semantic
                // conversion between Tagged/Int32/F64. Compiling such a backedge
                // can feed invalid bits into the next native iteration. Until the
                // trace IR grows an explicit representation bridge, keep this loop
                // in the baseline interpreter.
                return Err(RecordingAbort::RepresentationConflict);
            }

            let initial_semantic = builder.proven_type(initial).cloned();
            let backedge_semantic = builder.proven_type(final_value).cloned();
            let phi = builder.add_loop_phi(slot, initial, ty, rep);
            if let Some(header) = builder.entry_type(slot).cloned() {
                // The static type at the loop header holds on every arrival,
                // the backedge included.
                builder.set_proven_type(phi, header);
            } else if let (Some(initial), Some(backedge)) = (initial_semantic, backedge_semantic) {
                let joined = initial.flow_join(&backedge);
                if !matches!(joined, Type::Top) {
                    builder.set_proven_type(phi, joined);
                }
            }

            // Rewrite uses *inside the iteration* from the original entry value to
            // the loop-carried value. Do not rewrite LoopPhi.initial itself.
            {
                let trace = builder.trace_mut();

                for node in &mut trace.nodes {
                    node.kind.replace_operand(initial, phi);
                }
                for exit in &mut trace.exits {
                    for frame in &mut exit.frames {
                        if !frame.writes.iter().any(|write| write.slot == slot) {
                            frame.writes.push(crate::napalm_trace_ir::SnapshotWrite {
                                slot,
                                kind: RegisterKind::Value,
                                target_rep: rep,
                                value: SnapshotValue::Value(phi),
                            });
                        }
                        for write in &mut frame.writes {
                            if write.value == SnapshotValue::Value(initial) {
                                write.value = SnapshotValue::Value(phi);
                            }
                        }
                    }
                }
                for existing in &mut trace.loop_phis {
                    if existing.value == phi {
                        continue;
                    }
                    if existing.backedge == Some(initial) {
                        existing.backedge = Some(phi);
                    }
                }
                trace.terminator.replace_operand(initial, phi);
            }

            builder
                .set_loop_backedge(phi, final_value)
                .map_err(|_| RecordingAbort::RepresentationConflict)?;
        }

        Ok(())
    }

    fn record<R: TraceRuntime>(
        &self,
        runtime: &mut R,
    ) -> Result<Trace, RecordOutcome> {
        self.record_impl(runtime, RecordingMode::RootLoop)
    }

    fn record_side<R: TraceRuntime>(
        &self,
        runtime: &mut R,
        close_at: TraceLocation,
        link_to: TraceId,
    ) -> Result<Trace, RecordOutcome> {
        self.record_impl(runtime, RecordingMode::Side { close_at, link_to })
    }

    fn record_impl<R: TraceRuntime>(
        &self,
        runtime: &mut R,
        mode: RecordingMode,
    ) -> Result<Trace, RecordOutcome> {
        let program_ptr = runtime.trace_program() as *const BytecodeProgram;
        let program = unsafe { &*program_ptr };

        let function = program
            .function(self.anchor.function)
            .ok_or_else(|| RecordOutcome::Fatal(TracingJitError::Record {
                location: self.anchor,
                message: "trace anchor references unknown function".to_owned(),
            }))?;

        let (kind, close_at) = match mode {
            RecordingMode::RootLoop => (TraceKind::Loop, self.anchor),
            RecordingMode::Entry => (TraceKind::Entry, self.anchor),
            RecordingMode::Side { close_at, .. } => (TraceKind::Side, close_at),
        };
        if close_at.function != self.anchor.function {
            return Err(RecordOutcome::Abort(RecordingAbort::LeftFunction));
        }

        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            self.trace_id,
            TraceAnchor {
                kind,
                location: self.anchor,
            },
        );
        builder.reserve_for_recording(self.options.max_trace_steps);
        // Napalm annotations are enforced contracts: the WIR type of every live
        // register at the anchor is a fact about the values entering the trace.
        builder.set_entry_types(
            function
                .chunk
                .types_at(self.anchor.pc)
                .iter()
                .map(|(reg, ty)| (FrameSlot::General(*reg), ty.clone())),
        );

        for (reg, constant) in function.chunk.constants_at(self.anchor.pc) {
            let constant = match constant {
                Constant::Null => TraceConstant::Null,
                Constant::Bool(value) => TraceConstant::Bool(*value),
                Constant::Num(value) => TraceConstant::NumBits(
                    if value.is_nan() { CANONICAL_NAN } else { value.to_bits() }
                ),
                Constant::Int32(value) => TraceConstant::Int32(*value),
                Constant::String(_) => continue,
            };
            let value = builder.constant(constant);
            self.write_gpr(&mut builder, reg.0, value);
        }

        let mut steps = 0usize;
        let mut runtime_end = false;
        let mut visited = HashSet::with_capacity_and_hasher(self.options.max_trace_steps.min(4096), Default::default());

        loop {
            if steps >= self.options.max_trace_steps {
                if matches!(mode, RecordingMode::Entry) { break; }
                return Err(RecordOutcome::Abort(RecordingAbort::TraceTooLong));
            }

            let location = runtime.trace_current_location();
            if location.function != self.anchor.function {
                return Err(RecordOutcome::Abort(RecordingAbort::LeftFunction));
            }
            // A root loop recorded on its final iteration would otherwise keep
            // "recording" the rest of the function (calls run as single runtime
            // steps, with the tracing manager checked out) until some later
            // abort: stop as soon as the path leaves the loop body.
            if matches!(mode, RecordingMode::RootLoop)
                && self.loop_body.as_ref().is_some_and(|body| !body.contains(&location.pc.0))
            {
                return Err(RecordOutcome::Abort(RecordingAbort::LeftLoop));
            }

            if matches!(mode, RecordingMode::Entry) && runtime.trace_is_loop_header(location) {
                break;
            }
            if steps > 0 && location == close_at {
                break;
            }
            if !visited.insert(location) {
                // Side traces may join a parent root, but they still must not
                // contain an unrelated cycle: that would require a region CFG.
                return Err(RecordOutcome::Abort(RecordingAbort::NestedCycle(location)));
            }

            let function = program
                .function(location.function)
                .ok_or_else(|| RecordOutcome::Fatal(TracingJitError::Record {
                    location,
                    message: "current function disappeared during recording".to_owned(),
                }))?;

            let op = decode_at(program, location).map_err(RecordOutcome::Fatal)?;

            if runtime.trace_current_op_touches_shared() {
                return Err(RecordOutcome::Abort(RecordingAbort::UnsupportedOpcode(op.opcode)));
            }

            let expected = if matches!(mode, RecordingMode::Entry) {
                // A boundary may be discovered after speculative guards have been
                // emitted. Keep supported synchronous boundaries in the entry trace;
                // otherwise roll the speculative lowering back and close the prefix.
                let checkpoint = builder.clone();
                match self.translate_native(runtime, program, function, &op, &mut builder) {
                    Ok(step @ ExpectedStep::Exact(next)) if next.pc.0 > location.pc.0
                        && !visited.contains(&next) => step,
                    Ok(step @ ExpectedStep::Inlined { next, .. }) if next.pc.0 > location.pc.0
                        && !visited.contains(&next) => step,
                    Ok(step @ ExpectedStep::Region { next, .. }) if next.pc.0 > location.pc.0
                        && !visited.contains(&next) => step,
                    // Synchronous call/runtime boundaries can remain inside an
                    // entry trace as long as the helper returns to the same frame.
                    // The recording loop below validates the exact continuation
                    // after executing the boundary and stops cleanly otherwise.
                    Ok(step @ ExpectedStep::RuntimeCall) => step,
                    Ok(step @ ExpectedStep::Runtime { terminal: false }) => step,
                    Ok(step @ ExpectedStep::RuntimeFused { next, .. })
                        if next.pc.0 > location.pc.0 && !visited.contains(&next) => step,
                    Ok(_) | Err(_) => {
                        builder = checkpoint;
                        break;
                    }
                }
            } else {
                self.translate_op(runtime, program, function, &op, &mut builder)
                    .map_err(RecordOutcome::Abort)?
            };

            // A synchronized boundary continues natively only when it resumes at
            // this continuation (otherwise the trace ends below), so the static
            // register types there describe every value reloaded after it,
            // including the call result typed by the static WIR passes.
            let resume = match expected {
                ExpectedStep::RuntimeCall | ExpectedStep::Runtime { terminal: false } => Some(op.next_pc),
                ExpectedStep::RuntimeFused { next, .. } => Some(next.pc),
                _ => None,
            };
            if let Some(resume) = resume {
                let mut types: Vec<(FrameSlot, Type)> = function
                    .chunk
                    .types_at(resume)
                    .iter()
                    .map(|(reg, ty)| (FrameSlot::General(*reg), ty.clone()))
                    .collect();
                // A statically bound callee also proves its own result type.
                if op.opcode == Opcode::CallDirect && matches!(expected, ExpectedStep::RuntimeCall) {
                    let destination = FrameSlot::General(Reg(op.a));
                    if let Some(callee) = program.function(FuncId(op.x)) {
                        if !matches!(callee.result_type, Type::Top)
                            && !types.iter().any(|(slot, _)| *slot == destination)
                        {
                            types.push((destination, callee.result_type.clone()));
                        }
                    }
                }
                builder.set_boundary_types(types);
            }

            let mut step = match expected {
                ExpectedStep::RuntimeCall => runtime.trace_execute_call_to_return(),
                _ => runtime.trace_execute_unfused_step(),
            }
            .map_err(|error| RecordOutcome::Fatal(runtime_error(error)))?;

            let mut recorded_bytecodes = 1usize;
            if let ExpectedStep::Region { next, max_steps } = expected {
                while step.after != next && recorded_bytecodes < max_steps {
                    if !step.running || step.frame_changed {
                        return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
                    }
                    step = runtime.trace_execute_unfused_step()
                        .map_err(|error| RecordOutcome::Fatal(runtime_error(error)))?;
                    recorded_bytecodes += 1;
                }
                if !step.running || step.frame_changed || step.after != next {
                    return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
                }
                step = TraceStep::simple(location, next);
            }
            if let ExpectedStep::RuntimeFused { next, bytecodes } = expected {
                recorded_bytecodes = bytecodes.max(1);
                for _ in 1..recorded_bytecodes {
                    if !step.running || step.frame_changed {
                        break;
                    }
                    step = runtime
                        .trace_execute_unfused_step()
                        .map_err(|error| RecordOutcome::Fatal(runtime_error(error)))?;
                }
                if step.running && !step.frame_changed && step.after == next {
                    step = TraceStep::simple(location, next);
                }
            }

            if let ExpectedStep::Inlined { next, callee, steps: callee_steps } = expected {
                // A callee already compiled by the whole-function tier runs to
                // completion within the call step. The inlined trace code does not
                // depend on how the recording run executed it, only on returning
                // to the caller's continuation.
                let completed = step.running
                    && step.after == next
                    && runtime.trace_current_location() == next;
                if !completed
                    && (!step.running || step.after != TraceLocation::new(callee, BytecodePc(0)))
                {
                    return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
                }
                // Run the inlined call tree until it returns to the caller's
                // continuation. Nested frames may be entered and left; a nested
                // callee owned by the whole-function tier completes in a single
                // step, so `callee_steps` is an upper bound, not an exact count.
                // (Inlined targets never include the caller's own function.)
                let mut budget = if completed { 0 } else { callee_steps };
                while !(step.running && step.after == next && runtime.trace_current_location() == next) {
                    if budget == 0 || !step.running {
                        return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
                    }
                    step = runtime.trace_execute_unfused_step()
                        .map_err(|error| RecordOutcome::Fatal(runtime_error(error)))?;
                    budget -= 1;
                }
                if !step.running || step.after != next {
                    return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
                }
                // The bounded leaf returned to the original caller. Its frame
                // transitions are absent from native code and all deopts replay
                // the original call with the caller snapshot.
                step = TraceStep::simple(location, next);
                builder.trace_mut().stats.recorded_bytecodes += callee_steps;
            }

            steps = steps.saturating_add(recorded_bytecodes);
            let recorded_total = builder
                .trace()
                .stats
                .recorded_bytecodes
                .saturating_add(recorded_bytecodes);
            builder.trace_mut().stats.recorded_bytecodes = recorded_total;

            if let ExpectedStep::RuntimeFused { next, .. } = expected {
                if !step.running || step.frame_changed || step.after != next {
                    runtime_end = true;
                    break;
                }
                continue;
            }

            if let ExpectedStep::Runtime { terminal } = expected {
                if terminal || !step.running || step.frame_changed
                    || step.after != TraceLocation::new(location.function, op.next_pc)
                {
                    runtime_end = true;
                    break;
                }
                continue;
            }
            if matches!(expected, ExpectedStep::RuntimeCall) {
                if !step.running || step.frame_changed
                    || step.after != TraceLocation::new(location.function, op.next_pc)
                {
                    runtime_end = true;
                    break;
                }
                continue;
            }

            if !step.running {
                return Err(RecordOutcome::Abort(RecordingAbort::InterpreterStopped));
            }
            if step.frame_changed {
                return Err(RecordOutcome::Abort(RecordingAbort::FrameChanged));
            }
            if matches!(mode, RecordingMode::RootLoop)
                && step.after.pc.0 < self.anchor.pc.0
                && step.after.pc.0 < location.pc.0
            {
                // An inner loop can finish on the recording iteration. Walking
                // through its enclosing loop and back to this header does not
                // record an iteration of the inner loop.
                return Err(RecordOutcome::Abort(RecordingAbort::EnclosingLoop));
            }
            if step.before != location {
                return Err(RecordOutcome::Fatal(TracingJitError::Record {
                    location,
                    message: "runtime executed a different bytecode than recorder decoded".to_owned(),
                }));
            }

            if let ExpectedStep::Exact(expected_location)
                | ExpectedStep::Inlined { next: expected_location, .. }
                | ExpectedStep::Region { next: expected_location, .. } = expected {
                if step.after != expected_location {
                    return Err(RecordOutcome::Fatal(TracingJitError::Record {
                        location,
                        message: format!(
                            "recorded path mismatch: expected {:?}:{}, runtime reached {:?}:{}",
                            expected_location.function,
                            expected_location.pc.0,
                            step.after.function,
                            step.after.pc.0
                        ),
                    }));
                }
            }
        }

        if steps == 0 {
            return Err(RecordOutcome::Abort(RecordingAbort::PathDidNotClose));
        }

        if builder.has_runtime_calls() {
            builder.prepare_memory_loop();
        }

        let side_terminal_exit = match mode {
            RecordingMode::Entry => {
                if runtime_end {
                    // The recorded boundary did not synchronously return to the
                    // expected continuation (throw/suspend/frame change/etc.).
                    // RuntimeCall already returns directly on that cold path; if
                    // a later execution does return normally, stop at the same
                    // epoch instead of using a snapshot from a different frame.
                    builder.set_terminator(TraceTerminator::RuntimeReturn);
                    None
                } else {
                    let exit = builder.add_side_exit(
                        ExitReason::GuardValue,
                        runtime.trace_current_location().pc,
                    );
                    builder.set_terminator(TraceTerminator::Exit(exit));
                    None
                }
            }
            RecordingMode::RootLoop => {
                if !builder.has_runtime_calls() {
                    self.install_loop_phis(&mut builder).map_err(RecordOutcome::Abort)?;
                }
                // Synchronized collection/call helpers still produce native
                // loops. Their registers are committed by prepare_memory_loop,
                // but they need the same watchdog exit as pure SSA loops.
                if !runtime_end && self.options.native_loop_iteration_budget != 0 {
                    builder.add_native_budget_exit(self.anchor.pc);
                }
                builder.set_terminator(if runtime_end {
                    TraceTerminator::RuntimeReturn
                } else {
                    TraceTerminator::LoopBack
                });
                None
            }
            RecordingMode::Side { close_at, .. } => {
                if runtime_end {
                    builder.set_terminator(TraceTerminator::RuntimeReturn);
                    None
                } else {
                    // Keep the interpreter location until liveness pruning has run;
                    // afterwards this exit is retargeted to the parent native trace.
                    let exit = builder.add_side_exit(ExitReason::GuardValue, close_at.pc);
                    builder.set_terminator(TraceTerminator::Exit(exit));
                    Some(exit)
                }
            }
        };

        let mut trace = builder.finish().map_err(|errors| {
            RecordOutcome::Fatal(TracingJitError::TraceVerification(
                errors.into_iter().map(|error| error.to_string()).collect(),
            ))
        })?;

        prune_dead_snapshot_writes(program, &mut trace);

        if self.options.optimize_trace_ir {
            crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut trace).map_err(|errors| {
                RecordOutcome::Fatal(TracingJitError::TraceVerification(
                    errors.into_iter().map(|error| error.to_string()).collect(),
                ))
            })?;
        }

        if let (RecordingMode::Side { link_to, .. }, Some(exit)) = (mode, side_terminal_exit) {
            if let Some(side_exit) = trace.exits.get_mut(exit.0 as usize) {
                side_exit.target = ExitTarget::Trace(link_to);
                side_exit.linked_trace = Some(link_to);
            }
            verify_trace(&trace).map_err(|errors| {
                RecordOutcome::Fatal(TracingJitError::TraceVerification(errors))
            })?;
        }

        Ok(trace)
    }
}

fn prune_dead_snapshot_writes(program: &BytecodeProgram, trace: &mut Trace) {
    let mut pruned = 0usize;
    for exit in &mut trace.exits {
        let ExitTarget::Interpreter(location) = exit.target else { continue; };
        let Some(live) = program
            .function(location.function)
            .and_then(|function| function.chunk.live_registers_at(location.pc))
        else {
            // Missing metadata must be conservative: preserve the whole snapshot.
            continue;
        };

        for frame in &mut exit.frames {
            let before = frame.writes.len();
            frame.writes.retain(|write| match write.slot {
                FrameSlot::General(reg) => live.general_is_live(reg),
                // ARG/RET/special banks do not currently have SSA-allocation
                // liveness metadata. Keep them conservatively.
                FrameSlot::Argument(_) | FrameSlot::Return(_) | FrameSlot::Special(_) => true,
            });
            pruned += before - frame.writes.len();
        }
    }
    trace.stats.pruned_snapshot_writes = trace.stats.pruned_snapshot_writes.saturating_add(pruned);
}

enum RecordOutcome {
    Abort(RecordingAbort),
    Fatal(TracingJitError),
}

#[derive(Clone, Copy, Debug)]
enum ExpectedStep {
    Exact(TraceLocation),
    Inlined { next: TraceLocation, callee: FuncId, steps: usize },
    Region { next: TraceLocation, max_steps: usize },
    Runtime { terminal: bool },
    /// One generated runtime helper replaces several contiguous baseline
    /// bytecodes. Recording executes all `bytecodes` to validate exact semantics.
    RuntimeFused { next: TraceLocation, bytecodes: usize },
    RuntimeCall,
}

fn special_reg(index: u8) -> Option<SpecialReg> {
    match index {
        0 => Some(SpecialReg::This),
        1 => Some(SpecialReg::Closure),
        2 => Some(SpecialReg::Module),
        3 => Some(SpecialReg::Fiber),
        4 => Some(SpecialReg::CallerFiber),
        5 => Some(SpecialReg::Error),
        6 => Some(SpecialReg::ResumeValue),
        7 => Some(SpecialReg::ForeignContext),
        8 => Some(SpecialReg::Scratch0),
        9 => Some(SpecialReg::Scratch1),
        10 => Some(SpecialReg::Scratch2),
        11 => Some(SpecialReg::Scratch3),
        _ => None,
    }
}

fn cmp_from_opcode(opcode: Opcode) -> CmpKind {
    match opcode {
        Opcode::ICmpEq | Opcode::FCmpEq => CmpKind::Eq,
        Opcode::ICmpNe | Opcode::FCmpNe => CmpKind::Ne,
        Opcode::ICmpLt | Opcode::FCmpLt => CmpKind::Lt,
        Opcode::ICmpLe | Opcode::FCmpLe => CmpKind::Le,
        Opcode::ICmpGt | Opcode::FCmpGt => CmpKind::Gt,
        Opcode::ICmpGe | Opcode::FCmpGe => CmpKind::Ge,
        _ => unreachable!("non-comparison opcode"),
    }
}

// =============================================================================
// Sparse side-exit plans
// =============================================================================

#[derive(Clone, Copy, Debug)]
enum ExitWriteSource {
    Constant(TraceConstant),
    Dynamic(u16),
    /// A sunk object (index into the exit's `virtuals`), written by Rust after
    /// materialization.
    Virtual(u32),
}

/// One word a native exit stores into `TraceActivation::exit_virtual_words`
/// for Rust to materialize sunk objects from.
#[derive(Clone, Copy, Debug)]
enum ExitVirtualWord {
    /// The VM-local shape id / class key of the object (relocated binding).
    Kind(TraceObjectKind),
    /// A field value, materialized as a tagged word (`dynamic_values` index).
    Dynamic(u16),
}

/// Words per side exit available for sunk-object materialization.
pub const TRACE_EXIT_VIRTUAL_WORDS: usize = 64;

/// Binding that relocates the layout id of a trace-allocated object.
fn object_kind_binding(kind: TraceObjectKind) -> (VmBindingKind, u64) {
    match kind {
        TraceObjectKind::ShapedMap { shape, .. } => (VmBindingKind::ShapeId, shape as u64),
        TraceObjectKind::Instance { class, .. } => (VmBindingKind::ClassKey, class),
    }
}

/// Start of each sunk object's words in `exit_virtual_words`: the relocated
/// kind id, then one word per field (unused for Constant/Virtual fields).
pub(crate) fn virtual_word_bases(virtuals: &[TraceVirtualObject]) -> smallvec::SmallVec<[usize; 4]> {
    let mut next = 0usize;
    virtuals.iter().map(|object| {
        let base = next;
        next += object.words();
        base
    }).collect()
}

/// Total `exit_virtual_words` an exit with these sunk objects needs.
pub(crate) fn virtual_word_count(virtuals: &[TraceVirtualObject]) -> usize {
    virtuals.iter().map(TraceVirtualObject::words).sum()
}

#[derive(Clone, Copy, Debug)]
struct CompiledExitValue {
    value: TraceValueId,
    target_rep: TraceRep,
}

#[derive(Clone, Copy, Debug)]
struct CompiledExitWrite {
    slot: FrameSlot,
    kind: RegisterKind,
    target_rep: TraceRep,
    source: ExitWriteSource,
}

#[derive(Clone, Debug)]
struct CompiledExitPlan {
    id: SideExitId,
    target: ExitTarget,
    writes: Vec<CompiledExitWrite>,
    dynamic_values: Vec<CompiledExitValue>,
    /// Words stored for sunk-object materialization: (index into
    /// `TraceActivation::exit_virtual_words`, source).
    virtual_words: Vec<(u16, ExitVirtualWord)>,
    /// Runtime-owned String/BuiltinClass constants cannot be reconstructed by
    /// generated code, so exits containing them keep manager-level stitching.
    /// Neither can sunk objects: allocating them needs the VM.
    native_linkable: bool,
}

impl CompiledExitPlan {
    fn from_exit(trace: &Trace, exit: &SideExit) -> Result<Self, TracingJitError> {
        if exit.frames.len() != 1 {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: format!(
                    "native tier currently supports one existing frame per exit, got {}",
                    exit.frames.len()
                ),
            });
        }

        let frame = &exit.frames[0];
        if !matches!(
            frame.disposition,
            FrameDisposition::Existing { depth_from_top: 0 }
        ) {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: "native tier cannot yet recreate inlined Napalm frames".to_owned(),
            });
        }

        let mut dynamic_values = Vec::<CompiledExitValue>::new();
        let mut dynamic_index = HashMap::<(TraceValueId, TraceRep), u16>::default();
        let mut writes = Vec::with_capacity(frame.writes.len());
        let mut dynamic = |value: TraceValueId, target_rep: TraceRep| -> Result<u16, TracingJitError> {
            let value = trace.canonical_value(value);
            let key = (value, target_rep);
            if let Some(index) = dynamic_index.get(&key).copied() {
                return Ok(index);
            }
            if dynamic_values.len() >= MAX_TRACE_EXIT_VALUES {
                return Err(TracingJitError::CraneliftLowering {
                    trace: trace.id,
                    message: "side exit exceeds TraceActivation exit buffer".to_owned(),
                });
            }
            let index = dynamic_values.len() as u16;
            dynamic_values.push(CompiledExitValue { value, target_rep });
            dynamic_index.insert(key, index);
            Ok(index)
        };

        for write in &frame.writes {
            let source = match write.value {
                SnapshotValue::Constant(constant) => ExitWriteSource::Constant(constant),
                SnapshotValue::Value(value) => ExitWriteSource::Dynamic(dynamic(value, write.target_rep)?),
                SnapshotValue::Virtual(index) => ExitWriteSource::Virtual(index),
            };

            writes.push(CompiledExitWrite {
                slot: write.slot,
                kind: write.kind,
                target_rep: write.target_rep,
                source,
            });
        }

        if virtual_word_count(&exit.virtuals) > TRACE_EXIT_VIRTUAL_WORDS {
            return Err(TracingJitError::CraneliftLowering {
                trace: trace.id,
                message: "side exit exceeds the sunk-object materialization buffer".to_owned(),
            });
        }
        let mut virtual_words = Vec::new();
        for (object, base) in exit.virtuals.iter().zip(virtual_word_bases(&exit.virtuals)) {
            virtual_words.push((base as u16, ExitVirtualWord::Kind(object.kind)));
            // Fields, then (carried objects) the first-iteration flag and the
            // object the loop was entered with.
            for (word, value) in object.values().enumerate() {
                if let SnapshotValue::Value(value) = *value {
                    let index = dynamic(value, TraceRep::Tagged)?;
                    virtual_words.push(((base + 1 + word) as u16, ExitVirtualWord::Dynamic(index)));
                }
            }
        }

        let native_linkable = exit.virtuals.is_empty() && writes.iter().all(|write| {
            !matches!(
                write.source,
                ExitWriteSource::Constant(TraceConstant::String(_) | TraceConstant::BuiltinClass(_))
            )
        });

        Ok(Self {
            id: exit.id,
            target: exit.target,
            writes,
            dynamic_values,
            virtual_words,
            native_linkable,
        })
    }
}

// =============================================================================
// Cranelift lowering
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum VmBindingKind {
    StableTagged,
    ValueAddress,
    ProfileCounterAddress,
    ClassKey,
    MethodEpoch,
    ShapeId,
    DenseSlot,
    FieldSlot,
    PreparedFunctionIndex,
    /// Address of this trace's worker-local profile counters (see
    /// `CompiledTrace::profile`). Always the last binding slot.
    ProfileCounters,
}

/// Cross-worker meaning of one VM-local relocation slot. Unlike `VmBindingKey`,
/// these values contain no pointer, heap handle, worker-local class slot or
/// prepared-function index.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum VmBindingDescriptor {
    ProgramString(StringId),
    /// The VM's internal one-character ASCII String List.
    AsciiCharTable,
    ModuleVariable { module: ModuleId, slot: u32 },
    StaticField { class: ClassId, slot: u32 },
    /// The VM word a computed property's validation epoch is compared with.
    ReactiveHitEpoch,
    ProfileCounter { function: FuncId, counter: u32 },
    BuiltinClassKey(u64),
    NominalClassKey { kind: u8, class: ClassId },
    MethodEpoch(u64),
    DenseSlot(u32),
    FieldSlot(u32),
    PreparedFunction(FuncId),
    /// Worker-local profile counter array, allocated by each instantiation.
    ProfileCounters,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct VmBindingKey {
    kind: VmBindingKind,
    raw: u64,
}

/// Per-trace VM-binding slot table. It holds one entry per distinct binding a
/// trace references (usually a handful) and is cloned into every lowering
/// member and LLVM job, so an inline map avoids both the allocation and the
/// keyed-hash probe.
type VmBindingSlots = SmallMap<VmBindingKey, u32>;

impl VmBindingKey {
    #[inline]
    const fn new(kind: VmBindingKind, raw: u64) -> Self {
        Self { kind, raw }
    }
}

struct CompiledTrace {
    trace: Trace,
    code_ptr: *const u8,
    entry: NativeTraceFn,
    dispatcher: NativeDispatcherFn,
    /// Relocation words consumed through TraceActivation::vm_bindings. These are
    /// always worker-local even when the executable body is shared.
    vm_bindings: Box<[u64]>,
    /// Binding categories stay attached to the local instance so StableTagged
    /// constants and diagnostics can be reconstructed without inspecting code.
    vm_binding_keys: Box<[VmBindingKey]>,
    exits: Vec<CompiledExitPlan>,
    exit_hits: Vec<u32>,
    side_trace_attempted: Vec<bool>,
    /// Dense child TraceId per exit. u32::MAX means manager-level side exit. The
    /// boxed allocation has a stable address consumed by generated code.
    native_links: Box<[u32]>,
    /// Root loop owning this trace tree and depth from that root.
    root_trace: TraceId,
    tree_depth: u8,
    /// Stable repository identity for either a private fallback generation or an
    /// adopted shared executable generation.
    shared_trace: Option<SharedTraceVersion>,
    /// Keeps repository metadata alive explicitly for traces using shared code.
    _shared_code: Option<Arc<SharedCompiledCode>>,
    /// Keeps the repository compiler/JITModule alive for the shared entry pointer.
    _shared_repository_owner: Option<Arc<SharedJitRepository>>,
    /// Consecutive entries that did too little work to amortize a transition.
    /// A long streak requests a temporary cooldown in the interpreter.
    short_exit_streak: u16,
    /// Manager entries into this trace and the native loop iterations those
    /// activations completed (both backends report them; the instrumented
    /// `profile` is written by Cranelift code only).
    activations: u64,
    activation_iterations: u64,
    debug_text: Option<String>,
    /// Native visits since installation: manager entries plus completed native
    /// loop iterations reported by side exits. Drives the LLVM tier.
    tier_visits: u64,
    llvm: LlvmTierState,
    /// LLVM code (single or region) has been installed for this trace once, so
    /// a failed recompilation leaves working LLVM code behind.
    llvm_has_code: bool,
    /// A region headed by this trace failed to compile: compile it alone, and
    /// never pull it into another region.
    llvm_region_failed: bool,
    /// Worker-local profile written by the instrumented (Cranelift) code:
    /// `[entries, completed native iterations, exit 0 hits, exit 1 hits, ...]`.
    /// Exit hits include natively linked exits that never reach the manager.
    /// The LLVM tier turns it into PGO metadata. The boxed array never moves;
    /// its address lives in the trace's VM-binding table.
    profile: Box<[AtomicU64]>,
}

const PROFILE_ENTRIES: usize = 0;
const PROFILE_ITERATIONS: usize = 1;
const PROFILE_EXIT_BASE: usize = 2;

/// Allocate a trace's profile counters and patch their address into its
/// worker-local VM-binding table (`VmBindingKind::ProfileCounters` slot).
fn install_profile_counters(
    vm_bindings: &mut [u64],
    keys: &[VmBindingKey],
    exit_count: usize,
) -> Box<[AtomicU64]> {
    let profile: Box<[AtomicU64]> = (0..PROFILE_EXIT_BASE + exit_count).map(|_| AtomicU64::new(0)).collect();
    if let Some(slot) = keys.iter().position(|key| key.kind == VmBindingKind::ProfileCounters) {
        vm_bindings[slot] = profile.as_ptr() as u64;
    }
    profile
}

/// Snapshot of one trace profile, as consumed by the LLVM tier.
#[derive(Clone, Debug, Default)]
pub(crate) struct TraceProfile {
    pub(crate) entries: u64,
    pub(crate) iterations: u64,
    pub(crate) exit_hits: Vec<u64>,
}

impl CompiledTrace {
    fn profile_snapshot(&self) -> TraceProfile {
        let read = |index: usize| self.profile.get(index).map_or(0, |counter| counter.load(Ordering::Relaxed));
        TraceProfile {
            entries: read(PROFILE_ENTRIES),
            iterations: read(PROFILE_ITERATIONS),
            exit_hits: (0..self.exits.len()).map(|exit| read(PROFILE_EXIT_BASE + exit)).collect(),
        }
    }
}

/// LLVM tier state of one installed trace.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LlvmTierState {
    /// Running Cranelift code, not yet hot enough.
    Cold,
    /// LLVM compilation requested; the ticket guards against stale results.
    Queued { ticket: u64 },
    /// Running LLVM code.
    Installed,
    /// LLVM could not compile this trace; Cranelift code stays installed.
    Failed,
}

impl CompiledTrace {
    #[inline]
    fn code_ptr(&self) -> *const u8 {
        self.code_ptr
    }
}

struct CraneliftBackend {
    module: JITModule,
    context: codegen::Context,
    function_context: FunctionBuilderContext,
    dispatcher: NativeDispatcherFn,
    /// Directly imported scalar helpers keyed by their native address.
    scalar_helpers: SmallMap16<usize, ClifFuncId>,
}

impl CraneliftBackend {
    fn new(options: &TracingJitOptions) -> Result<Self, String> {
        let mut flag_builder = settings::builder();
        flag_builder
            .set("opt_level", options.cranelift_opt_level.as_setting())
            .map_err(|error| format!("invalid Cranelift opt_level: {error}"))?;
        flag_builder
            .set(
                "enable_verifier",
                if options.cranelift_enable_verifier { "true" } else { "false" },
            )
            .map_err(|error| format!("cannot configure Cranelift verifier: {error}"))?;
        flag_builder
            .set("enable_alias_analysis", "true")
            .map_err(|error| format!("cannot enable Cranelift alias analysis: {error}"))?;
        flag_builder
            .set("use_colocated_libcalls", "false")
            .map_err(|error| format!("cannot configure Cranelift libcalls: {error}"))?;
        flag_builder
            .set(
                "is_pic",
                if cfg!(target_arch = "x86_64") { "true" } else { "false" },
            )
            .map_err(|error| format!("cannot configure Cranelift PIC mode: {error}"))?;

        let isa_builder = cranelift::native::builder()
            .map_err(|error| format!("Cranelift does not support this host: {error}"))?;
        let isa = isa_builder
            .finish(settings::Flags::new(flag_builder))
            .map_err(|error| format!("cannot build Cranelift host ISA: {error}"))?;

        let mut jit_builder = JITBuilder::with_isa(isa, default_libcall_names());
        let scalar_symbols: [(&str, usize); 7] = [
            ("napalm_jit_frem", native_frem as usize),
            ("napalm_jit_round", native_round as usize),
            ("napalm_jit_sin", native_sin as usize),
            ("napalm_jit_cos", native_cos as usize),
            ("napalm_jit_tan", native_tan as usize),
            ("napalm_jit_log", native_log as usize),
            ("napalm_jit_exp", native_exp as usize),
        ];
        for &(name, address) in &scalar_symbols {
            jit_builder.symbol(name, address as *const u8);
        }

        let mut module = JITModule::new(jit_builder);
        if module.target_config().pointer_type() != types::I64 {
            return Err("NapalmJIT's NaN-boxed native tier currently requires a 64-bit host".to_owned());
        }

        let mut unary_signature = module.make_signature();
        unary_signature.params.push(AbiParam::new(types::F64));
        unary_signature.returns.push(AbiParam::new(types::F64));
        let mut binary_signature = module.make_signature();
        binary_signature.params.push(AbiParam::new(types::F64));
        binary_signature.params.push(AbiParam::new(types::F64));
        binary_signature.returns.push(AbiParam::new(types::F64));

        let mut scalar_helpers = SmallMap16::new();
        for &(name, address) in &scalar_symbols {
            let signature = if address == native_frem as usize {
                &binary_signature
            } else {
                &unary_signature
            };
            let id = module
                .declare_function(name, Linkage::Import, signature)
                .map_err(|error| format!("cannot declare scalar helper {name}: {error}"))?;
            scalar_helpers.insert(address, id);
        }

        let dispatcher = Self::compile_dispatcher(&mut module)?;
        let context = module.make_context();
        let function_context = FunctionBuilderContext::new();
        Ok(Self {
            module,
            context,
            function_context,
            dispatcher,
            scalar_helpers,
        })
    }

    /// Native trace-tree dispatcher. Individual traces keep the simple C ABI
    /// `fn(*mut TraceActivation, *const u32) -> u32`; linked exits return TRACE_RESULT_LINK
    /// after writing `next_trace`. This loop immediately calls the child trace in
    /// generated code, avoiding a Rust-manager round trip and avoiding recursive
    /// native calls for root <-> side cycles.
    fn compile_dispatcher(module: &mut JITModule) -> Result<NativeDispatcherFn, String> {
        let pointer_type = module.target_config().pointer_type();
        let mut signature = module.make_signature();
        signature.params.push(AbiParam::new(pointer_type));
        signature.returns.push(AbiParam::new(types::I32));
        let function = module
            .declare_anonymous_function(&signature)
            .map_err(|error| format!("cannot declare native trace dispatcher: {error}"))?;

        let mut trace_signature = module.make_signature();
        trace_signature.params.push(AbiParam::new(pointer_type));
        trace_signature.params.push(AbiParam::new(pointer_type));
        trace_signature.returns.push(AbiParam::new(types::I32));
        let mut context = module.make_context();
        context.func.signature = signature;
        context.func.name = UserFuncName::user(0, function.as_u32());
        let target_config = module.target_config();
        let mut function_context = FunctionBuilderContext::new();

        {
            let mut builder = FunctionBuilder::new(&mut context.func, &mut function_context);
            let entry = builder.create_block();
            let dispatch = builder.create_block();
            let linked_result = builder.create_block();
            let budgeted_link = builder.create_block();
            let done = builder.create_block();
            builder.append_block_params_for_function_params(entry);

            // Dispatcher-invariant pointers and the link budget stay in SSA across
            // trace-to-trace transitions. Only next_trace/current_links are truly
            // per-trace mutable state.
            builder.append_block_param(dispatch, pointer_type); // trace_entries
            builder.append_block_param(dispatch, pointer_type); // link_tables
            builder.append_block_param(dispatch, types::I32);   // remaining fuel

            builder.append_block_param(linked_result, types::I32);
            builder.append_block_param(linked_result, pointer_type);
            builder.append_block_param(linked_result, pointer_type);
            builder.append_block_param(linked_result, types::I32);

            builder.append_block_param(budgeted_link, types::I32);
            builder.append_block_param(budgeted_link, pointer_type);
            builder.append_block_param(budgeted_link, pointer_type);
            builder.append_block_param(budgeted_link, types::I32);

            builder.append_block_param(done, types::I32);
            builder.append_block_param(done, types::I32);

            builder.switch_to_block(entry);
            let activation = builder.block_params(entry)[0];
            let trace_signature = builder.import_signature(trace_signature);
            let entries = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, trace_entries) as i32,
            );
            let link_tables = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, trace_link_tables) as i32,
            );
            let remaining = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, dispatch_links_remaining) as i32,
            );
            builder.ins().jump(
                dispatch,
                &[entries.into(), link_tables.into(), remaining.into()],
            );

            builder.switch_to_block(dispatch);
            let entries = builder.block_params(dispatch)[0];
            let link_tables = builder.block_params(dispatch)[1];
            let remaining = builder.block_params(dispatch)[2];
            let trace_id = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, next_trace) as i32,
            );
            let trace_index = builder.ins().uextend(types::I64, trace_id);
            let byte_offset = builder.ins().ishl_imm(trace_index, 3);

            let entry_addr = builder.ins().iadd(entries, byte_offset);
            let callee = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                entry_addr,
                0,
            );

            let link_addr = builder.ins().iadd(link_tables, byte_offset);
            let current_links = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                link_addr,
                0,
            );

            // VM-local constants/addresses are selected by TraceId just like the
            // native entry/link tables. A linked child therefore receives its own
            // relocation table before any of its machine code executes.
            let binding_tables = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, trace_vm_bindings) as i32,
            );
            let binding_addr = builder.ins().iadd(binding_tables, byte_offset);
            let current_bindings = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                binding_addr,
                0,
            );
            builder.ins().store(
                MemFlagsData::trusted(),
                current_bindings,
                activation,
                offset_of!(TraceActivation, vm_bindings) as i32,
            );

            // An LLVM trace-tree region follows its internal links itself and
            // spends the same link budget, so the budget lives in the
            // activation across the call.
            builder.ins().store(
                MemFlagsData::trusted(),
                remaining,
                activation,
                offset_of!(TraceActivation, dispatch_links_remaining) as i32,
            );
            // Pass the per-trace link table in SSA instead of storing it into
            // TraceActivation only for the callee to reload it on a side exit.
            let call = builder.ins().call_indirect(
                trace_signature,
                callee,
                &[activation, current_links],
            );
            let result = builder.inst_results(call)[0];
            let remaining = builder.ins().load(
                types::I32,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, dispatch_links_remaining) as i32,
            );
            let linked = builder.ins().icmp_imm(
                IntCC::Equal,
                result,
                TRACE_RESULT_LINK as i64,
            );
            builder.ins().brif(
                linked,
                linked_result,
                &[result.into(), entries.into(), link_tables.into(), remaining.into()],
                done,
                &[result.into(), remaining.into()],
            );

            // A trace-tree cycle can otherwise remain in generated code forever
            // while each individual trace resets its own loop watchdog. Keep the
            // budget in SSA and materialize it only when the dispatcher returns.
            builder.switch_to_block(linked_result);
            let result = builder.block_params(linked_result)[0];
            let entries = builder.block_params(linked_result)[1];
            let link_tables = builder.block_params(linked_result)[2];
            let remaining = builder.block_params(linked_result)[3];
            // Upgraded (LLVM) code is ready: yield with the child state already
            // materialized so the manager installs it and re-enters natively.
            let tier_up_ptr = builder.ins().load(
                pointer_type,
                MemFlagsData::trusted(),
                activation,
                offset_of!(TraceActivation, tier_up_pending) as i32,
            );
            let tier_up = builder.ins().load(types::I32, MemFlagsData::trusted(), tier_up_ptr, 0);
            let keep_linking = builder.create_block();
            builder.append_block_param(keep_linking, types::I32);
            builder.append_block_param(keep_linking, pointer_type);
            builder.append_block_param(keep_linking, pointer_type);
            builder.append_block_param(keep_linking, types::I32);
            builder.ins().brif(
                tier_up,
                done,
                &[result.into(), remaining.into()],
                keep_linking,
                &[result.into(), entries.into(), link_tables.into(), remaining.into()],
            );

            builder.switch_to_block(keep_linking);
            let result = builder.block_params(keep_linking)[0];
            let entries = builder.block_params(keep_linking)[1];
            let link_tables = builder.block_params(keep_linking)[2];
            let remaining = builder.block_params(keep_linking)[3];
            let unlimited = builder.ins().icmp_imm(IntCC::Equal, remaining, -1);
            builder.ins().brif(
                unlimited,
                dispatch,
                &[entries.into(), link_tables.into(), remaining.into()],
                budgeted_link,
                &[result.into(), entries.into(), link_tables.into(), remaining.into()],
            );

            builder.switch_to_block(budgeted_link);
            let result = builder.block_params(budgeted_link)[0];
            let entries = builder.block_params(budgeted_link)[1];
            let link_tables = builder.block_params(budgeted_link)[2];
            let remaining = builder.block_params(budgeted_link)[3];
            let remaining = builder.ins().iadd_imm(remaining, -1);
            let exhausted = builder.ins().icmp_imm(IntCC::Equal, remaining, 0);
            builder.ins().brif(
                exhausted,
                done,
                &[result.into(), remaining.into()],
                dispatch,
                &[entries.into(), link_tables.into(), remaining.into()],
            );

            builder.switch_to_block(done);
            let result = builder.block_params(done)[0];
            let remaining = builder.block_params(done)[1];
            builder.ins().store(
                MemFlagsData::trusted(),
                remaining,
                activation,
                offset_of!(TraceActivation, dispatch_links_remaining) as i32,
            );
            builder.ins().return_(&[result]);
            builder.seal_all_blocks();
            builder.finalize(target_config);
        }

        module
            .define_function(function, &mut context)
            .map_err(|error| format!("cannot compile native trace dispatcher: {error}"))?;
        module
            .finalize_definitions()
            .map_err(|error| format!("cannot finalize native trace dispatcher: {error}"))?;
        let code_ptr = module.get_finalized_function(function);
        let dispatcher: NativeDispatcherFn = unsafe { std::mem::transmute(code_ptr) };
        Ok(dispatcher)
    }
}

struct CraneliftTraceCompiler<'a> {
    trace: &'a Trace,
    options: &'a TracingJitOptions,
    exit_plans: Vec<CompiledExitPlan>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ForwardedHeapLocation {
    Field { entry: Value, slot: u32 },
    Cell { entry: Value },
    Indexed { entry: Value, index: Value },
    ShapedMap { entry: Value, slot: u32 },
}

struct CraneliftLoweringState<'a, 'p> {
    builder: FunctionBuilder<'a>,
    trace: &'p Trace,
    activation: Value,
    /// Per-trace child-link table passed directly by the native dispatcher.
    /// Keeping it in SSA removes a TraceActivation store/load on every stitched edge.
    current_links: Value,
    pointer_type: ClifType,
    runtime_signature: codegen::ir::SigRef,
    factory_probe_signature: codegen::ir::SigRef,
    factory_commit_signature: codegen::ir::SigRef,
    heap_barrier_signature: codegen::ir::SigRef,
    /// `TraceActivation::list_push`: (runtime, list, value) -> status.
    list_push_signature: codegen::ir::SigRef,
    /// `TraceActivation::new_object`: (runtime, tag, id, count, values) -> object.
    new_object_signature: codegen::ir::SigRef,
    /// Direct CLIF references to JITModule-imported scalar helpers.
    scalar_helper_refs: SmallMap16<usize, codegen::ir::FuncRef>,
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
    heap_chunks_base: Option<Value>,
    method_epoch_value: Option<Value>,
    exit_plans: &'p [CompiledExitPlan],
    /// Current loop budget block parameter. The manager derives completed native
    /// iterations from it only when a side exit is materialized.
    native_budget_remaining: Option<Value>,
    native_budget_initial: u32,
    /// Set while lowering a member of a trace-tree region.
    region: Option<CraneliftRegion>,
}

#[inline]
fn trace_value_available_in_preheader(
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

fn trace_inst_available_in_preheader(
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

fn trace_exit_available_in_preheader(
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

fn push_vm_binding(
    words: &mut Vec<u64>,
    keys: &mut Vec<VmBindingKey>,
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
fn collect_vm_bindings(
    trace: &Trace,
) -> (Box<[u64]>, Box<[VmBindingKey]>, VmBindingSlots) {
    let mut words = Vec::new();
    let mut keys = Vec::new();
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
            HeapLoadField { slot, .. } | HeapStoreField { slot, .. } => {
                add(VmBindingKind::FieldSlot, *slot as u64)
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
    fn new(trace: &'a Trace, options: &'a TracingJitOptions) -> Result<Self, TracingJitError> {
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

        let mut exit_plans = Vec::with_capacity(trace.exits.len());
        for exit in &trace.exits {
            exit_plans.push(CompiledExitPlan::from_exit(trace, exit)?);
        }

        Ok(Self {
            trace,
            options,
            exit_plans,
        })
    }

    fn compile(self, backend: &mut CraneliftBackend) -> Result<CompiledTrace, TracingJitError> {
        let trace_id = self.trace.id;
        let dispatcher = backend.dispatcher;
        let (mut vm_bindings, vm_binding_keys, vm_binding_slots) = collect_vm_bindings(self.trace);
        let profile = install_profile_counters(&mut vm_bindings, &vm_binding_keys, self.exit_plans.len());
        let member = CraneliftFunctionMember { trace: self.trace, exit_plans: &self.exit_plans, vm_binding_slots };
        let (code_ptr, debug_text) = compile_trace_function(std::slice::from_ref(&member), self.options, backend)?;
        let entry: NativeTraceFn = unsafe { std::mem::transmute(code_ptr) };

        Ok(CompiledTrace {
            trace: self.trace.clone(),
            code_ptr,
            entry,
            dispatcher,
            vm_bindings,
            vm_binding_keys,
            exit_hits: vec![0; self.exit_plans.len()],
            side_trace_attempted: vec![false; self.exit_plans.len()],
            native_links: vec![u32::MAX; self.exit_plans.len()].into_boxed_slice(),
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
struct CraneliftFunctionMember<'p> {
    trace: &'p Trace,
    exit_plans: &'p [CompiledExitPlan],
    /// Must match the member's installed VM-binding table slot for slot.
    vm_binding_slots: VmBindingSlots,
}

/// Region context of the member being lowered.
#[derive(Clone)]
struct CraneliftRegion {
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
struct CraneliftTypedEntry {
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
enum RegionPass {
    /// A trace value of `rep` (a box is looked through). `boxed`: the child
    /// sees it through a box, which canonicalizes NaN; an untouched slot is
    /// seen as the very same raw word.
    Value { value: TraceValueId, rep: TraceRep, boxed: bool },
    /// A reconstructible numeric constant (already valid for the child rep).
    Number(f64),
}

/// `(slot, rep, exit)` of every type-guarded entry read of `trace`.
fn region_typed_entry_slots(trace: &Trace) -> Vec<(FrameSlot, TraceRep, SideExitId)> {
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

fn trace_crosses_epoch(trace: &Trace) -> bool {
    trace.nodes.iter().any(|node| matches!(
        node.kind,
        TraceInst::Runtime { .. } | TraceInst::RuntimeCall { .. } | TraceInst::ReadBarrier { .. }
    ))
}

/// See `RegionPass`; `plan` is an exit of `trace` linked to the child.
fn region_pass(trace: &Trace, plan: &CompiledExitPlan, slot: FrameSlot, rep: TraceRep) -> Option<RegionPass> {
    let Some(write) = plan.writes.iter().rev().find(|write| write.slot == slot) else {
        // An unwritten slot still holds the parent's entry word, unless a
        // runtime helper rewrote the frame meanwhile. If the parent already
        // guarded that word, its unboxed entry value is exactly what the
        // child's guard would produce, for compatible representations (a
        // UInt32 guard accepts -0.0, so it does not determine the F64 value).
        if trace_crosses_epoch(trace) {
            return None;
        }
        return trace.values.iter().find_map(|info| {
            let TraceValueOrigin::GuardedEntry { value: source, .. } = info.origin else { return None; };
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
/// A region mirrors the LLVM tier's (`llvm/region.rs`): every member is lowered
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
fn compile_trace_function(
    members: &[CraneliftFunctionMember<'_>],
    options: &TracingJitOptions,
    backend: &mut CraneliftBackend,
) -> Result<(*const u8, Option<String>), TracingJitError> {
    let head = members.first().map(|member| member.trace.id).ok_or_else(|| TracingJitError::Activation(
        "empty Cranelift trace function".to_owned(),
    ))?;
    let CraneliftBackend { module, context, function_context, scalar_helpers, .. } = backend;
    let arena = bumpalo::Bump::new();
    context.clear();
    let pointer_type = module.target_config().pointer_type();

    let mut signature = module.make_signature();
    signature.params.push(AbiParam::new(pointer_type));
    signature.params.push(AbiParam::new(pointer_type));
    signature.returns.push(AbiParam::new(types::I32));

    let function = module
        .declare_anonymous_function(&signature)
        .map_err(|error| TracingJitError::CraneliftLowering {
            trace: head,
            message: format!("cannot declare native trace: {error}"),
        })?;

    let mut runtime_signature = module.make_signature();
    runtime_signature.params.push(AbiParam::new(pointer_type));
    runtime_signature.params.push(AbiParam::new(types::I32));
    runtime_signature.params.push(AbiParam::new(types::I32));
    runtime_signature.params.push(AbiParam::new(types::I32));
    runtime_signature.returns.push(AbiParam::new(types::I32));

    let mut factory_probe_signature = module.make_signature();
    factory_probe_signature.params.push(AbiParam::new(pointer_type));
    factory_probe_signature.params.push(AbiParam::new(types::I32));
    factory_probe_signature.params.push(AbiParam::new(types::I32));
    factory_probe_signature.returns.push(AbiParam::new(types::I32));

    let mut factory_commit_signature = module.make_signature();
    factory_commit_signature.params.push(AbiParam::new(pointer_type));
    factory_commit_signature.params.push(AbiParam::new(types::I32));
    factory_commit_signature.params.push(AbiParam::new(types::I32));
    factory_commit_signature.params.push(AbiParam::new(types::I32));
    factory_commit_signature.params.push(AbiParam::new(types::I64));
    factory_commit_signature.returns.push(AbiParam::new(types::I32));

    let mut heap_barrier_signature = module.make_signature();
    heap_barrier_signature.params.push(AbiParam::new(pointer_type));
    heap_barrier_signature.params.push(AbiParam::new(pointer_type));
    heap_barrier_signature.params.push(AbiParam::new(types::I64));

    let mut list_push_signature = module.make_signature();
    list_push_signature.params.push(AbiParam::new(pointer_type));
    list_push_signature.params.push(AbiParam::new(types::I64));
    list_push_signature.params.push(AbiParam::new(types::I64));
    list_push_signature.returns.push(AbiParam::new(types::I32));

    let mut new_object_signature = module.make_signature();
    new_object_signature.params.push(AbiParam::new(pointer_type));
    new_object_signature.params.push(AbiParam::new(types::I32));
    new_object_signature.params.push(AbiParam::new(types::I64));
    new_object_signature.params.push(AbiParam::new(types::I32));
    new_object_signature.params.push(AbiParam::new(pointer_type));
    new_object_signature.returns.push(AbiParam::new(types::I64));

    context.func.signature = signature;
    context.func.name = UserFuncName::user(0, function.as_u32());
    context.set_disasm(options.cranelift_dump_disassembly);

    let target_config = module.target_config();

    {
        let mut builder = FunctionBuilder::new(&mut context.func, function_context);
        let entry_block = builder.create_block();
        builder.append_block_params_for_function_params(entry_block);
        builder.switch_to_block(entry_block);
        let activation = builder.block_params(entry_block)[0];
        let current_links = builder.block_params(entry_block)[1];
        let runtime_signature = builder.import_signature(runtime_signature);
        let factory_probe_signature = builder.import_signature(factory_probe_signature);
        let factory_commit_signature = builder.import_signature(factory_commit_signature);
        let heap_barrier_signature = builder.import_signature(heap_barrier_signature);
        let list_push_signature = builder.import_signature(list_push_signature);
        let new_object_signature = builder.import_signature(new_object_signature);
        let scalar_helper_refs: SmallMap16<usize, codegen::ir::FuncRef> = scalar_helpers
            .iter()
            .map(|(&address, &id)| (address, module.declare_func_in_func(id, builder.func)))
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
                            let prologue_safe = member.exit_plans.get(exit.0 as usize).is_some_and(|plan| plan.writes.is_empty());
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

        let shared = CraneliftFunctionShared {
            activation,
            pointer_type,
            runtime_signature,
            factory_probe_signature,
            factory_commit_signature,
            heap_barrier_signature,
            list_push_signature,
            new_object_signature,
            scalar_helper_refs,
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
        builder.finalize(target_config);
    }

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
struct CraneliftFunctionShared {
    activation: Value,
    pointer_type: ClifType,
    runtime_signature: codegen::ir::SigRef,
    factory_probe_signature: codegen::ir::SigRef,
    factory_commit_signature: codegen::ir::SigRef,
    heap_barrier_signature: codegen::ir::SigRef,
    list_push_signature: codegen::ir::SigRef,
    new_object_signature: codegen::ir::SigRef,
    scalar_helper_refs: SmallMap16<usize, codegen::ir::FuncRef>,
}

/// A fresh lowering state for `member` (all caches empty).
fn new_lowering_state<'a, 'p>(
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
        heap_chunks_base: None,
        method_epoch_value: None,
        exit_plans: member.exit_plans,
        native_budget_remaining: None,
        native_budget_initial: options.native_loop_iteration_budget,
        region,
    }
}

/// Lower one trace (entry values, preheader, loop body, terminator) starting
/// in the builder's current block.
fn lower_trace_member(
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
                | TraceInst::HeapStringCodePointAt { string, .. } => (*string, TraceHeapKind::String),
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
                state.builder.ins().brif(
                    exhausted,
                    stop,
                    &[],
                    loop_block,
                    &[],
                );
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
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
                Self::trusted_mem(),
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
        let current = self.builder.ins().load(types::I64, Self::trusted_mem(), base, offset);
        let next = self.builder.ins().iadd(current, amount);
        self.builder.ins().store(Self::trusted_mem(), next, base, offset);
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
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
            self.builder.ins().load(types::I64, Self::trusted_mem(), base, offset)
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
            .store(Self::trusted_mem(), word, base, offset);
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
                .f64const(Ieee64::with_bits(bits)),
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
                let number = self.builder.ins().fcvt_from_uint(types::F64, wide);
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
                let number = self.builder.ins().fcvt_from_uint(types::F64, wide);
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
        let ty = self.builder.func.dfg.value_type(value);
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
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, magnitude);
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
        let integer = self.builder.ins().fcvt_to_sint_sat(types::I32, magnitude);
        let d = self.builder.ins().fcvt_to_sint_sat(types::I32, divisor);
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
            .f64const(Ieee64::with_bits((i32::MIN as f64).to_bits()));
        let max = self
            .builder
            .ins()
            .f64const(Ieee64::with_bits((i32::MAX as f64).to_bits()));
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

        let zero = self.builder.ins().f64const(Ieee64::with_bits(0.0f64.to_bits()));
        let max = self.builder.ins().f64const(Ieee64::with_bits((u32::MAX as f64).to_bits()));
        let ge_zero = self.builder.ins().fcmp(FloatCC::GreaterThanOrEqual, number, zero);
        let le_max = self.builder.ins().fcmp(FloatCC::LessThanOrEqual, number, max);
        let ge_zero = self.bool32(ge_zero);
        let le_max = self.bool32(le_max);
        let in_range = self.bool_and(ge_zero, le_max);
        let failure = self.bool_not(in_range);
        self.emit_side_exit(exit, failure)?;

        // Range checks make the unsigned conversion non-trapping. Verify the
        // round-trip so fractional values side-exit to Napalm's full ToUInt32 path.
        let wide = self.builder.ins().fcvt_to_uint(types::I64, number);
        let back = self.builder.ins().fcvt_from_uint(types::F64, wide);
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
                self.builder
                    .ins()
                    .brif(condition, if_true, &[], if_false, &[]);
                self.builder.switch_to_block(resume);
                return Ok(());
            }

            let stop = self.builder.create_block();
            self.builder.set_cold_block(stop);
            self.shared_constant_exit_blocks.insert(key, stop);
            let (if_true, if_false) = if exit_when_true { (stop, resume) } else { (resume, stop) };
            self.builder
                .ins()
                .brif(condition, if_true, &[], if_false, &[]);

            self.builder.switch_to_block(stop);
            self.materialize_exit_or_native_link(&plan)?;
            self.builder.switch_to_block(resume);
            return Ok(());
        }

        let stop = self.builder.create_block();
        self.builder.set_cold_block(stop);
        let (if_true, if_false) = if exit_when_true { (stop, resume) } else { (resume, stop) };
        self.builder
            .ins()
            .brif(condition, if_true, &[], if_false, &[]);

        self.builder.switch_to_block(stop);
        self.materialize_exit_or_native_link(&plan)?;

        self.builder.switch_to_block(resume);
        Ok(())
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
            Self::trusted_mem(),
            self.current_links,
            (plan.id.0 as i32).saturating_mul(std::mem::size_of::<u32>() as i32),
        );
        let linked = self.builder.ins().icmp_imm(IntCC::NotEqual, child, -1);
        let linked_block = self.builder.create_block();
        let slow_exit = self.builder.create_block();
        // A nested native-link stub must not split an otherwise contiguous hot loop.
        if self.builder.current_block().is_some_and(|block| self.builder.func.layout.is_cold(block)) {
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
            Self::trusted_mem(),
            completed,
            self.activation,
            offset_of!(TraceActivation, native_iterations) as i32,
        );
        self.profile_exit(plan.id, completed);
        self.store_link_writes(plan)?;

        self.builder.ins().store(
            Self::trusted_mem(),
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
                Some(RegionPass::Value { value, rep: source, boxed }) => {
                    let value = self.lower_value(value)?;
                    Some(match (source, typed.rep) {
                        (TraceRep::F64, TraceRep::F64) if boxed => {
                            // Boxing canonicalizes NaN; so does the unboxed pass.
                            let is_nan = self.builder.ins().fcmp(FloatCC::Unordered, value, value);
                            let canonical = self.builder.ins().f64const(Ieee64::with_bits(CANONICAL_NAN));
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

    /// Frame writes that turn this exit's state into the linked child's entry
    /// state (dynamic values and reconstructible constants).
    fn store_link_writes(&mut self, plan: &CompiledExitPlan) -> Result<(), TracingJitError> {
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
            self.activation,
            offset_of!(TraceActivation, vm_bindings) as i32,
        );
        Ok(self.builder.ins().load(types::I64, Self::trusted_mem(), table, slot as i32 * 8))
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
        if self.builder.current_block().is_some_and(|block| self.builder.func.layout.is_cold(block)) {
            for block in [fuel, spend, decrement, enter] {
                self.builder.set_cold_block(block);
            }
        }
        let remaining_offset = offset_of!(TraceActivation, dispatch_links_remaining) as i32;

        // Upgraded code is waiting: yield with the child state materialized.
        let pending = self.builder.ins().load(types::I32, Self::trusted_mem(), region.tier_up, 0);
        self.builder.ins().brif(pending, yield_to_dispatcher, &[], fuel, &[]);

        self.builder.switch_to_block(fuel);
        let remaining = self.builder.ins().load(types::I32, Self::trusted_mem(), self.activation, remaining_offset);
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
        self.builder.ins().store(Self::trusted_mem(), left, self.activation, remaining_offset);
        self.builder.ins().jump(enter, &[]);

        // The child runs as if the dispatcher had entered it: its id names
        // later returns, its relocation table is the current one.
        self.builder.switch_to_block(enter);
        let child_id = self.builder.ins().iconst(types::I32, child.0 as i64);
        self.builder.ins().store(
            Self::trusted_mem(),
            child_id,
            self.activation,
            offset_of!(TraceActivation, next_trace) as i32,
        );
        let offset = i32::try_from(child.0 as usize * std::mem::size_of::<usize>())
            .map_err(|_| self.error("trace id exceeds the region binding-table offset range"))?;
        let bindings = self.builder.ins().load(self.pointer_type, Self::trusted_mem(), region.binding_tables, offset);
        self.builder.ins().store(
            Self::trusted_mem(),
            bindings,
            self.activation,
            offset_of!(TraceActivation, vm_bindings) as i32,
        );
        self.builder.ins().jump(start, &[]);

        // Exactly what the dispatcher sees after a materialized link.
        self.builder.switch_to_block(yield_to_dispatcher);
        self.builder.ins().store(
            Self::trusted_mem(),
            completed,
            self.activation,
            offset_of!(TraceActivation, native_iterations) as i32,
        );
        let child_id = self.builder.ins().iconst(types::I32, child.0 as i64);
        self.builder.ins().store(
            Self::trusted_mem(),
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
            Self::trusted_mem(),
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
        self.store_exit_virtual_words(plan)?;

        let id = self
            .builder
            .ins()
            .iconst(types::I32, plan.id.0 as i64);
        self.builder.ins().store(
            Self::trusted_mem(),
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
    fn runtime_heap_kind(kind: TraceHeapObjectKind) -> TraceHeapKind {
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
                    Self::trusted_mem(),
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
            Self::trusted_mem(),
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

        let address = self.builder.ins().load(
            self.pointer_type,
            Self::trusted_mem(),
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
        let contract = self.builder.ins().load(types::I32, Self::trusted_mem(), entry,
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
        self.guard_map_shape_metadata(metadata, expected, exit)?;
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

        let proof = (key_value, expected.to_vec());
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
                Self::trusted_mem(),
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
                Self::trusted_mem(),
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
                Self::trusted_mem(),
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
                Self::trusted_mem(),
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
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
            Self::trusted_mem(),
            entry,
            offset_of!(TraceHeapEntry, receiver_class) as i32,
        );
        self.heap_receiver_class.insert(entry, value);
        value
    }

    fn heap_entry_promise_value(&mut self, entry: Value) -> Value {
        self.builder.ins().load(
            types::I64,
            Self::trusted_mem(),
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
        self.emit_side_exit(exit, failure)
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

    #[inline]
    fn publish_heap_store(&mut self, location: ForwardedHeapLocation, value: Value) {
        self.forwarded_heap_loads.clear();
        self.forwarded_heap_loads.insert(location, value);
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
        self.builder.ins().call_indirect(
            self.heap_barrier_signature,
            callee,
            &[runtime, owner_address, tagged],
        );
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
        let probe_callee = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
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
        let cursor_addr = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
            self.activation, offset_of!(TraceActivation, factory_cursor) as i32);
        let limit_addr = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
            self.activation, offset_of!(TraceActivation, factory_limit) as i32);
        let alignment = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
            self.activation, offset_of!(TraceActivation, factory_alignment) as i32);
        let bytes = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
            self.activation, offset_of!(TraceActivation, factory_bytes) as i32);
        let cursor = self.builder.ins().load(self.pointer_type, Self::trusted_mem(), cursor_addr, 0);
        let limit = self.builder.ins().load(self.pointer_type, Self::trusted_mem(), limit_addr, 0);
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
        self.builder.ins().store(Self::trusted_mem(), new_cursor, cursor_addr, 0);
        let commit_callee = self.builder.ins().load(self.pointer_type, Self::trusted_mem(),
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
                            Self::trusted_mem(),
                            value,
                            state.activation,
                            offset,
                        );
                    };
                    let direct_function = self.vm_binding_i32(VmBindingKind::PreparedFunctionIndex, direct.function_index)?;
                    self.builder.ins().store(
                        Self::trusted_mem(),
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
                        Self::trusted_mem(),
                        receiver,
                        self.activation,
                        offset_of!(TraceActivation, direct_call_receiver) as i32,
                    );
                    let args_base = offset_of!(TraceActivation, direct_call_args) as i32;
                    for (index, argument) in direct.args.iter().copied().enumerate() {
                        let argument = self.lower_value(argument)?;
                        self.builder.ins().store(
                            Self::trusted_mem(),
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
                            Self::trusted_mem(),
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
                    let value = self.builder.ins().load(
                        types::I64,
                        Self::trusted_mem(),
                        pointer,
                        0,
                    );
                    self.forwarded_absolute_loads.insert(*address, value);
                    value
                };
                self.cache_value(one_result(node)?, value);
            }

            StoreAbsoluteValue { address, value } => {
                let value = self.lower_value(*value)?;
                let pointer = self.vm_binding_word(VmBindingKind::ValueAddress, *address)?;
                self.builder
                    .ins()
                    .store(Self::trusted_mem(), value, pointer, 0);
                self.forwarded_absolute_loads.insert(*address, value);
            }

            IncrementProfileCounter { address } => {
                let pointer = self.vm_binding_word(VmBindingKind::ProfileCounterAddress, *address)?;
                let current = self.builder.ins().load(types::I64, Self::trusted_mem(), pointer, 0);
                let saturated = self.builder.ins().icmp_imm(IntCC::Equal, current, -1);
                let incremented = self.builder.ins().iadd_imm(current, 1);
                let next = self.builder.ins().select(saturated, current, incremented);
                self.builder.ins().store(Self::trusted_mem(), next, pointer, 0);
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
                let number = self.builder.ins().fcvt_from_uint(types::F64, wide);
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
                let number = self.builder.ins().fcvt_from_uint(types::F64, wide);
                self.cache_value(one_result(node)?, number);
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
                    .f64const(Ieee64::with_bits((i32::MIN as f64).to_bits()));
                let max = self
                    .builder
                    .ins()
                    .f64const(Ieee64::with_bits((i32::MAX as f64).to_bits()));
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
                let location = ForwardedHeapLocation::Field { entry, slot: *slot };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_instance_data(entry, owner_address);
                    let index = self.vm_binding_word(VmBindingKind::FieldSlot, *slot as u64)?;
                    let address = self.heap_element_address(data, index);
                    let value = self.builder.ins().load(
                        types::I64,
                        Self::trusted_mem(),
                        address,
                        0,
                    );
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
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.builder.ins().store(Self::trusted_mem(), tagged_value, address, 0);
                self.publish_heap_store(
                    ForwardedHeapLocation::Field { entry, slot: *slot },
                    tagged_value,
                );
            }

            HeapLoadCell { cell, exit } => {
                let (entry, _) = self.heap_entry_for_value(*cell, TraceHeapKind::Cell, *exit)?;
                let location = ForwardedHeapLocation::Cell { entry };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_data(entry);
                    let value = self.builder.ins().load(
                        types::I64,
                        Self::trusted_mem(),
                        data,
                        0,
                    );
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
                    Self::trusted_mem(),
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
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.builder.ins().store(Self::trusted_mem(), tagged_value, data, 0);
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
                    self.builder.ins().call_indirect(
                        self.heap_barrier_signature,
                        callee,
                        &[runtime, owner_address, tagged_value],
                    );
                    self.builder.ins().jump(done, &[]);
                    self.builder.switch_to_block(done);
                }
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
                let location = ForwardedHeapLocation::Indexed { entry, index };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_data(entry);
                    let address = self.heap_element_address(data, index);
                    let value = self.builder.ins().load(
                        types::I64,
                        Self::trusted_mem(),
                        address,
                        0,
                    );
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
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.builder.ins().store(Self::trusted_mem(), tagged_value, address, 0);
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
                        Self::trusted_mem(),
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
                    Self::trusted_mem(),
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

            HeapListPush { list, value, exit } => {
                let tagged_list = self.lower_value(*list)?;
                let tagged_value = self.lower_value(*value)?;
                // Plain-List proof (shared Lists publish an invalid kind).
                self.heap_entry_for_value(*list, TraceHeapKind::List, *exit)?;
                let callee = self.list_push_callee();
                let runtime = self.runtime_context();
                let call = self.builder.ins().call_indirect(
                    self.list_push_signature,
                    callee,
                    &[runtime, tagged_list, tagged_value],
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
                let location = ForwardedHeapLocation::ShapedMap { entry, slot: *slot };
                let result = if let Some(value) = self.forwarded_heap_load(location) {
                    value
                } else {
                    let data = self.heap_entry_map_data(entry, owner_address);
                    let index = self.vm_binding_word(VmBindingKind::DenseSlot, *slot as u64)?;
                    let address = self.heap_element_address(data, index);
                    let value = self.builder.ins().load(
                        types::I64,
                        Self::trusted_mem(),
                        address,
                        0,
                    );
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
                    let slot = self.vm_binding_word(VmBindingKind::DenseSlot, candidate.slot as u64)?;
                    selected_slot = self.builder.ins().select(is_shape, slot, selected_slot);
                }
                let miss = self.builder.ins().icmp_imm(IntCC::Equal, matched, 0);
                self.emit_side_exit(*exit, miss)?;

                // Every selected slot came from an exact family-member shape, so
                // the shape match proves both property existence and dense bounds.
                // Keep this load out of single-slot forwarding: the physical slot
                // is chosen dynamically and may differ between family members.
                let data = self.heap_entry_map_data(entry, owner_address);
                let address = self.heap_element_address(data, selected_slot);
                let value = self.builder.ins().load(
                    types::I64,
                    Self::trusted_mem(),
                    address,
                    0,
                );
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
                self.emit_heap_write_barrier(owner_address, *value, tagged_value)?;
                self.builder.ins().store(Self::trusted_mem(), tagged_value, address, 0);
                self.publish_heap_store(
                    ForwardedHeapLocation::ShapedMap { entry, slot: *slot },
                    tagged_value,
                );
            }

            HeapStringLen { string, exit } => {
                let (entry, _) = self.heap_entry_for_value(*string, TraceHeapKind::String, *exit)?;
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
                // Metadata saturates at 24 bits. A saturated byte length cannot
                // prove ASCII because a non-ASCII string may have exactly MAX
                // code points while occupying more than MAX UTF-8 bytes.
                let metadata_exact = self.builder.ins().icmp_imm_s(
                    IntCC::NotEqual,
                    byte_len32,
                    TRACE_HEAP_METADATA_MAX as i64,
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
                    Self::trusted_mem(),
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
                let exact = self.builder.ins().icmp_imm_s(
                    IntCC::NotEqual,
                    byte_len32,
                    TRACE_HEAP_METADATA_MAX as i64,
                );
                let exact = self.bool32(exact);
                let saturated = self.bool_not(exact);
                self.emit_side_exit(*exit, saturated)?;

                let byte_len = self.builder.ins().uextend(types::I64, byte_len32);
                let index = self.lower_value(*index)?;
                let index = self.normalize_list_index(index, byte_len, *exit)?;
                let data = self.heap_entry_data(entry);

                let mut signature = Signature::new(self.builder.func.signature.call_conv);
                signature.params.push(AbiParam::new(self.pointer_type));
                signature.params.push(AbiParam::new(self.pointer_type));
                signature.params.push(AbiParam::new(self.pointer_type));
                signature.returns.push(AbiParam::new(types::I32));
                let signature = self.builder.import_signature(signature);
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

fn clif_type(rep: TraceRep) -> ClifType {
    match rep {
        TraceRep::Tagged | TraceRep::HeapHandle | TraceRep::RawPtr => types::I64,
        TraceRep::Int32 | TraceRep::UInt32 | TraceRep::Bool => types::I32,
        TraceRep::F64 => types::F64,
    }
}

// =============================================================================
// Hotness / compilation manager
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct LoopKey {
    location: TraceLocation,
}

/// Cross-VM hotness aggregation used by the owner and isolated concurrent Interpreters.
///
/// Only monotonic heat is shared. Compiled traces, retry state, blacklists,
/// side-exit feedback and every VM-specific value remain private to each
/// `TracingJit`. Counters are indexed by raw bytecode PC so all worker VMs for
/// the same immutable `BytecodeProgram` address the same locations.
pub(crate) struct SharedJitProfile {
    /// FuncId is allocated from a dense u32 sequence. Keep a direct table so the
    /// interpreter's cold entry hook does not introduce another HashMap probe.
    functions: Vec<Option<SharedFunctionHeat>>,
}

struct SharedFunctionHeat {
    entries: Box<[AtomicU32]>,
    loops: Box<[AtomicU32]>,
}

impl SharedJitProfile {
    pub(crate) fn new(program: &BytecodeProgram) -> Self {
        let slots = program
            .functions
            .iter()
            .map(|function| function.id.0 as usize)
            .max()
            .map_or(0, |max| max.saturating_add(1));
        let mut functions = Vec::with_capacity(slots);
        functions.resize_with(slots, || None);

        for function in &program.functions {
            let words = function.chunk.code.len();
            let heat = SharedFunctionHeat {
                entries: (0..words)
                    .map(|_| AtomicU32::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
                loops: (0..words)
                    .map(|_| AtomicU32::new(0))
                    .collect::<Vec<_>>()
                    .into_boxed_slice(),
            };
            functions[function.id.0 as usize] = Some(heat);
        }

        Self { functions }
    }

    #[inline]
    fn heat(&self, location: TraceLocation) -> Option<&SharedFunctionHeat> {
        self.functions
            .get(location.function.0 as usize)?
            .as_ref()
    }

    #[inline]
    fn bump(counter: &AtomicU32) -> u32 {
        const SATURATION: u32 = 1 << 30;
        let current = counter.load(Ordering::Relaxed);
        if current >= SATURATION {
            return current;
        }
        counter.fetch_add(1, Ordering::Relaxed).saturating_add(1)
    }

    #[inline]
    pub(crate) fn bump_entry(&self, location: TraceLocation) -> u32 {
        self.heat(location)
            .and_then(|heat| heat.entries.get(location.pc.0 as usize))
            .map_or(0, Self::bump)
    }

    #[inline]
    pub(crate) fn bump_loop(&self, location: TraceLocation) -> u32 {
        self.heat(location)
            .and_then(|heat| heat.loops.get(location.pc.0 as usize))
            .map_or(0, Self::bump)
    }
}

/// Stable cross-worker identity for one trace compilation site.
///
/// Phase 4 keeps this identity stable while publishing reentrant native code for
/// traces whose VM dependencies can be reconstructed in another isolated worker.
#[repr(transparent)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SharedTraceId(pub u32);

/// One concrete recording/compilation generation for a stable shared site.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SharedTraceVersion {
    pub id: SharedTraceId,
    pub generation: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum SharedTraceKey {
    Entry(TraceLocation),
    Loop(TraceLocation),
    Side {
        root: TraceLocation,
        start: TraceLocation,
        close_at: TraceLocation,
        parent_exit: u32,
    },
}

/// Exact recording/code-generation configuration attached to a repository slot.
/// Workers normally share one option set, but keying it explicitly prevents a
/// later per-worker option change from adopting code with different semantics.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SharedJitConfigKey {
    hot_loop_threshold: u32,
    hot_entry_threshold: u32,
    min_entry_trace_bytecodes: u32,
    max_trace_steps: usize,
    max_failures_before_blacklist: u16,
    hot_side_exit_threshold: u32,
    native_loop_iteration_budget: u32,
    optimize_trace_ir: bool,
    cranelift_opt_level: NativeOptLevel,
    cranelift_enable_verifier: bool,
    cranelift_dump_ir: bool,
    cranelift_dump_disassembly: bool,
    no_runtime_calls_in_native_trace: bool,
}

impl SharedJitConfigKey {
    #[inline]
    fn from_options(options: &TracingJitOptions) -> Self {
        Self {
            hot_loop_threshold: options.hot_loop_threshold,
            hot_entry_threshold: options.hot_entry_threshold,
            min_entry_trace_bytecodes: options.min_entry_trace_bytecodes,
            max_trace_steps: options.max_trace_steps,
            max_failures_before_blacklist: options.max_failures_before_blacklist,
            hot_side_exit_threshold: options.hot_side_exit_threshold,
            native_loop_iteration_budget: options.native_loop_iteration_budget,
            optimize_trace_ir: options.optimize_trace_ir,
            cranelift_opt_level: options.cranelift_opt_level,
            cranelift_enable_verifier: options.cranelift_enable_verifier,
            cranelift_dump_ir: options.cranelift_dump_ir,
            cranelift_dump_disassembly: options.cranelift_dump_disassembly,
            no_runtime_calls_in_native_trace: options.no_runtime_calls_in_native_trace,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SharedRepositoryKey {
    site: SharedTraceKey,
    config: SharedJitConfigKey,
}

const REPOSITORY_IDLE: u32 = 0;
const REPOSITORY_COMPILING: u32 = 1;
const REPOSITORY_PRIVATE_READY: u32 = 2;
const REPOSITORY_SHARED_READY: u32 = 3;
const NO_REPOSITORY_WORKER: u32 = u32::MAX;

/// Immutable executable artifact published by the repository. The code itself is
/// owned by the repository compiler thread's Cranelift JITModule; this object only
/// carries stable addresses plus semantic relocation recipes.
struct SharedCompiledCode {
    version: SharedTraceVersion,
    trace: Trace,
    entry_addr: usize,
    dispatcher_addr: usize,
    binding_keys: Box<[VmBindingKey]>,
    bindings: Box<[VmBindingDescriptor]>,
    exits: Vec<CompiledExitPlan>,
    debug_text: Option<String>,
}

/// Compiler-thread result before a repository generation is attached to it.
struct SharedCodeImage {
    trace: Trace,
    entry_addr: usize,
    dispatcher_addr: usize,
    binding_keys: Box<[VmBindingKey]>,
    exits: Vec<CompiledExitPlan>,
    debug_text: Option<String>,
}

impl SharedCodeImage {
    fn from_compiled(compiled: CompiledTrace) -> Self {
        Self {
            trace: compiled.trace,
            entry_addr: compiled.entry as usize,
            dispatcher_addr: compiled.dispatcher as usize,
            binding_keys: compiled.vm_binding_keys,
            exits: compiled.exits,
            debug_text: compiled.debug_text,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct SharedBackendKey {
    opt_level: NativeOptLevel,
    verifier: bool,
}

impl SharedBackendKey {
    fn from_options(options: &TracingJitOptions) -> Self {
        Self {
            opt_level: options.cranelift_opt_level,
            verifier: options.cranelift_enable_verifier,
        }
    }
}

enum SharedCompilerRequest {
    Compile {
        trace: Trace,
        options: TracingJitOptions,
        reply: std::sync::mpsc::SyncSender<Result<SharedCodeImage, String>>,
    },
    /// A Cranelift trace-tree region (head first); replies the entry address.
    CompileRegion {
        members: Vec<(Trace, Vec<CompiledExitPlan>)>,
        options: TracingJitOptions,
        reply: std::sync::mpsc::SyncSender<Result<usize, String>>,
    },
    Shutdown,
}

/// Compile a trace-tree region (`members[0]` is the head) into one Cranelift
/// function and return its entry address. Each member addresses its own
/// installed relocation table, whose layout `collect_vm_bindings` reproduces.
fn compile_cranelift_region(
    members: &[(Trace, Vec<CompiledExitPlan>)],
    options: &TracingJitOptions,
    backend: &mut CraneliftBackend,
) -> Result<usize, String> {
    let inputs: Vec<CraneliftFunctionMember<'_>> = members
        .iter()
        .map(|(trace, exits)| CraneliftFunctionMember {
            trace,
            exit_plans: exits,
            vm_binding_slots: collect_vm_bindings(trace).2,
        })
        .collect();
    match compile_trace_function(&inputs, options, backend) {
        Ok((code, _)) => Ok(code as usize),
        Err(error) => {
            // Do not let a failed FunctionBuilder poison the next request.
            backend.function_context = FunctionBuilderContext::new();
            backend.context.clear();
            Err(error.to_string())
        }
    }
}

/// Cranelift's JITModule remains confined to one OS thread. This avoids requiring
/// JITModule itself to be Send/Sync while keeping its executable allocations alive
/// for exactly as long as SharedJitRepository is alive.
struct SharedNativeCompiler {
    tx: std::sync::mpsc::Sender<SharedCompilerRequest>,
    join: Mutex<Option<std::thread::JoinHandle<()>>>,
}

impl SharedNativeCompiler {
    fn new() -> Option<Self> {
        let (tx, rx) = std::sync::mpsc::channel::<SharedCompilerRequest>();
        let join = std::thread::Builder::new()
            .name("napalm-shared-jit".to_owned())
            .spawn(move || shared_native_compiler_main(rx))
            .ok()?;
        Some(Self { tx, join: Mutex::new(Some(join)) })
    }

    fn compile(
        &self,
        trace: Trace,
        options: TracingJitOptions,
    ) -> Result<SharedCodeImage, String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(SharedCompilerRequest::Compile {
                trace,
                options,
                reply: reply_tx,
            })
            .map_err(|_| "shared JIT compiler thread is unavailable".to_owned())?;
        reply_rx
            .recv()
            .map_err(|_| "shared JIT compiler thread terminated during compilation".to_owned())?
    }

    /// Queue a compilation without waiting; the caller polls the receiver.
    fn submit(
        &self,
        trace: Trace,
        options: TracingJitOptions,
    ) -> Result<std::sync::mpsc::Receiver<Result<SharedCodeImage, String>>, String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(SharedCompilerRequest::Compile { trace, options, reply: reply_tx })
            .map_err(|_| "background JIT compiler thread is unavailable".to_owned())?;
        Ok(reply_rx)
    }

    /// Queue a region compilation without waiting; the caller polls the receiver.
    fn submit_region(
        &self,
        members: Vec<(Trace, Vec<CompiledExitPlan>)>,
        options: TracingJitOptions,
    ) -> Result<std::sync::mpsc::Receiver<Result<usize, String>>, String> {
        let (reply_tx, reply_rx) = std::sync::mpsc::sync_channel(1);
        self.tx
            .send(SharedCompilerRequest::CompileRegion { members, options, reply: reply_tx })
            .map_err(|_| "background JIT compiler thread is unavailable".to_owned())?;
        Ok(reply_rx)
    }
}

/// A Cranelift trace-tree region being compiled in the background.
struct PendingCraneliftRegion {
    head: TraceId,
    members: Vec<TraceId>,
    reply: std::sync::mpsc::Receiver<Result<usize, String>>,
}

/// `NAPALM_CRANELIFT_REGIONS=0` disables Cranelift trace-tree regions.
fn cranelift_regions_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("NAPALM_CRANELIFT_REGIONS").ok().as_deref() != Some("0"))
}

/// Where a background-compiled trace is installed once its code is ready.
enum PendingOrigin {
    Loop(LoopKey),
    Entry(TraceLocation),
    Side { parent: TraceId, exit: SideExitId, root: TraceId, depth: u8 },
}

struct PendingCranelift {
    id: TraceId,
    origin: PendingOrigin,
    reply: std::sync::mpsc::Receiver<Result<SharedCodeImage, String>>,
}

impl Drop for SharedNativeCompiler {
    fn drop(&mut self) {
        let _ = self.tx.send(SharedCompilerRequest::Shutdown);
        if let Some(join) = self.join.lock().take() {
            let _ = join.join();
        }
    }
}

fn shared_native_compiler_main(rx: std::sync::mpsc::Receiver<SharedCompilerRequest>) {
    let mut backends = HashMap::<SharedBackendKey, CraneliftBackend>::default();

    while let Ok(request) = rx.recv() {
        let (trace, options, reply) = match request {
            SharedCompilerRequest::Compile { trace, options, reply } => (trace, options, reply),
            SharedCompilerRequest::CompileRegion { members, options, reply } => {
                let key = SharedBackendKey::from_options(&options);
                if !backends.contains_key(&key) {
                    match CraneliftBackend::new(&options) {
                        Ok(backend) => {
                            backends.insert(key, backend);
                        }
                        Err(error) => {
                            let _ = reply.send(Err(error));
                            continue;
                        }
                    }
                }
                let backend = backends.get_mut(&key).expect("backend inserted above");
                let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    compile_cranelift_region(&members, &options, backend)
                }));
                let result = result.unwrap_or_else(|_| {
                    // Never free the module: it owns installed code. Abandon it
                    // and start the next request from a fresh backend.
                    if let Some(broken) = backends.remove(&key) {
                        std::mem::forget(broken);
                    }
                    Err("Cranelift region compilation panicked".to_owned())
                });
                let _ = reply.send(result);
                continue;
            }
            SharedCompilerRequest::Shutdown => break,
        };

        let key = SharedBackendKey::from_options(&options);
        if !backends.contains_key(&key) {
            match CraneliftBackend::new(&options) {
                Ok(backend) => {
                    backends.insert(key, backend);
                }
                Err(error) => {
                    let _ = reply.send(Err(error));
                    continue;
                }
            }
        }

        let result = (|| {
            let compiler = CraneliftTraceCompiler::new(&trace, &options)
                .map_err(|error| error.to_string())?;
            let backend = backends
                .get_mut(&key)
                .ok_or_else(|| "shared JIT backend disappeared".to_owned())?;
            match compiler.compile(backend) {
                Ok(compiled) => Ok(SharedCodeImage::from_compiled(compiled)),
                Err(error) => {
                    // Do not let a failed FunctionBuilder poison the next request.
                    backend.function_context = FunctionBuilderContext::new();
                    backend.context.clear();
                    Err(error.to_string())
                }
            }
        })();
        let _ = reply.send(result);
    }
}

struct SharedTraceSlot {
    id: SharedTraceId,
    state: AtomicU32,
    generation: AtomicU32,
    attempts: AtomicU32,
    failures: AtomicU32,
    private_compiles: AtomicU32,
    shared_compiles: AtomicU32,
    last_owner: AtomicU32,
    shared_code: Mutex<Option<Arc<SharedCompiledCode>>>,
}

impl SharedTraceSlot {
    fn new(id: SharedTraceId) -> Self {
        Self {
            id,
            state: AtomicU32::new(REPOSITORY_IDLE),
            generation: AtomicU32::new(0),
            attempts: AtomicU32::new(0),
            failures: AtomicU32::new(0),
            private_compiles: AtomicU32::new(0),
            shared_compiles: AtomicU32::new(0),
            last_owner: AtomicU32::new(NO_REPOSITORY_WORKER),
            shared_code: Mutex::new(None),
        }
    }
}

/// Shared cold-tier repository used by the owner VM and all isolated concurrent workers.
///
/// Phase 4 adds a dedicated Cranelift compiler thread and immutable published
/// machine code. Worker Interpreters never share Napalm managed values: each
/// adoption reconstructs a private relocation table from semantic descriptors.
/// Non-portable traces (currently dynamic Map shapes and any unknown binding)
/// retain the Phase-3 private-compilation path.
pub(crate) struct SharedJitRepository {
    slots: Mutex<HashMap<SharedRepositoryKey, Arc<SharedTraceSlot>>>,
    next_id: AtomicU32,
    /// Created only on the first portable shared compilation. Programs that merely
    /// declare concurrent functions pay no compiler-thread startup cost.
    compiler: Mutex<Option<Arc<SharedNativeCompiler>>>,
}

impl Default for SharedJitRepository {
    fn default() -> Self {
        Self::new()
    }
}

impl SharedJitRepository {
    pub(crate) fn new() -> Self {
        Self {
            slots: Mutex::new(HashMap::default()),
            next_id: AtomicU32::new(0),
            compiler: Mutex::new(None),
        }
    }

    fn slot(&self, key: SharedRepositoryKey) -> Arc<SharedTraceSlot> {
        let mut slots = self.slots.lock();
        slots
            .entry(key)
            .or_insert_with(|| {
                let id = SharedTraceId(self.next_id.fetch_add(1, Ordering::Relaxed));
                Arc::new(SharedTraceSlot::new(id))
            })
            .clone()
    }

    fn try_claim(
        &self,
        site: SharedTraceKey,
        config: SharedJitConfigKey,
        worker: u32,
    ) -> SharedCompileClaim {
        let slot = self.slot(SharedRepositoryKey { site, config });
        loop {
            let state = slot.state.load(Ordering::Acquire);
            if state == REPOSITORY_SHARED_READY {
                if let Some(code) = slot.shared_code.lock().clone() {
                    return SharedCompileClaim::Ready(code);
                }
                // A shared publication stores the Arc before the Release state.
                // Recover defensively if that invariant was ever violated.
                let _ = slot.state.compare_exchange(
                    REPOSITORY_SHARED_READY,
                    REPOSITORY_IDLE,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                );
                continue;
            }
            if state == REPOSITORY_COMPILING {
                return SharedCompileClaim::Busy(slot.id);
            }
            debug_assert!(state == REPOSITORY_IDLE || state == REPOSITORY_PRIVATE_READY);
            if slot
                .state
                .compare_exchange_weak(
                    state,
                    REPOSITORY_COMPILING,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                )
                .is_ok()
            {
                slot.attempts.fetch_add(1, Ordering::Relaxed);
                let generation = slot.generation.fetch_add(1, Ordering::Relaxed).wrapping_add(1);
                slot.last_owner.store(worker, Ordering::Release);
                return SharedCompileClaim::Claimed(SharedCompileTicket {
                    slot,
                    worker,
                    generation,
                    finished: false,
                });
            }
        }
    }

    fn compile_shared(
        &self,
        trace: &Trace,
        options: &TracingJitOptions,
    ) -> Result<SharedCodeImage, String> {
        let compiler = {
            let mut compiler = self.compiler.lock();
            if compiler.is_none() {
                *compiler = SharedNativeCompiler::new().map(Arc::new);
            }
            compiler
                .as_ref()
                .cloned()
                .ok_or_else(|| "shared native compiler could not be started".to_owned())?
        };
        compiler.compile(trace.clone(), options.clone())
    }

    #[cfg(test)]
    fn slot_count(&self) -> usize {
        self.slots.lock().len()
    }
}

enum SharedCompileClaim {
    Disabled,
    Claimed(SharedCompileTicket),
    Ready(Arc<SharedCompiledCode>),
    Busy(SharedTraceId),
}

/// RAII compile ownership. Dropping an unfinished ticket releases the slot so a
/// recording abort, lowering error or early return cannot permanently wedge it.
struct SharedCompileTicket {
    slot: Arc<SharedTraceSlot>,
    worker: u32,
    generation: u32,
    finished: bool,
}

impl SharedCompileTicket {
    #[inline]
    fn trace_id(&self) -> SharedTraceId {
        self.slot.id
    }

    #[inline]
    fn version(&self) -> SharedTraceVersion {
        SharedTraceVersion { id: self.slot.id, generation: self.generation }
    }

    fn publish_private(mut self) {
        debug_assert_eq!(self.slot.last_owner.load(Ordering::Acquire), self.worker);
        self.slot.private_compiles.fetch_add(1, Ordering::Relaxed);
        self.slot.state.store(REPOSITORY_PRIVATE_READY, Ordering::Release);
        self.finished = true;
    }

    fn publish_shared(mut self, code: Arc<SharedCompiledCode>) {
        debug_assert_eq!(self.slot.last_owner.load(Ordering::Acquire), self.worker);
        debug_assert_eq!(code.version, self.version());
        *self.slot.shared_code.lock() = Some(code);
        self.slot.shared_compiles.fetch_add(1, Ordering::Relaxed);
        self.slot.state.store(REPOSITORY_SHARED_READY, Ordering::Release);
        self.finished = true;
    }

    fn fail(mut self) {
        self.slot.failures.fetch_add(1, Ordering::Relaxed);
        self.slot.state.store(REPOSITORY_IDLE, Ordering::Release);
        self.finished = true;
    }
}

impl Drop for SharedCompileTicket {
    fn drop(&mut self) {
        if !self.finished {
            self.slot.state.store(REPOSITORY_IDLE, Ordering::Release);
        }
    }
}

#[derive(Clone, Debug, Default)]
struct LoopState {
    hotness: u32,
    retry_after: u32,
    failures: u16,
    trace: Option<TraceId>,
    blacklisted: bool,
    /// A globally-hot location primes this worker only once. After a local
    /// recording failure the normal worker-local retry/backoff policy takes over.
    shared_primed: bool,
    /// Stable repository identity corresponding to this worker-local trace copy.
    repository_trace: Option<SharedTraceVersion>,
    /// Recorded trace waiting for background Cranelift code. No re-recording
    /// while set; installation fills `trace`.
    pending: Option<TraceId>,
}

#[derive(Clone, Debug)]
pub enum JitAction {
    Interpreted,
    RecordingAborted {
        reason: String,
    },
    Compiled {
        trace: TraceId,
    },
    EnteredNative {
        trace: TraceId,
    },
    SideExit {
        trace: TraceId,
        exit: SideExitId,
        target: TraceLocation,
    },
    Blacklisted,
    CoolingDown {
        trace: TraceId,
    },
}

#[derive(Clone, Debug)]
enum SideExitDispatch {
    Action(JitAction),
    Link(TraceId),
}

pub struct TracingJit {
    options: TracingJitOptions,
    backend: Option<CraneliftBackend>,
    /// Aggregate heat is shared by concurrent workers; native trace ownership is
    /// coordinated separately by the Phase-4 repository below.
    shared_profile: Option<Arc<SharedJitProfile>>,
    /// Cross-worker trace repository. Portable root/entry traces publish immutable
    /// machine code here; every worker rebuilds its own VM relocation table.
    shared_repository: Option<Arc<SharedJitRepository>>,
    shared_worker_id: u32,
    loops: HashMap<LoopKey, LoopState>,
    entries: HashMap<TraceLocation, LoopState>,
    traces: Vec<Option<CompiledTrace>>,
    /// Dense tables consumed by the generated native dispatcher. They may move
    /// while compiling new traces, but no compilation occurs during one native
    /// dispatcher invocation, so pointers installed in TraceActivation stay valid.
    entry_table: Vec<usize>,
    link_table_ptrs: Vec<usize>,
    /// Target of `TraceActivation::exit_virtual_words` (sunk-object exits).
    exit_virtual_words: Box<[u64; TRACE_EXIT_VIRTUAL_WORDS]>,
    /// Parallel TraceId -> per-worker relocation table. Even when machine code is
    /// shared, every isolated worker keeps these VM-local addresses private.
    vm_binding_table_ptrs: Vec<usize>,
    next_trace_id: u32,
    stats: TracingJitStats,
    /// Background LLVM compiler owning every LLVM-generated function of this JIT.
    /// Declared after `traces` so code outlives the metadata that points at it.
    #[cfg(feature = "llvm-jit")]
    llvm_service: Option<llvm::LlvmService>,
    /// The service could not start (no usable LLVM); stop trying.
    llvm_unavailable: bool,
    llvm_next_ticket: u64,
    /// Members of the last region requested for each head trace.
    llvm_regions: HashMap<TraceId, Vec<TraceId>>,
    /// `(child, head)`: `child` was stitched to a member of `head`'s region
    /// after that region was compiled; once `child` is hot the region is
    /// recompiled with it.
    llvm_region_watch: Vec<(TraceId, TraceId)>,
    /// Background Cranelift compiler thread (its JITModule owns the code of
    /// background-compiled traces). Declared after `traces`.
    cranelift_service: Option<Arc<SharedNativeCompiler>>,
    /// Recorded traces whose background compilation has not been installed yet.
    pending_cranelift: Vec<PendingCranelift>,
    /// Installed Cranelift trace-tree regions: head -> members (head first).
    cranelift_regions: HashMap<TraceId, Vec<TraceId>>,
    /// Cranelift regions still compiling in the background.
    pending_cranelift_regions: Vec<PendingCraneliftRegion>,
}

impl Default for TracingJit {
    fn default() -> Self {
        Self::new(TracingJitOptions::default())
    }
}

#[inline]
fn jit_events_enabled() -> bool {
    std::env::var_os("NAPALM_JIT_EVENTS").is_some()
}

/// Opt-in (`NAPALM_JIT_DUMP`) listing of an optimized trace: loop phis, then the
/// live preheader and body nodes. Used to audit which guards survive.
fn dump_trace(trace: &crate::napalm_trace_ir::Trace) {
    use crate::napalm_trace_ir::TraceInst;
    eprintln!("[napalm-jit] trace {:?} anchor {:?}", trace.id, trace.anchor);
    for value in &trace.values {
        if matches!(
            value.origin,
            TraceValueOrigin::EntrySlot { .. } | TraceValueOrigin::GuardedEntry { .. } | TraceValueOrigin::Alias(_)
        ) {
            eprintln!("  value {:?} {:?} {:?} {:?}", value.id, value.origin, value.ty, value.rep);
        }
    }
    for phi in &trace.loop_phis {
        let ty = trace.value(phi.value).map(|value| (value.ty, value.rep));
        eprintln!("  phi {:?} {:?}", phi, ty);
    }
    for (label, ids) in [
        ("pre", trace.preheader.clone()),
        ("body", (0..trace.nodes.len()).filter(|id| !trace.preheader.contains(id)).collect()),
    ] {
        for id in ids {
            let node = &trace.nodes[id];
            if matches!(node.kind, TraceInst::Nop) {
                continue;
            }
            let results: Vec<_> = node
                .results
                .iter()
                .map(|&value| (value, trace.value(value).map(|value| (value.ty, value.rep))))
                .collect();
            eprintln!("  {label} #{id} {:?} -> {:?}", node.kind, results);
        }
    }
    eprintln!("  terminator {:?}", trace.terminator);
    if let crate::napalm_trace_ir::TraceTerminator::Exit(exit) = trace.terminator {
        if let Some(exit) = trace.exits.get(exit.0 as usize) {
            for frame in &exit.frames {
                for write in &frame.writes {
                    let rep = match write.value {
                        SnapshotValue::Value(value) => trace.value(trace.canonical_value(value)).map(|value| value.rep),
                        SnapshotValue::Constant(_) | SnapshotValue::Virtual(_) => None,
                    };
                    eprintln!("  exit write {:?} <- {:?} (source rep {:?}, target {:?})", write.slot, write.value, rep, write.target_rep);
                }
            }
        }
    }
    let virtual_exits: Vec<_> = trace.exits.iter().filter(|exit| !exit.virtuals.is_empty()).collect();
    if !virtual_exits.is_empty() {
        eprintln!("  {} exit(s) materialize sunk objects", virtual_exits.len());
        for exit in virtual_exits.iter().take(3) {
            eprintln!("  exit {:?} virtuals {:?}", exit.id, exit.virtuals);
        }
    }
}

impl TracingJit {
    #[cfg(test)]
    pub(crate) fn execute_one_for_test<R: TraceRuntime>(&mut self, runtime: &mut R) -> Result<(), TracingJitError> {
        let location = runtime.trace_current_location();
        let program = runtime.trace_program();
        let function = program.function(location.function).unwrap();
        let op = decode_at(program, location)?;
        let recorder = TraceRecorder::new(&self.options, TraceId(0), location);
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor { kind: TraceKind::Loop, location });
        let expected = recorder.translate_op(runtime, program, function, &op, &mut builder)
            .map_err(|reason| TracingJitError::Record { location, message: reason.to_string() })?;
        match expected {
            ExpectedStep::Exact(next) | ExpectedStep::Inlined { next, .. }
                | ExpectedStep::Region { next, .. } => {
                let exit = builder.add_side_exit(ExitReason::GuardValue, next.pc);
                builder.set_terminator(TraceTerminator::Exit(exit));
            },
            ExpectedStep::Runtime { .. } | ExpectedStep::RuntimeFused { .. } | ExpectedStep::RuntimeCall => {
                builder.prepare_memory_loop();
                builder.set_terminator(TraceTerminator::RuntimeReturn);
            },
        }
        let trace = builder.finish().map_err(TracingJitError::TraceVerification)?;
        let compiled = self.compile_trace(&trace)?;
        self.insert_compiled(TraceId(0), compiled);
        self.enter_compiled(runtime, TraceId(0))?;
        Ok(())
    }

    pub fn new(options: TracingJitOptions) -> Self {
        Self {
            options,
            backend: None,
            shared_profile: None,
            shared_repository: None,
            shared_worker_id: NO_REPOSITORY_WORKER,
            loops: HashMap::default(),
            entries: HashMap::default(),
            traces: Vec::new(),
            entry_table: Vec::new(),
            link_table_ptrs: Vec::new(),
            exit_virtual_words: Box::new([0; TRACE_EXIT_VIRTUAL_WORDS]),
            vm_binding_table_ptrs: Vec::new(),
            next_trace_id: 0,
            stats: TracingJitStats::default(),
            #[cfg(feature = "llvm-jit")]
            llvm_service: None,
            llvm_unavailable: false,
            llvm_next_ticket: 1,
            llvm_regions: HashMap::default(),
            llvm_region_watch: Vec::new(),
            cranelift_service: None,
            pending_cranelift: Vec::new(),
            cranelift_regions: HashMap::default(),
            pending_cranelift_regions: Vec::new(),
        }
    }

    // -------------------------------------------------------------------------
    // Background Cranelift tier
    // -------------------------------------------------------------------------

    /// Repository workers keep synchronous compilation: their claim/publish
    /// protocol assumes the code exists when the ticket is published.
    #[inline]
    fn cranelift_async(&self) -> bool {
        self.options.cranelift_background_compile && self.shared_repository.is_none()
    }

    fn submit_cranelift(&mut self, trace: &Trace, origin: PendingOrigin) -> Result<(), String> {
        if self.cranelift_service.is_none() {
            let service = SharedNativeCompiler::new()
                .ok_or_else(|| "background Cranelift compiler could not be started".to_owned())?;
            self.cranelift_service = Some(Arc::new(service));
        }
        let reply = self
            .cranelift_service
            .as_ref()
            .unwrap()
            .submit(trace.clone(), self.options.clone())?;
        self.pending_cranelift.push(PendingCranelift { id: trace.id, origin, reply });
        // Test hook: exercise the complete background install path, but wait for
        // the code so tiering timing stays deterministic.
        #[cfg(test)]
        if std::env::var_os("NAPALM_CRANELIFT_ASYNC_WAIT").is_some() {
            let pending = self.pending_cranelift.pop().unwrap();
            let result = pending
                .reply
                .recv()
                .unwrap_or_else(|_| Err("background Cranelift compiler terminated".to_owned()));
            self.install_background_trace(pending, result);
        }
        Ok(())
    }

    /// Rebuild exactly what `CraneliftTraceCompiler::compile` returns, from the
    /// code image produced on the compiler thread. Generated code addresses
    /// per-trace data only through the relocation table, so the table (and the
    /// profile counters patched into it) can be created here.
    fn compiled_from_image(image: SharedCodeImage) -> CompiledTrace {
        let (mut vm_bindings, vm_binding_keys, _) = collect_vm_bindings(&image.trace);
        debug_assert!(vm_binding_keys.as_ref() == image.binding_keys.as_ref());
        let profile = install_profile_counters(&mut vm_bindings, &vm_binding_keys, image.exits.len());
        let exit_count = image.exits.len();
        let trace_id = image.trace.id;
        CompiledTrace {
            trace: image.trace,
            code_ptr: image.entry_addr as *const u8,
            entry: unsafe { std::mem::transmute::<usize, NativeTraceFn>(image.entry_addr) },
            dispatcher: unsafe { std::mem::transmute::<usize, NativeDispatcherFn>(image.dispatcher_addr) },
            vm_bindings,
            vm_binding_keys,
            exits: image.exits,
            exit_hits: vec![0; exit_count],
            side_trace_attempted: vec![false; exit_count],
            native_links: vec![u32::MAX; exit_count].into_boxed_slice(),
            root_trace: trace_id,
            tree_depth: 0,
            shared_trace: None,
            _shared_code: None,
            _shared_repository_owner: None,
            short_exit_streak: 0,
            activations: 0,
            activation_iterations: 0,
            debug_text: image.debug_text,
            tier_visits: 0,
            llvm: LlvmTierState::Cold,
            llvm_has_code: false,
            llvm_region_failed: false,
            profile,
        }
    }

    /// Install every finished background compilation. Called only from the
    /// Rust manager, never while native code of this JIT is running.
    fn poll_cranelift(&mut self) {
        let mut index = 0;
        while index < self.pending_cranelift.len() {
            let result = match self.pending_cranelift[index].reply.try_recv() {
                Ok(result) => result,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Err("background Cranelift compiler terminated".to_owned())
                }
            };
            let pending = self.pending_cranelift.swap_remove(index);
            self.install_background_trace(pending, result);
        }
        let mut index = 0;
        while index < self.pending_cranelift_regions.len() {
            let result = match self.pending_cranelift_regions[index].reply.try_recv() {
                Ok(result) => result,
                Err(std::sync::mpsc::TryRecvError::Empty) => {
                    index += 1;
                    continue;
                }
                Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                    Err("background Cranelift compiler terminated".to_owned())
                }
            };
            let pending = self.pending_cranelift_regions.swap_remove(index);
            self.install_cranelift_region(pending.head, pending.members, result);
        }
    }

    #[inline]
    fn cranelift_work_pending(&self) -> bool {
        !self.pending_cranelift.is_empty() || !self.pending_cranelift_regions.is_empty()
    }

    /// The Cranelift trace-tree region headed by `head`: `head` first, then,
    /// breadth first, every trace reachable through exits that are already
    /// stitched natively. Bounded in members and Trace IR nodes (compile time).
    fn cranelift_region_members(&self, head: TraceId) -> Vec<TraceId> {
        const MAX_REGION_MEMBERS: usize = 16;
        const MAX_REGION_NODES: usize = 8192;
        let Some(compiled) = self.compiled(head) else { return vec![head]; };
        let mut members = vec![head];
        let mut nodes = compiled.trace.nodes.len();
        let mut cursor = 0;
        while cursor < members.len() {
            let Some(compiled) = self.compiled(members[cursor]) else { break; };
            cursor += 1;
            for (index, plan) in compiled.exits.iter().enumerate() {
                let ExitTarget::Trace(child) = plan.target else { continue; };
                if !plan.native_linkable
                    || compiled.native_links.get(index) != Some(&child.0)
                    || members.contains(&child)
                    || members.len() >= MAX_REGION_MEMBERS
                {
                    continue;
                }
                let Some(candidate) = self.compiled(child) else { continue; };
                if nodes + candidate.trace.nodes.len() > MAX_REGION_NODES {
                    continue;
                }
                nodes += candidate.trace.nodes.len();
                members.push(child);
            }
        }
        members
    }

    /// (Re)compile the Cranelift trace-tree region of `head` after its tree
    /// changed. Internal links become direct jumps, which removes the
    /// dispatcher round trip (return, indirect call, child prologue) from every
    /// trace-to-trace transition long before (or without) the LLVM tier. A
    /// head that already runs LLVM code is left alone: LLVM builds its own
    /// regions.
    fn request_cranelift_region(&mut self, head: TraceId) {
        if !cranelift_regions_enabled() || self.shared_repository.is_some() {
            return;
        }
        // A region pays off when the tree transitions often: its head runs
        // only a few iterations per (re-)entry (Mandelbrot's escape loop: ~2).
        // A long-running head loop (Levenshtein rows: ~40 to ~400) gains
        // nothing from cheaper transitions and, inside the larger function,
        // its hot loop is register-allocated worse (measured 7-15% slower).
        const MAX_REGION_ITERATIONS_PER_ENTRY: u64 = 16;
        let Some(compiled) = self.compiled(head) else { return; };
        if !matches!(compiled.trace.anchor.kind, TraceKind::Loop) || compiled.llvm_has_code {
            return;
        }
        let profile = compiled.profile_snapshot();
        if profile.entries == 0 || profile.iterations > profile.entries.saturating_mul(MAX_REGION_ITERATIONS_PER_ENTRY) {
            return;
        }
        let members = self.cranelift_region_members(head);
        if members.len() < 2
            || self.cranelift_regions.get(&head) == Some(&members)
            || self.pending_cranelift_regions.iter().any(|pending| pending.head == head && pending.members == members)
        {
            return;
        }
        let job: Vec<(Trace, Vec<CompiledExitPlan>)> = members
            .iter()
            .filter_map(|&member| self.compiled(member).map(|compiled| (compiled.trace.clone(), compiled.exits.clone())))
            .collect();
        if job.len() != members.len() {
            return;
        }
        if jit_events_enabled() {
            let profile = self.compiled(head).map(CompiledTrace::profile_snapshot);
            eprintln!(
                "[napalm-jit] Cranelift region requested for {head:?}: {members:?} (head entries {}, iterations {})",
                profile.as_ref().map_or(0, |profile| profile.entries),
                profile.as_ref().map_or(0, |profile| profile.iterations),
            );
        }
        if self.cranelift_async() {
            if self.cranelift_service.is_none() {
                match SharedNativeCompiler::new() {
                    Some(service) => self.cranelift_service = Some(Arc::new(service)),
                    None => return,
                }
            }
            match self.cranelift_service.as_ref().unwrap().submit_region(job, self.options.clone()) {
                Ok(reply) => self.pending_cranelift_regions.push(PendingCraneliftRegion { head, members, reply }),
                Err(error) => self.stats.last_abort = Some(error),
            }
            return;
        }
        let options = self.options.clone();
        if self.backend.is_none() {
            match CraneliftBackend::new(&options) {
                Ok(backend) => self.backend = Some(backend),
                Err(error) => {
                    self.stats.last_abort = Some(error);
                    return;
                }
            }
        }
        let result = compile_cranelift_region(&job, &options, self.backend.as_mut().unwrap());
        self.install_cranelift_region(head, members, result);
    }

    fn install_cranelift_region(&mut self, head: TraceId, members: Vec<TraceId>, result: Result<usize, String>) {
        match result {
            Ok(address) => {
                let Some(compiled) = self.compiled_mut(head) else { return; };
                if compiled.llvm_has_code {
                    return;
                }
                compiled.entry = unsafe { std::mem::transmute::<usize, NativeTraceFn>(address) };
                compiled.code_ptr = address as *const u8;
                if let Some(slot) = self.entry_table.get_mut(head.0 as usize) {
                    *slot = address;
                }
                self.stats.cranelift_regions_installed = self.stats.cranelift_regions_installed.saturating_add(1);
                self.stats.cranelift_region_members =
                    self.stats.cranelift_region_members.saturating_add(members.len() as u64);
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] Cranelift region installed for {head:?}: {members:?}");
                }
            }
            Err(error) => {
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] Cranelift region failed for {head:?}: {error}");
                }
                self.stats.last_abort = Some(error);
            }
        }
        // Either way, this exact tree is not compiled again.
        self.cranelift_regions.insert(head, members);
    }

    fn install_background_trace(&mut self, pending: PendingCranelift, result: Result<SharedCodeImage, String>) {
        let id = pending.id;
        match result {
            Ok(image) => {
                let mut compiled = Self::compiled_from_image(image);
                match pending.origin {
                    PendingOrigin::Loop(key) => {
                        self.insert_compiled(id, compiled);
                        if let Some(state) = self.loops.get_mut(&key) {
                            state.pending = None;
                            state.trace = Some(id);
                        }
                        self.stats.traces_compiled += 1;
                    }
                    PendingOrigin::Entry(location) => {
                        self.insert_compiled(id, compiled);
                        if let Some(state) = self.entries.get_mut(&location) {
                            state.pending = None;
                            state.trace = Some(id);
                        }
                        self.stats.traces_compiled += 1;
                        self.stats.entry_traces_compiled += 1;
                    }
                    PendingOrigin::Side { parent, exit, root, depth } => {
                        compiled.root_trace = root;
                        compiled.tree_depth = depth;
                        self.insert_compiled(id, compiled);
                        if let Err(error) = self.stitch(parent, exit, id) {
                            self.stats.last_abort = Some(error.to_string());
                            return;
                        }
                        self.stats.traces_compiled = self.stats.traces_compiled.saturating_add(1);
                        self.stats.side_traces_compiled = self.stats.side_traces_compiled.saturating_add(1);
                    }
                }
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] installed background Cranelift code for {id:?}");
                }
            }
            Err(error) => {
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] background compile abort {id:?}: {error}");
                }
                self.stats.last_abort = Some(error);
                match pending.origin {
                    // Same backoff as the synchronous lowering-failure paths.
                    PendingOrigin::Loop(key) => {
                        let threshold = self.options.hot_loop_threshold;
                        let blacklist_after = self.options.max_failures_before_blacklist;
                        if let Some(state) = self.loops.get_mut(&key) {
                            state.pending = None;
                            state.failures = state.failures.saturating_add(1);
                            state.hotness = threshold / 2;
                            if state.failures >= blacklist_after {
                                state.blacklisted = true;
                                self.stats.blacklisted_loops += 1;
                            }
                        }
                    }
                    PendingOrigin::Entry(location) => {
                        self.stats.recordings_aborted += 1;
                        let threshold = self.options.hot_entry_threshold;
                        let blacklist_after = self.options.max_failures_before_blacklist;
                        if let Some(state) = self.entries.get_mut(&location) {
                            state.pending = None;
                            state.failures = state.failures.saturating_add(1);
                            state.hotness = 0;
                            state.retry_after = threshold.max(state.retry_after).saturating_mul(2);
                            if state.failures >= blacklist_after {
                                state.blacklisted = true;
                                self.stats.blacklisted_entries += 1;
                            }
                        }
                    }
                    PendingOrigin::Side { .. } => {
                        self.stats.recordings_aborted = self.stats.recordings_aborted.saturating_add(1);
                        self.stats.side_recordings_aborted = self.stats.side_recordings_aborted.saturating_add(1);
                    }
                }
            }
        }
    }

    pub fn options(&self) -> &TracingJitOptions {
        &self.options
    }

    pub(crate) fn set_shared_profile(&mut self, profile: Option<Arc<SharedJitProfile>>) {
        self.shared_profile = profile;
    }

    pub(crate) fn shared_profile(&self) -> Option<Arc<SharedJitProfile>> {
        self.shared_profile.clone()
    }

    pub(crate) fn set_shared_repository(
        &mut self,
        repository: Option<Arc<SharedJitRepository>>,
        worker_id: u32,
    ) {
        self.shared_repository = repository;
        self.shared_worker_id = worker_id;
    }

    pub(crate) fn shared_repository(&self) -> Option<(Arc<SharedJitRepository>, u32)> {
        self.shared_repository
            .as_ref()
            .map(|repository| (repository.clone(), self.shared_worker_id))
    }

    fn claim_repository(&mut self, key: SharedTraceKey) -> SharedCompileClaim {
        let Some(repository) = self.shared_repository.clone() else {
            return SharedCompileClaim::Disabled;
        };
        match repository.try_claim(
            key,
            SharedJitConfigKey::from_options(&self.options),
            self.shared_worker_id,
        ) {
            SharedCompileClaim::Claimed(ticket) => {
                self.stats.shared_repository_claims =
                    self.stats.shared_repository_claims.saturating_add(1);
                SharedCompileClaim::Claimed(ticket)
            }
            SharedCompileClaim::Ready(code) => SharedCompileClaim::Ready(code),
            SharedCompileClaim::Busy(id) => {
                self.stats.shared_repository_deferrals =
                    self.stats.shared_repository_deferrals.saturating_add(1);
                SharedCompileClaim::Busy(id)
            }
            SharedCompileClaim::Disabled => SharedCompileClaim::Disabled,
        }
    }

    /// Increment the shared cold-entry counter without entering the manager
    /// HashMap. This is called by the interpreter's dense entry hook.
    #[inline]
    pub(crate) fn shared_entry_hit(&self, location: TraceLocation) -> u32 {
        self.shared_profile
            .as_ref()
            .map_or(0, |profile| profile.bump_entry(location))
    }

    pub fn stats(&self) -> &TracingJitStats {
        &self.stats
    }

    #[inline]
    fn compiled(&self, id: TraceId) -> Option<&CompiledTrace> {
        self.traces.get(id.0 as usize).and_then(Option::as_ref)
    }

    #[inline]
    fn compiled_mut(&mut self, id: TraceId) -> Option<&mut CompiledTrace> {
        self.traces.get_mut(id.0 as usize).and_then(Option::as_mut)
    }

    fn insert_compiled(&mut self, id: TraceId, mut compiled: CompiledTrace) {
        let index = id.0 as usize;

        // Side traces are born with their closing edge already targeting the root.
        // Prime such links immediately; ordinary root exits start unlinked and are
        // updated later by stitch().
        for exit_index in 0..compiled.exits.len() {
            let native_target = {
                let plan = &compiled.exits[exit_index];
                if plan.native_linkable {
                    match plan.target {
                        ExitTarget::Trace(child) => Some(child),
                        _ => None,
                    }
                } else {
                    None
                }
            };
            if let Some(child) = native_target {
                if let Some(slot) = compiled.native_links.get_mut(exit_index) {
                    *slot = child.0;
                }
            }
        }

        if self.traces.len() <= index {
            self.traces.resize_with(index + 1, || None);
        }
        if self.entry_table.len() <= index {
            self.entry_table.resize(index + 1, 0);
            self.link_table_ptrs.resize(index + 1, 0);
            self.vm_binding_table_ptrs.resize(index + 1, 0);
        }
        self.entry_table[index] = compiled.entry as usize;
        self.link_table_ptrs[index] = compiled.native_links.as_ptr() as usize;
        self.vm_binding_table_ptrs[index] = compiled.vm_bindings.as_ptr() as usize;
        self.traces[index] = Some(compiled);
    }

    // -------------------------------------------------------------------------
    // LLVM tier
    // -------------------------------------------------------------------------

    /// Account native visits of `id`. Once a trace reaches `llvm_hot_threshold`,
    /// it is queued for LLVM recompilation together with every trace it reaches
    /// through stitched native links (its trace-tree region, which executes as
    /// one unit), as a single LLVM function. Without regions the whole tree is
    /// queued trace by trace.
    fn note_native_visits(&mut self, id: TraceId, visits: u64) {
        let threshold = self.options.llvm_hot_threshold;
        if threshold == 0 || self.llvm_unavailable {
            return;
        }
        if !self.llvm_region_watch.is_empty() {
            self.poll_llvm_region_watch();
        }
        let regions = self.options.llvm_trace_regions;
        let Some(compiled) = self.compiled_mut(id) else { return; };
        compiled.tier_visits = compiled.tier_visits.saturating_add(visits);
        if compiled.llvm != LlvmTierState::Cold || compiled.tier_visits < threshold as u64 {
            return;
        }
        if regions {
            self.request_llvm(id);
            return;
        }
        let root = compiled.root_trace;
        let members: Vec<TraceId> = self
            .traces
            .iter()
            .enumerate()
            .filter_map(|(index, slot)| {
                let member = TraceId(index as u32);
                slot.as_ref()
                    .filter(|candidate| {
                        candidate.llvm == LlvmTierState::Cold
                            && (member == id || candidate.root_trace == root)
                    })
                    .map(|_| member)
            })
            .collect();
        for member in members {
            self.request_llvm(member);
        }
    }

    /// The trace-tree region headed by `head`: `head` first, then, breadth
    /// first, every trace reachable through exits that are already stitched
    /// natively. Bounded in members and Trace IR nodes (compile time).
    fn llvm_region_members(&self, head: TraceId) -> Vec<TraceId> {
        const MAX_REGION_MEMBERS: usize = 16;
        const MAX_REGION_NODES: usize = 8192;
        let Some(compiled) = self.compiled(head) else { return vec![head]; };
        let mut members = vec![head];
        let mut nodes = compiled.trace.nodes.len();
        let mut cursor = 0;
        while cursor < members.len() {
            let Some(compiled) = self.compiled(members[cursor]) else { break; };
            cursor += 1;
            for (index, plan) in compiled.exits.iter().enumerate() {
                let ExitTarget::Trace(child) = plan.target else { continue; };
                if !plan.native_linkable
                    || compiled.native_links.get(index) != Some(&child.0)
                    || members.contains(&child)
                    || members.len() >= MAX_REGION_MEMBERS
                {
                    continue;
                }
                let Some(candidate) = self.compiled(child) else { continue; };
                if candidate.llvm == LlvmTierState::Failed
                    || candidate.llvm_region_failed
                    || nodes + candidate.trace.nodes.len() > MAX_REGION_NODES
                {
                    continue;
                }
                nodes += candidate.trace.nodes.len();
                members.push(child);
            }
        }
        members
    }

    /// Recompile a region once a trace stitched to it after its compilation
    /// is hot too (e.g. the side traces of a nested loop that appear late).
    fn poll_llvm_region_watch(&mut self) {
        let threshold = self.options.llvm_hot_threshold as u64;
        let watch = std::mem::take(&mut self.llvm_region_watch);
        let mut keep = Vec::with_capacity(watch.len());
        let mut heads = Vec::new();
        for (child, head) in watch {
            let (Some(child_trace), Some(head_trace)) = (self.compiled(child), self.compiled(head)) else {
                continue;
            };
            let included = self.llvm_regions.get(&head).is_some_and(|members| members.contains(&child));
            if included || head_trace.llvm_region_failed || head_trace.llvm == LlvmTierState::Failed {
                continue;
            }
            let entries = child_trace.profile.get(PROFILE_ENTRIES).map_or(0, |counter| counter.load(Ordering::Relaxed));
            let hot = child_trace.llvm == LlvmTierState::Installed
                || child_trace.tier_visits.saturating_add(entries) >= threshold;
            if !hot || matches!(head_trace.llvm, LlvmTierState::Queued { .. }) {
                keep.push((child, head));
            } else if !heads.contains(&head) {
                heads.push(head);
            }
        }
        self.llvm_region_watch = keep;
        for head in heads {
            self.request_llvm(head);
        }
    }

    #[cfg(not(feature = "llvm-jit"))]
    fn request_llvm(&mut self, _id: TraceId) {}

    #[cfg(not(feature = "llvm-jit"))]
    fn poll_llvm(&mut self) {}

    #[cfg(feature = "llvm-jit")]
    fn prepare_llvm_job(
        compiled: &CompiledTrace,
        options: &TracingJitOptions,
        ticket: u64,
    ) -> Result<llvm::LlvmJob, String> {
        let slots = Self::llvm_binding_slots(compiled)?;
        // Only data is cloned here; lowering, optimization and code generation
        // all run on the compiler workers.
        Ok(llvm::LlvmJob {
            trace_id: compiled.trace.id,
            ticket,
            symbol: format!("napalm_trace_{}_{}", compiled.trace.id.0, ticket),
            trace: compiled.trace.clone(),
            exits: compiled.exits.clone(),
            binding_slots: slots,
            native_budget: options.native_loop_iteration_budget,
            profile: options.llvm_pgo.then(|| compiled.profile_snapshot()),
            pipeline: options.llvm_pass_pipeline.clone(),
            slp_vectorize: options.llvm_slp_vectorize,
            dump: options.llvm_dump_ir,
            region: Vec::new(),
        })
    }

    /// LLVM code must address the relocation table already installed for the
    /// trace, slot for slot.
    #[cfg(feature = "llvm-jit")]
    fn llvm_binding_slots(compiled: &CompiledTrace) -> Result<VmBindingSlots, String> {
        let (_, keys, slots) = collect_vm_bindings(&compiled.trace);
        if keys.len() != compiled.vm_binding_keys.len()
            || keys
                .iter()
                .zip(compiled.vm_binding_keys.iter())
                .any(|(lowered, installed)| lowered.kind != installed.kind)
        {
            return Err(format!("VM-binding layout of {:?} differs from the installed trace", compiled.trace.id));
        }
        Ok(slots)
    }

    #[cfg(feature = "llvm-jit")]
    fn prepare_llvm_region_member(
        compiled: &CompiledTrace,
        options: &TracingJitOptions,
    ) -> Result<llvm::region::RegionMemberJob, String> {
        Ok(llvm::region::RegionMemberJob {
            trace: compiled.trace.clone(),
            exits: compiled.exits.clone(),
            binding_slots: Self::llvm_binding_slots(compiled)?,
            profile: options.llvm_pgo.then(|| compiled.profile_snapshot()),
        })
    }

    #[cfg(feature = "llvm-jit")]
    fn request_llvm(&mut self, id: TraceId) {
        if self.llvm_service.is_none() {
            match llvm::LlvmService::spawn() {
                Ok(service) => self.llvm_service = Some(service),
                Err(error) => {
                    self.llvm_unavailable = true;
                    self.stats.llvm_failures = self.stats.llvm_failures.saturating_add(1);
                    self.stats.last_llvm_error = Some(error);
                    return;
                }
            }
        }
        let ticket = self.llvm_next_ticket;
        self.llvm_next_ticket = self.llvm_next_ticket.wrapping_add(1);
        let Some(compiled) = self.compiled(id) else { return; };
        let members = if self.options.llvm_trace_regions && !compiled.llvm_region_failed {
            self.llvm_region_members(id)
        } else {
            vec![id]
        };
        let mut job = Self::prepare_llvm_job(compiled, &self.options, ticket);
        if members.len() > 1 {
            job = job.and_then(|mut job| {
                job.symbol = format!("napalm_region_{}_{}", id.0, ticket);
                job.region = members
                    .iter()
                    .map(|&member| {
                        let compiled = self
                            .compiled(member)
                            .ok_or_else(|| format!("region member {member:?} disappeared"))?;
                        Self::prepare_llvm_region_member(compiled, &self.options)
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                Ok(job)
            });
        }
        let job = job.and_then(|job| self.llvm_service.as_mut().unwrap().submit(job));
        let Some(compiled) = self.compiled_mut(id) else { return; };
        match job {
            Ok(()) => {
                compiled.llvm = LlvmTierState::Queued { ticket };
                self.stats.llvm_traces_requested = self.stats.llvm_traces_requested.saturating_add(1);
                if jit_events_enabled() {
                    if members.len() > 1 {
                        eprintln!("[napalm-jit] LLVM region requested for {id:?}: {members:?}");
                    } else {
                        eprintln!("[napalm-jit] LLVM tier requested for {id:?}");
                    }
                }
                // Single traces are recorded too: a side trace stitched to
                // them later regrows them into a region.
                if self.options.llvm_trace_regions && !self.compiled(id).is_some_and(|c| c.llvm_region_failed) {
                    self.llvm_regions.insert(id, members);
                }
                if !self.options.llvm_background_compile {
                    self.wait_llvm(id, ticket);
                }
            }
            Err(error) => {
                // A recompilation that cannot even be prepared keeps the code
                // that is already installed.
                compiled.llvm = if compiled.llvm_has_code { LlvmTierState::Installed } else { LlvmTierState::Failed };
                self.record_llvm_failure(id, error);
            }
        }
    }

    /// Hand this JIT's LLVM workers to its replacement (`adopt_llvm_service`).
    /// Their engines own every function LLVM compiled, whole-function code
    /// included, which outlives the trace state being discarded.
    #[cfg(feature = "llvm-jit")]
    pub(crate) fn take_llvm_service(&mut self) -> Option<(llvm::LlvmService, u64)> {
        self.llvm_service.take().map(|service| (service, self.llvm_next_ticket))
    }

    /// Keep the previous JIT's LLVM workers alive (see `take_llvm_service`).
    /// Ticket numbering continues from the previous JIT, so results still in
    /// flight for its traces never match a ticket this JIT issues and are
    /// ignored even when a new trace reuses the same TraceId.
    #[cfg(feature = "llvm-jit")]
    pub(crate) fn adopt_llvm_service(&mut self, service: Option<(llvm::LlvmService, u64)>) {
        if let Some((service, next_ticket)) = service
            && self.llvm_service.is_none()
        {
            self.llvm_service = Some(service);
            self.llvm_next_ticket = self.llvm_next_ticket.max(next_ticket);
        }
    }

    /// Compile a LIR unit (whole-function code) on this JIT's LLVM workers,
    /// so every tier shares one LLVM setup. The result arrives on
    /// `job.reply`. Fails when the LLVM tier is disabled or unavailable.
    #[cfg(feature = "llvm-jit")]
    pub(crate) fn submit_lir_unit(&mut self, job: llvm::LirUnitJob) -> Result<(), String> {
        if self.options.llvm_hot_threshold == 0 {
            return Err("the LLVM tier is disabled".to_owned());
        }
        if self.llvm_unavailable {
            return Err(self.stats.last_llvm_error.clone().unwrap_or_else(|| "LLVM is unavailable".to_owned()));
        }
        if self.llvm_service.is_none() {
            let service = llvm::LlvmService::spawn().inspect_err(|_| self.llvm_unavailable = true)?;
            self.llvm_service = Some(service);
        }
        self.llvm_service.as_mut().unwrap().submit_unit(job)
    }

    fn record_llvm_failure(&mut self, id: TraceId, error: String) {
        self.stats.llvm_failures = self.stats.llvm_failures.saturating_add(1);
        if jit_events_enabled() {
            eprintln!("[napalm-jit] LLVM tier failed for {id:?}: {error}");
        }
        self.stats.last_llvm_error = Some(error);
    }

    /// Install finished background compilations. Only called from the Rust
    /// manager: swapping a dense entry-table slot never affects a frame that is
    /// already running the previous (still mapped) Cranelift code.
    #[cfg(feature = "llvm-jit")]
    fn poll_llvm(&mut self) {
        let Some(service) = self.llvm_service.as_ref() else { return; };
        // Clear before draining: a result arriving meanwhile sets it again.
        service.clear_ready();
        while let Some(done) = self.llvm_service.as_ref().and_then(llvm::LlvmService::try_recv) {
            self.install_llvm(done);
        }
    }

    #[cfg(feature = "llvm-jit")]
    fn wait_llvm(&mut self, id: TraceId, ticket: u64) {
        while self
            .compiled(id)
            .is_some_and(|compiled| compiled.llvm == LlvmTierState::Queued { ticket })
        {
            let Some(done) = self.llvm_service.as_ref().and_then(llvm::LlvmService::recv) else {
                if let Some(compiled) = self.compiled_mut(id) {
                    compiled.llvm = LlvmTierState::Failed;
                }
                self.record_llvm_failure(id, "LLVM compiler thread terminated".to_owned());
                return;
            };
            self.install_llvm(done);
        }
    }

    #[cfg(feature = "llvm-jit")]
    fn install_llvm(&mut self, done: llvm::LlvmDone) {
        if done.unavailable {
            // LLVM could not be loaded (e.g. LLVM-C.dll missing): Cranelift only.
            self.llvm_unavailable = true;
        }
        let index = done.trace.0 as usize;
        let Some(compiled) = self.compiled_mut(done.trace) else { return; };
        if compiled.llvm != (LlvmTierState::Queued { ticket: done.ticket }) {
            return; // stale result for a replaced trace slot
        }
        match done.result {
            Ok(code) => {
                compiled.entry = unsafe { std::mem::transmute::<usize, NativeTraceFn>(code.address) };
                compiled.code_ptr = code.address as *const u8;
                compiled.llvm = LlvmTierState::Installed;
                compiled.llvm_has_code = true;
                if let Some(text) = code.optimized_ir {
                    compiled.debug_text = Some(text);
                }
                if let Some(slot) = self.entry_table.get_mut(index) {
                    *slot = code.address;
                }
                self.stats.llvm_traces_installed = self.stats.llvm_traces_installed.saturating_add(1);
                self.stats.llvm_compile_micros = self.stats.llvm_compile_micros.saturating_add(code.micros);
                if done.region {
                    let members = self.llvm_regions.get(&done.trace).map_or(0, Vec::len) as u64;
                    self.stats.llvm_regions_installed = self.stats.llvm_regions_installed.saturating_add(1);
                    self.stats.llvm_region_members = self.stats.llvm_region_members.saturating_add(members);
                }
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] LLVM {} installed for {:?} ({} us)",
                        if done.region { "region" } else { "tier" },
                        done.trace,
                        code.micros
                    );
                }
            }
            Err(error) if done.region && !done.unavailable => {
                // Never retry this region; compile the head alone unless it
                // already runs LLVM code (a failed regrowth).
                compiled.llvm_region_failed = true;
                let had_code = compiled.llvm_has_code;
                compiled.llvm = if had_code { LlvmTierState::Installed } else { LlvmTierState::Cold };
                self.llvm_regions.remove(&done.trace);
                self.record_llvm_failure(done.trace, error);
                if !had_code {
                    self.request_llvm(done.trace);
                }
            }
            Err(error) => {
                compiled.llvm = LlvmTierState::Failed;
                self.record_llvm_failure(done.trace, error);
            }
        }
    }

    fn compile_trace(&mut self, trace: &Trace) -> Result<CompiledTrace, TracingJitError> {
        let options = self.options.clone();
        if self.backend.is_none() {
            let backend = CraneliftBackend::new(&options).map_err(|message| {
                TracingJitError::CraneliftLowering {
                    trace: trace.id,
                    message,
                }
            })?;
            self.backend = Some(backend);
        }

        let compiler = CraneliftTraceCompiler::new(trace, &options)?;
        let backend = self.backend.as_mut().unwrap();
        let result = compiler.compile(backend);
        if result.is_err() {
            // A lowering error can bypass FunctionBuilder::finalize. A later
            // trace must not reuse the partially populated SSA builder context.
            backend.function_context = FunctionBuilderContext::new();
            backend.context.clear();
        }
        result
    }


    fn describe_shared_bindings<R: TraceRuntime>(
        &self,
        runtime: &R,
        trace: &Trace,
    ) -> Option<(Box<[VmBindingKey]>, Box<[VmBindingDescriptor]>)> {
        let (_, keys, _) = collect_vm_bindings(trace);
        let mut descriptors = Vec::with_capacity(keys.len());
        for key in keys.iter().copied() {
            let descriptor = match key.kind {
                // Shape IDs are allocated independently by each isolated heap.
                // Sharing them requires a semantic shape schema, not a numeric ID.
                VmBindingKind::ShapeId => return None,
                VmBindingKind::ProfileCounters => VmBindingDescriptor::ProfileCounters,
                VmBindingKind::MethodEpoch => VmBindingDescriptor::MethodEpoch(key.raw),
                VmBindingKind::DenseSlot => VmBindingDescriptor::DenseSlot(key.raw as u32),
                VmBindingKind::FieldSlot => VmBindingDescriptor::FieldSlot(key.raw as u32),
                _ => runtime.trace_describe_vm_binding(key.kind, key.raw)?,
            };
            descriptors.push(descriptor);
        }
        Some((keys, descriptors.into_boxed_slice()))
    }

    fn rebind_shared_bindings<R: TraceRuntime>(
        &self,
        runtime: &R,
        code: &SharedCompiledCode,
    ) -> Option<Box<[u64]>> {
        if code.binding_keys.len() != code.bindings.len() {
            return None;
        }
        let mut words = Vec::with_capacity(code.bindings.len());
        for binding in code.bindings.iter() {
            let word = match binding {
                // The generated direct semantics are valid only for the method
                // table epoch under which the trace was recorded.
                VmBindingDescriptor::MethodEpoch(expected) => {
                    if runtime.trace_method_epoch() != *expected {
                        return None;
                    }
                    *expected
                }
                VmBindingDescriptor::DenseSlot(slot) => *slot as u64,
                VmBindingDescriptor::FieldSlot(slot) => *slot as u64,
                // Patched with this worker's own counters by instantiate_shared_code.
                VmBindingDescriptor::ProfileCounters => 0,
                _ => runtime.trace_resolve_vm_binding(binding)?,
            };
            words.push(word);
        }
        Some(words.into_boxed_slice())
    }

    fn instantiate_shared_code<R: TraceRuntime>(
        &self,
        runtime: &R,
        local_id: TraceId,
        code: Arc<SharedCompiledCode>,
    ) -> Option<CompiledTrace> {
        // Side traces currently encode their closing root TraceId as a native
        // immediate. Root/entry traces are fully relocatable through local tables.
        if matches!(code.trace.anchor.kind, TraceKind::Side) {
            return None;
        }
        let mut vm_bindings = self.rebind_shared_bindings(runtime, &code)?;
        let profile = install_profile_counters(&mut vm_bindings, &code.binding_keys, code.exits.len());
        let mut stable_tagged = HashMap::<u64, u64>::default();
        for (key, word) in code.binding_keys.iter().zip(vm_bindings.iter()) {
            if key.kind == VmBindingKind::StableTagged {
                stable_tagged.insert(key.raw, *word);
            }
        }

        let localize_constant = |constant: &mut TraceConstant| {
            if let TraceConstant::StableTagged(bits) = constant {
                if let Some(local) = stable_tagged.get(&*bits).copied() {
                    *bits = local;
                }
            }
        };

        let mut trace = code.trace.clone();
        trace.id = local_id;
        for value in &mut trace.values {
            if let TraceValueOrigin::Constant(constant) = &mut value.origin {
                localize_constant(constant);
            }
        }
        for exit in &mut trace.exits {
            for frame in &mut exit.frames {
                for write in &mut frame.writes {
                    if let SnapshotValue::Constant(constant) = &mut write.value {
                        localize_constant(constant);
                    }
                }
            }
        }

        let mut exits = code.exits.clone();
        for plan in &mut exits {
            for write in &mut plan.writes {
                if let ExitWriteSource::Constant(constant) = &mut write.source {
                    localize_constant(constant);
                }
            }
        }
        let exit_count = exits.len();
        let debug_text = code.debug_text.clone();
        let entry: NativeTraceFn = unsafe { std::mem::transmute(code.entry_addr) };
        let dispatcher: NativeDispatcherFn = unsafe { std::mem::transmute(code.dispatcher_addr) };
        Some(CompiledTrace {
            trace,
            code_ptr: code.entry_addr as *const u8,
            entry,
            dispatcher,
            vm_bindings,
            vm_binding_keys: code.binding_keys.clone(),
            exits,
            exit_hits: vec![0; exit_count],
            side_trace_attempted: vec![false; exit_count],
            native_links: vec![u32::MAX; exit_count].into_boxed_slice(),
            root_trace: local_id,
            tree_depth: 0,
            shared_trace: Some(code.version),
            _shared_code: Some(code),
            _shared_repository_owner: self.shared_repository.clone(),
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

    fn adopt_shared_code<R: TraceRuntime>(
        &mut self,
        runtime: &R,
        code: Arc<SharedCompiledCode>,
    ) -> Option<TraceId> {
        let id = TraceId(self.next_trace_id);
        let compiled = self.instantiate_shared_code(runtime, id, code.clone())?;
        self.next_trace_id = self.next_trace_id.wrapping_add(1);
        self.insert_compiled(id, compiled);
        if jit_events_enabled() {
            eprintln!(
                "[napalm-jit] adopted shared {:?} generation {} as local {:?}",
                code.version.id, code.version.generation, id
            );
        }
        self.stats.shared_repository_shared_adoptions = self
            .stats
            .shared_repository_shared_adoptions
            .saturating_add(1);
        Some(id)
    }

    fn compile_shared_code<R: TraceRuntime>(
        &mut self,
        runtime: &R,
        trace: &Trace,
        ticket: &SharedCompileTicket,
    ) -> Result<Option<(CompiledTrace, Arc<SharedCompiledCode>)>, String> {
        if matches!(trace.anchor.kind, TraceKind::Side)
            || trace.exits.iter().any(|exit| matches!(exit.target, ExitTarget::Trace(_)))
        {
            return Ok(None);
        }
        let Some((expected_keys, bindings)) = self.describe_shared_bindings(runtime, trace) else {
            return Ok(None);
        };
        let Some(repository) = self.shared_repository.clone() else {
            return Ok(None);
        };
        let image = repository.compile_shared(trace, &self.options)?;
        if image.binding_keys.as_ref() != expected_keys.as_ref() {
            return Err("shared compiler produced a different VM-binding layout".to_owned());
        }
        let code = Arc::new(SharedCompiledCode {
            version: ticket.version(),
            trace: image.trace,
            entry_addr: image.entry_addr,
            dispatcher_addr: image.dispatcher_addr,
            binding_keys: image.binding_keys,
            bindings,
            exits: image.exits,
            debug_text: image.debug_text,
        });
        let compiled = self
            .instantiate_shared_code(runtime, trace.id, code.clone())
            .ok_or_else(|| "owner could not rebind its own shared trace".to_owned())?;
        Ok(Some((compiled, code)))
    }

    pub fn trace(&self, id: TraceId) -> Option<&Trace> {
        self.compiled(id).map(|compiled| &compiled.trace)
    }

    #[cfg(test)]
    pub(crate) fn compiled_traces_for_test(&self) -> impl Iterator<Item = &Trace> {
        self.traces.iter().flatten().map(|compiled| &compiled.trace)
    }

    pub fn disassembly(&self, id: TraceId) -> Option<String> {
        self.compiled(id)
            .and_then(|compiled| compiled.debug_text.clone())
    }

    /// Prime manager-side hotness after the interpreter's dense per-PC counter
    /// has already paid the cold-tier threshold. This keeps HashMap traffic out
    /// of cold calls without changing retry/blacklist semantics here.
    pub(crate) fn preheat_entry(&mut self, location: TraceLocation) {
        let threshold = self.options.hot_entry_threshold.max(1);
        let state = self.entries.entry(location).or_default();
        state.hotness = state.hotness.max(threshold.max(state.retry_after));
    }

    /// Prime a worker-local entry from aggregate cross-worker heat exactly once.
    /// Subsequent recording failures obey this worker's local retry/backoff
    /// instead of being retriggered by the monotonic shared counter.
    pub(crate) fn preheat_entry_from_shared(&mut self, location: TraceLocation) {
        let threshold = self.options.hot_entry_threshold.max(1);
        let state = self.entries.entry(location).or_default();
        if state.shared_primed {
            return;
        }
        state.shared_primed = true;
        state.hotness = state.hotness.max(threshold.max(state.retry_after));
    }

    /// Record a bounded acyclic path. Recording executes the prefix once, so
    /// newly compiled entries are first used on a subsequent visit.
    pub fn on_entry<R: TraceRuntime>(&mut self, runtime: &mut R)
        -> Result<JitAction, TracingJitError>
    {
        if self.options.hot_entry_threshold == 0 { return Ok(JitAction::Interpreted); }
        let location = runtime.trace_current_location();
        self.stats.entry_hits += 1;
        if self.cranelift_work_pending() {
            self.poll_cranelift();
        }
        {
            let state = self.entries.entry(location).or_default();
            if state.blacklisted { return Ok(JitAction::Blacklisted); }
            if let Some(trace) = state.trace { return self.enter_compiled(runtime, trace); }
            if state.pending.is_some() { return Ok(JitAction::Interpreted); }
            state.hotness = state.hotness.saturating_add(1);
            if state.hotness < self.options.hot_entry_threshold.max(state.retry_after) {
                return Ok(JitAction::Interpreted);
            }
        }

        let repository_ticket = match self.claim_repository(SharedTraceKey::Entry(location)) {
            SharedCompileClaim::Disabled => None,
            SharedCompileClaim::Claimed(ticket) => Some(ticket),
            SharedCompileClaim::Ready(code) => {
                let version = code.version;
                if let Some(id) = self.adopt_shared_code(runtime, code) {
                    let state = self.entries.get_mut(&location).unwrap();
                    state.trace = Some(id);
                    state.repository_trace = Some(version);
                    // Unlike a freshly recorded entry, adoption has not executed
                    // the prefix yet, so native code can take over immediately.
                    return self.enter_compiled(runtime, id);
                }
                self.stats.shared_repository_rebind_rejections = self
                    .stats
                    .shared_repository_rebind_rejections
                    .saturating_add(1);
                None
            }
            SharedCompileClaim::Busy(_busy) => {
                if let Some(state) = self.entries.get_mut(&location) {
                    state.hotness = self.options.hot_entry_threshold / 2;
                }
                return Ok(JitAction::Interpreted);
            }
        };
        let id = TraceId(self.next_trace_id);
        self.next_trace_id = self.next_trace_id.wrapping_add(1);
        self.stats.recordings_started += 1;
        // Entry and side recordings have no retry path: only definite verdicts.
        let mut loop_functions = self.native_loop_functions();
        loop_functions.retain(|_, long| *long);
        let recorder = TraceRecorder::new(&self.options, id, location)
            .with_native_loop_functions(loop_functions);
        let result = match recorder.record_impl(runtime, RecordingMode::Entry) {
            Ok(trace) => {
                self.stats.recordings_succeeded += 1;
                self.stats.recorded_bytecodes += trace.stats.recorded_bytecodes as u64;
                self.stats.inlined_calls += trace.stats.inlined_calls as u64;
                self.stats.sunk_allocations += trace.stats.sunk_allocations as u64;
                self.stats.devirtualized_calls += trace.stats.devirtualized_calls as u64;
                self.stats.spread_inlined_calls += trace.stats.spread_inlined_calls as u64;
                self.stats.spread_direct_calls += trace.stats.spread_direct_calls as u64;
                self.stats.invoke_direct_calls += trace.stats.invoke_direct_calls as u64;
                self.stats.invoke_super_direct_calls += trace.stats.invoke_super_direct_calls as u64;
                self.stats.closure_direct_calls += trace.stats.closure_direct_calls as u64;
                self.stats.invoke_closure_direct_calls += trace.stats.invoke_closure_direct_calls as u64;
                self.stats.closure_capture_staged_calls += trace.stats.closure_capture_staged_calls as u64;
                self.stats.pruned_snapshot_writes += trace.stats.pruned_snapshot_writes as u64;
                self.stats.eliminated_trace_guards += trace.stats.eliminated_guards as u64;
                self.stats.eliminated_trace_boxes += trace.stats.eliminated_boxes as u64;
                self.stats.eliminated_trace_copies += trace.stats.eliminated_copies as u64;
                self.stats.trace_gvn_eliminated += trace.stats.gvn_eliminated as u64;
                self.stats.trace_licm_hoisted += trace.stats.licm_hoisted as u64;
                self.stats.trace_pre_eliminated += trace.stats.pre_eliminated as u64;
                if trace.stats.recorded_bytecodes < self.options.min_entry_trace_bytecodes as usize {
                    let state = self.entries.get_mut(&location).unwrap();
                    state.blacklisted = true;
                    self.stats.blacklisted_entries = self.stats.blacklisted_entries.saturating_add(1);
                    self.stats.entry_traces_too_small = self.stats.entry_traces_too_small.saturating_add(1);
                    self.stats.last_abort = Some(format!(
                        "entry region too small: {} bytecodes < {}",
                        trace.stats.recorded_bytecodes,
                        self.options.min_entry_trace_bytecodes,
                    ));
                    return Ok(JitAction::Blacklisted);
                }
                // Recording already executed the prefix, so even the synchronous
                // path only enters this trace on a later visit: compiling in the
                // background loses nothing.
                if repository_ticket.is_none()
                    && self.cranelift_async()
                    && self.submit_cranelift(&trace, PendingOrigin::Entry(location)).is_ok()
                {
                    let state = self.entries.get_mut(&location).unwrap();
                    if state.trace.is_none() {
                        state.pending = Some(id);
                    }
                    return Ok(JitAction::Interpreted);
                }
                if let Some(ticket) = repository_ticket.as_ref() {
                    match self.compile_shared_code(runtime, &trace, ticket) {
                        Ok(Some((compiled, code))) => Ok((compiled, Some(code))),
                        Ok(None) => self
                            .compile_trace(&trace)
                            .map(|compiled| (compiled, None))
                            .map_err(|error| error.to_string()),
                        Err(shared_error) => {
                            self.stats.shared_repository_shared_compile_failures = self
                                .stats
                                .shared_repository_shared_compile_failures
                                .saturating_add(1);
                            self.compile_trace(&trace)
                                .map(|compiled| (compiled, None))
                                .map_err(|local_error| format!(
                                    "shared compile failed: {shared_error}; private fallback failed: {local_error}"
                                ))
                        }
                    }
                } else {
                    self.compile_trace(&trace)
                        .map(|compiled| (compiled, None))
                        .map_err(|error| error.to_string())
                }
            }
            Err(RecordOutcome::Abort(reason)) => Err(reason.to_string()),
            Err(RecordOutcome::Fatal(error)) => return Err(error),
        };
        match result {
            Ok((mut compiled, published_code)) => {
                let shared_id = repository_ticket.as_ref().map(SharedCompileTicket::version);
                if compiled.shared_trace.is_none() {
                    compiled.shared_trace = shared_id;
                }
                self.insert_compiled(id, compiled);
                let state = self.entries.get_mut(&location).unwrap();
                state.trace = Some(id);
                state.repository_trace = shared_id;
                self.stats.traces_compiled += 1;
                self.stats.entry_traces_compiled += 1;
                if let Some(ticket) = repository_ticket {
                    if let Some(code) = published_code {
                        if jit_events_enabled() {
                            eprintln!(
                                "[napalm-jit] published shared {:?} generation {}",
                                code.version.id, code.version.generation
                            );
                        }
                        ticket.publish_shared(code);
                        self.stats.shared_repository_shared_publications = self
                            .stats
                            .shared_repository_shared_publications
                            .saturating_add(1);
                    } else {
                        ticket.publish_private();
                        self.stats.shared_repository_private_publications = self
                            .stats
                            .shared_repository_private_publications
                            .saturating_add(1);
                    }
                }
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] compiled entry {:?} at {:?}:{}", id, location.function, location.pc.0);
                }
                Ok(JitAction::Compiled { trace: id })
            }
            Err(reason) => {
                if let Some(ticket) = repository_ticket {
                    ticket.fail();
                }
                self.stats.recordings_aborted += 1;
                self.stats.last_abort = Some(reason.clone());
                let state = self.entries.get_mut(&location).unwrap();
                state.failures = state.failures.saturating_add(1);
                state.hotness = 0;
                state.retry_after = self.options.hot_entry_threshold.max(state.retry_after)
                    .saturating_mul(2);
                if state.failures >= self.options.max_failures_before_blacklist {
                    state.blacklisted = true;
                    self.stats.blacklisted_entries += 1;
                }
                if jit_events_enabled() {
                    eprintln!("[napalm-jit] entry abort {:?}:{}: {}", location.function, location.pc.0, reason);
                }
                Ok(JitAction::RecordingAborted { reason })
            }
        }
    }

    pub(crate) fn entry_trace(&self, location: TraceLocation) -> Option<TraceId> {
        self.entries.get(&location).and_then(|state| state.trace)
    }

    /// Functions owning an installed loop trace that does real work per entry
    /// (on average at least `LONG_NATIVE_LOOP_ITERATIONS` native iterations
    /// per manager entry). Very short loops (`while (j < 4)`) cost little in
    /// the interpreter, so tracing their callers around a direct call pays.
    /// Loops still compiling, or with fewer than `MIN_PROFILE_ENTRIES` entries,
    /// are reported as warming so the caller retries instead of guessing.
    fn native_loop_functions(&self) -> SmallMap<FuncId, bool> {
        // A `while (j < 4)` helper loop averages 3 native iterations per entry
        // (its first iteration runs in the interpreter); a loop with frequent
        // data-dependent side exits still averages more and gains far more
        // from native code than the caller loses.
        const LONG_NATIVE_LOOP_ITERATIONS: u64 = 4;
        const MIN_PROFILE_ENTRIES: u64 = 2;
        let mut functions = SmallMap::<FuncId, bool>::default();
        for (key, state) in &self.loops {
            let verdict = match state.trace.and_then(|trace| self.compiled(trace)) {
                Some(compiled) => {
                    let (entries, iterations) = (compiled.activations, compiled.activation_iterations);
                    if jit_events_enabled() {
                        eprintln!(
                            "[napalm-jit] callee loop {:?}:{} profile: {entries} entries, {iterations} iterations",
                            key.location.function, key.location.pc.0
                        );
                    }
                    if entries < MIN_PROFILE_ENTRIES {
                        Some(false)
                    } else if iterations >= entries.saturating_mul(LONG_NATIVE_LOOP_ITERATIONS) {
                        Some(true)
                    } else {
                        None
                    }
                }
                None if state.pending.is_some() => Some(false),
                None => None,
            };
            if let Some(verdict) = verdict {
                match functions.get_mut(&key.location.function) {
                    Some(entry) => *entry |= verdict,
                    None => {
                        functions.insert(key.location.function, verdict);
                    }
                }
            }
        }
        functions
    }

    pub(crate) fn entry_blacklisted(&self, location: TraceLocation) -> bool {
        self.entries.get(&location).is_some_and(|state| state.blacklisted)
    }

    /// Called when baseline execution arrives at a known loop header.
    ///
    /// The recorder executes one real iteration when the threshold is crossed.
    /// Therefore, after successful recording the interpreter is again at the loop
    /// header and the just-compiled native trace can immediately take over.
    pub fn on_loop_header<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
    ) -> Result<JitAction, TracingJitError> {
        let location = runtime.trace_current_location();
        let key = LoopKey { location };
        let shared_hotness = self
            .shared_profile
            .as_ref()
            .map_or(0, |profile| profile.bump_loop(location));

        self.stats.loop_header_hits += 1;
        if self.cranelift_work_pending() {
            self.poll_cranelift();
        }

        {
            let state = self.loops.entry(key).or_default();
            if !state.shared_primed
                && shared_hotness >= self.options.hot_loop_threshold.max(1)
            {
                state.shared_primed = true;
                let threshold = self.options.hot_loop_threshold.max(state.retry_after).max(1);
                state.hotness = state.hotness.max(threshold.saturating_sub(1));
            }
            if state.blacklisted {
                return Ok(JitAction::Blacklisted);
            }

            if let Some(trace) = state.trace {
                return self.enter_compiled(runtime, trace);
            }
            // Code is still being generated in the background. Never report
            // `Compiled` for it: the interpreter caches that TraceId.
            if state.pending.is_some() {
                return Ok(JitAction::Interpreted);
            }

            state.hotness = state.hotness.saturating_add(1);
            if state.hotness < self.options.hot_loop_threshold.max(state.retry_after) {
                return Ok(JitAction::Interpreted);
            }
        }

        let repository_ticket = match self.claim_repository(SharedTraceKey::Loop(location)) {
            SharedCompileClaim::Disabled => None,
            SharedCompileClaim::Claimed(ticket) => Some(ticket),
            SharedCompileClaim::Ready(code) => {
                let version = code.version;
                if let Some(id) = self.adopt_shared_code(runtime, code) {
                    let state = self.loops.get_mut(&key).unwrap();
                    state.trace = Some(id);
                    state.repository_trace = Some(version);
                    return self.enter_compiled(runtime, id);
                }
                self.stats.shared_repository_rebind_rejections = self
                    .stats
                    .shared_repository_rebind_rejections
                    .saturating_add(1);
                None
            }
            SharedCompileClaim::Busy(_busy) => {
                if let Some(state) = self.loops.get_mut(&key) {
                    state.hotness = self.options.hot_loop_threshold / 2;
                }
                return Ok(JitAction::Interpreted);
            }
        };

        let trace_id = TraceId(self.next_trace_id);
        self.next_trace_id = self.next_trace_id.wrapping_add(1);
        self.stats.recordings_started += 1;

        let loop_body = static_loop_body(runtime.trace_program(), location);
        let recorder = TraceRecorder::new(&self.options, trace_id, location)
            .with_native_loop_functions(self.native_loop_functions())
            .with_loop_body(loop_body);
        let trace = match recorder.record(runtime) {
            Ok(trace) => trace,
            Err(RecordOutcome::Abort(reason)) => {
                if let Some(ticket) = repository_ticket {
                    ticket.fail();
                }
                self.stats.last_abort = Some(reason.to_string());
                self.stats.recordings_aborted += 1;
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] record abort {:?}:{}: {}",
                        location.function, location.pc.0, reason
                    );
                }
                let state = self.loops.get_mut(&key).unwrap();
                if matches!(reason, RecordingAbort::EnclosingLoop | RecordingAbort::LeftLoop | RecordingAbort::CalleeLoopWarming(_)) {
                    // This path may be short only for the current invocation
                    // (e.g. Mandelbrot's early pixels). Retry less often, but do
                    // not permanently disable a loop that can become hot later.
                    state.retry_after = self.options.hot_loop_threshold.max(state.retry_after)
                        .max(1).saturating_mul(2).min(4096);
                    state.hotness = 0;
                    return Ok(JitAction::RecordingAborted { reason: reason.to_string() });
                }
                state.failures = state.failures.saturating_add(1);
                // Back off instead of trying to record every iteration.
                state.hotness = self.options.hot_loop_threshold / 2;
                if state.failures >= self.options.max_failures_before_blacklist {
                    state.blacklisted = true;
                    self.stats.blacklisted_loops += 1;
                }
                return Ok(JitAction::RecordingAborted {
                    reason: reason.to_string(),
                });
            }
            Err(RecordOutcome::Fatal(error)) => return Err(error),
        };

        self.stats.recordings_succeeded += 1;
        self.stats.recorded_bytecodes += trace.stats.recorded_bytecodes as u64;
        self.stats.inlined_calls += trace.stats.inlined_calls as u64;
        self.stats.sunk_allocations += trace.stats.sunk_allocations as u64;
        self.stats.devirtualized_calls += trace.stats.devirtualized_calls as u64;
        self.stats.spread_inlined_calls += trace.stats.spread_inlined_calls as u64;
        self.stats.spread_direct_calls += trace.stats.spread_direct_calls as u64;
        self.stats.invoke_direct_calls += trace.stats.invoke_direct_calls as u64;
        self.stats.invoke_super_direct_calls += trace.stats.invoke_super_direct_calls as u64;
        self.stats.closure_direct_calls += trace.stats.closure_direct_calls as u64;
        self.stats.invoke_closure_direct_calls += trace.stats.invoke_closure_direct_calls as u64;
        self.stats.closure_capture_staged_calls += trace.stats.closure_capture_staged_calls as u64;
        self.stats.promoted_f64_loop_phis += trace.stats.promoted_f64_loop_phis as u64;
        self.stats.promoted_i32_loop_phis += trace.stats.promoted_i32_loop_phis as u64;
        self.stats.promoted_u32_loop_phis += trace.stats.promoted_u32_loop_phis as u64;
        self.stats.pruned_snapshot_writes += trace.stats.pruned_snapshot_writes as u64;
        self.stats.eliminated_trace_guards += trace.stats.eliminated_guards as u64;
        self.stats.eliminated_trace_boxes += trace.stats.eliminated_boxes as u64;
        self.stats.eliminated_trace_copies += trace.stats.eliminated_copies as u64;
        self.stats.trace_gvn_eliminated += trace.stats.gvn_eliminated as u64;
        self.stats.trace_licm_hoisted += trace.stats.licm_hoisted as u64;
        self.stats.trace_pre_eliminated += trace.stats.pre_eliminated as u64;

        // Background tier: baseline keeps running this loop while Cranelift
        // generates the (identical) code; a later header visit enters it.
        if repository_ticket.is_none()
            && self.cranelift_async()
            && self.submit_cranelift(&trace, PendingOrigin::Loop(key)).is_ok()
        {
            let state = self.loops.get_mut(&key).unwrap();
            if state.trace.is_none() {
                state.pending = Some(trace_id);
            }
            if jit_events_enabled() {
                eprintln!(
                    "[napalm-jit] queued {:?} at {:?}:{} for background Cranelift (bytecodes={}, nodes={}, exits={}, phis={})",
                    trace_id, location.function, location.pc.0, trace.stats.recorded_bytecodes,
                    trace.nodes.len(), trace.exits.len(), trace.loop_phis.len(),
                );
            }
            if std::env::var_os("NAPALM_JIT_DUMP").is_some() {
                dump_trace(&trace);
            }
            return Ok(JitAction::Interpreted);
        }

        let compile_result = if let Some(ticket) = repository_ticket.as_ref() {
            match self.compile_shared_code(runtime, &trace, ticket) {
                Ok(Some((compiled, code))) => Ok((compiled, Some(code))),
                Ok(None) => self
                    .compile_trace(&trace)
                    .map(|compiled| (compiled, None)),
                Err(shared_error) => {
                    self.stats.shared_repository_shared_compile_failures = self
                        .stats
                        .shared_repository_shared_compile_failures
                        .saturating_add(1);
                    self.compile_trace(&trace).map(|compiled| (compiled, None)).map_err(|local_error| {
                        TracingJitError::CraneliftLowering {
                            trace: trace.id,
                            message: format!(
                                "shared compile failed: {shared_error}; private fallback failed: {local_error}"
                            ),
                        }
                    })
                }
            }
        } else {
            self.compile_trace(&trace).map(|compiled| (compiled, None))
        };

        let (mut compiled, published_code) = match compile_result {
            Ok(compiled) => compiled,
            Err(error) => {
                if let Some(ticket) = repository_ticket {
                    ticket.fail();
                }
                self.stats.last_abort = Some(error.to_string());
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] compile abort {:?}:{}: {}",
                        location.function, location.pc.0, error
                    );
                }
                // A trace-tier lowering failure is not a language/runtime error.
                // Baseline execution remains authoritative, so back off and let
                // the interpreter continue.
                let state = self.loops.get_mut(&key).unwrap();
                state.failures = state.failures.saturating_add(1);
                state.hotness = self.options.hot_loop_threshold / 2;
                if state.failures >= self.options.max_failures_before_blacklist {
                    state.blacklisted = true;
                    self.stats.blacklisted_loops += 1;
                }
                return Ok(JitAction::RecordingAborted {
                    reason: error.to_string(),
                });
            }
        };

        let shared_id = repository_ticket.as_ref().map(SharedCompileTicket::version);
        if compiled.shared_trace.is_none() {
            compiled.shared_trace = shared_id;
        }
        self.stats.traces_compiled += 1;
        {
            let state = self.loops.get_mut(&key).unwrap();
            state.trace = Some(trace_id);
            state.repository_trace = shared_id;
        }
        self.insert_compiled(trace_id, compiled);
        if let Some(ticket) = repository_ticket {
            if let Some(code) = published_code {
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] published shared {:?} generation {}",
                        code.version.id, code.version.generation
                    );
                }
                ticket.publish_shared(code);
                self.stats.shared_repository_shared_publications = self
                    .stats
                    .shared_repository_shared_publications
                    .saturating_add(1);
            } else {
                ticket.publish_private();
                self.stats.shared_repository_private_publications = self
                    .stats
                    .shared_repository_private_publications
                    .saturating_add(1);
            }
        }
        if jit_events_enabled() {
            eprintln!(
                "[napalm-jit] compiled {:?} at {:?}:{} (bytecodes={}, nodes={}, exits={}, phis={})",
                trace_id,
                location.function,
                location.pc.0,
                trace.stats.recorded_bytecodes,
                trace.nodes.len(),
                trace.exits.len(),
                trace.loop_phis.len(),
            );
        }
        if std::env::var_os("NAPALM_JIT_DUMP").is_some() {
            dump_trace(&trace);
        }

        // Recording one iteration ended at the same root header.
        if runtime.trace_current_location() == location {
            self.enter_compiled(runtime, trace_id)
        } else {
            Ok(JitAction::Compiled { trace: trace_id })
        }
    }

    /// Enter an already compiled trace by dense TraceId. The interpreter caches
    /// this ID beside the prepared loop header, bypassing the loop-state HashMap
    /// after tiering has succeeded.
    #[inline]
    pub(crate) fn enter_trace<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
        trace: TraceId,
    ) -> Result<JitAction, TracingJitError> {
        self.enter_compiled(runtime, trace)
    }

    /// Convenience hook for a baseline backward jump.
    ///
    /// The interpreter can call this after it has set its PC to `to`. Forward
    /// jumps are ignored. This avoids adding counters to every bytecode dispatch.
    pub fn on_backedge<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
        from: TraceLocation,
        to: TraceLocation,
    ) -> Result<JitAction, TracingJitError> {
        if from.function != to.function || to.pc.0 >= from.pc.0 {
            return Ok(JitAction::Interpreted);
        }

        if runtime.trace_current_location() != to {
            return Err(TracingJitError::Activation(
                "on_backedge must be called after setting the interpreter PC to target".to_owned(),
            ));
        }
        self.on_loop_header(runtime)
    }

    fn enter_compiled<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
        initial_trace: TraceId,
    ) -> Result<JitAction, TracingJitError> {
        let mut trace_id = initial_trace;

        // A generated Cranelift dispatcher follows already-stitched trace-tree
        // edges without re-entering this Rust manager. Rust is involved only when
        // an exit is still unlinked, a runtime helper terminates the trace, or the
        // source program itself returns/suspends.
        loop {
            // Stitch side traces whose background Cranelift code just finished.
            if self.cranelift_work_pending() {
                self.poll_cranelift();
            }
            // Tier-2: install finished LLVM code before building the activation,
            // and count this native visit toward LLVM hotness.
            self.poll_llvm();
            self.note_native_visits(trace_id, 1);

            let inputs = runtime
                .trace_activation_inputs()
                .map_err(runtime_error)?;

            if inputs.general.is_null()
                || inputs.arguments.is_null()
                || inputs.returns.is_null()
                || inputs.special.is_null()
            {
                return Err(TracingJitError::Activation(
                    "runtime returned null trace register-bank pointer".to_owned(),
                ));
            }
            if self.compiled(trace_id).is_none() {
                return Err(TracingJitError::CraneliftLowering {
                    trace: trace_id,
                    message: "compiled trace disappeared".to_owned(),
                });
            }

            let mut activation = TraceActivation::new(inputs);
            if let Some(helper) = runtime.trace_new_object_helper() {
                activation.new_object = helper;
            }
            activation.exit_virtual_words = self.exit_virtual_words.as_mut_ptr();
            activation.method_epoch = runtime.trace_method_epoch();
            activation.trace_entries = self.entry_table.as_ptr();
            activation.trace_link_tables = self.link_table_ptrs.as_ptr();
            activation.trace_vm_bindings = self.vm_binding_table_ptrs.as_ptr();
            activation.trace_entries_len = self.entry_table.len() as u32;
            activation.next_trace = trace_id.0;
            activation.dispatch_links_remaining = if self.options.native_loop_iteration_budget == 0 {
                u32::MAX
            } else {
                self.options.native_loop_iteration_budget
            };
            #[cfg(feature = "llvm-jit")]
            if let Some(service) = self.llvm_service.as_ref() {
                activation.tier_up_pending = service.ready_flag();
            }

            // The dispatcher is part of the executable ownership domain. Shared
            // traces use the repository compiler's dispatcher; private traces use
            // this worker's local backend. Either dispatcher can indirect-call a
            // mixed local table of shared and private trace entry points.
            let dispatcher = self.compiled(trace_id).unwrap().dispatcher;

            self.stats.native_entries = self.stats.native_entries.saturating_add(1);
            if matches!(self.compiled(trace_id).unwrap().trace.anchor.kind, TraceKind::Entry) {
                self.stats.entry_native_entries += 1;
            }
            let result = unsafe { dispatcher(&mut activation) };
            let producer = TraceId(activation.next_trace);
            if let Some(entered) = self.compiled_mut(trace_id) {
                entered.activations = entered.activations.saturating_add(1);
                entered.activation_iterations = entered
                    .activation_iterations
                    .saturating_add(activation.native_iterations as u64);
            }

            match result {
                TRACE_RESULT_SIDE_EXIT => {
                    self.stats.side_exits = self.stats.side_exits.saturating_add(1);
                    match self.apply_side_exit(runtime, producer, &activation)? {
                        SideExitDispatch::Action(action) => return Ok(action),
                        SideExitDispatch::Link(child) => {
                            // This path is normally taken only once while a hot edge
                            // is being stitched. Subsequent executions are consumed by
                            // the native dispatcher directly. Rebuild activation here
                            // because side-trace compilation may have reallocated the
                            // dense entry/link pointer tables.
                            trace_id = child;
                            continue;
                        }
                    }
                }

                TRACE_RESULT_RETURNED | TRACE_RESULT_RUNTIME => {
                    return Ok(JitAction::EnteredNative { trace: producer });
                }

                TRACE_RESULT_LINK => {
                    let next = TraceId(activation.next_trace);
                    // The dispatcher yielded with fuel left: upgraded code is
                    // ready. Install it (top of loop) and continue natively.
                    if activation.dispatch_links_remaining != 0 && self.compiled(next).is_some() {
                        trace_id = next;
                        continue;
                    }
                    // Dispatcher fuel expired after the linked exit had already
                    // materialized the child entry state. Resume baseline at that
                    // exact trace anchor to preserve cooperative runtime/GC access.
                    let location = self
                        .compiled(next)
                        .ok_or_else(|| TracingJitError::CraneliftLowering {
                            trace: next,
                            message: "dispatcher yielded to an unknown child trace".to_owned(),
                        })?
                        .trace
                        .anchor
                        .location;
                    runtime.trace_set_location(location).map_err(runtime_error)?;
                    self.stats.native_budget_exits = self.stats.native_budget_exits.saturating_add(1);
                    return Ok(JitAction::EnteredNative { trace: next });
                }

                other => {
                    return Err(TracingJitError::Activation(format!(
                        "native trace {:?} returned unknown result code {}",
                        producer, other
                    )));
                }
            }
        }
    }

    fn try_record_side_trace<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
        parent: TraceId,
        parent_exit: SideExitId,
        start: TraceLocation,
        close_at: TraceLocation,
        link_to: TraceId,
    ) -> Result<Option<TraceId>, TracingJitError> {
        let root = self
            .compiled(link_to)
            .map(|compiled| compiled.trace.anchor.location)
            .unwrap_or(close_at);
        let repository_ticket = match self.claim_repository(SharedTraceKey::Side {
            root,
            start,
            close_at,
            parent_exit: parent_exit.0,
        }) {
            SharedCompileClaim::Disabled => None,
            SharedCompileClaim::Claimed(ticket) => Some(ticket),
            // Side traces still contain a local closing TraceId immediate. Phase 4
            // shares root/entry machine code; side traces stay worker-private.
            SharedCompileClaim::Ready(_code) => None,
            SharedCompileClaim::Busy(_busy) => {
                // `apply_side_exit` marks the edge attempted before calling us. A
                // repository deferral is not a real attempt, so let this worker
                // retry after the current global compiler releases the slot.
                if let Some(compiled) = self.compiled_mut(parent) {
                    if let Some(attempted) = compiled.side_trace_attempted.get_mut(parent_exit.0 as usize) {
                        *attempted = false;
                    }
                }
                return Ok(None);
            }
        };

        let trace_id = TraceId(self.next_trace_id);
        self.next_trace_id = self.next_trace_id.wrapping_add(1);
        self.stats.recordings_started = self.stats.recordings_started.saturating_add(1);

        let mut loop_functions = self.native_loop_functions();
        loop_functions.retain(|_, long| *long);
        let recorder = TraceRecorder::new(&self.options, trace_id, start)
            .with_native_loop_functions(loop_functions);
        let trace = match recorder.record_side(runtime, close_at, link_to) {
            Ok(trace) => trace,
            Err(RecordOutcome::Abort(reason)) => {
                if let Some(ticket) = repository_ticket {
                    ticket.fail();
                }
                self.stats.recordings_aborted = self.stats.recordings_aborted.saturating_add(1);
                self.stats.side_recordings_aborted = self.stats.side_recordings_aborted.saturating_add(1);
                self.stats.last_abort = Some(reason.to_string());
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] side record abort {:?}:{} -> {:?}:{}: {}",
                        start.function, start.pc.0, close_at.function, close_at.pc.0, reason
                    );
                }
                return Ok(None);
            }
            Err(RecordOutcome::Fatal(error)) => return Err(error),
        };

        self.stats.recordings_succeeded = self.stats.recordings_succeeded.saturating_add(1);
        self.stats.inlined_calls += trace.stats.inlined_calls as u64;
        self.stats.sunk_allocations += trace.stats.sunk_allocations as u64;
        self.stats.devirtualized_calls += trace.stats.devirtualized_calls as u64;
        self.stats.spread_inlined_calls += trace.stats.spread_inlined_calls as u64;
        self.stats.spread_direct_calls += trace.stats.spread_direct_calls as u64;
        self.stats.invoke_direct_calls += trace.stats.invoke_direct_calls as u64;
        self.stats.invoke_super_direct_calls += trace.stats.invoke_super_direct_calls as u64;
        self.stats.closure_direct_calls += trace.stats.closure_direct_calls as u64;
        self.stats.invoke_closure_direct_calls += trace.stats.invoke_closure_direct_calls as u64;
        self.stats.closure_capture_staged_calls += trace.stats.closure_capture_staged_calls as u64;
        self.stats.recorded_bytecodes = self
            .stats
            .recorded_bytecodes
            .saturating_add(trace.stats.recorded_bytecodes as u64);
        self.stats.promoted_f64_loop_phis = self
            .stats
            .promoted_f64_loop_phis
            .saturating_add(trace.stats.promoted_f64_loop_phis as u64);
        self.stats.promoted_i32_loop_phis = self
            .stats
            .promoted_i32_loop_phis
            .saturating_add(trace.stats.promoted_i32_loop_phis as u64);
        self.stats.promoted_u32_loop_phis = self
            .stats
            .promoted_u32_loop_phis
            .saturating_add(trace.stats.promoted_u32_loop_phis as u64);
        self.stats.pruned_snapshot_writes = self
            .stats
            .pruned_snapshot_writes
            .saturating_add(trace.stats.pruned_snapshot_writes as u64);
        self.stats.eliminated_trace_guards = self
            .stats
            .eliminated_trace_guards
            .saturating_add(trace.stats.eliminated_guards as u64);
        self.stats.eliminated_trace_boxes = self
            .stats
            .eliminated_trace_boxes
            .saturating_add(trace.stats.eliminated_boxes as u64);
        self.stats.eliminated_trace_copies = self
            .stats
            .eliminated_trace_copies
            .saturating_add(trace.stats.eliminated_copies as u64);
        self.stats.trace_gvn_eliminated = self
            .stats
            .trace_gvn_eliminated
            .saturating_add(trace.stats.gvn_eliminated as u64);
        self.stats.trace_licm_hoisted = self
            .stats
            .trace_licm_hoisted
            .saturating_add(trace.stats.licm_hoisted as u64);
        self.stats.trace_pre_eliminated = self
            .stats
            .trace_pre_eliminated
            .saturating_add(trace.stats.pre_eliminated as u64);

        if std::env::var_os("NAPALM_JIT_DUMP").is_some() {
            dump_trace(&trace);
        }
        // Background tier: the exit keeps returning to baseline until the code
        // is ready, then `poll_cranelift` stitches it exactly as below. The
        // caller only uses `Some` to continue in the (already compiled) root.
        if repository_ticket.is_none() && self.cranelift_async() {
            let depth = self
                .compiled(parent)
                .map(|compiled| compiled.tree_depth)
                .unwrap_or(0)
                .saturating_add(1);
            let origin = PendingOrigin::Side { parent, exit: parent_exit, root: link_to, depth };
            if self.submit_cranelift(&trace, origin).is_ok() {
                return Ok(Some(trace_id));
            }
        }
        let mut compiled = match self.compile_trace(&trace) {
            Ok(compiled) => compiled,
            Err(error) => {
                if let Some(ticket) = repository_ticket {
                    ticket.fail();
                }
                self.stats.recordings_aborted = self.stats.recordings_aborted.saturating_add(1);
                self.stats.side_recordings_aborted = self.stats.side_recordings_aborted.saturating_add(1);
                self.stats.last_abort = Some(error.to_string());
                if jit_events_enabled() {
                    eprintln!(
                        "[napalm-jit] side compile abort {:?}:{}: {}",
                        start.function, start.pc.0, error
                    );
                }
                return Ok(None);
            }
        };

        let parent_depth = self
            .compiled(parent)
            .map(|compiled| compiled.tree_depth)
            .unwrap_or(0);
        let shared_id = repository_ticket.as_ref().map(SharedCompileTicket::version);
        compiled.root_trace = link_to;
        compiled.tree_depth = parent_depth.saturating_add(1);
        compiled.shared_trace = shared_id;
        self.insert_compiled(trace_id, compiled);
        self.stitch(parent, parent_exit, trace_id)?;
        if let Some(ticket) = repository_ticket {
            ticket.publish_private();
            self.stats.shared_repository_private_publications = self
                .stats
                .shared_repository_private_publications
                .saturating_add(1);
        }
        self.stats.traces_compiled = self.stats.traces_compiled.saturating_add(1);
        self.stats.side_traces_compiled = self.stats.side_traces_compiled.saturating_add(1);

        if jit_events_enabled() {
            eprintln!(
                "[napalm-jit] compiled side {:?} at {:?}:{} -> root {:?}:{} (bytecodes={}, exits={})",
                trace_id,
                start.function,
                start.pc.0,
                close_at.function,
                close_at.pc.0,
                trace.stats.recorded_bytecodes,
                trace.exits.len(),
            );
        }

        Ok(Some(trace_id))
    }

    fn apply_side_exit<R: TraceRuntime>(
        &mut self,
        runtime: &mut R,
        trace_id: TraceId,
        activation: &TraceActivation,
    ) -> Result<SideExitDispatch, TracingJitError> {
        const MIN_PROFITABLE_NATIVE_ITERATIONS: u32 = 8;

        let exit_index = activation.exit_id as usize;
        // Snapshot option values before borrowing a compiled trace mutably below.
        // Besides satisfying Rust's aliasing rules, this keeps option loads out of
        // the mutable side-exit accounting scope.
        let hot_side_exit_threshold = self.options.hot_side_exit_threshold.max(1);
        let cooldown_threshold = hot_side_exit_threshold.min(u16::MAX as u32) as u16;
        let is_entry = self.compiled(trace_id)
            .is_some_and(|compiled| matches!(compiled.trace.anchor.kind, TraceKind::Entry));
        let budget_tracking = !is_entry && self.options.native_loop_iteration_budget != 0;

        // Update mutable exit accounting first, but do not clone the exit plan.
        // The old implementation cloned two Vecs on every side exit. A nested
        // numeric loop such as Mandelbrot can exit hundreds of thousands of times,
        // turning a cold-path metadata operation into allocator traffic on the hot
        // path. Keep only Copy metadata here and borrow the plan below.
        const MAX_SIDE_TRACE_DEPTH: u8 = 4;

        let (root_trace, tree_depth, root_anchor) = {
            let compiled = self
                .compiled(trace_id)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: trace_id,
                    exit: activation.exit_id,
                })?;
            let root_trace = compiled.root_trace;
            let tree_depth = compiled.tree_depth;
            let fallback_anchor = compiled.trace.anchor.location;
            let root_anchor = self
                .compiled(root_trace)
                .map(|root| root.trace.anchor.location)
                .unwrap_or(fallback_anchor);
            (root_trace, tree_depth, root_anchor)
        };

        let (plan_id, target, watchdog_anchor, cooldown, attempt_side_trace) = {
            let compiled = self
                .compiled_mut(trace_id)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: trace_id,
                    exit: activation.exit_id,
                })?;

            let plan = compiled
                .exits
                .get(exit_index)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: trace_id,
                    exit: activation.exit_id,
                })?;
            let plan_id = plan.id;
            let target = plan.target;

            let hits = if let Some(hit) = compiled.exit_hits.get_mut(exit_index) {
                *hit = hit.saturating_add(1);
                *hit
            } else {
                0
            };

            let watchdog_anchor = (compiled.trace.native_budget_exit == Some(plan_id))
                .then_some(root_anchor);

            // Native entry has a fixed transition cost. Repeatedly entering a trace
            // for only a handful of iterations is slower than baseline even when the
            // generated machine code is good. This matters for inner Mandelbrot
            // loops, which may be entered once per pixel and escape very quickly.
            let unprofitable_exit = budget_tracking
                && watchdog_anchor.is_none()
                && matches!(target, ExitTarget::Interpreter(_))
                && activation.native_iterations < MIN_PROFITABLE_NATIVE_ITERATIONS;
            if unprofitable_exit {
                compiled.short_exit_streak = compiled.short_exit_streak.saturating_add(1);
            } else {
                compiled.short_exit_streak = 0;
            }
            // A repeatedly short exit is precisely where a side trace can remove
            // the native -> baseline -> native transition. Give trace-tree formation
            // priority over cooldown once the exit itself is hot.
            let side_trace_candidate = !is_entry && watchdog_anchor.is_none()
                && tree_depth < MAX_SIDE_TRACE_DEPTH
                && matches!(target, ExitTarget::Interpreter(_))
                && hits >= hot_side_exit_threshold
                && compiled
                    .side_trace_attempted
                    .get(exit_index)
                    .copied()
                    .is_some_and(|attempted| !attempted);
            let cooldown = compiled.short_exit_streak >= cooldown_threshold
                && !side_trace_candidate;
            if cooldown {
                compiled.short_exit_streak = 0;
            }

            let attempt_side_trace = side_trace_candidate;
            if attempt_side_trace {
                if let Some(attempted) = compiled.side_trace_attempted.get_mut(exit_index) {
                    *attempted = true;
                }
            }

            (plan_id, target, watchdog_anchor, cooldown, attempt_side_trace)
        };

        self.stats.native_iterations = self
            .stats
            .native_iterations
            .saturating_add(activation.native_iterations as u64);
        // Every completed native loop iteration is a visit of the loop header.
        self.note_native_visits(trace_id, activation.native_iterations as u64);
        if budget_tracking
            && activation.native_iterations < MIN_PROFITABLE_NATIVE_ITERATIONS
            && watchdog_anchor.is_none()
        {
            self.stats.short_native_exits = self.stats.short_native_exits.saturating_add(1);
        }

        // Borrow the plan in place. No Vec clone, no heap allocation, no temporary
        // ownership transfer on the side-exit path.
        {
            let compiled = self
                .compiled(trace_id)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: trace_id,
                    exit: activation.exit_id,
                })?;
            let plan = compiled
                .exits
                .get(exit_index)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: trace_id,
                    exit: activation.exit_id,
                })?;

            for write in &plan.writes {
                let ExitWriteSource::Constant(constant) = write.source else {
                    // Dynamic values were committed directly by the native cold
                    // exit block. Avoid a second copy through Rust.
                    continue;
                };
                let value = runtime
                    .trace_materialize_constant(constant)
                    .map_err(runtime_error)?;
                runtime
                    .trace_write_slot(write.slot, value)
                    .map_err(runtime_error)?;
            }

            // Sunk allocations last: every other frame write is in place, so
            // the frame is an exact root set while the objects are allocated.
            let virtuals = compiled
                .trace
                .exits
                .get(exit_index)
                .map_or(&[][..], |exit| exit.virtuals.as_slice());
            if !virtuals.is_empty() {
                if activation.exit_virtual_words.is_null() {
                    return Err(TracingJitError::InvalidSideExit { trace: trace_id, exit: activation.exit_id });
                }
                // SAFETY: the manager owns this buffer for the whole native call
                // and generated code only wrote it.
                let words = unsafe {
                    std::slice::from_raw_parts(activation.exit_virtual_words, TRACE_EXIT_VIRTUAL_WORDS)
                };
                let mut objects = Vec::with_capacity(virtuals.len());
                for (object, base) in virtuals.iter().zip(virtual_word_bases(virtuals)) {
                    let mut fields = smallvec::SmallVec::new();
                    let mut read = |index: usize, value: SnapshotValue| -> Result<TraceMaterializedField, TracingJitError> {
                        Ok(match value {
                            SnapshotValue::Value(_) => TraceMaterializedField::Word(RegisterWord(words[base + 1 + index])),
                            SnapshotValue::Constant(constant) => TraceMaterializedField::Word(
                                runtime.trace_materialize_constant(constant).map_err(runtime_error)?,
                            ),
                            SnapshotValue::Virtual(other) => TraceMaterializedField::Object(other),
                        })
                    };
                    for (index, field) in object.fields.iter().enumerate() {
                        fields.push(read(index, *field)?);
                    }
                    // A carried object still in its first iteration is the
                    // real object the loop was entered with.
                    let mut existing = None;
                    if let Some((flag, initial)) = object.initial {
                        let slots = object.kind.slots();
                        if let (TraceMaterializedField::Word(flag), TraceMaterializedField::Word(initial)) =
                            (read(slots, flag)?, read(slots + 1, initial)?)
                        {
                            if flag == bool_word(true) {
                                existing = Some(initial);
                            }
                        }
                    }
                    objects.push(TraceMaterializedObject { kind: object.kind, id: words[base], fields, existing });
                }
                let materialized = runtime.trace_materialize_objects(&objects).map_err(runtime_error)?;
                for write in &plan.writes {
                    if let ExitWriteSource::Virtual(index) = write.source {
                        let word = *materialized.get(index as usize).ok_or_else(|| TracingJitError::InvalidSideExit {
                            trace: trace_id,
                            exit: activation.exit_id,
                        })?;
                        runtime.trace_write_slot(write.slot, word).map_err(runtime_error)?;
                    }
                }
                self.stats.materialized_objects = self.stats.materialized_objects.saturating_add(objects.len() as u64);
            }
        }

        if watchdog_anchor.is_some() {
            self.stats.native_budget_exits = self.stats.native_budget_exits.saturating_add(1);
        }
        if cooldown {
            self.stats.trace_cooldowns = self.stats.trace_cooldowns.saturating_add(1);
        }

        match target {
            ExitTarget::Interpreter(location) => {
                runtime.trace_set_location(location).map_err(runtime_error)?;

                if cooldown {
                    return Ok(SideExitDispatch::Action(JitAction::CoolingDown { trace: trace_id }));
                }

                // If this hot exit lands on a loop that already owns native code,
                // stitch it immediately. This removes the manager/baseline round
                // trip for common trace-tree edges.
                let hits = self.exit_hits(trace_id, plan_id).unwrap_or(0);
                if !is_entry && hits >= hot_side_exit_threshold {
                    let child = self
                        .loops
                        .get(&LoopKey { location })
                        .and_then(|state| state.trace)
                        .filter(|child| *child != trace_id);
                    if let Some(child) = child {
                        self.stitch(trace_id, plan_id, child)?;
                        self.stats.stitched_exits = self.stats.stitched_exits.saturating_add(1);
                        return Ok(SideExitDispatch::Link(child));
                    }
                }

                // A hot trace-tree exit gets one attempt to record the alternate
                // path until it rejoins the root header. Bounded recursive side
                // traces cover common branch shapes without requiring a region CFG.
                if attempt_side_trace {
                    if self
                        .try_record_side_trace(
                            runtime,
                            trace_id,
                            plan_id,
                            location,
                            root_anchor,
                            root_trace,
                        )?
                        .is_some()
                    {
                        // Recording executed the side path once and stopped at the
                        // root header, so continue with the parent root now rather
                        // than executing the newly compiled side twice.
                        if runtime.trace_current_location() == root_anchor {
                            return Ok(SideExitDispatch::Link(root_trace));
                        }
                    }
                }

                Ok(SideExitDispatch::Action(JitAction::SideExit {
                    trace: trace_id,
                    exit: plan_id,
                    target: runtime.trace_current_location(),
                }))
            }

            ExitTarget::Trace(child) => {
                self.stats.stitched_exits = self.stats.stitched_exits.saturating_add(1);
                Ok(SideExitDispatch::Link(child))
            }

            ExitTarget::Return => Err(TracingJitError::CraneliftLowering {
                trace: trace_id,
                message: "side-exit Return target is not enabled".to_owned(),
            }),
        }
    }

    /// Link a side exit to an already compiled child trace.
    ///
    /// Native-linkable exits update a stable per-trace child table consumed by the
    /// generated Cranelift dispatcher. Runtime-owned constants keep the manager
    /// fallback because they cannot be reconstructed without VM access.
    pub fn stitch(
        &mut self,
        parent: TraceId,
        exit: SideExitId,
        child: TraceId,
    ) -> Result<(), TracingJitError> {
        if self.compiled(child).is_none() {
            return Err(TracingJitError::CraneliftLowering {
                trace: parent,
                message: format!("cannot stitch to unknown child {child:?}"),
            });
        }

        let parent_trace = self
            .compiled_mut(parent)
            .ok_or_else(|| TracingJitError::CraneliftLowering {
                trace: parent,
                message: "unknown parent trace".to_owned(),
            })?;

        if parent_trace.trace.native_budget_exit == Some(exit) {
            return Err(TracingJitError::CraneliftLowering {
                trace: parent,
                message: "native watchdog exits cannot be stitched to child traces".to_owned(),
            });
        }

        let exit_index = exit.0 as usize;
        let native_linkable = {
            let plan = parent_trace
                .exits
                .get_mut(exit_index)
                .ok_or_else(|| TracingJitError::InvalidSideExit {
                    trace: parent,
                    exit: exit.0,
                })?;
            plan.target = ExitTarget::Trace(child);
            plan.native_linkable
        };
        if native_linkable {
            if let Some(slot) = parent_trace.native_links.get_mut(exit_index) {
                *slot = child.0;
            }
        }

        if let Some(side_exit) = parent_trace.trace.exits.get_mut(exit_index) {
            side_exit.target = ExitTarget::Trace(child);
            side_exit.linked_trace = Some(child);
        }

        // A compiled region containing `parent` now reaches `child` only through
        // the dispatcher; regrow it once `child` proves hot.
        if native_linkable && self.options.llvm_trace_regions {
            for (head, members) in &self.llvm_regions {
                if members.contains(&parent)
                    && !members.contains(&child)
                    && !self.llvm_region_watch.contains(&(child, *head))
                {
                    self.llvm_region_watch.push((child, *head));
                }
            }
        }

        // The tree grew: compile it as one Cranelift region.
        if native_linkable {
            if let Some(head) = self.compiled(parent).map(|compiled| compiled.root_trace) {
                self.request_cranelift_region(head);
            }
        }

        Ok(())
    }

    pub fn exit_hits(&self, trace: TraceId, exit: SideExitId) -> Option<u32> {
        self.compiled(trace)?
            .exit_hits
            .get(exit.0 as usize)
            .copied()
    }

    pub fn should_record_side_trace(
        &self,
        trace: TraceId,
        exit: SideExitId,
    ) -> bool {
        if self
            .compiled(trace)
            .is_some_and(|compiled| compiled.trace.native_budget_exit == Some(exit))
        {
            return false;
        }
        self.exit_hits(trace, exit)
            .is_some_and(|hits| hits >= self.options.hot_side_exit_threshold)
    }

    pub fn is_blacklisted(&self, location: TraceLocation) -> bool {
        self.loops
            .get(&LoopKey { location })
            .is_some_and(|state| state.blacklisted)
    }
}

// =============================================================================
// Tests that do not require executing generated native code
// =============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_decodes_arguments_and_stops_recording_before_runtime_effects() {
        struct NoRuntime;
        impl TraceRuntime for NoRuntime {
            type RuntimeError = std::io::Error;
            fn trace_program(&self) -> &BytecodeProgram { panic!("unexpected runtime access") }
            fn trace_current_location(&self) -> TraceLocation { panic!("unexpected runtime access") }
            fn trace_read_slot(&self, _: FrameSlot) -> Result<RegisterWord, Self::RuntimeError> { panic!("unexpected runtime access") }
            fn trace_write_slot(&mut self, _: FrameSlot, _: RegisterWord) -> Result<(), Self::RuntimeError> { panic!("unexpected runtime access") }
            fn trace_set_location(&mut self, _: TraceLocation) -> Result<(), Self::RuntimeError> { panic!("unexpected runtime access") }
            fn trace_execute_unfused_step(&mut self) -> Result<TraceStep, Self::RuntimeError> { panic!("unexpected execution") }
            fn trace_execute_call_to_return(&mut self) -> Result<TraceStep, Self::RuntimeError> { panic!("unexpected execution") }
            fn trace_activation_inputs(&mut self) -> Result<TraceActivationInputs, Self::RuntimeError> { panic!("unexpected runtime access") }
            fn trace_unsupported_constant_error(&self, _: TraceConstant) -> Self::RuntimeError { panic!("unexpected runtime access") }
        }

        // Exercise both inline and spilled argument storage in the decoder.
        for count in [0, 4, 16] {
            let args: Vec<_> = (0..count).map(Reg).collect();
            let mut assembler = crate::napalm_bytecode::Assembler::new();
            let pc = assembler.emit_launch(Reg(17), Reg(16), &args).unwrap();
            let mut program = BytecodeProgram::new();
            program.push_function(BytecodeFunction {
                id: FuncId(0), module: crate::napalm_ir::ModuleId(0),
                kind: crate::napalm_ir::FunctionKind::ModuleBody,
                is_async: false, is_concurrent: false, memoization: crate::napalm_ir::MemoizationKind::None, field_owner: None,
                name: StringId(0), arity: 0, capture_count: 0,
                result_type: Type::Top,
                frame: crate::napalm_bytecode::FrameLayout {
                    general_register_count: 18, parameters: vec![], captures: vec![],
                    return_kind: RegisterKind::Value,
                },
                chunk: assembler.finish().unwrap(),
            }).unwrap();
            let location = TraceLocation::new(FuncId(0), pc);
            let op = decode_at(&program, location).unwrap();
            assert_eq!(op.args.as_slice(), args.as_slice());
            let options = TracingJitOptions::default();
            let recorder = TraceRecorder::new(&options, TraceId(0), location);
            let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
                TraceId(0), TraceAnchor { kind: TraceKind::Loop, location },
            );
            let result = recorder.translate_native(&NoRuntime, &program,
                &program.functions[0], &op, &mut builder);
            assert!(matches!(result, Err(RecordingAbort::UnsupportedOpcode(Opcode::Launch))));
            assert!(builder.trace().nodes.is_empty());
        }
    }

    fn run_scalar_trace(trace: &Trace, registers: &mut [RegisterWord], epoch: u64, budget: u32) -> u32 {
        unsafe extern "C" fn unexpected_runtime(_: *mut TraceActivation, _: u32, _: u32, _: u32) -> u32 { panic!("unexpected runtime") }
        let mut jit = TracingJit::new(TracingJitOptions { native_loop_iteration_budget: budget, ..Default::default() });
        let compiled = jit.compile_trace(trace).unwrap();
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: registers.as_mut_ptr(), arguments: std::ptr::null_mut(), returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(), runtime: std::ptr::null_mut(), execute: unexpected_runtime,
            heap_chunks: std::ptr::null(), heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();
        activation.method_epoch = epoch;
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        activation.exit_id
    }

    #[test]
    fn boolean_switch_guards_preserve_float_comparisons_and_exit_polarity() {
        for op in [CmpKind::Eq, CmpKind::Ne, CmpKind::Lt, CmpKind::Le, CmpKind::Gt, CmpKind::Ge] {
            for observed in [0, 1] {
                let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor {
                    kind: TraceKind::Side,
                    location: TraceLocation::new(FuncId(0), BytecodePc(0)),
                });
                let lhs = b.read_slot(FrameSlot::General(Reg(0)), TraceType::F64, TraceRep::F64);
                let rhs = b.constant(TraceConstant::F64Bits(0.0f64.to_bits()));
                let condition = b.emit1(TraceInst::F64Compare { op, lhs, rhs }, TraceType::Bool, TraceRep::Bool);
                let failure = b.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
                b.emit0(TraceInst::GuardSwitch { tag: condition, observed: TraceSwitchGuard::Case(observed), exit: failure });
                let result = b.constant(TraceConstant::Int32(7));
                b.write_slot(FrameSlot::General(Reg(1)), result);
                let success = b.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
                b.set_terminator(TraceTerminator::Exit(success));
                let trace = b.finish().unwrap();
                for input in [f64::NAN, f64::NEG_INFINITY, -1.0, -0.0, 0.0, 1.0, f64::INFINITY] {
                    let condition = match op {
                        CmpKind::Eq => input == 0.0, CmpKind::Ne => input != 0.0,
                        CmpKind::Lt => input < 0.0, CmpKind::Le => input <= 0.0,
                        CmpKind::Gt => input > 0.0, CmpKind::Ge => input >= 0.0,
                    };
                    let passes = i64::from(condition) == observed;
                    let mut registers = [RegisterWord(input.to_bits()), RegisterWord(99)];
                    let exit = run_scalar_trace(&trace, &mut registers, 0, 0);
                    assert_eq!(exit, if passes { success.0 } else { failure.0 }, "{op:?} {input} case={observed}");
                    assert_eq!(registers[1].0, if passes { 7 } else { 99 });
                }
            }
        }
    }

    /// `for (i = ...; i < 10; i++) out = list[i]`: a Num induction variable used
    /// both as f64 (compare/add) and as an i32 index. Promoting the phi to raw
    /// F64 (GuardInt32 -> F64ToInt32) must not change any architectural result,
    /// including -0, fractional, NaN, out-of-range and non-number entries.
    #[test]
    fn f64_induction_with_integer_index_use_promotes_and_matches_native() {
        let up = InductionShape::up();
        // Constant bound: `i < 10`.
        check_induction_promotion(up, true, &[0]);
        // Int32 register bound (`i < list.length` shape), including the i32::MAX
        // edge that proves the integer increment never overflows.
        check_induction_promotion(InductionShape { bound: None, ..up }, true, &[0, 10, i32::MAX, i32::MIN, -5]);
        // `1 + i` and `10 > i` are the same induction.
        check_induction_promotion(InductionShape { step_left: true, ..up }, true, &[0]);
        check_induction_promotion(InductionShape { cmp: CmpKind::Gt, iv_left: false, ..up }, true, &[0]);
        // Case(0): the loop continues while `i >= 10` is false.
        check_induction_promotion(InductionShape { cmp: CmpKind::Ge, case: 0, ..up }, true, &[0]);
    }

    /// Decreasing loops, `<=`/`>=` and steps != 1: promoted exactly when the
    /// dominating guard proves the step stays inside i32 (directly, or through
    /// an entry check on a variable bound), and never otherwise.
    #[test]
    fn integer_induction_generalizations_match_native_and_respect_overflow_proofs() {
        let down = InductionShape { cmp: CmpKind::Gt, bound: Some(0.0), op: F64BinOp::Sub, ..InductionShape::up() };
        let registers: &[i32] = &[0, 10, -5, i32::MAX, i32::MAX - 1, i32::MIN, i32::MIN + 1];
        // `for (i = n; i > 0; i--)`, also against a register bound (i > MIN).
        check_induction_promotion(down, true, &[0]);
        check_induction_promotion(InductionShape { bound: None, ..down }, true, registers);
        // `for (i = n - 1; i >= 0; i--)`, and `0 <= i` / `i + -1` spellings.
        let ge = InductionShape { cmp: CmpKind::Ge, ..down };
        check_induction_promotion(ge, true, &[0]);
        check_induction_promotion(InductionShape { cmp: CmpKind::Le, iv_left: false, ..ge }, true, &[0]);
        check_induction_promotion(InductionShape { op: F64BinOp::Add, step: -1.0, ..ge }, true, &[0]);
        // `i >= n` with a register n: an entry check `n >= MIN + 1` keeps `i - 1`
        // from wrapping (entering with n == MIN simply exits at the header).
        check_induction_promotion(InductionShape { bound: None, ..ge }, true, registers);
        // `i >= MIN` with a constant bound overflows; `i >= MIN + 1` doesn't.
        check_induction_promotion(InductionShape { bound: Some(i32::MIN as f64), ..ge }, false, &[0]);
        check_induction_promotion(InductionShape { bound: Some(i32::MIN as f64 + 1.0), ..ge }, true, &[0]);

        let le = InductionShape { cmp: CmpKind::Le, bound: Some(100.0), ..InductionShape::up() };
        // `i <= 100`, up to the last bound that still leaves room for `+1`.
        check_induction_promotion(le, true, &[0]);
        check_induction_promotion(InductionShape { bound: Some(i32::MAX as f64 - 1.0), ..le }, true, &[0]);
        check_induction_promotion(InductionShape { bound: Some(i32::MAX as f64), ..le }, false, &[0]);
        check_induction_promotion(InductionShape { bound: None, ..le }, true, registers);

        // Steps != 1.
        let lt = InductionShape { cmp: CmpKind::Lt, ..le };
        check_induction_promotion(InductionShape { step: 2.0, bound: Some(10.0), ..lt }, true, &[0]);
        // `i < MAX - 3` -> i <= MAX - 4 -> i + 4 <= MAX; one more and it wraps.
        check_induction_promotion(InductionShape { step: 4.0, bound: Some(i32::MAX as f64 - 3.0), ..lt }, true, &[0]);
        check_induction_promotion(InductionShape { step: 4.0, bound: Some(i32::MAX as f64 - 2.0), ..lt }, false, &[0]);
        check_induction_promotion(InductionShape { step: 3.0, op: F64BinOp::Sub, cmp: CmpKind::Ge, bound: Some(0.0), ..lt }, true, &[0]);
        // A register bound proves `i < n; i += 2` through the entry check `n <= MAX - 1`.
        check_induction_promotion(InductionShape { step: 2.0, bound: None, ..lt }, true, registers);
        // Non-integral steps are never integer inductions.
        check_induction_promotion(InductionShape { step: 0.5, bound: Some(10.0), ..lt }, false, &[0]);

        // Plain numeric uses of `i` read a materialized `Int32ToF64(i)`.
        check_induction_promotion(InductionShape { float_use: true, bound: Some(10.0), ..lt }, true, &[0]);
        check_induction_promotion(InductionShape { float_use: true, bound: None, ..lt }, true, registers);
        check_induction_promotion(InductionShape { float_use: true, ..down }, true, &[0]);
        check_induction_promotion(InductionShape { float_use: true, bound: None, ..ge }, true, registers);
    }

    /// `const n = s.length; for (j = 1; j <= n; j++) ... a[j - 1]`: a Num entry
    /// bound becomes an Int32 entry guard, and `F64ToInt32(j - 1)` becomes
    /// checked integer arithmetic with the same exit.
    #[test]
    fn integer_induction_handles_num_entry_bounds_and_derived_indices() {
        let le = InductionShape { cmp: CmpKind::Le, bound: None, tagged_bound: true, ..InductionShape::up() };
        let registers: &[i32] = &[0, 10, -5, i32::MAX, i32::MAX - 1, i32::MIN];
        check_induction_promotion(le, true, registers);
        check_induction_promotion(InductionShape { derived: true, ..le }, true, registers);
        check_induction_promotion(InductionShape { derived: true, float_use: true, ..le }, true, registers);
        check_induction_promotion(InductionShape { derived: true, bound: Some(10.0), tagged_bound: false, ..le }, true, &[0]);
        let down = InductionShape { cmp: CmpKind::Ge, op: F64BinOp::Sub, ..le };
        check_induction_promotion(InductionShape { derived: true, ..down }, true, registers);
    }

    #[derive(Clone, Copy, Debug)]
    struct InductionShape {
        cmp: CmpKind,
        /// `i cmp bound` (true) or `bound cmp i` (false).
        iv_left: bool,
        /// GuardSwitch case the loop continues on.
        case: i64,
        /// Constant F64 bound, or `None` for a register bound (Reg(2)).
        bound: Option<f64>,
        /// The register bound is a tagged Num (`GuardF64`), not a raw Int32.
        tagged_bound: bool,
        op: F64BinOp,
        step: f64,
        /// `step op i` instead of `i op step`.
        step_left: bool,
        /// Also uses `i` as a plain number (`Reg(3) = i * 3.5`).
        float_use: bool,
        /// Also uses `i - 1` as an integer (`Reg(4) = int(i - 1)`).
        derived: bool,
    }

    impl InductionShape {
        fn up() -> Self {
            Self {
                cmp: CmpKind::Lt, iv_left: true, case: 1, bound: Some(10.0), tagged_bound: false,
                op: F64BinOp::Add, step: 1.0, step_left: false, float_use: false, derived: false,
            }
        }
    }

    fn check_induction_promotion(shape: InductionShape, expect_integer: bool, bounds: &[i32]) {
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor {
            kind: TraceKind::Loop,
            location: TraceLocation::new(FuncId(0), BytecodePc(0)),
        });
        let slot = FrameSlot::General(Reg(0));
        let start = b.read_slot(slot, TraceType::Any, TraceRep::Tagged);
        let phi = b.add_loop_phi(slot, start, TraceType::Any, TraceRep::Tagged);
        let limit = match shape.bound {
            None if shape.tagged_bound => {
                let tagged = b.read_slot(FrameSlot::General(Reg(2)), TraceType::Any, TraceRep::Tagged);
                let bound_exit = b.add_side_exit(ExitReason::GuardNumber, BytecodePc(0));
                b.emit1(TraceInst::GuardF64 { value: tagged, exit: bound_exit }, TraceType::F64, TraceRep::F64)
            }
            None => {
                let length = b.read_slot(FrameSlot::General(Reg(2)), TraceType::Int32, TraceRep::Int32);
                b.emit1(TraceInst::Int32ToF64 { value: length }, TraceType::F64, TraceRep::F64)
            }
            Some(bound) => b.constant(TraceConstant::F64Bits(bound.to_bits())),
        };
        let number = b.add_side_exit(ExitReason::GuardNumber, BytecodePc(0));
        let i = b.emit1(TraceInst::GuardF64 { value: phi, exit: number }, TraceType::F64, TraceRep::F64);
        let (lhs, rhs) = if shape.iv_left { (i, limit) } else { (limit, i) };
        let more = b.emit1(TraceInst::F64Compare { op: shape.cmp, lhs, rhs }, TraceType::Bool, TraceRep::Bool);
        let done = b.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        b.emit0(TraceInst::GuardSwitch { tag: more, observed: TraceSwitchGuard::Case(shape.case), exit: done });
        let integer = b.add_side_exit(ExitReason::GuardInteger, BytecodePc(0));
        let index = b.emit1(TraceInst::GuardInt32 { value: phi, exit: integer }, TraceType::Int32, TraceRep::Int32);
        b.write_slot(FrameSlot::General(Reg(1)), index);
        if shape.float_use {
            let scale = b.constant(TraceConstant::F64Bits(3.5f64.to_bits()));
            let scaled = b.emit1(TraceInst::F64Binary { op: F64BinOp::Mul, lhs: i, rhs: scale }, TraceType::F64, TraceRep::F64);
            let boxed = b.emit1(TraceInst::BoxF64 { value: scaled }, TraceType::Num, TraceRep::Tagged);
            b.write_slot(FrameSlot::General(Reg(3)), boxed);
        }
        if shape.derived {
            let one = b.constant(TraceConstant::F64Bits(1.0f64.to_bits()));
            let behind = b.emit1(TraceInst::F64Binary { op: F64BinOp::Sub, lhs: i, rhs: one }, TraceType::F64, TraceRep::F64);
            let boxed = b.emit1(TraceInst::BoxF64 { value: behind }, TraceType::Num, TraceRep::Tagged);
            let derived_exit = b.add_side_exit(ExitReason::GuardInteger, BytecodePc(0));
            let behind = b.emit1(TraceInst::GuardInt32 { value: boxed, exit: derived_exit }, TraceType::Int32, TraceRep::Int32);
            b.write_slot(FrameSlot::General(Reg(4)), behind);
        }
        let step = b.constant(TraceConstant::F64Bits(shape.step.to_bits()));
        let (lhs, rhs) = if shape.step_left { (step, i) } else { (i, step) };
        let next = b.emit1(TraceInst::F64Binary { op: shape.op, lhs, rhs }, TraceType::F64, TraceRep::F64);
        let boxed = b.emit1(TraceInst::BoxF64 { value: next }, TraceType::Num, TraceRep::Tagged);
        b.write_slot(slot, boxed);
        b.set_loop_backedge(phi, boxed).unwrap();
        b.add_native_budget_exit(BytecodePc(0));
        b.set_terminator(TraceTerminator::LoopBack);
        let original = b.finish().unwrap();
        let mut optimized = original.clone();
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut optimized).unwrap();
        // Tagged -> F64 (with the index use) -> Int32 induction variable.
        assert_eq!(optimized.stats.promoted_f64_loop_phis, 1, "{:?}", optimized.stats);
        assert_eq!(optimized.stats.promoted_i32_loop_phis, expect_integer as usize, "{shape:?} {:?}", optimized.stats);
        assert_eq!(optimized.loop_phis.iter().any(|phi| phi.rep == TraceRep::Int32), expect_integer);
        // The step's proof (RangeAnalysis may add proofs for derived arithmetic).
        assert_eq!(!optimized.no_signed_wrap.is_empty(), expect_integer, "{shape:?}");
        if expect_integer {
            assert!(!optimized.nodes.iter().any(|node| matches!(
                node.kind,
                TraceInst::F64ToInt32 { .. } | TraceInst::F64Compare { .. } | TraceInst::GuardInt32 { .. }
            )), "{shape:?} {:?}", optimized.nodes);
            let materialized = optimized.nodes.iter().filter(|node| matches!(node.kind, TraceInst::Int32ToF64 { .. })).count();
            assert_eq!(materialized > 0, shape.float_use, "{shape:?} {:?}", optimized.nodes);
            // The derived index is integer arithmetic: checked, or unchecked once
            // RangeAnalysis proves it cannot overflow. Only the step otherwise.
            let integer_ops = optimized.nodes.iter()
                .filter(|node| matches!(node.kind, TraceInst::IntBinaryChecked { .. } | TraceInst::IntBinary { .. }))
                .count();
            // (`i - 1` beside a `-1` step is the same value and merges with it.)
            assert!((1..=1 + shape.derived as usize).contains(&integer_ops), "{shape:?} {:?}", optimized.nodes);
        }

        let word = |value: f64| RegisterWord(value.to_bits());
        let inputs = [
            word(0.0), word(1.0), word(3.0), word(9.0), word(10.0), word(-1.0), word(-0.0), word(2.5),
            RegisterWord(CANONICAL_NAN), word(-3e9), word(3e9), word(i32::MIN as f64), word(i32::MIN as f64 + 1.0),
            word(i32::MIN as f64 + 3.0), word(i32::MAX as f64 - 3.0), word(i32::MAX as f64 - 2.0),
            word(i32::MAX as f64), word(i32::MAX as f64 + 1.0), word(i32::MIN as f64 - 1.0),
            RegisterWord(TAG_NULL), RegisterWord(TAG_TRUE),
        ];
        // Tagged bounds also see non-integral, -0, out-of-range and NaN words.
        let mut bound_words: Vec<RegisterWord> = bounds.iter().map(|&bound| if shape.tagged_bound {
            word(bound as f64)
        } else {
            RegisterWord(bound as u32 as u64)
        }).collect();
        if shape.tagged_bound {
            bound_words.extend([word(2.5), word(-0.0), word(3e9), RegisterWord(CANONICAL_NAN), RegisterWord(TAG_NULL)]);
        }
        let is_entry_exit = |exit: u32| optimized.exits.get(exit as usize).is_some_and(|exit| {
            matches!(exit.target, ExitTarget::Interpreter(location) if location == optimized.anchor.location)
                && exit.frames.iter().all(|frame| frame.writes.is_empty())
        });
        for &bound in &bound_words {
            for input in inputs {
                for budget in [1, 3, 64] {
                    // Exit ids differ (promotion adds entry exits resuming at the
                    // same header PC); architectural register state must not,
                    // except that the optimized trace may decline to enter at all
                    // (state untouched: the interpreter resumes at the header).
                    let initial = [input, RegisterWord(77), bound, RegisterWord(55), RegisterWord(66)];
                    let mut baseline = initial;
                    let mut actual = initial;
                    run_scalar_trace(&original, &mut baseline, 0, budget);
                    let exit = run_scalar_trace(&optimized, &mut actual, 0, budget);
                    if actual == initial && is_entry_exit(exit) {
                        continue;
                    }
                    assert_eq!(actual, baseline, "{shape:?} input={:#x} bound={:#x} budget={budget}", input.0, bound.0);
                }
            }
        }
    }

    #[test]
    fn optimized_affine_loop_matches_native_wraparound_and_budget_snapshots() {
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor { kind: TraceKind::Loop, location: TraceLocation::new(FuncId(0), BytecodePc(0)) });
        let slot = FrameSlot::General(Reg(0));
        let start = b.read_slot(slot, TraceType::Int32, TraceRep::Int32);
        let phi = b.add_loop_phi(slot, start, TraceType::Int32, TraceRep::Int32);
        let three = b.constant(TraceConstant::Int32(3));
        let seven = b.constant(TraceConstant::Int32(7));
        let product = b.emit1(TraceInst::IntBinary { op: IntBinOp::Mul, lhs: phi, rhs: seven }, TraceType::Int32, TraceRep::Int32);
        let next = b.emit1(TraceInst::IntBinary { op: IntBinOp::Add, lhs: phi, rhs: three }, TraceType::Int32, TraceRep::Int32);
        b.write_slot(slot, next);
        b.write_slot(FrameSlot::General(Reg(1)), product);
        b.set_loop_backedge(phi, next).unwrap();
        b.add_native_budget_exit(BytecodePc(0));
        b.set_terminator(TraceTerminator::LoopBack);
        let original = b.finish().unwrap();
        let mut optimized = original.clone();
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut optimized).unwrap();
        assert_eq!(optimized.stats.strength_reduced, 1);
        for input in [0, -1, i32::MIN, i32::MAX - 2] {
            for budget in [1, 3, 17] {
                let mut baseline = [RegisterWord(input as u32 as u64), RegisterWord(0)];
                let mut actual = baseline;
                for _ in 0..3 {
                    run_scalar_trace(&original, &mut baseline, 0, budget);
                    run_scalar_trace(&optimized, &mut actual, 0, budget);
                    assert_eq!(actual, baseline, "input={input} budget={budget}");
                }
            }
        }
    }

    #[test]
    fn method_epoch_guard_deopts_before_inlined_effects() {
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor { kind: TraceKind::Side, location: TraceLocation::new(FuncId(0), BytecodePc(0)) });
        let failure = b.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        b.emit0(TraceInst::GuardMethodEpoch { expected: 42, exit: failure });
        let result = b.constant(TraceConstant::Int32(7));
        b.write_slot(FrameSlot::General(Reg(0)), result);
        let success = b.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        b.set_terminator(TraceTerminator::Exit(success));
        let trace = b.finish().unwrap();
        for epoch in [41, 42, 43] {
            let mut registers = [RegisterWord(99)];
            let exit = run_scalar_trace(&trace, &mut registers, epoch, 0);
            assert_eq!(exit, if epoch == 42 { success.0 } else { failure.0 });
            assert_eq!(registers[0].0, if epoch == 42 { 7 } else { 99 });
        }
    }

    #[test]
    fn loop_memory_pre_matches_native_first_iteration_and_reentry() {
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor { kind: TraceKind::Loop, location: TraceLocation::new(FuncId(0), BytecodePc(0)) });
        let object = b.read_slot(FrameSlot::General(Reg(0)), TraceType::Any, TraceRep::Tagged);
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        let value = b.emit1(TraceInst::HeapLoadCell { cell: object, exit }, TraceType::Any, TraceRep::Tagged);
        let seven = b.constant(TraceConstant::NumBits(7.0f64.to_bits()));
        b.emit0(TraceInst::HeapStoreCell { cell: object, value: seven, exit });
        b.write_slot(FrameSlot::General(Reg(1)), value);
        b.add_native_budget_exit(BytecodePc(0));
        b.set_terminator(TraceTerminator::LoopBack);
        let original = b.finish().unwrap();
        let mut optimized = original.clone();
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut optimized).unwrap();
        assert_eq!(optimized.stats.loop_loads_reused, 1);
        unsafe extern "C" fn unexpected_runtime(_: *mut TraceActivation, _: u32, _: u32, _: u32) -> u32 { TRACE_RESULT_RUNTIME }
        for budget in [1, 2, 5] {
            for trace in [&original, &optimized] {
                let mut jit = TracingJit::new(TracingJitOptions { native_loop_iteration_budget: budget, ..Default::default() });
                let compiled = jit.compile_trace(trace).unwrap();
                let mut cell = RegisterWord(0);
                let mut chunk: Vec<_> = (0..TRACE_HEAP_CHUNK_SIZE).map(|_| TraceHeapEntry::new(0)).collect();
                chunk[0].address.store(1, Ordering::Relaxed);
                chunk[0].kind.store(TraceHeapKind::Cell as u32, Ordering::Relaxed);
                chunk[0].data.store(&mut cell as *mut RegisterWord as usize, Ordering::Relaxed);
                let chunks = [chunk.as_mut_ptr()];
                let mut registers = [RegisterWord(TAG_HEAP), RegisterWord(0)];
                let mut activation = TraceActivation::new(TraceActivationInputs {
                    general: registers.as_mut_ptr(), arguments: std::ptr::null_mut(), returns: std::ptr::null_mut(),
                    special: std::ptr::null_mut(), runtime: std::ptr::null_mut(), execute: unexpected_runtime,
                    heap_chunks: chunks.as_ptr(), heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
                });
                activation.current_links = compiled.native_links.as_ptr();
                for initial in [42.0f64, -10.0] {
                    cell.0 = initial.to_bits();
                    activation.reset_result();
                    assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
                    assert_eq!(f64::from_bits(cell.0), 7.0);
                    assert_eq!(f64::from_bits(registers[1].0), if budget == 1 { initial } else { 7.0 });
                }
            }
        }
    }

    #[test]
    fn range_optimization_preserves_native_failure_snapshots() {
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(TraceId(0), TraceAnchor { kind: TraceKind::Side, location: TraceLocation::new(FuncId(0), BytecodePc(0)) });
        let input = b.read_slot(FrameSlot::General(Reg(0)), TraceType::Int32, TraceRep::Int32);
        let mask = b.constant(TraceConstant::Int32(15));
        let length = b.constant(TraceConstant::Int32(16));
        let masked = b.emit1(TraceInst::IntBinary { op: IntBinOp::BitAnd, lhs: input, rhs: mask }, TraceType::Int32, TraceRep::Int32);
        b.write_slot(FrameSlot::General(Reg(1)), masked);
        let failure = b.add_side_exit(ExitReason::GuardBounds, BytecodePc(1));
        b.emit0(TraceInst::GuardBounds { index: masked, length, exit: failure });
        b.emit0(TraceInst::GuardBounds { index: input, length, exit: failure });
        let sum = b.emit1(TraceInst::IntBinaryChecked { op: IntBinOp::Add, lhs: input, rhs: length, exit: failure }, TraceType::Int32, TraceRep::Int32);
        b.write_slot(FrameSlot::General(Reg(2)), sum);
        let success = b.add_side_exit(ExitReason::GuardValue, BytecodePc(2));
        b.set_terminator(TraceTerminator::Exit(success));
        let original = b.finish().unwrap();
        let mut optimized = original.clone();
        crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut optimized).unwrap();
        assert_eq!(optimized.stats.eliminated_bounds_checks, 1);
        assert_eq!(optimized.stats.eliminated_overflow_checks, 1);
        for input in [i32::MIN, -1, 0, 15, 16, i32::MAX] {
            let mut baseline = [RegisterWord(input as u32 as u64), RegisterWord(0), RegisterWord(99)];
            let mut actual = baseline;
            assert_eq!(run_scalar_trace(&original, &mut baseline, 0, 0), run_scalar_trace(&optimized, &mut actual, 0, 0));
            assert_eq!(actual, baseline);
        }
    }

    #[test]
    fn constant_remainder_matches_ieee_edges_and_multiple_boundaries() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        for divisor in [0.0, -0.0, 0.5, 1.0, -1.0, 2.0, 3.0, 7.0, 97.0, -97.0,
                        i32::MAX as f64, u32::MAX as f64, f64::INFINITY, f64::NAN] {
            let location = TraceLocation::new(FuncId(0), BytecodePc(0));
            let mut b = crate::napalm_trace_ir::TraceBuilder::new(
                TraceId(0), TraceAnchor { kind: TraceKind::Side, location });
            let lhs = b.read_slot(FrameSlot::General(Reg(0)), TraceType::F64, TraceRep::F64);
            let rhs = b.constant(TraceConstant::F64Bits(divisor.to_bits()));
            let result = b.emit1(TraceInst::F64Binary { op: F64BinOp::Rem, lhs, rhs }, TraceType::F64, TraceRep::F64);
            b.write_slot(FrameSlot::General(Reg(1)), result);
            let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
            b.set_terminator(TraceTerminator::Exit(exit));
            let trace = b.finish().unwrap();
            let mut jit = TracingJit::new(TracingJitOptions::default());
            let compiled = jit.compile_trace(&trace).unwrap();
            let mut inputs = vec![
                -0.0, 0.0, 0.5, -0.5, 1.0, -1.0, f64::MIN_POSITIVE, f64::from_bits(1),
                i32::MAX as f64, i32::MAX as f64 + 0.5, u32::MAX as f64,
                f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
            ];
            for quotient in [1.0, 2.0, 7.0, 1000.0, (i32::MAX as f64 / divisor.abs()).floor()] {
                let multiple = quotient * divisor.abs();
                inputs.extend([multiple.next_down(), multiple, multiple.next_up()]);
            }
            let mut random = 0x1234_5678_9abc_def0u64;
            for _ in 0..10000 {
                random ^= random << 13;
                random ^= random >> 7;
                random ^= random << 17;
                inputs.push(f64::from_bits(random));
                inputs.push((random as u32 as f64) / 16.0);
            }
            for input in inputs.into_iter().flat_map(|x| [x, -x]) {
                let expected = input % divisor;
                let mut general = [RegisterWord(input.to_bits()), RegisterWord(0)];
                let mut activation = TraceActivation::new(TraceActivationInputs {
                    general: general.as_mut_ptr(), arguments: std::ptr::null_mut(),
                    returns: std::ptr::null_mut(), special: std::ptr::null_mut(),
                    runtime: std::ptr::null_mut(), execute: unexpected_runtime,
                    heap_chunks: std::ptr::null(), heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
                });
                activation.current_links = compiled.native_links.as_ptr();
                assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
                let actual = f64::from_bits(general[1].0);
                assert!(if expected.is_nan() { actual.is_nan() } else { actual.to_bits() == expected.to_bits() },
                    "{input:?} % {divisor:?}: {actual:?} != {expected:?}");
            }
        }
    }

    /// `x % y` with a runtime divisor: the integer fast path must agree with
    /// fmod bit for bit, and everything outside it must reach fmod.
    #[test]
    fn dynamic_remainder_matches_ieee_edges_and_multiple_boundaries() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut b = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(0), TraceAnchor { kind: TraceKind::Side, location });
        let lhs = b.read_slot(FrameSlot::General(Reg(0)), TraceType::F64, TraceRep::F64);
        let rhs = b.read_slot(FrameSlot::General(Reg(2)), TraceType::F64, TraceRep::F64);
        let result = b.emit1(TraceInst::F64Binary { op: F64BinOp::Rem, lhs, rhs }, TraceType::F64, TraceRep::F64);
        b.write_slot(FrameSlot::General(Reg(1)), result);
        let exit = b.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        b.set_terminator(TraceTerminator::Exit(exit));
        let trace = b.finish().unwrap();
        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();

        let divisors = [0.0, -0.0, 0.5, 1.0, -1.0, 1.5, 2.0, 3.0, 7.0, -7.0, 97.0, 1000003.0,
            i32::MAX as f64, -(i32::MAX as f64), i32::MAX as f64 + 1.0, u32::MAX as f64,
            f64::INFINITY, f64::NEG_INFINITY, f64::NAN, f64::from_bits(1)];
        let mut inputs = vec![
            -0.0, 0.0, 0.5, -0.5, 1.0, -1.0, 6.5, 7.0, f64::MIN_POSITIVE, f64::from_bits(1),
            i32::MAX as f64, i32::MAX as f64 + 0.5, i32::MAX as f64 + 1.0, u32::MAX as f64,
            f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        let mut random = 0x9e37_79b9_7f4a_7c15u64;
        for _ in 0..2000 {
            random ^= random << 13;
            random ^= random >> 7;
            random ^= random << 17;
            inputs.push((random as u32 as f64) / 8.0);
            inputs.push((random >> 40) as f64);
        }
        for divisor in divisors.into_iter().chain(inputs.iter().take(200).map(|x| x.trunc().max(1.0))) {
            for &input in &inputs {
                for input in [input, -input] {
                    let expected = input % divisor;
                    let mut general = [RegisterWord(input.to_bits()), RegisterWord(0), RegisterWord(divisor.to_bits())];
                    let mut activation = TraceActivation::new(TraceActivationInputs {
                        general: general.as_mut_ptr(), arguments: std::ptr::null_mut(),
                        returns: std::ptr::null_mut(), special: std::ptr::null_mut(),
                        runtime: std::ptr::null_mut(), execute: unexpected_runtime,
                        heap_chunks: std::ptr::null(), heap_write_barrier: noop_heap_write_barrier,
                        factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
                        factory_bytes: 0, factory_alignment: 0,
                        factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
                    });
                    activation.current_links = compiled.native_links.as_ptr();
                    assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
                    let actual = f64::from_bits(general[1].0);
                    assert!(if expected.is_nan() { actual.is_nan() } else { actual.to_bits() == expected.to_bits() },
                        "{input:?} % {divisor:?}: {actual:?} != {expected:?}");
                }
            }
        }
    }

    #[test]
    fn native_math_matches_rust_including_ieee_edge_cases() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        let inputs = [
            -0.0, 0.0, -0.5, 0.5, -1.5, 1.5, -2.5, 2.5,
            f64::MIN_POSITIVE, f64::from_bits(1), -f64::from_bits(1),
            f64::MAX, -f64::MAX, f64::INFINITY, f64::NEG_INFINITY, f64::NAN,
        ];
        for math_op in [
            TraceMathOp::Abs, TraceMathOp::Floor, TraceMathOp::Ceil, TraceMathOp::Sqrt,
            TraceMathOp::Round, TraceMathOp::Sin, TraceMathOp::Cos, TraceMathOp::Tan,
            TraceMathOp::Log, TraceMathOp::Exp,
        ] {
            for optimize in [false, true] {
                let location = TraceLocation::new(FuncId(0), BytecodePc(0));
                let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
                    TraceId(0), TraceAnchor { kind: TraceKind::Side, location });
                let value = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::F64, TraceRep::F64);
                let result = builder.emit1(TraceInst::F64Math { op: math_op, value },
                    TraceType::F64, TraceRep::F64);
                builder.write_slot(FrameSlot::General(Reg(1)), result);
                let exit = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
                builder.set_terminator(TraceTerminator::Exit(exit));
                let mut trace = builder.finish().unwrap();
                if optimize {
                    crate::napalm_trace_ir_optimizing::optimization_passes().optimize_trace(&mut trace).unwrap();
                }
                let mut jit = TracingJit::new(TracingJitOptions::default());
                let compiled = jit.compile_trace(&trace).unwrap();
                for input in inputs {
                    let expected = match math_op {
                        TraceMathOp::Abs => input.abs(),
                        TraceMathOp::Floor => input.floor(),
                        TraceMathOp::Ceil => input.ceil(),
                        TraceMathOp::Sqrt => input.sqrt(),
                        TraceMathOp::Round => input.round(),
                        TraceMathOp::Sin => input.sin(),
                        TraceMathOp::Cos => input.cos(),
                        TraceMathOp::Tan => input.tan(),
                        TraceMathOp::Log => input.ln(),
                        TraceMathOp::Exp => input.exp(),
                    };
                    let mut general = [RegisterWord(input.to_bits()), RegisterWord(0)];
                    let mut activation = TraceActivation::new(TraceActivationInputs {
                        general: general.as_mut_ptr(),
                        arguments: std::ptr::null_mut(), returns: std::ptr::null_mut(),
                        special: std::ptr::null_mut(), runtime: std::ptr::null_mut(),
                        execute: unexpected_runtime,
                        heap_chunks: std::ptr::null(),
                        heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
                    });
                    activation.current_links = compiled.native_links.as_ptr();
                    assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
                    let actual = f64::from_bits(general[1].0);
                    assert!(if expected.is_nan() { actual.is_nan() }
                        else { actual.to_bits() == expected.to_bits() },
                        "{math_op:?}({input:?}), optimize={optimize}: {actual:?} != {expected:?}");
                }
            }
        }
    }

    #[test]
    fn trace_passes_preserve_native_loop_exits_and_budget_reentry() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        for tagged in [false, true] {
            let original = crate::napalm_trace_ir_optimizing::tests::loop_trace(tagged);
            let mut optimized = original.clone();
            crate::napalm_trace_ir_optimizing::optimization_passes()
                .optimize_trace(&mut optimized).unwrap();
            assert_eq!(optimized.stats.pre_eliminated, 1);
            for budget in [0, 2] {
                let mut outputs = Vec::new();
                for trace in [&original, &optimized] {
                    let mut jit = TracingJit::new(TracingJitOptions {
                        native_loop_iteration_budget: budget,
                        ..Default::default()
                    });
                    let compiled = jit.compile_trace(trace)
                        .unwrap_or_else(|error| panic!("tagged={tagged}, budget={budget}, stats={:?}: {error}", trace.stats));
                    let mut general = [RegisterWord(0); 8];
                    general[1] = RegisterWord(10);
                    let mut activation = TraceActivation::new(TraceActivationInputs {
                        general: general.as_mut_ptr(),
                        arguments: std::ptr::null_mut(),
                        returns: std::ptr::null_mut(),
                        special: std::ptr::null_mut(),
                        runtime: std::ptr::null_mut(),
                        execute: unexpected_runtime,
                        heap_chunks: std::ptr::null(),
                        heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
                    });
                    activation.current_links = compiled.native_links.as_ptr();
                    if tagged {
                        // Failed entry specialization must leave all VM state intact.
                        general[0] = RegisterWord(TAG_TRUE);
                        let before = general.map(|v| v.0);
                        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
                        assert_eq!(general.map(|v| v.0), before);
                        general[0] = RegisterWord(0.0f64.to_bits());
                    }
                    let mut snapshots = Vec::new();
                    // Finite test bound also catches a broken loop-carried PRE value.
                    for _ in 0..6 {
                        activation.reset_result();
                        let result = unsafe { invoke_native_trace(&compiled, &mut activation) };
                        assert_eq!(result, TRACE_RESULT_SIDE_EXIT);
                        snapshots.push(general.map(|v| v.0));
                        let counter = if tagged { f64::from_bits(general[0].0) as u64 }
                            else { general[0].0 };
                        if counter == 6 { break; }
                    }
                    let last = snapshots.last().unwrap();
                    assert_eq!(last[2..6], [10, 10, 12, 22]);
                    assert_eq!(snapshots.len(), if budget == 0 { 1 } else { 3 });
                    outputs.push(snapshots);
                }
                assert_eq!(outputs[0], outputs[1], "tagged={tagged}, budget={budget}");
            }
        }
    }

    #[test]
    fn nan_box_helpers_match_runtime_layout() {
        assert!(word_is_num(RegisterWord(1.0f64.to_bits())));
        assert!(word_is_num(RegisterWord(CANONICAL_NAN)));
        assert!(!word_is_num(RegisterWord(TAG_NULL)));
        assert!(!word_is_num(RegisterWord(TAG_FALSE)));
        assert!(!word_is_num(RegisterWord(TAG_HEAP | 7)));
    }

    #[test]
    fn falsey_is_exactly_null_or_false() {
        assert!(word_is_falsey(RegisterWord(TAG_NULL)));
        assert!(word_is_falsey(RegisterWord(TAG_FALSE)));
        assert!(!word_is_falsey(RegisterWord(TAG_TRUE)));
        assert!(!word_is_falsey(RegisterWord(0.0f64.to_bits())));
    }

    #[test]
    fn exact_i32_speculation_rejects_negative_zero_and_fractional_values() {
        assert_eq!(word_exact_i32(RegisterWord(42.0f64.to_bits())), Some(42));
        assert_eq!(word_exact_i32(RegisterWord(0.0f64.to_bits())), Some(0));
        assert_eq!(word_exact_i32(RegisterWord((-0.0f64).to_bits())), None);
        assert_eq!(word_exact_i32(RegisterWord(1.5f64.to_bits())), None);
        assert_eq!(word_exact_i32(RegisterWord((i32::MAX as f64 + 1.0).to_bits())), None);
    }

    #[test]
    fn relative_branch_target_is_measured_from_instruction_end() {
        assert_eq!(relative_target(BytecodePc(100), 10).0, 110);
        assert_eq!(relative_target(BytecodePc(100), (-10i32) as u32).0, 90);
    }

    #[test]
    fn activation_exit_buffer_is_large_enough_for_vm_register_file() {
        assert!(MAX_TRACE_EXIT_VALUES > 256 + 16 + 2 + 12);
    }

    #[test]
    fn trace_activation_stays_small() {
        // Side exits commit dynamic values directly to architectural register
        // banks. Reintroducing a large per-entry scratch buffer here would make
        // short/nested loops pathologically expensive again. The only intended
        // array is the direct-call argument scratch; everything else is a small
        // fixed header (bank pointers, dispatcher/link state, exit result).
        let direct_call_scratch = std::mem::size_of::<[RegisterWord; MAX_NAPALM_ARITY]>();
        assert!(
            // +64 bytes: the six fixed Immix TLAB/factory words used by native
            // object-factory fast paths.
            std::mem::size_of::<TraceActivation>() <= direct_call_scratch + 256,
            "TraceActivation grew to {} bytes",
            std::mem::size_of::<TraceActivation>()
        );
    }

    #[test]
    fn loop_phi_representation_conflict_aborts_recording() {
        let options = TracingJitOptions::default();
        let anchor = TraceLocation::new(FuncId(0), BytecodePc(10));
        let recorder = TraceRecorder::new(&options, TraceId(0), anchor);
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(0),
            TraceAnchor { kind: TraceKind::Loop, location: anchor },
        );
        let slot = FrameSlot::General(Reg(0));
        let _initial = builder.read_slot(slot, TraceType::Num, TraceRep::Tagged);
        let raw = builder.constant(TraceConstant::Int32(1));
        builder.write_slot(slot, raw);

        let result = recorder.install_loop_phis(&mut builder);
        assert!(matches!(result, Err(RecordingAbort::RepresentationConflict)));
    }

    #[test]
    fn default_native_loop_budget_is_finite_and_can_be_disabled() {
        let default = TracingJitOptions::default();
        assert!(default.native_loop_iteration_budget > 0);
        let disabled = TracingJitOptions {
            native_loop_iteration_budget: 0,
            ..default
        };
        assert_eq!(disabled.native_loop_iteration_budget, 0);
    }

    #[test]
    fn runtime_leaf_preserves_unrelated_ssa_and_reloads_output() {
        unsafe extern "C" fn runtime_leaf(
            activation: *mut TraceActivation,
            _: u32,
            _: u32,
            _: u32,
        ) -> u32 {
            let activation = unsafe { &mut *activation };
            let general = activation.general;
            unsafe {
                *general.add(1) = RegisterWord(6);
            }
            TRACE_RESULT_CONTINUE
        }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(76),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let preserved = builder.constant(TraceConstant::Int32(40));
        builder.write_slot(FrameSlot::General(Reg(0)), preserved);
        builder.runtime_leaf(location, BytecodePc(1));
        let runtime_result = builder.reload_slot_after_runtime(
            FrameSlot::General(Reg(1)),
            TraceType::Int32,
            TraceRep::Int32,
        );
        let sum = builder.emit1(
            TraceInst::IntBinary {
                op: IntBinOp::Add,
                lhs: preserved,
                rhs: runtime_result,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        builder.write_slot(FrameSlot::General(Reg(2)), sum);
        let success = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(2));
        builder.set_terminator(TraceTerminator::Exit(success));
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();
        let mut general = [RegisterWord(0); 4];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: runtime_leaf,
            heap_chunks: std::ptr::null(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, success.0);
        assert_eq!(general[0].0 as u32 as i32, 40);
        assert_eq!(general[1].0 as u32 as i32, 6);
        assert_eq!(general[2].0 as u32 as i32, 46);
    }

    #[test]
    fn direct_bytecode_call_lowers_activation_scratch_and_preserves_caller_ssa() {
        unsafe extern "C" fn direct_call_runtime(
            activation: *mut TraceActivation,
            function: u32,
            pc: u32,
            next: u32,
        ) -> u32 {
            let activation = unsafe { &mut *activation };
            assert_eq!(function, 0);
            assert_eq!(pc, 0);
            assert_eq!(next & TRACE_RUNTIME_MODE_MASK, TRACE_RUNTIME_MODE_DIRECT_CALL);
            assert_eq!(next & !TRACE_RUNTIME_MODE_MASK, 1);
            assert_eq!(activation.direct_call_function, 7);
            assert_eq!(activation.direct_call_destination, 1);
            assert_eq!(activation.direct_call_arity, 2);
            assert_eq!(activation.direct_call_reserved, 0);
            assert_eq!(activation.direct_call_receiver, RegisterWord(0x2222));
            assert_eq!(activation.direct_call_args[0], RegisterWord(0x3333));
            assert_eq!(activation.direct_call_args[1], RegisterWord(0x4444));
            unsafe { *activation.general.add(1) = RegisterWord(0xdead_beef) };
            TRACE_RESULT_CONTINUE
        }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(77),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let preserved = builder.constant(TraceConstant::StableTagged(0x1111));
        let receiver = builder.constant(TraceConstant::StableTagged(0x2222));
        let arg0 = builder.constant(TraceConstant::StableTagged(0x3333));
        let arg1 = builder.constant(TraceConstant::StableTagged(0x4444));
        builder.write_slot(FrameSlot::General(Reg(0)), preserved);
        let result = builder.runtime_direct_call(
            location,
            BytecodePc(1),
            7,
            Reg(1),
            receiver,
            vec![arg0, arg1],
        );
        assert_eq!(builder.slot_value(FrameSlot::General(Reg(1))), Some(result));
        builder.write_slot(FrameSlot::General(Reg(2)), preserved);
        let success = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(2));
        builder.set_terminator(TraceTerminator::Exit(success));
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();
        let mut general = [RegisterWord(0); 4];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: direct_call_runtime,
            heap_chunks: std::ptr::null(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, success.0);
        assert_eq!(general[0], RegisterWord(0x1111));
        assert_eq!(general[1], RegisterWord(0xdead_beef));
        assert_eq!(general[2], RegisterWord(0x1111));
    }

    #[test]
    fn direct_closure_call_guards_function_index_before_runtime() {
        unsafe extern "C" fn direct_call_runtime(
            activation: *mut TraceActivation,
            _: u32,
            _: u32,
            next: u32,
        ) -> u32 {
            let activation = unsafe { &mut *activation };
            assert_eq!(next & TRACE_RUNTIME_MODE_MASK, TRACE_RUNTIME_MODE_DIRECT_CALL);
            assert_eq!(activation.direct_call_function, 9);
            assert_eq!(activation.direct_call_destination, 2);
            assert_eq!(activation.direct_call_arity, 1);
            assert_eq!(
                activation.direct_call_reserved,
                TRACE_DIRECT_CALL_FLAG_CLOSURE | TRACE_DIRECT_CALL_FLAG_STAGED_CAPTURES
            );
            assert_eq!(activation.direct_call_receiver, RegisterWord(TAG_HEAP));
            assert_eq!(activation.direct_call_args[0], RegisterWord(0x4444));
            let captures_ptr = activation.direct_call_args[1].0 as *const RegisterWord;
            assert!(!captures_ptr.is_null());
            let captures = unsafe { std::slice::from_raw_parts(captures_ptr, 2) };
            assert_eq!(captures, &[RegisterWord(0xaaaa), RegisterWord(0xbbbb)]);
            unsafe { *activation.general.add(2) = RegisterWord(0xfeed_face) };
            TRACE_RESULT_CONTINUE
        }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(78),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let closure = builder.read_slot(FrameSlot::General(Reg(0)), TraceType::Any, TraceRep::Tagged);
        let argument = builder.constant(TraceConstant::StableTagged(0x4444));
        let slow = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        let result = builder.runtime_direct_closure_call(
            location,
            BytecodePc(1),
            9,
            Reg(2),
            closure,
            vec![argument],
            2,
            slow,
        );
        builder.write_slot(FrameSlot::General(Reg(2)), result);
        let success = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        builder.set_terminator(TraceTerminator::Exit(success));
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();
        let mut chunk = (0..TRACE_HEAP_CHUNK_SIZE)
            .map(|_| TraceHeapEntry::new(0))
            .collect::<Vec<_>>();
        let chunks = [chunk.as_mut_ptr()];
        let entry = &chunk[0];
        let captures = [RegisterWord(0xaaaa), RegisterWord(0xbbbb)];
        entry.address.store(1, Ordering::Relaxed);
        entry.kind.store(
            TraceHeapKind::Closure as u32
                | (captures.len() as u32) << TRACE_HEAP_METADATA_SHIFT,
            Ordering::Relaxed,
        );
        entry.data.store(captures.as_ptr() as usize, Ordering::Relaxed);
        entry.len.store(9, Ordering::Relaxed);

        let mut general = [RegisterWord(TAG_HEAP), RegisterWord(0), RegisterWord(0)];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: direct_call_runtime,
            heap_chunks: chunks.as_ptr(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, success.0);
        assert_eq!(general[2], RegisterWord(0xfeed_face));

        // Capture count is part of the native sidecar contract. A mismatched
        // payload must replay baseline before any direct-call helper executes.
        entry.kind.store(
            TraceHeapKind::Closure as u32 | (1u32 << TRACE_HEAP_METADATA_SHIFT),
            Ordering::Release,
        );
        general[2] = RegisterWord(0);
        activation.reset_result();
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, slow.0);
        assert_eq!(general[2], RegisterWord(0));
        entry.kind.store(
            TraceHeapKind::Closure as u32
                | (captures.len() as u32) << TRACE_HEAP_METADATA_SHIFT,
            Ordering::Release,
        );

        // A different closure function must replay the original CallClosure and
        // must not enter the direct-call runtime helper.
        entry.len.store(10, Ordering::Relaxed);
        general[2] = RegisterWord(0);
        activation.reset_result();
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, slow.0);
        assert_eq!(general[2], RegisterWord(0));

        // Kind is guarded independently from function identity. Reusing the same
        // handle for a non-Closure object must also replay baseline CallClosure.
        entry.len.store(9, Ordering::Relaxed);
        entry.kind.store(TraceHeapKind::List as u32, Ordering::Release);
        activation.reset_result();
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, slow.0);
        assert_eq!(general[2], RegisterWord(0));
    }

    #[test]
    fn fulfilled_await_loads_result_natively_and_pending_promise_side_exits() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { panic!("fulfilled Await fast path must not call the runtime") }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(79),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let promise = builder.read_slot(
            FrameSlot::General(Reg(0)),
            TraceType::Any,
            TraceRep::Tagged,
        );
        let slow = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(0));
        let value = builder.emit1(
            TraceInst::HeapAwaitFulfilled { promise, exit: slow },
            TraceType::Any,
            TraceRep::Tagged,
        );
        builder.write_slot(FrameSlot::General(Reg(1)), value);
        let success = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        builder.set_terminator(TraceTerminator::Exit(success));
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();
        let mut chunk = (0..TRACE_HEAP_CHUNK_SIZE)
            .map(|_| TraceHeapEntry::new(0))
            .collect::<Vec<_>>();
        let mut chunks = vec![chunk.as_mut_ptr()];
        let entry = &chunk[0];
        entry.address.store(1, Ordering::Relaxed);
        entry.promise_value.store(42.0f64.to_bits(), Ordering::Relaxed);
        entry.kind.store(
            (TraceHeapKind::Promise as u32)
                | (TRACE_PROMISE_FULFILLED << TRACE_HEAP_METADATA_SHIFT),
            Ordering::Relaxed,
        );

        let answer = RegisterWord(42.0f64.to_bits());
        let mut general = [RegisterWord(TAG_HEAP), RegisterWord(0)];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: unexpected_runtime,
            heap_chunks: chunks.as_mut_ptr(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, success.0);
        assert_eq!(general[1], answer);

        entry.kind.store(
            (TraceHeapKind::Promise as u32)
                | (TRACE_PROMISE_PENDING << TRACE_HEAP_METADATA_SHIFT),
            Ordering::Relaxed,
        );
        activation.reset_result();
        general[1] = RegisterWord(0);
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, slow.0);
    }

    #[test]
    fn phase2_binding_categories_do_not_alias_equal_raw_words() {
        let mut words = Vec::new();
        let mut keys = Vec::new();
        let mut slots = VmBindingSlots::default();
        push_vm_binding(
            &mut words,
            &mut keys,
            &mut slots,
            VmBindingKey::new(VmBindingKind::StableTagged, 7),
        );
        push_vm_binding(
            &mut words,
            &mut keys,
            &mut slots,
            VmBindingKey::new(VmBindingKind::MethodEpoch, 7),
        );
        assert_eq!(words, vec![7, 7]);
        assert_eq!(keys.len(), 2);
        assert_ne!(keys[0], keys[1]);
    }

    #[test]
    fn phase2_stable_tagged_is_loaded_from_activation_binding_table() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        const RECORDED: u64 = 0xfffc_0000_0000_1111;
        const REBOUND: u64 = 0xfffc_0000_0000_2222;
        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(78),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let value = builder.constant(TraceConstant::StableTagged(RECORDED));
        builder.emit0(TraceInst::CommitFrameSlot {
            slot: FrameSlot::General(Reg(0)),
            value,
        });
        builder.set_terminator(TraceTerminator::RuntimeReturn);
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let mut compiled = jit.compile_trace(&trace).unwrap();
        let binding = compiled
            .vm_bindings
            .iter()
            .position(|&word| word == RECORDED)
            .expect("StableTagged binding was not collected");

        let mut general = [RegisterWord(0); 1];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: unexpected_runtime,
            heap_chunks: std::ptr::null(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        assert_eq!(
            unsafe { invoke_native_trace(&compiled, &mut activation) },
            TRACE_RESULT_RUNTIME,
        );
        assert_eq!(general[0].0, RECORDED);

        // Rebind the same compiled machine code to a different VM-local word.
        // If RECORDED had been emitted as an iconst, this second assertion would
        // still observe RECORDED instead of REBOUND.
        compiled.vm_bindings[binding] = REBOUND;
        general[0] = RegisterWord(0);
        activation.reset_result();
        assert_eq!(
            unsafe { invoke_native_trace(&compiled, &mut activation) },
            TRACE_RESULT_RUNTIME,
        );
        assert_eq!(general[0].0, REBOUND);
    }

    #[test]
    fn checked_integer_division_lowers_and_exits_on_invalid_inputs() {
        unsafe extern "C" fn unexpected_runtime(
            _: *mut TraceActivation, _: u32, _: u32, _: u32,
        ) -> u32 { TRACE_RESULT_RUNTIME }

        let location = TraceLocation::new(FuncId(0), BytecodePc(0));
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(77),
            TraceAnchor { kind: TraceKind::Side, location },
        );
        let lhs = builder.read_slot(
            FrameSlot::General(Reg(0)),
            TraceType::Int32,
            TraceRep::Int32,
        );
        let rhs = builder.read_slot(
            FrameSlot::General(Reg(1)),
            TraceType::Int32,
            TraceRep::Int32,
        );
        let invalid = builder.add_side_exit(ExitReason::GuardInteger, BytecodePc(0));
        let quotient = builder.emit1(
            TraceInst::IntBinaryChecked {
                op: IntBinOp::DivS,
                lhs,
                rhs,
                exit: invalid,
            },
            TraceType::Int32,
            TraceRep::Int32,
        );
        builder.write_slot(FrameSlot::General(Reg(2)), quotient);
        let success = builder.add_side_exit(ExitReason::GuardValue, BytecodePc(1));
        builder.set_terminator(TraceTerminator::Exit(success));
        let trace = builder.finish().unwrap();

        let mut jit = TracingJit::new(TracingJitOptions::default());
        let compiled = jit.compile_trace(&trace).unwrap();
        let mut general = [RegisterWord(0); 4];
        let mut activation = TraceActivation::new(TraceActivationInputs {
            general: general.as_mut_ptr(),
            arguments: std::ptr::null_mut(),
            returns: std::ptr::null_mut(),
            special: std::ptr::null_mut(),
            runtime: std::ptr::null_mut(),
            execute: unexpected_runtime,
            heap_chunks: std::ptr::null(),
            heap_write_barrier: noop_heap_write_barrier,
            factory_cursor: std::ptr::null_mut(), factory_limit: std::ptr::null_mut(),
            factory_bytes: 0, factory_alignment: 0,
            factory_probe: test_factory_probe, factory_commit: test_factory_commit, list_push: test_list_push,
        });
        activation.current_links = compiled.native_links.as_ptr();

        general[0] = RegisterWord(21);
        general[1] = RegisterWord(3);
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, success.0);
        assert_eq!(general[2].0 as u32 as i32, 7);

        activation.reset_result();
        general[0] = RegisterWord(21);
        general[1] = RegisterWord(0);
        general[2] = RegisterWord(0xdead_beef);
        assert_eq!(unsafe { invoke_native_trace(&compiled, &mut activation) }, TRACE_RESULT_SIDE_EXIT);
        assert_eq!(activation.exit_id, invalid.0);
        assert_eq!(general[2].0, 0xdead_beef);
    }

    #[test]
    fn phase4_repository_returns_the_exact_published_shared_generation() {
        let repository = SharedJitRepository::new();
        let location = TraceLocation::new(FuncId(3), BytecodePc(5));
        let key = SharedTraceKey::Loop(location);
        let config = SharedJitConfigKey::from_options(&TracingJitOptions::default());
        let ticket = match repository.try_claim(key, config, 0) {
            SharedCompileClaim::Claimed(ticket) => ticket,
            _ => panic!("first shared publication must own the slot"),
        };
        let version = ticket.version();
        let mut builder = crate::napalm_trace_ir::TraceBuilder::new(
            TraceId(0),
            TraceAnchor { kind: TraceKind::Loop, location },
        );
        builder.set_terminator(TraceTerminator::RuntimeReturn);
        let trace = builder.finish().unwrap();
        let code = Arc::new(SharedCompiledCode {
            version,
            trace,
            entry_addr: 1,
            dispatcher_addr: 1,
            binding_keys: Vec::new().into_boxed_slice(),
            bindings: Vec::new().into_boxed_slice(),
            exits: Vec::new(),
            debug_text: None,
        });
        ticket.publish_shared(code.clone());

        match repository.try_claim(key, config, 1) {
            SharedCompileClaim::Ready(adopted) => {
                assert_eq!(adopted.version, version);
                assert!(Arc::ptr_eq(&adopted, &code));
            }
            _ => panic!("published portable code must be returned without a new compile claim"),
        }
    }

    #[test]
    fn phase4_repository_serializes_private_compile_claims_and_reuses_site_identity() {
        let repository = SharedJitRepository::new();
        let location = TraceLocation::new(FuncId(7), BytecodePc(13));
        let key = SharedTraceKey::Loop(location);
        let config = SharedJitConfigKey::from_options(&TracingJitOptions::default());

        let first = match repository.try_claim(key, config, 0) {
            SharedCompileClaim::Claimed(ticket) => ticket,
            SharedCompileClaim::Busy(_) => panic!("first worker must win an idle repository slot"),
            SharedCompileClaim::Ready(_) | SharedCompileClaim::Disabled => unreachable!(),
        };
        let first_version = first.version();
        assert_eq!(first_version.generation, 1);

        match repository.try_claim(key, config, 1) {
            SharedCompileClaim::Busy(id) => assert_eq!(id, first_version.id),
            SharedCompileClaim::Claimed(_) => panic!("second worker must not compile concurrently"),
            SharedCompileClaim::Ready(_) | SharedCompileClaim::Disabled => unreachable!(),
        }

        // Dropping an unfinished ticket releases the slot. This models recording
        // aborts and early errors that leave baseline execution authoritative.
        drop(first);
        let second = match repository.try_claim(key, config, 1) {
            SharedCompileClaim::Claimed(ticket) => ticket,
            SharedCompileClaim::Busy(_) => panic!("released slot must be claimable"),
            SharedCompileClaim::Ready(_) | SharedCompileClaim::Disabled => unreachable!(),
        };
        let second_version = second.version();
        assert_eq!(second_version.id, first_version.id);
        assert_eq!(second_version.generation, 2);
        second.publish_private();

        // PRIVATE_READY remains claimable in Phase 4: it means the previous
        // recording contained a deliberately non-portable binding (for example a
        // dynamic Map shape), so another worker still needs a private copy.
        let third = match repository.try_claim(key, config, 2) {
            SharedCompileClaim::Claimed(ticket) => ticket,
            SharedCompileClaim::Busy(_) => panic!("private-ready slot must be claimable"),
            SharedCompileClaim::Ready(_) | SharedCompileClaim::Disabled => unreachable!(),
        };
        let third_version = third.version();
        assert_eq!(third_version.id, first_version.id);
        assert_eq!(third_version.generation, 3);
        third.publish_private();
        assert_eq!(repository.slot_count(), 1);

        // A worker using materially different recording/codegen options must not
        // adopt the first configuration's slot or executable generation.
        let mut other_config = config;
        other_config.native_loop_iteration_budget =
            other_config.native_loop_iteration_budget.saturating_add(1);
        let different = match repository.try_claim(key, other_config, 3) {
            SharedCompileClaim::Claimed(ticket) => ticket,
            SharedCompileClaim::Busy(_) => panic!("different JIT config must have its own slot"),
            SharedCompileClaim::Ready(_) | SharedCompileClaim::Disabled => unreachable!(),
        };
        assert_ne!(different.trace_id(), first_version.id);
        different.publish_private();
        assert_eq!(repository.slot_count(), 2);
    }


}
