//! Runtime-neutral MMTk 0.33.0 StickyImmix binding.
//!
//! All GC references must be rooted across allocation, collection and safepoints.
//! Object addresses are transient; reload roots after every possible collection.
//! See README.md for the complete embedding and unsafe contracts.
#![deny(unsafe_op_in_unsafe_fn)]

use mmtk::memory_manager as mm;
use mmtk::util::alloc::{Allocator, ImmixAllocator};
use mmtk::util::copy::{CopySemantics, GCWorkerCopyContext};
use mmtk::util::{Address, ObjectReference, opaque_pointer::*};
use mmtk::vm::slot::{MemorySlice, Slot as MmtkSlot};
use mmtk::vm::{self, ObjectModel, ObjectTracer, ObjectTracerContext, RootsWorkFactory};
use mmtk::{AllocationSemantics, MMTK, MMTKBuilder};
use parking_lot::{Condvar, Mutex};
use std::cell::{Cell, UnsafeCell};
use std::marker::PhantomData;
use std::mem::{align_of, size_of};
use std::ptr::{self, NonNull};
use rclite::Rc;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{OnceLock};
use std::sync::{Arc, Weak};
use std::time::Instant;

const WORD: usize = size_of::<usize>();
const ROOT_BATCH: usize = 512;
const MAX_ALIGNMENT: usize = 16;
static GC: OnceLock<Collector> = OnceLock::new();
static INIT: Mutex<()> = Mutex::new(());
/// An unrooted object address. Copying this value does not keep the object alive.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(transparent)]
pub struct Object(ObjectReference);

impl Object {
    pub fn address(self) -> usize {
        self.0.to_raw_address().as_usize()
    }

    /// # Safety
    /// `address` must be a live object base allocated by this binding.
    pub unsafe fn from_address(address: usize) -> Self {
        Self(
            ObjectReference::from_raw_address(unsafe { Address::from_usize(address) })
                .expect("null object address"),
        )
    }

    /// # Safety
    /// The object must remain live and unmoved throughout the access. No GC may
    /// occur while a pointer or Rust reference into this payload is in use.
    pub unsafe fn payload(self) -> *mut u8 {
        unsafe { (self.address() as *mut u8).add(size_of::<Header>()) }
    }

    unsafe fn header(self) -> &'static Header {
        unsafe { &*(self.address() as *const Header) }
    }

    /// # Safety
    /// The object must be live and current.
    pub unsafe fn payload_bytes(self) -> usize {
        unsafe { self.header().payload_bytes }
    }

    /// # Safety
    /// The object must be live and `offset` must identify an initialized atomic
    /// reference slot. The codec must describe that slot's representation.
    pub unsafe fn slot(self, offset: usize, codec: &'static SlotCodec) -> Slot {
        assert!(
            offset
                .checked_add(WORD)
                .is_some_and(|n| n <= unsafe { self.payload_bytes() })
        );
        unsafe { Slot::from_ptr(self.payload().add(offset).cast(), codec) }
    }
}

/// A word-sized atomic slot codec. Functions must be pure, thread-safe and must
/// neither allocate GC objects nor dereference candidate object addresses.
/// `decode(0)` MUST return None. `relocate` preserves non-address tag bits.
pub struct SlotCodec {
    pub decode: fn(usize) -> Option<usize>,
    pub relocate: fn(usize, usize) -> usize,
}

pub static RAW_CODEC: SlotCodec = SlotCodec {
    decode: |word| if word == 0 { None } else { Some(word) },
    relocate: |_, address| address,
};

/// A stable address and representation for a reference field. Slots may be
/// processed concurrently by GC workers; all accesses use AtomicUsize.
#[derive(Clone, Copy)]
pub struct Slot {
    address: usize,
    codec: &'static SlotCodec,
}

impl std::fmt::Debug for Slot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Slot")
            .field("address", &self.address)
            .finish()
    }
}
impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        self.address == other.address && ptr::eq(self.codec, other.codec)
    }
}
impl Eq for Slot {}
impl std::hash::Hash for Slot {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        std::hash::Hash::hash(&self.address, state);
        std::hash::Hash::hash(&(self.codec as *const _ as usize), state);
    }
}
impl Slot {
    /// # Safety
    /// The pointer must address initialized, aligned AtomicUsize storage that
    /// outlives all uses of this slot. Every decoded pointer must be a live GC
    /// object. No overlapping non-atomic access is allowed during collection.
    pub unsafe fn from_ptr(pointer: *const AtomicUsize, codec: &'static SlotCodec) -> Self {
        assert!(!pointer.is_null() && (pointer as usize).is_multiple_of(align_of::<AtomicUsize>()));
        Self {
            address: pointer as usize,
            codec,
        }
    }
    fn atomic(self) -> &'static AtomicUsize {
        unsafe { &*(self.address as *const AtomicUsize) }
    }
    fn word(self) -> usize {
        self.atomic().load(Ordering::Relaxed)
    }
    fn decode(self, word: usize) -> Option<ObjectReference> {
        (self.codec.decode)(word).map(|address| {
            ObjectReference::from_raw_address(unsafe { Address::from_usize(address) })
                .expect("codec decoded a null object")
        })
    }
}
impl MmtkSlot for Slot {
    #[inline]
    fn load(&self) -> Option<ObjectReference> {
        self.decode(self.word())
    }
    #[inline]
    fn store(&self, object: ObjectReference) {
        let old = self.word();
        let new = (self.codec.relocate)(old, object.to_raw_address().as_usize());
        self.atomic().store(new, Ordering::Relaxed);
    }
}

/// Heap reference slice. Construction is unsafe because its lifetime is erased.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct ReferenceSlice {
    start: Slot,
    count: usize,
    owner: Object,
}
impl ReferenceSlice {
    /// # Safety
    /// All `count` words must be valid slots with the same codec, owned by
    /// `owner`, and stable until GC finishes processing any submitted work.
    pub unsafe fn new(owner: Object, start: Slot, count: usize) -> Self {
        assert!(
            count
                .checked_mul(WORD)
                .and_then(|n| start.address.checked_add(n))
                .is_some()
        );
        Self {
            start,
            count,
            owner,
        }
    }
}
pub struct SlotIter {
    next: Slot,
    remaining: usize,
}
impl Iterator for SlotIter {
    type Item = Slot;
    fn next(&mut self) -> Option<Slot> {
        if self.remaining == 0 {
            return None;
        }
        let slot = self.next;
        self.remaining -= 1;
        self.next.address += WORD;
        Some(slot)
    }
}
impl MemorySlice for ReferenceSlice {
    type SlotType = Slot;
    type SlotIterator = SlotIter;
    fn iter_slots(&self) -> SlotIter {
        SlotIter {
            next: self.start,
            remaining: self.count,
        }
    }
    fn object(&self) -> Option<ObjectReference> {
        Some(self.owner.0)
    }
    fn start(&self) -> Address {
        unsafe { Address::from_usize(self.start.address) }
    }
    fn bytes(&self) -> usize {
        self.count * WORD
    }
    fn copy(source: &Self, target: &Self) {
        assert_eq!(source.count, target.count);
        assert!(ptr::eq(source.start.codec, target.start.codec));
        // Memmove semantics with atomic word accesses, including overlapping slices.
        let copy_one = |i| {
            let src = Slot {
                address: source.start.address + i * WORD,
                ..source.start
            };
            let dst = Slot {
                address: target.start.address + i * WORD,
                ..target.start
            };
            dst.atomic().store(src.word(), Ordering::Relaxed);
        };
        if target.start.address > source.start.address {
            for i in (0..source.count).rev() {
                copy_one(i);
            }
        } else {
            for i in 0..source.count {
                copy_one(i);
            }
        }
    }
}

/// A field offset is relative to the payload, never to the GC header.
#[derive(Clone, Copy)]
pub struct Field {
    pub offset: usize,
    pub codec: &'static SlotCodec,
}
pub enum TraceLayout {
    Leaf,
    Fields(&'static [Field]),
    /// Every word from `offset` to the end of the payload is a reference slot.
    Words {
        offset: usize,
        codec: &'static SlotCodec,
    },
    /// Must emit all strong reference slots, without mutable references to the
    /// whole object. Callbacks may run concurrently, including for one object.
    Custom(unsafe fn(Object, &mut dyn FnMut(Slot))),
}

/// Immutable runtime-supplied layout. All payloads must be byte-relocatable.
/// Address-sensitive resources must be kept behind pinned roots or represented
/// by stable native handles. No Rust references into a payload may cross a GC.
pub struct Descriptor {
    pub name: &'static str,
    pub trace: TraceLayout,
    /// Native resource cleanup, called once before reclaiming an unreachable
    /// object. Must not panic, allocate GC objects, resurrect or inspect children.
    pub cleanup: Option<unsafe fn(Object)>,
    /// Deferred language finalizer, executed only by Mutator::run_finalizers.
    /// Its rooted argument may be retained to resurrect the object. Runs once.
    pub finalizer: Option<fn(&mut Mutator, &RootFrame)>,
    /// Refresh native sidecars after copying a payload, before publishing its
    /// forwarding pointer. Runs at STW on the winning copy worker. Must not
    /// allocate, inspect children, or retain references into the payload.
    pub after_move: Option<unsafe fn(Object)>,
    /// The object owns an id handed out through `Mutator::take_logged_id`, and
    /// the registered id resolver maps that id to its current address. Cleanup
    /// is then driven by the per-thread id log instead of a per-object tracked
    /// entry, which keeps allocation free of any registration work.
    pub id_swept: bool,
}

/// Per-object GC header. `forwarding` must stay at offset 0 (MMTk's in-header
/// forwarding pointer).
///
/// Measured (2026-11-28): packing the sizes as `u32` (a 32-byte header, so
/// 96-byte small objects instead of 112) sped up allocation-only runs ~7% but
/// made steady-state GC pauses ~18% longer with the same collections and dead
/// objects; padding the objects back to 112 bytes restored them exactly.
#[repr(C, align(16))]
struct Header {
    forwarding: AtomicUsize,
    bytes: usize,
    payload_bytes: usize,
    descriptor: &'static Descriptor,
    external_bytes: AtomicUsize,
}

/// Header for a freshly allocated object of `bytes` total and `payload_bytes`.
#[inline(always)]
fn new_header(descriptor: &'static Descriptor, bytes: usize, payload_bytes: usize) -> Header {
    Header {
        forwarding: AtomicUsize::new(0),
        bytes,
        payload_bytes,
        descriptor,
        external_bytes: AtomicUsize::new(0),
    }
}

fn trace<V: FnMut(Slot)>(object: Object, visitor: &mut V) {
    let header = unsafe { object.header() };
    match &header.descriptor.trace {
        TraceLayout::Leaf => {}
        TraceLayout::Fields(fields) => {
            let base = unsafe { object.payload() } as usize;
            for field in *fields {
                visitor(Slot {
                    address: base + field.offset,
                    codec: field.codec,
                });
            }
        }
        TraceLayout::Words { offset, codec } => {
            let mut address = unsafe { object.payload().add(*offset) } as usize;
            let end = unsafe { object.payload() } as usize + header.payload_bytes;
            while address < end {
                visitor(Slot { address, codec });
                address += WORD;
            }
        }
        TraceLayout::Custom(callback) => unsafe { callback(object, visitor) },
    }
}

#[derive(Clone, Debug)]
pub struct Config {
    pub heap_bytes: usize,
    pub workers: usize,
    /// External-byte growth triggering a collection before the next allocation.
    /// Zero disables this trigger; byte accounting remains enabled.
    pub external_gc_threshold: usize,
    /// Threads sweeping large id lists (handle logs) in parallel.
    pub sweep_threads: usize,
    /// Upper bound of the nursery: a collection starts once this many bytes
    /// were allocated since the previous one. Zero keeps MMTk's default (the
    /// nursery may then grow to the whole heap before the first collection).
    pub nursery_bytes: usize,
    /// Nursery of a program that mostly produces garbage (see `GrowingHeap`,
    /// which sizes the heap up to `heap_bytes`). Zero: the heap is `heap_bytes`
    /// from the start, and nothing is collected until it is full.
    pub min_heap_bytes: usize,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            // The heap only holds fixed-size object cells, and the handle
            // table addresses 16M of them: 2 GiB covers every program that
            // has handles left. On 32-bit targets keep the address space.
            heap_bytes: if cfg!(target_pointer_width = "64") { 2 << 30 } else { 256 << 20 },
            workers: 2,
            external_gc_threshold: 64 << 20,
            // The sweep is memory-bound: a few threads take most of the gain.
            sweep_threads: std::thread::available_parallelism().map_or(1, |n| n.get()).min(4),
            nursery_bytes: 0,
            min_heap_bytes: 32 << 20,
        }
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Statistics {
    pub collections: u64,
    pub nursery_collections: u64,
    pub full_collections: u64,
    pub pause_ns: u64,
    pub rendezvous_ns: u64,
    /// Part of pause_ns spent sweeping id-swept objects (handle logs:
    /// liveness checks, cleanup, handle release), as opposed to tracing.
    pub id_sweep_ns: u64,
    pub external_bytes: usize,
    pub allocated_bytes: u64,
    pub barrier_slow_calls: u64,
    pub copied_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VerificationError {
    InvalidObject(usize),
    InvalidReference { slot: usize, target: usize },
}
#[derive(Default)]
struct Counters {
    collections: AtomicU64,
    nursery_collections: AtomicU64,
    full_collections: AtomicU64,
    pause_ns: AtomicU64,
    rendezvous_ns: AtomicU64,
    id_sweep_ns: AtomicU64,
    external_bytes: AtomicUsize,
    allocated_bytes: AtomicU64,
    barrier_slow_calls: AtomicU64,
    copied_bytes: AtomicU64,
    /// Handle-swept objects allocated since the previous collection, and how
    /// many of them the last collection found alive (see `GrowingHeap`).
    last_young: AtomicUsize,
    last_survivors: AtomicUsize,
}

pub struct Collector {
    mmtk: &'static MMTK<Binding>,
    config: Config,
    requested: AtomicBool,
    world: Mutex<World>,
    changed: Condvar,
    roots: Mutex<Vec<Weak<RootStorage>>>,
    providers: Mutex<Vec<Weak<dyn RootProvider>>>,
    weak: Mutex<Vec<Weak<AtomicUsize>>>,
    tracked: Mutex<Vec<Tracked>>,
    mature_tracked: Mutex<Vec<Tracked>>,
    /// Ids consumed since the last collection, plus consumed ids whose object
    /// was not published yet when that collection ran.
    swept_ids: Mutex<Vec<u32>>,
    mature_swept_ids: Mutex<Vec<u32>>,
    id_sweeper: OnceLock<IdSweeper>,
    pending: Mutex<Vec<Arc<RootStorage>>>,
    keep_roots: Mutex<Vec<Arc<RootStorage>>>,
    keep_providers: Mutex<Vec<Arc<dyn RootProvider>>>,
    external_at_gc: AtomicUsize,
    /// Monotonic epoch bumped whenever native/external ownership changes.
    /// Mutators use it to avoid re-reading external-byte counters on every small allocation.
    external_epoch: AtomicU64,
    counters: Counters,
}
struct Tracked {
    object: Object,
    finalized: bool,
}
#[derive(Clone, Copy, PartialEq, Eq)]
enum ThreadState {
    Running,
    Parked,
    Native,
}
struct ThreadEntry {
    record: Arc<ThreadRecord>,
    state: ThreadState,
}
struct World {
    threads: Vec<ThreadEntry>,
    epoch: u64,
    completed: u64,
    active: bool,
    started: Option<Instant>,
}
struct ThreadRecord {
    context: UnsafeCell<Option<Box<mmtk::Mutator<Binding>>>>,
    roots: Mutex<Vec<Weak<RootStorage>>>,
    /// Multiple VMs may attach mutators on one OS thread. Only one can execute
    /// at a time because Mutator is !Send; rendezvous parks same-thread peers
    /// together so an idle VM cannot deadlock a collection requested by another.
    owner: std::thread::ThreadId,
    // Owned by the mutator while Running. The collector drains this only after
    // the stop-the-world rendezvous, when the owner is Parked/Native. This keeps
    // cleanup/finalizer registration completely lock-free on the allocation path.
    tracked: UnsafeCell<Vec<Tracked>>,
    /// Same ownership rules as `tracked`. `ids[..id_cursor]` were handed out
    /// to objects; the remainder is still an unconsumed per-thread cache.
    ids: UnsafeCell<Vec<u32>>,
    id_cursor: UnsafeCell<usize>,
}
// The owner accesses context while Running; GC accesses it only after rendezvous.
// World membership prevents destruction until all GC work has completed.
unsafe impl Send for ThreadRecord {}
unsafe impl Sync for ThreadRecord {}
impl ThreadRecord {
    fn token(&self) -> VMMutatorThread {
        VMMutatorThread(VMThread(OpaquePointer::from_address(Address::from_ptr(
            self,
        ))))
    }
    unsafe fn context_ptr(&self) -> *mut mmtk::Mutator<Binding> {
        unsafe {
            (*self.context.get())
                .as_deref_mut()
                .expect("detached mutator")
        }
    }
}

/// MMTk virtual memory layout for this process, or None for MMTk's default.
///
/// MMTk's 64-bit default places its spaces at fixed addresses from 2 TiB
/// (space `i` owns `[i << 41, (i + 1) << 41)`), which is exactly where mimalloc,
/// the global allocator, starts its randomized hints for aligned OS
/// reservations (2-30 TiB). Whenever a mimalloc segment landed near 2 TiB
/// before the collector started, quarantining the Immix space failed and the
/// process panicked at startup. The space map fixes the geometry (the heap
/// spans `[1 << E, 17 << E)` for a space extent `2^E`), so pick the smallest
/// extent that comfortably holds the heap whose space reservations are free
/// right now (small extents keep the heap below mimalloc's hint area).
#[cfg(target_pointer_width = "64")]
fn heap_layout(heap_bytes: usize) -> Option<mmtk::util::heap::vm_layout::VMLayout> {
    heap_layout_with(heap_bytes, address_range_is_free)
}

#[cfg(target_pointer_width = "64")]
fn heap_layout_with(
    heap_bytes: usize,
    is_free: impl Fn(usize, usize) -> bool,
) -> Option<mmtk::util::heap::vm_layout::VMLayout> {
    use mmtk::util::Address;
    use mmtk::util::heap::vm_layout::VMLayout;
    // Space `i` (1-based, in creation order; no plan here allocates from the
    // top) reserves `2 * heap` (MMTk's reasonable contiguous extent) at the
    // start of `[i << E, (i + 1) << E)`. Check exactly those ranges (with a
    // margin, for up to 8 spaces): anything else in the heap range is fine.
    // A whole-range check fails far too often on Windows, whose randomized
    // placement of large reservations (mimalloc arenas) lands anywhere.
    const PROBED_SPACES: usize = 8;
    let needed = heap_bytes.saturating_mul(4).max(8 << 30);
    let reserved = heap_bytes.saturating_mul(4).max(1 << 30);
    (33..=43usize)
        .filter(|&extent| (1usize << extent) >= needed)
        .find(|&extent| (1..=PROBED_SPACES).all(|space| is_free(space << extent, reserved)))
        .map(|extent| VMLayout {
            log_address_space: 47,
            heap_start: unsafe { Address::from_usize(1usize << extent) },
            heap_end: unsafe { Address::from_usize(17usize << extent) },
            log_space_extent: extent,
            force_use_contiguous_spaces: true,
        })
}

#[cfg(not(target_pointer_width = "64"))]
fn heap_layout(_heap_bytes: usize) -> Option<mmtk::util::heap::vm_layout::VMLayout> {
    None
}

/// Whether nothing is mapped or reserved in `[start, start + bytes)`: reserve
/// it (no commit) at exactly that address and release it again. MMTk then
/// quarantines the spaces it needs inside the range.
#[cfg(all(windows, target_pointer_width = "64"))]
fn address_range_is_free(start: usize, bytes: usize) -> bool {
    unsafe extern "system" {
        fn VirtualAlloc(address: *mut std::ffi::c_void, size: usize, kind: u32, protect: u32) -> *mut std::ffi::c_void;
        fn VirtualFree(address: *mut std::ffi::c_void, size: usize, kind: u32) -> i32;
    }
    const MEM_RESERVE: u32 = 0x2000;
    const MEM_RELEASE: u32 = 0x8000;
    const PAGE_NOACCESS: u32 = 0x01;
    unsafe {
        let reserved = VirtualAlloc(start as *mut _, bytes, MEM_RESERVE, PAGE_NOACCESS);
        if reserved.is_null() { return false; }
        VirtualFree(reserved, 0, MEM_RELEASE);
        reserved as usize == start
    }
}

#[cfg(all(unix, target_pointer_width = "64"))]
fn address_range_is_free(start: usize, bytes: usize) -> bool {
    unsafe {
        // A hint (no MAP_FIXED): the kernel honors it only when the whole
        // range is free, and never replaces an existing mapping.
        let mapped = libc::mmap(start as *mut _, bytes, libc::PROT_NONE,
            libc::MAP_PRIVATE | libc::MAP_ANON | libc::MAP_NORESERVE, -1, 0);
        if mapped == libc::MAP_FAILED { return false; }
        libc::munmap(mapped, bytes);
        mapped as usize == start
    }
}

#[cfg(all(not(any(windows, unix)), target_pointer_width = "64"))]
fn address_range_is_free(_start: usize, _bytes: usize) -> bool {
    true
}

impl Collector {
    #[cfg(test)]
    pub(crate) fn config_external_threshold_for_test(&self) -> usize {
        self.config.external_gc_threshold
    }

    /// Initializes the process-wide collector once. Repeated calls must use
    /// identical configuration. MMTk 0.33 does not support teardown/restart here.
    pub fn initialize(config: Config) -> &'static Self {
        let _init = INIT.lock();
        if let Some(gc) = GC.get() {
            assert_eq!(gc.config.heap_bytes, config.heap_bytes);
            assert_eq!(gc.config.workers, config.workers);
            assert_eq!(
                gc.config.external_gc_threshold,
                config.external_gc_threshold
            );
            return gc;
        }
        assert!(config.heap_bytes >= 8 << 20 && config.workers > 0);
        let mut builder = MMTKBuilder::new();
        assert!(builder.set_option("plan", "StickyImmix"));
        assert!(builder.set_option("full_heap_system_gc", "false"));
        // Every allocation path writes the complete Header and the payload
        // (ManagedObject / caller-initialized variable objects), so Immix need
        // not memset fresh pages and recycled lines first. That memset was a
        // third of allocation-heavy loops (it also took the first-touch faults).
        assert!(builder.set_option("immix_zero_memory", "false"));
        assert!(builder.set_option("threads", &config.workers.to_string()));
        let trigger = if config.min_heap_bytes != 0 {
            // `Collection::create_gc_trigger` builds the policy from these.
            let page = mmtk::util::constants::BYTES_IN_PAGE;
            let max_pages = config.heap_bytes / page;
            let min_pages = (config.min_heap_bytes / page).clamp(1, max_pages);
            assert!(GROWING_HEAP_BOUNDS.set((min_pages, max_pages)).is_ok());
            "Delegated".to_owned()
        } else {
            format!("FixedHeapSize:{}", config.heap_bytes)
        };
        assert!(builder.set_option("gc_trigger", &trigger));
        if config.nursery_bytes != 0 {
            assert!(builder.set_option(
                "nursery",
                &format!("Bounded:{},{}", (2usize << 20).min(config.nursery_bytes), config.nursery_bytes)
            ));
        }
        let layout = heap_layout(config.heap_bytes);
        if std::env::var_os("NAPALM_GC_LAYOUT_TRACE").is_some() {
            match &layout {
                Some(layout) => eprintln!("[napalm-gc] heap layout: space extent 2^{} from {:#x}",
                    layout.log_space_extent, layout.heap_start.as_usize()),
                None => eprintln!("[napalm-gc] heap layout: MMTk default"),
            }
        }
        if let Some(layout) = layout {
            builder.set_vm_layout(layout);
        }
        let mmtk = Box::leak(mm::mmtk_init::<Binding>(&builder));
        let collector = Self {
            mmtk,
            config,
            requested: AtomicBool::new(false),
            changed: Condvar::new(),
            world: Mutex::new(World {
                threads: Vec::new(),
                epoch: 0,
                completed: 0,
                active: false,
                started: None,
            }),
            roots: Mutex::new(Vec::new()),
            providers: Mutex::new(Vec::new()),
            weak: Mutex::new(Vec::new()),
            tracked: Mutex::new(Vec::new()),
            mature_tracked: Mutex::new(Vec::new()),
            swept_ids: Mutex::new(Vec::new()),
            mature_swept_ids: Mutex::new(Vec::new()),
            id_sweeper: OnceLock::new(),
            pending: Mutex::new(Vec::new()),
            keep_roots: Mutex::new(Vec::new()),
            keep_providers: Mutex::new(Vec::new()),
            external_at_gc: AtomicUsize::new(0),
            external_epoch: AtomicU64::new(1),
            counters: Counters::default(),
        };
        assert!(GC.set(collector).is_ok());
        let gc = GC.get().unwrap();
        mm::initialize_collection(mmtk, VMThread::UNINITIALIZED);
        gc
    }

    pub fn attach(&'static self) -> Mutator {
        let mut world = self.world.lock();
        while world.active {
            // An existing idle VM on this thread cannot poll while attach waits.
            let peer = world.threads.iter().find(|entry| {
                entry.record.owner == std::thread::current().id()
                    && entry.state == ThreadState::Running
            }).map(|entry| entry.record.clone());
            if let Some(peer) = peer {
                drop(world);
                self.wait(&peer, false);
                world = self.world.lock();
            } else {
                self.changed.wait(&mut world);
            }
        }
        let record = Arc::new(ThreadRecord {
            context: UnsafeCell::new(None),
            roots: Mutex::new(Vec::new()),
            owner: std::thread::current().id(),
            tracked: UnsafeCell::new(Vec::new()),
            ids: UnsafeCell::new(Vec::new()),
            id_cursor: UnsafeCell::new(0),
        });
        let context = mm::bind_mutator(self.mmtk, record.token());
        unsafe {
            *record.context.get() = Some(context);
        }
        let pointer = NonNull::new(unsafe { record.context_ptr() }).unwrap();
        world.threads.push(ThreadEntry {
            record: record.clone(),
            state: ThreadState::Running,
        });
        Mutator {
            gc: self,
            record,
            pointer,
            local_bytes: 0,
            local_barriers: 0,
            // Force one initial pressure check; subsequent allocations pay only
            // one epoch load until external ownership actually changes.
            seen_external_epoch: 0,
            native: Cell::new(false),
            max_non_los: self
                .mmtk
                .get_plan()
                .constraints()
                .max_non_los_default_alloc_bytes,
            _not_send: PhantomData,
        }
    }

    #[inline]
    pub fn collection_count(&self) -> u64 {
        // This counter is monotonic diagnostic/epoch state. Callers only compare
        // values; it does not publish object memory, so Acquire ordering buys no
        // correctness and is measurably more expensive on weakly ordered CPUs.
        self.counters.collections.load(Ordering::Relaxed)
    }

    pub fn statistics(&self) -> Statistics {
        let c = &self.counters;
        Statistics {
            collections: c.collections.load(Ordering::Relaxed),
            nursery_collections: c.nursery_collections.load(Ordering::Relaxed),
            full_collections: c.full_collections.load(Ordering::Relaxed),
            pause_ns: c.pause_ns.load(Ordering::Relaxed),
            rendezvous_ns: c.rendezvous_ns.load(Ordering::Relaxed),
            id_sweep_ns: c.id_sweep_ns.load(Ordering::Relaxed),
            external_bytes: c.external_bytes.load(Ordering::Relaxed),
            allocated_bytes: c.allocated_bytes.load(Ordering::Relaxed),
            barrier_slow_calls: c.barrier_slow_calls.load(Ordering::Relaxed),
            copied_bytes: c.copied_bytes.load(Ordering::Relaxed),
        }
    }

    fn wait(&self, record: &ThreadRecord, for_collection: bool) {
        let mut world = self.world.lock();
        if !for_collection && !world.active {
            return;
        }
        let target = if world.active {
            world.epoch
        } else {
            world.completed + 1
        };

        // A single OS thread may own several Interpreter instances, hence several
        // MMTk mutators. They cannot execute simultaneously (`Mutator` is !Send),
        // so when the active one parks it is both safe and necessary to park its
        // idle same-thread peers as well. Otherwise a GC requested by VM B would
        // wait forever for idle VM A on the very same blocked OS thread.
        let owner = record.owner;
        let mut parked_here = Vec::<*const ThreadRecord>::new();
        for entry in &mut world.threads {
            if entry.record.owner == owner && entry.state == ThreadState::Running {
                entry.state = ThreadState::Parked;
                parked_here.push(Arc::as_ptr(&entry.record));
            }
        }
        assert!(parked_here.iter().any(|&p| ptr::eq(p, record)));
        self.changed.notify_all();
        while world.completed < target || world.active {
            self.changed.wait(&mut world);
        }
        for entry in &mut world.threads {
            if entry.state == ThreadState::Parked
                && parked_here
                    .iter()
                    .any(|&p| ptr::eq(p, Arc::as_ptr(&entry.record)))
            {
                entry.state = ThreadState::Running;
            }
        }
    }
}

fn drain_thread_tracked(gc: &Collector, record: &ThreadRecord) {
    // SAFETY: callers either hold World with the record detached from execution,
    // or have completed the STW rendezvous. No mutator can touch this Vec then.
    let local = unsafe { &mut *record.tracked.get() };
    if local.is_empty() {
        return;
    }
    gc.tracked.lock().append(local);
}

fn drain_thread_ids(gc: &Collector, record: &ThreadRecord) {
    // SAFETY: same exclusivity argument as drain_thread_tracked.
    let ids = unsafe { &mut *record.ids.get() };
    let cursor = unsafe { &mut *record.id_cursor.get() };
    if *cursor == 0 {
        return;
    }
    gc.swept_ids.lock().extend(ids.drain(..*cursor));
    *cursor = 0;
}

/// Runtime hooks for `Descriptor::id_swept` objects.
pub struct IdSweeper {
    /// Current object address for a consumed id, or 0 while it is unpublished.
    /// The runtime may set [`ID_SWEEP_TRIVIAL`] in the result when the object
    /// owns nothing its cleanup would release and has no external bytes: a
    /// dead one is then reclaimed without reading its header or payload.
    pub resolve: fn(u32) -> usize,
    /// Returns the ids of objects whose cleanup already ran, in chunks of at
    /// most [`ID_RELEASE_CHUNK`] while their runtime entries are still cached,
    /// so it can recycle them with batched rather than per-object atomics.
    /// May be called from several sweep threads at once.
    pub release: fn(&[u32]),
}

/// Threads a sweep of `len` ids should use: one below the parallel threshold.
fn sweep_threads(len: usize) -> usize {
    if len < PARALLEL_SWEEP_MIN_IDS {
        1
    } else {
        GC.get().map_or(1, |gc| gc.config.sweep_threads.max(1)).min(len / (PARALLEL_SWEEP_MIN_IDS / 2))
    }
}

/// Fewer ids than this are swept on one thread (thread startup would dominate).
#[cfg(not(test))]
const PARALLEL_SWEEP_MIN_IDS: usize = 32 * 1024;
/// Tests exercise the parallel path with small heaps.
#[cfg(test)]
const PARALLEL_SWEEP_MIN_IDS: usize = 512;

/// Adds the elapsed time to a counter when dropped.
struct ScopeTimer<'a>(Instant, &'a AtomicU64);
impl Drop for ScopeTimer<'_> {
    fn drop(&mut self) {
        self.1.fetch_add(self.0.elapsed().as_nanos() as u64, Ordering::Relaxed);
    }
}

/// `IdSweeper::resolve` tag: the object's cleanup is a no-op and it has no
/// external bytes. Object addresses are `MAX_ALIGNMENT`-aligned, so bit 0 is free.
pub const ID_SWEEP_TRIVIAL: usize = 1;
const _: () = assert!(MAX_ALIGNMENT > ID_SWEEP_TRIVIAL);

/// Dead ids handed to `IdSweeper::release` at a time. Small enough that the
/// entries `resolve` just read are still in L1/L2 when they are released.
pub const ID_RELEASE_CHUNK: usize = 256;

/// What one sweep thread produced from its share of an id list.
#[derive(Default)]
struct IdSweepPart {
    /// Ids that stay in the swept list (young unpublished ids; mature survivors).
    kept: Vec<u32>,
    /// Young survivors, which move to the mature list.
    survivors: Vec<u32>,
    released_external: usize,
}

/// Sweeps `ids` on one thread, releasing dead ones in chunks as it goes.
/// `young` lists keep unpublished ids and move survivors out; the mature
/// list keeps survivors in place.
fn sweep_id_part(ids: &[u32], young: bool, sweeper: &IdSweeper) -> IdSweepPart {
    let mut part = IdSweepPart::default();
    let mut dead = Vec::with_capacity(ID_RELEASE_CHUNK);
    for &id in ids {
        let resolved = (sweeper.resolve)(id);
        let address = resolved & !ID_SWEEP_TRIVIAL;
        if address == 0 {
            if young {
                part.kept.push(id);
            }
            continue;
        }
        let object = unsafe { Object::from_address(address) };
        if object.0.is_reachable() {
            if young { part.survivors.push(id) } else { part.kept.push(id) }
            continue;
        }
        if resolved & ID_SWEEP_TRIVIAL == 0 {
            let header = unsafe { object.header() };
            part.released_external += header.external_bytes.load(Ordering::Relaxed);
            if let Some(cleanup) = header.descriptor.cleanup {
                unsafe { cleanup(object) };
            }
        }
        dead.push(id);
        if dead.len() >= ID_RELEASE_CHUNK {
            (sweeper.release)(&dead);
            dead.clear();
        }
    }
    if !dead.is_empty() {
        (sweeper.release)(&dead);
    }
    part
}

/// Reclaims dead id-swept objects. Unpublished ids (address 0) are kept for the
/// next collection; survivors are appended to `survivors` when provided (the
/// young list).
///
/// Large lists are split across `Config::sweep_threads` threads: per-object
/// sweeping (resolve, liveness, cleanup, release) dominates nursery pauses
/// when most objects die, and the parts are independent. Cleanups may then run
/// concurrently on different objects; payloads only share atomically counted
/// state (`Arc`, string buffers), and `release` takes its own locks.
fn sweep_ids(ids: &mut Vec<u32>, survivors: Option<&mut Vec<u32>>, sweeper: &IdSweeper) {
    let young = survivors.is_some();
    let threads = sweep_threads(ids.len());
    let parts: Vec<IdSweepPart> = if threads <= 1 {
        vec![sweep_id_part(ids, young, sweeper)]
    } else {
        let chunk = ids.len().div_ceil(threads);
        std::thread::scope(|scope| {
            let handles: Vec<_> = ids
                .chunks(chunk)
                .map(|part| scope.spawn(move || sweep_id_part(part, young, sweeper)))
                .collect();
            handles.into_iter().map(|handle| handle.join().expect("GC sweep thread panicked")).collect()
        })
    };
    ids.clear();
    let mut released_external = 0usize;
    let mut survivors = survivors;
    for part in parts {
        ids.extend_from_slice(&part.kept);
        if let Some(survivors) = survivors.as_deref_mut() {
            survivors.extend_from_slice(&part.survivors);
        }
        released_external += part.released_external;
    }
    if released_external != 0 {
        gc().counters
            .external_bytes
            .fetch_sub(released_external, Ordering::Relaxed);
    }
}

/// Number of completed collections of the process-wide collector (0 before
/// it exists). Root providers use it to scope per-epoch state.
pub fn collection_epoch() -> u64 {
    GC.get().map_or(0, |collector| collector.collection_count())
}

/// Whether the collection in progress is a nursery collection. Only valid
/// while one is running (root providers, weak processing).
pub fn current_collection_is_nursery() -> bool {
    gc().mmtk.get_plan().generational().is_some_and(|plan| plan.is_current_gc_nursery())
}

/// Set while `GrowingHeap` is settled: collections are then a full heap
/// apart, so a store into a mature object logs the object itself (see
/// `Heap::logs_owner`).
static SETTLED_HEAP: AtomicBool = AtomicBool::new(false);

#[inline(always)]
pub fn settled_heap() -> bool {
    SETTLED_HEAP.load(Ordering::Relaxed)
}

fn gc() -> &'static Collector {
    GC.get().expect("collector not initialized")
}

/// Thread-affine GC context. Dropping it detaches and flushes MMTk state.
pub struct Mutator {
    gc: &'static Collector,
    record: Arc<ThreadRecord>,
    pointer: NonNull<mmtk::Mutator<Binding>>,
    local_bytes: u64,
    local_barriers: u64,
    seen_external_epoch: u64,
    native: Cell<bool>,
    max_non_los: usize,
    _not_send: PhantomData<Rc<()>>,
}

/// VM-side metadata for MMTk's documented bump-pointer allocation fast path.
///
/// `cursor` and `limit` point directly at the current mutator's Immix
/// `BumpPointer`. They are thread-affine and remain stable for the lifetime of
/// this `Mutator`; MMTk slow paths may change the values stored in those words.
#[derive(Clone, Copy, Debug)]
pub struct FastAllocationInfo {
    pub cursor: *mut usize,
    pub limit: *mut usize,
    pub bytes: usize,
    pub alignment: usize,
}

impl Mutator {
    pub fn statistics(&self) -> Statistics {
        let mut statistics = self.gc.statistics();
        statistics.allocated_bytes = statistics.allocated_bytes.saturating_add(self.local_bytes);
        statistics.barrier_slow_calls = statistics.barrier_slow_calls.saturating_add(self.local_barriers);
        statistics
    }

    /// Checks one object's outgoing references against MMTk's valid-object
    /// metadata. This is a diagnostic, not a replacement for correct rooting.
    /// # Safety
    /// The object's descriptor and emitted slot storage must be valid. Other
    /// mutators must not resize or destroy its external buffers during checking.
    pub unsafe fn verify_object(&self, object: Object) -> Result<(), VerificationError> {
        self.check_running();

        // Do not depend on the optional `vo_bit` feature merely for diagnostics.
        // Napalm objects are allocated exclusively in MMTk spaces, so membership in
        // an MMTk space is sufficient for this inexpensive consistency check.
        if !mm::is_in_mmtk_spaces(object.0) {
            return Err(VerificationError::InvalidObject(object.address()));
        }

        let mut error = None;
        trace(object, &mut |slot| {
            let Some(target) = (slot.codec.decode)(slot.word()) else {
                return;
            };

            let valid = target != 0
                && target.is_multiple_of(ObjectReference::ALIGNMENT)
                && ObjectReference::from_raw_address(unsafe { Address::from_usize(target) })
                    .is_some_and(mm::is_in_mmtk_spaces);

            if !valid {
                error = Some(VerificationError::InvalidReference {
                    slot: slot.address,
                    target,
                });
            }
        });
        error.map_or(Ok(()), Err)
    }

    #[inline]
    fn check_running(&self) {
        assert!(!self.native.get(), "heap access in native-safe section");
    }
    #[inline]
    pub fn collection_requested(&self) -> bool {
        self.gc.requested.load(Ordering::Acquire)
    }
    #[inline]
    pub fn safepoint(&mut self) -> bool {
        self.check_running();
        if self.collection_requested() {
            self.flush_statistics();
            self.gc.wait(&self.record, false);
            true
        } else {
            false
        }
    }
    /// Waits for a collection. StickyImmix selects nursery or full-heap GC.
    pub fn collect(&mut self) {
        self.collect_kind(false);
    }
    /// Explicit full-heap collection, including unreachable mature objects.
    pub fn collect_full(&mut self) {
        self.collect_kind(true);
    }
    fn collect_kind(&mut self, full: bool) {
        self.check_running();
        self.flush_statistics();
        let counter = if full {
            &self.gc.counters.full_collections
        } else {
            &self.gc.counters.collections
        };
        let before = counter.load(Ordering::Acquire);
        loop {
            // MMTk treats "exhaustive" as a hint: a request can join an already
            // scheduled nursery GC, or return without blocking if GC is pending.
            let blocked = self.gc.mmtk.handle_user_collection_request(
                self.record.token(), true, full,
            );
            self.safepoint();
            if counter.load(Ordering::Acquire) > before {
                break;
            }
            if !blocked {
                std::thread::yield_now();
            }
        }
    }
    /// The callback may block without delaying collection.
    /// # Safety
    /// The callback must not access managed memory, alter root-provider storage,
    /// or invoke any GC/mutator API. All live managed references must be rooted.
    /// After return, reload all addresses from their roots.
    pub unsafe fn with_native<R>(&mut self, callback: impl FnOnce() -> R) -> R {
        self.safepoint();
        self.flush_statistics();
        {
            let mut world = self.gc.world.lock();
            let owner = self.record.owner;
            for entry in &mut world.threads {
                if entry.record.owner == owner && entry.state == ThreadState::Running {
                    entry.state = ThreadState::Native;
                }
            }
            self.native.set(true);
            self.gc.changed.notify_all();
        }
        struct Exit<'a>(&'a Mutator);
        impl Drop for Exit<'_> {
            fn drop(&mut self) {
                let mut world = self.0.gc.world.lock();
                while world.active {
                    self.0.gc.changed.wait(&mut world);
                }
                let owner = self.0.record.owner;
                for entry in &mut world.threads {
                    if entry.record.owner == owner && entry.state == ThreadState::Native {
                        entry.state = ThreadState::Running;
                    }
                }
                self.0.native.set(false);
                self.0.gc.changed.notify_all();
            }
        }
        let _exit = Exit(self);
        callback()
    }
    pub fn flush_statistics(&mut self) {
        self.gc
            .counters
            .allocated_bytes
            .fetch_add(std::mem::take(&mut self.local_bytes), Ordering::Relaxed);
        self.gc
            .counters
            .barrier_slow_calls
            .fetch_add(std::mem::take(&mut self.local_barriers), Ordering::Relaxed);
    }

    #[inline(always)]
    fn maybe_collect_for_external_pressure(&mut self) {
        let threshold = self.gc.config.external_gc_threshold;
        if threshold == 0 {
            return;
        }
        let epoch = self.gc.external_epoch.load(Ordering::Relaxed);
        if epoch == self.seen_external_epoch {
            return;
        }
        self.seen_external_epoch = epoch;
        let external = self.gc.counters.external_bytes.load(Ordering::Relaxed);
        let baseline = self.gc.external_at_gc.load(Ordering::Relaxed);
        if external.saturating_sub(baseline) >= threshold {
            // Native buffers can dwarf their small GC owners. Nursery-only
            // collections would never reclaim dead mature buffer owners.
            self.collect_full();
            self.seen_external_epoch = self.gc.external_epoch.load(Ordering::Relaxed);
        }
    }

    /// Return direct pointers to the default Immix allocator's current TLAB
    /// cursor and limit for a fixed-size allocation. Generated code may use
    /// these pointers for the same bump-pointer fast path implemented by
    /// `ImmixAllocator::alloc`; when the range does not fit it must fall back to
    /// the ordinary allocating helper.
    ///
    /// This intentionally uses the typed allocator API already used by
    /// `allocate_fixed_uninitialized`, rather than depending on MMTk layout
    /// offsets or `AllocatorInfo`.
    #[inline]
    pub fn fixed_fast_allocation_info<const PAYLOAD_BYTES: usize>(&mut self) -> Option<FastAllocationInfo> {
        let bytes = size_of::<Header>()
            .checked_add(PAYLOAD_BYTES)?
            .checked_add(WORD - 1)?
            & !(WORD - 1);
        if bytes > self.max_non_los
            || !MAX_ALIGNMENT.is_power_of_two()
            || <Binding as vm::VMBinding>::ALIGNMENT_VALUE != 0
            || <Binding as vm::VMBinding>::USE_ALLOCATION_OFFSET
        {
            return None;
        }

        let context = unsafe { self.pointer.as_mut() };
        let allocator = unsafe {
            context.allocator_impl_mut_for_semantic::<ImmixAllocator<Binding>>(
                AllocationSemantics::Default,
            )
        };

        // MMTk's Address is repr(transparent) over usize and BumpPointer keeps
        // cursor/limit as stable fields in the thread-affine Immix allocator.
        debug_assert_eq!(size_of::<Address>(), size_of::<usize>());
        debug_assert_eq!(align_of::<Address>(), align_of::<usize>());
        let cursor = std::ptr::addr_of_mut!(allocator.bump_pointer.cursor).cast::<usize>();
        let limit = std::ptr::addr_of_mut!(allocator.bump_pointer.limit).cast::<usize>();

        Some(FastAllocationInfo {
            cursor,
            limit,
            bytes,
            alignment: MAX_ALIGNMENT,
        })
    }

    /// Reserve a fixed-size object range like the TLAB fast path, refilling the
    /// TLAB from the Immix space when needed, but never reaching a safepoint:
    /// `None` when the space cannot satisfy it without a collection (or the
    /// object is too large for the fixed path). Complete it with
    /// `finish_fast_fixed_uninitialized`. Native code with unrooted live values
    /// (JIT allocation slow paths) uses this before falling back to the VM.
    pub fn reserve_fixed_without_safepoint<const PAYLOAD_BYTES: usize>(&mut self) -> Option<usize> {
        use mmtk::util::alloc::{AllocationOptions, Allocator};
        self.check_running();
        let bytes = size_of::<Header>()
            .checked_add(PAYLOAD_BYTES)?
            .checked_add(WORD - 1)?
            & !(WORD - 1);
        if bytes > self.max_non_los {
            return None;
        }
        let context = unsafe { self.pointer.as_mut() };
        let allocator = unsafe {
            context.allocator_impl_mut_for_semantic::<ImmixAllocator<Binding>>(AllocationSemantics::Default)
        };
        let address = allocator.alloc_with_options(bytes, MAX_ALIGNMENT, 0, AllocationOptions {
            allow_overcommit: false,
            at_safepoint: false,
            allow_oom_call: false,
        });
        (!address.is_zero()).then(|| address.as_usize())
    }

    /// Complete a fixed-size allocation whose raw address has already been
    /// reserved by generated code from this mutator's Immix TLAB. This function
    /// performs no allocation and no safepoint.
    ///
    /// # Safety
    /// `address` must be the exact aligned object start reserved from this
    /// mutator's current default Immix bump pointer, and the caller must reserve
    /// exactly the byte count returned by `fixed_fast_allocation_info`. No
    /// safepoint may occur between advancing the cursor and this call.
    #[inline(always)]
    pub unsafe fn finish_fast_fixed_uninitialized<const PAYLOAD_BYTES: usize>(
        &mut self,
        descriptor: &'static Descriptor,
        address: usize,
    ) -> Object {
        self.check_running();
        let bytes = size_of::<Header>()
            .checked_add(PAYLOAD_BYTES)
            .and_then(|n| n.checked_add(WORD - 1))
            .expect("allocation size overflow")
            & !(WORD - 1);
        debug_assert!(bytes <= self.max_non_los);
        debug_assert!(address != 0);
        debug_assert!(address.is_multiple_of(MAX_ALIGNMENT));

        let raw = unsafe { Address::from_usize(address) };
        let object = Object(
            ObjectReference::from_raw_address(raw).expect("null fast-path allocation"),
        );
        unsafe { ptr::write(raw.to_mut_ptr::<Header>(), new_header(descriptor, bytes, PAYLOAD_BYTES)) };

        // The fast path is the default (Immix) allocator's bump pointer, whose
        // post-alloc hook is empty unless MMTk keeps valid-object bits.
        if !mm::IMMIX_POST_ALLOC_IS_NOOP {
            let context = unsafe { self.pointer.as_mut() };
            mm::post_alloc(context, object.0, bytes, AllocationSemantics::Default);
        }
        if (descriptor.cleanup.is_some() && !descriptor.id_swept) || descriptor.finalizer.is_some() {
            unsafe { &mut *self.record.tracked.get() }.push(Tracked {
                object,
                finalized: false,
            });
        }
        self.local_bytes = self.local_bytes.saturating_add(bytes as u64);
        object
    }

    /// Allocates a zeroed payload and publishes a fully initialized header.
    /// # Safety
    /// All existing live objects must be rooted before this call. Custom layouts
    /// must tolerate a zeroed payload until initialization finishes. Initialize
    /// any external Rust resources without a safepoint and before publishing
    /// the object. Root the result before another allocating operation.
    pub unsafe fn allocate(
        &mut self,
        descriptor: &'static Descriptor,
        payload_bytes: usize,
    ) -> Object {
        unsafe { self.allocate_impl::<true>(descriptor, payload_bytes) }
    }

    /// Allocate a payload that the caller completely initializes immediately.
    /// # Safety
    /// The caller must initialize every field read by tracing/cleanup before
    /// any safepoint or publication. Other requirements match `allocate`.
    pub unsafe fn allocate_uninitialized(
        &mut self,
        descriptor: &'static Descriptor,
        payload_bytes: usize,
    ) -> Object {
        unsafe { self.allocate_impl::<false>(descriptor, payload_bytes) }
    }

    /// Fixed-size, uninitialized allocation fast path for VM payloads whose
    /// descriptor/layout and payload size are compile-time constants.
    ///
    /// This keeps the same MMTk allocation/post-allocation protocol as
    /// `allocate_uninitialized`, but removes repeated runtime layout validation,
    /// LOS selection and size arithmetic from the hot path. The concrete Immix
    /// allocator still owns its bump-pointer/hole slow paths.
    ///
    /// # Safety
    /// `PAYLOAD_BYTES` must exactly match the initialized payload type and the
    /// descriptor must be valid for that payload. All existing live references
    /// must already be rooted. The caller must fully initialize the payload before
    /// any further safepoint or publication.
    #[inline(always)]
    pub unsafe fn allocate_fixed_uninitialized<const PAYLOAD_BYTES: usize>(
        &mut self,
        descriptor: &'static Descriptor,
    ) -> Object {
        self.safepoint();
        self.maybe_collect_for_external_pressure();

        let bytes = size_of::<Header>()
            .checked_add(PAYLOAD_BYTES)
            .and_then(|n| n.checked_add(WORD - 1))
            .expect("allocation size overflow")
            & !(WORD - 1);

        // The fixed path is intended for compact VM objects. Keep correctness if
        // a caller instantiates it for a payload that crosses the LOS threshold.
        if bytes > self.max_non_los {
            return unsafe { self.allocate_impl::<false>(descriptor, PAYLOAD_BYTES) };
        }

        #[cfg(debug_assertions)]
        match &descriptor.trace {
            TraceLayout::Fields(fields) => {
                for field in *fields {
                    debug_assert!(field.offset.is_multiple_of(WORD));
                    debug_assert!(
                        field
                            .offset
                            .checked_add(WORD)
                            .is_some_and(|n| n <= PAYLOAD_BYTES)
                    );
                }
            }
            TraceLayout::Words { offset, .. } => {
                debug_assert!(offset.is_multiple_of(WORD) && *offset <= PAYLOAD_BYTES);
                debug_assert!((PAYLOAD_BYTES - offset).is_multiple_of(WORD));
            }
            _ => {}
        }

        let context = unsafe { self.pointer.as_mut() };
        let address = unsafe {
            context
                .allocator_impl_mut_for_semantic::<ImmixAllocator<Binding>>(
                    AllocationSemantics::Default,
                )
                .alloc(bytes, MAX_ALIGNMENT, 0)
        };
        debug_assert!(!address.is_zero(), "MMTk returned a null allocation");
        let object = Object(ObjectReference::from_raw_address(address).unwrap());
        unsafe { ptr::write(address.to_mut_ptr::<Header>(), new_header(descriptor, bytes, PAYLOAD_BYTES)) };
        if !mm::IMMIX_POST_ALLOC_IS_NOOP {
            mm::post_alloc(context, object.0, bytes, AllocationSemantics::Default);
        }
        if (descriptor.cleanup.is_some() && !descriptor.id_swept) || descriptor.finalizer.is_some() {
            // SAFETY: only this thread mutates its record while Running. GC
            // drains the vector only after all Running mutators have parked.
            unsafe { &mut *self.record.tracked.get() }.push(Tracked {
                object,
                finalized: false,
            });
        }
        self.local_bytes = self.local_bytes.saturating_add(bytes as u64);
        object
    }

    #[inline(always)]
    unsafe fn allocate_impl<const ZERO: bool>(
        &mut self,
        descriptor: &'static Descriptor,
        payload_bytes: usize,
    ) -> Object {
        self.safepoint();
        self.maybe_collect_for_external_pressure();
        match &descriptor.trace {
            TraceLayout::Fields(fields) => {
                for field in *fields {
                    assert!(field.offset.is_multiple_of(WORD));
                    assert!(
                        field
                            .offset
                            .checked_add(WORD)
                            .is_some_and(|n| n <= payload_bytes)
                    );
                }
            }
            TraceLayout::Words { offset, .. } => {
                assert!(offset.is_multiple_of(WORD) && *offset <= payload_bytes);
                assert!((payload_bytes - offset).is_multiple_of(WORD));
            }
            _ => {}
        }
        let bytes = size_of::<Header>()
            .checked_add(payload_bytes)
            .and_then(|n| n.checked_add(WORD - 1))
            .expect("allocation size overflow")
            & !(WORD - 1);
        assert!(bytes <= isize::MAX as usize);
        let semantics = if bytes > self.max_non_los {
            AllocationSemantics::Los
        } else {
            AllocationSemantics::Default
        };
        let context = unsafe { self.pointer.as_mut() };
        // Statically select the Immix allocator. Its real bump-pointer fast
        // path and hole/overflow slow paths retain all MMTk invariants.
        let address = if semantics == AllocationSemantics::Default {
            unsafe { context.allocator_impl_mut_for_semantic::<ImmixAllocator<Binding>>(semantics) }
                .alloc(bytes, MAX_ALIGNMENT, 0)
        } else {
            mm::alloc(context, bytes, MAX_ALIGNMENT, 0, semantics)
        };
        assert!(!address.is_zero(), "MMTk returned a null allocation");
        let object = Object(ObjectReference::from_raw_address(address).unwrap());
        unsafe {
            if ZERO { ptr::write_bytes(address.to_mut_ptr::<u8>(), 0, bytes); }
            ptr::write(address.to_mut_ptr::<Header>(), new_header(descriptor, bytes, payload_bytes));
        }
        mm::post_alloc(context, object.0, bytes, semantics);
        if (descriptor.cleanup.is_some() && !descriptor.id_swept) || descriptor.finalizer.is_some() {
            // SAFETY: only this thread mutates its record while Running. GC
            // drains the vector only after all Running mutators have parked.
            unsafe { &mut *self.record.tracked.get() }.push(Tracked {
                object,
                finalized: false,
            });
        }
        self.local_bytes = self.local_bytes.saturating_add(bytes as u64);
        object
    }

    /// Stores an encoded word and runs the StickyImmix object barrier.
    /// # Safety
    /// `owner` is the current live owner of `slot`; every decoded reference is
    /// live. No GC may intervene between obtaining these addresses and calling
    /// this method. Mutator-to-mutator publication needs separate synchronization.
    #[inline]
    pub unsafe fn write(&mut self, owner: Object, slot: Slot, value: usize) {
        self.check_running();
        slot.atomic().store(value, Ordering::Relaxed);
        // StickyImmix uses an object-remembering POST barrier. Its pre-barrier
        // is empty. Preserve the plan's atomic unlog-bit test and claim logic.
        if Model::GLOBAL_LOG_BIT_SPEC
            .as_spec()
            .load_atomic::<Binding, u8>(owner.0, None, Ordering::SeqCst)
            != 0
        {
            self.local_barriers = self.local_barriers.saturating_add(1);
            unsafe { self.pointer.as_mut() }
                .barrier
                .object_reference_write_slow(owner.0, slot, slot.decode(value));
        }
    }

    /// Number of completed collections. It only changes across a safepoint, so
    /// a mutator can tag per-epoch state (e.g. remembered handles) with it.
    #[inline]
    pub fn collection_epoch(&self) -> u64 {
        self.gc.collection_count()
    }

    /// Whether `object` still carries StickyImmix's unlog bit, i.e. it is a
    /// mature object that has not been logged this epoch. Young objects (the
    /// Immix space is mixed-age: allocation leaves the bit clear, surviving a
    /// trace sets it) and mature objects already in the modified buffer report
    /// false; pre-tenured spaces allocate with the bit set.
    ///
    /// # Safety
    /// `object` must be a live object of this heap.
    #[inline]
    pub unsafe fn is_unlogged(&self, object: Object) -> bool {
        Model::GLOBAL_LOG_BIT_SPEC
            .as_spec()
            .load_atomic::<Binding, u8>(object.0, None, Ordering::SeqCst)
            != 0
    }

    /// Marks `owner` as probably modified. This is the cheapest correct barrier
    /// for runtimes that use an indirection/handle table and therefore cannot
    /// expose the language field itself as an MMTk slot. StickyImmix uses an
    /// object remembered set, so the slow path only needs to log the source
    /// object once per collection epoch.
    ///
    /// # Safety
    /// `owner` must be the current live object whose outgoing references are
    /// about to change. Call this before the mutation and do not safepoint between
    /// this call and the stores it covers.
    #[inline]
    pub unsafe fn probable_write(&mut self, owner: Object) {
        self.check_running();
        if Model::GLOBAL_LOG_BIT_SPEC
            .as_spec()
            .load_atomic::<Binding, u8>(owner.0, None, Ordering::SeqCst)
            != 0
        {
            self.local_barriers = self.local_barriers.saturating_add(1);
            // MMTk 0.33's probable-write hook enqueues without claiming the
            // unlog bit, producing duplicates on every stack/register boundary.
            // StickyImmix's claiming post-barrier ignores slot and target; the
            // reserved atomic forwarding word supplies an unused stable slot.
            unsafe { self.pointer.as_mut() }
                .barrier
                .object_reference_write_slow(
                    owner.0,
                    Slot { address: owner.address(), codec: &RAW_CODEC },
                    None,
                );
        }
    }

    /// Bulk reference copy with overlap handling and MMTk's region barrier.
    /// # Safety
    /// Both regions and owners must remain live and stable; the destination must
    /// enumerate these slots in its tracing descriptor.
    pub unsafe fn copy_references(&mut self, source: ReferenceSlice, target: ReferenceSlice) {
        self.check_running();
        unsafe { self.pointer.as_mut() }
            .barrier
            .memory_region_copy(source, target);
    }

    /// Installs the process-wide hooks for `Descriptor::id_swept` objects.
    /// Repeated calls must pass the same hooks.
    pub fn set_id_sweeper(&self, sweeper: IdSweeper) {
        let _ = self.gc.id_sweeper.set(sweeper);
    }

    /// Hands out the next cached id. Consumption is recorded by the cursor
    /// itself, so allocation does no per-object registration.
    #[inline(always)]
    pub fn take_logged_id(&mut self) -> Option<u32> {
        // SAFETY: only the owning Running mutator touches its id log.
        let ids = unsafe { &*self.record.ids.get() };
        let cursor = unsafe { &mut *self.record.id_cursor.get() };
        let id = *ids.get(*cursor)?;
        *cursor += 1;
        Some(id)
    }

    /// Appends ids to this thread's cache. Each must be exclusively owned by the
    /// caller and be consumed through `take_logged_id` by an `id_swept` object.
    pub fn log_ids(&mut self, ids: impl IntoIterator<Item = u32>) {
        unsafe { &mut *self.record.ids.get() }.extend(ids);
    }

    /// Removes the ids that were cached but never handed out.
    pub fn take_unconsumed_ids(&mut self) -> Vec<u32> {
        let ids = unsafe { &mut *self.record.ids.get() };
        let cursor = unsafe { *self.record.id_cursor.get() };
        ids.split_off(cursor)
    }

    /// Updates external-memory accounting for a tracked native-resource owner.
    /// # Safety
    /// The object must be live and have a cleanup callback. `bytes` must reflect
    /// its current external ownership; synchronize concurrent resizing yourself.
    pub unsafe fn set_external_bytes(&mut self, object: Object, bytes: usize) {
        self.check_running();
        let header = unsafe { object.header() };
        assert!(
            header.descriptor.cleanup.is_some(),
            "external owner needs cleanup"
        );
        let old = header.external_bytes.swap(bytes, Ordering::Relaxed);
        if bytes >= old {
            self.gc
                .counters
                .external_bytes
                .fetch_add(bytes - old, Ordering::Relaxed);
        } else {
            self.gc
                .counters
                .external_bytes
                .fetch_sub(old - bytes, Ordering::Relaxed);
        }
        if bytes != old {
            self.gc.external_epoch.fetch_add(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Mutator {
    fn drop(&mut self) {
        self.check_running();
        self.flush_statistics();
        let mut world = self.gc.world.lock();
        while world.active {
            drop(world);
            self.gc.wait(&self.record, false);
            world = self.gc.world.lock();
        }
        // Holding World prevents a new rendezvous from taking a stale snapshot.
        let index = world
            .threads
            .iter()
            .position(|e| Arc::ptr_eq(&e.record, &self.record))
            .unwrap();
        // Preserve any root frames that outlive the attached thread.
        self.gc
            .roots
            .lock()
            .extend(self.record.roots.lock().drain(..));
        drain_thread_tracked(self.gc, &self.record);
        drain_thread_ids(self.gc, &self.record);
        unsafe {
            mm::destroy_mutator(self.pointer.as_mut());
            (*self.record.context.get()).take();
        }
        world.threads.swap_remove(index);
        self.gc.changed.notify_all();
    }
}

struct RootStorage {
    words: Box<[AtomicUsize]>,
}
impl RootStorage {
    fn new(count: usize) -> Arc<Self> {
        Arc::new(Self {
            words: (0..count).map(|_| AtomicUsize::new(0)).collect(),
        })
    }
}

/// Owned, stable, precise root slots. Moving the frame does not move its slots.
/// Frame access requires an active mutator; the frame itself is thread-affine.
pub struct RootFrame {
    storage: Arc<RootStorage>,
    _not_send: PhantomData<Rc<()>>,
}
impl RootFrame {
    pub fn len(&self) -> usize {
        self.storage.words.len()
    }
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    pub fn get(&self, mutator: &Mutator, index: usize) -> Option<Object> {
        mutator.check_running();
        let word = self.storage.words[index].load(Ordering::Relaxed);
        if word == 0 {
            None
        } else {
            Some(unsafe { Object::from_address(word) })
        }
    }
    /// # Safety
    /// `object` must be live at its current address. This operation has no
    /// safepoint, so rooting a just-allocated object is permitted.
    pub unsafe fn set(&self, mutator: &Mutator, index: usize, object: Option<Object>) {
        mutator.check_running();
        self.storage.words[index].store(object.map_or(0, Object::address), Ordering::Relaxed);
    }
    pub fn clear(&self, mutator: &Mutator, index: usize) {
        mutator.check_running();
        self.storage.words[index].store(0, Ordering::Relaxed);
    }
}

/// Sendable strong handle. Read it through an attached mutator and reload after GC.
#[derive(Clone)]
pub struct GlobalRoot {
    storage: Arc<RootStorage>,
}
impl GlobalRoot {
    pub fn get(&self, mutator: &Mutator) -> Object {
        mutator.check_running();
        unsafe { Object::from_address(self.storage.words[0].load(Ordering::Relaxed)) }
    }
}

/// A weak handle is cleared only after the referent is collected. Nursery
/// collections may retain unreachable mature objects until a full collection.
#[derive(Clone)]
pub struct WeakRoot {
    cell: Arc<AtomicUsize>,
}
impl WeakRoot {
    pub fn upgrade(&self, mutator: &mut Mutator) -> Option<RootFrame> {
        mutator.check_running();
        let address = self.cell.load(Ordering::Relaxed);
        if address == 0 {
            None
        } else {
            Some(unsafe { mutator.root(Object::from_address(address)) })
        }
    }
}

/// Implementors publish roots from globals, JIT stack maps or external modules.
/// Providers may be called repeatedly and must not allocate GC objects or panic.
/// Their destructor may run on a GC worker during pause completion; it must not
/// call collector APIs or wait for mutators to resume.
/// # Safety
/// Emitted slots must remain valid and stable throughout the collection, must
/// follow Slot's atomic/codec contracts, and must include all live strong roots.
/// Any mutating thread must participate in this collector's safepoint protocol.
pub unsafe trait RootProvider: Send + Sync + 'static {
    fn visit(&self, visitor: &mut RootVisitor<'_>);
}
pub struct RootRegistration {
    _provider: Arc<dyn RootProvider>,
}
pub struct RootVisitor<'a> {
    slots: &'a mut Vec<Slot>,
}
impl RootVisitor<'_> {
    pub fn slot(&mut self, slot: Slot) {
        self.slots.push(slot);
    }
}

impl Mutator {
    pub fn roots(&mut self, count: usize) -> RootFrame {
        self.check_running();
        let storage = RootStorage::new(count);
        self.record.roots.lock().push(Arc::downgrade(&storage));
        RootFrame {
            storage,
            _not_send: PhantomData,
        }
    }
    /// # Safety
    /// The object must be live at its current address.
    pub unsafe fn root(&mut self, object: Object) -> RootFrame {
        let root = self.roots(1);
        unsafe {
            root.set(self, 0, Some(object));
        }
        root
    }
    /// # Safety
    /// The object must be live at its current address.
    pub unsafe fn global_root(&mut self, object: Object) -> GlobalRoot {
        self.check_running();
        let storage = RootStorage::new(1);
        storage.words[0].store(object.address(), Ordering::Relaxed);
        self.gc.roots.lock().push(Arc::downgrade(&storage));
        GlobalRoot { storage }
    }
    /// # Safety
    /// The object must be live at its current address.
    pub unsafe fn downgrade(&mut self, object: Object) -> WeakRoot {
        self.check_running();
        let cell = Arc::new(AtomicUsize::new(object.address()));
        self.gc.weak.lock().push(Arc::downgrade(&cell));
        WeakRoot { cell }
    }
    pub fn register_roots(&self, provider: Arc<dyn RootProvider>) -> RootRegistration {
        self.check_running();
        self.gc.providers.lock().push(Arc::downgrade(&provider));
        RootRegistration {
            _provider: provider,
        }
    }

    /// Executes up to `limit` deferred finalizers. Finalizer arguments stay
    /// rooted during nested allocations/collections. A panicking finalizer is
    /// not retried. Native cleanup remains deferred until actual reclamation.
    pub fn run_finalizers(&mut self, limit: usize) -> usize {
        self.check_running();
        let mut done = 0;
        while done < limit {
            let Some(storage) = self.gc.pending.lock().pop() else {
                break;
            };
            let frame = RootFrame {
                storage,
                _not_send: PhantomData,
            };
            let object = frame.get(self, 0).unwrap();
            let callback = unsafe { object.header().descriptor.finalizer }.unwrap();
            callback(self, &frame);
            done += 1;
        }
        done
    }
}

fn emit_storage(factory: &mut impl RootsWorkFactory<Slot>, storage: Arc<RootStorage>) {
    let mut slots = Vec::with_capacity(ROOT_BATCH);
    for word in &storage.words {
        slots.push(unsafe { Slot::from_ptr(word, &RAW_CODEC) });
        if slots.len() == ROOT_BATCH {
            factory.create_process_roots_work(std::mem::replace(
                &mut slots,
                Vec::with_capacity(ROOT_BATCH),
            ));
        }
    }
    if !slots.is_empty() {
        factory.create_process_roots_work(slots);
    }

    // Queued work contains raw slot addresses. Keep storage alive even if the
    // last public handle is dropped by a native-safe/unattached thread.
    gc().keep_roots.lock().push(storage);
}
fn emit_registry(
    factory: &mut impl RootsWorkFactory<Slot>,
    registry: &Mutex<Vec<Weak<RootStorage>>>,
) {
    registry.lock().retain(|weak| {
        if let Some(storage) = weak.upgrade() {
            emit_storage(factory, storage);
            true
        } else {
            false
        }
    });
}

#[derive(Default)]
pub struct Binding;
pub struct Model;
pub struct Scanning;
pub struct Collection;
pub struct ActivePlan;
pub struct References;

impl vm::VMBinding for Binding {
    type VMObjectModel = Model;
    type VMScanning = Scanning;
    type VMCollection = Collection;
    type VMActivePlan = ActivePlan;
    type VMReferenceGlue = References;
    type VMSlot = Slot;
    type VMMemorySlice = ReferenceSlice;
    const MIN_ALIGNMENT: usize = WORD;
    const MAX_ALIGNMENT: usize = MAX_ALIGNMENT;
    // Precise descriptor tracing never reads alignment gaps. MMTk's default
    // debug fill (0xab) otherwise disables fixed_fast_allocation_info entirely.
    const ALIGNMENT_VALUE: u8 = 0;
    const USE_ALLOCATION_OFFSET: bool = false;
    const ALLOC_END_ALIGNMENT: usize = WORD;
}

impl ObjectModel<Binding> for Model {
    const GLOBAL_LOG_BIT_SPEC: vm::VMGlobalLogBitSpec = vm::VMGlobalLogBitSpec::side_first();
    const GLOBAL_FIELD_UNLOG_BIT_SPEC: vm::VMGlobalFieldUnlogBitSpec =
        vm::VMGlobalFieldUnlogBitSpec::side_after(Self::GLOBAL_LOG_BIT_SPEC.as_spec());
    const LOCAL_FORWARDING_POINTER_SPEC: vm::VMLocalForwardingPointerSpec =
        vm::VMLocalForwardingPointerSpec::in_header(0);
    const LOCAL_FORWARDING_BITS_SPEC: vm::VMLocalForwardingBitsSpec =
        vm::VMLocalForwardingBitsSpec::side_first();
    const LOCAL_MARK_BIT_SPEC: vm::VMLocalMarkBitSpec =
        vm::VMLocalMarkBitSpec::side_after(Self::LOCAL_FORWARDING_BITS_SPEC.as_spec());
    const LOCAL_LOS_MARK_NURSERY_SPEC: vm::VMLocalLOSMarkNurserySpec =
        vm::VMLocalLOSMarkNurserySpec::side_after(Self::LOCAL_MARK_BIT_SPEC.as_spec());
    const OBJECT_REF_OFFSET_LOWER_BOUND: isize = 0;
    const UNIFIED_OBJECT_REFERENCE_ADDRESS: bool = true;

    fn copy(
        from: ObjectReference,
        semantics: CopySemantics,
        context: &mut GCWorkerCopyContext<Binding>,
    ) -> ObjectReference {
        let bytes = Self::get_current_size(from);
        let destination = context.alloc_copy(from, bytes, MAX_ALIGNMENT, 0, semantics);
        let to = Self::get_reference_when_copied_to(from, destination);
        Self::copy_to(from, to, destination);
        context.post_copy(to, bytes, semantics);
        gc().counters
            .copied_bytes
            .fetch_add(bytes as u64, Ordering::Relaxed);
        to
    }

    fn try_copy(
        from: ObjectReference,
        semantics: CopySemantics,
        context: &mut GCWorkerCopyContext<Binding>,
    ) -> Option<ObjectReference> {
        // Immix claims the forwarding bits before entering this callback, so
        // only the winning GC worker copies this object.
        Some(Self::copy(from, semantics, context))
    }

    fn copy_to(from: ObjectReference, to: ObjectReference, region: Address) -> Address {
        let bytes = Self::get_current_size(from);
        // Forwarding is claimed by MMTk. The reserved forwarding word may be
        // concurrently inspected, so never copy it as ordinary payload bytes.
        unsafe {
            ptr::write(region.to_mut_ptr::<AtomicUsize>(), AtomicUsize::new(0));
            ptr::copy_nonoverlapping(
                (from.to_raw_address() + WORD).to_ptr::<u8>(),
                (region + WORD).to_mut_ptr::<u8>(),
                bytes - WORD,
            );
            if let Some(callback) = Object(to).header().descriptor.after_move {
                callback(Object(to));
            }
        }
        region + bytes
    }
    fn get_reference_when_copied_to(_from: ObjectReference, to: Address) -> ObjectReference {
        ObjectReference::from_raw_address(to).expect("null copy destination")
    }
    fn get_current_size(object: ObjectReference) -> usize {
        unsafe { Object(object).header().bytes }
    }
    fn get_size_when_copied(object: ObjectReference) -> usize {
        Self::get_current_size(object)
    }
    fn get_align_when_copied(_object: ObjectReference) -> usize {
        MAX_ALIGNMENT
    }
    fn get_align_offset_when_copied(_object: ObjectReference) -> usize {
        0
    }
    fn get_type_descriptor(_object: ObjectReference) -> &'static [i8] {
        &[0]
    }
    fn ref_to_object_start(object: ObjectReference) -> Address {
        object.to_raw_address()
    }
    fn ref_to_header(object: ObjectReference) -> Address {
        object.to_raw_address()
    }
    fn dump_object(object: ObjectReference) {
        let header = unsafe { Object(object).header() };
        eprintln!(
            "{} @ {:?}: {} bytes",
            header.descriptor.name, object, header.bytes
        );
    }
}

impl vm::Scanning<Binding> for Scanning {
    fn scan_object(
        _tls: VMWorkerThread,
        object: ObjectReference,
        visitor: &mut impl vm::SlotVisitor<Slot>,
    ) {
        trace(Object(object), &mut |slot| visitor.visit_slot(slot));
    }
    fn scan_roots_in_mutator_thread(
        _tls: VMWorkerThread,
        mutator: &'static mut mmtk::Mutator<Binding>,
        mut factory: impl RootsWorkFactory<Slot>,
    ) {
        let record = unsafe { record_from_token(mutator.mutator_tls) };
        emit_registry(&mut factory, &record.roots);
    }
    fn scan_vm_specific_roots(_tls: VMWorkerThread, mut factory: impl RootsWorkFactory<Slot>) {
        emit_registry(&mut factory, &gc().roots);
        gc().providers.lock().retain(|weak| {
            if let Some(provider) = weak.upgrade() {
                let mut slots = Vec::new();
                provider.visit(&mut RootVisitor { slots: &mut slots });
                if !slots.is_empty() {
                    factory.create_process_roots_work(slots);
                }
                gc().keep_providers.lock().push(provider);
                true
            } else {
                false
            }
        });
    }
    fn notify_initial_thread_scan_complete(_partial: bool, _tls: VMWorkerThread) {}
    fn supports_return_barrier() -> bool {
        false
    }
    fn prepare_for_roots_re_scanning() {}

    fn process_weak_refs(
        worker: &mut mmtk::scheduler::GCWorker<Binding>,
        context: impl ObjectTracerContext<Binding>,
    ) -> bool {
        let mut tracked = gc().tracked.lock();
        if !gc().mmtk.get_plan().generational().unwrap().is_current_gc_nursery() {
            tracked.append(&mut gc().mature_tracked.lock());
        }
        let mut discovered = Vec::new();
        for entry in tracked.iter_mut() {
            if !entry.object.0.is_reachable()
                && !entry.finalized
                && unsafe { entry.object.header().descriptor.finalizer.is_some() }
            {
                entry.finalized = true;
                discovered.push(entry as *mut Tracked);
            }
        }
        if !discovered.is_empty() {
            context.with_tracer(worker, |tracer| {
                for entry in discovered {
                    let entry = unsafe { &mut *entry };
                    entry.object = Object(tracer.trace_object(entry.object.0));
                    let storage = RootStorage::new(1);
                    storage.words[0].store(entry.object.address(), Ordering::Relaxed);
                    gc().roots.lock().push(Arc::downgrade(&storage));
                    gc().pending.lock().push(storage);
                }
            });
            // Finish tracing finalizer reachability before clearing weak handles
            // or releasing native resources owned by their descendants.
            return true;
        }
        tracked.retain_mut(|entry| {
            if entry.object.0.is_reachable() {
                entry.object = Object(
                    entry
                        .object
                        .0
                        .get_forwarded_object()
                        .unwrap_or(entry.object.0),
                );
                true
            } else {
                let header = unsafe { entry.object.header() };
                // Finalizable id-swept objects are only tracked for their
                // finalizer; the id sweep owns their cleanup and accounting.
                if header.descriptor.id_swept {
                    return false;
                }
                let external = header.external_bytes.load(Ordering::Relaxed);
                if let Some(cleanup) = header.descriptor.cleanup {
                    unsafe {
                        cleanup(entry.object);
                    }
                }
                gc().counters
                    .external_bytes
                    .fetch_sub(external, Ordering::Relaxed);
                false
            }
        });
        // Surviving nursery objects are now mature. Do not walk every live
        // native-resource owner again on the next nursery collection.
        gc().mature_tracked.lock().append(&mut tracked);
        drop(tracked);
        if let Some(sweeper) = gc().id_sweeper.get() {
            let started = Instant::now();
            let _account = ScopeTimer(started, &gc().counters.id_sweep_ns);
            let mut mature = gc().mature_swept_ids.lock();
            if !gc().mmtk.get_plan().generational().unwrap().is_current_gc_nursery() {
                sweep_ids(&mut mature, None, sweeper);
            }
            let mut young = gc().swept_ids.lock();
            let (allocated, mature_before) = (young.len(), mature.len());
            sweep_ids(&mut young, Some(&mut mature), sweeper);
            // Ids left in the young list were reserved but not published yet.
            gc().counters.last_young.store(allocated - young.len(), Ordering::Relaxed);
            gc().counters.last_survivors.store(mature.len() - mature_before, Ordering::Relaxed);
        }
        gc().weak.lock().retain(|weak| {
            if let Some(cell) = weak.upgrade() {
                let address = cell.load(Ordering::Relaxed);
                if address != 0 {
                    let object = unsafe { Object::from_address(address) }.0;
                    let address = if object.is_reachable() {
                        object
                            .get_forwarded_object()
                            .unwrap_or(object)
                            .to_raw_address()
                            .as_usize()
                    } else {
                        0
                    };
                    cell.store(address, Ordering::Relaxed);
                }
                true
            } else {
                false
            }
        });
        false
    }
}

unsafe fn record_from_token(token: VMMutatorThread) -> &'static ThreadRecord {
    assert!(!token.0.0.is_null());
    unsafe { &*token.0.0.to_address().to_ptr::<ThreadRecord>() }
}

/// `(min, max)` pages of the growing heap, set before MMTk starts.
static GROWING_HEAP_BOUNDS: OnceLock<(usize, usize)> = OnceLock::new();

/// Heap sizing for `Config::min_heap_bytes != 0`.
///
/// A collection that finds its nursery mostly alive costs time the program
/// would not have spent with a heap large enough never to collect: tracing an
/// object costs about a fifth of creating it, and copying it four times that.
/// A collection that finds it mostly dead costs almost nothing, and lets the
/// same memory be reused. So the policy collects early and often only while
/// that is free, and otherwise behaves like the fixed heap it replaces:
///
/// - **Probe.** The first collection comes after `PROBE_BYTES` and marks in
///   place. What it finds decides the mode.
/// - **Small.** While less than 1/16 of the nursery survives, the nursery
///   stays small: it doubles from the probe size up to `min_pages`, and the
///   heap limit is what survived plus that nursery. A program that mostly
///   produces garbage then runs in a few tens of megabytes.
/// - **Settled.** As soon as more survives, the limit becomes `settled_pages`
///   (the former fixed heap) and nothing is collected until it is full, as
///   before. The limit grows only when a full collection leaves the heap
///   more than three quarters live, to twice the live size: where the fixed
///   heap ran out. A collection there that finds less than 1/64 alive returns
///   to the small mode, twice at most.
struct GrowingHeap {
    /// Nursery of the small mode once it has grown.
    min_pages: usize,
    /// Heap of the settled mode until the live heap outgrows it.
    settled_pages: usize,
    max_pages: usize,
    /// Heap limit MMTk sees.
    current_pages: AtomicUsize,
    mode: std::sync::atomic::AtomicU8,
    /// Nursery of the small mode.
    nursery_pages: AtomicUsize,
    /// Small mode: reserved pages at which the next collection is a full one.
    full_threshold: AtomicUsize,
    /// Settled mode: the limit set by the last full collection.
    settled_limit: AtomicUsize,
    /// Returns from the settled to the small mode so far.
    returns: std::sync::atomic::AtomicU8,
    /// Reserved pages when the last collection ended.
    end_reserved: AtomicUsize,
    /// Pages of allocation requests that failed and started the collection.
    pending_pages: AtomicUsize,
}

const HEAP_PROBE: u8 = 0;
const HEAP_SMALL: u8 = 1;
const HEAP_SETTLED: u8 = 2;

/// Allocation before the first collection (the probe).
const PROBE_BYTES: usize = 4 << 20;
/// Heap of the settled mode: the fixed heap this policy replaces.
const SETTLED_HEAP_BYTES: usize = 256 << 20;
/// A collection of fewer young objects says nothing about the program
/// (explicit `System.gc()` calls, external-memory collections).
const MIN_SURVIVAL_SAMPLE: usize = 8 << 10;
/// The settled mode returns to the small one at most this many times: a
/// program that keeps alternating would pay a costly small collection each time.
const MAX_MODE_RETURNS: u8 = 2;

impl GrowingHeap {
    fn new(min_pages: usize, max_pages: usize) -> Self {
        let page = mmtk::util::constants::BYTES_IN_PAGE;
        let probe_pages = (PROBE_BYTES / page).min(min_pages);
        let settled_pages = (SETTLED_HEAP_BYTES / page).clamp(min_pages, max_pages);
        Self {
            min_pages,
            settled_pages,
            max_pages,
            current_pages: AtomicUsize::new(probe_pages),
            mode: std::sync::atomic::AtomicU8::new(HEAP_PROBE),
            nursery_pages: AtomicUsize::new(probe_pages),
            full_threshold: AtomicUsize::new(min_pages.saturating_mul(4).min(max_pages)),
            settled_limit: AtomicUsize::new(settled_pages),
            returns: std::sync::atomic::AtomicU8::new(0),
            end_reserved: AtomicUsize::new(0),
            pending_pages: AtomicUsize::new(0),
        }
    }
}

impl mmtk::util::heap::GCTriggerPolicy<Binding> for GrowingHeap {
    fn on_pending_allocation(&self, pages: usize) {
        self.pending_pages.fetch_add(pages, Ordering::Relaxed);
    }

    fn on_gc_end(&self, mmtk: &'static MMTK<Binding>) {
        let pending = self.pending_pages.swap(0, Ordering::Relaxed);
        let plan = mmtk.get_plan();
        let reserved = plan.get_reserved_pages();
        self.end_reserved.store(reserved, Ordering::Relaxed);
        let full = !plan.generational().is_some_and(|plan| plan.is_current_gc_nursery());

        // What this collection found: objects allocated since the previous
        // one, and how many of them are still alive.
        let counters = &gc().counters;
        let young = counters.last_young.load(Ordering::Relaxed);
        let survived = counters.last_survivors.load(Ordering::Relaxed);
        let mut mode = self.mode.load(Ordering::Relaxed);
        if young >= MIN_SURVIVAL_SAMPLE {
            if mode != HEAP_SETTLED {
                if survived > young / 16 {
                    mode = HEAP_SETTLED;
                } else {
                    mode = HEAP_SMALL;
                    let nursery = self.nursery_pages.load(Ordering::Relaxed).saturating_mul(2).min(self.min_pages);
                    self.nursery_pages.store(nursery, Ordering::Relaxed);
                }
            } else if survived < young / 64 && self.returns.load(Ordering::Relaxed) < MAX_MODE_RETURNS {
                self.returns.fetch_add(1, Ordering::Relaxed);
                mode = HEAP_SMALL;
                self.nursery_pages.store(self.min_pages, Ordering::Relaxed);
            }
            self.mode.store(mode, Ordering::Relaxed);
            SETTLED_HEAP.store(mode == HEAP_SETTLED, Ordering::Relaxed);
        }

        if full {
            // Small mode: the program may promote as much as survived (and
            // some more while the heap is small) before the heap is traced
            // again. Settled mode: the fixed heap, until the live heap fills
            // three quarters of it.
            let threshold = reserved
                .saturating_mul(2)
                .saturating_add(reserved.min(self.min_pages.saturating_mul(2)))
                .max(self.min_pages.saturating_mul(4));
            self.full_threshold.store(threshold.min(self.max_pages), Ordering::Relaxed);
            let settled = if reserved > self.settled_pages / 4 * 3 {
                reserved.saturating_mul(2)
            } else {
                self.settled_pages
            };
            self.settled_limit.store(settled.min(self.max_pages), Ordering::Relaxed);
        }

        let limit = if mode == HEAP_SETTLED {
            self.settled_limit.load(Ordering::Relaxed).max(reserved.saturating_add(pending))
        } else {
            reserved.saturating_add(self.nursery_pages.load(Ordering::Relaxed).max(pending))
        };
        self.current_pages.store(limit.min(self.max_pages), Ordering::Relaxed);
    }

    fn next_gc_full_heap(&self, _mmtk: &'static MMTK<Binding>) -> Option<bool> {
        // Settled: the plan's own rule, as with the fixed heap (a full
        // collection when less than a minimum nursery is left).
        if self.mode.load(Ordering::Relaxed) == HEAP_SETTLED {
            return None;
        }
        Some(self.end_reserved.load(Ordering::Relaxed) >= self.full_threshold.load(Ordering::Relaxed))
    }

    fn nursery_copy(&self) -> bool {
        // The probe may find everything alive: mark in place. Small
        // nurseries have few survivors, which copying compacts for free;
        // settled ones copy as they always did.
        self.mode.load(Ordering::Relaxed) != HEAP_PROBE
    }

    fn is_gc_required(
        &self,
        space_full: bool,
        space: Option<mmtk::util::heap::SpaceStats<Binding>>,
        plan: &dyn mmtk::Plan<VM = Binding>,
    ) -> bool {
        plan.collection_required(space_full, space)
    }

    fn is_heap_full(&self, plan: &dyn mmtk::Plan<VM = Binding>) -> bool {
        plan.get_reserved_pages() > self.current_pages.load(Ordering::Relaxed)
    }

    fn get_current_heap_size_in_pages(&self) -> usize {
        self.current_pages.load(Ordering::Relaxed)
    }

    fn get_max_heap_size_in_pages(&self) -> usize {
        self.max_pages
    }

    fn can_heap_size_grow(&self) -> bool {
        self.current_pages.load(Ordering::Relaxed) < self.max_pages
    }
}

impl vm::Collection<Binding> for Collection {
    fn create_gc_trigger() -> Box<dyn mmtk::util::heap::GCTriggerPolicy<Binding>> {
        let &(min_pages, max_pages) = GROWING_HEAP_BOUNDS.get().expect("growing heap bounds are set before MMTk starts");
        Box::new(GrowingHeap::new(min_pages, max_pages))
    }

    fn stop_all_mutators<F>(_tls: VMWorkerThread, mut visitor: F)
    where
        F: FnMut(&'static mut mmtk::Mutator<Binding>),
    {
        let gc = gc();
        let start = Instant::now();
        let mut world = gc.world.lock();
        assert!(!world.active);
        world.active = true;
        world.epoch += 1;
        gc.requested.store(true, Ordering::Release);
        while world
            .threads
            .iter()
            .any(|entry| entry.state == ThreadState::Running)
        {
            gc.changed.wait(&mut world);
        }
        gc.counters
            .rendezvous_ns
            .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        world.started = Some(Instant::now());
        let records: Vec<_> = world.threads.iter().map(|e| e.record.clone()).collect();
        drop(world);
        // Every mutator is now Parked or Native, so publishing cleanup metadata
        // is race-free and does not penalize normal allocation.
        for record in &records {
            drain_thread_tracked(gc, record);
            drain_thread_ids(gc, record);
        }
        for record in records {
            let pointer = unsafe { record.context_ptr() };
            // World stays active until all GC work ends. No context is touched
            // by a mutator or destroyed while MMTk owns this reference.
            visitor(unsafe { &mut *pointer });
        }
    }
    fn resume_mutators(_tls: VMWorkerThread) {
        let gc = gc();
        // Work packets no longer hold slot pointers when this callback runs.
        gc.keep_roots.lock().clear();
        gc.keep_providers.lock().clear();
        let mut world = gc.world.lock();
        assert!(world.active);
        if let Some(start) = world.started.take() {
            gc.counters
                .pause_ns
                .fetch_add(start.elapsed().as_nanos() as u64, Ordering::Relaxed);
        }
        gc.external_at_gc.store(
            gc.counters.external_bytes.load(Ordering::Relaxed),
            Ordering::Relaxed,
        );
        gc.counters.collections.fetch_add(1, Ordering::Relaxed);
        let nursery = gc.mmtk.get_plan().generational().unwrap().is_current_gc_nursery();
        let counter = if nursery {
            &gc.counters.nursery_collections
        } else {
            &gc.counters.full_collections
        };
        counter.fetch_add(1, Ordering::Relaxed);
        world.completed = world.epoch;
        world.active = false;
        gc.requested.store(false, Ordering::Release);
        gc.changed.notify_all();
    }
    fn block_for_gc(token: VMMutatorThread) {
        gc().wait(unsafe { record_from_token(token) }, true);
    }
    fn spawn_gc_thread(_parent: VMThread, context: vm::GCThreadContext<Binding>) {
        std::thread::Builder::new()
            .name("stickyimmix-worker".into())
            .spawn(move || {
                let token = Box::new(0u8);
                let tls = VMWorkerThread(VMThread(OpaquePointer::from_address(Address::from_ptr(
                    &*token,
                ))));
                // A collection that loses a worker can never finish, and every
                // mutator would wait for it forever: a worker panic is fatal for
                // the whole process (the panic hook has already reported it).
                let run = std::panic::AssertUnwindSafe(move || match context {
                    vm::GCThreadContext::Worker(worker) => worker.run(tls, gc().mmtk),
                });
                if std::panic::catch_unwind(run).is_err() {
                    eprintln!("napalm: fatal error in a garbage collector worker; aborting");
                    std::process::abort();
                }
            })
            .expect("cannot start GC worker");
    }
    fn vm_live_bytes() -> usize {
        gc().counters.external_bytes.load(Ordering::Relaxed)
    }
}

impl vm::ActivePlan<Binding> for ActivePlan {
    fn is_mutator(tls: VMThread) -> bool {
        gc().world
            .lock()
            .threads
            .iter()
            .any(|e| e.record.token().0 == tls)
    }
    fn mutator(tls: VMMutatorThread) -> &'static mut mmtk::Mutator<Binding> {
        unsafe { &mut *record_from_token(tls).context_ptr() }
    }
    fn mutators<'a>() -> Box<dyn Iterator<Item = &'a mut mmtk::Mutator<Binding>> + 'a> {
        let world = gc().world.lock();
        assert!(
            world.active
                && world
                    .threads
                    .iter()
                    .all(|e| e.state != ThreadState::Running)
        );
        let pointers: Vec<_> = world
            .threads
            .iter()
            .map(|e| unsafe { e.record.context_ptr() })
            .collect();
        Box::new(pointers.into_iter().map(|pointer| unsafe { &mut *pointer }))
    }
    fn number_of_mutators() -> usize {
        gc().world.lock().threads.len()
    }
}

// Weak references and finalization use Scanning::process_weak_refs exclusively.
// No legacy MMTk reference objects are registered by this binding.
impl vm::ReferenceGlue<Binding> for References {
    type FinalizableType = ObjectReference;
    fn clear_referent(_object: ObjectReference) {
        unreachable!("legacy reference processor is disabled")
    }
    fn get_referent(_object: ObjectReference) -> Option<ObjectReference> {
        unreachable!("legacy reference processor is disabled")
    }
    fn set_referent(_object: ObjectReference, _referent: ObjectReference) {
        unreachable!("legacy reference processor is disabled")
    }
    fn enqueue_references(objects: &[ObjectReference], _tls: VMWorkerThread) {
        assert!(objects.is_empty());
    }
}

#[cfg(all(test, target_pointer_width = "64"))]
mod heap_layout_tests {
    use super::*;

    #[test]
    fn heap_layout_stays_below_mimalloc_hints_and_holds_the_heap() {
        for heap in [8usize << 20, 256 << 20, 2 << 30, 16 << 30] {
            let layout = heap_layout_with(heap, |_, _| true).expect("a layout below 2 TiB");
            let extent = 1usize << layout.log_space_extent;
            assert_eq!(layout.heap_start.as_usize(), extent);
            assert_eq!(layout.heap_end.as_usize(), 17 * extent);
            assert!(layout.heap_end.as_usize() <= 2 << 40, "{layout:?}");
            assert!(extent >= heap * 4, "{layout:?}");
        }
    }

    #[test]
    fn heap_layout_skips_occupied_ranges_and_falls_back_to_the_default() {
        let occupied = |address: usize| move |start: usize, bytes: usize| !(start <= address && address < start + bytes);
        // A space reservation of the first candidate is taken: the next extent.
        let layout = heap_layout_with(256 << 20, occupied((3 << 33) + 4096)).unwrap();
        assert_eq!(layout.log_space_extent, 34);
        // Something between two reservations does not matter.
        let layout = heap_layout_with(256 << 20, occupied((1 << 33) + (3 << 30))).unwrap();
        assert_eq!(layout.log_space_extent, 33);
        // No candidate is free: MMTk keeps its own default layout.
        assert!(heap_layout_with(256 << 20, |_, _| false).is_none());
        // The real probe reports memory that is already in use as occupied.
        let buffer = vec![1u8; 4 << 20];
        let page = (buffer.as_ptr() as usize + (1 << 20)) & !0xffff;
        assert!(!address_range_is_free(page, 1 << 16));
        drop(buffer);
    }
}