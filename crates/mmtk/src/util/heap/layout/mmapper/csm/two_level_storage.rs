//! This module contains [`TwoLevelStateStorage`], an implementation of [`MapStateStorage`] that is
//! designed to work well on 64-bit machines.  Currently it supports 48-bit address spaces, and many
//! constants and data structures (such as [`Slab`]) are larger than `i32::MAX`.  For this reason,
//! this module is only available on 64-bit machines.

use super::MapState;
use crate::util::heap::layout::mmapper::csm::{ChunkRange, MapStateStorage};
use crate::util::heap::layout::vm_layout::*;
use crate::util::os::MmapResult;
use crate::util::rust_util::atomic_box::OnceOptionBox;
use crate::util::rust_util::rev_group::RevisitableGroupByForIterator;
use crate::util::rust_util::zeroed_alloc::new_zeroed_vec;
use crate::util::Address;
use atomic::{Atomic, Ordering};
use std::fmt;
use std::sync::atomic::AtomicU8;

/// Logarithm of the address space size that [`TwoLevelStateStorage`] is able to handle.
/// This is enough for ARM64, x86_64 and some other architectures.
/// Feel free to increase it if we plan to support larger address spaces.
const LOG_MAPPABLE_BYTES: usize = 48;
/// Address space size a user-space program is allowed to use.
const MAPPABLE_BYTES: usize = 1 << LOG_MAPPABLE_BYTES;
/// The limit of mappable address
const MAPPABLE_ADDRESS_LIMIT: Address = unsafe { Address::from_usize(MAPPABLE_BYTES) };

/// Log number of bytes per slab. For a two-level array, it is advisable to choose the arithmetic
/// mean of [`LOG_MAPPABLE_BYTES`] and [`LOG_BYTES_IN_CHUNK`] in order to make [`MMAP_SLAB_BYTES`]
/// the geometric mean of [`MAPPABLE_BYTES`] and [`BYTES_IN_CHUNK`].  This will balance the array
/// size of [`TwoLevelStateStorage::slabs`] and [`Slab`].
///
/// TODO: Use `usize::midpoint` after bumping MSRV to 1.85
const LOG_MMAP_SLAB_BYTES: usize =
    LOG_BYTES_IN_CHUNK + (LOG_MAPPABLE_BYTES - LOG_BYTES_IN_CHUNK) / 2;
/// Number of bytes per slab.
const MMAP_SLAB_BYTES: usize = 1 << LOG_MMAP_SLAB_BYTES;

/// Log number of chunks per slab.
const LOG_MMAP_CHUNKS_PER_SLAB: usize = LOG_MMAP_SLAB_BYTES - LOG_BYTES_IN_CHUNK;
/// Number of chunks per slab.
const MMAP_CHUNKS_PER_SLAB: usize = 1 << LOG_MMAP_CHUNKS_PER_SLAB;

/// Mask for getting in-slab bits from an address.
/// Invert this to get out-of-slab bits.
const MMAP_SLAB_MASK: usize = (1 << LOG_MMAP_SLAB_BYTES) - 1;

/// Logarithm of maximum number of slabs.
const LOG_MAX_SLABS: usize = LOG_MAPPABLE_BYTES - LOG_MMAP_SLAB_BYTES;
/// maximum number of slabs.
const MAX_SLABS: usize = 1 << LOG_MAX_SLABS;

/// The slab type.  Each slab holds the `MapState` of multiple chunks.
type Slab = [Atomic<MapState>; MMAP_CHUNKS_PER_SLAB];

/// A two-level implementation of `MapStateStorage`.
///
/// It is essentially a lazily initialized array of [`Atomic<MapState>`].  Because it is designed to
/// govern a large address range, and the array is sparse, we use a two-level design.  The higher
/// level holds a vector of slabs, and each slab holds an array of [`Atomic<MapState>`].  Each slab
/// governs an aligned region of [`MMAP_CHUNKS_PER_SLAB`] chunks.  Slabs are lazily created when the
/// user intends to write into one of its `MapState`.
///
/// A slab that has not been created is uniform: all its chunks are in the state recorded in
/// [`TwoLevelStateStorage::slab_defaults`].  A bulk operation that covers such a slab entirely
/// only updates that one byte.  This matters because MMTk quarantines the side metadata address
/// range for the whole address space at start-up (terabytes): recording it chunk by chunk
/// allocated and filled hundreds of slabs (megabytes, and milliseconds) that were never read
/// again.  The slab is created, filled with its default, when a narrower write needs it.
pub struct TwoLevelStateStorage {
    /// Slabs
    slabs: Vec<OnceOptionBox<Slab>>,
    /// The `MapState` (as `u8`) of every chunk of each slab that has not been created yet.
    /// Written only by state transitions, which the mmapper serializes.
    slab_defaults: Vec<AtomicU8>,
}

/// The part of one slab that a chunk range overlaps.
enum SlabPart<'s> {
    /// The range covers the whole slab, and the slab has not been created.
    Uniform(usize),
    /// Chunk states of a created slab.
    Slice(&'s [Atomic<MapState>]),
}

unsafe impl Send for TwoLevelStateStorage {}
unsafe impl Sync for TwoLevelStateStorage {}

impl fmt::Debug for TwoLevelStateStorage {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "TwoLevelMapper({})", 1 << LOG_MAX_SLABS)
    }
}

impl MapStateStorage for TwoLevelStateStorage {
    fn log_mappable_bytes(&self) -> u8 {
        LOG_MAPPABLE_BYTES as u8
    }

    fn get_state(&self, chunk: Address) -> MapState {
        let index = Self::slab_index(chunk);
        let Some(slot) = self.slabs.get(index) else {
            return MapState::Unmapped;
        };
        match slot.get(Ordering::Acquire) {
            Some(slab) => slab[Self::in_slab_index(chunk)].load(Ordering::Relaxed),
            None => self.default_state(index),
        }
    }

    fn bulk_set_state(&self, range: ChunkRange, state: MapState) {
        if range.is_empty() {
            return;
        }

        if range.is_single_chunk() {
            let addr = range.start;
            let slab = self.get_or_allocate_slab_table(addr);
            slab[Self::in_slab_index(addr)].store(state, Ordering::Relaxed);
            return;
        }

        self.foreach_slab_part_for_write(range, |part| match part {
            SlabPart::Uniform(index) => self.set_default_state(index, state),
            SlabPart::Slice(slice) => {
                for slot in slice {
                    slot.store(state, Ordering::Relaxed);
                }
            }
        });
    }

    fn bulk_transition_state<F>(&self, range: ChunkRange, mut update_fn: F) -> MmapResult<()>
    where
        F: FnMut(ChunkRange, MapState) -> MmapResult<Option<MapState>>,
    {
        if range.is_empty() {
            return Ok(());
        }

        if range.is_single_chunk() {
            let addr = range.start;
            let slab = self.get_or_allocate_slab_table(addr);
            let slot = &slab[Self::in_slab_index(addr)];

            let old_state = slot.load(Ordering::Relaxed);
            if let Some(new_state) = update_fn(range, old_state)? {
                slot.store(new_state, Ordering::Relaxed);
            };

            return Ok(());
        }

        let mut parts = Vec::new();
        self.foreach_slab_part_for_write(range, |part| parts.push(part));

        // Address of the first chunk not visited yet.
        let mut cursor = range.start;
        let mut next = 0;
        while next < parts.len() {
            let first = next;
            match parts[first] {
                SlabPart::Uniform(index) => {
                    // A run of whole, uncreated slabs in the same state is one group.
                    let state = self.default_state(index);
                    next += 1;
                    while next < parts.len()
                        && matches!(parts[next], SlabPart::Uniform(i) if self.default_state(i) == state)
                    {
                        next += 1;
                    }
                    let group_bytes = (next - first) << LOG_MMAP_SLAB_BYTES;
                    let group_range = ChunkRange::new_aligned(cursor, group_bytes);
                    if let Some(new_state) = update_fn(group_range, state)? {
                        for part in &parts[first..next] {
                            if let SlabPart::Uniform(index) = part {
                                self.set_default_state(*index, new_state);
                            }
                        }
                    }
                    cursor += group_bytes;
                }
                SlabPart::Slice(_) => {
                    // Consecutive slices of created slabs: group their chunks by state.
                    let mut slices = Vec::new();
                    while next < parts.len() {
                        let SlabPart::Slice(slice) = parts[next] else {
                            break;
                        };
                        slices.push(slice);
                        next += 1;
                    }
                    for group in slices
                        .iter()
                        .copied()
                        .flatten()
                        .revisitable_group_by(|s| s.load(Ordering::Relaxed))
                    {
                        let state = group.key;
                        let group_bytes = group.len << LOG_BYTES_IN_CHUNK;
                        let group_range = ChunkRange::new_aligned(cursor, group_bytes);

                        if let Some(new_state) = update_fn(group_range, state)? {
                            for slot in group {
                                slot.store(new_state, Ordering::Relaxed);
                            }
                        }

                        cursor += group_bytes;
                    }
                }
            }
        }

        Ok(())
    }
}

impl TwoLevelStateStorage {
    pub fn new() -> Self {
        Self {
            slabs: new_zeroed_vec(MAX_SLABS),
            slab_defaults: (0..MAX_SLABS)
                .map(|_| AtomicU8::new(MapState::Unmapped as u8))
                .collect(),
        }
    }

    fn new_slab(state: MapState) -> Slab {
        std::array::from_fn(|_| Atomic::new(state))
    }

    /// The state of every chunk of slab `index` while the slab has not been created.
    fn default_state(&self, index: usize) -> MapState {
        match self.slab_defaults[index].load(Ordering::Relaxed) {
            value if value == MapState::Unmapped as u8 => MapState::Unmapped,
            value if value == MapState::Quarantined as u8 => MapState::Quarantined,
            _ => MapState::Mapped,
        }
    }

    fn set_default_state(&self, index: usize, state: MapState) {
        self.slab_defaults[index].store(state as u8, Ordering::Relaxed);
    }

    fn get_or_allocate_slab_table(&self, addr: Address) -> &Slab {
        let index: usize = Self::slab_index(addr);
        let Some(slot) = self.slabs.get(index) else {
            panic!("Cannot allocate slab for address: {addr}");
        };
        // The new slab is filled with the slab's default state before it is published, so
        // publication is a release that `get_state` acquires.
        slot.get_or_init(Ordering::Acquire, Ordering::Release, || {
            Self::new_slab(self.default_state(index))
        })
    }

    fn slab_index(addr: Address) -> usize {
        addr >> LOG_MMAP_SLAB_BYTES
    }

    fn in_slab_index(addr: Address) -> usize {
        (addr & MMAP_SLAB_MASK) >> LOG_BYTES_IN_CHUNK
    }

    /// Visit all slabs that overlap with the `range` from low to high address.  For each slab, call
    /// `f` with the part of the slab that overlaps with the chunks within the `range`: the slab
    /// index if the range covers the whole slab and it has not been created, otherwise the slice
    /// of its chunk states (creating the slab if needed).
    fn foreach_slab_part_for_write<'s, F>(&'s self, range: ChunkRange, mut f: F)
    where
        F: FnMut(SlabPart<'s>),
    {
        debug_assert!(
            range.is_within_limit(MAPPABLE_ADDRESS_LIMIT),
            "range {range} out of bound"
        );

        let limit = range.limit();
        let mut low = range.start;
        while low < limit {
            let high = (low + MMAP_SLAB_BYTES)
                .align_down(MMAP_SLAB_BYTES)
                .min(limit);

            let index = Self::slab_index(low);
            let whole_slab = high - low == MMAP_SLAB_BYTES;
            let created = self
                .slabs
                .get(index)
                .is_some_and(|slot| slot.get(Ordering::Acquire).is_some());
            if whole_slab && !created && index < self.slabs.len() {
                f(SlabPart::Uniform(index));
            } else {
                let slab = self.get_or_allocate_slab_table(low);
                let low_index = Self::in_slab_index(low);
                let high_index = Self::in_slab_index(high);
                let ub_index = if high_index == 0 {
                    MMAP_CHUNKS_PER_SLAB
                } else {
                    high_index
                };
                f(SlabPart::Slice(&slab[low_index..ub_index]));
            }

            low = high;
        }
    }
}

impl Default for TwoLevelStateStorage {
    fn default() -> Self {
        Self::new()
    }
}
