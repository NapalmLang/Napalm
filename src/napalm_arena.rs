//! Bulk reclamation of compiler scratch storage, independent of published IR.
//!
//! Enter a `StageArena` at a compiler entry point and use these collections for
//! temporary data. Ordinary owned AST/IR/bytecode and native-code metadata keep
//! their usual allocation policy, so no published result borrows scratch memory.
//! The current arena is thread local; nested stages restore their caller's arena
//! on success, error and unwind. This does not intercept the global allocator.
//!
//! Allocators retain an Rc to their Bump: a collection accidentally kept by a
//! custom pass cannot become dangling. Built-in stages release all scratch
//! collections before their guard, reclaiming the arena in one `reset()` call.
//! Elements still run their destructors (including nested owned IR and strings).

use bumpalo::Bump;
use std::alloc::{AllocError, Allocator, Global, Layout};
use std::cell::RefCell;
use std::fmt;
use std::ops::{Deref, DerefMut};
use std::ptr::NonNull;
use std::rc::Rc;

mod small_map;
pub use small_map::{ScratchSmallMap, ScratchSmallMap16, ScratchSmallSet, ScratchSmallSet16};

thread_local! {
    static CURRENT: RefCell<Option<Rc<Bump>>> = const { RefCell::new(None) };
}

/// A stage's scratch lifetime. Declare before the stage's temporary collections.
#[must_use]
pub struct StageArena {
    arena: Rc<Bump>,
    previous: Option<Rc<Bump>>,
    #[cfg(test)]
    stage: &'static str,
}

impl StageArena {
    pub fn new() -> Self {
        Self::enter("scratch")
    }

    pub fn enter(stage: &'static str) -> Self {
        let arena = Rc::new(Bump::new());
        let previous = CURRENT.with(|current| current.replace(Some(arena.clone())));
        Self {
            arena,
            previous,
            #[cfg(test)]
            stage,
        }
    }

    /// Leaf analyses can share their caller's scratch lifetime. A standalone
    /// call still gets an arena, but a verifier need not create one per function
    /// when a lowering or optimization stage already owns its temporary data.
    pub fn enter_if_absent(stage: &'static str) -> Option<Self> {
        CURRENT.with(|current| current.borrow().is_none()).then(|| Self::enter(stage))
    }

    pub fn bump(&self) -> &Bump {
        &self.arena
    }
}

impl Default for StageArena {
    fn default() -> Self {
        Self::new()
    }
}

/// Scratch storage for the steps of one stage, such as the passes of an
/// optimizer. A stage arena is reclaimed once, when the stage ends, so a
/// pipeline that runs a hundred passes over a large function holds the sum of
/// what every pass allocated: 200 MB for a whole-function unit of 16,000
/// values. A step's data is dead when the step ends. Entering a `StepArena`
/// for each step and resetting it afterwards bounds the stage by its largest
/// step; the arena keeps its last chunk, so later steps reuse that memory.
///
/// Data that must outlive the step that creates it (an analysis cached across
/// passes) belongs to the stage arena: build it under `with_arena`. If a step
/// does leave a collection behind, the arena is simply not reset until that
/// collection is dropped.
pub struct StepArena {
    arena: Rc<Bump>,
}

impl StepArena {
    pub fn new() -> Self {
        Self { arena: Rc::new(Bump::new()) }
    }

    /// Make this arena current until the scope is dropped, then reclaim it.
    pub fn enter(&mut self) -> StepScope<'_> {
        let previous = CURRENT.with(|current| current.replace(Some(self.arena.clone())));
        StepScope { step: self, previous }
    }
}

impl Default for StepArena {
    fn default() -> Self {
        Self::new()
    }
}

#[must_use]
pub struct StepScope<'a> {
    step: &'a mut StepArena,
    previous: Option<Rc<Bump>>,
}

impl Drop for StepScope<'_> {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            current.replace(self.previous.take());
        });
        if let Some(arena) = Rc::get_mut(&mut self.step.arena) {
            arena.reset();
        }
    }
}

/// Run `build` with `arena` as the current scratch arena, whatever step is
/// active, and restore the previous one afterwards (also on unwind).
pub fn with_arena<R>(arena: &Rc<Bump>, build: impl FnOnce() -> R) -> R {
    struct Restore(Option<Rc<Bump>>);
    impl Drop for Restore {
        fn drop(&mut self) {
            CURRENT.with(|current| {
                current.replace(self.0.take());
            });
        }
    }
    let _restore = Restore(CURRENT.with(|current| current.replace(Some(arena.clone()))));
    build()
}

/// Share the active bump with algorithms that use borrowed bumpalo collections.
pub fn bump() -> Rc<Bump> {
    CURRENT
        .with(|current| current.borrow().clone())
        .unwrap_or_else(|| Rc::new(Bump::new()))
}

pub type ScratchBox<T> = Box<T, ScratchAllocator>;
pub fn boxed<T>(value: T) -> ScratchBox<T> {
    Box::new_in(value, ScratchAllocator::current())
}

impl Drop for StageArena {
    fn drop(&mut self) {
        CURRENT.with(|current| {
            current.replace(self.previous.take());
        });
        // Normally this is the only owner. Rc also makes escaped custom-pass
        // scratch safe: its final collection then releases the arena instead.
        if let Some(arena) = Rc::get_mut(&mut self.arena) {
            arena.reset();
        }
        #[cfg(test)]
        RECLAMATIONS.with(|records| {
            if let Some(records) = &mut *records.borrow_mut() {
                records.push((self.stage, Rc::downgrade(&self.arena)));
            }
        });
    }
}

#[cfg(test)]
thread_local! {
    static RECLAMATIONS: RefCell<Option<std::vec::Vec<(&'static str, std::rc::Weak<Bump>)>>> = const { RefCell::new(None) };
}

/// Thread-confined allocator shared by all scratch collections of a stage.
/// Outside a stage, helpers remain usable with the ordinary global allocator.
#[derive(Clone)]
pub struct ScratchAllocator(Option<Rc<Bump>>);

impl Default for ScratchAllocator {
    fn default() -> Self {
        Self::current()
    }
}

impl ScratchAllocator {
    fn current() -> Self {
        Self(CURRENT.with(|current| current.borrow().clone()))
    }
}

// SAFETY: Rc keeps the Bump alive through every allocation and deallocation.
// Bump and Rc are !Sync/!Send, so scratch cannot cross compiler-worker threads.
unsafe impl Allocator for ScratchAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, AllocError> {
        match &self.0 {
            Some(arena) => arena
                .try_alloc_layout(layout)
                .map(|ptr| NonNull::slice_from_raw_parts(ptr, layout.size()))
                .map_err(|_| AllocError),
            None => Global.allocate(layout),
        }
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        // Individual arena buffers are reclaimed together at the stage boundary.
        if self.0.is_none() {
            unsafe { Global.deallocate(ptr, layout) };
        }
    }
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: this allocator owns the buffer through the same Rc<Bump>.
        // Bump can extend the last buffer in place, avoiding a copy on growth.
        match &self.0 {
            Some(arena) => {
                unsafe { allocator_api2::alloc::Allocator::grow(&arena.as_ref(), ptr, old, new) }
                    .map_err(|_| AllocError)
            }
            None => unsafe { Global.grow(ptr, old, new) },
        }
    }
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the live buffer and layouts are supplied by the collection.
        match &self.0 {
            Some(arena) => unsafe {
                allocator_api2::alloc::Allocator::grow_zeroed(&arena.as_ref(), ptr, old, new)
            }
            .map_err(|_| AllocError),
            None => unsafe { Global.grow_zeroed(ptr, old, new) },
        }
    }
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, AllocError> {
        // SAFETY: the buffer remains owned by this allocator after shrinking.
        match &self.0 {
            Some(arena) => {
                unsafe { allocator_api2::alloc::Allocator::shrink(&arena.as_ref(), ptr, old, new) }
                    .map_err(|_| AllocError)
            }
            None => unsafe { Global.shrink(ptr, old, new) },
        }
    }
}

impl std::alloc::AllocatorNightly for ScratchAllocator {}

// SAFETY: allocator clones share the same Rc<Bump>, and the Global fallback
// is interchangeable with itself. Either clone can release the other's buffer.
unsafe impl std::alloc::AllocatorClone for ScratchAllocator {}

// SAFETY: the allocator-api2 contract is identical to std::alloc::Allocator.
unsafe impl allocator_api2::alloc::Allocator for ScratchAllocator {
    fn allocate(&self, layout: Layout) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        Allocator::allocate(self, layout).map_err(|_| allocator_api2::alloc::AllocError)
    }
    unsafe fn deallocate(&self, ptr: NonNull<u8>, layout: Layout) {
        unsafe { Allocator::deallocate(self, ptr, layout) };
    }
    unsafe fn grow(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        unsafe { Allocator::grow(self, ptr, old, new) }
            .map_err(|_| allocator_api2::alloc::AllocError)
    }
    unsafe fn grow_zeroed(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        unsafe { Allocator::grow_zeroed(self, ptr, old, new) }
            .map_err(|_| allocator_api2::alloc::AllocError)
    }
    unsafe fn shrink(
        &self,
        ptr: NonNull<u8>,
        old: Layout,
        new: Layout,
    ) -> Result<NonNull<[u8]>, allocator_api2::alloc::AllocError> {
        unsafe { Allocator::shrink(self, ptr, old, new) }
            .map_err(|_| allocator_api2::alloc::AllocError)
    }
}

type Storage<T> = std::vec::Vec<T, ScratchAllocator>;

/// Vec API for temporary data, including nested vectors and collect().
pub struct ScratchVec<T>(Storage<T>);

impl<T> ScratchVec<T> {
    pub fn len(&self) -> usize {
        self.0.len()
    }
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    pub fn as_slice(&self) -> &[T] {
        self.0.as_slice()
    }
    pub fn new() -> Self {
        Self(Storage::new_in(ScratchAllocator::current()))
    }
    pub fn with_capacity(capacity: usize) -> Self {
        Self(Storage::with_capacity_in(
            capacity,
            ScratchAllocator::current(),
        ))
    }
    pub fn into_vec(self) -> std::vec::Vec<T> {
        self.into_iter().collect()
    }
    pub fn into_boxed_slice(self) -> Box<[T]> {
        self.into_vec().into_boxed_slice()
    }
    pub fn split_off(&mut self, at: usize) -> Self {
        Self(self.0.split_off(at))
    }
    pub fn append(&mut self, other: &mut Self) {
        self.0.append(&mut other.0);
    }
}
impl<T> Default for ScratchVec<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Deref for ScratchVec<T> {
    type Target = Storage<T>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for ScratchVec<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl<T: Clone> Clone for ScratchVec<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}
impl<T: fmt::Debug> fmt::Debug for ScratchVec<T> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.0.fmt(f)
    }
}
impl<T: PartialEq> PartialEq for ScratchVec<T> {
    fn eq(&self, rhs: &Self) -> bool {
        self.0 == rhs.0
    }
}
impl<T: Eq> Eq for ScratchVec<T> {}
impl<T: std::hash::Hash> std::hash::Hash for ScratchVec<T> {
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        self.0.hash(state);
    }
}
impl<T> FromIterator<T> for ScratchVec<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let iter = iter.into_iter();
        let mut result = Self::with_capacity(iter.size_hint().0);
        result.extend(iter);
        result
    }
}
impl<T> Extend<T> for ScratchVec<T> {
    fn extend<I: IntoIterator<Item = T>>(&mut self, iter: I) {
        self.0.extend(iter);
    }
}
impl<'a, T: Copy + 'a> Extend<&'a T> for ScratchVec<T> {
    fn extend<I: IntoIterator<Item = &'a T>>(&mut self, iter: I) {
        self.0.extend(iter);
    }
}
impl<T> IntoIterator for ScratchVec<T> {
    type Item = T;
    type IntoIter = std::vec::IntoIter<T, ScratchAllocator>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}
impl<'a, T> IntoIterator for &'a ScratchVec<T> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}
impl<'a, T> IntoIterator for &'a mut ScratchVec<T> {
    type Item = &'a mut T;
    type IntoIter = std::slice::IterMut<'a, T>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter_mut()
    }
}
impl<T, const N: usize> From<[T; N]> for ScratchVec<T> {
    fn from(value: [T; N]) -> Self {
        value.into_iter().collect()
    }
}
impl<T> From<std::vec::Vec<T>> for ScratchVec<T> {
    fn from(value: std::vec::Vec<T>) -> Self {
        value.into_iter().collect()
    }
}
impl<T> From<ScratchVec<T>> for std::vec::Vec<T> {
    fn from(value: ScratchVec<T>) -> Self {
        value.into_vec()
    }
}
impl<T: Clone> From<&[T]> for ScratchVec<T> {
    fn from(value: &[T]) -> Self {
        value.iter().cloned().collect()
    }
}

pub type ScratchMap<K, V> = hashbrown::HashMap<
    K,
    V,
    crate::napalm_interpreter::runtime_hash::AesBuildHasher,
    ScratchAllocator,
>;
pub type ScratchSet<K> = hashbrown::HashSet<
    K,
    crate::napalm_interpreter::runtime_hash::AesBuildHasher,
    ScratchAllocator,
>;

/// Work queues and allocation priority queues also use the stage arena.
#[derive(Clone, Debug)]
pub struct ScratchDeque<T>(std::collections::VecDeque<T, ScratchAllocator>);
impl<T> ScratchDeque<T> {
    pub fn new() -> Self {
        Self(std::collections::VecDeque::new_in(
            ScratchAllocator::current(),
        ))
    }
    pub fn with_capacity(capacity: usize) -> Self {
        Self(std::collections::VecDeque::with_capacity_in(
            capacity,
            ScratchAllocator::current(),
        ))
    }
}
impl<T> Default for ScratchDeque<T> {
    fn default() -> Self {
        Self::new()
    }
}
impl<T> Deref for ScratchDeque<T> {
    type Target = std::collections::VecDeque<T, ScratchAllocator>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for ScratchDeque<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl<T> FromIterator<T> for ScratchDeque<T> {
    fn from_iter<I: IntoIterator<Item = T>>(iter: I) -> Self {
        let mut result = Self::new();
        result.0.extend(iter);
        result
    }
}

pub struct ScratchHeap<T>(std::collections::BinaryHeap<T, ScratchAllocator>);
impl<T: Ord> ScratchHeap<T> {
    pub fn new() -> Self {
        Self(std::collections::BinaryHeap::new_in(
            ScratchAllocator::current(),
        ))
    }
}
impl<T> Deref for ScratchHeap<T> {
    type Target = std::collections::BinaryHeap<T, ScratchAllocator>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<T> DerefMut for ScratchHeap<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

#[derive(Clone, Debug)]
pub struct ScratchBTreeMap<K, V>(std::collections::BTreeMap<K, V, ScratchAllocator>);
impl<K, V> ScratchBTreeMap<K, V> {
    pub fn new() -> Self {
        Self(std::collections::BTreeMap::new_in(
            ScratchAllocator::current(),
        ))
    }
}
impl<K, V> Default for ScratchBTreeMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}
impl<K, V> Deref for ScratchBTreeMap<K, V> {
    type Target = std::collections::BTreeMap<K, V, ScratchAllocator>;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}
impl<K, V> DerefMut for ScratchBTreeMap<K, V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}
impl<K, V> IntoIterator for ScratchBTreeMap<K, V> {
    type Item = (K, V);
    type IntoIter = std::collections::btree_map::IntoIter<K, V, ScratchAllocator>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.into_iter()
    }
}
impl<'a, K, V> IntoIterator for &'a ScratchBTreeMap<K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = std::collections::btree_map::Iter<'a, K, V>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

impl<T: Ord> Ord for ScratchVec<T> {
    fn cmp(&self, rhs: &Self) -> std::cmp::Ordering {
        self.0.cmp(&rhs.0)
    }
}
impl<T: PartialOrd> PartialOrd for ScratchVec<T> {
    fn partial_cmp(&self, rhs: &Self) -> Option<std::cmp::Ordering> {
        self.0.partial_cmp(&rhs.0)
    }
}

/// Textual backend buffers and generated operand names are scratch too.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ScratchString(ScratchVec<u8>);
impl ScratchString {
    pub fn new() -> Self {
        Self::default()
    }
    pub fn with_capacity(capacity: usize) -> Self {
        Self(ScratchVec::with_capacity(capacity))
    }
    pub fn as_str(&self) -> &str {
        self
    }
    pub fn push_str(&mut self, value: &str) {
        self.0.extend_from_slice(value.as_bytes());
    }
    pub fn push(&mut self, value: char) {
        self.push_str(value.encode_utf8(&mut [0; 4]));
    }
    pub fn into_string(self) -> std::string::String {
        // SAFETY: only UTF-8 str/char writes can populate the private buffer.
        unsafe { std::string::String::from_utf8_unchecked(self.0.into_vec()) }
    }
}
impl Deref for ScratchString {
    type Target = str;
    fn deref(&self) -> &str {
        // SAFETY: the private buffer is populated exclusively with UTF-8.
        unsafe { std::str::from_utf8_unchecked(&self.0) }
    }
}
impl AsRef<str> for ScratchString {
    fn as_ref(&self) -> &str {
        self
    }
}
impl std::borrow::Borrow<str> for ScratchString {
    fn borrow(&self) -> &str {
        self
    }
}
impl From<&str> for ScratchString {
    fn from(value: &str) -> Self {
        Self(ScratchVec::from(value.as_bytes()))
    }
}
impl From<std::string::String> for ScratchString {
    fn from(value: std::string::String) -> Self {
        Self::from(value.as_str())
    }
}
impl fmt::Display for ScratchString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self)
    }
}
impl fmt::Debug for ScratchString {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.as_str().fmt(f)
    }
}
impl fmt::Write for ScratchString {
    fn write_str(&mut self, value: &str) -> fmt::Result {
        self.push_str(value);
        Ok(())
    }
}
impl<T: AsRef<str>> ScratchVec<T> {
    pub fn join(&self, separator: &str) -> ScratchString {
        let mut result = ScratchString::new();
        for (index, item) in self.iter().enumerate() {
            if index != 0 {
                result.push_str(separator);
            }
            result.push_str(item.as_ref());
        }
        result
    }
}

#[macro_export]
macro_rules! scratch_format {
    ($($arg:tt)*) => {{
        let mut text = $crate::napalm_arena::ScratchString::new();
        std::fmt::write(&mut text, format_args!($($arg)*)).expect("format scratch string");
        text
    }};
}

#[macro_export]
macro_rules! scratch_vec {
    ($value:expr; $count:expr) => {{
        let count = $count;
        let mut values = $crate::napalm_arena::ScratchVec::with_capacity(count);
        values.resize(count, $value);
        values
    }};
    ($($value:expr),* $(,)?) => { $crate::napalm_arena::ScratchVec::from([$($value),*]) };
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    fn capture() {
        RECLAMATIONS.with(|records| *records.borrow_mut() = Some(std::vec::Vec::new()));
    }

    fn reclaimed() -> std::vec::Vec<&'static str> {
        let records = RECLAMATIONS.with(|records| records.borrow_mut().take().unwrap());
        for (stage, arena) in &records {
            assert!(
                arena.upgrade().is_none(),
                "{stage} retained scratch after returning"
            );
        }
        records.into_iter().map(|(stage, _)| stage).collect()
    }

    #[test]
    fn inline_tables_preserve_order_and_spill_into_the_stage() {
        capture();
        {
            let stage = StageArena::new();
            let mut table = ScratchSmallMap16::new();
            for key in 0..16 {
                table.insert(key, key * 2);
            }
            assert_eq!(stage.bump().allocated_bytes(), 0);
            assert_eq!(
                table.keys().copied().collect::<std::vec::Vec<_>>(),
                (0..16).collect::<std::vec::Vec<_>>()
            );
            assert_eq!(table.insert(3, 99), Some(6));
            assert_eq!(stage.bump().allocated_bytes(), 0);
            table.insert(16, 32);
            assert!(stage.bump().allocated_bytes() > 0);
            let mut copy = table.clone();
            copy.retain(|key, _| *key % 2 == 0);
            for key in 0..17 {
                assert_eq!(copy.contains_key(&key), key % 2 == 0);
            }
            assert_eq!(table.remove(&3), Some(99));
            let set: ScratchSmallSet<_> = (0..128).collect();
            assert_eq!(set.len(), 128);
            assert!(set.contains(&127));
        }
        reclaimed();
    }

    #[test]
    fn allocator_preserves_alignment_and_zeroed_growth() {
        capture();
        {
            let _stage = StageArena::new();
            let allocator = ScratchAllocator::current();
            let initial = Layout::from_size_align(64, 256).unwrap();
            let grown = Layout::from_size_align(4096, 256).unwrap();
            let shrunk = Layout::from_size_align(32, 256).unwrap();
            let bytes = Allocator::allocate(&allocator, initial).unwrap();
            // SAFETY: layouts describe the allocated buffer; successful growth
            // and shrink each replace its previous allocation and preserve data.
            unsafe {
                bytes.as_ptr().cast::<u8>().write_bytes(7, 64);
                let bytes =
                    Allocator::grow_zeroed(&allocator, bytes.cast(), initial, grown).unwrap();
                assert_eq!(bytes.as_ptr().cast::<u8>() as usize % 256, 0);
                let slice = bytes.as_ref();
                assert!(slice[..64].iter().all(|&b| b == 7));
                assert!(slice[64..].iter().all(|&b| b == 0));
                let bytes = Allocator::shrink(&allocator, bytes.cast(), grown, shrunk).unwrap();
                assert!(bytes.as_ref().iter().all(|&b| b == 7));
                Allocator::deallocate(&allocator, bytes.cast(), shrunk);
            }
        }
        reclaimed();
    }

    #[test]
    fn nested_storage_runs_destructors_and_releases_the_arena() {
        struct CountDrop(Rc<Cell<usize>>);
        impl Drop for CountDrop {
            fn drop(&mut self) {
                self.0.set(self.0.get() + 1);
            }
        }
        let drops = Rc::new(Cell::new(0));
        capture();
        {
            let stage = StageArena::new();
            let mut rows = ScratchVec::new();
            for _ in 0..16 {
                rows.push(
                    (0..256)
                        .map(|_| CountDrop(drops.clone()))
                        .collect::<ScratchVec<_>>(),
                );
            }
            let mut table = ScratchMap::default();
            table.insert(1, boxed(CountDrop(drops.clone())));
            let text = crate::scratch_format!("{}-{}", "temporary".repeat(1024), 17);
            assert!(stage.bump().allocated_bytes() > 0);
            assert!(text.ends_with("-17"));
        }
        assert_eq!(drops.get(), 4097);
        assert_eq!(reclaimed(), ["scratch"]);
    }

    #[test]
    fn nested_stages_restore_the_parent_on_error_and_unwind() {
        capture();
        {
            let parent = StageArena::enter_if_absent("parent").unwrap();
            {
                let reused = StageArena::enter_if_absent("leaf-analysis");
                assert!(reused.is_none());
                let words = crate::scratch_vec![42u64; 4096];
                assert!(Rc::ptr_eq(&parent.arena, words.0.allocator().0.as_ref().unwrap()));
            }
            assert!(Rc::ptr_eq(&parent.arena, &bump()));
            let result: Result<(), ()> = (|| {
                let _inner = StageArena::enter("error");
                let _words = crate::scratch_vec![42u64; 4096];
                Err(())
            })();
            assert!(result.is_err());
            assert!(Rc::ptr_eq(&parent.arena, &bump()));
            let panic = std::panic::catch_unwind(|| {
                let _inner = StageArena::enter("panic");
                let _table: ScratchMap<_, _> = (0..4096).map(|n| (n, n * 2)).collect();
                panic!("test unwind");
            });
            assert!(panic.is_err());
            assert!(Rc::ptr_eq(&parent.arena, &bump()));
        }
        assert!(CURRENT.with(|current| current.borrow().is_none()));
        assert_eq!(reclaimed(), ["error", "panic", "parent"]);
    }

    #[test]
    fn retained_custom_pass_scratch_remains_safe() {
        let (values, arena) = {
            let stage = StageArena::new();
            (crate::scratch_vec![7u64; 4096], Rc::downgrade(&stage.arena))
        };
        assert_eq!(values[4095], 7);
        assert!(arena.upgrade().is_some());
        drop(values);
        assert!(arena.upgrade().is_none());
    }

    #[test]
    fn concurrent_compilers_have_independent_arenas() {
        let threads: std::vec::Vec<_> = (0..4)
            .map(|index| {
                std::thread::spawn(move || {
                    capture();
                    let words = {
                        let _stage = StageArena::new();
                        let table: ScratchMap<_, _> = (0..1024).map(|n| (n, n + index)).collect();
                        let mut words = ScratchVec::new();
                        for n in 0..1024 {
                            words.push(table[&n]);
                        }
                        words.into_vec()
                    };
                    assert_eq!(words[1023], 1023 + index);
                    reclaimed();
                    words
                })
            })
            .collect();
        for thread in threads {
            assert_eq!(thread.join().unwrap().len(), 1024);
        }
    }

    #[test]
    fn published_front_hir_and_bytecode_do_not_retain_scratch() {
        capture();
        let source = r#"
            function twice(x: number) { return x * 2; }
            let sum = 0;
            for (let i = 0; i < 10; i++) { sum += twice(i); }
        "#;
        let parsed = crate::napalm_front_main::parse("arena.napalm", source);
        assert!(!parsed.has_errors(), "{:?}", parsed.diagnostics);
        let mut hir = crate::napalm_ir::Program::new();
        crate::napalm_builtin::install_hir_builtins(&mut hir);
        let lowered = crate::napalm_lowerer::lower_module(
            &mut hir,
            "arena.napalm",
            source,
            "arena",
            &parsed.module,
        );
        assert!(!lowered.has_errors(), "{:?}", lowered.diagnostics);
        let mut compiler = crate::napalm_pipeline::CompilationPipeline::default();
        let bytecode = compiler.compile(&mut hir).unwrap();
        let stages = reclaimed();
        for expected in [
            "front",
            "hir-lowering",
            "hir-optimization",
            "bytecode",
            "bytecode-optimization",
        ] {
            assert!(stages.contains(&expected), "stage {expected} did not run");
        }
        // All published objects and the reusable compiler still live here.
        crate::napalm_bytecode::BytecodeVerifier::verify_program(&bytecode).unwrap();
        assert!(!hir.functions.is_empty());
        assert!(!parsed.module.statements.is_empty());
    }

    #[test]
    fn lir_backends_publish_owned_results_and_release_scratch() {
        use crate::napalm_lir as lir;
        use cranelift::module::Module;
        capture();
        let mut function = lir::Function::new(
            "arena_lir",
            lir::Signature::new(&[], &[lir::types::I64], lir::CallConv::Host),
        );
        {
            let mut b = lir::FunctionBuilder::new(&mut function);
            let block = b.create_block();
            b.switch_to_block(block);
            b.append_block_params_for_function_params(block);
            let value = b.ins().iconst(lir::types::I64, 42);
            b.ins().return_(&[value]);
            b.finalize();
        }
        let function = lir::optimizing::optimized(function);
        let module = cranelift::jit::JITModule::new(
            cranelift::jit::JITBuilder::new(cranelift::module::default_libcall_names()).unwrap(),
        );
        let mut context = module.make_context();
        let host = module.target_config().default_call_conv;
        context.func.signature = lir::cranelift::cl_signature(&function.signature, host);
        let mut frontend = cranelift::frontend::FunctionBuilderContext::new();
        {
            let mut builder =
                cranelift::frontend::FunctionBuilder::new(&mut context.func, &mut frontend);
            lir::cranelift::emit(&function, &mut builder, host, |_, _, _| unreachable!());
            builder.finalize(module.target_config());
        }
        let text = lir::llvm::emit_module(
            &[&function],
            &lir::llvm::LlvmTarget {
                triple: "aarch64-unknown-linux-gnu",
                data_layout: "",
                cpu: "generic",
                features: "",
            },
        );
        let stages = reclaimed();
        for expected in ["lir-optimization", "lir-cranelift", "lir-llvm"] {
            assert!(stages.contains(&expected));
        }
        assert!(text.contains("@arena_lir"));
        assert!(context.func.dfg.num_insts() > 0);
        function.verify().unwrap();
    }
}
