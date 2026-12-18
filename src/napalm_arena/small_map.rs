//! Preserve the compiler's inline SIMD tables. Only overflow buffers use Bump.

use super::ScratchMap;
use std::fmt;
use std::hash::Hash;

type Inline<const N: usize, K, V> = ::small_map::SmallMap<N, K, V>;

#[derive(Clone)]
pub enum ScratchSmallMapN<const N: usize, K, V> {
    Inline(Inline<N, K, V>),
    Arena(ScratchMap<K, V>),
}
pub type ScratchSmallMap<K, V> = ScratchSmallMapN<64, K, V>;
pub type ScratchSmallMap16<K, V> = ScratchSmallMapN<16, K, V>;

impl<const N: usize, K, V> Default for ScratchSmallMapN<N, K, V> {
    #[inline]
    fn default() -> Self {
        Self::Inline(Inline::default())
    }
}

impl<const N: usize, K, V> ScratchSmallMapN<N, K, V> {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline(map) => map.len(),
            Self::Arena(map) => map.len(),
        }
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Inline(map) => map.clear(),
            Self::Arena(map) => map.clear(),
        }
    }
    #[inline]
    pub fn iter(&self) -> <&Self as IntoIterator>::IntoIter {
        self.into_iter()
    }
    #[inline]
    pub fn keys(&self) -> impl Iterator<Item = &K> {
        self.iter().map(|(key, _)| key)
    }
    #[inline]
    pub fn values(&self) -> impl Iterator<Item = &V> {
        self.iter().map(|(_, value)| value)
    }
}

impl<const N: usize, K: Eq + Hash, V> ScratchSmallMapN<N, K, V> {
    #[inline]
    pub fn get<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(&self, key: &Q) -> Option<&V> {
        match self {
            Self::Inline(map) => map.get(key),
            Self::Arena(map) => map.get(key),
        }
    }
    #[inline]
    pub fn get_mut<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(
        &mut self,
        key: &Q,
    ) -> Option<&mut V> {
        match self {
            Self::Inline(map) => map.get_mut(key),
            Self::Arena(map) => map.get_mut(key),
        }
    }
    #[inline]
    pub fn contains_key<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(&self, key: &Q) -> bool {
        self.get(key).is_some()
    }
    #[inline]
    pub fn insert(&mut self, key: K, value: V) -> Option<V> {
        match self {
            Self::Inline(map) if map.len() < N || map.contains_key(&key) => map.insert(key, value),
            Self::Arena(map) => map.insert(key, value),
            Self::Inline(_) => self.spill().insert(key, value),
        }
    }

    // Keep allocation and migration out of the hot inline-table operations.
    #[cold]
    fn spill(&mut self) -> &mut ScratchMap<K, V> {
        let arena = ScratchMap::with_capacity_and_hasher_in(
            N.saturating_mul(2),
            Default::default(),
            Default::default(),
        );
        let old = std::mem::replace(self, Self::Arena(arena));
        let Self::Inline(inline) = old else {
            unreachable!()
        };
        let Self::Arena(map) = self else {
            unreachable!()
        };
        map.extend(inline);
        map
    }
    #[inline]
    pub fn remove<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(&mut self, key: &Q) -> Option<V> {
        match self {
            Self::Inline(map) => map.remove(key),
            Self::Arena(map) => map.remove(key),
        }
    }
    #[inline]
    pub fn remove_entry<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(
        &mut self,
        key: &Q,
    ) -> Option<(K, V)> {
        match self {
            Self::Inline(map) => map.remove_entry(key),
            Self::Arena(map) => map.remove_entry(key),
        }
    }
    #[inline]
    pub fn retain(&mut self, keep: impl FnMut(&K, &mut V) -> bool) {
        match self {
            Self::Inline(map) => map.retain(keep),
            Self::Arena(map) => map.retain(keep),
        }
    }
}

impl<const N: usize, K: Eq + Hash, V> Extend<(K, V)> for ScratchSmallMapN<N, K, V> {
    #[inline]
    fn extend<I: IntoIterator<Item = (K, V)>>(&mut self, iter: I) {
        for (key, value) in iter {
            self.insert(key, value);
        }
    }
}
impl<const N: usize, K: Eq + Hash, V> FromIterator<(K, V)> for ScratchSmallMapN<N, K, V> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = (K, V)>>(iter: I) -> Self {
        let mut map = Self::new();
        map.extend(iter);
        map
    }
}
impl<const N: usize, K: fmt::Debug, V: fmt::Debug> fmt::Debug for ScratchSmallMapN<N, K, V> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_map().entries(self.iter()).finish()
    }
}
impl<const N: usize, K: Eq + Hash, V, Q: ?Sized + Hash + ::small_map::Equivalent<K>>
    std::ops::Index<&Q> for ScratchSmallMapN<N, K, V>
{
    type Output = V;
    #[inline]
    fn index(&self, key: &Q) -> &V {
        self.get(key).expect("missing scratch table key")
    }
}

pub enum Either<A, B> {
    Inline(A),
    Arena(B),
}
impl<T, A: Iterator<Item = T>, B: Iterator<Item = T>> Iterator for Either<A, B> {
    type Item = T;
    #[inline]
    fn next(&mut self) -> Option<T> {
        match self {
            Self::Inline(iter) => iter.next(),
            Self::Arena(iter) => iter.next(),
        }
    }
    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Inline(iter) => iter.size_hint(),
            Self::Arena(iter) => iter.size_hint(),
        }
    }
}
impl<T, A: ExactSizeIterator<Item = T>, B: ExactSizeIterator<Item = T>> ExactSizeIterator
    for Either<A, B>
{
}
impl<const N: usize, K, V> IntoIterator for ScratchSmallMapN<N, K, V> {
    type Item = (K, V);
    type IntoIter = Either<
        <Inline<N, K, V> as IntoIterator>::IntoIter,
        hashbrown::hash_map::IntoIter<K, V, super::ScratchAllocator>,
    >;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Inline(map) => Either::Inline(map.into_iter()),
            Self::Arena(map) => Either::Arena(map.into_iter()),
        }
    }
}
impl<'a, const N: usize, K, V> IntoIterator for &'a ScratchSmallMapN<N, K, V> {
    type Item = (&'a K, &'a V);
    type IntoIter = Either<
        <&'a Inline<N, K, V> as IntoIterator>::IntoIter,
        hashbrown::hash_map::Iter<'a, K, V>,
    >;
    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            ScratchSmallMapN::Inline(map) => Either::Inline(map.iter()),
            ScratchSmallMapN::Arena(map) => Either::Arena(map.iter()),
        }
    }
}

#[derive(Clone)]
pub struct ScratchSmallSetN<const N: usize, K>(ScratchSmallMapN<N, K, ()>);
pub type ScratchSmallSet<K> = ScratchSmallSetN<64, K>;
pub type ScratchSmallSet16<K> = ScratchSmallSetN<16, K>;
impl<const N: usize, K> Default for ScratchSmallSetN<N, K> {
    #[inline]
    fn default() -> Self {
        Self(ScratchSmallMapN::default())
    }
}
impl<const N: usize, K> ScratchSmallSetN<N, K> {
    #[inline]
    pub fn new() -> Self {
        Self::default()
    }
    #[inline]
    pub fn len(&self) -> usize {
        self.0.len()
    }
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
    #[inline]
    pub fn clear(&mut self) {
        self.0.clear();
    }
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &K> {
        self.0.keys()
    }
}
impl<const N: usize, K: Eq + Hash> ScratchSmallSetN<N, K> {
    #[inline]
    pub fn insert(&mut self, key: K) -> bool {
        self.0.insert(key, ()).is_none()
    }
    #[inline]
    pub fn contains<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(&self, key: &Q) -> bool {
        self.0.contains_key(key)
    }
    #[inline]
    pub fn remove<Q: ?Sized + Hash + ::small_map::Equivalent<K>>(&mut self, key: &Q) -> bool {
        self.0.remove(key).is_some()
    }
    #[inline]
    pub fn retain(&mut self, mut keep: impl FnMut(&K) -> bool) {
        self.0.retain(|key, _| keep(key));
    }
}
impl<const N: usize, K: Eq + Hash> Extend<K> for ScratchSmallSetN<N, K> {
    #[inline]
    fn extend<I: IntoIterator<Item = K>>(&mut self, iter: I) {
        for key in iter {
            self.insert(key);
        }
    }
}
impl<const N: usize, K: Eq + Hash> FromIterator<K> for ScratchSmallSetN<N, K> {
    #[inline]
    fn from_iter<I: IntoIterator<Item = K>>(iter: I) -> Self {
        let mut set = Self::new();
        set.extend(iter);
        set
    }
}
impl<const N: usize, K: fmt::Debug> fmt::Debug for ScratchSmallSetN<N, K> {
    #[inline]
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_set().entries(self.iter()).finish()
    }
}
