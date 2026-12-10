//! Code-point indexing for non-ASCII Napalm Strings.
//!
//! Napalm Strings are UTF-8 and index by Unicode scalar value, so turning a
//! code-point index into a byte offset is O(n) without help. ASCII text needs
//! none (the cached code-point count equals the byte length). For everything
//! else each shared String buffer lazily builds a [`StrIndex`]:
//!
//! * **crumbs**: the byte offset of every [`CRUMB_STRIDE`]-th code point, built
//!   incrementally only as far as an access needs, so random access costs at
//!   most one stride of scanning;
//! * a **cursor** at the last resolved position, so sequential scans (forwards
//!   or backwards) cost O(1) per step.
//!
//! Only *valid* UTF-8 views use the index. A valid view always ends on a code
//! point boundary and valid UTF-8 segments the same way in every prefix, so a
//! single index serves every view of an append-only buffer. Invalid text keeps
//! the byte-wise decoding rules of the general paths.
//!
//! Readers never lock: crumbs live in fixed chunks that never move once
//! published, and `published` is released after the entries it covers are
//! written. Growth is serialized by a mutex and only ever appends.

use parking_lot::Mutex;
use std::sync::atomic::{AtomicPtr, AtomicU64, AtomicUsize, Ordering};

/// Code points between two crumbs. Bounds the scan of a random access.
pub(crate) const CRUMB_STRIDE: usize = 64;
/// Entries in the first crumb chunk; chunk `k` holds `CRUMB_FIRST << k`.
const CRUMB_FIRST: usize = 64;
const CRUMB_FIRST_BITS: u32 = CRUMB_FIRST.trailing_zeros();
/// Enough chunks for any addressable buffer.
const CRUMB_CHUNKS: usize = 48;
/// A cursor this close to the target (in code points) beats a crumb lookup.
const CURSOR_REACH: usize = 2 * CRUMB_STRIDE;
const NO_CURSOR: u64 = u64::MAX;

const LEAD_MASK: u64 = 0x8080_8080_8080_8080;

/// True for UTF-8 continuation bytes (`10xxxxxx`).
#[inline(always)]
pub(crate) fn is_continuation(byte: u8) -> bool {
    (byte as i8) < -64
}

/// Number of code points that start in `bytes` (bytes that are not UTF-8
/// continuations). For valid UTF-8 this is the code-point count.
#[inline]
pub(crate) fn count_leads(bytes: &[u8]) -> usize {
    let mut chunks = bytes.chunks_exact(8);
    let mut continuations = 0usize;
    for chunk in &mut chunks {
        continuations += word_continuations(u64::from_le_bytes(chunk.try_into().unwrap())) as usize;
    }
    continuations += chunks.remainder().iter().filter(|&&byte| is_continuation(byte)).count();
    bytes.len() - continuations
}

/// Continuation bytes in a word: bit 7 set and bit 6 clear.
#[inline(always)]
fn word_continuations(word: u64) -> u32 {
    (word & !(word << 1) & LEAD_MASK).count_ones()
}

/// Byte offset of the code point `steps` code points after the one starting at
/// `from` (a code point boundary) in valid UTF-8, or `bytes.len()` past the end.
#[inline]
pub(crate) fn advance(bytes: &[u8], mut from: usize, mut steps: usize) -> usize {
    // Whole words first: a word with `leads <= steps` lead bytes is skipped
    // entirely. Landing inside a code point is fine: its lead was counted and
    // the byte-wise tail skips its continuations.
    while steps >= 8 && from + 8 <= bytes.len() {
        let word = u64::from_le_bytes(bytes[from..from + 8].try_into().unwrap());
        let leads = 8 - word_continuations(word) as usize;
        if leads > steps {
            break;
        }
        steps -= leads;
        from += 8;
    }
    loop {
        while from < bytes.len() && is_continuation(bytes[from]) {
            from += 1;
        }
        if steps == 0 || from >= bytes.len() {
            return from.min(bytes.len());
        }
        from += 1;
        steps -= 1;
    }
}

/// Byte offset of the code point `steps` code points before the one starting
/// at `from` (a code point boundary, or `bytes.len()`) in valid UTF-8.
#[inline]
fn retreat(bytes: &[u8], mut from: usize, steps: usize) -> usize {
    for _ in 0..steps {
        if from == 0 {
            return 0;
        }
        from -= 1;
        while from > 0 && is_continuation(bytes[from]) {
            from -= 1;
        }
    }
    from
}

#[inline(always)]
fn pack_cursor(code_point: usize, byte: usize) -> u64 {
    if code_point > u32::MAX as usize || byte > u32::MAX as usize {
        return NO_CURSOR;
    }
    ((code_point as u64) << 32) | byte as u64
}

#[inline(always)]
fn unpack_cursor(cursor: u64) -> Option<(usize, usize)> {
    (cursor != NO_CURSOR).then(|| ((cursor >> 32) as usize, (cursor & 0xFFFF_FFFF) as usize))
}

/// Code-point index of one shared String buffer. See the module docs.
pub(crate) struct StrIndex {
    cursor: AtomicU64,
    published: AtomicUsize,
    grow: Mutex<()>,
    chunks: [AtomicPtr<usize>; CRUMB_CHUNKS],
}

impl StrIndex {
    pub(crate) fn new() -> Self {
        Self {
            cursor: AtomicU64::new(0),
            published: AtomicUsize::new(0),
            grow: Mutex::new(()),
            chunks: std::array::from_fn(|_| AtomicPtr::new(std::ptr::null_mut())),
        }
    }

    #[inline(always)]
    fn chunk_of(crumb: usize) -> (usize, usize) {
        let biased = crumb + CRUMB_FIRST;
        let chunk = (usize::BITS - 1 - biased.leading_zeros() - CRUMB_FIRST_BITS) as usize;
        (chunk, biased - (CRUMB_FIRST << chunk))
    }

    /// Byte offset of crumb `crumb`. The caller saw `published > crumb`.
    #[inline(always)]
    fn crumb(&self, crumb: usize) -> usize {
        let (chunk, slot) = Self::chunk_of(crumb);
        let base = self.chunks[chunk].load(Ordering::Relaxed);
        // SAFETY: published crumbs live in allocated chunks that never move or
        // change; the Acquire load of `published` ordered their writes.
        unsafe { *base.add(slot) }
    }

    /// Writes crumb `crumb` (only under `grow`, before publishing it).
    fn write_crumb(&self, crumb: usize, byte: usize) {
        let (chunk, slot) = Self::chunk_of(crumb);
        let mut base = self.chunks[chunk].load(Ordering::Relaxed);
        if base.is_null() {
            let entries = CRUMB_FIRST << chunk;
            let storage = vec![0usize; entries].into_boxed_slice();
            base = Box::into_raw(storage).cast::<usize>();
            self.chunks[chunk].store(base, Ordering::Release);
        }
        // SAFETY: `slot < CRUMB_FIRST << chunk`; unpublished, so no reader.
        unsafe { base.add(slot).write(byte) };
    }

    /// Ensures crumbs up to `crumb` exist, scanning the valid view `bytes`.
    /// Returns the number of published crumbs.
    #[cold]
    fn extend(&self, bytes: &[u8], crumb: usize) -> usize {
        let _guard = self.grow.lock();
        let mut published = self.published.load(Ordering::Acquire);
        if published > crumb {
            return published;
        }
        let mut byte = if published == 0 {
            self.write_crumb(0, 0);
            published = 1;
            self.published.store(published, Ordering::Release);
            0
        } else {
            self.crumb(published - 1)
        };
        while published <= crumb {
            byte = advance(bytes, byte, CRUMB_STRIDE);
            if byte >= bytes.len() {
                break;
            }
            self.write_crumb(published, byte);
            published += 1;
            self.published.store(published, Ordering::Release);
        }
        published
    }

    /// Byte offset of code point `index` in the valid UTF-8 view `bytes`
    /// holding `code_points` code points (`index <= code_points`).
    pub(crate) fn byte_offset(&self, bytes: &[u8], code_points: usize, index: usize) -> usize {
        if index == 0 {
            return 0;
        }
        if index >= code_points {
            return bytes.len();
        }
        let byte = match unpack_cursor(self.cursor.load(Ordering::Relaxed)) {
            Some((at, byte)) if byte <= bytes.len() && at <= index && index - at <= CURSOR_REACH => {
                advance(bytes, byte, index - at)
            }
            Some((at, byte)) if byte <= bytes.len() && at > index && at - index <= CRUMB_STRIDE => {
                retreat(bytes, byte, at - index)
            }
            _ => {
                let crumb = index / CRUMB_STRIDE;
                let mut published = self.published.load(Ordering::Acquire);
                if published <= crumb {
                    published = self.extend(bytes, crumb);
                }
                debug_assert!(published > crumb, "a crumb below code_points must exist");
                advance(bytes, self.crumb(crumb), index - crumb * CRUMB_STRIDE)
            }
        };
        self.cursor.store(pack_cursor(index, byte), Ordering::Relaxed);
        byte
    }

    /// Code-point index of the boundary at byte offset `byte` in the valid
    /// UTF-8 view `bytes` (`byte` must be a code point boundary or the end).
    pub(crate) fn code_point_at_byte(&self, bytes: &[u8], byte: usize) -> usize {
        if byte == 0 {
            return 0;
        }
        if let Some((at, from)) = unpack_cursor(self.cursor.load(Ordering::Relaxed)) {
            if from <= byte && byte - from <= 4 * CURSOR_REACH {
                return at + count_leads(&bytes[from..byte]);
            }
        }
        // Grow until a crumb lies past `byte` (or the view ends), then
        // binary-search the last crumb at or before it.
        let mut published = self.published.load(Ordering::Acquire);
        while published == 0 || (self.crumb(published - 1) < byte && published * CRUMB_STRIDE <= bytes.len()) {
            let grown = self.extend(bytes, published);
            if grown == published {
                break;
            }
            published = grown;
        }
        let (mut lo, mut hi) = (0usize, published);
        while hi - lo > 1 {
            let mid = (lo + hi) / 2;
            if self.crumb(mid) <= byte { lo = mid } else { hi = mid }
        }
        let from = self.crumb(lo);
        let index = lo * CRUMB_STRIDE + count_leads(&bytes[from..byte]);
        self.cursor.store(pack_cursor(index, byte), Ordering::Relaxed);
        index
    }
}

impl Drop for StrIndex {
    fn drop(&mut self) {
        for (chunk, pointer) in self.chunks.iter().enumerate() {
            let base = pointer.load(Ordering::Relaxed);
            if !base.is_null() {
                let entries = CRUMB_FIRST << chunk;
                // SAFETY: allocated by `write_crumb` as a boxed slice of `entries`.
                drop(unsafe { Box::from_raw(std::ptr::slice_from_raw_parts_mut(base, entries)) });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn reference_offset(text: &str, index: usize) -> usize {
        text.char_indices().nth(index).map_or(text.len(), |(byte, _)| byte)
    }

    fn sample(len: usize) -> String {
        let alphabet = ['a', 'ñ', '€', '𝄞', 'z', ' ', 'é', '中'];
        (0..len).map(|i| alphabet[(i * 7 + i / 3) % alphabet.len()]).collect()
    }

    #[test]
    fn count_leads_matches_char_count() {
        for len in [0, 1, 7, 8, 9, 63, 64, 65, 1000] {
            let text = sample(len);
            assert_eq!(count_leads(text.as_bytes()), text.chars().count());
        }
    }

    #[test]
    fn advance_and_retreat_match_char_indices() {
        let text = sample(500);
        let bytes = text.as_bytes();
        let n = text.chars().count();
        for from in [0, 1, 5, 63, 64, 200, 499] {
            let start = reference_offset(&text, from);
            for steps in [0, 1, 2, 7, 8, 9, 31, 64, 100, 600] {
                assert_eq!(advance(bytes, start, steps), reference_offset(&text, (from + steps).min(n)));
                assert_eq!(retreat(bytes, start, steps), reference_offset(&text, from.saturating_sub(steps)));
            }
        }
    }

    #[test]
    fn index_resolves_random_and_sequential_access() {
        let text = sample(5000);
        let bytes = text.as_bytes();
        let n = text.chars().count();
        let index = StrIndex::new();
        for i in 0..=n {
            assert_eq!(index.byte_offset(bytes, n, i), reference_offset(&text, i));
        }
        let fresh = StrIndex::new();
        for k in 0..2000usize {
            let i = (k * 7919) % (n + 1);
            assert_eq!(fresh.byte_offset(bytes, n, i), reference_offset(&text, i), "random {i}");
        }
        for i in (0..=n).rev() {
            assert_eq!(fresh.byte_offset(bytes, n, i), reference_offset(&text, i), "reverse {i}");
        }
    }

    #[test]
    fn index_maps_boundaries_back_to_code_points() {
        let text = sample(3000);
        let bytes = text.as_bytes();
        let index = StrIndex::new();
        for (expected, (byte, _)) in text.char_indices().enumerate().step_by(37) {
            assert_eq!(index.code_point_at_byte(bytes, byte), expected);
        }
        assert_eq!(index.code_point_at_byte(bytes, bytes.len()), text.chars().count());
    }

    #[test]
    fn one_index_serves_every_valid_prefix() {
        let text = sample(4000);
        let index = StrIndex::new();
        // A long view builds crumbs; shorter prefixes reuse them and vice versa.
        let long = text.as_bytes();
        let long_n = text.chars().count();
        assert_eq!(index.byte_offset(long, long_n, 3500), reference_offset(&text, 3500));
        let cut = reference_offset(&text, 1234);
        let short = &long[..cut];
        for i in [0, 1, 64, 700, 1233, 1234] {
            assert_eq!(index.byte_offset(short, 1234, i), reference_offset(&text, i));
        }
    }
}
