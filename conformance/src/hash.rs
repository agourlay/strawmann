//! FNV-1a and the checksums over it: the one hash behind every checksum,
//! cache key and row identity in the crate.

/// FNV-1a over the raw bytes. §4.3 wants checksums recorded per result row; the
/// specific function does not matter, only that it is stable and cheap.
pub fn checksum_f32(data: &[f32]) -> u64 {
    let mut h = Fnv1a::new();
    for &x in data {
        h.write(&x.to_le_bytes());
    }
    h.finish()
}

/// FNV-1a, 64-bit: the one hash behind every checksum, cache key and row
/// identity here. Written out rather than using `DefaultHasher`, whose output
/// std does not promise across versions. Its values are persisted (cache file
/// names, ground-truth checksums, the hashes of published rows), so the
/// constants and the byte order are pinned by a test.
pub struct Fnv1a(u64);

impl Fnv1a {
    pub fn new() -> Self {
        Fnv1a(0xcbf2_9ce4_8422_2325)
    }

    #[inline]
    pub fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 ^= u64::from(b);
            self.0 = self.0.wrapping_mul(0x0100_0000_01b3);
        }
    }

    /// `s` after its length as a little-endian u64, so a run of fields
    /// hashes apart where its bytes alone would not: `("ab", "c")` and
    /// `("a", "bc")` concatenate to the same bytes.
    pub fn write_str(&mut self, s: &str) {
        self.write(&(s.len() as u64).to_le_bytes());
        self.write(s.as_bytes());
    }

    pub fn finish(&self) -> u64 {
        self.0
    }
}

impl Default for Fnv1a {
    fn default() -> Self {
        Self::new()
    }
}

/// FNV-1a over the ids' little-endian bytes, as `checksum_f32` over floats.
pub fn checksum_ids(ids: &[u32]) -> u64 {
    let mut h = Fnv1a::new();
    for &x in ids {
        h.write(&x.to_le_bytes());
    }
    h.finish()
}

/// A stable 64-bit digest of a condition expression, for `cache_key_for`.
///
/// Written out rather than using `DefaultHasher`, whose output std explicitly
/// does not promise across versions — a cache key that changes when the
/// toolchain does silently recomputes every ground truth.
pub fn condition_hash(condition: &str) -> u64 {
    let mut h = Fnv1a::new();
    h.write(condition.as_bytes());
    h.finish()
}
