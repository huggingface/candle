//! Minimal FxHash-style hasher for hot hash maps keyed by small integers.
//!
//! The standard library's default SipHash is collision-resistant but costs
//! several times more per byte; the Vulkan runtime only needs a fast,
//! non-cryptographic hash for pipeline/descriptor cache lookups.

use std::hash::{BuildHasher, Hasher};

const K: u64 = 0x51_7c_c1_b7_27_22_0a_95;

#[derive(Default)]
pub struct FxHasher {
    hash: u64,
}

impl Hasher for FxHasher {
    fn write(&mut self, bytes: &[u8]) {
        let (chunks, remainder) = bytes.as_chunks::<8>();
        for chunk in chunks {
            self.write_u64(u64::from_ne_bytes(*chunk));
        }
        if !remainder.is_empty() {
            let mut word = 0u64;
            for (index, byte) in remainder.iter().enumerate() {
                word |= (*byte as u64) << (index * 8);
            }
            self.write_u64(word);
        }
    }

    fn write_u64(&mut self, value: u64) {
        self.hash = (self.hash.rotate_left(5) ^ value).wrapping_mul(K);
    }

    fn finish(&self) -> u64 {
        self.hash
    }
}

#[derive(Clone, Default)]
pub struct FxBuildHasher;

impl BuildHasher for FxBuildHasher {
    type Hasher = FxHasher;

    fn build_hasher(&self) -> FxHasher {
        FxHasher::default()
    }
}
