//! The hash function of the table of Markov keys.

use std::hash::Hasher;

/// The table pairs each key with a `u32`. Matching its alignment avoids padding the pair to 32 bytes on targets that align `u128` to 16. The key is always copied in full.
#[repr(C, packed(4))]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(super) struct Key(pub u128);

/// A `Hasher` for keys that are already hashes or exact encodings: it folds the bits instead of hashing them again.
#[derive(Clone, Copy, Debug, Default)]
pub struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u128(&mut self, x: u128) {
        // Exact encodings have their entropy in the low bits, hashes everywhere; a multiply spreads both.
        let folded = (x as u64) ^ ((x >> 64) as u64).rotate_left(29);
        self.0 = folded.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ (folded >> 32);
    }
}
