//! Index a legal square by its rank in the mask. Rollouts consume the same random stream as picking from an ordered list.

use super::{Move, PASS};

const _: () = assert!(PASS == 64);

const SQUARES: [[Move; 8]; 256] = {
    let mut table = [[0; 8]; 256];
    let mut pattern = 1;
    while pattern < 256 {
        let mut bits = pattern;
        let mut rank = 0;
        while bits != 0 {
            table[pattern][rank] = bits.trailing_zeros() as Move;
            bits &= bits - 1;
            rank += 1;
        }
        pattern += 1;
    }
    table
};

#[inline]
pub(super) fn pick(mask: u64, word: u64) -> Move {
    let rest = mask & mask.wrapping_sub(1);
    if rest == 0 {
        // An empty mask has 64 trailing zeros, our pass action.
        return mask.trailing_zeros() as Move;
    }
    if rest.is_power_of_two() {
        return (if word & 1 == 0 { mask } else { rest }).trailing_zeros() as Move;
    }

    // Count set bits in every byte, then accumulate counts from the first rank through each successive rank. No sum exceeds 64.
    const ONES: u64 = 0x0101_0101_0101_0101;
    let pairs = mask - ((mask >> 1) & (ONES * 0x55));
    let nibbles = (pairs & (ONES * 0x33)) + ((pairs >> 2) & (ONES * 0x33));
    let bytes = (nibbles + (nibbles >> 4)) & (ONES * 0x0f);
    let counts = bytes.wrapping_mul(ONES);
    let rank = word % (counts >> 56);

    // Find the first cumulative count greater than the zero-based rank. Setting bit seven of each byte prevents borrowing across byte boundaries.
    let high = ONES << 7;
    let found = ((counts | high) - ONES * (rank + 1)) & high;
    let start = found.trailing_zeros() & !7;
    let before = ((counts << 8) >> start) & 255;
    let pattern = ((mask >> start) & 255) as usize;
    start as Move + SQUARES[pattern][(rank - before) as usize]
}

#[cfg(test)]
mod tests {
    use super::*;
    use arbolearn::rng::Rng;

    fn check(mask: u64) {
        let mut moves: Vec<Move> = (0..64).filter(|i| mask & (1 << i) != 0).collect();
        if moves.is_empty() {
            moves.push(PASS);
        }
        let n = moves.len() as u64;
        for word in (0..2 * n).chain([u64::MAX]) {
            assert_eq!(
                pick(mask, word),
                moves[(word % n) as usize],
                "{mask:x} word {word}"
            );
        }
    }

    #[test]
    fn all_byte_patterns_at_each_offset_and_mixed_ranks() {
        for row in 0..8 {
            for bits in 0..=255 {
                check(bits << (8 * row));
                check(!(bits << (8 * row)));
            }
        }
        let mut rng = Rng::new(38);
        for _ in 0..4096 {
            check(rng.next_u64());
        }
    }
}
