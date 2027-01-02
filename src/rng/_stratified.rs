use super::mix64;

/// One quantile in a nested stratified sequence, strictly between zero and one.
///
/// Draw two words once per decision and reuse them for every zero-based slot.
/// The first shifts all points, the second seeds the pseudorandom offsets.
/// Each slot is uniform over 2⁵² midpoints if the shift is uniform and
/// independent of the seed. Slots are correlated. For any prefix, counts
/// in 2ᵏ equal bins differ by at most one for k ≤ 52. Retrying a slot or
/// increasing the budget leaves earlier values unchanged.
///
/// Use a scalar inverse CDF that stays fixed while the sequence grows. Avoid
/// reusing a key across dimensions or treating the slots as independent
/// trials. For tiny categorical probabilities use
/// [`Rng::weighted_index`](crate::rng::Rng::weighted_index).
///
/// ```
/// use arbolearn::rng::{Rng, stratified_open01};
/// let mut rng = Rng::new(7);
/// let key = [rng.next_u64(), rng.next_u64()];
/// let mut bins: Vec<_> = (0..8)
///     .map(|i| (8. * stratified_open01(key, i)) as usize)
///     .collect();
/// bins.sort_unstable();
/// assert!(bins.into_iter().eq(0..8));
/// ```
#[must_use]
pub fn stratified_open01([shift, key]: [u64; 2], slot: usize) -> f64 {
    // XOR by a shared word preserves all strata. The first slot is shift.
    // Exactly 4096 shifts map to each representable midpoint for every slot.
    let raw = ticket(slot as u64, |i| mix64(key ^ i));
    let word = raw ^ mix64(key) ^ shift;
    // With a 53-bit ticket the half step can round into the adjacent bin.
    ((word >> 12) as f64 + 0.5) * (1. / (1_u64 << 52) as f64)
}

// Slot m+t, m a power of two and t<m, fills the opposite half of the
// m-way stratum containing slot t. Copy its common prefix, flip the split
// bit, and keep the new slot's lower bits. Walk back one set bit at a time.
// Each ancestor replaces just the still unresolved part of the prefix.
fn ticket(mut slot: u64, draw: impl Fn(u64) -> u64) -> u64 {
    let mut point = draw(slot);
    while slot != 0 {
        let split = 1_u64 << slot.ilog2();
        slot ^= split;
        let bit = split.reverse_bits();
        let lower = bit - 1;
        point = (point & lower) | ((draw(slot) ^ bit) & !lower);
    }
    point
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_prefix_stays_balanced_under_random_access() {
        for key in [[0, 0], [1, u64::MAX], [u64::MAX, 123], [75, 19]] {
            let mut counts: Vec<_> = (0..=10).map(|k| vec![0; 1 << k]).collect();
            let reverse: Vec<_> = (0..1025).rev().map(|i| stratified_open01(key, i)).collect();
            for i in 0..1025 {
                let x = stratified_open01(key, i);
                assert_eq!(x, reverse[1024 - i]);
                for bins in &mut counts {
                    let n = bins.len();
                    let j = (x * n as f64) as usize;
                    assert_eq!(bins[j], i / n);
                    bins[j] += 1;
                }
            }
        }
    }

    #[test]
    fn shift_is_a_permutation_and_midpoints_stay_inside_their_bins() {
        for slot in [0, 1, 7, 11, 256, u32::MAX as usize, usize::MAX] {
            let key = 93;
            let mask = ticket(slot as u64, |i| mix64(key ^ i)) ^ mix64(key);
            let mut bins = [0; 256];
            for i in 0_u64..256 {
                let x = stratified_open01([i << 56, key], slot);
                bins[(x * 256.) as usize] += 1;
            }
            assert_eq!(bins, [1; 256]);
            for word in [0, 1, (3 << 62) - 1, 3 << 62, u64::MAX] {
                let x = stratified_open01([word ^ mask, key], slot);
                assert!(0. < x && x < 1.);
                assert_eq!((x * (1_u64 << 52) as f64) as u64, word >> 12);
            }
        }
    }

    #[test]
    fn ideal_jitters_cover_each_subset_at_least_as_often_as_iid() {
        // All 8^4 independent tickets, every prefix and every subset of
        // eight bins. Compare integer counts to sampling with replacement.
        let mut subsets = [[0_u32; 256]; 4];
        for words in 0_u64..4096 {
            let mut seen = 0;
            for (slot, counts) in subsets.iter_mut().enumerate() {
                let raw = ticket(slot as u64, |i| (words >> (3 * i)) << 61);
                seen |= 1 << (raw >> 61);
                counts[seen] += 1;
            }
        }
        for (i, counts) in subsets.iter().enumerate() {
            for good in 0_usize..256 {
                let missed = counts
                    .iter()
                    .enumerate()
                    .filter(|(seen, _)| seen & good == 0)
                    .map(|(_, count)| count)
                    .sum::<u32>();
                let n = i as u32 + 1;
                let iid = (8 - good.count_ones()).pow(n) * 8_u32.pow(4 - n);
                assert!(missed <= iid);
            }
        }
    }
}
