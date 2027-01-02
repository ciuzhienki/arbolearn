//! Resolve comparisons too close to an interval boundary for the fast floating-point scan.

use super::Rng;
use std::cmp::Ordering;

// A finite f64 is an integer multiple of 2^-1074 smaller than 2^1024. Even usize::MAX such weights fit in 2098 + 64 bits. Store least significant limbs first.
#[derive(Clone, Copy)]
struct Mass([u64; 34]);

impl Mass {
    const ZERO: Self = Self([0; 34]);

    fn add(&mut self, weight: f64) {
        if weight == 0. {
            return;
        }
        let bits = weight.to_bits();
        let exponent = (bits >> 52) as usize;
        let significand = (bits & ((1 << 52) - 1)) | (u64::from(exponent != 0) << 52);
        let shift = exponent.saturating_sub(1);
        let mut carry = u128::from(significand) << (shift % 64);
        for limb in self.0.iter_mut().skip(shift / 64) {
            carry += u128::from(*limb);
            *limb = carry as u64;
            carry >>= 64;
            if carry == 0 {
                return;
            }
        }
        debug_assert_eq!(carry, 0);
    }

    // For U = (word + tail) / 2^64, test U < self / total. The residual numerator is self * 2^64 - word * total. Only a result strictly between zero and total needs the next word of tail.
    fn below(&mut self, total: &Self, word: u64) -> Option<bool> {
        let mut high = 0u64;
        let mut carry = 0u128;
        for (limb, &mass) in self.0.iter_mut().zip(&total.0) {
            let product = u128::from(mass) * u128::from(word) + carry;
            let (value, borrow) = high.overflowing_sub(product as u64);
            high = std::mem::replace(limb, value);
            carry = (product >> 64) + u128::from(borrow);
        }
        match u128::from(high).cmp(&carry) {
            Ordering::Less => Some(false),
            Ordering::Greater => Some(true),
            Ordering::Equal if self.0 == Self::ZERO.0 => Some(false),
            Ordering::Equal if self.0.iter().rev().ge(total.0.iter().rev()) => Some(true),
            Ordering::Equal => None,
        }
    }
}

#[cold]
pub(super) fn draw(
    weights: impl Iterator<Item = f64> + Clone,
    first: u64,
    rng: &mut Rng,
) -> Option<(usize, f64)> {
    let mut total = Mass::ZERO;
    for w in weights.clone() {
        total.add(w);
    }
    let mut prefix = Mass::ZERO;
    let tail = rng.clone();
    let mut consumed = 0;
    for (i, weight) in weights.enumerate() {
        if weight > 0. {
            prefix.add(weight);
            let mut threshold = prefix;
            // Every boundary sees the same random fraction. Advance the caller only as far as the longest comparison.
            let mut next = tail.clone();
            let mut word = first;
            let mut used = 0;
            loop {
                if let Some(below) = threshold.below(&total, word) {
                    if below {
                        return Some((i, weight));
                    }
                    break;
                }
                word = next.next_u64();
                used += 1;
                if used > consumed {
                    rng.clone_from(&next);
                    consumed = used;
                }
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn forced(word: u64) -> Rng {
        Rng::from_state([0, 1, 0, word.rotate_right(23)]).unwrap()
    }

    #[test]
    fn small_intervals_survive_near_zero_one_and_half() {
        let tiny = 2f64.powi(-55);
        for (weights, word, slot) in [
            ([tiny, 0., 1.], 0, 0),
            ([tiny, 0., 1.], 511, 0),
            ([tiny, 0., 1.], 512, 2),
            ([0., 1., tiny], u64::MAX, 2),
            ([1., tiny, 1.], 1 << 63, 1),
            ([1., 0., 1.], 1 << 63, 2),
            ([1., 0., 1.], (1 << 63) - 1, 0),
        ] {
            let mut rng = forced(word);
            let (i, p) = rng.weighted_choice(weights.into_iter()).unwrap();
            assert_eq!(i, slot);
            assert_eq!(p, weights[slot] / weights.into_iter().sum::<f64>());
        }
    }

    #[test]
    fn an_ambiguous_word_is_extended_without_redrawing_the_prefix() {
        let mut rng = forced(0);
        let mut expected = rng.clone();
        assert_eq!(expected.next_u64(), 0);
        let next = expected.next_u64();
        assert!((1..(1 << 48)).contains(&next));
        let tiny = 2f64.powi(-80);
        assert_eq!(
            rng.weighted_choice([2f64.powi(-128), tiny, 1.].into_iter()),
            Some((1, tiny))
        );
        assert_eq!(rng, expected);
    }

    #[test]
    fn different_exponents_and_carries_match_integer_intervals() {
        for scale in [f64::from_bits(1), f64::MIN_POSITIVE, 1., 2f64.powi(1000)] {
            let weights = [3, 1, 13, 0, 2, 1, 37, 7];
            let mut start = 0u64;
            for (i, n) in weights.into_iter().enumerate() {
                if n != 0 {
                    let end = start + n;
                    for word in [start << 58, (end << 58).wrapping_sub(1)] {
                        let row = weights.into_iter().map(|n| n as f64 * scale);
                        let mut rng = forced(word);
                        let mut expected = rng.clone();
                        expected.next_u64();
                        assert_eq!(rng.weighted_index(row), Some(i));
                        assert_eq!(rng, expected);
                    }
                    start = end;
                }
            }
        }
    }

    // Independent reference for small integer rows. Compare successive digits from long division with a common stream of 64-bit random digits.
    fn reference(row: &[u64], word: u64) -> (Option<usize>, Rng) {
        let total = u128::from(row.iter().sum::<u64>());
        let mut prefix = 0;
        let mut longest = 0;
        let mut expected = forced(word);
        for (slot, &weight) in row.iter().enumerate() {
            if weight == 0 {
                continue;
            }
            prefix += u128::from(weight);
            let mut tail = prefix;
            let mut probe = forced(word);
            for depth in 1.. {
                let numerator = tail << 64;
                let digit = numerator / total;
                tail = numerator % total;
                let actual = u128::from(probe.next_u64());
                if depth > longest {
                    longest = depth;
                    expected.clone_from(&probe);
                }
                if actual < digit {
                    return (Some(slot), expected);
                }
                if actual > digit || tail == 0 {
                    break;
                }
            }
        }
        (None, expected)
    }

    #[test]
    fn random_rows_match_long_division_at_every_boundary_and_scale() {
        let mut seed = Rng::new(7319);
        for _ in 0..256 {
            let row = [(); 7].map(|_| {
                let v = seed.next_u64();
                if v.is_multiple_of(4) { 0 } else { v >> 12 }
            });
            let total = row.iter().sum::<u64>();
            if total == 0 {
                continue;
            }
            let mut prefix = 0u64;
            for weight in row {
                prefix += weight;
                let digit = ((u128::from(prefix) << 64) / u128::from(total)) as u64;
                for word in [
                    digit.wrapping_sub(1),
                    digit,
                    digit.wrapping_add(1),
                    seed.next_u64(),
                ] {
                    let expected = reference(&row, word);
                    for scale in [f64::from_bits(1), f64::MIN_POSITIVE, 1., 2f64.powi(970)] {
                        let mut rng = forced(word);
                        let result = rng.weighted_index(row.into_iter().map(|n| n as f64 * scale));
                        assert_eq!((result, rng), expected, "{row:?} {word} {scale:e}");
                    }
                }
            }
        }
    }

    #[test]
    fn tiny_mass_on_either_side_breaks_an_apparent_tie_in_overflowing_sums() {
        let big = f64::MAX;
        let small = f64::from_bits(1);
        // Check the exact threshold at 1/2. An interval starting there can contain the tiny middle action, but a second positive word skips it.
        let mut rng = forced(1 << 63);
        let mut expected = rng.clone();
        expected.next_u64();
        assert_ne!(expected.next_u64(), 0);
        assert_eq!(rng.weighted_index([big, small, big].into_iter()), Some(2));
        assert_eq!(rng, expected);
    }
}
