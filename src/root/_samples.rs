//! Exact sums for equally weighted returns. Batches and streams use them from the start. A search path switches to them when a coordinate overflows.

mod bounded;
mod paired;
mod stream;
mod total;
pub use bounded::BoundedReturns;
pub use paired::{Comparison, PairedSamples};
pub use stream::BranchSamples;
pub(crate) use total::SampleTotal;

use super::{Branch, Error, Utility, finite};
use std::cmp::Ordering;

impl<A, U: Utility> Branch<A, U> {
    /// Summarize repeated returns for an action. Each observation counts as one visit. Round each player's mean to `f64` only once, so reordering the same returns cannot break a tie.
    ///
    /// # Errors
    ///
    /// Returns [`Error::NoVisits`] for an empty sample, [`Error::Dimensions`] for a utility with no players, and [`Error::NonFinite`] for a non-finite coordinate.
    ///
    /// ```
    /// use arbolearn::root::{Branch, Rule};
    /// let a = Branch::from_returns("short", &[0., 0., 1.])?;
    /// let b = Branch::from_returns("long", &[1., 0., 0.])?;
    /// assert_eq!(a.visits, 3);
    /// assert_eq!(a.value, b.value);
    /// assert_eq!(Rule::GREEDY.targets(0, [a, b])?.policy,
    ///            [("short", 0.5), ("long", 0.5)]);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    pub fn from_returns(action: A, values: &[U]) -> Result<Self, Error> {
        if values.is_empty() {
            return Err(Error::NoVisits);
        }
        if U::PLAYERS == 0 {
            return Err(Error::Dimensions);
        }
        if !values.iter().copied().all(finite) {
            return Err(Error::NonFinite);
        }
        Ok(Self {
            action,
            value: U::from_coordinates(|p| Samples::mean(values, |v| v.of(p))),
            visits: values.len() as u64,
        })
    }
}

// In units of `2^-1074`, each finite `f64` magnitude occupies at most 2098 bits. Up to `usize::MAX` branches can each have `u64::MAX` visits. Two 35-word totals cover the `2098 + 128` bits needed for each sign before cancellation.
type Words = [u64; 35];

#[derive(Clone, Debug)]
pub(crate) struct Samples {
    positive: Words,
    negative: Words,
}

impl Samples {
    pub(crate) fn new() -> Self {
        Self {
            positive: [0; 35],
            negative: [0; 35],
        }
    }

    pub(crate) fn mean<T>(values: &[T], read: impl Fn(&T) -> f64) -> f64 {
        let mut samples = Self::new();
        for x in values {
            samples.add(read(x));
        }
        samples.average(values.len())
    }

    // Callers validate each observation first. The smallest normal values and subnormal values use the same spacing of `2^-1074`.
    pub(crate) fn add(&mut self, x: f64) {
        let (significand, shift) = super::_binary::parts(x);
        super::_binary::add(self.magnitude(x), significand, shift);
    }

    fn magnitude(&mut self, x: f64) -> &mut Words {
        if x.is_sign_negative() {
            &mut self.negative
        } else {
            &mut self.positive
        }
    }

    pub(crate) fn add_counted(&mut self, x: f64, n: u64) {
        let (a, shift) = super::_binary::parts(x);
        let product = u128::from(a) * u128::from(n);
        let dst = self.magnitude(x);
        super::_binary::add(dst, product as u64, shift);
        super::_binary::add(dst, (product >> 64) as u64, shift + 64);
    }

    // Use the same division for visit probabilities and inverse sampling weights. The common case fits exactly in two floating-point operands.
    #[inline]
    pub(crate) fn count_ratio(numerator: u128, denominator: u128) -> f64 {
        debug_assert!(denominator > 0);
        arbolearn_sampling::count_ratio(numerator, denominator).unwrap_or(f64::NAN)
    }

    // The full accumulator is an independent oracle for the integer fast path.
    #[cfg(test)]
    fn wide_ratio(numerator: u128, denominator: u128) -> f64 {
        // The integer numerator starts 1074 bits above the smallest subnormal.
        let mut words: Words = [0; 35];
        super::_binary::add(&mut words, numerator as u64, 1074);
        super::_binary::add(&mut words, (numerator >> 64) as u64, 1074 + 64);
        divide(&mut words, denominator)
    }

    pub(crate) fn average(self, count: usize) -> f64 {
        self.finish(count as u128)
    }

    // Sum visits directly from their counts. All slots with positive weight have already passed the finite check.
    #[cold]
    pub(super) fn counted(rows: impl Iterator<Item = (u64, f64)>) -> f64 {
        let mut samples = Self::new();
        let mut total = 0u128;
        for (n, x) in rows {
            if n == 0 {
                continue;
            }
            total += u128::from(n);
            samples.add_counted(x, n);
        }
        samples.finish(total)
    }

    pub(crate) fn sign(&self) -> Ordering {
        self.positive.iter().rev().cmp(self.negative.iter().rev())
    }

    // Divide the signed total by the number of observations. Callers supply a positive count, including visits represented by any earlier partial sum.
    pub(crate) fn finish(mut self, count: u128) -> f64 {
        let cmp = self.sign();
        if cmp == Ordering::Equal {
            return 0.;
        }
        let (large, small) = if cmp == Ordering::Greater {
            (&mut self.positive, &self.negative)
        } else {
            (&mut self.negative, &self.positive)
        };
        super::_binary::subtract(large, small);
        let magnitude = divide(large, count);
        if cmp == Ordering::Less {
            -magnitude
        } else {
            magnitude
        }
    }
}

// Divide the integer sum by the sample count. Keep the remainder to resolve halfway cases even when the mean rounds to a subnormal value.
fn divide(words: &mut Words, count: u128) -> f64 {
    let mut remainder = 0u128;
    let mut started = false;
    for word in words.iter_mut().rev() {
        if *word == 0 && remainder == 0 {
            if started {
                break;
            }
            continue;
        }
        if count <= u128::from(u64::MAX) {
            let x = (remainder << 64) | u128::from(*word);
            *word = (x / count) as u64;
            remainder = x % count;
        } else {
            // A 128-bit visit total can require a 129th bit during a shift. Include that saved high bit in the subtraction.
            let original = *word;
            *word = 0;
            for shift in (0..64).rev() {
                let carry = remainder >> 127;
                remainder = (remainder << 1) | u128::from((original >> shift) & 1);
                if carry != 0 || remainder >= count {
                    remainder = remainder.wrapping_sub(count);
                    *word |= 1u64 << shift;
                }
            }
        }
        // Once we have 53 significant bits and a rounding bit, all lower bits only tell us whether the tail is zero. The undivided words and the remainder answer that question exactly.
        if started || *word >= 1 << f64::MANTISSA_DIGITS {
            break;
        }
        started = *word != 0;
    }
    super::_binary::rounded(words, 0, remainder, count)
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::utility::GeneralSum;

    fn mean(xs: &[f64]) -> f64 {
        Branch::from_returns((), xs).unwrap().value
    }

    #[test]
    fn averages_survive_loss_of_significance_and_intermediate_overflow() {
        let m = f64::MAX;
        for values in [[m, m, 1., -m, -m], [m, -m, -m, 1., m], [1., m, -m, m, -m]] {
            assert_eq!(mean(&values), 0.2);
        }
        for n in [1, 2, 3, 7, 47, 256, 65_537] {
            for x in [f64::from_bits(1), f64::MIN_POSITIVE, 0.1, 1., m, -m] {
                assert_eq!(mean(&vec![x; n]), x);
            }
        }
        let mixed = [
            GeneralSum([0., m]),
            GeneralSum([1., m]),
            GeneralSum([0., m]),
        ];
        let q = Branch::from_returns(4, &mixed).unwrap();
        assert_eq!(q.visits, 3);
        assert_eq!(q.value, GeneralSum([1. / 3., m]));
    }

    #[test]
    fn direct_visit_division_matches_long_division_at_rounding_boundaries() {
        for d in [
            (1_u128 << 53) + 1,
            1 << 54,
            u128::from(u64::MAX),
            (1 << 75) - 1,
        ] {
            let half = d / 2;
            for n in [
                1,
                3,
                u128::from(u32::MAX),
                half - 1,
                half,
                half + 1,
                half + 3,
                d - 1,
            ] {
                assert_eq!(Samples::count_ratio(n, d), Samples::wide_ratio(n, d));
            }
        }
    }

    #[test]
    fn probability_division_covers_each_normalization_shift() {
        let mut random = crate::rng::Rng::new(1776);
        for bits in 54..=76 {
            let base = 1_u128 << (bits - 1);
            for d in [base, base + 1, 2 * base - 1] {
                for i in 0..bits - 1 {
                    let leading = 1_u128 << i;
                    let tail = u128::from(random.next_u64()) & (leading - 1);
                    let n = leading | tail;
                    assert_eq!(Samples::count_ratio(n, d), Samples::wide_ratio(n, d));
                }
            }
        }
    }

    #[test]
    fn full_width_ratios_match_the_exact_accumulator() {
        let mut random = crate::rng::Rng::new(279);
        let mut draw = || (u128::from(random.next_u64()) << 64) | u128::from(random.next_u64());
        for bits in 0..128 {
            for _ in 0..64 {
                let n = draw() >> bits;
                let d = draw().max(1);
                for (num, den) in [(n, d), (d, n.max(1)), (n, u128::MAX)] {
                    assert_eq!(
                        Samples::count_ratio(num, den),
                        Samples::wide_ratio(num, den)
                    );
                }
            }
        }
    }

    #[test]
    fn trimming_a_quotient_preserves_rounding_and_every_nonzero_tail() {
        // Use a full bitwise division so the reference processes every low word.
        fn full(mut words: Words, count: u128) -> f64 {
            let mut rem = 0_u128;
            for word in words.iter_mut().rev() {
                let bits = *word;
                *word = 0;
                for i in (0..64).rev() {
                    let carry = rem >> 127;
                    rem = (rem << 1) | u128::from((bits >> i) & 1);
                    if carry != 0 || rem >= count {
                        *word |= 1_u64 << i;
                        rem = rem.wrapping_sub(count);
                    }
                }
            }
            super::super::_binary::rounded(&words, 0, rem, count)
        }

        let mut rng = crate::rng::Rng::new(171);
        for count in [1, 3, 17, (1 << 53) + 1, 1 << 64, (1 << 123) + 5, u128::MAX] {
            for i in 0..35 {
                let mut words: Words =
                    std::array::from_fn(|j| if j <= i { rng.next_u64() } else { 0 });
                let expected = full(words, count);
                assert_eq!(divide(&mut words, count), expected);
            }
        }
        // At a tie the unprocessed low word can flip the rounded value. Run with the rounding bit in the first word and in the second.
        for lead in [1_u64 << 53, 1_u64 << 52] {
            for last in [0, 1] {
                let mut words = [0; 35];
                words[0] = last;
                words[15] = lead + u64::from(lead == 1 << 53);
                words[14] = if lead == 1 << 52 { 1 << 63 } else { 0 };
                let expected = full(words, 1);
                assert_eq!(divide(&mut words, 1), expected);
            }
        }
    }

    #[test]
    fn division_rounds_halfway_cases_to_even_across_binades() {
        let small = f64::from_bits(1);
        assert_eq!(mean(&[small, 0.]).to_bits(), 0);
        assert_eq!(mean(&[-small, 0.]).to_bits(), (-0.0f64).to_bits());
        assert_eq!(mean(&[small, 2. * small]), 2. * small);
        assert_eq!(mean(&[small, small, 0.]), small);
        for exponent in 1..2047 {
            let x = f64::from_bits(exponent << 52);
            assert_eq!(mean(&[x.next_down(), x]), x);
            assert_eq!(mean(&[x, x.next_up()]), x);
            assert_eq!(
                mean(&[x.next_up(), x.next_up().next_up()]),
                x.next_up().next_up()
            );
            assert_eq!(mean(&[x, x.next_up(), x, x.next_up(), x, x.next_up()]), x);
        }
        // Even the smallest positive `f64` can move a mean off the exact midpoint.
        assert_eq!(mean(&[2., 2f64.next_up(), small, 0.]), 1f64.next_up());
        assert_eq!(mean(&[2., 2f64.next_up(), -small, 0.]), 1.);
        assert_eq!(mean(&[2., 2f64.next_up(), 0., 0.]), 1.);
    }

    #[test]
    fn invalid_or_mismatched_evidence_cannot_make_a_branch() {
        assert_eq!(Branch::from_returns(0, &[] as &[f64]), Err(Error::NoVisits));
        for value in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            assert_eq!(
                Branch::from_returns(0, &[GeneralSum([0., value])]),
                Err(Error::NonFinite)
            );
        }
    }
}
