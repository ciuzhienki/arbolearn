//! Exact magnitudes in units of the smallest positive subnormal.
//! Callers provide enough little-endian words for every carry.

use std::cmp::Ordering;

pub mod average;

#[inline]
pub fn parts(value: f64) -> (u64, usize) {
    debug_assert!(value.is_finite());
    let bits = value.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize;
    let fraction = bits & ((1 << 52) - 1);
    let significand = fraction | (u64::from(exponent != 0) << 52);
    let shift = exponent.saturating_sub(1);
    (significand, shift)
}

#[inline]
pub fn add(dst: &mut [u64], significand: u64, shift: usize) {
    let mut carry = u128::from(significand) << (shift % 64);
    for word in dst.iter_mut().skip(shift / 64) {
        if carry == 0 {
            break;
        }
        carry += u128::from(*word);
        *word = carry as u64;
        carry >>= 64;
    }
    debug_assert_eq!(carry, 0);
}

pub fn subtract(large: &mut [u64], small: &[u64]) {
    debug_assert_eq!(large.len(), small.len());
    let mut borrow = false;
    for (a, b) in large.iter_mut().zip(small) {
        (*a, borrow) = a.borrowing_sub(*b, borrow);
    }
    debug_assert!(!borrow);
}

// Each bit below the smallest subnormal is fractional. Any remaining fraction of the low bit comes from long division by a sample count.
pub fn rounded(words: &[u64], fractional: usize, remainder: u128, count: u128) -> f64 {
    let length = words
        .iter()
        .enumerate()
        .rev()
        .find(|(_, word)| **word != 0)
        .map_or(0, |(i, word)| 64 * i + 64 - word.leading_zeros() as usize);
    let shift = length.saturating_sub(53).max(fractional);
    let exponent = shift - fractional;
    if exponent > 2045 {
        return f64::INFINITY;
    }
    let window = |bit: usize| {
        let i = bit / 64;
        let lo = u128::from(words.get(i).copied().unwrap_or(0));
        let hi = u128::from(words.get(i + 1).copied().unwrap_or(0));
        ((lo | (hi << 64)) >> (bit % 64)) as u64
    };
    let top = window(shift);
    let round = if shift == 0 {
        remainder.cmp(&(count - remainder))
    } else if window(shift - 1) & 1 == 0 {
        Ordering::Less
    } else {
        let bit = shift - 1;
        let tail = words.iter().take(bit / 64).any(|&x| x != 0)
            || (window(bit / 64 * 64) & ((1u64 << (bit % 64)) - 1)) != 0;
        if tail || remainder != 0 {
            Ordering::Greater
        } else {
            Ordering::Equal
        }
    };
    let up = round == Ordering::Greater || (round == Ordering::Equal && top & 1 != 0);
    // The leading bit of a normal significand supplies the first unit of biased exponent. Adding a carry also handles binade boundaries.
    f64::from_bits(((exponent as u64) << 52) + top + u64::from(up))
}

// Resolve cancellation between weighted terms before rounding either products or partial sums. Binary64 products use at most 4196 bits in units of 2^-2148, plus at most 64 bits for the number of terms.
pub type Products = Signed<67>;

#[derive(Clone)]
pub struct Signed<const WORDS: usize> {
    positive: [u64; WORDS],
    negative: [u64; WORDS],
}

impl<const WORDS: usize> Signed<WORDS> {
    pub fn zero() -> Self {
        Self {
            positive: [0; WORDS],
            negative: [0; WORDS],
        }
    }

    pub fn sign(&self) -> Ordering {
        self.positive.iter().rev().cmp(self.negative.iter().rev())
    }

    fn finish(&mut self, fractional: usize) -> f64 {
        let (large, small, sign) = match self.sign() {
            Ordering::Equal => return 0.,
            Ordering::Less => (&mut self.negative, &self.positive, -1.),
            Ordering::Greater => (&mut self.positive, &self.negative, 1.),
        };
        subtract(large, small);
        sign * rounded(large, fractional, 0, 1)
    }
}

impl Products {
    #[inline]
    pub fn add(&mut self, p: f64, x: f64) {
        self.add_shifted(p, x, 0)
    }

    // The mixed-value accumulator can express an overflowing total mass in units of a power of two. Restore that exponent on the product.
    #[inline]
    fn add_shifted(&mut self, p: f64, x: f64, shift: usize) {
        if p == 0. || x == 0. {
            return;
        }
        let dst = if x.is_sign_negative() == p.is_sign_negative() {
            &mut self.positive
        } else {
            &mut self.negative
        };
        let (a, i) = parts(p);
        let (b, j) = parts(x);
        let product = u128::from(a) * u128::from(b);
        add(dst, product as u64, i + j + shift);
        add(dst, (product >> 64) as u64, i + j + shift + 64);
    }
}

#[cold]
pub fn dot(rows: impl Iterator<Item = (f64, f64)>) -> f64 {
    let mut sum = Products::zero();
    for (p, x) in rows {
        sum.add(p, x)
    }
    sum.finish(1074)
}

// A policy draw, chance draw, edge discount and successor can span 4 * 2098 bits. Another 65 bits cover two terms per outcome.
pub(crate) type BranchProducts = Signed<133>;

impl BranchProducts {
    // Values are finite. Work in units of 2^(-4*1074), even for a reward with no discount. A small joint probability may round to zero in binary64 before reaching a large payoff.
    pub(crate) fn term(&mut self, factors: [f64; 4]) {
        if factors.contains(&0.) {
            return;
        }
        let mut offset = 0;
        let mut negative = false;
        let mut words = [1_u64, 0, 0, 0];
        for (index, value) in factors.into_iter().enumerate() {
            let (mantissa, shift) = parts(value);
            offset += shift;
            negative ^= value.is_sign_negative();
            let mut carry = 0;
            for limb in words.iter_mut().take(index + 1) {
                let product = u128::from(*limb) * u128::from(mantissa) + carry;
                *limb = product as u64;
                carry = product >> 64;
            }
            debug_assert_eq!(carry, 0);
        }
        let dst = if negative {
            &mut self.negative
        } else {
            &mut self.positive
        };
        for (i, word) in words.into_iter().enumerate() {
            if word != 0 {
                add(dst, word, offset + i * 64);
            }
        }
    }

    pub(crate) fn value(&mut self) -> f64 {
        self.finish(3 * 1074)
    }
}

#[cfg(test)]
mod tests {
    use super::dot;
    #[test]
    fn exact_products_round_once_even_near_subnormal_ties() {
        let x = f64::from_bits(1);
        let m = f64::MAX;
        assert_eq!(dot([(0.5, x)].into_iter()).to_bits(), 0);
        assert_eq!(dot([(-0.5, x)].into_iter()).to_bits(), (-0.0f64).to_bits());
        assert_eq!(dot([(0.5, x), (x, x)].into_iter()), x);
        assert_eq!(dot([(0.5, 3. * x)].into_iter()), 2. * x);
        assert_eq!(dot([(m, m), (x, 1.), (-m, m)].into_iter()), x);
        assert_eq!(dot([(1., m)].into_iter()), m);
        assert_eq!(dot([(1., m), (1., m)].into_iter()), f64::INFINITY);
        for k in 1..=2046 {
            let a = f64::from_bits(k << 52);
            assert_eq!(dot([(0.5, a), (0.5, a.next_up())].into_iter()), a);
            assert_eq!(
                dot([(0.5, a), (0.5, a.next_up()), (x, x)].into_iter()),
                a.next_up()
            );
        }
    }
}

#[cfg(test)]
#[test]
fn joint_probabilities_survive_underflow_and_extreme_cancellation() {
    let tiny = f64::from_bits(1);
    let mut sum = BranchProducts::zero();
    sum.term([1., 0.5, 1., tiny]);
    sum.term([tiny; 4]);
    sum.term([f64::MAX; 4]);
    sum.term([-f64::MAX, f64::MAX, f64::MAX, f64::MAX]);
    assert_eq!(sum.value(), tiny);
    let mut sum = BranchProducts::zero();
    sum.term([1e-200, 1e-200, 1., 1e300]);
    assert_eq!(sum.value(), 1e-100);
}
