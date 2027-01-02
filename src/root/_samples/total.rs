//! Exact means for many independent streams with a shared visit count. Allocate a full accumulator only when both inline words no longer suffice.

use super::{Samples, Words};
use crate::utility::Continuation;

#[derive(Clone, Debug)]
pub(crate) enum SampleTotal {
    Repeated(f64),
    Sum(Continuation),
    Exact(Box<Samples>),
}

impl SampleTotal {
    // The caller owns the shared count. It checks the prospective total and the sample before changing any coordinate.
    pub(crate) fn add(&mut self, count: u64, sample: f64) {
        if count == 0 {
            *self = Self::Repeated(sample);
            return;
        }
        let (parts, copies) = match self {
            Self::Repeated(x) if *x == sample => return,
            Self::Repeated(x) => (Continuation::new(*x), count),
            Self::Sum(sum) => (*sum, 1),
            Self::Exact(terms) => return terms.add(sample),
        };

        // A repeated value has zero correction and an integral multiplier. Its finite product error fits in one word. A sum already has two parts and its multiplier is always one.
        if count < 1_u64 << f64::MANTISSA_DIGITS {
            let prefix = if copies == 1 {
                parts
            } else {
                parts.scale(copies as f64)
            };
            if let Some(sum) = add_word(prefix, sample) {
                *self = Self::Sum(sum);
                return;
            }
        }

        // Promote the original operands before losing a bit of a cancellation or rounding the visit count.
        let mut terms = Box::new(Samples::new());
        terms.add_counted(parts.high, copies);
        terms.add(parts.low);
        terms.add(sample);
        *self = Self::Exact(terms);
    }

    // Replace a known term without forming a potentially overflowing difference. A repeated total is represented by one value and the external count, so removing one copy needs no arithmetic.
    pub(super) fn replace(&mut self, count: u64, old: f64, value: f64) {
        debug_assert!(count > 0);
        if old == value {
            return;
        }
        if let Self::Repeated(x) = self {
            debug_assert_eq!(*x, old);
        } else {
            self.add(count, -old);
        }
        self.add(count - 1, value);
    }

    // Counts belong to the caller, which already checked their sum.
    // Merge totals directly, never the rounded means of the two shards.
    pub(super) fn merge(&mut self, count: u64, other: &Self, n: u64) {
        if n == 0 {
            return;
        }
        if count == 0 {
            self.clone_from(other);
            return;
        }
        if let (Self::Repeated(a), Self::Repeated(b)) = (&*self, other)
            && a == b
        {
            return;
        }
        if let Self::Exact(dst) = self {
            other.append_to(dst, n);
            return;
        }
        if let Some(total) = self.combined(count, other, n) {
            *self = Self::Sum(total);
            return;
        }
        let mut dst = Box::new(Samples::new());
        self.append_to(&mut dst, count);
        other.append_to(&mut dst, n);
        *self = Self::Exact(dst);
    }

    fn combined(&self, count: u64, other: &Self, n: u64) -> Option<Continuation> {
        if count + n > 1_u64 << f64::MANTISSA_DIGITS {
            return None;
        }
        let rhs = other.parts(n)?;
        let sum = add_word(self.parts(count)?, rhs.high)?;
        if rhs.low == 0. {
            Some(sum)
        } else {
            add_word(sum, rhs.low)
        }
    }

    fn parts(&self, count: u64) -> Option<Continuation> {
        match self {
            Self::Repeated(x) => Some(Continuation::new(*x).scale(count as f64)),
            Self::Sum(sum) => Some(*sum),
            Self::Exact(_) => None,
        }
    }

    fn append_to(&self, dst: &mut Samples, count: u64) {
        match self {
            Self::Repeated(x) => dst.add_counted(*x, count),
            Self::Sum(sum) => {
                dst.add(sum.high);
                dst.add(sum.low);
            }
            Self::Exact(src) => {
                accumulate(&mut dst.positive, &src.positive);
                accumulate(&mut dst.negative, &src.negative);
            }
        }
    }

    pub(crate) fn mean(&self, count: u64) -> f64 {
        debug_assert!(count > 0);
        match self {
            Self::Repeated(x) => *x + 0.,
            Self::Sum(sum) => pair_mean(*sum, count),
            Self::Exact(terms) => terms.as_ref().clone().finish(u128::from(count)),
        }
    }
}

#[inline]
fn add_word(prefix: Continuation, sample: f64) -> Option<Continuation> {
    let mut sum = Continuation::sum(prefix.high, sample);
    let rest = Continuation::sum(prefix.low, sum.low);
    if rest.low != 0. || !sum.high.is_finite() || !rest.high.is_finite() {
        return None;
    }
    sum.low = rest.high;
    Some(sum)
}

fn accumulate(dst: &mut Words, src: &Words) {
    let mut carry = 0_u128;
    for (out, &add) in dst.iter_mut().zip(src) {
        carry += u128::from(*out) + u128::from(add);
        *out = carry as u64;
        carry >>= 64;
    }
    debug_assert_eq!(carry, 0);
}

#[cold]
fn wide(sum: Continuation, count: u64) -> f64 {
    let mut terms = Samples::new();
    terms.add(sum.high);
    terms.add(sum.low);
    terms.finish(u128::from(count))
}

#[inline]
fn pair_mean(sum: Continuation, count: u64) -> f64 {
    if count > 1_u64 << f64::MANTISSA_DIGITS {
        return wide(sum, count);
    }
    let n = count as f64;
    if sum.low == 0. {
        return (sum.high + 0.) / n;
    }
    // Re-normalize after cancellations. Scaling by a power of two preserves the rounding cell strictly above the lowest normal value.
    let Continuation { high, low } = Continuation::sum(sum.high, sum.low);
    if !high.is_finite() {
        return wide(sum, count);
    }
    let q = high / n;
    if low == 0. || (count.is_power_of_two() && q.abs() > f64::MIN_POSITIVE) {
        return q;
    }

    // Let u be the spacing at the exponent of q. Both high and q*n are multiples of u.
    // Correct division bounds their difference by n*u/2 <= 2^52*u.
    // Thus the fused residual is exact, even on the subnormal grid.
    let remainder = (-q).mul_add(n, high);
    let delta = remainder + low;
    let next = if delta > 0. {
        q.next_up()
    } else {
        q.next_down()
    };
    // Multiplying a power-of-two distance by the integer n is exact.
    // Double the residual so that the midpoint stays representable.
    let step = (next - q).abs() * n;
    let twice = delta.abs() * 2.;
    if twice < step {
        return q;
    }
    if twice == step {
        // Recover any bit lost when adding low to the remainder. Only an exact midpoint uses the parity of the candidate's last bit.
        let tail = Continuation::sum(remainder, low).low;
        let stay = if tail == 0. {
            q.to_bits() & 1 == 0
        } else {
            tail.is_sign_negative() != delta.is_sign_negative()
        };
        return if stay { q } else { next };
    }
    // The following gap is at least half the first, so the next midpoint is at least 1.25 steps away. A strict comparison of the two rounded magnitudes certifies the same strict ordering before rounding.
    if delta.abs() < 1.25 * step {
        next
    } else {
        wide(sum, count)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn check(high: f64, low: f64, count: u64) {
        let mut exact = Samples::new();
        exact.add(high);
        exact.add(low);
        let got = SampleTotal::Sum(Continuation { high, low }).mean(count);
        let expected = exact.finish(u128::from(count));
        assert_eq!(
            got.to_bits(),
            expected.to_bits(),
            "({high:e} + {low:e}) / {count}"
        );
    }

    #[test]
    fn midpoint_tail_breaks_ties_at_either_parity_and_across_binades() {
        for exponent in [56_u64, 327, 1023, 1677, 2043] {
            let x = f64::from_bits(exponent << 52);
            let ulp = x.next_up() - x;
            let three = 3. * x;
            // Exact midpoints below x, above x, and above x.next_up().
            // Perturbing the low word can leave the rounded residual exactly at the midpoint despite the nonzero tail.
            for (h, l) in [
                (three, -0.75 * ulp),
                (three.next_up(), -0.5 * ulp),
                (three.next_up().next_up(), 0.5 * ulp),
            ] {
                for low in [l.next_down(), l, l.next_up()] {
                    check(h, low, 3);
                    check(-h, -low, 3);
                }
            }
        }
    }

    #[test]
    fn subnormal_results_large_counts_and_wide_residuals() {
        let tiny = f64::from_bits(1);
        let limit = 1_u64 << f64::MANTISSA_DIGITS;
        // Division by a power of two can still round twice at underflow.
        let high = (4. * f64::MIN_POSITIVE).next_up();
        for sign in [1., -1.] {
            check(sign * high, tiny, 8);
            check(sign * high, -tiny, 8);
            check(sign * 16., sign * 2_f64.powi(-49), 9);
            check(sign * f64::MAX, sign * f64::MAX, 2);
            check(sign * f64::MAX, -sign * f64::MAX.next_down(), 3);
            for n in [limit - 1, limit, limit + 1, u64::MAX] {
                check(sign * (limit as f64), 0., n);
                check(sign * (limit as f64), -sign * tiny, n);
                check(sign * high, sign * tiny, n);
                check(sign * f64::MAX, sign * tiny, n);
            }
        }
    }

    #[test]
    fn two_word_quotients_match_integer_division() {
        let mut rng = crate::rng::Rng::new(86103);
        let word = |x, exponent| f64::from_bits((x & 0x800f_ffff_ffff_ffff) | (exponent << 52));
        for _ in 0..16_384 {
            let exponent = rng.next_u64() % 2047;
            let high = word(rng.next_u64(), exponent);
            let gap = match rng.next_u64() % 4 {
                0 => 0,
                1 => rng.next_u64() % 2047,
                _ => 53 + rng.next_u64() % 8,
            };
            let low = word(rng.next_u64(), exponent.saturating_sub(gap));
            let n = if rng.next_u64() & 1 == 0 {
                2 + rng.next_u64() % 511
            } else {
                1 + rng.next_u64() % (1_u64 << f64::MANTISSA_DIGITS)
            };
            check(high, low, n);
        }
    }

    #[test]
    fn the_mean_rounds_once_after_division() {
        let mut total = SampleTotal::Repeated(1.);
        total.add(2, 2_f64.powi(-53));
        assert_eq!(total.mean(3), (2.0_f64 / 3.).next_up());
    }

    #[test]
    fn every_read_matches_a_full_accumulator() {
        let mut rng = crate::rng::Rng::new(245);
        for width in [1, 8, 53, 255, 1023, 2046] {
            for _ in 0..32 {
                let mut sum = SampleTotal::Repeated(0.);
                let mut full = Samples::new();
                for n in 0..64 {
                    let raw = rng.next_u64();
                    let exponent = (raw >> 52) % width;
                    let x = f64::from_bits((raw & 0x800f_ffff_ffff_ffff) | (exponent << 52));
                    sum.add(n, x);
                    full.add(x);
                    assert_eq!(
                        sum.mean(n + 1).to_bits(),
                        full.clone().finish(u128::from(n + 1)).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn promote_before_a_count_or_product_loses_precision() {
        let mut total = SampleTotal::Repeated(0.1);
        total.add(3, -0.3);
        assert_eq!(total.mean(4), Samples::mean(&[0.1, 0.1, 0.1, -0.3], |&x| x));
        let n = 1_u64 << f64::MANTISSA_DIGITS;
        let mut total = SampleTotal::Sum(Continuation::new(n as f64));
        total.add(n, 0.);
        assert_eq!(total.mean(n + 1), 1_f64.next_down());
    }

    #[test]
    fn a_third_scale_preserves_the_smaller_error_and_both_cancellations() {
        let big = 2_f64.powi(54);
        let tiny = 2_f64.powi(-54);
        let mut total = SampleTotal::Repeated(big);
        total.add(1, 1.);
        assert!(matches!(total, SampleTotal::Sum(_)));
        total.add(2, tiny);
        assert!(matches!(total, SampleTotal::Exact(_)));
        total.add(3, -big);
        total.add(4, -1.);
        assert_eq!(total.mean(5), tiny / 5.);
    }
}
