//! Exact dot products for root and interior decisions on ill-conditioned rows.
//!
//! Each pass sums a 30-bit digit of every exact product in a signed
//! 64-bit integer. Even u32::MAX slots leave space for the incoming
//! carry. Traversing from low to high exponents resolves cancellation
//! before rounding and permits skipping whole gaps in the input range.
//! The per-lane storage is fixed, independent of the row width.

use super::rank;
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// A probability is at most one, a visit count below 2^32, and
// a binary64 payoff below 2^1024. In units of 2^-2148 a sum of
// up to 2^32 such products fits in 3,236 bits.
pub(crate) const END: u32 = 3240;

#[cfg_attr(feature = "cuda", cube)]
fn parts(x: f64) -> (u64, u32) {
    let bits = rank::key(x.abs());
    let e = ((bits >> 52u64) & 2047u64) as u32;
    let mut a = bits & ((1u64 << 52u64) - 1);
    if e > 0 {
        a |= 1u64 << 52u64;
    }
    (a, e.max(1) - 1)
}

// Return bits [offset, offset + 30) from a 53 by 53 bit product.
// Split at bit 27 so each cross product and their sum fit in u64.
#[cfg_attr(feature = "cuda", cube)]
fn slice(a: u64, b: u64, offset: u32) -> u64 {
    let small = (1u64 << 27u64) - 1;
    let a0 = a & small;
    let b0 = b & small;
    let a1 = a >> 27u64;
    let b1 = b >> 27u64;
    let cross = a0 * b1 + a1 * b0;
    let lower = a0 * b0 + ((cross & small) << 27u64);
    let lo = lower & ((1u64 << 54u64) - 1);
    let hi = a1 * b1 + (cross >> 27u64) + (lower >> 54u64);
    let window = if offset < 54 {
        (lo >> offset as u64) | (hi << (54 - offset) as u64)
    } else {
        hi >> (offset - 54) as u64
    };
    window & ((1u64 << 30u64) - 1)
}

// Return a signed digit and the next offset which may have a digit.
// Callers pass only live weights and finite payoffs.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn term(p: f64, x: f64, bit: u32) -> (i64, u32) {
    let mut digit = 0i64;
    let mut next = 3240u32;
    if p > 0. && x != 0. {
        let (a, pa) = parts(p);
        let (b, pb) = parts(x);
        let start = pa + pb;
        if start >= bit + 30 {
            next = start / 30 * 30;
        } else if start + 106 > bit {
            let value = if start > bit {
                (slice(a, b, 0) << (start - bit) as u64) & ((1u64 << 30u64) - 1)
            } else {
                slice(a, b, bit - start)
            };
            digit = if x < 0. {
                -(value as i64)
            } else {
                value as i64
            };
            if start + 106 > bit + 30 {
                next = bit + 30;
            }
        }
    }
    (digit, next)
}

// The sign is unknown until the last carry. Keep both orientations
// of the low prefix. A nonzero prefix stores the bit index of its
// leading one and a left-aligned window with a sticky low bit.
#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(crate) struct Prefix {
    pub carry: i64,
    pub top: u32,
    pub window: u64,
    pub lower: u64,
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn zero() -> Prefix {
    Prefix {
        carry: 0,
        top: 0,
        window: 0,
        lower: 0,
    }
}

#[cfg_attr(feature = "cuda", cube)]
fn insert(prev: Prefix, digit: i64, bit: u32) -> Prefix {
    let total = digit + prev.carry;
    let part = (total as u64) & ((1u64 << 30u64) - 1);
    let mut window = prev.window;
    let mut lower = prev.lower;
    let mut top = prev.top;
    if part != 0 {
        let high = (((rank::key(part as f64) >> 52u64) & 2047u64) - 1023) as u32;
        top = bit + high;
        let delta = (top - prev.top).min(127) as u64;
        if delta >= 64 {
            let shift = delta - 64;
            let sticky = lower != 0 || (window & ((1u64 << shift) - 1)) != 0;
            lower = (window >> shift) | (sticky as u64);
            window = 0;
        } else if delta > 0 {
            let sticky = (lower & ((1u64 << delta) - 1)) != 0;
            lower = (window << (64 - delta)) | (lower >> delta) | (sticky as u64);
            window >>= delta;
        }
        window |= part << (63 - high) as u64;
    }
    Prefix {
        carry: total >> 30i64,
        top,
        window,
        lower,
    }
}

// Shift through gaps without scanning any actions. Only a negative
// carry can extend indefinitely into the empty high digits.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn advance(prev: Prefix, digit: i64, bit: u32, next: u32) -> Prefix {
    let first = insert(prev, digit, bit);
    let mut carry = first.carry;
    let mut top = first.top;
    let mut window = first.window;
    let mut lower = first.lower;
    let mut pos = bit + 30;
    while pos < next && carry != 0 && (carry > 0 || next < END) {
        let after = insert(
            Prefix {
                carry,
                top,
                window,
                lower,
            },
            0,
            pos,
        );
        carry = after.carry;
        top = after.top;
        window = after.window;
        lower = after.lower;
        pos += 30;
    }
    Prefix {
        carry,
        top,
        window,
        lower,
    }
}

// Updating fields explicitly keeps the loop state in registers in CubeCL.
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn push(prefix: &mut Prefix, digit: i64, bit: u32, next: u32) {
    let old = Prefix {
        carry: prefix.carry,
        top: prefix.top,
        window: prefix.window,
        lower: prefix.lower,
    };
    let updated = advance(old, digit, bit, next);
    prefix.carry = updated.carry;
    prefix.top = updated.top;
    prefix.window = updated.window;
    prefix.lower = updated.lower;
}

#[cfg_attr(feature = "cuda", cube)]
fn rounded(prefix: Prefix) -> f64 {
    let mut value = 0.0_f64;
    if prefix.top == 1073 {
        // Exactly half of the smallest subnormal rounds to even zero.
        if prefix.window > 1u64 << 63u64 || prefix.lower != 0 {
            value = rank::score((1u64 << 63u64) | 1);
        }
    } else if prefix.top > 1073 {
        // For subnormals place the rounding bit just below 2^-1074.
        let top = prefix.top.max(1126);
        let shift = (11 + top - prefix.top) as u64;
        let mut word = (((top - 1126) as u64) << 52u64) + (prefix.window >> shift);
        let half = 1u64 << (shift - 1);
        let tail = prefix.window & ((half << 1u64) - 1);
        if tail > half || (tail == half && ((word & 1u64) != 0 || prefix.lower != 0)) {
            word += 1;
        }
        // A policy whose mass rounds high can overflow here. Tree
        // decisions then use the same online convex mean as the host.
        let infinity = 2047u64 << 52u64;
        value = rank::score((1u64 << 63u64) | word.min(infinity));
    }
    value
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn dot(positive: Prefix, negative: Prefix) -> f64 {
    if positive.carry < 0 {
        -rounded(negative)
    } else {
        rounded(positive)
    }
}

// Dense CUDA reductions bound their rounded dot by the supported range.
#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn result(positive: Prefix, negative: Prefix) -> f64 {
    dot(positive, negative).clamp(-f64::MAX, f64::MAX)
}

// Keep counts as integers until the final division. In particular,
// 3*(1/10) and 3/10 have different roundoff when normalized first.
// Normalize the divisor and retain at least 54 quotient bits. The
// remaining bits only decide which side of a midpoint we are on.
#[cfg_attr(feature = "cuda", cube)]
fn divide(prefix: Prefix, mass: u64) -> f64 {
    let mut value = 0.0_f64;
    if prefix.window != 0 {
        let mut divisor = mass.max(1);
        let mut shift = 63u32;
        while divisor < (1u64 << 63u64) {
            divisor <<= 1u64;
            shift -= 1;
        }
        let mut rem = prefix.window;
        let mut rest = prefix.lower;
        let mut quotient = 0u64;
        if rem >= divisor {
            rem -= divisor;
            quotient = 1;
        }
        let mut steps = 0u32;
        while steps < 54 {
            let incoming = rest >> 63u64;
            let gap = divisor - rem;
            rest <<= 1u64;
            quotient <<= 1u64;
            if rem + incoming >= gap {
                rem = rem + incoming - gap;
                quotient += 1;
            } else {
                rem = rem + rem + incoming;
            }
            steps += 1;
        }
        if quotient < 1u64 << 54u64 {
            quotient <<= 1u64;
            shift += 1;
        }
        value = rounded(Prefix {
            carry: 0,
            top: prefix.top - shift,
            window: quotient << 9u64,
            lower: (rem != 0 || rest != 0) as u64,
        });
    }
    value
}

// Reuse the exact mean's denominator when casting a visit total would
// lose bits. A whole visit occupies bit 2148 in the product accumulator.
#[cfg(any(test, feature = "cuda"))]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn visit_probability(n: u32, mass: u64) -> f64 {
    divide(advance(zero(), n as i64, 2148, END), mass)
}

#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn ratio(positive: Prefix, negative: Prefix, mass: u64) -> f64 {
    if positive.carry < 0 {
        -divide(negative, mass)
    } else {
        divide(positive, mass)
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;

    fn collect(terms: &[(f64, f64)]) -> (Prefix, Prefix) {
        let mut pos = zero();
        let mut neg = zero();
        let mut bit = 0;
        while bit < END {
            let mut total = 0;
            let mut next = END;
            for &(p, x) in terms {
                let (digit, slot) = term(p, x, bit);
                total += digit;
                next = next.min(slot);
            }
            assert!(next > bit);
            pos = advance(pos, total, bit, next);
            neg = advance(neg, -total, bit, next);
            bit = next;
        }
        (pos, neg)
    }

    fn reduce(terms: &[(f64, f64)]) -> f64 {
        let (pos, neg) = collect(terms);
        result(pos, neg)
    }

    #[test]
    fn counts_divide_once_at_full_precision() {
        let unit = f64::from_bits(1);
        let max = f64::from(u32::MAX);
        let calc = |terms: &[(f64, f64)], mass| {
            let (pos, neg) = collect(terms);
            ratio(pos, neg, mass)
        };
        assert_eq!(calc(&[(1., 3.), (3., -1.)], 10).to_bits(), 0);
        assert_eq!(calc(&[(max, f64::MAX)], u64::from(u32::MAX)), f64::MAX);
        assert_eq!(calc(&[(max, -unit)], u64::from(u32::MAX)), -unit);
        assert_eq!(calc(&[(max, 1.), (1., unit)], 2 * u64::from(u32::MAX)), 0.5);
        for n in [1, 2, 3, 7, 31, 256, 1023, 4097, 65537, u32::MAX] {
            for i in -16..=16 {
                let a = f64::from(i) * unit;
                assert_eq!(calc(&[(1., a)], u64::from(n)), a / f64::from(n));
                for k in [0.1, 1., 5.7, 1e190, 1e-120] {
                    let v = f64::from(i) * k;
                    assert_eq!(calc(&[(1., v)], u64::from(n)), v / f64::from(n));
                }
            }
        }
        for n in [1u64 << 53, 1u64 << 63, u64::MAX] {
            let rounded = 1. / n as f64;
            assert_eq!(calc(&[(1., 1.)], n), rounded);
        }
    }

    #[test]
    fn visit_division_preserves_the_last_integer_bit() {
        for mass in [
            (1_u64 << 53) + 1,
            (1 << 63) + 513,
            u64::from(u32::MAX).pow(2),
        ] {
            for n in [0, 1, (1 << 30) - 1, 1 << 30, (1 << 30) + 1, u32::MAX] {
                let first = u64::from(n);
                let sampler = [first, mass - first]
                    .into_iter()
                    .collect::<arbolearn::root::VisitSampler>();
                assert_eq!(Some(visit_probability(n, mass)), sampler.probability(0));
            }
        }
    }

    #[test]
    fn exact_halfway_and_sticky_decisions_cover_both_signs() {
        let tiny = f64::from_bits(1);
        for sign in [-1., 1.] {
            for n in 0..=2045 {
                let a = f64::from_bits(n << 52);
                let b = a.next_up();
                let tie = [(0.5, sign * a), (0.5, sign * b)];
                assert_eq!(reduce(&tie).to_bits(), (sign * a).to_bits());
                let past = [tie[0], tie[1], (tiny, sign * tiny)];
                assert_eq!(reduce(&past).to_bits(), (sign * b).to_bits());
                let below = [tie[0], tie[1], (tiny, -sign * tiny)];
                assert_eq!(reduce(&below).to_bits(), (sign * a).to_bits());
            }
        }
        assert_eq!(
            reduce(&[(1., f64::MAX), (tiny, 2.), (1., -f64::MAX)]),
            2. * tiny
        );
        assert_eq!(reduce(&[(1., f64::MAX), (1., f64::MAX)]), f64::MAX);
        assert_eq!(reduce(&[(1., 7.), (1., -7.)]).to_bits(), 0);
    }

    #[test]
    fn product_slices_match_u128_limbs_at_every_offset() {
        let mut seed = 67786741u64;
        for _ in 0..1024 {
            let mut draw = || {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                seed & ((1 << 53) - 1)
            };
            let a = draw();
            let b = draw();
            for offset in 0..106 {
                let exact = (u128::from(a) * u128::from(b)) >> offset;
                assert_eq!(slice(a, b, offset), (exact as u64) & ((1 << 30) - 1));
            }
        }
    }

    #[test]
    fn uneven_signs_and_product_residuals_match_the_host_root() {
        let mut rng = arbolearn::rng::Rng::new(26786153);
        let mut critic = [0.; 16];
        let weights = [1. / 16.; 16];
        for _ in 0..5000 {
            let high = f64::from_bits((rng.next_u64() % 1020 + 1026) << 52);
            for x in &mut critic {
                let sign = if rng.next_u64() & 1 == 0 { -1. } else { 1. };
                let word = rng.next_u64() % (975u64 << 52);
                *x = sign * f64::from_bits(word);
            }
            let [first, .., last] = &mut critic;
            *first = high;
            *last = -high;
            let expected = arbolearn::root::evaluate_policy(&weights, &critic).unwrap();
            let pairs = weights.into_iter().zip(critic).collect::<Vec<_>>();
            assert_eq!(reduce(&pairs).to_bits(), expected.to_bits());
        }
    }
}
