//! Fixed evaluation order for the two transcendental functions used by sampled selection. The inputs here are positive integer counts and log weights at or below zero.

use std::f64::consts::{LOG2_E, SQRT_2};

#[derive(Clone, Copy)]
pub(super) enum Math {
    Native,
    Portable,
}

impl Math {
    #[inline]
    pub(super) fn log_count(self, x: f64) -> f64 {
        match self {
            Self::Native => x.ln(),
            Self::Portable => log_count(x),
        }
    }

    #[inline]
    pub(super) fn weight(self, x: f64) -> f64 {
        match self {
            Self::Native => x.exp(),
            Self::Portable => weight(x),
        }
    }
}

// The first 32 significant bits of ln(2) and the rounded remainder. Multiplication of the high part by any of our exponents is exact.
const HI: f64 = f64::from_bits(0x3fe6_2e42_fee0_0000);
const LO: f64 = 1.908_214_929_270_587_7e-10;

fn log_count(x: f64) -> f64 {
    debug_assert!(x >= 1.0 && x <= u64::MAX as f64);
    // x = 2^e m with 1/sqrt(2) <= m <= sqrt(2).
    let bits = x.to_bits();
    let mut e = (bits >> 52) as i32 - 1023;
    let mut m = f64::from_bits((bits & ((1_u64 << 52) - 1)) | 1.0f64.to_bits());
    if m > SQRT_2 {
        e += 1;
        m *= 0.5;
    }
    // ln(m) = 2 atanh(z), |z| < 0.172. The first omitted power is z^23.
    let z = (m - 1.0) / (m + 1.0);
    let square = z * z;
    let mut tail = 1.0 / 21.0;
    for term in [
        1.0 / 19.,
        1.0 / 17.,
        1.0 / 15.,
        1.0 / 13.,
        1.0 / 11.,
        1.0 / 9.,
        1.0 / 7.,
        1.0 / 5.,
        1.0 / 3.,
    ] {
        tail = term + square * tail;
    }
    let small = 2.0 * z + (2.0 * z * square) * tail;
    let e = f64::from(e);
    e * HI + (small + e * LO)
}

fn weight(x: f64) -> f64 {
    debug_assert!(x <= 0.0);
    if x < -746.0 {
        return 0.0;
    }
    // x = e ln(2) + r, |r| < 0.347. Keep the even and odd Taylor terms in separate chains through r^13 / 13!.
    let e = (x * LOG2_E).round() as i32;
    let r = (x - f64::from(e) * HI) - f64::from(e) * LO;
    let z = r * r;
    let mut even = 1.0 / 479_001_600.0;
    let mut odd = 1.0 / 6_227_020_800.0;
    for (a, b) in [
        (1.0 / 3_628_800., 1.0 / 39_916_800.),
        (1.0 / 40_320., 1.0 / 362_880.),
        (1.0 / 720., 1.0 / 5040.),
        (1.0 / 24., 1.0 / 120.),
        (1.0 / 2., 1.0 / 6.),
    ] {
        even = a + z * even;
        odd = b + z * odd;
    }
    let small = 1.0 + (r + z * (even + r * odd));
    let power = |e: i32| f64::from_bits(((e + 1023) as u64) << 52);
    if e >= -1022 {
        small * power(e)
    } else {
        // Delay underflow until the last multiplication, including when e < -1074.
        small * power(e + 54) * power(-54)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    fn close(got: f64, expected: f64, x: f64) {
        assert!(got.is_finite() && got >= 0.);
        assert!(
            got.to_bits().abs_diff(expected.to_bits()) <= 3,
            "{x}: {got} vs {expected}"
        );
    }

    #[test]
    fn integer_logarithms_cover_every_exponent_and_mantissa_cut() {
        assert_eq!(log_count(1.), 0.);
        let mut rng = Rng::new(724);
        for exponent in 0..64 {
            let base = 1u64 << exponent;
            let split = (base as f64 * SQRT_2) as u64;
            for n in [
                base.saturating_sub(1).max(1),
                base,
                base + 1,
                split,
                split + 1,
                u64::MAX,
            ] {
                let x = n as f64;
                close(log_count(x), x.ln(), x);
            }
            for _ in 0..512 {
                let x = (base | (rng.next_u64() & (base - 1))) as f64;
                close(log_count(x), x.ln(), x);
            }
        }
    }

    #[test]
    fn nonpositive_exponents_cover_subnormals_and_rounding_boundaries() {
        assert_eq!(weight(0.), 1.);
        assert_eq!(weight(-f64::MAX), 0.);
        assert_eq!(weight(-745.), f64::from_bits(1));
        assert_eq!(weight(-746.), 0.);
        let mut rng = Rng::new(614);
        for e in 0..1077 {
            let halfway = -(f64::from(e) + 0.5) / LOG2_E;
            for x in [halfway.next_down(), halfway, halfway.next_up()] {
                close(weight(x), x.exp(), x);
            }
            for _ in 0..64 {
                let x = -(f64::from(e) + rng.open01()) / LOG2_E;
                close(weight(x), x.exp(), x);
            }
        }
    }
}
