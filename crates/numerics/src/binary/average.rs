//! Weighted interval endpoints without intermediate rounding. The exact numerator uses units of 2^-2148, the denominator units of 2^-1074.
//! Their integer quotient therefore counts subnormals directly.
use super::{Ordering, Products, add, parts, subtract};

type Mass = [u64; 34];

pub struct MeanBounds {
    mass: Mass,
    low: Products,
    high: Products,
    open: bool,
}

impl Default for MeanBounds {
    fn default() -> Self {
        Self::new()
    }
}

impl MeanBounds {
    pub fn new() -> Self {
        Self {
            mass: [0; 34],
            low: Products::zero(),
            high: Products::zero(),
            open: false,
        }
    }

    pub fn add(&mut self, weight: f64, (lo, hi): (f64, f64)) {
        debug_assert!(weight.is_finite() && weight >= 0.);
        debug_assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
        let (n, shift) = parts(weight);
        add(&mut self.mass, n, shift);
        self.low.add(weight, lo);
        self.high.add(weight, hi);
        self.open |= weight > 0. && lo != hi;
    }

    pub fn finish(mut self) -> Option<(f64, f64)> {
        let first = self.mass.iter().position(|x| *x != 0)?;
        let size = length(&self.mass);
        let quotient = |v: &mut Products| quotient(v, &self.mass, first, size, false);
        let (lo, hi) = quotient(&mut self.low);
        Some((
            lo,
            if self.open {
                quotient(&mut self.high).1
            } else {
                hi
            },
        ))
    }
}

// For a conditional policy divide once, after summing the original slot probabilities and their products with Q. Normalizing each slot first can destroy the small remainder of two nearly cancelling terms.
pub fn conditional_mean(rows: impl Iterator<Item = (f64, f64)>) -> f64 {
    weighted(rows.map(|(p, q)| (p, q, 0)))
}

// The previous mass includes at most one binary64 weight per edge. Restore its exponent inside the existing carry space, so even the smallest new weight can contribute without first multiplying it by MIN_POSITIVE.
#[cold]
pub fn extend_scaled(mass: f64, mean: f64, p: f64, q: f64) -> f64 {
    let shift = (1 - f64::MIN_EXP) as usize;
    weighted([(mass, mean, shift), (p, q, 0)].into_iter())
}

fn weighted(rows: impl Iterator<Item = (f64, f64, usize)>) -> f64 {
    let mut v = Products::zero();
    let mut mass: Mass = [0; 34];
    for (p, q, scale) in rows {
        debug_assert!(p.is_finite() && p >= 0. && q.is_finite());
        let (n, shift) = parts(p);
        add(&mut mass, n, shift + scale);
        v.add_shifted(p, q, scale);
    }
    let Some(first) = mass.iter().position(|x| *x != 0) else {
        return 0.;
    };
    quotient(&mut v, &mass, first, length(&mass), true).0
}

pub(crate) mod joint {
    use super::super::{BranchProducts, Signed};
    use super::{add, length, parts, quotient};

    // Four-factor products have units of 2^-4296. Store the denominator in units of 2^-3222, allowing 64 bits for the number of unit weights.
    const MASS: usize = (3 * 1074 + 64_usize).div_ceil(64);

    // A compiled chance row has mass near one. Its exact denominator uses units of 2^-1074 and fits below 2^1075.
    const WORDS: usize = 1075_usize.div_ceil(64);
    pub(crate) struct ChanceMass([u64; WORDS]);

    impl ChanceMass {
        pub(crate) fn nonunit(mut weights: impl Iterator<Item = f64>) -> Option<Self> {
            let p = weights.next()?;
            if p == 1. && weights.size_hint().1 == Some(0) {
                return None;
            }
            let mut mass = [0; WORDS];
            for p in std::iter::once(p).chain(weights) {
                let (n, shift) = parts(p);
                add(&mut mass, n, shift);
            }
            let mut one = [0; WORDS];
            add(&mut one, 1, 1074);
            (mass != one).then_some(Self(mass))
        }

        // Keep the full fixed-point precision of the outer sum. The remainder discarded per action is below 2^-4296, even for overflowing counterfactuals. Skip runs of zero quotient bits.
        #[inline(never)]
        pub(crate) fn combine(self, mut value: BranchProducts, sum: &mut BranchProducts) {
            use super::{Ordering, subtract, take};

            let (top, low, output) = match value.sign() {
                Ordering::Equal => return,
                Ordering::Less => (&mut value.negative, &value.positive, &mut sum.negative),
                Ordering::Greater => (&mut value.positive, &value.negative, &mut sum.positive),
            };
            subtract(top, low);
            // Both probabilities and the edge discount are at most one, leaving more than 1074 free high bits in a four-factor sum.
            let mut n = [0; 133];
            for (i, &word) in top.iter().enumerate().filter(|(_, x)| **x != 0) {
                add(&mut n, word, i * 64 + 1074);
            }
            let d = &self.0;
            let Some(first) = d.iter().position(|&x| x != 0) else {
                return;
            };
            let size = length(d);
            let mut width = n.len();
            while let Some(mut shift) = length(n.get(..width).unwrap_or(&n)).checked_sub(size) {
                if !take(&mut n, d, first, size, shift) {
                    if shift == 0 {
                        break;
                    }
                    shift -= 1;
                    let taken = take(&mut n, d, first, size, shift);
                    debug_assert!(taken);
                }
                add(output, 1, shift);
                width = (size + shift).div_ceil(64);
            }
        }
    }

    pub(crate) struct Law {
        numerator: BranchProducts,
        mass: [u64; MASS],
    }

    impl Law {
        pub(crate) fn new(numerator: BranchProducts, weights: impl Iterator<Item = f64>) -> Self {
            let mut mass = [0; MASS];
            for p in weights {
                debug_assert!((0. ..=1.).contains(&p));
                let (n, shift) = parts(p);
                add(&mut mass, n, shift + 2 * 1074);
            }
            Self { numerator, mass }
        }

        pub(crate) fn value(mut self) -> Option<f64> {
            finish(&mut self.numerator, &self.mass)
        }

        pub(crate) fn difference(&self, old: &Self) -> Option<f64> {
            // Subtract before rounding either return. The numerator now uses units of 2^-7518, the denominator units of 2^-6444.
            // Their quotient still counts subnormals.
            let mut delta = Signed::<{ 133 + MASS }>::zero();
            product(&mut delta.positive, &self.numerator.positive, &old.mass);
            product(&mut delta.positive, &old.numerator.negative, &self.mass);
            product(&mut delta.negative, &self.numerator.negative, &old.mass);
            product(&mut delta.negative, &old.numerator.positive, &self.mass);
            let mut mass = [0; 2 * MASS];
            product(&mut mass, &self.mass, &old.mass);
            finish(&mut delta, &mass)
        }
    }

    fn product(dst: &mut [u64], a: &[u64], b: &[u64]) {
        for (i, &x) in a.iter().enumerate().filter(|(_, x)| **x != 0) {
            for (j, &y) in b.iter().enumerate().filter(|(_, y)| **y != 0) {
                let bits = u128::from(x) * u128::from(y);
                add(dst, bits as u64, 64 * (i + j));
                add(dst, (bits >> 64) as u64, 64 * (i + j + 1));
            }
        }
    }

    fn finish<const N: usize>(products: &mut Signed<N>, mass: &[u64]) -> Option<f64> {
        let first = mass.iter().position(|&word| word != 0)?;
        let result = quotient(products, mass, first, length(mass), true).0;
        result.is_finite().then_some(result)
    }
}

fn quotient<const N: usize>(
    v: &mut super::Signed<N>,
    mass: &[u64],
    first: usize,
    size: usize,
    nearest: bool,
) -> (f64, f64) {
    let (large, small, negative) = match v.sign() {
        Ordering::Equal => return (0., 0.),
        Ordering::Less => (&mut v.negative, &v.positive, true),
        Ordering::Greater => (&mut v.positive, &v.negative, false),
    };
    subtract(large, small);
    let (lo, hi) = divide(large, mass, first, size);
    if nearest && lo != hi {
        // The remainder is expressed in numerator units. The next quotient bit is half an ulp. For subnormals and the lowest normal binade, double the remainder to keep it integral.
        let shift = ((lo.to_bits() >> 52) as usize).saturating_sub(1);
        if shift == 0 {
            let mut carry = 0;
            for x in large.iter_mut() {
                let top = *x >> 63;
                *x = (*x << 1) | carry;
                carry = top;
            }
            debug_assert_eq!(carry, 0);
        }
        let at_least_half = take(large, mass, first, size, shift.saturating_sub(1));
        let round_up = at_least_half && (lo.to_bits() & 1 != 0 || large.iter().any(|x| *x != 0));
        let x = if round_up { hi } else { lo };
        let x = if negative { -x } else { x };
        (x, x)
    } else if negative {
        (-hi, -lo)
    } else {
        (lo, hi)
    }
}

fn length(words: &[u64]) -> usize {
    words
        .iter()
        .enumerate()
        .rev()
        .find(|(_, x)| **x != 0)
        .map_or(0, |(i, x)| 64 * i + 64 - x.leading_zeros() as usize)
}

// Subtract a shifted copy of the denominator if it fits. Only touch its nonzero span and one possible carry. The previous division step leaves less than twice this multiple in the numerator.
fn take(n: &mut [u64], d: &[u64], first: usize, size: usize, shift: usize) -> bool {
    let base = shift / 64;
    let offset = shift % 64;
    let start = first + base;
    let end = (size + shift + 1).div_ceil(64);
    let digit = |i: usize| {
        let j = i - base;
        let low = d.get(j).copied().unwrap_or(0) << offset;
        if offset == 0 || j == 0 {
            low
        } else {
            low | (d.get(j - 1).copied().unwrap_or(0) >> (64 - offset))
        }
    };
    let Some(window) = n.get_mut(start..end) else {
        return false;
    };
    let indices = start..end;
    if window
        .iter()
        .rev()
        .copied()
        .cmp(indices.clone().rev().map(digit))
        == Ordering::Less
    {
        return false;
    }
    let mut borrow = false;
    for (x, i) in window.iter_mut().zip(indices) {
        (*x, borrow) = x.borrowing_sub(digit(i), borrow);
    }
    debug_assert!(!borrow);
    true
}

fn divide(n: &mut [u64], d: &[u64], first: usize, size: usize) -> (f64, f64) {
    let mut top = length(n).saturating_sub(size);
    let mut significand = 0;
    if take(n, d, first, size, top) {
        significand = 1;
    } else if top > 0 {
        top -= 1;
        let taken = take(n, d, first, size, top);
        debug_assert!(taken);
        significand = 1;
    }
    let scale = top.saturating_sub(52);
    if scale > 2045 {
        return (f64::INFINITY, f64::INFINITY);
    }
    for shift in (scale..top).rev() {
        significand = significand * 2 + u64::from(take(n, d, first, size, shift));
    }
    // Normal leading bits supply one unit of biased exponent. A nonzero remainder puts the result strictly between adjacent floats.
    let lo = f64::from_bits(((scale as u64) << 52) + significand);
    let hi = if n.iter().any(|&x| x != 0) {
        lo.next_up()
    } else {
        lo
    };
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scaled_mass_preserves_rare_weights_before_division() {
        let big = f64::MAX;
        for n in [2, 4, 32] {
            let scaled = (big * f64::MIN_POSITIVE) * n as f64;
            for p in [f64::from_bits(7), f64::MIN_POSITIVE, 2_f64.powi(-120), 0.3] {
                for (x, y) in [(0., big), (-p, big), (p, -big), (1., -big)] {
                    let all = std::iter::repeat_n((big, x), n).chain([(p, y)]);
                    assert_eq!(
                        extend_scaled(scaled, x, p, y).to_bits(),
                        conditional_mean(all).to_bits()
                    );
                }
            }
        }
    }

    #[test]
    fn exact_quotient_or_adjacent_endpoints_at_any_scale() {
        let tiny = f64::from_bits(1);
        let big = f64::MAX;
        let empty = MeanBounds::new();
        assert_eq!(empty.finish(), None);
        for scale in [tiny, f64::MIN_POSITIVE, 0.5, 1., 1e100, big] {
            let avg = |x: f64, y: f64, z: f64| {
                let mut m = MeanBounds::new();
                for a in [x, y, z] {
                    m.add(scale, (a, a));
                }
                m.finish().unwrap()
            };
            assert_eq!(avg(big, -big, 6.), (2., 2.));
            assert_eq!(avg(tiny, big, -big), (0., tiny));
            assert_eq!(avg(-tiny, big, -big), (-tiny, -0.));
            assert_eq!(avg(big, big, big), (big, big));
            let third = 1_f64 / 3.;
            assert_eq!(avg(0., 0., 1.), (third, third.next_up()));
            for e in (1..=2046).step_by(19) {
                let x = f64::from_bits(e << 52);
                assert_eq!(avg(x, x, x.next_up()), (x, x.next_up()));
                assert_eq!(avg(-x, -x, -x.next_up()), (-x.next_up(), -x));
            }
        }
    }

    #[test]
    fn rare_events_and_opposite_extremes() {
        let tiny = f64::from_bits(1);
        let mut m = MeanBounds::new();
        m.add(1., (1., 1.));
        m.add(tiny, (-1., 0.));
        assert_eq!(m.finish(), Some((1_f64.next_down(), 1.)));
        let mut m = MeanBounds::new();
        m.add(1., (-f64::MAX, 0.));
        m.add(2., (-0.5, 0.5));
        m.add(1., (f64::MAX, f64::MAX));
        assert_eq!(m.finish(), Some((-0.25, (f64::MAX / 4.).next_up())));
    }
}
