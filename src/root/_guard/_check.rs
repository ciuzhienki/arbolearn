//! Verify the probabilities that will actually be returned. The optimizer
//! may round in either direction, especially on its final transfer.

use super::Bounds;
mod exact;

// Round toward minus infinity, preserving exact sums (in particular
// equal policies and ties). All intermediates are small after scaling.
// Knuth TwoSum also gives the sign of a nonzero rounding residual.
fn add(a: f64, b: f64) -> f64 {
    let s = a + b;
    let t = s - a;
    if (a - (s - t)) + (b - t) < 0. {
        s.next_down()
    } else {
        s
    }
}

fn mul(a: f64, b: f64) -> f64 {
    let p = a * b;
    if a == 0. || b == 0. || a.abs() == 1. || b.abs() == 1. {
        return p;
    }
    // At very small magnitudes even a fused residual could underflow
    // to zero. One extra ulp is safe on that path.
    // A product of two binary64 numbers needs at most 106 bits.
    // Leaving 56 bits below the rounded result covers its entire tail.
    if p.abs() < f64::MIN_POSITIVE * ((1_u64 << 56) as f64) || a.mul_add(b, -p) < 0. {
        p.next_down()
    } else {
        p
    }
}

fn mass(row: &[f64]) -> (f64, f64) {
    let (lo, neg_hi) = row
        .iter()
        .fold((0., 0.), |(s, t), &x| (add(s, x), add(t, -x)));
    (lo, -neg_hi)
}

// Divide by a power of two. Only a tiny quotient can be inexact.
fn scaled(x: f64, divisor: f64) -> f64 {
    let y = x / divisor;
    // A quotient just below the normal range can round up to its
    // boundary. Multiplication by the same power of two is exact here.
    if y.abs() <= f64::MIN_POSITIVE && divisor > 1. && y * divisor > x {
        y.next_down()
    } else {
        y
    }
}

pub(super) struct Check<'a> {
    baseline: &'a [f64],
    total: (f64, f64),
    bounds: &'a [Bounds],
    scale: f64,
    center: f64,
}

impl<'a> Check<'a> {
    pub(super) fn new(baseline: &'a [f64], candidate: &[f64], bounds: &'a [Bounds]) -> Self {
        let mut min = f64::MAX;
        let mut max = -f64::MAX;
        for ((&p, &q), &(l, h)) in baseline.iter().zip(candidate).zip(bounds) {
            if p != 0. || q != 0. {
                min = min.min(l);
                max = max.max(h);
            }
        }
        let largest = max.abs().max(min.abs()).max(f64::MIN_POSITIVE);
        let scale = f64::from_bits(largest.to_bits() & (0x7ff << 52));
        let center = min.midpoint(max) / scale;
        Self {
            baseline,
            total: mass(baseline),
            bounds,
            scale,
            center,
        }
    }

    pub(super) fn gain(&self, lower: f64, upper: f64) -> f64 {
        lower / self.scale - upper / self.scale
    }

    pub(super) fn accepts(&self, proposal: &[f64]) -> bool {
        let (p_lo, p_hi) = self.total;
        let (q_lo, q_hi) = mass(proposal);
        let mut lower = 0.;
        let mut neg_upper = 0.;
        for ((&p, &q), &(l, h)) in self.baseline.iter().zip(proposal).zip(self.bounds) {
            if p == 0. && q == 0. {
                continue;
            }
            // Multiply the normalized difference by both row masses.
            // Their product is positive and the coefficients sum to
            // zero, so subtracting any common center preserves the sign.
            let lo = add(mul(q, p_lo), mul(-p, q_hi));
            let hi = -add(mul(-q, p_hi), mul(p, q_lo));
            let left = add(scaled(l, self.scale), -self.center);
            let right = -add(scaled(-h, self.scale), self.center);
            let worst = |x| mul(x, if x < 0. { hi } else { lo });
            lower = add(lower, worst(left).min(worst(right)));
            // Evaluating just one endpoint gives an upper bound on
            // the minimum. Pick the likely minimizer and enclose the
            // rounding of that endpoint from both sides.
            let (x, y) = if q >= p {
                (left, -add(scaled(-l, self.scale), self.center))
            } else {
                (add(scaled(h, self.scale), -self.center), right)
            };
            neg_upper = add(neg_upper, worst(-x).min(worst(-y)));
        }
        lower >= 0. || (neg_upper <= 0. && exact::accepts(self.baseline, proposal, self.bounds))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rng::Rng;

    #[test]
    fn compare_small_rationals_including_mismatched_masses() {
        let mut rng = Rng::new(700301);
        for i in 0..2048 {
            let mut next = || i128::from(rng.next_u64() % 97);
            let p: [i128; 6] = std::array::from_fn(|_| next() + 1);
            let q: [i128; 6] = std::array::from_fn(|_| next() + 1);
            let p_mass = p.iter().sum::<i128>();
            let q_mass = q.iter().sum::<i128>();
            let gains: [(i128, i128); 6] = std::array::from_fn(|_| {
                let a = next() - 48;
                let b = next() - 48;
                (a.min(b), a.max(b))
            });
            let gain = (0..6)
                .map(|j| {
                    let d = q[j] * p_mass - p[j] * q_mass;
                    d * if d < 0 { gains[j].1 } else { gains[j].0 }
                })
                .sum::<i128>();
            let lift = |v: i128| v as f64 / 512.;
            let (p, q) = (p.map(lift), q.map(lift));
            let unit = match i % 4 {
                0 => f64::from_bits(1),
                1 => f64::MIN_POSITIVE,
                2 => 1.,
                _ => 2_f64.powi(1018),
            };
            let values = gains.map(|(lo, hi)| (lo as f64 * unit, hi as f64 * unit));
            assert_eq!(exact::accepts(&p, &q, &values), gain >= 0);
            assert_eq!(Check::new(&p, &q, &values).accepts(&q), gain >= 0);
        }
    }

    #[test]
    fn product_carries_cross_the_range_of_binary64() {
        let tiny = f64::from_bits(1);
        let high = f64::MAX;
        let p = [0.25, 0.5, 0.25, tiny];
        let q = [0.5, 0.25, 0.25, 0.];
        // The first two changes cancel in the limit. The last slot
        // changes both the coefficient signs and the row normalizer.
        for (first, last, improves) in [
            (high, -high, true),
            (-high, high, false),
            (tiny, 2. * tiny, false),
            (tiny, tiny, true),
        ] {
            let bounds = [(first, first), (first, first), (first, first), (last, last)];
            assert_eq!(exact::accepts(&p, &q, &bounds), improves);
            assert_eq!(Check::new(&p, &q, &bounds).accepts(&q), improves);
        }
    }
}
