//! Outward bounds for an affine edge. Inputs here are binary64 numbers
//! themselves. Uncertainty from an earlier edge travels in its endpoints.
use super::Backup;
use std::cmp::Ordering;

#[cfg(any(feature = "rl", feature = "search"))]
impl<U: super::Utility> Backup<U> {
    // Validate each coordinate once. Return true if applying the edge to
    // a finite child might overflow. For 0 <= d <= 1, |d * child| <= MAX.
    // The first sum that rounds to infinity is MAX + half an ulp of MAX.
    #[inline]
    pub(crate) fn check_edge_range<E>(
        self,
        invalid_discount: E,
        invalid_reward: E,
    ) -> Result<bool, E> {
        const HALF_ULP: f64 = (f64::MAX - f64::MAX.next_down()) * 0.5;
        if !(0. ..=1.).contains(&self.discount) {
            return Err(invalid_discount);
        }
        let mut large = false;
        for p in 0..U::PLAYERS {
            let r = self.reward.of(p).abs();
            if r < HALF_ULP {
                continue;
            }
            if !r.is_finite() {
                return Err(invalid_reward);
            }
            large = true;
        }
        Ok(large && self.discount > 0.)
    }
}

impl Backup<f64> {
    /// Enclose the exact real return on an interval of child values.
    /// Pass ordered finite child endpoints, a finite reward and a
    /// discount in `[0, 1]`. A zero discount ignores the child interval
    /// entirely. Each endpoint rounds outward to the nearest value in
    /// that direction, including infinity if no finite bound exists.
    ///
    /// ```
    /// use arbolearn::utility::Backup;
    /// let big = (1_u64 << 54) as f64;
    /// let a = Backup { reward: big, discount: 1. };
    /// let b = Backup { reward: -big, discount: 1. };
    /// assert_eq!(b.apply(a.apply(1.)), 0.);
    /// let (lo, hi) = b.enclose(a.enclose((1., 1.)));
    /// assert!(lo <= 1. && hi >= 1.);
    /// ```
    #[must_use]
    #[inline]
    pub fn enclose(self, child: (f64, f64)) -> (f64, f64) {
        if self.discount == 0. {
            return (self.reward, self.reward);
        }
        if self.reward == 0. && self.discount == 1. {
            return child;
        }
        let (lo, hi) = endpoint(self, child.0);
        if child.0 == child.1 {
            (lo, hi)
        } else {
            (lo, endpoint(self, child.1).1)
        }
    }
}

// FastTwoSum. Subtract the larger operand first. Subtracting the
// smaller one from a rounded sum near MAX can overflow, even when
// both the exact sum and its error are finite.
#[inline]
fn tail(a: f64, b: f64, sum: f64) -> f64 {
    if a.abs() >= b.abs() {
        b - (sum - a)
    } else {
        a - (sum - b)
    }
}

#[inline]
fn directed(x: f64, direction: Option<Ordering>) -> (f64, f64) {
    match direction {
        Some(Ordering::Equal) => (x, x),
        Some(Ordering::Less) => (x.next_down(), x),
        Some(Ordering::Greater) => (x, x.next_up()),
        None => (x.next_down(), x.next_up()),
    }
}

#[inline]
fn endpoint(edge: Backup<f64>, child: f64) -> (f64, f64) {
    let (r, d) = (edge.reward, edge.discount);
    if child == 0. {
        return (r, r);
    }
    let value = edge.apply(child);
    if !value.is_finite() {
        return (value.next_down(), value.next_up());
    }
    if d == 1. {
        return directed(value, tail(r, child, value).partial_cmp(&0.));
    }
    if value == r {
        // This also covers a nonzero product rounding to zero.
        return directed(value, child.partial_cmp(&0.));
    }

    // Compare d*x with value-r. Rounding is monotonic, so distinct
    // rounded values already establish the direction. If they coincide,
    // compare their two residuals, avoiding a second cancellation.
    let product = d * child;
    let delta = value - r;
    if product != delta {
        return directed(value, product.partial_cmp(&delta));
    }
    let error = tail(value, -r, delta);
    let order = if product.abs() < f64::MIN_POSITIVE * 2_f64.powi(54) {
        // The product spans at most 106 bits. Its magnitude here is
        // at least half a subnormal unit (delta is nonzero). Lift even
        // the last product bit above underflow. d <= 1 leaves headroom.
        let scale = 2_f64.powi(108);
        (d * scale)
            .mul_add(child, -(product * scale))
            .partial_cmp(&(error * scale))
    } else {
        d.mul_add(child, -product).partial_cmp(&error)
    };
    directed(value, order)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_discount_infinities_underflow_and_signed_cancellation() {
        let tiny = f64::from_bits(1);
        let exact = |r, d, x| {
            Backup {
                reward: r,
                discount: d,
            }
            .enclose((x, x))
        };
        assert_eq!(exact(1., 0., f64::NAN), (1., 1.));
        assert_eq!(exact(0., 0.5, 2. * tiny), (tiny, tiny));
        assert_eq!(exact(0., 0.5, tiny), (0., tiny));
        assert_eq!(exact(0., 0.5, -tiny), (-tiny, -0.));
        assert_eq!(exact(0., 0.5, 3. * tiny), (tiny, 2. * tiny));
        assert_eq!(exact(-tiny, 0.5, 3. * tiny), (0., tiny));
        assert_eq!(exact(tiny, 0.5, -3. * tiny), (-tiny, 0.));
        assert_eq!(
            exact(f64::MAX, tiny, -tiny),
            (f64::MAX.next_down(), f64::MAX)
        );
        assert_eq!(exact(f64::MAX, 1., 1.), (f64::MAX, f64::INFINITY));
        assert_eq!(exact(f64::MAX, 1., -f64::MAX), (0., 0.));
        let d = 1_f64.next_down();
        let x = 1_f64.next_up();
        let v = d.mul_add(x, -1.);
        assert!(v > 0.);
        assert_eq!(exact(-1., d, x), (v, v));
        let big = (1_u64 << 54) as f64;
        assert_eq!(exact(big, 1., 1.), (big, big.next_up()));
        assert_eq!(exact(-big, 1., -1.), ((-big).next_down(), -big));
    }

    #[test]
    fn a_finite_sum_near_max_needs_a_finite_residual() {
        let m = f64::MAX;
        let ulp = m - m.next_down();
        for (discount, child) in [(1., -1.5 * ulp), (0.5, -3. * ulp)] {
            let edge = Backup {
                reward: m,
                discount,
            };
            let (lo, hi) = edge.enclose((child, child));
            assert_eq!((lo, hi), (m.next_down().next_down(), m.next_down()));
            let opposite = Backup {
                reward: -m,
                discount,
            };
            assert_eq!(opposite.enclose((-child, -child)), (-hi, -lo));
        }
    }

    #[test]
    #[cfg(any(feature = "search", feature = "rl"))]
    fn binary_product_oracle_covers_the_full_exponent_range() {
        let mut rng = crate::rng::Rng::new(987231);
        let finite = |bits: u64| {
            let value = f64::from_bits(bits);
            if value.is_finite() { value } else { 0. }
        };
        for i in 0..60_000 {
            let x = finite(rng.next_u64());
            let discount = match i % 4 {
                0 => 1.,
                1 => rng.open01(),
                _ => finite(rng.next_u64()).abs().min(1.),
            };
            let reward = if i % 3 == 0 {
                -(discount * x)
            } else {
                finite(rng.next_u64())
            };
            let edge = Backup { reward, discount };
            let (lo, hi) = edge.enclose((x, x));
            assert!(
                lo == hi || lo.next_up() == hi,
                "{edge:?} child={x} [{lo},{hi}]"
            );
            for (bound, bad) in [(lo, Ordering::Less), (hi, Ordering::Greater)] {
                assert!(!bound.is_nan());
                if bound.is_finite() {
                    let mut error = crate::root::Products::zero();
                    error.add(discount, x);
                    error.add(1., reward);
                    error.add(-1., bound);
                    let expected = if lo == hi {
                        Ordering::Equal
                    } else {
                        bad.reverse()
                    };
                    assert_eq!(error.sign(), expected, "{edge:?} child={x} bound={bound}");
                }
            }
        }
    }

    #[test]
    fn compare_against_integer_numerators_before_final_rounding() {
        let mut rng = crate::rng::Rng::new(45547);
        let unit = 1_i128 << 40;
        for _ in 0..20_000 {
            let mut next = || i128::from(rng.next_u64() >> 24);
            let g = next();
            let x = next() - unit / 2;
            let r = next() - unit / 2;
            let target = unit * r + g * x;
            let edge = Backup {
                reward: r as f64,
                discount: g as f64 / unit as f64,
            };
            let (lo, hi) = edge.enclose((x as f64, x as f64));
            let scaled = |v: f64| (v * unit as f64) as i128;
            assert!(scaled(lo) <= target && target <= scaled(hi));
            if lo != hi {
                assert_eq!(lo.next_up(), hi);
            }
            let negative = Backup {
                reward: -edge.reward,
                ..edge
            };
            assert_eq!(negative.enclose((-(x as f64), -(x as f64))), (-hi, -lo));
        }
    }
}
