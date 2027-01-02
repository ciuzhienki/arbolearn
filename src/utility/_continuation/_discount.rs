//! Preserve the exponent range needed when a large payoff follows tiny discounts.

use super::{Continuation, Utility};

// Discounts are nonnegative. Store an ordinary product verbatim. A negative
// entry stores the negated product times 2^1080, still in one word. Splitting
// the lift in half keeps both operands normal even at the smallest input.
const UP: f64 = f64::from_bits((1023 + 540) << 52);
const DOWN: f64 = 1. / UP;

#[derive(Clone, Copy, PartialEq)]
pub(super) struct Discount(f64);

impl std::fmt::Debug for Discount {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.0 < 0. {
            write!(f, "{:?} * 2^-1080", -self.0)
        } else {
            std::fmt::Debug::fmt(&self.0, f)
        }
    }
}

impl Discount {
    pub(super) const ONE: Self = Self(1.);

    #[inline]
    pub(super) fn is_zero(self) -> bool {
        self.0 == 0.
    }

    #[inline]
    pub(super) fn times(self, factor: f64) -> Self {
        let product = self.0 * factor;
        if product >= f64::MIN_POSITIVE || self.is_zero() {
            Self(product)
        } else if factor == 0. {
            Self(factor)
        } else if self.0 < 0. {
            Self::lifted(-product)
        } else {
            Self::lifted((self.0 * UP) * (factor * UP))
        }
    }

    #[inline]
    fn lifted(product: f64) -> Self {
        // Below 2^-2102 even multiplication by MAX rounds to zero.
        // Keep the path live until an actual zero discount arrives.
        Self(-product.max(f64::MIN_POSITIVE))
    }

    #[cfg(any(feature = "rl", test))]
    #[inline]
    pub(super) fn then(self, tail: Self) -> Self {
        if tail.0 >= 0. {
            self.times(tail.0)
        } else if self.0 >= 0. {
            tail.times(self.0)
        } else {
            // The two inputs have both been lifted. Remove one lift.
            Self::lifted((self.0 * DOWN) * (tail.0 * DOWN))
        }
    }

    #[inline]
    pub(super) fn scaled(self, factor: f64) -> f64 {
        if self.0 >= 0. {
            self.0 * factor
        } else {
            self.apply_small(Continuation::new(factor)).value()
        }
    }

    #[inline]
    pub(super) fn apply<R: Utility>(self, value: Continuation<R>) -> Continuation<R> {
        if self.0 >= 0. {
            value.scale(self.0)
        } else {
            self.apply_small(value)
        }
    }

    #[cold]
    fn apply_small<R: Utility>(self, value: Continuation<R>) -> Continuation<R> {
        // Only the final multiplication may round a contributing term.
        // When lowering the coefficient would make it subnormal, the
        // payoff must be large enough to absorb both factors exactly.
        let half = -self.0 * DOWN;
        let value = value.scale(DOWN);
        if half >= f64::MIN_POSITIVE {
            value.scale(half)
        } else {
            value.scale(DOWN).scale(-self.0)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Backup, Continuation, Prefix};
    use crate::utility::GeneralSum;

    #[test]
    fn a_rounded_zero_product_can_still_weight_a_finite_payoff() {
        let path = |d| {
            Prefix::new().append(Backup {
                reward: 0.,
                discount: d,
            })
        };
        let tiny = f64::from_bits(1);
        let normal = f64::MIN_POSITIVE;
        let huge = 2f64.powi(1023);
        let small = 2f64.powi(-600);
        for (a, b, leaf, expected) in [
            (small, small, huge, 2f64.powi(-177)),
            (0.5, tiny, huge, 2f64.powi(-52)),
            (normal / 2., normal / 2., huge, normal / 2.),
            (normal / 2., tiny, huge, tiny),
            (normal / 4., tiny, huge, 0.),
            (normal / 4., tiny, f64::MAX, tiny),
            (tiny, tiny, f64::MAX, 0.),
        ] {
            let step = Backup {
                reward: leaf,
                discount: 0.,
            };
            let mut direct = path(a);
            direct.discount_by(b);
            for prefix in [direct, path(a).then(path(b)), path(b).then(path(a))] {
                assert_eq!(prefix.edge().discount, 0.);
                assert!(!prefix.is_closed());
                assert_eq!(prefix.apply(leaf), expected);
                assert_eq!(prefix.apply(-leaf), -expected);
                assert_eq!(prefix.scaled_discount(leaf), expected);
                let end = prefix.append(step);
                assert!(end.is_closed());
                assert_eq!(end.apply(f64::NAN), expected);
            }
        }
    }

    #[test]
    fn subnormal_discounts_keep_both_player_corrections_until_the_join() {
        let big = 2f64.powi(1000);
        let correction = 2f64.powi(946);
        let small = 2f64.powi(-600);
        let offset = 2f64.powi(-200);
        let suffix = Continuation::new(GeneralSum([big, -big]))
            .plus(Continuation::new(GeneralSum([correction, -correction])));
        let prefix = Prefix::new()
            .append(Backup {
                reward: GeneralSum([-offset, offset]),
                discount: small,
            })
            .append(Backup {
                reward: GeneralSum([0.; 2]),
                discount: small,
            });
        let residual = 2f64.powi(-254);
        assert_eq!(
            prefix.join(suffix).value(),
            GeneralSum([residual, -residual])
        );
    }

    #[test]
    fn ordinary_products_and_explicit_zeros_keep_their_rounding() {
        assert_eq!(size_of::<Prefix>(), size_of::<[f64; 3]>());
        let min = f64::MIN_POSITIVE;
        for d in [
            min.next_up(),
            min,
            min.next_down(),
            f64::from_bits(1),
            0.,
            -0.,
        ] {
            let prefix = Prefix::new().append(Backup {
                reward: 0.,
                discount: d,
            });
            assert_eq!(prefix.edge().discount.to_bits(), d.to_bits());
            assert_eq!(prefix.is_closed(), d == 0.);
            assert_eq!(prefix.apply(f64::MAX), d * f64::MAX);
            for zero in [0., -0.] {
                let end = prefix.append(Backup {
                    reward: 0.,
                    discount: zero,
                });
                assert!(end.is_closed());
                assert_eq!(end.edge().discount.to_bits(), (d * zero).to_bits());
                assert_eq!(end.apply(f64::NAN), 0.);
            }
        }
        let mut prefix = Prefix::new();
        let mut product = 1.;
        for d in [0.97, 0.125, 0.9, 0.99, 1., 0.55]
            .into_iter()
            .cycle()
            .take(600)
        {
            product *= d;
            prefix = prefix.append(Backup {
                reward: 0.,
                discount: d,
            });
            assert_eq!(prefix.edge().discount, product);
            assert_eq!(prefix.apply(f64::MAX), product * f64::MAX);
        }
    }
}
