//! Merge weighted groups without losing rare outcomes or mixing the units of the two variances.

use super::Parts;

/// The mean of weighted values with their own variances, for one player.
#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Mix {
    pub weight: f64,
    pub mean: f64,
    scatter: Total,
    noise: Total,
    luck: Total,
}

impl Mix {
    pub fn add(&mut self, weight: f64, value: f64, parts: Parts) {
        if weight <= 0.0 {
            return;
        }
        let previous = self.weight;
        self.weight += weight;
        let delta = value - self.mean;
        // Subtracting the updated mean from the heavier value can round a rare event's variance to zero.
        let (small, large) = (previous.min(weight), previous.max(weight));
        let cross = small * (large / self.weight);
        let square = (cross * delta) * delta;
        let old = self.mean;
        self.scatter.add(square, || {
            // Scale endpoints first. The distance between opposite extremes can itself overflow.
            let d = value * 2_f64.powi(-64) - old * 2_f64.powi(-64);
            (cross * d) * d
        });
        self.mean = if !delta.is_finite() {
            self.mean * (previous / self.weight) + value * (weight / self.weight)
        } else if previous < weight {
            value - delta * (previous / self.weight)
        } else {
            self.mean + delta * (weight / self.weight)
        };
        self.noise.add_weighted(weight, parts.noise);
        self.luck.add_weighted(weight, parts.luck);
    }

    /// Count the fraction `noisy` of the scatter as noise and the rest as luck.
    pub fn parts(&self, noisy: f64) -> Parts {
        if self.weight <= 0.0 {
            return Parts::default();
        }
        Parts {
            noise: self.noise.average(self.scatter, noisy, self.weight),
            luck: self.luck.average(self.scatter, 1. - noisy, self.weight),
        }
    }
}

/// A sum of nonnegative terms. Keep ordinary rounding until a sum overflows.
/// The extra 128 bits of range cover a visit count below 2^64 and a positive share of scatter down to 2^-53.
#[derive(Clone, Copy, Debug, Default)]
struct Total {
    sum: f64,
    reduced: bool,
}

fn factor() -> f64 {
    2_f64.powi(-128)
}

impl Total {
    fn add_weighted(&mut self, weight: f64, value: f64) {
        self.add(weight * value, || weight * (value * factor()));
    }

    fn add(&mut self, value: f64, reduced: impl FnOnce() -> f64) {
        if !self.reduced {
            let sum = self.sum + value;
            if sum.is_finite() {
                self.sum = sum;
                return;
            }
            self.sum *= factor();
            self.reduced = true;
        }
        self.sum += reduced();
    }

    fn smaller(self) -> f64 {
        if self.reduced {
            self.sum
        } else {
            self.sum * factor()
        }
    }

    fn average(self, scatter: Self, share: f64, weight: f64) -> f64 {
        // An infinite variance in one component contributes exactly zero to the other.
        if share == 0. {
            let mean = self.sum / weight;
            return if self.reduced { mean / factor() } else { mean };
        }
        if !self.reduced && !scatter.reduced {
            let sum = self.sum + share * scatter.sum;
            if sum.is_finite() {
                return sum / weight;
            }
        }
        ((self.smaller() + share * scatter.smaller()) / weight) / factor()
    }
}

/// Apply the discount twice if squaring it first would lose precision.
pub(super) fn discounted(discount: f64, parts: Parts) -> Parts {
    if discount == 0. {
        return Parts::default();
    }
    let square = discount * discount;
    let scale = |x| {
        if square < f64::MIN_POSITIVE {
            (discount * x) * discount
        } else {
            square * x
        }
    };
    Parts {
        noise: scale(parts.noise),
        luck: scale(parts.luck),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn variance_keeps_the_mean_and_the_other_component_when_one_part_overflows() {
        let mut mix = Mix::default();
        for x in [f64::MAX, -f64::MAX, f64::MAX, -f64::MAX] {
            mix.add(
                1.,
                x,
                Parts {
                    noise: 3.,
                    luck: 7.,
                },
            );
            assert!(mix.mean.is_finite());
        }
        assert!((mix.mean / f64::MAX).abs() < 1e-15);
        assert_eq!(
            mix.parts(1.),
            Parts {
                noise: f64::INFINITY,
                luck: 7.
            }
        );
        assert_eq!(
            mix.parts(0.),
            Parts {
                noise: 3.,
                luck: f64::INFINITY
            }
        );
    }

    #[test]
    fn variance_divides_large_totals_before_returning_them() {
        let mut mix = Mix::default();
        let unit = 2.0_f64.powi(511);
        let expected = unit * unit;
        let weight = 2.0_f64.powi(40);
        for x in [unit, -unit, unit, -unit] {
            mix.add(
                weight,
                x,
                Parts {
                    noise: expected,
                    luck: 1e-310,
                },
            );
        }
        let parts = mix.parts(1.);
        assert!((parts.noise / expected - 2.).abs() < 1e-14, "{parts:?}");
        assert_eq!(parts.luck, 1e-310);

        let mut half = Mix::default();
        let big = f64::MAX * 0.75;
        half.add(
            1.,
            -unit,
            Parts {
                noise: big,
                luck: big,
            },
        );
        half.add(
            1.,
            unit,
            Parts {
                noise: big,
                luck: big,
            },
        );
        let both = half.parts(0.5);
        assert_eq!(both.noise, big + 0.5 * expected);
        assert_eq!(both.luck, both.noise);
    }

    #[test]
    fn variance_handles_a_rare_value_across_opposite_extremes() {
        let mut mix = Mix::default();
        mix.add(1., f64::MAX, Parts::default());
        mix.add(f64::MIN_POSITIVE / 256., -f64::MAX, Parts::default());
        let parts = mix.parts(0.);
        assert_eq!(parts.noise, 0.);
        assert!(
            (parts.luck / f64::MAX - 1. / 16.).abs() < 1e-14,
            "{parts:?}"
        );
    }

    #[test]
    fn zero_and_tiny_discounts_scale_each_part_independently() {
        let parts = Parts {
            noise: f64::INFINITY,
            luck: 2_f64.powi(1023),
        };
        assert_eq!(discounted(0., parts), Parts::default());
        let small = discounted(2_f64.powi(-600), parts);
        assert_eq!(small.noise, f64::INFINITY);
        assert_eq!(small.luck, 2_f64.powi(-177));
    }
}
