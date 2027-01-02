//! Fit one coefficient for exponential updates on held-out roots.

use super::{Error, PriorUpdate, improve, with_policy};
use crate::rng::WeightScale;

/// One decision with a reference policy and a teacher distribution.
/// Use scalar scores for [`PriorUpdate::fit_temperature`]. With `rl`, use
/// arrays of action features for `Linear::fit_policy`. Slots must be in
/// the same order. The number of slots can vary by root.
#[derive(Clone, Copy, Debug)]
pub struct PriorExample<'a, S = f64> {
    /// A score or feature vector for each action of the acting player.
    pub scores: &'a [S],
    /// Nonnegative reference weights. Zero excludes a slot.
    pub prior: &'a [f64],
    /// Nonnegative teacher weights, such as search visits or a label distribution.
    pub target: &'a [f64],
}

impl PriorUpdate {
    /// Fit the inverse temperature in `prior * exp(beta * score)`.
    ///
    /// Minimize mean cross entropy over the supplied roots, giving each
    /// root one vote regardless of its total target weight. Restrict `beta`
    /// to `[0, maximum]`. A flat objective returns zero. The result uses
    /// the same divergence and value rule as [`Self::new`].
    ///
    /// For policy calibration, use log probabilities as scores and a
    /// uniform reference on their positive support. For tree readouts,
    /// use Q as scores and the network policy as the reference. Fit on
    /// separate roots before comparing either decision rule.
    ///
    /// ```
    /// use arbolearn::root::{PriorExample, PriorUpdate};
    ///
    /// let row = PriorExample {
    ///     scores: &[0., 1.],
    ///     prior: &[2., 1.],
    ///     target: &[1., 3.],
    /// };
    /// let fit = PriorUpdate::fit_temperature(&[row], 8.)?;
    /// assert!((fit.inverse_temperature - 6_f64.ln()).abs() < 1e-12);
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires at least one example, a finite nonnegative upper bound,
    /// matching lengths, finite scores and valid distributions. A target
    /// outside the prior support has infinite loss at every temperature.
    pub fn fit_temperature(examples: &[PriorExample<'_>], maximum: f64) -> Result<Self, Error> {
        Self::new(maximum).check_parameters()?;
        if examples.is_empty() {
            return Err(Error::NoDecision);
        }
        let rows = examples
            .iter()
            .copied()
            .map(Row::new)
            .collect::<Result<Vec<_>, _>>()?;
        let width = examples.iter().map(|r| r.scores.len()).max().unwrap_or(0);
        let beta = with_policy(width, |temp| {
            fit(maximum, |beta| {
                let mut total = Moments::default();
                for row in &rows {
                    row.accumulate(beta, temp, &mut total);
                }
                total
            })
        });
        Ok(Self::new(beta))
    }
}

struct Row<'a> {
    example: PriorExample<'a>,
    labels: WeightScale,
}

impl<S> PriorExample<'_, S> {
    pub(crate) fn labels(&self) -> Result<WeightScale, Error> {
        let Self {
            scores,
            prior,
            target,
        } = *self;
        if scores.len() != prior.len() || prior.len() != target.len() {
            return Err(Error::Dimensions);
        }
        if !prior.iter().chain(target).all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        if prior
            .iter()
            .zip(target)
            .any(|(&p, &y)| p < 0. || y < 0. || (p == 0. && y > 0.))
        {
            return Err(Error::InvalidRule);
        }
        WeightScale::new(target.iter().copied()).ok_or(Error::NoDecision)
    }
}

impl<'a> Row<'a> {
    fn new(example: PriorExample<'a>) -> Result<Self, Error> {
        let labels = example.labels()?;
        if !example.scores.iter().all(|x| x.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(Self { example, labels })
    }

    // The gradient is the difference of expected scores. Its derivative
    // is the predicted variance. Center at each root's best live score.
    fn accumulate(&self, beta: f64, temp: &mut [f64], total: &mut Moments) {
        let PriorExample {
            scores,
            prior,
            target,
        } = self.example;
        let row = prior.iter().copied().zip(scores.iter().copied());
        let (temp, _) = temp.split_at_mut(scores.len());
        let valid = improve(row, beta, temp);
        debug_assert!(valid);
        // A gap can exceed another by more than the range of f64.
        // Do not let an action with zero mass on both sides erase
        // smaller differences once the exponential has underflowed.
        let live = || {
            scores
                .iter()
                .zip(temp.iter())
                .zip(target)
                .filter_map(|((&x, &p), &y)| (p != 0. || y != 0.).then_some((x, p, y)))
        };
        let (low, top) = live().fold((f64::MAX, f64::MIN), |(lo, hi), (x, _, _)| {
            (lo.min(x), hi.max(x))
        });
        if low == top {
            return;
        }
        let scale = total.cover((top - low).min(f64::MAX));
        let points = || {
            live().map(|(x, p, y)| {
                let diff = x - top;
                let d = if diff.is_finite() {
                    diff / scale
                } else {
                    x / scale - top / scale
                };
                (d, p, self.labels.probability(y))
            })
        };
        let (mut mean, mut slope) = (0., 0.);
        for (d, p, y) in points() {
            mean += d * p;
            slope += d * (p - y);
        }
        total.gradient += slope;
        total.curvature += points()
            .map(|(d, p, _)| p * (d - mean).powi(2))
            .sum::<f64>();
    }
}

#[derive(Default)]
struct Moments {
    scale: f64,
    gradient: f64,
    curvature: f64,
}

impl Moments {
    // Use the same units across all roots at this probe. Rescale the
    // first and second moments when a wider live row arrives.
    fn cover(&mut self, span: f64) -> f64 {
        if self.scale < span {
            let ratio = self.scale / span;
            self.gradient *= ratio;
            self.curvature *= ratio * ratio;
            self.scale = span;
        }
        self.scale
    }
}

fn fit(maximum: f64, mut moments: impl FnMut(f64) -> Moments) -> f64 {
    let mut at = moments(0.);
    if maximum == 0. || at.gradient >= 0. {
        return 0.;
    }
    if moments(maximum).gradient <= 0. {
        return maximum;
    }
    let (mut lo, mut hi) = (0.0_f64, maximum);
    let mut beta = lo;
    let mut steps = 0;
    loop {
        if hi.to_bits() - lo.to_bits() <= 1 || hi <= lo * (1. + 1e-14) {
            return lo;
        }
        let next = beta - (at.gradient / at.curvature) / at.scale;
        beta = if steps < 16 && lo < next && next < hi {
            steps += 1;
            next
        } else {
            f64::from_bits(lo.to_bits() + (hi.to_bits() - lo.to_bits()) / 2)
        };
        at = moments(beta);
        if at.gradient < 0. {
            lo = beta;
        } else if at.gradient > 0. {
            hi = beta;
        } else {
            return beta;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAIR: PriorExample<'static> = PriorExample {
        scores: &[0., 1.],
        prior: &[1., 1.],
        target: &[1., 3.],
    };

    #[test]
    fn roots_share_a_coefficient_with_equal_weight_and_different_supports() -> Result<(), Error> {
        let masked = PriorExample {
            prior: &[0., 1., 1.],
            target: &[0., 4000., 4000.],
            scores: &[f64::MAX, 10., 11.],
        };
        // Between these two teachers the second action has probability 5/8.
        for prior in [[1., 1.], [1e120; 2], [f64::from_bits(1); 2]] {
            let fit = PriorUpdate::fit_temperature(
                &[
                    masked,
                    PriorExample {
                        prior: &prior,
                        ..PAIR
                    },
                ],
                1e300,
            )?;
            assert!((fit.inverse_temperature - (5_f64 / 3.).ln()).abs() < 1e-13);
        }
        Ok(())
    }

    #[test]
    fn limits_and_score_translations_preserve_the_optimum() -> Result<(), Error> {
        let fit = |scores: &[f64]| {
            PriorUpdate::fit_temperature(&[PriorExample { scores, ..PAIR }], 4.)
                .map(|u| u.inverse_temperature)
        };
        assert_eq!(fit(&[1., 0.])?, 0.);
        assert_eq!(fit(&[7., 7.])?, 0.);
        assert_eq!(fit(&[0., 0.01])?, 4.);
        assert_eq!(fit(&[0., 1.])?, fit(&[1000., 1001.])?);
        let x = f64::MAX;
        assert!((fit(&[-x, x])? * x * 2. - 3_f64.ln()).abs() < 1e-13);
        let tiny = 1e-300;
        let row = PriorExample {
            scores: &[0., tiny],
            ..PAIR
        };
        let fit = PriorUpdate::fit_temperature(&[row], f64::MAX)?;
        assert!((fit.inverse_temperature * tiny - 3_f64.ln()).abs() < 1e-13);
        Ok(())
    }

    #[test]
    fn a_saturated_bad_action_does_not_hide_small_score_gaps() -> Result<(), Error> {
        for gap in [1e-200, 1e-300] {
            let row = PriorExample {
                scores: &[0., gap, -1e200],
                prior: &[1., 1., 1.],
                target: &[1., 3., 0.],
            };
            let dead = PriorExample {
                scores: &[0., -1e290],
                prior: &[1., 1.],
                target: &[1., 0.],
            };
            for examples in [[row, row], [dead, row], [row, dead]] {
                let beta = PriorUpdate::fit_temperature(&examples, 100. / gap)?.inverse_temperature;
                assert!((beta * gap - 3_f64.ln()).abs() < 1e-13, "beta {beta:e}");
            }
        }
        Ok(())
    }

    #[test]
    fn invalid_examples_are_checked_even_when_the_cap_is_zero() {
        for (bad, cause) in [
            (
                PriorExample {
                    target: &[1.],
                    ..PAIR
                },
                Error::Dimensions,
            ),
            (
                PriorExample {
                    target: &[0., 0.],
                    ..PAIR
                },
                Error::NoDecision,
            ),
            (
                PriorExample {
                    prior: &[1., 0.],
                    ..PAIR
                },
                Error::InvalidRule,
            ),
            (
                PriorExample {
                    target: &[-1., 3.],
                    ..PAIR
                },
                Error::InvalidRule,
            ),
            (
                PriorExample {
                    scores: &[0., f64::NAN],
                    ..PAIR
                },
                Error::NonFinite,
            ),
        ] {
            assert_eq!(PriorUpdate::fit_temperature(&[PAIR, bad], 0.), Err(cause));
        }
        assert_eq!(
            PriorUpdate::fit_temperature(&[], 1.),
            Err(Error::NoDecision)
        );
        for maximum in [-1., f64::NAN, f64::INFINITY] {
            assert_eq!(
                PriorUpdate::fit_temperature(&[PAIR], maximum),
                Err(Error::InvalidRule)
            );
        }
    }
}
