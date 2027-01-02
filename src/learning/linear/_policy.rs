//! Multinomial logit on action features with a fixed reference policy.

use super::{_factor::Curvature, _newton::Change, Error, Factor, Linear};
use crate::rng::weight_peak;
use crate::root::{self, LogPolicy, PriorExample, PriorUpdate};

mod preferences;
mod win_loss;

impl<const N: usize> Linear<N, 1> {
    /// Learn the scores in a [`PriorUpdate`] of unit inverse temperature. Within each decision, weight each action by its prior times `exp(dot(features, weights))`. Normalize the teacher independently on each root. Minimize the total cross entropy plus half `penalty` times the squared norm of the weights.
    ///
    /// A teacher can supply visits from a longer search or an optimal action mask. For uniform priors this fits a softmax policy. Fit on separate decisions before grading a search. The damped Newton solver stores one centered feature vector per supported action. Use small sets of similarly scaled features.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// use arbolearn::root::PriorExample;
    ///
    /// let data = PriorExample {
    ///     scores: &[[0.], [1.]],
    ///     prior: &[2., 1.],
    ///     target: &[1., 3.],
    /// };
    /// let fit = Linear::fit_policy(&[data], 0.01)?;
    /// let mut policy = [0.; 2];
    /// fit.write_policy(data.scores, data.prior, &mut policy)?;
    /// assert!((0.72..0.75).contains(&policy[1]));
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Requires positive feature width, a positive finite penalty, and at least one decision. Weights must be nonnegative with positive mass on each side. Every target action with positive mass needs a positive prior. Rejects mismatched lengths, non-finite data or arithmetic, and failure to converge in 64 steps.
    pub fn fit_policy(
        examples: &[PriorExample<'_, [f64; N]>],
        penalty: f64,
    ) -> Result<Self, Error> {
        let mut log = LogPolicy::default();
        fit(examples.iter().map(|row| Row::new(row, &mut log)), penalty)
    }

    /// Fit a softmax over one list of (features, teacher weight) per decision. Each list has its own normalizer and may have a different number of actions. All actions have equal prior weight. A teacher weight of zero still includes the action as a possible alternative.
    ///
    /// ```
    /// use arbolearn::learning::linear::Linear;
    /// let roots = [vec![([2.], 1.), ([0.], 0.)], vec![([3.], 4.)]];
    /// let fit = Linear::fit_uniform_policy(roots, 1.)?;
    /// assert!(fit.predict([2.]) > fit.predict([0.]));
    /// # Ok::<(), arbolearn::learning::linear::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// As for [`Self::fit_policy`]. Each decision needs positive teacher mass.
    pub fn fit_uniform_policy(
        decisions: impl IntoIterator<Item = impl IntoIterator<Item = ([f64; N], f64)>>,
        penalty: f64,
    ) -> Result<Self, Error> {
        let mut log = LogPolicy::default();
        let (mut scores, mut prior, mut target) = (Vec::new(), Vec::new(), Vec::new());
        let rows = decisions.into_iter().map(|actions| {
            scores.clear();
            target.clear();
            for (x, weight) in actions {
                scores.push(x);
                target.push(weight);
            }
            prior.resize(scores.len(), 1.);
            Row::new(
                &PriorExample {
                    scores: &scores,
                    prior: &prior,
                    target: &target,
                },
                &mut log,
            )
        });
        fit(rows, penalty)
    }

    /// Write `prior * exp(score)` probabilities in legal action order. Excluded actions retain zero mass. The same map can score a root of any width, including one with a single supported move.
    ///
    /// # Errors
    ///
    /// Requires matching lengths, finite features and scores, and a nonnegative prior with positive mass. Discard the output on error.
    pub fn write_policy(
        &self,
        features: &[[f64; N]],
        prior: &[f64],
        policy: &mut [f64],
    ) -> Result<(), Error> {
        self.write_policy_with(features, prior, PriorUpdate::new(1.), policy)
    }

    /// Use the fitted scores with a root improvement rule. For example, choose a smaller step or limit relative entropy below the root. A zero step conditions the original prior on its positive support. The fitted weights are unchanged. Only the policy is returned.
    ///
    /// # Errors
    ///
    /// As in [`Self::write_policy`]. Also rejects invalid updates and non-finite intermediate results. Discard the output on error.
    pub fn write_policy_with(
        &self,
        features: &[[f64; N]],
        prior: &[f64],
        update: PriorUpdate,
        policy: &mut [f64],
    ) -> Result<(), Error> {
        if features.len() != prior.len() || prior.len() != policy.len() {
            return Err(Error::Dimensions);
        }
        let center = origin(features, prior)?;
        root::with_policy(prior.len(), |scores| {
            for ((score, x), &p) in scores.iter_mut().zip(features).zip(prior) {
                *score = if p == 0. {
                    0.
                } else {
                    let [s] = self.predict(relative(x, center));
                    s
                };
            }
            update.write_targets(scores, prior, policy)?;
            Ok(())
        })
    }
}

fn fit<const N: usize>(
    rows: impl Iterator<Item = Result<Row<N>, Error>>,
    penalty: f64,
) -> Result<Linear<N, 1>, Error> {
    let first = Factor::regularized(penalty)?;
    let rows = rows.collect::<Result<Vec<_>, _>>()?;
    let width = rows.iter().map(|r| r.0.len()).max().ok_or(Error::Empty)?;
    root::with_policy(width, |scratch| solve(&rows, penalty, first, scratch))
}

fn origin<'a, const N: usize>(
    features: &'a [[f64; N]],
    prior: &[f64],
) -> Result<&'a [f64; N], Error> {
    if !features
        .iter()
        .flatten()
        .chain(prior)
        .all(|x| x.is_finite())
    {
        return Err(Error::NonFinite);
    }
    let (i, _) = weight_peak(prior.iter().copied()).ok_or(Error::Policy)?;
    features.get(i).ok_or(Error::Dimensions)
}

fn relative<const N: usize>(x: &[f64; N], center: &[f64; N]) -> [f64; N] {
    let mut delta = *x;
    for (d, v) in delta.iter_mut().zip(center) {
        *d -= v;
    }
    delta
}

struct Action<const N: usize> {
    features: [f64; N],
    offset: f64,
    target: f64,
}

struct Row<const N: usize>(Vec<Action<N>>);

impl<const N: usize> Row<N> {
    fn new(example: &PriorExample<'_, [f64; N]>, log: &mut LogPolicy) -> Result<Self, Error> {
        let labels = example.labels()?;
        let center = origin(example.scores, example.prior)?;
        log.record(example.prior)?;
        let prior = log.example(example.target);
        let mut actions = Vec::with_capacity(example.scores.len());
        for ((x, &offset), (&p, &y)) in example
            .scores
            .iter()
            .zip(prior.scores)
            .zip(prior.prior.iter().zip(prior.target))
        {
            if p > 0. {
                actions.push(Action {
                    features: relative(x, center),
                    offset,
                    target: labels.probability(y),
                });
            }
        }
        Ok(Self(actions))
    }

    // Subtract the peak before reducing both terms. Taking log of a rounded probability would turn a finite loss into infinity.
    fn loss(&self, model: &Linear<N, 1>, policy: &mut [f64]) -> Result<f64, Error> {
        let mut best = f64::NEG_INFINITY;
        for (a, p) in self.0.iter().zip(&mut *policy) {
            let [s] = model.predict(a.features);
            *p = s + a.offset;
            if !p.is_finite() {
                return Err(Error::NonFinite);
            }
            best = best.max(*p);
        }
        let mut loss = 0.;
        for (a, &score) in self.0.iter().zip(policy.iter()) {
            if a.target > 0. {
                loss += a.target * (best - score);
            }
        }
        Ok(loss + root::boltzmann(policy, best, 1., 0.).ln())
    }
}

struct Step<const N: usize> {
    curvature: Curvature<N>,
    descent: [f64; N],
}

impl<const N: usize> Step<N> {
    // The gradient is the difference of feature expectations. The Hessian is the feature covariance. Use its square root to solve the Newton system without forming a dense normal matrix.
    fn add(&mut self, row: &Row<N>, policy: &[f64]) -> Result<(), Error> {
        let mut mean = [0.; N];
        for (a, &p) in row.0.iter().zip(policy) {
            for ((m, g), x) in mean.iter_mut().zip(&mut self.descent).zip(a.features) {
                *m += p * x;
                *g += (a.target - p) * x;
            }
        }
        for (a, &p) in row.0.iter().zip(policy) {
            if p > 0. {
                let s = p.sqrt();
                self.curvature
                    .add(relative(&a.features, &mean).map(|x| x * s))?;
            }
        }
        Ok(())
    }
}

trait Decision<const N: usize> {
    fn update(
        &self,
        model: &Linear<N, 1>,
        scratch: &mut [f64],
        step: Option<&mut Step<N>>,
    ) -> Result<f64, Error>;
}

impl<const N: usize> Decision<N> for Row<N> {
    fn update(
        &self,
        model: &Linear<N, 1>,
        scratch: &mut [f64],
        step: Option<&mut Step<N>>,
    ) -> Result<f64, Error> {
        let policy = scratch.get_mut(..self.0.len()).ok_or(Error::Dimensions)?;
        let loss = self.loss(model, policy)?;
        if let Some(state) = step {
            state.add(self, policy)?;
        }
        Ok(loss)
    }
}

fn objective<const N: usize>(
    rows: &[impl Decision<N>],
    model: &Linear<N, 1>,
    penalty: f64,
    scratch: &mut [f64],
    mut step: Option<&mut Step<N>>,
) -> Result<f64, Error> {
    let mut loss = model
        .weights
        .iter()
        .map(|[v]| (0.5 * v * penalty) * v)
        .sum::<f64>();
    for row in rows {
        loss += row.update(model, scratch, step.as_deref_mut())?;
    }
    if loss.is_finite() {
        Ok(loss)
    } else {
        Err(Error::NonFinite)
    }
}

fn solve<const N: usize>(
    rows: &[impl Decision<N>],
    penalty: f64,
    regularizer: Factor<N, 1>,
    scratch: &mut [f64],
) -> Result<Linear<N, 1>, Error> {
    let mut model = Linear::<N, 1>::zeros()?;
    let mut trial = Linear::zeros()?;
    for _ in 0..64 {
        let mut step = Step {
            curvature: Curvature::new(regularizer.clone(), rows.len()),
            descent: model.weights.each_ref().map(|[w]| -penalty * w),
        };
        let loss = objective(rows, &model, penalty, scratch, Some(&mut step))?;
        let delta = step.curvature.solve_gram(step.descent)?;
        let [gain] = delta.predict(step.descent);
        // A nonzero gradient may have squared length below f64 range.
        // Still test the full Newton correction against the objective.
        if gain == 0. && step.descent.iter().all(|g| *g == 0.) {
            return Ok(model);
        }
        match model.backtrack(&mut trial, &delta, loss, gain, |candidate| {
            objective(rows, candidate, penalty, scratch, None)
        }) {
            Ok(Change::Reduced) => (),
            Ok(Change::Roundoff) => return Ok(model),
            // Summation over many roots can mask a final tiny reduction.
            Err(Error::NoConvergence) if gain <= 1e-12 * (1. + loss) => return Ok(model),
            Err(error) => return Err(error),
        }
    }
    Err(Error::NoConvergence)
}

#[cfg(test)]
mod tests;
