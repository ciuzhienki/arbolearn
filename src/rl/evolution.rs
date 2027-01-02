//! Derivative-free policy search with the cross-entropy method. Suitable when the objective is a whole-episode score and the policy has a small number of real parameters.

//!
//! As a [learner](super::training::Learner), [`CrossEntropy`] fits a
//! single, state-independent proposal to a batch of search targets.
//! This form can train from replay without drawing a new population.

use crate::rng::Rng;
use crate::root::{self, Rule, TrainingTargets};
use std::convert::Infallible;

#[cfg(feature = "search")]
mod _halving;
mod _learning;
#[cfg(feature = "search")]
mod _outcome;
#[cfg(feature = "search")]
mod _proposal;
#[cfg(feature = "search")]
pub use _proposal::GaussianProposal;
#[cfg(test)]
mod _tests;

struct Draw {
    rng: Rng,
    seed: u64,
    population: Vec<Vec<f64>>,
}

/// A population and its selection rule. Higher scores are better.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CemConfig {
    pub population: usize,
    /// Number of top scores to fit. Ties at the boundary share the remaining mass.
    pub elite: usize,
    /// Minimum standard deviation in each parameter, preserving exploration.
    pub floor: f64,
}

/// The optimizer owns its draw stream. A clone continues from the same generation.
#[derive(Clone, Debug, PartialEq)]
pub struct CrossEntropy {
    config: CemConfig,
    center: Vec<f64>,
    deviation: Vec<f64>,
    rng: Rng,
}

/// The fitted distribution and candidate stream between two generations. Keep the evaluation function and any task data separately.
#[derive(Clone, Debug, PartialEq)]
pub struct CemState {
    pub config: CemConfig,
    pub center: Vec<f64>,
    pub deviation: Vec<f64>,
    pub stream: [u64; 4],
}

/// A candidate's score belongs to this generation's evaluation seed. Compare policies from different generations on a separate, fixed set of trials.
#[derive(Clone, Debug, PartialEq)]
pub struct Generation {
    pub winner: Vec<f64>,
    pub best: f64,
    /// Lowest score with positive weight under this generation's root rule.
    pub cutoff: f64,
    pub seed: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error<E = Infallible> {
    EmptyParameters,
    InvalidPopulation,
    InvalidDeviation,
    InvalidStream,
    Width,
    InvalidPolicy,
    NonFinite,
    ScoreCount,
    #[cfg(feature = "search")]
    Halving(crate::sampled::Error),
    Evaluation(E),
}

impl<E: std::fmt::Debug> std::fmt::Display for Error<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::EmptyParameters => "provide at least one parameter",
            Self::InvalidPopulation => {
                "expected a positive elite count smaller than the population"
            }
            Self::InvalidDeviation => {
                "expected one finite scale per coordinate at or above a positive floor"
            }
            Self::InvalidStream => "invalid candidate stream",
            Self::Width => "expected one parameter per coordinate",
            Self::InvalidPolicy => "expected a valid root rule or a finite policy with unit mass",
            Self::NonFinite => "non-finite parameter or score",
            Self::ScoreCount => "expected one result per requested candidate",
            #[cfg(feature = "search")]
            Self::Halving(error) => return write!(f, "halving failed ({error:?})"),
            Self::Evaluation(error) => return write!(f, "policy evaluation failed ({error:?})"),
        })
    }
}
impl<E: std::fmt::Debug> std::error::Error for Error<E> {}

impl CrossEntropy {
    /// Start from an isotropic normal distribution. Later generations fit one scale per coordinate.
    ///
    /// # Errors
    ///
    /// Rejects empty or non-finite parameters, invalid scales, and invalid selection counts.
    pub fn new(
        center: impl Into<Vec<f64>>,
        deviation: f64,
        config: CemConfig,
        seed: u64,
    ) -> Result<Self, Error> {
        let center = center.into();
        Self::from_state(CemState {
            config,
            deviation: vec![deviation; center.len()],
            center,
            stream: Rng::new(seed).state(),
        })
    }

    /// Snapshot the next population's distribution and random stream.
    pub fn state(&self) -> CemState {
        CemState {
            config: self.config,
            center: self.center.clone(),
            deviation: self.deviation.clone(),
            stream: self.rng.state(),
        }
    }

    /// Recover from [`Self::state`] without repeating any generations.
    ///
    /// # Errors
    ///
    /// Rejects invalid or mismatched parameters, selection counts, and random streams.
    pub fn from_state(state: CemState) -> Result<Self, Error> {
        let CemState {
            config,
            center,
            deviation,
            stream,
        } = state;
        if center.is_empty() {
            return Err(Error::EmptyParameters);
        }
        if center.iter().any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        if config.elite == 0 || config.elite >= config.population {
            return Err(Error::InvalidPopulation);
        }
        if deviation.len() != center.len()
            || deviation
                .iter()
                .any(|&d| !(config.floor > 0.0 && config.floor <= d && d.is_finite()))
        {
            return Err(Error::InvalidDeviation);
        }
        Ok(Self {
            config,
            deviation,
            center,
            rng: Rng::from_state(stream).ok_or(Error::InvalidStream)?,
        })
    }

    /// The current policy parameters. Evaluate this vector on fresh starts to measure progress.
    pub fn center(&self) -> &[f64] {
        &self.center
    }
    pub fn deviation(&self) -> &[f64] {
        &self.deviation
    }
    pub fn config(&self) -> CemConfig {
        self.config
    }

    /// Fit this diagonal Gaussian to a root policy with [`TrainingTargets::action_moments`]. Any rule, including a search's own visit distribution, can supply the weights. Preserve repeated proposals, the deviation floor, and the random stream. The root value is not used. A policy carries no record of tied returns, so uniform weights are fitted like any others. With the `search` feature, `fit_outcome` reads the returns of a sampled root and skips the fit when they are all equal.
    ///
    /// # Errors
    ///
    /// Rejects an empty policy, invalid weights or mass differing from one by more than `1e-10`, non-finite coordinates, and mismatched widths. A rejected fit leaves the distribution unchanged.
    ///
    /// ```
    /// use arbolearn::rl::evolution::{CemConfig,CrossEntropy};
    /// use arbolearn::root::{Branch,Rule};
    /// let config = CemConfig { population:16,elite:4,floor:0.1 };
    /// let mut policy = CrossEntropy::new([0.,0.],1.,config,2)?;
    /// let targets = Rule::Elite(2).targets(0, [
    ///     Branch::new([1.,3.], 4.), Branch::new([3.,3.], 5.), Branch::new([8.,8.], 1.)
    /// ])?;
    /// policy.distill(&targets)?;
    /// assert_eq!(policy.center(), [2.,3.]);
    /// assert_eq!(policy.deviation()[1], 0.1);
    /// # Ok::<(),Box<dyn std::error::Error>>(())
    /// ```
    pub fn distill<A: AsRef<[f64]>, U>(
        &mut self,
        targets: &TrainingTargets<A, U>,
    ) -> Result<(), Error> {
        self.fit_policies(std::iter::once(targets))
    }

    fn check_candidate<E>(&self, x: &[f64]) -> Result<(), Error<E>> {
        if x.len() != self.center.len() {
            return Err(Error::Width);
        }
        if !x.iter().all(|v| v.is_finite()) {
            return Err(Error::NonFinite);
        }
        Ok(())
    }

    fn fit_samples<'a, E>(
        &mut self,
        selected: impl Iterator<Item = (f64, &'a [f64])> + Clone,
        mass: f64,
    ) -> Result<(), Error<E>> {
        let (center, deviation) = moments(selected, self.center.len(), mass, self.config.floor);
        if center.iter().chain(&deviation).any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        self.center = center;
        self.deviation = deviation;
        Ok(())
    }

    /// Draw from the current distribution using an independent stream, for example to supply a root action. Does not advance the optimizer.
    ///
    /// # Errors
    ///
    /// Requires the width of the optimizer to be `N` and each draw to be finite.
    pub fn sample<const N: usize>(&self, rng: &mut Rng) -> Result<[f64; N], Error> {
        let mut vector: [f64; N] = self
            .center
            .as_slice()
            .try_into()
            .map_err(|_| Error::Width)?;
        self.perturb(&mut vector, rng)?;
        Ok(vector)
    }

    fn perturb<E>(&self, vector: &mut [f64], rng: &mut Rng) -> Result<(), Error<E>> {
        for (x, scale) in vector.chunks_mut(2).zip(self.deviation.chunks(2)) {
            for ((v, d), z) in x.iter_mut().zip(scale).zip(rng.normal_pair()) {
                *v += d * z;
                if !v.is_finite() {
                    return Err(Error::NonFinite);
                }
            }
        }
        Ok(())
    }

    fn draw_population<E>(&self) -> Result<Draw, Error<E>> {
        let mut rng = self.rng.clone();
        let seed = rng.next_u64();
        let mut population = Vec::with_capacity(self.config.population);
        for _ in 0..self.config.population {
            let mut vector = self.center.clone();
            self.perturb(&mut vector, &mut rng)?;
            population.push(vector);
        }
        Ok(Draw {
            rng,
            seed,
            population,
        })
    }

    /// Score candidates sequentially on a common reset seed. For example, return the mean reward from [`super::evaluate`].
    ///
    /// # Errors
    ///
    /// On a scoring or numerical error, a retry sees the same candidates and evaluation seed.
    pub fn step<E>(
        &mut self,
        score: impl FnMut(&[f64], u64) -> Result<f64, E>,
    ) -> Result<Generation, Error<E>> {
        self.step_with_rule(Rule::Elite(self.config.elite), score)
    }

    /// As [`Self::step`] with an explicit root rule for this generation. Use [`Rule::Boltzmann`] for a smooth fit or [`Rule::Argmax`] for just the first maximum.
    ///
    /// # Errors
    ///
    /// As [`Self::step_batch_with_rule`]. An invalid rule is rejected before scoring.
    pub fn step_with_rule<E>(
        &mut self,
        rule: impl Into<root::BranchRule>,
        mut score: impl FnMut(&[f64], u64) -> Result<f64, E>,
    ) -> Result<Generation, Error<E>> {
        self.step_batch_with_rule(rule, |vectors, seed| {
            vectors.iter().map(|x| score(x, seed)).collect()
        })
    }

    /// Score a whole population in one call. Execution can be parallel as long as scores stay in candidate order. When every score is equal, keep both moments and advance to a fresh draw. Fitting the entire sample repeatedly would shrink the variance even on a constant objective.
    ///
    /// # Errors
    ///
    /// A failure, wrong score count, or non-finite value leaves the distribution and random stream unchanged.
    pub fn step_batch<E>(
        &mut self,
        score: impl FnOnce(&[Vec<f64>], u64) -> Result<Vec<f64>, E>,
    ) -> Result<Generation, Error<E>> {
        self.step_batch_with_rule(Rule::Elite(self.config.elite), score)
    }

    /// [`root::PriorUpdate`] uses one unit of prior mass for each draw.
    /// This keeps the empirical proposal as the reference without weighting
    /// by its density twice. A KL cap constrains the weights before fitting
    /// the Gaussian. It gives no bound on the resulting Gaussian or return.
    /// The reported scores are the original evaluator returns.
    ///
    /// Treat the sampled population as one visited branch per candidate. The rule replaces `config.elite` for one generation. With [`Rule::Visits`] the fit is uniform. Equal scores leave the distribution unchanged under every rule. To fit an explicit search distribution use [`Self::distill`].
    ///
    /// ```
    /// use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
    /// use arbolearn::root::Rule;
    /// let config = CemConfig { population: 16, elite: 4, floor: 0.01 };
    /// let mut search = CrossEntropy::new([0.], 1., config, 42)?;
    /// let report = search.step_batch_with_rule(Rule::Boltzmann(0.5), |xs, _| {
    ///     Ok::<_, std::convert::Infallible>(xs.iter().map(|x| -(x[0] - 2.).powi(2)).collect())
    /// })?;
    /// assert!(report.cutoff <= report.best);
    /// # Ok::<(), arbolearn::rl::evolution::Error>(())
    /// ```
    ///
    /// # Errors
    ///
    /// Rejects an invalid rule before generating candidates. Scoring and numerical errors leave the stream and fitted distribution unchanged.
    pub fn step_batch_with_rule<E>(
        &mut self,
        rule: impl Into<root::BranchRule>,
        score: impl FnOnce(&[Vec<f64>], u64) -> Result<Vec<f64>, E>,
    ) -> Result<Generation, Error<E>> {
        let rule = rule.into();
        rule.validate_for::<f64>(self.config.population)
            .map_err(|_| Error::InvalidPolicy)?;
        let Draw {
            rng,
            seed,
            population,
        } = self.draw_population()?;
        let scores = score(&population, seed).map_err(Error::Evaluation)?;
        let mut ranked = Vec::new();
        let mass = rule
            .fit_weights(&scores, &population, |q, p, a| ranked.push((q, p, a)))
            .map_err(|err| match err {
                root::Error::Dimensions => Error::ScoreCount,
                root::Error::NonFinite => Error::NonFinite,
                _ => Error::InvalidPolicy,
            })?;
        // Read the first maximum in sample order, including ties between signed zeros.
        let (slot, best) = root::first_max(ranked.iter().map(|r| r.0)).ok_or(Error::ScoreCount)?;
        let winner = ranked.get(slot).ok_or(Error::ScoreCount)?.2.clone();
        if matches!(rule, root::BranchRule::Weighted(Rule::Elite(_))) {
            // Keep the original reduction order for checkpoint replay.
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
        }
        let cutoff = ranked.iter().map(|r| r.0).fold(best, f64::min);
        if scores.iter().any(|&q| q != best) {
            self.fit_samples(ranked.iter().map(|&(_, p, x)| (p, x.as_slice())), mass)?;
        }
        self.rng = rng;
        Ok(Generation {
            winner,
            best,
            cutoff,
            seed,
        })
    }
}

// The optimizer's floor belongs to the proposal, not the observed policy.
fn moments<'a>(
    selected: impl Iterator<Item = (f64, &'a [f64])> + Clone,
    width: usize,
    n: f64,
    floor: f64,
) -> (Vec<f64>, Vec<f64>) {
    let (center, mut deviation) = root::diagonal(selected, width, n);
    for d in &mut deviation {
        *d = d.max(floor);
    }
    (center, deviation)
}
