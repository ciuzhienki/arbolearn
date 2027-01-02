//! Fit a transition model, a critic, and a verifier on disjoint streams.

use super::{Result, winner};
use arbolearn::{
    rl::mdp::{Branch, Mdp},
    rng::Rng,
    root::{PriorExample, PriorUpdate, improved_policy},
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{cell::OnceCell, ops::Range};

#[cfg(test)]
#[path = "../../crates/bench/compare/budget/acquisition/queries.rs"]
mod queries;

pub(super) const GAMMA: f64 = 0.9;
pub(super) const SAMPLES: u32 = 16;

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub(super) enum Task {
    Lake,
    Cliff,
    Contracts,
}

pub(super) struct Trial {
    pub root: usize,
    pub task: Mdp,
    pub fitted: Mdp,
    pub optimal: Vec<f64>,
    pub critic: Vec<f64>,
    exact: OnceCell<Vec<f64>>,
    pub truth: Vec<f64>,
    pub verifier: Vec<f64>,
    pub forecast: Vec<f64>,
    logits: Vec<Vec<f64>>,
}

// Choose one irreversible contract. A single fitted mean is reused indefinitely on that branch, so another visit adds no reward evidence.
fn contracts(rates: &[f64]) -> Result<Mdp> {
    let width = rates.len();
    let mut states = vec![(1..=width).map(|s| vec![Branch::new(1., s, 0.)]).collect()];
    for (s, &p) in rates.iter().enumerate() {
        let mut actions = vec![vec![Branch::new(1., s + 1, p)]];
        actions.resize_with(width, Vec::new);
        states.push(actions);
    }
    Ok(Mdp::new(0, states)?)
}

// Keep one count per original outcome slot until fitting. Mdp::new removes zero counts, so its rows can no longer be zipped across samples.
pub(super) struct Counts {
    pub slots: Vec<u32>,
    pub per_row: u32,
    pub draws: usize,
}

pub(super) struct Scenario {
    pub task: Mdp,
    pub root: usize,
    rates: Option<Vec<f64>>,
    rng: Rng,
}

struct Fits {
    fitted: Mdp,
    critic: Vec<f64>,
    held: Mdp,
    verifier: Vec<f64>,
}

impl Scenario {
    // Keep stream order identical in calibration and the attribution panels.
    fn fits(&mut self) -> Result<Fits> {
        let fitted = self.fit()?;
        let critic = solve(&self.fit()?)?;
        let held = self.fit()?;
        let verifier = scores(&held, &solve(&held)?, self.root)?;
        Ok(Fits {
            fitted,
            critic,
            held,
            verifier,
        })
    }

    pub fn observe(&mut self) -> Result<Counts> {
        let mut rng = Rng::new(self.rng.next_u64());
        let mut slots = Vec::new();
        let mut draws = 0;
        if let Some(rates) = &self.rates {
            for &p in rates {
                slots.push((0..SAMPLES).map(|_| u32::from(rng.open01() < p)).sum());
                draws += SAMPLES as usize;
            }
        } else {
            for s in 0..self.task.states() {
                for &a in self.task.legal(s).ok_or("missing state")? {
                    let edges = self.task.outcomes(s, a).ok_or("missing action")?;
                    let offset = slots.len();
                    slots.resize(offset + edges.len(), 0);
                    for _ in 0..SAMPLES {
                        let i = rng
                            .weighted_index(edges.iter().map(|e| e.probability))
                            .ok_or("missing outcome")?;
                        *slots.get_mut(offset + i).ok_or("invalid outcome")? += 1;
                    }
                    draws += SAMPLES as usize;
                }
            }
        }
        Ok(Counts {
            slots,
            per_row: SAMPLES,
            draws,
        })
    }

    // Only empirical frequencies enter a fitted model. Each positive count identifies an observed outcome, including its reward and discount.
    pub fn model(&self, sample: &Counts) -> Result<Mdp> {
        self.model_with_frequencies(
            sample
                .slots
                .iter()
                .map(|&n| f64::from(n) / f64::from(sample.per_row)),
        )
    }

    fn model_with_frequencies(&self, mut mass: impl Iterator<Item = f64>) -> Result<Mdp> {
        if self.rates.is_some() {
            return contracts(&mass.collect::<Vec<_>>());
        }
        let task = &self.task;
        let mut states = Vec::new();
        for s in 0..task.states() {
            let mut actions = Vec::new();
            for a in 0..task.actions() {
                let mut dist = Vec::new();
                if let Some(edges) = task.outcomes(s, a) {
                    for &edge in edges {
                        let probability = mass.next().ok_or("missing count")?;
                        if probability == 0. {
                            continue;
                        }
                        dist.push(Branch {
                            probability,
                            ..edge
                        });
                    }
                }
                actions.push(dist);
            }
            states.push(actions);
        }
        if mass.next().is_some() {
            return Err("extra count".into());
        }
        Ok(Mdp::new(task.start(), states)?)
    }

    fn fit(&mut self) -> Result<Mdp> {
        let sample = self.observe()?;
        self.model(&sample)
    }
}

pub(super) fn solve(task: &Mdp) -> Result<Vec<f64>> {
    let solution = task.value_iteration(GAMMA, 1e-12, 1024)?;
    if solution.residual > 1e-12 {
        return Err("unresolved reference values".into());
    }
    Ok(solution.values)
}

// In these tasks each state's legal actions form a prefix of the slots.
fn scores(model: &Mdp, values: &[f64], root: usize) -> Result<Vec<f64>> {
    let actions = model.legal(root).ok_or("no state")?;
    if !actions.iter().copied().eq(0..actions.len()) {
        return Err("unexpected mask".into());
    }
    actions
        .iter()
        .map(|&a| Ok(model.action_value(root, a, GAMMA, values)?))
        .collect()
}

impl Task {
    pub fn scenario(self, seed: u64) -> Result<Scenario> {
        let mut rng = Rng::new(seed);
        let rates = (0..8).map(|_| rng.open01()).collect::<Vec<_>>();
        let task = match self {
            Task::Lake => FrozenLake::default().model()?,
            Task::Cliff => CliffWalking::slippery().model()?,
            Task::Contracts => contracts(&rates)?,
        };
        let roots = (0..task.states())
            .filter(|&s| task.legal(s).is_some_and(|a| a.len() > 1))
            .collect::<Vec<_>>();
        let root = *roots
            .get(rng.index(roots.len()).ok_or("no decisions")?)
            .ok_or("missing root")?;
        Ok(Scenario {
            task,
            root,
            rates: (self == Self::Contracts).then_some(rates),
            rng,
        })
    }

    pub fn trial_with_verifier(self, seed: u64) -> Result<(Trial, Mdp)> {
        let mut scenario = self.scenario(seed)?;
        let Fits {
            fitted,
            critic,
            held,
            verifier,
        } = scenario.fits()?;
        let Scenario { task, root, .. } = scenario;
        let optimal = solve(&task)?;
        let truth = scores(&task, &optimal, root)?;

        let mut logits = forecasts(&fitted, &critic)?;
        let forecast = logits.get(root).ok_or("missing root")?.clone();
        standardize(&mut logits);
        let trial = Trial {
            root,
            task,
            fitted,
            critic,
            optimal,
            exact: OnceCell::new(),
            truth,
            verifier,
            forecast,
            logits,
        };
        // Keep the independent transition law outside the data available to search.
        Ok((trial, held))
    }

    pub fn trial(self, seed: u64) -> Result<Trial> {
        self.trial_with_verifier(seed).map(|(trial, _)| trial)
    }

    // Replay the empirical rows discarded after training the critic. Each observe() consumes just one scenario seed. Skip the transition fit.
    #[cfg(test)]
    pub(super) fn critic_observations(self, seed: u64) -> Result<Mdp> {
        let mut scenario = self.scenario(seed)?;
        let _ = scenario.rng.next_u64();
        scenario.fit()
    }

    // Calibrate at the sampled root without solving the true dynamics or scoring the fitted model at every other state.
    pub(super) fn calibration(self, seed: u64) -> Result<(Vec<f64>, Vec<f64>)> {
        let mut scenario = self.scenario(seed)?;
        let fits = scenario.fits()?;
        let forecast = scores(&fits.fitted, &fits.critic, scenario.root)?;
        Ok((forecast, fits.verifier))
    }

    pub fn trust(self, seeds: Range<u64>) -> Result<f64> {
        let mut rows = Vec::new();
        for seed in seeds {
            let (mut raw, verifier) = self.calibration(seed)?;
            standardize(std::slice::from_mut(&mut raw));
            let max = winner(&verifier)?.1;
            let labels = verifier
                .iter()
                .map(|&q| f64::from(q == max))
                .collect::<Vec<_>>();
            rows.push((raw, vec![1.; labels.len()], labels));
        }
        let data = rows
            .iter()
            .map(|(scores, prior, target)| PriorExample {
                scores,
                prior,
                target,
            })
            .collect::<Vec<_>>();
        Ok(PriorUpdate::fit_temperature(&data, f64::MAX)?.inverse_temperature)
    }
}

impl Trial {
    // Only attribution needs the fitted model's optimal values. Solve once per fit, on the first request.
    pub fn fitted_values(&self) -> Result<&[f64]> {
        if let Some(values) = self.exact.get() {
            return Ok(values);
        }
        let values = solve(&self.fitted)?;
        Ok(self.exact.get_or_init(|| values))
    }

    pub fn priors(&self, trust: f64) -> Vec<Vec<f64>> {
        priors(&self.logits, self.fitted.actions(), trust)
    }
}

pub(super) fn forecasts(fitted: &Mdp, critic: &[f64]) -> Result<Vec<Vec<f64>>> {
    (0..fitted.states())
        .map(|s| scores(fitted, critic, s))
        .collect()
}

// A source policy independent of return units. Fit its scale once per task outside both panels.
pub(super) fn standardize(logits: &mut [Vec<f64>]) {
    for row in logits {
        if !row.is_empty() {
            let mean = row.iter().sum::<f64>() / row.len() as f64;
            let var = row.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / row.len() as f64;
            for x in row {
                *x = if var > 0. {
                    (*x - mean) / var.sqrt()
                } else {
                    0.
                };
            }
        }
    }
}

pub(super) fn priors(logits: &[Vec<f64>], width: usize, trust: f64) -> Vec<Vec<f64>> {
    logits
        .iter()
        .map(|row| {
            let mut weights = Vec::new();
            improved_policy(&vec![1.; row.len()], row, trust, &mut weights);
            weights.resize(width, 0.);
            weights
        })
        .collect()
}

#[test]
fn calibration_matches_full_trial_roots() -> Result<()> {
    for task in super::TASKS {
        for seed in 510_000..510_004 {
            let (mut raw, verifier) = task.calibration(seed)?;
            let trial = task.trial(seed)?;
            assert!(
                raw.iter()
                    .map(|x| x.to_bits())
                    .eq(trial.forecast.iter().map(|x| x.to_bits()))
            );
            standardize(std::slice::from_mut(&mut raw));
            let full = trial.logits.get(trial.root).ok_or("missing root")?;
            for (a, b) in [(&raw, full), (&verifier, &trial.verifier)] {
                assert!(
                    a.iter()
                        .map(|x| x.to_bits())
                        .eq(b.iter().map(|x| x.to_bits()))
                );
            }
        }
    }
    Ok(())
}

#[test]
fn only_fitted_attribution_solves_the_search_model() -> Result<()> {
    use super::{READS, audit::Intervention};
    let first = *READS.first().ok_or("missing checkpoint")?;

    let trial = Task::Cliff.trial(540037)?;
    let mut fitted = trial.start(1., first, Intervention::default())?;
    fitted.advance(first)?;
    let mut oracle = trial.start(
        1.,
        first,
        Intervention {
            dynamics: true,
            ..Default::default()
        },
    )?;
    oracle.advance(first)?;
    oracle.explain()?;
    assert!(trial.exact.get().is_none());
    fitted.explain()?;
    let cached = trial.exact.get().ok_or("missing fitted values")?;
    assert_eq!(cached, &solve(&trial.fitted)?);
    assert!(std::ptr::eq(cached.as_slice(), trial.fitted_values()?));
    Ok(())
}
