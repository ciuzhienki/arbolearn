//! Forced-start forecasts from the fitted simulator. Learning labels and held-out targets come from separate models.

use super::{CAP, Fit, GAMMA, Mdp, Result, STEPS};
use arbolearn::{
    rl::returns::{Lambda, ReturnFit, ReturnPlan},
    rng::Rng,
    utility::Backup,
};
use std::num::NonZeroUsize;

const COPIES: usize = 4;
const GRID: [f64; 5] = [0., 0.25, 0.5, 0.75, 1.];
type Row = (Backup<f64>, f64);

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub(super) struct Costs {
    pub paths: usize,
    pub transitions: usize,
}

#[derive(Debug, PartialEq)]
pub(super) struct Calibration {
    pub plan: ReturnPlan,
    pub constant: f64,
    pub work: Costs,
}

pub(super) struct Behavior<'a> {
    fit: &'a Fit,
    policy: Vec<Vec<f64>>,
    tail: Mdp,
}

fn fixed(path: &[Row], weight: f64) -> Result<f64> {
    let lambda = Lambda::new(weight)?;
    let cut = path.last().ok_or("empty trajectory")?.1;
    Ok(path.iter().rev().fold(cut, |later, &(edge, value)| {
        lambda.edge(edge, value).apply(later)
    }))
}

impl<'a> Behavior<'a> {
    pub fn new(fit: &'a Fit, policy: Option<&[Option<usize>]>) -> Result<Self> {
        let model = &fit.fitted;
        let mut rows = vec![vec![0.; model.actions()]; model.states()];
        for (s, row) in rows.iter_mut().enumerate() {
            let legal = model.legal(s).ok_or("missing state")?;
            for &a in legal {
                row[a] = match policy {
                    Some(moves) => f64::from(moves[s] == Some(a)),
                    None => 1. / legal.len() as f64,
                };
            }
        }
        Ok(Self {
            fit,
            tail: model.policy_model(&rows)?,
            policy: rows,
        })
    }

    // Each path has its own stream. An earlier termination or a deterministic transition under a different policy cannot shift any subsequent start or replica.
    fn paths(
        &self,
        seed: u64,
        scoring: bool,
        mut use_path: impl FnMut(usize, usize, &[Row]) -> Result<()>,
    ) -> Result<Costs> {
        assert!(seed < 1 << 56);
        let mut stream = Rng::new(((1 + u64::from(scoring)) << 56) | seed);
        let mut work = Costs::default();
        let mut rows = Vec::with_capacity(CAP as usize);
        let base = &self.fit.fitted;
        for s in 0..base.states() {
            for &a in base.legal(s).ok_or("missing start")? {
                for _ in 0..COPIES {
                    let mut rng = stream.fork();
                    let mut next = base.sample(s, a, &mut rng)?;
                    rows.clear();
                    loop {
                        let edge = next.backup(GAMMA);
                        let state = next.observation.state;
                        rows.push((edge, self.fit.critic[state]));
                        if edge.discount == 0. || rows.len() == CAP as usize {
                            break;
                        }
                        next = self.tail.sample(state, 0, &mut rng)?;
                    }
                    work.paths += 1;
                    work.transitions += rows.len();
                    use_path(s, a, &rows)?;
                }
            }
        }
        Ok(work)
    }

    pub fn fit(
        &self,
        seed: u64,
        labels: &Mdp,
        privileged: Option<&Mdp>,
    ) -> Result<(Calibration, Option<ReturnPlan>)> {
        let mut mix = ReturnFit::<f64>::new(NonZeroUsize::new(CAP as usize).unwrap());
        let initial = mix.freeze();
        let mut oracle = mix.clone();
        let mut loss = [0.; GRID.len()];
        let tail = |model: &Mdp| model.evaluate_mixture(&self.policy, GAMMA, STEPS - 1);
        let values = tail(labels)?;
        let extra = privileged.map(tail).transpose()?;
        let work = self.paths(seed, false, |s, a, path| {
            let label = labels.action_value(s, a, GAMMA, &values)?;
            let forecast = initial.edges(path.iter().copied())?;
            if let Some((truth, v)) = privileged.zip(extra.as_ref()) {
                oracle.observe(forecast.clone(), truth.action_value(s, a, GAMMA, v)?)?;
            }
            mix.observe(forecast, label)?;
            for (sum, lambda) in loss.iter_mut().zip(GRID) {
                *sum += (fixed(path, lambda)? - label).powi(2);
            }
            Ok(())
        })?;
        assert_eq!(work.paths as u64, mix.count());
        let (_, constant) = loss
            .into_iter()
            .zip(GRID)
            .min_by(|x, y| x.0.total_cmp(&y.0))
            .ok_or("empty grid")?;
        Ok((
            Calibration {
                plan: mix.freeze(),
                constant,
                work,
            },
            privileged.map(|_| oracle.freeze()),
        ))
    }

    // Always force the original action, then evaluate under the scoring policy.
    pub fn score(
        &self,
        seed: u64,
        truth: &Mdp,
        u: &Calibration,
        s: &Calibration,
    ) -> Result<([f64; 5], Costs)> {
        let values = truth.evaluate_mixture(&self.policy, GAMMA, STEPS - 1)?;
        let mut mse = [0.; 5];
        let work = self.paths(seed, true, |state, action, path| {
            let label = truth.action_value(state, action, GAMMA, &values)?;
            let predictions = [
                u.plan.edges(path.iter().copied())?.target(),
                s.plan.edges(path.iter().copied())?.target(),
                fixed(path, u.constant)?,
                fixed(path, s.constant)?,
                fixed(path, 1.)?,
            ];
            for (sum, predicted) in mse.iter_mut().zip(predictions) {
                *sum += (predicted - label).powi(2);
            }
            Ok(())
        })?;
        Ok((mse.map(|x| x / work.paths as f64), work))
    }
}
