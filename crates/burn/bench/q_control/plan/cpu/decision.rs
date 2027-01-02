//! Opt-in experiments on matched actions. The optimizer sees sampled
//! backups only. The caller controls *when* the frozen target changes.

use super::{Error, MlpSchedule, MlpWeights, Replay, Rule, Shape, State, Work};
use crate::_loss::unit_huber;
use std::collections::HashMap;

/// All derivatives treat the bootstrapped labels as constants.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum DecisionLoss {
    Huber,
    /// Keep a quarter of the original loss to identify the state offset.
    Centered,
    /// Center pair differences before clipping. A single large residual
    /// does not shift the labels of every other pair.
    Pairwise,
    /// Add a one-sided Huber penalty for violated pairwise margins.
    Ranking,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Losses {
    /// Common, unmodified mean TD loss before the update.
    pub huber: f32,
    /// Mean loss whose derivative actually drives Adam.
    pub objective: f32,
}

// Group rows with identical observed features, in first-seen order. Sorting
// by physical action also makes the reduction order independent of the shuffle.
// Repeated draws of one slot are ambiguous for a pairwise target.
struct Groups(Vec<Vec<usize>>);

impl Groups {
    fn new(batch: &Replay, inputs: usize) -> Result<Self, Error> {
        let mut lookup = HashMap::new();
        let mut rows: Vec<Vec<usize>> = Vec::new();
        for (i, features) in batch.actions.current.chunks_exact(inputs).enumerate() {
            let key = features.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
            let index = *lookup.entry(key).or_insert_with(|| {
                rows.push(Vec::new());
                rows.len() - 1
            });
            rows[index].push(i);
        }
        let taken = &batch.actions.taken;
        for menu in &mut rows {
            menu.sort_unstable_by_key(|&i| taken[i]);
            if menu.windows(2).any(|pair| taken[pair[0]] == taken[pair[1]]) {
                return Err(Error::DuplicateSlot);
            }
        }
        Ok(Self(rows))
    }

    fn differentiate(
        &self,
        loss: DecisionLoss,
        q: &[f32],
        y: &[f32],
        slopes: &mut [f32],
    ) -> Result<Losses, Error> {
        let mut huber = 0.;
        for (i, (&v, &target)) in q.iter().zip(y).enumerate() {
            let (value, slope) = unit_huber(v - target);
            huber += value;
            slopes[i] = slope;
        }
        let mut objective = huber;
        match loss {
            DecisionLoss::Huber => (),
            DecisionLoss::Centered => {
                objective *= 0.25;
                for menu in &self.0 {
                    let n = menu.len() as f32;
                    let offset = menu.iter().map(|&i| q[i] - y[i]).sum::<f32>() / n;
                    let mut total = 0.;
                    for &i in menu {
                        let (value, slope) = unit_huber(q[i] - y[i] - offset);
                        objective += 0.75 * value;
                        slopes[i] = 0.25 * slopes[i] + 0.75 * slope;
                        total += slope;
                    }
                    // The centered residuals depend on the predicted mean.
                    for &i in menu {
                        slopes[i] -= 0.75 * total / n;
                    }
                }
            }
            DecisionLoss::Pairwise => {
                objective *= 0.25;
                for v in slopes.iter_mut() {
                    *v *= 0.25;
                }
                for menu in &self.0 {
                    let weight = 0.75 / menu.len() as f32;
                    for (k, &i) in menu.iter().enumerate() {
                        for &j in &menu[k + 1..] {
                            let (value, slope) = unit_huber((q[i] - y[i]) - (q[j] - y[j]));
                            objective += weight * value;
                            slopes[i] += weight * slope;
                            slopes[j] -= weight * slope;
                        }
                    }
                }
            }
            DecisionLoss::Ranking => {
                for menu in self.0.iter().filter(|m| m.len() > 1) {
                    // Half the pair mean per state, weighted by its row count.
                    let weight = 1. / (menu.len() - 1) as f32;
                    for (k, &i) in menu.iter().enumerate() {
                        for &j in &menu[k + 1..] {
                            let gap = y[i] - y[j];
                            if gap == 0. {
                                continue;
                            }
                            let sign = gap.signum();
                            let violation = gap.abs().min(1.) - sign * (q[i] - q[j]);
                            if violation > 0. {
                                let (value, slope) = unit_huber(violation);
                                objective += weight * value;
                                slopes[i] -= sign * weight * slope;
                                slopes[j] += sign * weight * slope;
                            }
                        }
                    }
                }
            }
        }
        if !huber.is_finite() || !objective.is_finite() {
            return Err(Error::NonFiniteLoss);
        }
        let scale = 1. / q.len() as f32;
        for d in slopes {
            *d *= scale;
        }
        Ok(Losses {
            huber: huber * scale,
            objective: objective * scale,
        })
    }
}

/// Reuse the same immutable replay and state partitions across independent fits.
pub struct DecisionPlan<'a> {
    replay: &'a MlpSchedule,
    batches: Vec<Groups>,
    rows: usize,
}

impl MlpSchedule {
    /// Each batch may contain at most one sample of each observed (state, slot).
    pub fn decisions(&self) -> Result<DecisionPlan<'_>, Error> {
        let rows = self
            .batches
            .iter()
            .map(|b| b.base.len())
            .max()
            .ok_or(Error::EmptyBatch)?;
        let batches = self
            .batches
            .iter()
            .map(|b| Groups::new(b, self.inputs))
            .collect::<Result<_, _>>()?;
        Ok(DecisionPlan {
            replay: self,
            batches,
            rows,
        })
    }
}

impl DecisionPlan<'_> {
    pub fn start(&self, initial: &MlpWeights, loss: DecisionLoss) -> Result<CpuRun<'_>, Error> {
        self.replay.validate(initial)?;
        let shape = Shape {
            input: initial.inputs,
            width: initial.hidden,
            output: initial.outputs,
        };
        let target = shape.pack(initial);
        CpuCheckpoint {
            plan: self,
            shape,
            online: State::new(target.clone()),
            target,
            position: 0,
            loss,
        }
        .resume()
    }
}

/// In-process fork bound to its original replay. Carries both moments, Adam
/// clock, frozen target, online weights and next position. No scratch is saved.
#[derive(Clone)]
pub struct CpuCheckpoint<'a> {
    plan: &'a DecisionPlan<'a>,
    shape: Shape,
    online: State,
    target: Vec<f32>,
    position: usize,
    loss: DecisionLoss,
}

impl<'a> CpuCheckpoint<'a> {
    pub fn resume(self) -> Result<CpuRun<'a>, Error> {
        let rows = self.plan.rows;
        Ok(CpuRun {
            next: self.online.clone(),
            grad: vec![0.; self.target.len()],
            predictions: vec![0.; rows],
            slopes: vec![0.; rows],
            work: Work::new(self.shape, rows)?,
            state: self,
        })
    }
}

pub struct CpuRun<'a> {
    state: CpuCheckpoint<'a>,
    work: Work,
    next: State,
    grad: Vec<f32>,
    predictions: Vec<f32>,
    slopes: Vec<f32>,
}

impl<'a> CpuRun<'a> {
    pub fn checkpoint(&self) -> CpuCheckpoint<'a> {
        self.state.clone()
    }

    pub fn completed(&self) -> usize {
        self.state.position
    }

    /// Copy only after a successful update. No automatic copies in this runner.
    pub fn sync(&mut self) {
        self.state
            .target
            .copy_from_slice(&self.state.online.weights);
    }

    pub fn models(&self) -> Result<(MlpWeights, MlpWeights), Error> {
        let s = &self.state;
        Ok((
            s.shape.export(&s.online.weights)?,
            s.shape.export(&s.target)?,
        ))
    }

    /// Dense outputs, caller applies the legal mask and tie order.
    pub fn predict(&mut self, features: &[f32]) -> Result<Vec<f32>, Error> {
        let shape = self.state.shape;
        let rows = features.len() / shape.input;
        if rows == 0
            || rows > self.state.plan.rows
            || !features.len().is_multiple_of(shape.input)
            || !features.iter().all(|x| x.is_finite())
        {
            return Err(Error::Observation);
        }
        let weights = &self.state.online.weights;
        let h = &mut self.work.activations[..rows * shape.width];
        shape.hidden(weights, features, h);
        let count = rows.checked_mul(shape.output).ok_or(Error::Dimensions)?;
        let mut values = Vec::new();
        values
            .try_reserve_exact(count)
            .map_err(|_| Error::Dimensions)?;
        for row in h.chunks_exact(shape.width) {
            for a in 0..shape.output {
                let value = shape.value(weights, row, a);
                if !value.is_finite() {
                    return Err(Error::NonFiniteLoss);
                }
                values.push(value);
            }
        }
        Ok(values)
    }

    /// An error leaves the optimizer, both models and replay position untouched.
    pub fn advance(&mut self) -> Result<Option<Losses>, Error> {
        let s = &mut self.state;
        let schedule = s.plan.replay;
        let Some(batch) = schedule.batches.get(s.position) else {
            return Ok(None);
        };
        let cfg = schedule.config;
        let work = &mut self.work;
        let weights = &s.online.weights;
        work.targets.clone_from(&batch.base);
        if let Some(links) = &batch.successors {
            let selection = (cfg.rule == Rule::Double).then_some(weights.as_slice());
            work.backup(&links.roots, selection, &s.target)?;
        }
        let n = batch.base.len();
        s.shape
            .hidden(weights, &batch.actions.current, &mut work.activations);
        for ((value, row), &slot) in self
            .predictions
            .iter_mut()
            .zip(work.activations.chunks_exact(s.shape.width))
            .zip(&batch.actions.taken)
        {
            *value = s.shape.value(weights, row, slot as usize);
        }
        let slopes = &mut self.slopes[..n];
        let losses = s.plan.batches[s.position].differentiate(
            s.loss,
            &self.predictions[..n],
            &work.targets,
            slopes,
        )?;
        work.backward(batch, weights, &mut self.grad, |i, _, _, _| slopes[i]);
        self.next.copy_from(&s.online);
        let step = self.next.advance(&self.grad, cfg.learning_rate)?;
        std::mem::swap(&mut s.online, &mut self.next);
        s.position = step;
        Ok(Some(losses))
    }
}

#[cfg(test)]
#[path = "decision_tests.rs"]
mod tests;
