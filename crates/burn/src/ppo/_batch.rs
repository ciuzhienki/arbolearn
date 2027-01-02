//! Freeze trajectory targets once, then shuffle sample indices for each pass.

use super::{ActorCritic, Device, Draw, Error, Network, PpoConfig, Row};
use crate::_loss::{mean, mean_squared_error};
use crate::_network::{append, check_features, forward, matrix, read};
use arbolearn::rl::returns::{Advantage, ReturnPlan, VTrace, gae};
use arbolearn::rl::{End, Transition};
use burn::tensor::Tensor;
use std::sync::Arc;

pub(super) trait Distribution<O, I>: Sized {
    type Likelihood: Ratio;
    fn features(obs: &O) -> &[f32];
    fn same_view(a: &O, b: &O) -> bool {
        Self::features(a) == Self::features(b)
    }
    fn check(
        row: &Transition<O, Self, f64, I>,
        columns: usize,
        version: &Arc<()>,
    ) -> Result<(), Error>;
    fn value(info: &I) -> f64;
    fn ratio(
        rows: &[&Transition<O, Self, f64, I>],
        columns: usize,
        device: &Device,
    ) -> Result<Self::Likelihood, Error>;
}

impl<S: AsRef<[f32]>, const D: usize> Distribution<S, Draw<D>> for [f32; D] {
    type Likelihood = Normal;
    fn features(obs: &S) -> &[f32] {
        obs.as_ref()
    }
    fn check(row: &Row<S, D>, _: usize, version: &Arc<()>) -> Result<(), Error> {
        if !row
            .info
            .version
            .as_ref()
            .is_some_and(|v| Arc::ptr_eq(v, version))
        {
            return Err(Error::StaleRollout);
        }
        if row.action != row.info.latent.map(f32::tanh) {
            return Err(Error::ActionMismatch);
        }
        Ok(())
    }
    fn value(info: &Draw<D>) -> f64 {
        f64::from(info.estimate.value)
    }
    fn ratio(rows: &[&Row<S, D>], _: usize, device: &Device) -> Result<Self::Likelihood, Error> {
        let size = rows.len().checked_mul(D).ok_or(Error::Dimensions)?;
        let mut latent = Vec::with_capacity(size);
        let mut old = Vec::with_capacity(size);
        for row in rows {
            latent.extend_from_slice(&row.info.latent);
            old.extend_from_slice(&row.info.estimate.location);
        }
        Ok(Normal {
            latent: matrix(latent, D, device),
            old: matrix(old, D, device),
        })
    }
}

struct Point<'a, O, A, I> {
    row: &'a Transition<O, A, f64, I>,
    label: Advantage,
}

pub(super) struct Dataset<'a, O, A, I>(Vec<Point<'a, O, A, I>>);

fn normalize<O, A, I>(points: &mut [Point<'_, O, A, I>]) {
    let n = points.len() as f64;
    let mean = points.iter().map(|p| p.label.advantage).sum::<f64>() / n;
    let spread = (points
        .iter()
        .map(|p| (p.label.advantage - mean).powi(2))
        .sum::<f64>()
        / n)
        .sqrt();
    if spread > 1e-8 {
        for point in points {
            point.label.advantage = (point.label.advantage - mean) / spread;
        }
    }
}

impl<'a, O, A: Distribution<O, I>, I> Dataset<'a, O, A, I> {
    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn prepare<M: Network>(
        lanes: &'a [Vec<Transition<O, A, f64, I>>],
        agent: &ActorCritic<M, A>,
        plan: Option<&ReturnPlan>,
    ) -> Result<Self, Error> {
        let mut cuts = Vec::new();
        let mut indices = Vec::new();
        let mut n = 0;
        let config = agent.config;
        for (lane_index, lane) in lanes.iter().enumerate() {
            for (i, row) in lane.iter().enumerate() {
                A::check(row, agent.network.outputs() - 1, &agent.version)?;
                check_features(A::features(&row.observation), agent.network.inputs())?;
                let step = &row.next;
                if step.end == End::Continuing
                    && let Some(next) = lane.get(i + 1)
                    && !A::same_view(&step.observation, &next.observation)
                {
                    return Err(Error::Discontinuous {
                        lane: lane_index,
                        row: i,
                    });
                }
                if (step.end == End::Truncated || i + 1 == lane.len())
                    && config.gamma * step.continuation() > 0.0
                {
                    indices.push(n);
                    append(
                        A::features(&step.observation),
                        agent.network.inputs(),
                        &mut cuts,
                    )?;
                }
                n += 1;
            }
        }
        if n == 0 {
            return Err(Error::EmptyBatch);
        }
        // Read only the critic at cuts. It can bootstrap from a final state with no action list.
        let mut boot = vec![0.0; n];
        if !cuts.is_empty() {
            let input = matrix(cuts, agent.network.inputs(), &agent.device);
            let predictions = read(forward(&agent.network.valid(), input)?)?;
            for (i, estimate) in indices
                .into_iter()
                .zip(predictions.chunks_exact(agent.network.outputs()))
            {
                *boot.get_mut(i).ok_or(Error::Dimensions)? =
                    f64::from(*estimate.last().ok_or(Error::Output)?);
            }
        }
        let mut points = Vec::with_capacity(n);
        for lane in lanes {
            let offset = points.len();
            let cutoff = |i: usize, _: &O| boot.get(i + offset).copied().unwrap_or(f64::NAN);
            // Validation established a shared behavior snapshot. PPO computes its
            // changing policy ratio only in the loss, after freezing these labels.
            let labels = match plan {
                Some(plan) => plan.vtrace(
                    lane,
                    config.gamma,
                    |row| VTrace::on_policy(A::value(&row.info)),
                    cutoff,
                ),
                None => gae(lane, config.gamma, config.lambda, A::value, cutoff),
            }
            .map_err(Error::Returns)?;
            for (row, label) in lane.iter().zip(labels) {
                if !(label.target as f32).is_finite() || !(label.advantage as f32).is_finite() {
                    return Err(Error::ValueTarget);
                }
                points.push(Point { row, label });
            }
        }
        if config.normalize {
            normalize(&mut points);
        }
        Ok(Self(points))
    }

    pub fn batch(
        &self,
        inputs: usize,
        outputs: usize,
        indices: &[usize],
        device: &Device,
    ) -> Result<Batch<A::Likelihood>, Error> {
        let n = indices.len();
        let mut states = Vec::with_capacity(n.checked_mul(inputs).ok_or(Error::Dimensions)?);
        let mut rows = Vec::with_capacity(n);
        let mut advantages = Vec::with_capacity(n);
        let mut targets = Vec::with_capacity(n);
        for &index in indices {
            let Point { row, label } = self.0.get(index).ok_or(Error::Dimensions)?;
            states.extend_from_slice(A::features(&row.observation));
            rows.push(*row);
            advantages.push(label.advantage as f32);
            targets.push(label.target as f32);
        }
        Ok(Batch {
            states: matrix(states, inputs, device),
            ratio: A::ratio(&rows, outputs - 1, device)?,
            advantages: matrix(advantages, 1, device),
            targets: matrix(targets, 1, device),
        })
    }
}

pub(super) trait Ratio: Send {
    fn evaluate(self, scores: Tensor<2>, config: PpoConfig) -> Tensor<2>;
}

pub(super) struct Normal {
    latent: Tensor<2>,
    old: Tensor<2>,
}

impl Ratio for Normal {
    fn evaluate(self, scores: Tensor<2>, config: PpoConfig) -> Tensor<2> {
        likelihood_ratio(self.latent, self.old, scores, config.deviation)
    }
}

pub(super) struct Batch<R> {
    states: Tensor<2>,
    ratio: R,
    advantages: Tensor<2>,
    targets: Tensor<2>,
}

impl<R: Ratio> Batch<R> {
    pub fn loss(self, model: &impl Network, config: PpoConfig) -> Result<Tensor<1>, Error> {
        let (scores, values) = crate::_network::heads::actor_critic(model, self.states)?;
        let ratio = self.ratio.evaluate(scores, config);
        let objective = clipped(ratio, self.advantages, config.clip);
        let critic = mean_squared_error(values, self.targets);
        Ok(critic * config.value_weight - mean(objective))
    }
}

// The fixed scale and the change of variables through tanh are identical in both densities. Sum log ratios across the original coordinates before applying `exp`.
fn likelihood_ratio(latent: Tensor<2>, old: Tensor<2>, new: Tensor<2>, scale: f32) -> Tensor<2> {
    let old_z = (latent.clone() - old) / scale;
    let new_z = (latent - new) / scale;
    ((old_z.square() - new_z.square()).sum_dim(1) * 0.5).exp()
}

fn clipped(ratio: Tensor<2>, advantage: Tensor<2>, clip: f32) -> Tensor<2> {
    let bounded = ratio.clone().clamp(1.0 - clip, 1.0 + clip) * advantage.clone();
    (ratio * advantage).min_pair(bounded)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{_network::read, default_device};

    #[test]
    fn clipping_is_one_sided_and_reverses_for_negative_advantages() {
        let d = default_device();
        let ratio = matrix(vec![1.5, 0.5, 1.5, 0.5, 1.1], 1, &d);
        let advantages = matrix(vec![2.0, 2.0, -2.0, -2.0, -2.0], 1, &d);
        let result = read(clipped(ratio, advantages, 0.2)).unwrap();
        for (value, want) in result.into_iter().zip([2.4, 1.0, -3.0, -1.6, -2.2]) {
            assert!((value - want).abs() < 1e-5, "{value} vs {want}");
        }
    }

    #[test]
    fn ratios_include_all_dimensions_even_for_a_saturated_action() {
        let d = default_device();
        let samples = matrix(vec![30.0, 0.0, -30.0, 1.0], 2, &d);
        let old = matrix(vec![30.0, 0.5, -30.0, 0.0], 2, &d);
        let new = matrix(vec![30.5, 1.0, -29.5, 1.0], 2, &d);
        let actual = read(likelihood_ratio(samples, old, new, 0.5)).unwrap();
        for (value, want) in actual.iter().zip([(-2.0f32).exp(), 1.5f32.exp()]) {
            assert!((value - want).abs() < 1e-5, "{value} vs {want}");
        }
    }
}
