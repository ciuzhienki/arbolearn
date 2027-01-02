//! Left-pad the real history and right-pad the planned steps. Padding has no loss or effect on the encoded state.

use super::{
    Device, Error, Model, Sample, Sequence, SequenceLabels, Shape, Target, Turn, Units, Utility,
};
use crate::_loss::{cross_entropy, mean, squared_error};
use crate::_network::{check_features, dense::linear, matrix};
use crate::planning::append_policy;
use arbolearn::rl::{control, returns};
use burn::tensor::{Bool, Tensor, TensorData, activation::log_sigmoid};

pub(super) enum Targets<U, I, L> {
    Stored(fn(&I) -> &Target<U>),
    Fresh(L),
}

pub(super) struct Supervision<'a, U, I> {
    pub(super) weights: Option<&'a [f64]>,
    pub(super) targets: Targets<U, I, &'a SequenceLabels<Target<U>>>,
}

pub(super) struct Batch<U> {
    shape: Shape<U>,
    history: Vec<Tensor<2>>,
    steps: Vec<Step>,
}

struct Step {
    data: Tensor<2>,
    illegal: Tensor<2, Bool>,
}

fn check<F, U: Utility, I>(
    shape: Shape<U>,
    sample: &Sample<F, U, I>,
    turn: Turn<&[f32]>,
) -> Result<(), Error> {
    check_features(turn.features, shape.features())?;
    if turn.player >= U::PLAYERS {
        return Err(Error::Observation);
    }
    if sample.action >= shape.actions() {
        return Err(Error::ActionSlot);
    }
    if !sample.observation.actions.contains(&sample.action) {
        return Err(control::Error::IllegalAction.into());
    }
    if (0..U::PLAYERS).any(|p| !(sample.next.reward.of(p) as f32).is_finite()) {
        return Err(Error::Returns(returns::Error::NonFinite));
    }
    if !(0.0..=1.0).contains(&sample.next.discount) {
        return Err(Error::Returns(returns::Error::InvalidDiscount));
    }
    Ok(())
}

// A host row contains the observation, previous action, previous reward, and a validity gate. A missing prefix represents a zero state with no previous feedback.
fn frame<F, U: Utility, I>(
    out: &mut Vec<f32>,
    shape: Shape<U>,
    turn: Turn<&[f32]>,
    previous: Option<&Sample<F, U, I>>,
) {
    out.extend_from_slice(turn.features);
    let last = previous.map(|r| r.action);
    out.extend((0..shape.actions()).map(|a| f32::from(Some(a) == last)));
    out.extend((0..U::PLAYERS).map(|p| previous.map_or(0., |r| r.next.reward.of(p) as f32)));
    out.extend((0..shape.heads().actor.len()).map(|p| f32::from(p == usize::from(turn.player))));
    out.push(1.);
}

// One-hot action, policy, value and reward coordinates, continuation,
// sequence weight, then one-hot actor for multiplayer observations.
fn columns<U: Utility>(shape: Shape<U>) -> usize {
    2 * shape.actions() + 2 * usize::from(U::PLAYERS) + 2 + shape.heads().actor.len()
}

#[derive(Default)]
struct Labels {
    data: Vec<f32>,
    illegal: Vec<bool>,
}

impl Labels {
    fn push<F, U: Utility, I>(
        &mut self,
        sample: &Sample<F, U, I>,
        label: &Target<U>,
        shape: Shape<U>,
        actor: u8,
        step_weight: f32,
        units: Units,
    ) -> Result<(), Error> {
        let actions = shape.actions();
        self.data
            .extend((0..actions).map(|a| f32::from(a == sample.action)));
        let start = self.illegal.len();
        self.illegal.resize(start + actions, false);
        append_policy(
            &sample.observation.actions,
            &label.policy,
            self.illegal.get_mut(start..).ok_or(Error::Dimensions)?,
            &mut self.data,
        )?;
        for (target, unit, err) in [
            (label.value, units.value, Error::ValueTarget),
            (
                sample.next.reward,
                units.reward,
                Error::Returns(returns::Error::NonFinite),
            ),
        ] {
            for p in 0..U::PLAYERS {
                let x = (target.of(p) / f64::from(unit)) as f32;
                if !x.is_finite() {
                    return Err(err);
                }
                self.data.push(x);
            }
        }
        self.data
            .extend([sample.next.continuation() as f32, step_weight]);
        self.data
            .extend((0..shape.heads().actor.len()).map(|p| f32::from(p == usize::from(actor))));
        Ok(())
    }

    fn pad<U: Utility>(&mut self, shape: Shape<U>) {
        // The dummy softmax must still have a finite normalizer. Its loss weight is zero.
        self.data.resize(self.data.len() + columns(shape), 0.);
        self.illegal
            .resize(self.illegal.len() + shape.actions(), false);
    }

    fn tensors<U: Utility>(self, shape: Shape<U>, device: &Device) -> Step {
        let actions = shape.actions();
        let n = self.illegal.len() / actions;
        Step {
            data: matrix(self.data, columns(shape), device),
            illegal: Tensor::from_data(TensorData::new(self.illegal, [n, actions]), device),
        }
    }
}

impl<U: Utility> Batch<U> {
    pub(super) fn new<F, I>(
        shape: Shape<U>,
        units: Units,
        rows: &[&Sequence<'_, Sample<F, U, I>>],
        device: &Device,
        offset: usize,
        decode: fn(&F) -> Turn<&[f32]>,
        supervision: &Supervision<'_, U, I>,
    ) -> Result<Self, Error> {
        let past = rows
            .iter()
            .map(|s| s.history().len())
            .max()
            .ok_or(Error::EmptyBatch)?;
        let length = rows
            .iter()
            .map(|s| s.steps().len())
            .max()
            .ok_or(Error::EmptyBatch)?;
        let [(inputs, _), _, _] = shape.layers();
        let width = inputs - shape.hidden() + 1;
        let mut history = vec![Vec::new(); past + 1];
        let mut targets = (0..length).map(|_| Labels::default()).collect::<Vec<_>>();
        for (i, sequence) in rows.iter().enumerate() {
            let seen = sequence.history().len();
            let count = sequence.steps().len();
            let weight = match supervision.weights {
                Some(ws) => *ws.get(offset + i).ok_or(Error::SampleWeight)? as f32,
                None => 1.,
            };
            let step_weight = weight / count as f32;
            if weight > 0. && step_weight == 0. {
                return Err(Error::SampleWeight);
            }
            let labels = match &supervision.targets {
                Targets::Fresh(labels) => {
                    Targets::Fresh(labels.get(offset + i, sequence).ok_or(Error::Dimensions)?)
                }
                Targets::Stored(label) => Targets::Stored(*label),
            };
            let mut previous: Option<&Sample<F, U, I>> = None;
            for input in history.iter_mut().take(past - seen) {
                input.resize(input.len() + width, 0.);
            }
            for (t, sample) in sequence.history().chain(sequence.steps()).enumerate() {
                let turn = decode(&sample.observation.state);
                check(shape, sample, turn)?;
                if let Some(prev) = previous {
                    let next = &prev.next.observation;
                    if decode(&next.state) != turn || next.actions != sample.observation.actions {
                        return Err(Error::Discontinuous {
                            lane: offset + i,
                            row: sequence.start() - seen + t - 1,
                        });
                    }
                }
                if t <= seen {
                    let input = history
                        .get_mut((past - seen) + t)
                        .ok_or(Error::Dimensions)?;
                    frame(input, shape, turn, previous);
                }
                if t >= seen {
                    let label = match labels {
                        Targets::Fresh(fresh) => fresh.get(t - seen).ok_or(Error::Dimensions)?,
                        Targets::Stored(stored) => stored(&sample.info),
                    };
                    targets.get_mut(t - seen).ok_or(Error::Dimensions)?.push(
                        sample,
                        label,
                        shape,
                        turn.player,
                        step_weight,
                        units,
                    )?;
                }
                previous = Some(sample);
            }
            for target in targets.iter_mut().skip(count) {
                target.pad(shape);
            }
        }
        let device = &device.clone().autodiff();
        Ok(Self {
            shape,
            history: history
                .into_iter()
                .map(|x| matrix(x, width, device))
                .collect(),
            steps: targets
                .into_iter()
                .map(|step| step.tensors(shape, device))
                .collect(),
        })
    }

    fn encode(&self, model: &Model) -> Result<Tensor<2>, Error> {
        let first = self.history.first().ok_or(Error::EmptyBatch)?;
        let [n, width] = first.dims();
        let mut state = Tensor::zeros([n, self.shape.hidden()], &first.device());
        for frame in &self.history {
            let input = frame.clone().narrow(1, 0, width - 1);
            let valid = frame.clone().narrow(1, width - 1, 1);
            let next = linear(
                &model.encoder,
                Tensor::cat(vec![state.clone(), input], 1),
                false,
            );
            state = if self.shape.has_gate() {
                let h = self.shape.hidden();
                let candidate = next.clone().narrow(1, 0, h).tanh();
                let update = burn::tensor::activation::sigmoid(next.narrow(1, h, h) - 1.);
                state.clone() + update * (candidate - state)
            } else {
                next.tanh()
            } * valid;
        }
        Ok(state)
    }

    pub(super) fn loss(self, model: &Model) -> Result<Tensor<1>, Error> {
        let mut state = self.encode(model)?;
        let n = self.steps.len();
        let a = self.shape.actions();
        let mut total: Option<Tensor<2>> = None;
        for (t, step) in self.steps.into_iter().enumerate() {
            let slice = |i, width| step.data.clone().narrow(1, i, width);
            let action = slice(0, a);
            let policy = slice(a, a);
            let heads = self.shape.heads();
            let p = heads.value.len();
            let value = slice(2 * a, p);
            let reward = slice(2 * a + p, p);
            let end = 2 * (a + p);
            let continuation = slice(end, 1);
            let weight = slice(end + 1, 1);
            let head = linear(&model.prediction, state.clone(), false);
            let read =
                |range: std::ops::Range<usize>| head.clone().narrow(1, range.start, range.len());
            let policy_loss = cross_entropy(read(heads.policy), policy, Some(step.illegal.clone()));
            let value_loss = squared_error(read(heads.value), value);
            let rewards = read(heads.reward);
            let prediction = if p == 1 {
                (rewards * action.clone()).sum_dim(1)
            } else {
                let [batch, _] = rewards.dims();
                (rewards.reshape([batch, a, p]) * action.clone().reshape([batch, a, 1]))
                    .sum_dim(1)
                    .reshape([batch, p])
            };
            let reward_loss = squared_error(prediction, reward);
            let logit = (read(heads.continuation) * action.clone()).sum_dim(1);
            // Binary cross entropy also accepts fractional task continuations.
            let continuation_loss = logit.clone() * (continuation.neg() + 1.) - log_sigmoid(logit);
            let loss = if p == 1 {
                policy_loss + value_loss + reward_loss + continuation_loss
            } else {
                let actor = slice(end + 2, p);
                let actor_loss = cross_entropy(read(heads.actor), actor, None);
                let legal = read(heads.legal);
                let mask_loss =
                    (legal.clone() * step.illegal.float() - log_sigmoid(legal)).mean_dim(1);
                policy_loss
                    + value_loss.mean_dim(1)
                    + reward_loss.mean_dim(1)
                    + continuation_loss
                    + actor_loss
                    + mask_loss
            } * weight;
            total = Some(match total {
                None => loss,
                Some(sum) => sum + loss,
            });
            if t + 1 < n {
                state = linear(&model.dynamics, Tensor::cat(vec![state, action], 1), false).tanh();
            }
        }
        Ok(mean(total.ok_or(Error::EmptyBatch)?))
    }
}
