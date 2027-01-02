//! Validate a replay sample before running a forward pass.

use super::{
    _prior::{PreparedPrior, Priors},
    DecisionRule, DqnConfig, RootRule, Row, Rule,
};
use crate::_loss::mean;
use crate::_network::{append, forward, matrix};
use crate::{Device, Error, Network};
use arbolearn::rl::control::Error as DataError;
use arbolearn::root::BranchRule;
use burn::tensor::{Bool, Int, Tensor, TensorData};

fn count<T>(rows: usize, width: usize) -> Result<usize, Error> {
    let n = rows.checked_mul(width).ok_or(Error::Dimensions)?;
    std::alloc::Layout::array::<T>(n).map_err(|_| Error::Dimensions)?;
    Ok(n)
}

/// The supervised part of both a Bellman update and regression onto a complete return.
pub(super) struct Actions {
    pub(super) current: Tensor<2>,
    pub(super) taken: Tensor<2, Int>,
}

pub(super) struct Samples {
    pub current: Vec<f32>,
    pub taken: Vec<i32>,
}

impl Samples {
    fn new<S: AsRef<[f32]>, I>(
        rows: &[&Row<S, I>],
        inputs: usize,
        outputs: usize,
        mut visit: impl FnMut(&Row<S, I>) -> Result<(), Error>,
    ) -> Result<Self, Error> {
        let n = rows.len();
        if n == 0 {
            return Err(Error::EmptyBatch);
        }
        let size = count::<f32>(n, inputs)?;
        let mut current = Vec::with_capacity(size);
        let mut taken = Vec::with_capacity(n);
        for &row in rows {
            let obs = &row.observation;
            obs.check_actions()?;
            if !obs.actions.contains(&row.action) {
                return Err(DataError::IllegalAction.into());
            }
            if obs.actions.iter().any(|a| *a >= outputs) {
                return Err(Error::ActionSlot);
            }
            append(obs.state.as_ref(), inputs, &mut current)?;
            taken.push(row.action as i32);
            visit(row)?;
        }
        Ok(Self { current, taken })
    }

    fn upload(self, inputs: usize, device: &Device) -> Actions {
        let train = &device.clone().autodiff();
        let n = self.taken.len();
        Actions {
            current: matrix(self.current, inputs, train),
            taken: Tensor::from_data(TensorData::new(self.taken, [n, 1]), train),
        }
    }
}

impl Actions {
    pub fn loss(
        &self,
        online: &impl Network,
        targets: Tensor<2>,
        weighted: Option<super::_weighted::Shard<'_>>,
    ) -> Result<Tensor<1>, Error> {
        let scores = forward(online, self.current.clone())?;
        self.score_loss(scores, targets, weighted)
    }

    fn score_loss(
        &self,
        scores: Tensor<2>,
        targets: Tensor<2>,
        weighted: Option<super::_weighted::Shard<'_>>,
    ) -> Result<Tensor<1>, Error> {
        #[cfg(any(feature = "cpu-fast", feature = "cube-loss"))]
        if weighted.is_none()
            && let Some(cost) = crate::_loss::mean_huber(&scores, &self.taken, &targets)
        {
            return Ok(cost);
        }
        let q = scores.gather(1, self.taken.clone());
        let errors = targets.autodiff() - q;
        let weights = weighted.map(|s| s.observe(&errors)).transpose()?;
        let loss = crate::_loss::huber(errors);
        Ok(mean(match weights {
            Some(weights) => loss * weights,
            None => loss,
        }))
    }
}

// Equality is a property of two snapshots, never of a step number.
// Only the owner of the just-completed sync can supply the proof.
pub(super) enum Target<'a, M> {
    Independent(&'a M),
    Synchronized(&'a M),
}

pub(super) struct Batch {
    pub(super) actions: Actions,
    // A complete return and a reward on a closed edge have the same
    // backup. Neither requires a selector or a target forward pass.
    base: Tensor<2>,
    successors: Option<Successors>,
}

// Both learners read one compact root per live successor. Only the
// source of the selector differs. A closed edge needs no fake input,
// legal mask, top-k slots, prior, or network prediction.
struct Successors {
    next: Tensor<2>,
    support: Support,
    selector: Rule,
    root: Readout<PreparedPrior>,
    weights: Tensor<2>,
    // Gather the compact values back in replay order for mixed batches.
    restore: Option<Tensor<2, Int>>,
}

// An ordered support already identifies the disabled slots. Retaining a
// second dense boolean table wastes both bandwidth and device memory.
pub(super) enum Support {
    Mask(Tensor<2, Bool>),
    Order(Tensor<2, Int>),
}

impl Support {
    pub fn illegal(&self) -> Tensor<2, Bool> {
        match self {
            Self::Mask(mask) => mask.clone(),
            Self::Order(ranks) => ranks.clone().equal_scalar(i32::MAX),
        }
    }
}

enum Readout<P> {
    Weighted(RootRule),
    Prior(P),
}

// Burn tensors and compiled learners start from this same validation
// and packing pass. Only live rows have features, masks and legal ranks.
pub(super) struct Replay {
    pub actions: Samples,
    pub base: Vec<f32>,
    pub successors: Option<Live>,
}

/// Ordered sparse supports. Expand masks and ranks only at tensor upload.
pub(super) struct Roots {
    pub next: Vec<f32>,
    pub slots: Vec<i32>,
    pub offsets: Vec<usize>,
    pub discounts: Vec<f32>,
}

impl Roots {
    #[allow(
        clippy::indexing_slicing,
        reason = "offsets are consecutive ends in the same slot buffer"
    )]
    pub fn legal(&self) -> impl Iterator<Item = &[i32]> {
        self.offsets.windows(2).map(|w| &self.slots[w[0]..w[1]])
    }
}

pub(super) struct Live {
    pub roots: Roots,
    restore: Option<Vec<i32>>,
    selector: Rule,
    root: Readout<Priors>,
}

impl Replay {
    pub fn new<S: AsRef<[f32]>, I>(
        rows: &[&Row<S, I>],
        inputs: usize,
        outputs: usize,
        config: DqnConfig,
        rule: impl DecisionRule<arbolearn::rl::Discrete<S, usize>, usize>,
    ) -> Result<Self, Error> {
        let n = rows.len();
        if n == 0 {
            return Err(Error::EmptyBatch);
        }
        let continuation = |row: &Row<S, I>| row.next.backup(config.gamma).discount as f32;
        let live = rows.iter().filter(|row| continuation(row) != 0.).count();
        let size = count::<f32>(live, inputs)?;
        count::<i32>(live, outputs)?;
        let mut next = Vec::with_capacity(size);
        let mut rewards = Vec::with_capacity(n);
        let mut weights = Vec::with_capacity(n);
        let mut restore = (live > 0 && live < n).then(|| Vec::with_capacity(n));
        let mut offsets = Vec::with_capacity(live + 1);
        offsets.push(0);
        let mut slots = Vec::new();
        let mut min_actions = outputs;
        let mut root = match rule.branch_rule() {
            BranchRule::Weighted(r) => Readout::Weighted(r),
            BranchRule::Prior(update) => Readout::Prior(Priors::new(update, live, outputs)?),
        };
        let actions = Samples::new(rows, inputs, outputs, |row| {
            let step = &row.next;
            if !(0.0..=1.0).contains(&step.discount) {
                return Err(DataError::InvalidDiscount.into());
            }
            let reward = step.reward as f32;
            if !reward.is_finite() {
                return Err(DataError::NonFinite.into());
            }
            rewards.push(reward);
            let weight = continuation(row);
            weights.push(weight);
            if let Some(ids) = &mut restore {
                let i = if weight == 0. { 0 } else { offsets.len() - 1 };
                ids.push(i32::try_from(i).map_err(|_| Error::Dimensions)?);
            }
            if weight != 0. {
                let successor = &step.observation;
                append(successor.state.as_ref(), inputs, &mut next)?;
                successor.check_actions()?;
                min_actions = min_actions.min(successor.actions.len());
                for &a in &successor.actions {
                    if a >= outputs {
                        return Err(Error::ActionSlot);
                    }
                    slots.push(a as i32);
                }
                offsets.push(slots.len());
                if let Readout::Prior(p) = &mut root {
                    p.push(successor, &rule)?;
                }
            }
            Ok(())
        })?;
        if let Readout::Weighted(r) = &mut root {
            r.validate(min_actions).map_err(DataError::from)?;
            // Only the scalar target is requested. With one head every
            // maximizing branch pays the same value. Select the maximum
            // before packing the ranks so every backend can avoid summing
            // rounded tie weights. Double DQN can have unequal payoffs.
            if config.rule == Rule::Dqn && r.is_greedy() {
                *r = RootRule::Argmax;
            }
        }
        let successors = (live > 0).then_some(Live {
            roots: Roots {
                next,
                slots,
                offsets,
                discounts: weights,
            },
            root,
            selector: config.rule,
            restore,
        });
        Ok(Self {
            actions,
            base: rewards,
            successors,
        })
    }

    pub fn returns<S: AsRef<[f32]>, I>(
        rows: &[&Row<S, I>],
        targets: &[f64],
        inputs: usize,
        outputs: usize,
    ) -> Result<Self, Error> {
        let data = targets.iter().map(|&x| x as f32).collect::<Vec<_>>();
        if data.len() != rows.len() || data.iter().any(|x| !x.is_finite()) {
            return Err(Error::ValueTarget);
        }
        Ok(Self {
            actions: Samples::new(rows, inputs, outputs, |_| Ok(()))?,
            base: data,
            successors: None,
        })
    }

    #[allow(
        clippy::indexing_slicing,
        reason = "Replay checks root slots and dense size before upload"
    )]
    fn upload(self, inputs: usize, outputs: usize, device: &Device) -> Result<Batch, Error> {
        let n = self.base.len();
        let successors = self
            .successors
            .map(|live| {
                let m = live.roots.next.len() / inputs;
                // Double DQN needs legal tie order when payoffs differ.
                // The cooperative readout uses the same ordered table even
                // when selector and payoff are the same tensor.
                let shape = [m, outputs];
                #[cfg(feature = "cube-root")]
                let ordered = live.selector == Rule::Double || crate::_cube::eager_cuda(device);
                #[cfg(not(feature = "cube-root"))]
                let ordered = live.selector == Rule::Double;
                #[cfg(feature = "cpu-fast")]
                let ordered = ordered || *device == Device::flex();
                let support = if ordered && matches!(live.root, Readout::Weighted(RootRule::Argmax))
                {
                    let mut ranks = vec![i32::MAX; m * outputs];
                    for (i, slots) in live.roots.legal().enumerate() {
                        for (rank, &id) in slots.iter().enumerate() {
                            ranks[i * outputs + id as usize] = rank as i32;
                        }
                    }
                    Support::Order(Tensor::from_data(TensorData::new(ranks, shape), device))
                } else {
                    let mut illegal = vec![true; m * outputs];
                    for (i, slots) in live.roots.legal().enumerate() {
                        for &id in slots {
                            illegal[i * outputs + id as usize] = false;
                        }
                    }
                    Support::Mask(Tensor::from_data(TensorData::new(illegal, shape), device))
                };
                let root = match live.root {
                    Readout::Weighted(rule) => Readout::Weighted(rule),
                    Readout::Prior(p) => Readout::Prior(p.upload(device)?),
                };
                Ok::<_, Error>(Successors {
                    next: matrix(live.roots.next, inputs, device),
                    root,
                    selector: live.selector,
                    support,
                    weights: matrix(live.roots.discounts, 1, device),
                    restore: live
                        .restore
                        .map(|ids| Tensor::from_data(TensorData::new(ids, [n, 1]), device)),
                })
            })
            .transpose()?;
        Ok(Batch {
            actions: self.actions.upload(inputs, device),
            base: matrix(self.base, 1, device),
            successors,
        })
    }
}

#[cfg(all(feature = "profile-graph", feature = "cube-lt"))]
#[path = "../../bench/q_control/joint.rs"]
mod joint;

#[cfg(feature = "profile-rolling")]
#[path = "../../bench/q_control/rolling/batch.rs"]
mod recorded;
#[cfg(feature = "profile-rolling")]
pub(super) use recorded::Stack;

#[cfg(test)]
mod tests;

impl Batch {
    #[cfg(feature = "profile-graph")]
    pub(super) fn uses_host_projection(&self) -> bool {
        self.successors
            .as_ref()
            .is_some_and(|live| matches!(live.root, Readout::Prior(PreparedPrior::Host(_))))
    }

    pub fn new<S: AsRef<[f32]>, I>(
        rows: &[&Row<S, I>],
        inputs: usize,
        outputs: usize,
        config: DqnConfig,
        rule: impl DecisionRule<arbolearn::rl::Discrete<S, usize>, usize>,
        device: &Device,
    ) -> Result<Self, Error> {
        Replay::new(rows, inputs, outputs, config, rule)?.upload(inputs, outputs, device)
    }

    pub fn returns<S: AsRef<[f32]>, I>(
        rows: &[&Row<S, I>],
        targets: &[f64],
        inputs: usize,
        outputs: usize,
        device: &Device,
    ) -> Result<Self, Error> {
        Replay::returns(rows, targets, inputs, outputs)?.upload(inputs, outputs, device)
    }

    pub fn uses_target(&self) -> bool {
        self.successors.is_some()
    }

    pub fn loss(
        &self,
        online: &impl Network,
        target: Option<Target<'_, impl Network>>,
        weighted: Option<super::_weighted::Shard<'_>>,
    ) -> Result<Tensor<1>, Error> {
        self.actions
            .loss(online, self.targets(online, target)?, weighted)
    }

    pub fn targets(
        &self,
        online: &impl Network,
        target: Option<Target<'_, impl Network>>,
    ) -> Result<Tensor<2>, Error> {
        let Some(next) = &self.successors else {
            return Ok(self.base.clone());
        };
        next.targets(&self.base, online, target.ok_or(Error::Dimensions)?)
    }
}

impl Successors {
    fn targets(
        &self,
        reward: &Tensor<2>,
        online: &impl Network,
        target: Target<'_, impl Network>,
    ) -> Result<Tensor<2>, Error> {
        let (frozen, synced) = match target {
            Target::Independent(model) => (model, false),
            Target::Synchronized(model) => (model, true),
        };
        let values = forward(frozen, self.next.clone())?;
        // Double DQN keeps its original legal order and tie handling. Reuse
        // only the scores. The shared root still determines the policy.
        let shared = (synced && self.selector == Rule::Double).then(|| values.clone());
        let selector = || match (self.selector, shared) {
            (Rule::Dqn, _) => Ok(None),
            (Rule::Double, Some(scores)) => Ok(Some(scores)),
            (Rule::Double, None) => forward(&online.valid(), self.next.clone()).map(Some),
        };
        self.readout(reward, values, selector)
    }

    fn readout<S: Into<super::_root::Selection>>(
        &self,
        reward: &Tensor<2>,
        values: Tensor<2>,
        selector: impl FnOnce() -> Result<S, Error>,
    ) -> Result<Tensor<2>, Error> {
        let edges = crate::_backup::Edges {
            reward,
            discount: &self.weights,
            restore: self.restore.as_ref(),
        };
        match &self.root {
            Readout::Weighted(r) => {
                super::_root::expected(*r, &self.support, values, selector, Some(edges))
            }
            Readout::Prior(p) => p
                .expected(self.support.illegal(), values, || {
                    Ok(selector()?.into().dense())
                })
                .map(|v| edges.apply(v)),
        }
    }
}
