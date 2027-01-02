//! Tensor implementation of the one-visit root sweep used by ValuePolicy.
//! Each row has at least one eligible action. The batch validates the rule against its narrowest live mask before either inference pass.

use super::{_batch::Support, Dqn, Error, Network, RootRule, Row, Update, read};
use crate::_backup::Edges;
use burn::tensor::{Bool, Tensor, activation::softmax};

impl<M: Network> Dqn<M> {
    /// Compute `reward + discount * E_pi[Q_target]` on the learner device.
    /// Each legal action at a live successor contributes one branch as in [`arbolearn::root::Rule::write_sweep`]. The configured [`super::Rule::Dqn`] selects with the target network. [`super::Rule::Double`] selects with the online network, as in [`Self::double_policy`]. Both evaluate with the frozen target network.
    ///
    /// Each evaluated head needs finite scores at every legal successor action, including losing actions and actions with zero prior weight. The backup ignores illegal slots. A frozen [`super::QPolicy`] checks the entire model output before applying the mask.
    ///
    /// A [`arbolearn::rl::control::DecisionRule`] can also supply a fixed action prior. A regularized backup subtracts the selector's KL price before applying the environment discount. Network scores and training targets use single precision. Fixed and ordinary uncapped tilts run on the learner device. Active KL limits, extreme temperatures, and highly skewed priors use the shared double-precision root solver on the host.
    ///
    /// [`arbolearn::root::Rule::GREEDY`] shares ties, including ties whose target values differ. [`Self::targets`] uses [`arbolearn::root::Rule::Argmax`], which selects the first maximum in legal order. A visit rule gives a uniform policy here.
    ///
    /// # Errors
    ///
    /// As [`Self::targets`]. The rule must be valid for the output width and every successor with a nonzero continuation.
    pub fn targets_with_rule<S: AsRef<[f32]>, I>(
        &self,
        rows: &[&Row<S, I>],
        rule: impl super::DecisionRule<arbolearn::rl::Discrete<S, usize>, usize>,
    ) -> Result<Vec<f32>, Error> {
        read(self.batch(rows, rule)?.targets(
            &self.online,
            Some(super::_batch::Target::Independent(&self.target)),
        )?)
    }

    /// Train against [`Self::targets_with_rule`] using the configured rate, optimizer, replicas, and synchronization interval. The readout rule applies to this batch only. A caller can schedule it across updates.
    ///
    /// # Errors
    ///
    /// The checks from [`Self::targets_with_rule`] and [`Self::update`] apply.
    pub fn update_with_rule<S: AsRef<[f32]>, I>(
        &mut self,
        rows: &[&Row<S, I>],
        rule: impl super::DecisionRule<arbolearn::rl::Discrete<S, usize>, usize>,
    ) -> Result<Update, Error> {
        self.at_rate(self.config.learning_rate)
            .bootstrap(rows, rule)
    }
}

fn normalize(weights: Tensor<2>) -> Tensor<2> {
    weights.clone() / weights.sum_dim(1)
}

fn uniform(illegal: Tensor<2, Bool>) -> Tensor<2> {
    normalize(illegal.bool_not().float())
}

fn greedy(scores: Tensor<2>) -> Tensor<2> {
    normalize(scores.clone().equal(scores.max_dim(1)).float())
}

fn boltzmann(scores: Tensor<2>, illegal: Tensor<2, Bool>, t: f64) -> Tensor<2> {
    let min = f64::from(f32::MIN_POSITIVE);
    let max = f64::from(f32::MAX);
    // For temperatures below this threshold distinct finite f32 scores differ by at least 128 temperatures. Even the closest non-maximum has zero mass.
    if t < f64::from(f32::from_bits(1)) / 128. {
        return greedy(scores);
    }
    let scaled = if t > max / 128. {
        // Opposite finite extremes can overflow on subtraction. Here the logits are small enough to scale first. A zero coefficient needs a fresh mask because zero times negative infinity is undefined.
        (scores / f32::MAX * ((max / t) as f32)).mask_fill(illegal, f32::NEG_INFINITY)
    } else {
        // Preserve gaps above a large common offset. Any overflow in the difference produces negative infinity where exp would vanish.
        let gap = scores.clone() - scores.max_dim(1);
        if t >= min {
            gap / (t as f32)
        } else {
            gap / f32::MIN_POSITIVE / ((t / min) as f32)
        }
    };
    softmax(scaled, 1)
}

fn elite(scores: Tensor<2>, k: usize) -> Tensor<2> {
    // Top-k alone arbitrarily cuts ties. Use only its threshold, then share the remaining slots over all boundary actions.
    let cut = scores.clone().topk(k, 1).min_dim(1);
    let above = scores.clone().greater(cut.clone()).float();
    let tied = scores.equal(cut).float();
    let remaining = above.clone().sum_dim(1).neg() + k as f32;
    (above + normalize(tied) * remaining) / (k as f32)
}

// Flex can borrow the three CPU columns directly. Preserve the generic tensor path for other data types, layouts, and devices.
#[cfg(feature = "cpu-fast")]
pub(super) fn flex_maximum(
    target: &Tensor<2>,
    online: Option<&Tensor<2>>,
    ranks: &Tensor<2, burn::tensor::Int>,
    edges: Option<Edges<'_>>,
) -> Option<Tensor<2>> {
    use burn::{backend::Flex, tensor::TensorData};
    let [rows, width] = target.dims();
    if width == 0
        || rows == 0
        || ranks.dims() != [rows, width]
        || online.is_some_and(|q| q.dims() != [rows, width])
    {
        return None;
    }
    let target = target.clone().try_into_primitive::<Flex>().ok()?;
    let online = match online {
        Some(q) => q.clone().try_into_primitive::<Flex>().ok()?,
        None => target.clone(),
    };
    let ranks = ranks.clone().try_into_primitive::<Flex>().ok()?;
    let scores = online.as_slice::<f32>()?.chunks_exact(width);
    let payoffs = target.as_slice::<f32>()?.chunks_exact(width);
    let order = ranks.as_slice::<i32>()?.chunks_exact(width);
    let values = scores
        .zip(payoffs)
        .zip(order)
        .map(|((q, y), r)| {
            let legal = q.iter().zip(y).zip(r).filter_map(|((&x, &v), &rank)| {
                (rank != i32::MAX).then_some((rank, f64::from(x), f64::from(v)))
            });
            // Invalid legal predictions must propagate through the batch loss, even on an unselected branch.
            arbolearn::root::ranked_argmax(legal).map_or(f32::NAN, |(_, v)| v as f32)
        })
        .collect::<Vec<_>>();
    let values = match edges {
        Some(edges) => edges.flex(values)?,
        None => values,
    };
    let n = values.len();
    Some(Tensor::from_data(
        TensorData::new(values, [n, 1]),
        &crate::Device::flex(),
    ))
}

// A detached online score block can share storage with a training
// prefix. Keep the offset until the consumer requests a dense tensor.
pub(super) struct Selection {
    online: Option<Tensor<2>>,
    start: usize,
}

impl From<Option<Tensor<2>>> for Selection {
    fn from(online: Option<Tensor<2>>) -> Self {
        Self { online, start: 0 }
    }
}

impl Selection {
    #[cfg(any(test, all(feature = "profile-graph", feature = "cube-lt")))]
    pub(super) fn suffix(online: Tensor<2>, start: usize) -> Result<Self, Error> {
        if start >= online.dims()[0] {
            return Err(Error::Dimensions);
        }
        Ok(Self {
            online: Some(online),
            start,
        })
    }

    pub(super) fn dense(self) -> Option<Tensor<2>> {
        let scores = self.online?;
        let [n, _] = scores.dims();
        Some(if self.start == 0 {
            scores
        } else {
            scores.narrow(0, self.start, n - self.start)
        })
    }
}

// Evaluate the root policy with the target network. The selector is lazy so visits and full exploration need no online network call in Double DQN.
pub(super) fn expected<S: Into<Selection>>(
    rule: RootRule,
    support: &Support,
    target: Tensor<2>,
    selector: impl FnOnce() -> Result<S, Error>,
    edges: Option<Edges<'_>>,
) -> Result<Tensor<2>, Error> {
    let selection = if arbolearn::root::BranchRule::from(rule).uses_scores() {
        selector()?.into()
    } else {
        None.into()
    };
    if let Some(q) = &selection.online {
        let [rows, columns] = target.dims();
        let end = selection.start.checked_add(rows).ok_or(Error::Dimensions)?;
        if q.dims() != [end, columns] {
            return Err(Error::Dimensions);
        }
    }
    #[cfg(any(feature = "cpu-fast", feature = "cube-root"))]
    let ranks = match (rule, support) {
        (RootRule::Argmax, Support::Order(ranks)) => Some(ranks),
        _ => None,
    };
    #[cfg(feature = "cube-root")]
    if let Some(ranks) = ranks
        && let Some(values) = crate::_cube::root::first_maximum_at(
            &target,
            selection.online.as_ref(),
            ranks,
            edges,
            selection.start,
        )
    {
        return Ok(values);
    }
    // All remaining paths take a dense selector. Preserve Flex's checked
    // restoration even when the selector shared a larger input.
    let online = selection.dense();
    #[cfg(feature = "cpu-fast")]
    if let Some(ranks) = ranks
        && let Some(values) = flex_maximum(&target, online.as_ref(), ranks, edges)
    {
        return Ok(values);
    }
    let value = portable(rule, support, target, online);
    Ok(match edges {
        Some(edges) => edges.apply(value),
        None => value,
    })
}

fn portable(
    rule: RootRule,
    support: &Support,
    target: Tensor<2>,
    online: Option<Tensor<2>>,
) -> Tensor<2> {
    let ranks = match support {
        Support::Order(ranks) if online.is_some() => Some(ranks.clone()),
        _ => None,
    };
    let illegal = support.illegal();
    let target = target.mask_fill(illegal.clone(), 0.);
    let mut bad = target.clone().is_finite().bool_not();
    let scores = || {
        let scores = if let Some(online) = online {
            bad = bad.clone().bool_or(
                online
                    .clone()
                    .is_finite()
                    .bool_not()
                    .bool_and(illegal.clone().bool_not()),
            );
            online
        } else {
            target.clone()
        };
        scores.mask_fill(illegal.clone(), f32::NEG_INFINITY)
    };
    let policy = match rule {
        RootRule::Argmax => {
            let scores = scores();
            let value = if let Some(ranks) = ranks {
                // Legal ranks are distinct. Never rely on the backend's tie break for an argmax reduction across slots.
                let other = scores.clone().not_equal(scores.max_dim(1));
                let first = ranks.mask_fill(other, i32::MAX).argmin(1);
                target.gather(1, first)
            } else {
                scores.max_dim(1)
            };
            return value.mask_fill(bad.any_dim(1), f32::NAN);
        }
        RootRule::Visits => uniform(illegal),
        r if !arbolearn::root::BranchRule::from(r).uses_scores() => uniform(illegal),
        r if r.is_greedy() => greedy(scores()),
        RootRule::EpsilonGreedy(epsilon) => {
            greedy(scores()) * ((1. - epsilon) as f32) + uniform(illegal) * (epsilon as f32)
        }
        RootRule::Boltzmann(t) => boltzmann(scores(), illegal, t),
        RootRule::Elite(k) => elite(scores(), k),
    };
    expectation(policy, target).mask_fill(bad.any_dim(1), f32::NAN)
}

// Clamp the payoff before the KL charge. Callers supply a distribution with positive mass and check each legal prediction separately.
pub(super) fn expectation(policy: Tensor<2>, target: Tensor<2>) -> Tensor<2> {
    let excluded = policy.clone().equal_scalar(0.);
    let low = target
        .clone()
        .mask_fill(excluded.clone(), f32::MAX)
        .min_dim(1);
    let high = target.clone().mask_fill(excluded, f32::MIN).max_dim(1);
    (policy * target).sum_dim(1).max_pair(low).min_pair(high)
}
