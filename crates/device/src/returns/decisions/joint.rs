//! One recorded action and likelihood per physical lane. Reuse them across every player.

use super::{Branch, Error, TraceBatch, TraceError, VTraceSteps, advantage, state_target};
use crate::VectorTargets;
mod critic;
mod prepared;
mod shared;
use arbolearn::root::PolicyCost;
use prepared::Evidence;
pub use shared::SharedColumn;

impl<C: AsRef<[f64]>> VectorTargets<C> {
    /// Freeze state returns under the same policy for every player. Supply a reward and optional bootstrap with shape `[steps, lanes, players]`. The other [`VTraceSteps`] columns have shape `[steps, lanes]`. Result lane `i * players + p` belongs to player `p` of physical lane `i`.
    ///
    /// The caller supplies the recorded legal action. Labels do not distinguish a masked slot from a legal action of probability zero. In either case a zero target probability gives the state baseline, with no correction.
    ///
    /// # Errors
    ///
    /// Rejects malformed labels, invalid probabilities, invalid transitions, or a worker limit of zero. A transition error names the physical decision, even if only one player's value is invalid.
    pub fn vtrace(&self, steps: VTraceSteps<'_>, workers: usize) -> Result<TraceBatch, Error> {
        self.decisions()?.vtrace(steps, workers)
    }

    /// As [`Self::vtrace`], with the current and successor baselines subtracted before scanning. Gamma is fixed here. Scan the resulting edges with `run(1., lambda)`.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`]. Also requires a finite gamma between zero and one.
    pub fn advantages(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.decisions()?.advantages(steps, gamma, workers)
    }

    /// Validate the policy and baselines once for many trajectories. The returned batch borrows both columns, including when they are completed device transfers.
    ///
    /// # Errors
    ///
    /// Rejects malformed shapes, invalid policy rows, and non-finite payoffs.
    pub fn decisions(&self) -> Result<DecisionBatch<&[f64]>, Error> {
        DecisionBatch::checked(VectorTargets {
            actions: self.actions,
            players: self.players,
            policy: self.policy.as_ref(),
            value: self.value.as_ref(),
        })
    }
}

/// A validated snapshot of the actors' policies and the fixed player baselines.
/// Use [`crate::Forest::decisions`], [`VectorTargets::decisions`] or [`Self::try_from`] for vector labels. [`crate::RootScores::into_decisions`] and [`Self::from_owned_scores`] additionally retain scalar action scores and eligibility. Such snapshots reject masked actions even when both a masked action and a legal one have zero probability.
#[derive(Debug, Clone)]
pub struct DecisionBatch<C = Vec<f64>> {
    labels: VectorTargets<C>,
    evidence: Option<Evidence>,
    costs: Vec<PolicyCost>,
}

impl TryFrom<VectorTargets> for DecisionBatch {
    type Error = Error;
    fn try_from(labels: VectorTargets) -> Result<Self, Error> {
        Self::checked(labels)
    }
}

impl<C: AsRef<[f64]>> DecisionBatch<C> {
    // Only owned or shared immutable storage can reach the public accessors.
    fn checked(labels: VectorTargets<C>) -> Result<Self, Error> {
        let pi = labels.policy.as_ref();
        let values = labels.value.as_ref();
        let rows = crate::targets::dimensions(labels.actions, pi, None, None)?;
        if labels.players == 0 || rows.checked_mul(labels.players) != Some(values.len()) {
            return Err(Error::Dimensions);
        }
        for (row, (policy, baseline)) in pi
            .chunks_exact(labels.actions)
            .zip(values.chunks_exact(labels.players))
            .enumerate()
        {
            if arbolearn::root::decision_mass(policy.iter().copied()).is_err() {
                return Err(Error::Root { row });
            }
            if !baseline.iter().all(|v| v.is_finite()) {
                return Err(Error::Numerical { row });
            }
        }
        Ok(Self {
            labels,
            evidence: None,
            costs: Vec::new(),
        })
    }

    pub(in crate::returns) fn eligible(&self) -> Option<&[bool]> {
        self.evidence
            .as_ref()?
            .eligible
            .as_deref()
            .map(Vec::as_slice)
    }

    /// Number of decisions, action slots, and players.
    #[must_use]
    pub fn shape(&self) -> (usize, usize, usize) {
        (
            self.labels.value.as_ref().len() / self.labels.players,
            self.labels.actions,
            self.labels.players,
        )
    }

    /// Attach one charge per root. The corresponding baselines must
    /// already include these charges. Rewards stay in the environment's
    /// coordinates. Supplying all zero charges restores the ordinary path.
    ///
    /// # Errors
    ///
    /// Rejects an incorrect number of charges, invalid actors and
    /// transfers on anything other than two-player snapshots.
    pub fn with_costs(mut self, costs: Vec<PolicyCost>) -> Result<Self, Error> {
        let (rows, _, players) = self.shape();
        if costs.len() != rows {
            return Err(Error::Dimensions);
        }
        for (row, cost) in costs.iter().enumerate() {
            if cost
                .actor()
                .is_some_and(|actor| actor >= players || (players != 2 && cost.is_transfer()))
            {
                return Err(Error::Root { row });
            }
        }
        self.costs = if costs.iter().all(|c| c.is_zero()) {
            Vec::new()
        } else {
            costs
        };
        Ok(self)
    }

    /// Charges in row order, or `None` if the policy is unregularized.
    pub fn costs(&self) -> Option<&[PolicyCost]> {
        (!self.costs.is_empty()).then_some(self.costs.as_slice())
    }

    /// Borrow the policy, explicit eligibility mask and any charges for
    /// typed state-return queries. A masked recorded action is rejected
    /// even if it appears in the supplied observation's menu.
    /// Use the row index as the observation's state and the original
    /// rewards in [`arbolearn::rl::returns::reanalyze_vtrace`].
    ///
    /// # Errors
    ///
    /// As for [`VectorTargets::freeze`]. Each charge must fit `U`.
    pub fn freeze<U: arbolearn::utility::Utility>(
        &self,
    ) -> Result<arbolearn::rl::control::FrozenPolicy<'_, U>, arbolearn::rl::control::Error> {
        let mut policy = self.labels.freeze()?;
        if let Some(mask) = self.eligible() {
            policy = policy.with_eligibility(mask)?;
        }
        if let Some(costs) = self.costs() {
            policy.with_costs(costs)
        } else {
            Ok(policy)
        }
    }

    /// Inspect the original columns without invalidating their checks.
    pub fn labels(&self) -> &VectorTargets<C> {
        &self.labels
    }

    /// Recover the policy and value columns, dropping charges, scalar scores and masks.
    pub fn into_labels(self) -> VectorTargets<C> {
        self.labels
    }

    pub(crate) fn into_priced_labels(self) -> (VectorTargets<C>, Vec<PolicyCost>) {
        (self.labels, self.costs)
    }

    /// As [`VectorTargets::vtrace`], reusing the checks on the fixed decisions.
    ///
    /// # Errors
    ///
    /// Rejects malformed recordings, invalid transitions, and a worker limit of zero.
    pub fn vtrace(&self, steps: VTraceSteps<'_>, workers: usize) -> Result<TraceBatch, Error> {
        if self.labels.players == 2 {
            self.gather::<_, 2>(steps, workers, state_target)
        } else {
            self.gather::<_, 1>(steps, workers, state_target)
        }
    }

    /// As [`Self::vtrace`], with the current and successor baselines subtracted before scanning. Gamma is fixed here. Scan the resulting edges with `run(1., lambda)`.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`]. Also requires a finite gamma between zero and one.
    pub fn advantages(
        &self,
        steps: VTraceSteps<'_>,
        gamma: f64,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        crate::returns::validate(gamma, 1.)?;
        if self.labels.players == 2 {
            self.gather::<_, 2>(steps, workers, advantage(gamma))
        } else {
            self.gather::<_, 1>(steps, workers, advantage(gamma))
        }
    }

    fn gather<const P: usize, const W: usize>(
        &self,
        steps: VTraceSteps<'_>,
        workers: usize,
        build: impl Fn(Branch<W>) -> Result<[[f64; W]; P], TraceError> + Sync,
    ) -> Result<TraceBatch, Error> {
        if workers == 0 {
            return Err(Error::Config);
        }
        let (rows, actions, players) = self.shape();
        steps.check_layout(rows, players)?;
        let pi = self.labels.policy.as_ref();
        let values = self.labels.value.as_ref().as_chunks::<W>().0;
        // A vector backup validates and centers every payoff even with a small resident policy.
        let workers = if cfg!(feature = "pool") {
            workers.min((steps.rewards.len() / 4096).max(1))
        } else {
            crate::returns::gather_workers(workers, pi.len(), steps.rewards.len())
        };
        let eligible = self.eligible();
        let costs = &self.costs;
        steps.assemble::<P, W>(rows, actions, players, workers, |row, decision| {
            if eligible.is_some_and(|mask| mask.get(decision.slot) != Some(&true)) {
                return Err(Error::Transition { row });
            }
            let target = *pi.get(decision.slot).ok_or(Error::Dimensions)?;
            let mut cost = costs
                .get(decision.slot / actions)
                .copied()
                .unwrap_or_default();
            // Two-player transfers keep both coordinates together. For
            // larger games the scalar scan only charges the acting lane.
            if players > W && !cost.is_zero() {
                cost = cost
                    .for_player(players, decision.baseline % players)
                    .map_err(|_| Error::Transition { row })?;
            }
            decision.evaluate(row, values, target, cost, &build)
        })
    }
}
