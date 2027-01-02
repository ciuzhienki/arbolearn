//! One immutable policy for several different recordings of the same roots.

use super::{DecisionBatch, Error, TraceBatch, VectorTargets};
use crate::{RootReadout, RootScores, TargetColumns, TraceSteps};
use arbolearn::root::Rule;
use std::sync::Arc;

#[derive(Clone, Debug)]
pub(super) struct Evidence {
    scores: Arc<Vec<f64>>,
    pub(super) eligible: Option<Arc<Vec<bool>>>,
}

impl RootScores {
    /// Freeze several root policies from one search. Each result owns its
    /// policy and value vectors. They all retain the same score and mask
    /// allocations and can serve different recordings in any order.
    ///
    /// # Errors
    ///
    /// Rejects an empty rule list. Each rule must meet the requirements
    /// of [`Self::into_decisions`]. No partial result is returned.
    pub fn into_decisions_many(
        self,
        rules: &[Rule],
        workers: usize,
    ) -> Result<Vec<DecisionBatch>, Error> {
        if rules.is_empty() {
            return Err(Error::Dimensions);
        }
        let scores = Arc::new(self.scores);
        let mask = Arc::new(self.eligible);
        rules
            .iter()
            .map(|&rule| {
                DecisionBatch::from_shared_scores(
                    self.actions,
                    scores.clone(),
                    Some(&self.visits),
                    Some(mask.clone()),
                    rule,
                    workers,
                )
            })
            .collect()
    }

    /// Apply a policy once, retaining scores and eligibility without copying either matrix.
    /// Validation follows [`Self::targets`]. Counts can be dropped after the readout.
    pub fn into_decisions(self, rule: Rule, workers: usize) -> Result<DecisionBatch, Error> {
        DecisionBatch::from_owned_scores(
            self.actions,
            self.scores,
            Some(&self.visits),
            Some(self.eligible),
            rule,
            workers,
        )
    }
}

impl RootReadout<'_> {
    /// Prepare this rule for repeated queries. Copy only the critic (or the original scores for a single model) and eligibility. To retain existing allocations see [`DecisionBatch::from_shared_pair`].
    ///
    /// # Errors
    ///
    /// Uses [`Self::targets`] to validate every root.
    pub fn prepare(self) -> Result<DecisionBatch, Error> {
        Ok(DecisionBatch::snapshot(
            self.targets()?,
            Arc::new(self.critic.unwrap_or(self.scores).to_vec()),
            self.eligible.map(|m| Arc::new(m.to_vec())),
        ))
    }
}

impl DecisionBatch {
    /// A fixed root rule, including action probabilities, expected values, and the original Q values.
    /// Reuse it across recordings with different actions, rewards, or root indices. Preparing stores one extra probability per slot. For one recording use [`TraceSteps::from_scores`] or
    /// [`crate::VTraceSteps::from_scores`] to allow a sparse readout.
    ///
    /// ```
    /// use arbolearn::root::Rule;
    /// use arbolearn_device::{DecisionBatch, TraceSteps};
    /// let roots = DecisionBatch::from_owned_scores(2, vec![2., 6.], None, None, Rule::Visits, 1)?;
    /// let first = TraceSteps {
    ///     lanes: 1, rewards: &[1., 4.], discounts: &[1., 0.],
    ///     successors: Some(&[0, 0]), next_actions: &[1], behavior: None,
    /// };
    /// let second = TraceSteps { next_actions: &[0], ..first };
    /// assert_eq!(roots.traces(first, 1)?.run(1., 1.)?, [4., 4.]);
    /// assert_eq!(roots.traces(second, 1)?.run(1., 1.)?, [6., 4.]);
    /// # Ok::<(), arbolearn_device::Error>(())
    /// ```
    ///
    /// As [`TargetColumns::from_scores_parallel`], taking ownership of the two matrices needed for subsequent lookups. Visit counts are needed only during construction.
    pub fn from_owned_scores(
        actions: usize,
        scores: Vec<f64>,
        visits: Option<&[u32]>,
        eligible: Option<Vec<bool>>,
        rule: Rule,
        workers: usize,
    ) -> Result<Self, Error> {
        Self::from_shared_scores(
            actions,
            Arc::new(scores),
            visits,
            eligible.map(Arc::new),
            rule,
            workers,
        )
    }

    /// As [`Self::from_owned_scores`], sharing immutable storage across several policies.
    pub fn from_shared_scores(
        actions: usize,
        scores: Arc<Vec<f64>>,
        visits: Option<&[u32]>,
        eligible: Option<Arc<Vec<bool>>>,
        rule: Rule,
        workers: usize,
    ) -> Result<Self, Error> {
        let targets = TargetColumns::from_scores_parallel(
            actions,
            &scores,
            visits,
            eligible.as_deref().map(Vec::as_slice),
            rule,
            workers,
        )?;
        Ok(Self::snapshot(targets, scores, eligible))
    }

    /// Select actions from `scores` and value them with `critic`. Retain the critic and mask for later queries. Selection scores and counts are needed only for this call.
    ///
    /// # Errors
    ///
    /// Applies the same checks as [`RootReadout::targets`]. Both inputs use the same slot order.
    pub fn from_shared_pair(
        actions: usize,
        scores: &[f64],
        critic: Arc<Vec<f64>>,
        visits: Option<&[u32]>,
        eligible: Option<Arc<Vec<bool>>>,
        rule: Rule,
        workers: usize,
    ) -> Result<Self, Error> {
        let targets = RootReadout {
            actions,
            scores,
            critic: Some(&critic),
            visits,
            eligible: eligible.as_deref().map(Vec::as_slice),
            rule,
            workers,
        }
        .targets()?;
        Ok(Self::snapshot(targets, critic, eligible))
    }
}

impl<C: AsRef<[f64]>> DecisionBatch<C> {
    pub(super) fn snapshot(
        targets: TargetColumns<C>,
        scores: Arc<Vec<f64>>,
        eligible: Option<Arc<Vec<bool>>>,
    ) -> Self {
        Self {
            labels: VectorTargets {
                actions: targets.actions,
                players: 1,
                policy: targets.policy,
                value: targets.value,
            },
            costs: Vec::new(),
            evidence: Some(Evidence { scores, eligible }),
        }
    }

    /// Copy observed edges once to evaluate several policies. Keep the
    /// row and slot ordering fixed. Pass [`crate::ActionSteps::as_steps`]
    /// to [`Self::traces`] or [`Self::action_returns`] on each snapshot.
    ///
    /// # Errors
    ///
    /// Requires scalar action scores and valid column lengths. The
    /// individual transitions and mask are checked at lookup time.
    pub fn record_actions(&self, steps: TraceSteps<'_>) -> Result<crate::ActionSteps, Error> {
        self.evidence.as_ref().ok_or(Error::Config)?;
        crate::ActionSteps::capture(steps, self.labels.value.as_ref().len(), self.labels.actions)
    }

    /// Gather Tree Backup or Retrace inputs as in [`TraceSteps::from_scores`].
    ///
    /// # Errors
    ///
    /// Requires a decision snapshot prepared from scalar scores. A policy and its expected value alone cannot recover the Q of the action taken. Returns [`Error::Config`] if scores are unavailable or `workers` is zero.
    pub fn traces(&self, steps: TraceSteps<'_>, workers: usize) -> Result<TraceBatch, Error> {
        let evidence = self.evidence.as_ref().ok_or(Error::Config)?;
        if workers == 0 {
            return Err(Error::Config);
        }
        steps.attach_prepared(&self.labels, &evidence.scores, self.eligible(), workers)
    }

    /// Resolve Tree Backup or Retrace and scan once without storing intermediate trace planes.
    /// Use [`Self::traces`] to evaluate several discounts or request compensated summation.
    ///
    /// # Errors
    ///
    /// As for [`Self::traces`] followed by [`TraceBatch::run`].
    pub fn action_returns(
        &self,
        steps: TraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        self.scan_actions(steps, gamma, lambda, workers, None)
    }

    pub(in crate::returns) fn scan_actions(
        &self,
        steps: TraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        workers: usize,
        slots: Option<&[u32]>,
    ) -> Result<Vec<f64>, Error> {
        let evidence = self.evidence.as_ref().ok_or(Error::Config)?;
        steps.action_returns(self, &evidence.scores, gamma, lambda, workers, slots)
    }
}

#[test]
fn policy_group_retains_one_copy_of_evidence_in_request_order() {
    let input = RootScores {
        actions: 3,
        scores: vec![2., 6., f64::NAN, 0., 0., -2.],
        visits: vec![1, 1, 10, 2, 1, 1],
        eligible: vec![true, true, false, true, true, true],
    };
    let rules = [Rule::Visits, Rule::Argmax, Rule::GREEDY, Rule::Visits];
    let expected = rules.map(|r| input.targets(r, 1).unwrap());
    assert!(matches!(
        input.clone().into_decisions_many(&[], 1),
        Err(Error::Dimensions)
    ));
    assert!(
        input
            .clone()
            .into_decisions_many(&[Rule::Visits, Rule::Elite(3)], 1)
            .is_err()
    );
    let out = input.into_decisions_many(&rules, 2).unwrap();
    assert_eq!(out.len(), rules.len());
    let first = out.first().unwrap().evidence.as_ref().unwrap();
    for (snapshot, targets) in out.iter().zip(expected) {
        let evidence = snapshot.evidence.as_ref().unwrap();
        assert!(Arc::ptr_eq(&first.scores, &evidence.scores));
        assert!(Arc::ptr_eq(
            first.eligible.as_ref().unwrap(),
            evidence.eligible.as_ref().unwrap()
        ));
        assert_eq!(snapshot.labels.policy, targets.policy);
        assert_eq!(snapshot.labels.value, targets.value);
    }
}
