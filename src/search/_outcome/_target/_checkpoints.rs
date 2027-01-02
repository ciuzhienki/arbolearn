//! Checkpoints in a single search. Each recommendation has one vote.
//! A late proof always overrides the earlier samples.

use super::{Environment, Outcome, Pruning, TrainingTargets};
use crate::search::{Error, NodeKind, Search, Spec, TreeEvaluation, TreeReader};
use std::num::NonZeroU32;

/// Recommendations at successive doublings of an added-visit budget.
///
/// Start a fresh collector at each `begin`. Call [`Self::observe`] from
/// [`crate::driver::single_until`] or [`crate::model::single_until`].
/// [`Outcome::checkpoint_targets`] includes the final recommendation
/// even if the driver finished between checks. For ordinary play prefer
/// the most frequent action, breaking ties with the last recommendation.
///
/// ```
/// use arbolearn::driver::{Evaluator, single_until};
/// use arbolearn::game::Game;
/// use arbolearn::search::{Checkpoints, Error, Search, Spec};
/// use std::num::NonZeroU32;
///
/// fn vote<G: Game>(
///     tree: &mut Search<G>, evaluator: &mut impl Evaluator<G>, first: NonZeroU32,
/// ) -> Result<Option<G::Action>, Error> {
///     tree.begin(Spec::halving(512))?;
///     let mut marks = Checkpoints::new(first);
///     single_until(tree, evaluator, 1, |out| {
///         marks.observe(&out);
///         false
///     })?;
///     let out = tree.outcome();
///     Ok(out.checkpoint_targets(&marks).and_then(|policy| {
///         policy.preferred_mode(&out.played_action()?).copied()
///     }))
/// }
/// ```
///
/// Adjacent samples are correlated. In particular, a halving search
/// can have a different candidate schedule at a smaller initial budget.
/// Compare returns on independent episodes before adopting the vote.
#[derive(Clone, Debug)]
pub struct Checkpoints<A> {
    first: NonZeroU32,
    next: Option<u64>,
    rows: Vec<(u64, A)>,
}

impl<A: Copy + Eq> Checkpoints<A> {
    #[must_use]
    pub fn new(first: NonZeroU32) -> Self {
        Self {
            first,
            next: Some(u64::from(first.get())),
            rows: Vec::new(),
        }
    }

    /// Record at most one recommendation per drained snapshot. If a
    /// packet crosses several thresholds, record only its actual count.
    /// Ignore polls with outstanding requests or without a decision.
    pub fn observe<G: Environment<Action = A>>(&mut self, out: &Outcome<'_, G>) {
        let Some(mut next) = self.next else { return };
        let added = out.visits().1;
        if added < next || !out.search.drained() {
            return;
        }
        let Some(action) = out.played_action() else {
            return;
        };
        self.rows.push((added, action));
        loop {
            self.next = next.checked_mul(2);
            match self.next {
                Some(n) if n <= added => next = n,
                _ => break,
            }
        }
    }

    /// Observed (added visits, recommended action) pairs, in order.
    #[must_use]
    pub fn observations(&self) -> &[(u64, A)] {
        &self.rows
    }
}

/// A [`TreeReader`] that uses [`Checkpoints`] for the teaching
/// distribution and scores every action with the final critic.
/// The argument is the first added-visit threshold. Both host planners
/// enable collection automatically with `with_tree_policy`. Manual
/// searches must start with [`Search::begin_with_checkpoints`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointVote(pub NonZeroU32);

impl TreeReader for CheckpointVote {
    fn uses_checked_actions(&self, _: super::super::CheckedActions) -> bool {
        true
    }

    fn first_checkpoint(&self) -> Option<NonZeroU32> {
        Some(self.0)
    }

    fn check_reader(self) -> Result<(), crate::root::Error> {
        Ok(())
    }

    fn read_tree<G: Environment>(
        self,
        out: &Outcome<'_, G>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, crate::root::Error> {
        let marks = out
            .checkpoints()
            .filter(|m| m.first == self.0)
            .ok_or(crate::root::Error::NoDecision)?;
        out.read_completed(
            out.vote_values(marks)
                .ok_or(crate::root::Error::NoDecision)?,
        )
    }
}

impl<G: Environment> Search<G> {
    /// Start a search with automatic [`CheckpointVote`] recording.
    /// Starting another search or advancing clears the history.
    /// Each drained poll can supply one recommendation. Requests
    /// issued before earlier ones finish can skip thresholds. Use
    /// [`Outcome::missed_checkpoints`] to detect this at readout.
    ///
    /// # Errors
    ///
    /// Returns the same errors as [`Self::begin`].
    pub fn begin_with_checkpoints(
        &mut self,
        spec: Spec<G::Action>,
        first: NonZeroU32,
    ) -> Result<(), Error> {
        self.begin(spec)?;
        self.record_checkpoints(first);
        Ok(())
    }

    pub(crate) fn record_checkpoints(&mut self, first: NonZeroU32) {
        debug_assert!(self.drained() && self.total_new == 0 && self.checkpoints.is_none());
        self.checkpoints = Some(Box::new(Checkpoints::new(first)));
    }

    #[inline]
    pub(in crate::search) fn poll_checkpoints(&mut self) {
        if let Some(next) = self.checkpoints.as_ref().and_then(|c| c.next)
            && self.total_new >= next
            && self.drained()
        {
            self.record_snapshot();
        }
    }

    #[cold]
    fn record_snapshot(&mut self) {
        if let Some(mut checks) = self.checkpoints.take() {
            checks.observe(&self.outcome());
            self.checkpoints = Some(checks);
        }
    }
}

impl<G: Environment> Outcome<'_, G> {
    /// The active collector, if enabled by [`Search::begin_with_checkpoints`].
    /// The last recommendation is always included at readout even if
    /// there was no next driver poll.
    #[must_use]
    pub fn checkpoints(&self) -> Option<&Checkpoints<G::Action>> {
        self.search.checkpoints.as_deref()
    }

    /// Count thresholds reached without an observation at that exact
    /// visit count. An off-schedule poll still gets a vote. Count the
    /// current recommendation as observed even without another poll.
    /// Returns `None` without an active collector or drained decision.
    #[must_use]
    pub fn missed_checkpoints(&self) -> Option<u32> {
        let marks = self.checkpoints()?;
        if !self.search.drained() {
            return None;
        }
        self.played_action()?;
        let current = self.search.total_new;
        let mut n = u64::from(marks.first.get());
        let mut skipped = 0;
        while n < current {
            if marks.rows.binary_search_by_key(&n, |&(v, _)| v).is_err() {
                skipped += 1;
            }
            let Some(next) = n.checked_mul(2) else { break };
            n = next;
        }
        Some(skipped)
    }

    /// Vote at checkpoints of this search, using the current Q for each
    /// action and the usual completion for missing estimates.
    ///
    /// Count the current recommendation once and add one vote for each
    /// earlier sample that is still eligible. A settled root keeps its
    /// proven recommendation. Returns `None` for an undrained tree or a
    /// root without a decision. Use a fresh collector per search.
    #[must_use]
    pub fn checkpoint_targets(
        &self,
        checkpoints: &Checkpoints<G::Action>,
    ) -> Option<TrainingTargets<G::Action, G::Utility>> {
        let (weights, value, _) = self.vote_values(checkpoints)?;
        Some(TrainingTargets {
            value,
            policy: self.label_policy(weights),
        })
    }

    fn vote_values(
        &self,
        checkpoints: &Checkpoints<G::Action>,
    ) -> Option<super::Improved<G::Utility>> {
        let s = self.search;
        if !s.drained() || !matches!(self.root_node().kind(), NodeKind::Decision(_)) {
            return None;
        }
        let last = self.played_action()?;
        let mut pruning = Pruning::default();
        s.prune_into(s.root, true, &mut pruning);
        let mut weights = vec![0.; s.store.node(s.root)?.len as usize];
        *weights.get_mut(s.root_edge(last)? as usize)? = 1.;
        let mut total = 1.;
        if !pruning.settled {
            let current = self.visits().1;
            for &(visits, action) in checkpoints.observations() {
                if visits < current
                    && let Some(edge) = s.root_edge(action)
                    && !s.excluded(edge)
                    && pruning.pruned.binary_search(&edge).is_err()
                {
                    *weights.get_mut(edge as usize)? += 1.;
                    total += 1.;
                }
            }
        }
        for w in &mut weights {
            *w /= total;
        }
        let mut completion = None;
        let value = self.estimate_value(&weights, &pruning, |_, q| completion = Some(q));
        Some((weights, value, completion))
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod tests {
    use super::*;
    use crate::_testing::{
        Hashed, Uniform,
        dice::{Dice, RISKY},
        othello::Othello,
        tictactoe::TicTacToe,
    };
    use crate::driver::{single, single_until};
    use crate::game::Game;
    use crate::search::{Config, Noise, Search};

    #[test]
    fn repeated_checks_and_packet_crossings_give_one_vote_per_observation() {
        for k in [1, 7, 32] {
            let mut search = Search::new(Othello::new(), Config::default());
            search.begin(Spec::halving(122)).unwrap();
            let mut plain = search.clone();
            single(&mut plain, &mut Hashed, k, || false).unwrap();
            let mut marks = Checkpoints::new(NonZeroU32::MIN);
            let mut expected = Vec::new();
            let mut next = 1;
            single_until(&mut search, &mut Hashed, k, |out| {
                marks.observe(&out);
                marks.observe(&out);
                if out.visits().1 >= next {
                    expected.push((out.visits().1, out.played_action().unwrap()));
                    next = (out.visits().1 + 1).next_power_of_two();
                }
                false
            })
            .unwrap();
            assert_eq!(marks.observations(), expected);
            let out = search.outcome();
            let latest = out.played_action().unwrap();
            assert_eq!(plain.outcome().actions(), out.actions());
            assert_eq!(out.visits().1, 122);
            let vote = out.checkpoint_targets(&marks).unwrap();
            // Whether a driver polled at the final count or finished
            // directly, the latest recommendation occurs exactly once.
            expected.retain(|(n, _)| *n < 122);
            expected.push((122, latest));
            for &(action, p) in &vote.policy {
                let n = expected.iter().filter(|&&(_, a)| a == action).count();
                assert_eq!(p, n as f64 / expected.len() as f64);
            }
            let q = |a| out.action_estimate(a).unwrap().q;
            assert_eq!(vote.value, Some(vote.evaluate(|a| q(*a)).unwrap()));
            marks.observe(&out);
            assert_eq!(out.checkpoint_targets(&marks).unwrap(), vote);
        }
    }

    #[test]
    fn a_proven_win_overrides_earlier_recommendations() {
        let mut board = TicTacToe::default();
        for a in [0, 1, 4, 2] {
            board.play(a);
        }
        let mut search = Search::new(board, Config::default());
        search
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(200)
            })
            .unwrap();
        single(&mut search, &mut Uniform, 1, || false).unwrap();
        let out = search.outcome();
        assert_eq!(out.played_action(), Some(8));
        let mut history = Checkpoints::new(NonZeroU32::MIN);
        history.rows.extend([(1, 3), (2, 3), (4, 3)]);
        let vote = out.checkpoint_targets(&history).unwrap();
        // The bare game has no declared utility range. A terminal
        // reward of one by itself cannot settle the comparison.
        assert_eq!(out.bounds(), None);
        assert_eq!(vote.preferred_mode(&8), Some(&3));
        let mut bounded = Search::new(crate::_testing::Bounded(board), Config::default());
        bounded
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(200)
            })
            .unwrap();
        single(&mut bounded, &mut Uniform, 1, || false).unwrap();
        let out = bounded.outcome();
        assert_eq!(out.bounds(), Some((1., 1.)));
        assert_eq!(out.played_action(), Some(8));
        assert_eq!(out.checkpoint_targets(&history), out.recommended_targets());
    }

    #[test]
    fn ignore_unavailable_actions_and_never_vote_on_chance_or_pending_requests() {
        let mut search = Search::new(TicTacToe::default(), Config::default());
        search
            .begin(Spec {
                exclude: vec![3],
                ..Spec::halving(32)
            })
            .unwrap();
        let mut marks = Checkpoints::new(NonZeroU32::MIN);
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        assert!(!search.drained());
        assert!(search.outcome().checkpoint_targets(&marks).is_none());
        search.cancel();
        single(&mut search, &mut Uniform, 1, || false).unwrap();
        let out = search.outcome();
        assert!(out.visits().1 > 4);
        marks.rows.extend([(1, 3), (2, 77), (4, 3)]);
        let vote = out.checkpoint_targets(&marks).unwrap();
        for (a, p) in vote.policy {
            assert_eq!(p, f64::from(Some(a) == out.played_action()));
        }
        let mut dice = Dice::new(3);
        dice.play(RISKY);
        let mut chance = Search::new(dice, Config::default());
        chance.begin(Spec::halving(16)).unwrap();
        single(&mut chance, &mut Uniform, 1, || false).unwrap();
        let mut checks = Checkpoints::new(NonZeroU32::MIN);
        checks.observe(&chance.outcome());
        assert!(checks.observations().is_empty());
        assert!(chance.outcome().checkpoint_targets(&checks).is_none());
    }
}

#[cfg(test)]
#[allow(clippy::unwrap_used)]
mod recording {
    use super::*;
    use crate::_testing::{Hashed, othello::Othello};
    use crate::driver::single_until;
    use crate::search::Config;

    #[test]
    fn internal_and_manual_checkpoints_share_evidence_across_a_pause() {
        let mut search = Search::new(Othello::new(), Config::default());
        let first = NonZeroU32::new(3).unwrap();
        let vote = CheckpointVote(first);
        search
            .begin_with_checkpoints(Spec::halving(96), first)
            .unwrap();
        let mut marks = Checkpoints::new(first);
        for budget in [24, 96] {
            single_until(&mut search, &mut Hashed, 1, |out| {
                marks.observe(&out);
                out.visits().1 >= budget
            })
            .unwrap();
            let out = search.outcome();
            assert_eq!(out.missed_checkpoints(), Some(0));
            assert_eq!(
                out.evaluate_tree(vote).unwrap().targets(),
                out.checkpoint_targets(&marks).unwrap()
            );
            assert!(out.evaluate_tree(CheckpointVote(NonZeroU32::MIN)).is_err());
        }
        let out = search.outcome();
        let selected = out.played_action().unwrap();
        let mut copy = search.clone();
        assert_eq!(
            out.checkpoints().unwrap().observations(),
            copy.outcome().checkpoints().unwrap().observations()
        );
        copy.advance(selected).unwrap();
        assert!(copy.outcome().checkpoints().is_none());
        assert!(copy.outcome().missed_checkpoints().is_none());
        search.begin(Spec::halving(16)).unwrap();
        assert!(search.outcome().checkpoints().is_none());
        assert!(search.outcome().evaluate_tree(vote).is_err());
    }
}
