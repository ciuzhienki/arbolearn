//! A common read of a retained tree for collection, labels, and replay.

use super::{
    Branch, Environment, Error, NodeKind, Outcome, RevaluedAction, TreeReadout, TreeRule, Utility,
};
use crate::root::{BranchRule, Target, TreeEvaluation, TreeProfile};
use crate::search::_outcome::CheckedActions;
use crate::utility::Player;

mod _evidence;
pub use _evidence::TreeEvidence;

/// A deterministic rule for a completed tree. The same evaluation serves the acting policy, value target and recorded-action critic. Implementations can compose [`TreeReadout`] and [`TreeSelector`] based on the tree.
///
/// Built-in policies that convert to [`TreeReadout`] implement this trait.
pub trait TreeReader {
    #[doc(hidden)]
    fn uses_checked_actions(&self, _: CheckedActions) -> bool {
        false
    }

    /// The rule that weights the final root slots, if any. Planners use it
    /// to check exploration mass before sampling the teaching policy.
    /// A custom reader returning `None` must ensure its own labels can be sampled.
    fn root_rule(self) -> Option<BranchRule>
    where
        Self: Sized,
    {
        None
    }

    /// Request recommendation snapshots from a host planner, starting at this many new visits. By default the final tree suffices.
    /// With a manual driver use [`crate::search::Search::begin_with_checkpoints`].
    fn first_checkpoint(&self) -> Option<std::num::NonZeroU32> {
        None
    }

    /// Validate any parameters known before starting search.
    ///
    /// # Errors
    ///
    /// Reject invalid parameters independent of the visited support.
    fn check_reader(self) -> Result<(), Error>;

    /// Check the reader before calling an evaluator. Override this when the objective depends on the number of players or fixed sum.
    ///
    /// # Errors
    ///
    /// As [`Self::check_reader`] and any restrictions on `U`.
    fn check_utility<U: Utility>(self) -> Result<(), Error>
    where
        Self: Sized,
    {
        self.check_reader()
    }

    /// Return a subsequence of the stored root edges, each at most once.
    /// Use [`Outcome::allowed_edges`] to apply the root mask. If keeping
    /// excluded slots in a dense row, give them zero probability.
    /// Interior backups use visited branches. [`crate::root::Target`] can also read the original completion for unvisited actions.
    ///
    /// # Errors
    ///
    /// Fail if the tree lacks the evidence the reader needs or if a selection score, return, or policy is invalid.
    fn read_tree<G: Environment>(
        self,
        out: &Outcome<'_, G>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, Error>;
}

/// An alternative storage layout that can apply the same rules as
/// [`TreeReader`]. Separate stored roots from new interior backups to keep the original completion available without another traversal.
pub trait TreeBackend {
    /// The operation's result, including any storage-specific failures.
    type Output;

    /// Reuse the completed root and the original Q values. Improved and recommended targets can also score unvisited actions.
    fn target(self, target: Target) -> Self::Output;

    /// Apply a single interior rule and a built-in root rule.
    fn read(self, rules: TreeReadout) -> Self::Output;

    /// Apply each distinct interior rule, then call
    /// [`TreeSelector::evaluate_slots`] on the visited slots of each root.
    fn select<F: Fn(TreeEvidence<N>) -> f64, const N: usize>(
        self,
        selector: TreeSelector<F, N>,
    ) -> Self::Output;
}

/// A [`TreeReader`] that also works with other tree layouts. A backend receives either the built-in readout or the original scoring function, without boxing the function or erasing its array length.
pub trait TreeProgram: TreeReader {
    /// Dispatch this operation once for an entire batch.
    fn apply_to<B: TreeBackend>(self, backend: B) -> B::Output;
}

impl TreeProgram for Target {
    fn apply_to<B: TreeBackend>(self, backend: B) -> B::Output {
        backend.target(self)
    }
}

impl<R: Into<TreeReadout>> TreeProgram for R {
    fn apply_to<B: TreeBackend>(self, backend: B) -> B::Output {
        backend.read(self.into())
    }
}

impl<F: Fn(TreeEvidence<N>) -> f64, const N: usize> TreeProgram for TreeSelector<F, N> {
    fn apply_to<B: TreeBackend>(self, backend: B) -> B::Output {
        backend.select(self)
    }
}

impl<R: Into<TreeReadout>> TreeReader for R {
    fn uses_checked_actions(&self, _: CheckedActions) -> bool {
        true
    }

    fn root_rule(self) -> Option<BranchRule> {
        Some(self.into().root())
    }

    fn check_reader(self) -> Result<(), Error> {
        self.into().check_parameters()
    }

    fn check_utility<U: Utility>(self) -> Result<(), Error> {
        self.into().check_for::<U>()
    }

    fn read_tree<G: Environment>(
        self,
        out: &Outcome<'_, G>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, Error> {
        let NodeKind::Decision(player) = out.root_node().kind() else {
            return Err(Error::NoDecision);
        };
        let reader = self.into();
        reader.check_for::<G::Utility>()?;
        let mut policy = Vec::new();
        let branches = out.revalue_with_priors(reader.interior(), &mut policy)?;
        reader.root().evaluate_root(player, branches, Some(policy))
    }
}

impl TreeProfile {
    /// Combine this profile with one root rule. Select by the backed-up values in the root player's coordinate. A visit rule uses counts instead. The result works with both single trees and [`TreeBackend`]s.
    ///
    /// ```
    /// use arbolearn::root::{Rule, TreeProfile};
    /// use arbolearn::search::TreeReader;
    /// // Improve the root player's future moves while keeping the
    /// // replies in proportion to their observed frequencies.
    /// let reader = TreeProfile::new(Rule::GREEDY, Rule::Visits)
    ///     .with_root(Rule::Boltzmann(0.5));
    /// reader.check_reader()?;
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    #[must_use]
    pub fn with_root(
        self,
        root: impl Into<BranchRule>,
    ) -> TreeSelector<impl Fn(TreeEvidence<1>) -> f64 + Copy, 1> {
        TreeSelector::from_profiles([self], root, |row| {
            let [q] = row.values;
            q
        })
    }
}

/// Rank visited actions from multiple backups on the same tree. The callback receives [`TreeEvidence`] for one action at a time. Its score selects the policy. Q and the value target come from the first backup, preserving all player coordinates. All backups share one traversal.
///
/// ```
/// use arbolearn::{root::{Rule, TreePolicy}, search::{TreeReader, TreeSelector}};
/// let deep = TreePolicy::PREDICTED.interior;
/// let shallow = deep.with_trace_decay(0.);
/// let selector = TreeSelector::new([deep, shallow], Rule::GREEDY, |row| {
///     let [full, initial] = row.values;
///     full + 0.5 * initial
/// });
/// selector.check_reader()?;
/// # Ok::<(), arbolearn::root::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TreeSelector<F, const N: usize> {
    profiles: [TreeProfile; N],
    root: BranchRule,
    relative: bool,
    score: F,
}

impl<F: Fn(TreeEvidence<N>) -> f64, const N: usize> TreeSelector<F, N> {
    /// Supply the value rule first. A prior update at the root uses the original priors. A visit rule uses the original counts.
    #[must_use]
    pub fn new(rules: [TreeRule; N], root: impl Into<BranchRule>, score: F) -> Self {
        Self::from_profiles(rules.map(TreeProfile::from), root, score)
    }

    /// Supply a separate decision rule for other players in every feature column. As in [`Self::new`], the first column supplies the return, and the scorer can use all columns.
    #[must_use]
    pub fn from_profiles(
        profiles: [TreeProfile; N],
        root: impl Into<BranchRule>,
        score: F,
    ) -> Self {
        Self {
            profiles,
            root: root.into(),
            relative: false,
            score,
        }
    }

    /// Subtract each column's maximum over the visited root actions before calling the scorer. A best action has zero in that column.
    /// Other entries are negative regrets. The comparison includes visited actions with zero prior. The root rule still determines which of those actions can receive policy mass.
    ///
    /// This removes a common offset within a column. Use comparable payoff units across the columns. Only `TreeEvidence::values`
    /// changes. Original estimates and all reported Q values retain their units and offsets. The scorer sees the same action order after all visits have been read. This buffers one evidence row per visited action and rejects a non-finite difference.
    ///
    /// For example, choose the action with the smallest maximum regret across a short read and a long read of one tree.
    ///
    /// ```
    /// use arbolearn::{
    ///     root::{Rule, TreeRule},
    ///     search::{TreeReader, TreeSelector},
    /// };
    /// use std::num::NonZeroU32;
    /// let deep = TreeRule::from(Rule::GREEDY);
    /// let shallow = deep.with_horizon(NonZeroU32::MIN);
    /// let robust = TreeSelector::new([deep, shallow], Rule::GREEDY, |e| {
    ///     let [a, b] = e.values;
    ///     a.min(b)
    /// }).relative_to_best();
    /// robust.check_reader()?;
    /// # Ok::<(), arbolearn::root::Error>(())
    /// ```
    #[must_use]
    pub const fn relative_to_best(mut self) -> Self {
        self.relative = true;
        self
    }

    /// Complete profiles in feature order, including the other players.
    #[must_use]
    pub const fn profiles(&self) -> [TreeProfile; N] {
        self.profiles
    }

    /// Score visited actions from a fixed-width backend. The action indices must be strictly increasing. Supply values from [`Self::profiles`] and the search's original recommendation, if any. Exclude masked and unvisited slots before calling this method.
    ///
    /// # Errors
    ///
    /// Reject an invalid player, invalid rules, missing visits, unordered slots, negative priors and non-finite inputs or scores. The first backup supplies Q in every player's coordinate.
    pub fn evaluate_slots<U: Utility>(
        &self,
        player: Player,
        played: Option<usize>,
        slots: impl IntoIterator<Item = RevaluedAction<usize, U, N>>,
    ) -> Result<TreeEvaluation<usize, U>, Error> {
        self.validate_for::<U>()?;
        if player >= U::PLAYERS {
            return Err(Error::NoDecision);
        }
        let mut input = Ranking::new(self);
        let mut previous = None;
        for branch in slots {
            if previous.is_some_and(|a| a >= branch.action) {
                return Err(Error::Dimensions);
            }
            previous = Some(branch.action);
            let evidence = branch.evidence(player, played)?;
            input.push(
                branch.action,
                *branch.values.first().ok_or(Error::Dimensions)?,
                evidence,
            );
        }
        input.finish(player)
    }

    fn validate_for<U: Utility>(&self) -> Result<(), Error> {
        if N == 0 {
            return Err(Error::Dimensions);
        }
        self.root.check_for::<U>()?;
        self.profiles.iter().try_for_each(|r| r.check_for::<U>())
    }
}

impl<F: Fn(TreeEvidence<N>) -> f64, const N: usize> TreeReader for TreeSelector<F, N> {
    fn uses_checked_actions(&self, _: CheckedActions) -> bool {
        true
    }

    fn root_rule(self) -> Option<BranchRule> {
        Some(self.root)
    }

    fn check_reader(self) -> Result<(), Error> {
        if N == 0 {
            return Err(Error::Dimensions);
        }
        self.root.check_parameters()?;
        self.profiles.iter().try_for_each(|r| r.check_parameters())
    }

    fn check_utility<U: Utility>(self) -> Result<(), Error> {
        self.validate_for::<U>()
    }

    fn read_tree<G: Environment>(
        self,
        out: &Outcome<'_, G>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, Error> {
        self.validate_for::<G::Utility>()?;
        let mut input = Ranking::new(&self);
        let player = out.visit_evidence(self.profiles, |action, value, row| {
            input.push(action, value, row);
        })?;
        input.finish(player)
    }
}

// Shared between the streaming search read and independent column stores.
struct Ranking<'a, A, U, F, const N: usize> {
    selector: &'a TreeSelector<F, N>,
    pending: Vec<TreeEvidence<N>>,
    branches: Vec<Branch<A, U>>,
    scores: Vec<f64>,
    priors: Option<Vec<f64>>,
}

impl<'a, A, U: Utility, F: Fn(TreeEvidence<N>) -> f64, const N: usize> Ranking<'a, A, U, F, N> {
    fn new(selector: &'a TreeSelector<F, N>) -> Self {
        Self {
            selector,
            pending: Vec::new(),
            branches: Vec::new(),
            scores: Vec::new(),
            priors: selector.root.uses_priors().then(Vec::new),
        }
    }

    fn push(&mut self, action: A, value: U, row: TreeEvidence<N>) {
        self.branches.push(Branch {
            action,
            visits: row.visits,
            value,
        });
        if let Some(priors) = &mut self.priors {
            priors.push(row.prior);
        }
        if self.selector.relative {
            self.pending.push(row);
        } else {
            self.scores.push((self.selector.score)(row));
        }
    }

    fn finish(self, player: Player) -> Result<TreeEvaluation<A, U>, Error> {
        let Self {
            selector,
            pending,
            branches,
            mut scores,
            priors,
        } = self;
        if branches.is_empty() {
            return Err(Error::NoVisits);
        }
        if selector.relative {
            let mut best = [f64::NEG_INFINITY; N];
            for row in &pending {
                for (peak, x) in best.iter_mut().zip(row.values) {
                    *peak = peak.max(x);
                }
            }
            scores.reserve(pending.len());
            for mut row in pending {
                for (x, peak) in row.values.iter_mut().zip(best) {
                    *x -= peak;
                    if !x.is_finite() {
                        return Err(Error::NonFinite);
                    }
                }
                scores.push((selector.score)(row));
            }
        }
        let root = selector.root;
        let mut policy = vec![0.; branches.len()];
        let (value, cost) =
            root.write_ranked(player, &branches, &scores, priors.as_deref(), &mut policy)?;
        Ok(TreeEvaluation::new(branches, policy, value, cost))
    }
}
