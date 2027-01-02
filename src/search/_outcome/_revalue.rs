//! Compute policies on a fixed game or model tree, independently of its search allocation.

use super::{Environment, Outcome};
use crate::root::{self, Branch, ChanceBackup, Error, TrainingTargets, TreeReadout, TreeRule};
use crate::search::{EdgeView, NodeKind, NodeView};
use crate::utility::{ActionEstimate, Continuation, Utility};

mod _backups;
mod _chance;
mod _horizon;
mod _many;
mod _reader;
pub use crate::root::TreeEvaluation;
pub use _many::RevaluedAction;
pub use _reader::{TreeBackend, TreeEvidence, TreeProgram, TreeReader, TreeSelector};

type Branches<A, U> = Result<Vec<Branch<A, U>>, Error>;

impl<'a, G: Environment> Outcome<'a, G> {
    /// Back up the visited tree again, applying `rule` at every **interior decision**. Returns the valued root actions in root edge order and their original visit counts. Pass them to [`root::Rule::targets`] to choose a separate root policy. No further model calls, allocations of visits or changes to the tree are made.
    ///
    /// Supply a [`root::Rule`] to weight visited interior actions. An expanded decision uses its acting player's coordinate to select a policy, then backs up every player's value. An unexpanded leaf keeps its prediction or final payoff. Chance probabilities are normalized over the visited outcomes and any proven outcomes retained across a statistics reset.
    ///
    /// Supply a [`TreeRule`] to control incomplete nodes. With [`ChanceBackup::Predicted`], a valued outcome contributes `p * (new_q - initial_q)` on top of the afterstate prediction. This preserves the original contribution of unseen outcomes when the prediction equals the expected one-step backup. With [`TreeRule::keep_prediction`], a partially explored decision can keep a better initial estimate. Both options can preserve biased predictions. Once coverage is complete the direct backup ignores these options.
    ///
    /// A [prior update](root::PriorUpdate) uses the acting player's original priors and
    /// revalued Q at every expanded decision. Each decision needs at least one visited
    /// action with positive prior. The update leaves chance probabilities unchanged.
    ///
    /// With [`TreeRule::with_horizon`], use the original prediction after
    /// the requested number of transitions. This limits the read itself.
    /// A shorter search could allocate different visits and find other proofs.
    ///
    /// At each expanded decision, [trace decay](TreeRule::trace_decay) mixes that backup with the original prediction. This reads the same tree without changing its allocation. A chance afterstate adds no decay. The default of one preserves the full backup.
    ///
    /// # Errors
    ///
    /// Requires finite backups, a valid rule at each expanded decision and at least one visited available action at a decision root.
    /// Proven nodes retain their exact value. A childless edge with only terminal visits keeps its stored Q, including the incoming reward and discount. Repeated nodes and edges mixing path returns with a linked child cannot be replayed as trees. These return [`Error::NoDecision`], as does requesting [`ChanceBackup::Predicted`] at an incomplete chance node without an afterstate prediction. Unvisited actions are omitted.
    pub fn revalue(&self, rule: impl Into<TreeRule>) -> Branches<G::Action, G::Utility> {
        self.revalue_with_priors(rule, &mut Vec::new())
    }

    /// As [`Self::revalue`], also returning the search priors in branch
    /// order. Reuse the supplied buffer for intermediate policy weights.
    /// On success its entries correspond exactly to the returned branches.
    /// The buffer is cleared on failure.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue`].
    pub fn revalue_with_priors(
        &self,
        rule: impl Into<TreeRule>,
        weights: &mut Vec<f64>,
    ) -> Branches<G::Action, G::Utility> {
        weights.clear();
        let rule = rule.into();
        if !matches!(self.root_node().kind(), NodeKind::Decision(_)) {
            return Err(Error::NoDecision);
        }
        rule.check_for::<G::Utility>()?;
        // A postorder stack parallel to the fold's values. Reuse the priors
        // as output space for the choice weights at each decision.
        let mut scratch = Vec::new();
        let result = self.fold_edges_until(rule.horizon, |edge, children, depth| {
            let offset = weights
                .len()
                .checked_sub(children.len())
                .ok_or(Error::Dimensions)?;
            let local = weights.get_mut(offset..).ok_or(Error::Dimensions)?;
            let value = reduce(edge, children, local, rule, depth, None, &mut scratch)?;
            weights.truncate(offset);
            weights.push(edge.prior);
            Ok(value)
        });
        if result.is_err() {
            weights.clear();
        } else if self.search.root_uniform && self.search.root_support_len() > 0 {
            // The root mask removed all positive priors. Match allocation and
            // training without changing probabilities anywhere below the root.
            weights.fill(1. / self.search.root_support_len() as f64);
        }
        result
    }

    /// Compute training labels for the stored root with [`root::Target`]
    /// or back up visited branches again with [`root::TreePolicy`],
    /// [`TreeReadout::prior`] or [`TreeSelector`]. Keep zero probabilities.
    /// The improved and recommended targets can include unvisited actions.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue`] and the chosen root rule. Prior weighting
    /// needs at least one positive prior on the visited support.
    pub fn tree_targets(
        &self,
        policy: impl TreeReader,
    ) -> Result<TrainingTargets<G::Action, G::Utility>, Error> {
        self.tree_targets_with_cost(policy)
            .map(|(targets, _)| targets)
    }

    /// Keep the root charge separate for a second critic. Interior charges
    /// already contribute to the branch values used for selection.
    ///
    /// # Errors
    ///
    /// As for [`Self::tree_targets`].
    pub fn tree_targets_with_cost(
        &self,
        policy: impl TreeReader,
    ) -> Result<super::_target::PricedTargets<G::Action, G::Utility>, Error> {
        let row = self.evaluate_tree(policy)?;
        Ok((row.targets(), row.cost()))
    }

    /// Evaluate a retained tree once for any number of action queries.
    /// The result owns the reader's root branches, weights and value.
    /// It remains valid after the next search changes the tree.
    /// Custom readers must preserve root edge order and give excluded
    /// actions zero probability. Invalid rows fail before play or replay.
    ///
    /// # Errors
    ///
    /// As for [`Self::tree_targets`].
    pub fn evaluate_tree(
        &self,
        policy: impl TreeReader,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, Error> {
        let checked = policy.uses_checked_actions(super::CheckedActions);
        let row = policy.read_tree(self)?;
        if !checked {
            self.check_reader_actions(&row)?;
        }
        Ok(row)
    }

    /// Estimate a recorded action under the same policy as [`Self::tree_targets`].
    /// Both Q and the baseline use the same reader. Pass `None` at a
    /// bootstrap state. No policy or statistics are written to the tree.
    ///
    /// # Errors
    ///
    /// Same errors as [`Self::tree_targets`]. A requested action outside the
    /// reader's support returns [`Error::NoVisits`].
    pub fn tree_estimate(
        &self,
        policy: impl TreeReader,
        action: Option<G::Action>,
    ) -> Result<ActionEstimate<G::Utility>, Error> {
        self.tree_estimate_and_cost(policy, action).map(|v| v.0)
    }

    /// Also keep the root regularizer for state traces. Interior costs
    /// already belong to the selected Q. A state-only query reports
    /// the same cost. A bootstrap uses its value without a new charge.
    ///
    /// # Errors
    ///
    /// As [`Self::tree_estimate`].
    pub fn tree_estimate_and_cost(
        &self,
        policy: impl TreeReader,
        action: Option<G::Action>,
    ) -> Result<(ActionEstimate<G::Utility>, root::PolicyCost), Error> {
        let row = self.evaluate_tree(policy)?;
        Ok((row.estimate(action)?, row.cost()))
    }

    /// Apply a custom backup to the visited tree without changing its statistics.
    ///
    /// The callback receives the incoming edge, its child node and the completed
    /// summaries of that node's visited children in first-touch order. Return a
    /// summary for the incoming edge. It may be a utility, a likelihood or any
    /// other type. To include a transition's reward and discount, explicitly
    /// apply [`EdgeView::backup`]. A proof ends traversal at that node.
    ///
    /// Returns one [`Branch`] per visited, available root action in stored order.
    /// Each branch keeps its original visit count. The walk is iterative, uses
    /// one scratch vector for all sibling sets and makes no new model queries.
    /// The callback runs once per visited edge, including leaves. It never runs
    /// on the root itself. It can fail after processing an earlier subtree.
    ///
    /// # Errors
    ///
    /// Propagates the callback error. Converts [`Error::NoDecision`] for a
    /// non-decision root, a repeated node or a path-specific terminal return,
    /// and [`Error::NoVisits`] when the root has no eligible completed visits.
    pub fn try_fold_branches<T, E: From<Error>>(
        &self,
        mut reduce: impl FnMut(
            EdgeView<'a, G::Action, G::Utility>,
            NodeView<'a, G::Action, G::Utility>,
            &[Branch<G::Action, T>],
        ) -> Result<T, E>,
    ) -> Result<Vec<Branch<G::Action, T>>, E> {
        self.try_fold_edges(|edge, children| {
            reduce(edge, edge.child.ok_or(Error::NoDecision)?, children)
        })
    }

    /// As [`Self::try_fold_branches`], also allowing a terminal edge with
    /// no linked child. In that case `edge.child` is `None`, the child
    /// summaries are empty, and [`EdgeView::value`] is the entire return
    /// including this action's reward and discount. Never apply them twice.
    ///
    /// # Errors
    ///
    /// As for [`Self::try_fold_branches`], except that childless terminals
    /// with all visits accounted for are allowed. A path-dependent terminal
    /// sharing an edge with a linked child still returns [`Error::NoDecision`].
    pub fn try_fold_edges<T, E: From<Error>>(
        &self,
        mut reduce: impl FnMut(
            EdgeView<'a, G::Action, G::Utility>,
            &[Branch<G::Action, T>],
        ) -> Result<T, E>,
    ) -> Result<Vec<Branch<G::Action, T>>, E> {
        self.fold_edges_until(None, |edge, children, _| reduce(edge, children))
    }

    fn fold_edges_until<T, E: From<Error>>(
        &self,
        horizon: Option<std::num::NonZeroU32>,
        mut reduce: impl FnMut(
            EdgeView<'a, G::Action, G::Utility>,
            &[Branch<G::Action, T>],
            usize,
        ) -> Result<T, E>,
    ) -> Result<Vec<Branch<G::Action, T>>, E> {
        if !matches!(self.root_node().kind(), NodeKind::Decision(_)) {
            return Err(Error::NoDecision.into());
        }
        let mut branches = Vec::new();
        self.postorder(horizon, false, |edge, count, depth, _| {
            let offset = branches.len().checked_sub(count).ok_or(Error::Dimensions)?;
            let children = branches.get(offset..).ok_or(Error::Dimensions)?;
            let value = reduce(edge, children, depth)?;
            branches.truncate(offset);
            branches.push(Branch {
                action: edge.action,
                visits: edge.visits,
                value,
            });
            Ok::<_, E>(())
        })?;
        Ok(branches)
    }

    // Count completed children while walking available edges. Both
    // single and multi-rule readers use the same postorder, cycle
    // rejection, proof boundaries and root exclusions.
    fn postorder<E: From<Error>>(
        &self,
        horizon: Option<std::num::NonZeroU32>,
        mixed_limits: bool,
        mut visit: impl FnMut(EdgeView<'a, G::Action, G::Utility>, usize, usize, usize) -> Result<(), E>,
    ) -> Result<(), E> {
        #[derive(Default)]
        struct Frame {
            // Every completed child has a distinct slot in Node::edges
            // (u32). All read horizons also fit in u32.
            children: u32,
            prediction: u32,
        }
        let mut roots = self.available_edges().filter(|e| e.visits > 0).peekable();
        if roots.peek().is_none() {
            return Err(Error::NoVisits.into());
        }
        self.walk(
            roots,
            || E::from(Error::NoDecision),
            Some(Frame::default),
            horizon,
            |parent, _, node, depth| {
                let prediction = if !mixed_limits {
                    0
                } else if node.evaluation().is_some() {
                    // Beyond the largest representable cutoff every
                    // limited column already treats this node as a leaf.
                    u32::try_from(depth).unwrap_or(u32::MAX)
                } else {
                    parent.map_or(0, |p| p.prediction)
                };
                Ok(Some(Frame {
                    children: 0,
                    prediction,
                }))
            },
            |parent, edge, frame, depth| {
                // A column may already have stopped at an ancestor. A
                // chance state with no prediction cannot stop that column.
                let mut prediction = 0;
                if let Some(p) = parent {
                    p.children += 1;
                    prediction = p.prediction;
                }
                visit(edge, frame.children as usize, depth, prediction as usize)?;
                Ok(())
            },
        )
    }
}

// Scale a trace by the mass assigned to visited children. Priors on
// stored decision edges are f32. Accumulate the two groups separately
// and apply the smaller coefficient directly, even when adding a tiny
// unvisited prior to a large one rounds the total to the visited mass.
fn trace<A: Copy, U: Utility>(node: NodeView<'_, A, U>, decay: f64) -> (f64, bool) {
    let mut seen = 0.;
    let mut missing = 0.;
    for edge in node.edges() {
        if edge.visits > 0 {
            seen += edge.prior;
        } else {
            missing += edge.prior;
        }
    }
    if missing == 0. {
        return (decay, false);
    }
    let total = seen + missing;
    let forward = decay * (seen / total);
    if forward > 0.5 {
        ((missing + (1. - decay) * seen) / total, true)
    } else {
        (forward, false)
    }
}

fn reduce<A: Copy, U: Utility>(
    edge: EdgeView<'_, A, U>,
    children: &[Branch<A, U>],
    weights: &mut [f64],
    rule: TreeRule,
    depth: usize,
    replacement: Option<U>,
    scratch: &mut Vec<f64>,
) -> Result<U, Error> {
    let Some(node) = edge.child else {
        let q = edge.value().ok_or(Error::NoDecision)?;
        return root::finite(q).then_some(q).ok_or(Error::NonFinite);
    };
    let boundary = rule.horizon.is_some_and(|h| depth >= h.get() as usize);
    let continuation = if rule.empirical_backup || (boundary && children.is_empty()) {
        let [q] =
            _horizon::continuations(node, children, weights, replacement, std::array::from_ref)?;
        q
    } else if children.is_empty() {
        if let Some(v) = replacement {
            node.constrain(v)
        } else {
            node.value().ok_or(Error::NoDecision)?
        }
    } else {
        match node.kind() {
            NodeKind::Decision(player) => {
                let guard = |mean, policy: &[f64]| {
                    let supported = children
                        .iter()
                        .zip(policy)
                        .filter_map(|(b, &w)| (w > 0.).then_some(b.value));
                    node.guard_average(mean, supported)
                };
                let (backed, _) = rule
                    .decision
                    .price_with(player, children, weights, scratch, guard)?;
                let partial = (rule.keep_prediction || rule.prior_coverage)
                    && children.len() < node.edge_count();
                let keep = rule.keep_prediction && partial;
                let (weight, reversed) = if rule.prior_coverage && partial {
                    trace(node, rule.trace_decay)
                } else {
                    (rule.trace_decay, false)
                };
                if !keep && !reversed && weight == 1. {
                    backed
                } else {
                    let predicted = replacement
                        .or_else(|| node.evaluation())
                        .ok_or(Error::NoDecision)?;
                    if keep && predicted.of(player) > backed.of(player) {
                        predicted
                    } else if reversed {
                        crate::utility::interpolate(backed, predicted, weight)
                    } else {
                        crate::utility::interpolate(predicted, backed, weight)
                    }
                }
            }
            NodeKind::Chance => {
                // A chance node without an afterstate evaluation must
                // traverse its outcomes to reach the boundary. There is
                // no prediction from which to complete unseen mass here.
                let chance = if boundary {
                    ChanceBackup::Observed
                } else {
                    rule.chance
                };
                _chance::backup(node, children, weights, chance)?
            }
            _ => return Err(Error::NoDecision),
        }
    };
    let value = edge.backup().ok_or(Error::NoDecision)?.apply(continuation);
    if !root::finite(value) {
        return Err(Error::NonFinite);
    }
    Ok(value)
}

// Iterate in the same order as the traversal. Read the frozen predictions only for incomplete chance nodes, keeping the existing path scratch space unchanged.
fn adjusted<U: Utility, I>(prediction: U, terms: impl Fn() -> I) -> Result<U, Error>
where
    I: Iterator<Item = Result<(f64, U, U), Error>>,
{
    let corrected = |scale: f64| {
        let mut total = Continuation::new(prediction).scale(scale);
        for term in terms() {
            let (probability, revised, prior) = term?;
            if revised != prior {
                // Subtract before weighting. An unchanged player's coordinate stays exactly zero even when another coordinate requires a correction.
                let delta = Continuation::new(revised)
                    .scale(scale)
                    .plus(Continuation::new(prior).scale(-scale));
                total = total.plus(delta.scale(probability));
            }
        }
        Ok::<_, Error>(total.scale(1. / scale).value())
    };
    let value = corrected(1.)?;
    if root::finite(value) {
        return Ok(value);
    }
    // The running total can reach three times the largest input before cancellation.
    let scaled = corrected(0.25)?;
    if !root::finite(scaled) {
        return Err(Error::NonFinite);
    }
    Ok(U::from_coordinates(|p| {
        if value.of(p).is_finite() {
            value.of(p)
        } else {
            scaled.of(p)
        }
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utility::GeneralSum;

    #[test]
    fn scale_only_the_coordinates_that_need_an_overflow_retry() {
        let m = f64::MAX;
        let tiny = f64::from_bits(1);
        let prediction = GeneralSum([0., tiny, 1.]);
        let value = adjusted(prediction, || {
            std::iter::once(Ok((0.25, GeneralSum([m, m, 3.]), GeneralSum([-m, m, -1.]))))
        })
        .unwrap();
        assert_eq!(value, GeneralSum([m * 0.5, tiny, 2.]));
        assert_eq!(
            adjusted(m, || std::iter::once(Ok((0.75, m, -m)))),
            Err(Error::NonFinite)
        );
    }

    #[test]
    fn tiny_probabilities_and_opposing_changes_preserve_small_signals() {
        let probability = f64::from_bits(1);
        let value = adjusted(0., || std::iter::once(Ok((probability, f64::MAX, 0.)))).unwrap();
        assert_eq!(value, probability * f64::MAX);
        let large = 1e120;
        let changes = [(0.25, large, 0.), (0.25, -large, 1.)];
        assert_eq!(adjusted(1., || changes.into_iter().map(Ok)).unwrap(), 0.75);
    }
}
