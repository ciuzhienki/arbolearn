//! Training targets need completed values but no variance estimates or full action reports.

mod _checkpoints;
mod _valued;
pub use _checkpoints::{CheckpointVote, Checkpoints};

use super::{Environment, Kind, Outcome, TreeEvaluation, TreeReader, Utility};
use crate::alloc::mixed_value_wide;
use crate::root::{self, Branch, PolicyCost, Target, TrainingTargets, policy_mean};
use crate::search::Pruning;
use crate::utility::ActionEstimate;

type Estimates<A, U> = Vec<(A, ActionEstimate<U>)>;

pub(super) type PricedTargets<A, U> = (TrainingTargets<A, U>, root::PolicyCost);

type Improved<U> = (Vec<f64>, Option<U>, Option<U>);

impl<'a, G: Environment> Outcome<'a, G> {
    pub(in crate::search) fn available_edges(
        &self,
    ) -> impl Iterator<Item = super::EdgeView<'a, G::Action, G::Utility>> + '_ {
        self.root_node()
            .edges()
            .enumerate()
            .filter_map(|(i, edge)| (!self.search.excluded(i as u32)).then_some(edge))
    }

    /// A point mass on [`Self::played_action`], with its Q as the value. Retains legal alternatives at zero mass. For a recommendation without a visit the same completion as [`Self::action_estimate`] applies. Requires a decision with a recommendation.
    #[must_use]
    pub fn recommended_targets(&self) -> Option<TrainingTargets<G::Action, G::Utility>> {
        let node = self.root_node();
        if !matches!(node.kind(), super::NodeKind::Decision(_)) {
            return None;
        }
        let best = self.played_action()?;
        let value = node
            .edge(best)
            .and_then(|e| e.value())
            .or_else(|| self.action_estimate(best).map(|e| e.q))?;
        let policy = self
            .available_edges()
            .map(|e| (e.action, f64::from(e.action == best)))
            .collect();
        Some(TrainingTargets {
            policy,
            value: Some(value),
        })
    }

    /// Computes both targets with one round of pruning and normalization.
    #[must_use]
    pub fn training_targets(&self) -> TrainingTargets<G::Action, G::Utility> {
        let (weights, value, _) = self.improved_values();
        TrainingTargets {
            value,
            policy: self.label_policy(weights),
        }
    }

    fn read_completed(
        &self,
        (policy, value, completion): Improved<G::Utility>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, root::Error> {
        let value = value.ok_or(root::Error::NoDecision)?;
        let completion = completion.ok_or(root::Error::NoDecision)?;
        let mut branches = Vec::with_capacity(policy.len());
        // Preserve zero entries for excluded actions, matching action_estimate.
        branches.extend(self.root_node().edges().map(|e| Branch {
            action: e.action,
            visits: e.visits,
            value: e.value().unwrap_or(completion),
        }));
        Ok(TreeEvaluation::new(
            branches,
            policy,
            value,
            PolicyCost::default(),
        ))
    }

    // One completion applies to every missing action, even outside the
    // positive support. Reuse it for recorded-action estimates.
    fn improved_values(&self) -> Improved<G::Utility> {
        let mut pruning = Pruning::default();
        let weights = self.search.root_policy(&mut pruning);
        let mut completion = None;
        let value = self.estimate_value(&weights, &pruning, |_, q| completion = Some(q));
        (weights, value, completion)
    }

    /// The improved policy over the root actions, the training target of a search.
    /// With UCT as the root rule the reference is uniform over eligible actions.
    /// For a direct update from the model prior, use [`Self::targets_with`]
    /// with [`crate::root::PriorUpdate`].
    #[must_use]
    pub fn improved_policy(&self) -> Vec<(G::Action, f64)> {
        self.label_policy(self.search.improved_root())
    }

    fn label_policy(&self, weights: Vec<f64>) -> Vec<(G::Action, f64)> {
        let s = self.search;
        let actions = s
            .store
            .actions
            .get(s.store.edge_range(s.root))
            .unwrap_or_default();
        actions.iter().copied().zip(weights).collect()
    }

    /// The value under the improved policy in the original units of every player. Missing decision values use the same mixture of evaluation and visited edges as allocation, before rescaling. A chance root averages valued outcomes by probability. A proof of the full expectation or a fallback afterstate estimate applies only if no positive probability was excluded. A conditional policy without a valued outcome gives `None`. A terminal returns its utilities. A coordinate shared by every positive-weight action keeps that exact value. An unevaluated root or an empty policy gives `None`.
    #[must_use]
    pub fn policy_value(&self) -> Option<G::Utility> {
        let root = self.root_node();
        if matches!(
            root.kind(),
            super::NodeKind::Awaiting | super::NodeKind::Terminal
        ) {
            return root.value();
        }
        let mut pruning = Pruning::default();
        let policy = self.search.root_policy(&mut pruning);
        self.target_value(&policy, &pruning)
    }

    /// One action under the improved policy. A missing Q uses exactly the completion used by [`Self::policy_value`]. The probability is that of the target policy. Playing the recommendation can have a different probability.
    ///
    /// Returns `None` outside decision roots, with an empty policy or for an unknown action. Known actions outside the target's support have zero probability.
    #[must_use]
    pub fn action_estimate(&self, action: G::Action) -> Option<ActionEstimate<G::Utility>> {
        if !matches!(self.root_node().kind(), super::NodeKind::Decision(_)) {
            return None;
        }
        let edge = self.search.root_edge(action)?;
        let mut pruning = Pruning::default();
        let policy = self.search.root_policy(&mut pruning);
        let probability =
            root::Selection::Sample.probability(policy.iter().copied(), edge as usize)?;
        let mut selected = None;
        let value = self.estimate_value(&policy, &pruning, |known, missing| {
            selected = Some(
                known
                    .binary_search_by_key(&edge, |b| b.action)
                    .ok()
                    .and_then(|i| known.get(i))
                    .map_or(missing, |b| b.value),
            );
        })?;
        Some(ActionEstimate {
            value,
            q: selected?,
            probability,
        })
    }

    /// Read every available decision action, including those with zero probability. The probability, Q and baseline agree with [`Self::action_estimate`]. Compute the improved distribution and completion just once. Excluded slots are omitted. Returns `None` when no decision policy is available.
    #[must_use]
    pub fn action_estimates(&self) -> Option<Estimates<G::Action, G::Utility>> {
        let node = self.root_node();
        if !matches!(node.kind(), super::NodeKind::Decision(_)) {
            return None;
        }
        let (policy, value, completion) = self.improved_values();
        let (value, completion) = (value?, completion?);
        let scale = crate::rng::WeightScale::new(policy.iter().copied())?;
        Some(
            node.edges()
                .zip(policy)
                .enumerate()
                .filter_map(|(i, (edge, weight))| {
                    if self.search.excluded(i as u32) {
                        return None;
                    }
                    Some((
                        edge.action,
                        ActionEstimate {
                            value,
                            q: edge.value().unwrap_or(completion),
                            probability: scale.probability(weight),
                        },
                    ))
                })
                .collect(),
        )
    }

    fn target_value(&self, policy: &[f64], pruning: &Pruning) -> Option<G::Utility> {
        self.estimate_value(policy, pruning, |_, _| {})
    }

    fn estimate_value(
        &self,
        policy: &[f64],
        pruning: &Pruning,
        report: impl FnOnce(&[Branch<u32, G::Utility>], G::Utility),
    ) -> Option<G::Utility> {
        let s = self.search;
        let root = s.store.node(s.root)?;
        match root.kind {
            Kind::Terminal => return Some(root.eval),
            Kind::Awaiting => return None,
            Kind::Decision | Kind::Chance => {}
        }
        if !policy.iter().any(|&p| p > 0.0) {
            return None;
        }
        if root.kind == Kind::Chance {
            let conditional = s.conditioned_chance(root.len);
            if !conditional && s.store.exact(s.root) {
                return Some(self.value());
            }
            let known = self.known_values::<true>()?;
            let weighted = known
                .iter()
                .filter_map(|b| Some((*policy.get(b.action as usize)?, b.value)));
            return crate::root::conditional_mean(weighted)
                .or_else(|| if conditional { None } else { self.evaluation() });
        }
        let known = self.known_values::<false>()?;
        let uniform = s.uniform_readout();
        let missing = G::Utility::from_coordinates(|p| {
            let edges = known.iter().filter_map(|b| {
                let e = b.action;
                if s.excluded(e) || pruning.pruned.binary_search(&e).is_ok() {
                    return None;
                }
                let prior = uniform.unwrap_or_else(|| s.store.prior(s.root, e));
                Some((prior, b.visits, b.value.of(p)))
            });
            mixed_value_wide(root.eval.of(p), edges)
        });
        report(&known, missing);
        let mut values = known.iter().copied().peekable();
        Some(policy_mean((0..).zip(policy).map(move |(e, &p)| {
            let q = values
                .next_if(|b| b.action == e)
                .map_or(missing, |b| b.value);
            (p, q)
        })))
    }
}

// Read the existing root with no change to interior returns or visits.
// A TreeReadout instead recomputes the action values below the root.
impl TreeReader for Target {
    fn uses_checked_actions(&self, _: super::CheckedActions) -> bool {
        true
    }

    fn root_rule(self) -> Option<root::BranchRule> {
        self.branch_rule()
    }

    fn check_reader(self) -> Result<(), root::Error> {
        self.check_parameters()
    }

    fn check_utility<U: Utility>(self) -> Result<(), root::Error> {
        self.check_for::<U>()
    }

    fn read_tree<G: Environment>(
        self,
        out: &Outcome<'_, G>,
    ) -> Result<TreeEvaluation<G::Action, G::Utility>, root::Error> {
        let node = out.root_node();
        let super::NodeKind::Decision(player) = node.kind() else {
            return Err(root::Error::NoDecision);
        };
        match self {
            Self::Weighted(rule) => out.read_valued(player, rule.into()),
            Self::Prior(update) => out.read_valued(player, update.into()),
            Self::Improved => out.read_completed(out.improved_values()),
            Self::Recommended => {
                let best = out.played_action().ok_or(root::Error::NoDecision)?;
                let mut branches = Vec::with_capacity(node.edge_count());
                let mut policy = Vec::with_capacity(node.edge_count());
                let mut completion = None;
                let mut value = None;
                for edge in out.available_edges() {
                    let action = edge.action;
                    let q = if let Some(q) = edge.value().or(completion) {
                        q
                    } else {
                        let q = out
                            .action_estimate(action)
                            .ok_or(root::Error::NoDecision)?
                            .q;
                        completion = Some(q);
                        q
                    };
                    if action == best {
                        value = Some(q);
                    }
                    policy.push(f64::from(action == best));
                    branches.push(Branch {
                        action,
                        value: q,
                        visits: edge.visits,
                    });
                }
                Ok(TreeEvaluation::new(
                    branches,
                    policy,
                    value.ok_or(root::Error::NoDecision)?,
                    PolicyCost::default(),
                ))
            }
        }
    }
}
