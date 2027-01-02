//! Diagnose changes in a backed-up action value without allocating another search.

#[cfg(test)]
mod _tests;

use super::_walk::Weights;
use super::{EdgeView, NodeKind, Outcome};
use crate::game::{Game, Player, Step, Utility};
use crate::utility::Backup;

/// Signed contributions to one action value, all in the requested player's units.
/// Each descendant carries its backup weight and every discount on the path.
/// See [`Outcome::value_breakdown`] for the assumptions behind these terms.
#[derive(Clone, Debug, PartialEq)]
pub struct ValueBreakdown {
    /// Backed-up Q of the selected root edge.
    pub estimate: f64,
    /// Immediate reward plus discounted reference value of its successor.
    pub reference: f64,
    /// Contribution of raw predictions minus reference values, including internal nodes.
    pub prediction: f64,
    /// Contribution of the subsequent decisions by each player. For a minimax reference in a two-player zero-sum game the opponent's deviations help the root player.
    pub decisions: Vec<f64>,
    /// Difference between the probability-weighted reference of observed outcomes and the reference supplied for their chance node.
    pub chance: f64,
    /// True terminals and proven continuations minus the reference supplied for them.
    pub boundary: f64,
    /// Number of distinct successor nodes inspected.
    pub nodes: usize,
}

impl ValueBreakdown {
    /// Difference left after accounting for the contributions. Expect rounding error on a plain tree. Clamping or cached values in a graph can also change the reported Q.
    #[must_use]
    pub fn residual(&self) -> f64 {
        self.estimate
            - (self.reference
                + self.prediction
                + self.decisions.iter().sum::<f64>()
                + self.chance
                + self.boundary)
    }
}

fn payment<A: Copy, U: Utility>(edge: EdgeView<'_, A, U>, player: Player) -> Option<Backup<f64>> {
    let step = edge.backup()?;
    Some(Backup {
        reward: step.reward.of(player),
        discount: step.discount,
    })
}

struct Path<G> {
    state: G,
    baseline: f64,
    weight: f64,
    fractions: Weights,
}

impl<G: Game> Outcome<'_, G> {
    /// Explain the estimate of a visited action relative to a supplied state value.
    ///
    /// `reference` sees replayed states after the action and returns a finite value in the fixed `player`'s coordinates, including at terminals. Each later decision counts its prediction once. Branches count their completed visits. The gap
    /// `reward + discount * reference(child) - reference(parent)` is attributed to the player who selected that move. Chance outcomes use their probability over the valued mass. Inspect [`ValueBreakdown::residual`] before interpreting a result.
    ///
    /// This is a read-only accounting of the tree that was searched. Replacing a leaf evaluator can also change the visits, so such an experiment needs a fresh search.
    ///
    /// Returns `None` for a missing or excluded edge, invalid player, unavailable or non-finite reference, non-finite totals, or when the continuation cannot be unfolded as a tree of linked visits (shared nodes, cycles, path terminals).
    /// Work is linear in the visited subtree plus the root action lookup. The traversal uses an explicit stack and never calls the search evaluator.
    pub fn value_breakdown(
        &self,
        action: G::Action,
        player: Player,
        mut reference: impl FnMut(&G) -> Option<f64>,
    ) -> Option<ValueBreakdown> {
        if player >= G::Utility::PLAYERS {
            return None;
        }
        let first = self.available_edges().find(|edge| edge.action == action)?;
        let mut result = ValueBreakdown {
            estimate: first.value()?.of(player),
            reference: 0.,
            prediction: 0.,
            decisions: vec![0.; G::Utility::PLAYERS as usize],
            chance: 0.,
            boundary: 0.,
            nodes: 0,
        };
        self.walk(
            std::iter::once(first),
            || (),
            None,
            None,
            |parent: Option<&Path<G>>, edge, node, _| {
                let step = payment(edge, player).ok_or(())?;
                let parent_state = parent.map_or(&self.search.root_state, |p| &p.state);
                let mut state = parent_state.clone();
                let baseline = if step.discount == 0. {
                    0.
                } else {
                    if !matches!(state.try_play(edge.action), Step::Legal) {
                        return Err(());
                    }
                    reference(&state).filter(|v| v.is_finite()).ok_or(())?
                };
                let amount = if let Some(p) = parent {
                    let w = p.weight * p.fractions.branch(edge.visits, edge.prior);
                    let gap = w * step.td_error(p.baseline, baseline);
                    match p.fractions.kind {
                        NodeKind::Decision(mover) => {
                            *result.decisions.get_mut(mover as usize).ok_or(())? += gap
                        }
                        NodeKind::Chance => result.chance += gap,
                        _ => return Err(()),
                    }
                    w
                } else {
                    result.reference = step.apply(baseline);
                    1.
                };
                let weight = amount * step.discount;
                if weight == 0. {
                    return Ok(None);
                }
                let fractions = Weights::at(node).ok_or(())?;
                result.nodes += 1;
                if fractions.boundary {
                    result.boundary += weight * (node.value().ok_or(())?.of(player) - baseline);
                    return Ok(None);
                }
                if let Some(value) = node.evaluation() {
                    result.prediction +=
                        weight * fractions.prediction * (value.of(player) - baseline);
                }
                Ok(Some(Path {
                    state,
                    baseline,
                    weight,
                    fractions,
                }))
            },
            |_, _, _, _| Ok(()),
        )
        .ok()?;
        result.residual().is_finite().then_some(result)
    }
}
