//! Diagnose a completed game or model tree without changing allocation or evaluating new leaves.

use super::{_walk::Weights, Environment, Outcome};
use crate::search::{EdgeView, NodeKind};
use crate::utility::{Backup, Utility};
use std::fmt::{self, Debug};

/// Where the Q of one visited root action comes from. In each player coordinate, `q` equals `reference + predictions + choices + chance` up to rounding. All contributions are signed, discounted, and expressed in the reward units of the root.
///
/// With exact transitions and optimal reference values, `reference` is the optimal Q of the action. In single-agent control `choices` is then at most zero. The remaining terms can have either sign. Other references work too, including a fixed actor's continuation value or a zero baseline.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ActionBreakdown<A, U = f64> {
    pub action: A,
    pub visits: u64,
    /// Q actually reported by the search.
    pub q: U,
    /// Immediate model reward plus discounted reference value of the successor.
    pub reference: U,
    /// Differences between evaluations and reference values, including the expansion of each internal node, horizon cutoffs, and terminal payoffs.
    pub predictions: U,
    /// Changes relative to the reference from decisions taken **after** the first action.
    pub choices: U,
    /// Changes at chance nodes. These cancel for a consistent reference with full probability coverage and matching dynamics.
    pub chance: U,
    /// An alternative backup on this fixed tree. At a decision take the visited continuation with greatest return for its player, breaking ties by first touch. At chance nodes average over covered outcomes. Use the recorded prediction only at leaves.
    pub greedy: U,
    /// Largest absolute reconstruction error over every player, node, and edge below and including this root edge.
    pub max_residual: f64,
}

impl<A, U: Utility> ActionBreakdown<A, U> {
    /// Replay every prediction with its reference value at the original
    /// visits, rewards, discounts and chance weights. This includes the
    /// evaluation used when an internal decision was first expanded.
    /// To keep a proof, terminal or cutoff unchanged, return its stored
    /// value from the [`Outcome::explain`] callback.
    ///
    /// As with [`Self::reconstructed`], inspect `max_residual` for
    /// rounding and check that the sum is representable.
    #[must_use]
    pub fn with_reference_values(&self) -> U {
        self.reference
            .plus_scaled(self.choices, 1.)
            .plus_scaled(self.chance, 1.)
    }

    /// The sum of the reference Q and the three contributions.
    pub fn reconstructed(&self) -> U {
        self.reference
            .plus_scaled(self.predictions, 1.)
            .plus_scaled(self.choices, 1.)
            .plus_scaled(self.chance, 1.)
    }
}

/// An explanation needs reference values in the same coordinates as the tree.
#[derive(Debug, PartialEq)]
pub enum ExplainError<E> {
    /// The caller could not follow a simulated step.
    Reference(E),
    /// Missing child, value, or transition on a visited edge.
    Incomplete,
    /// A reference or a term in the decomposition was outside the finite range.
    NonFinite,
}

impl<E: fmt::Display> fmt::Display for ExplainError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Reference(e) => write!(f, "reference failed at a visited edge ({e})"),
            Self::Incomplete => f.write_str("incomplete tree backup"),
            Self::NonFinite => f.write_str("nonfinite reference or contribution"),
        }
    }
}

impl<E: Debug + fmt::Display> std::error::Error for ExplainError<E> {}

type Rows<A, U, E> = Result<Vec<ActionBreakdown<A, U>>, ExplainError<E>>;
type Reference<S, G> = (
    S,
    Frame<<G as Environment>::Action, <G as Environment>::Utility>,
);

impl<'a, G: Environment> Outcome<'a, G> {
    /// Explain the Q of each visited root edge relative to a reference continuation. The returned order is first touch, including retained visits. A fresh tree with no visits returns an empty vector.
    ///
    /// Supply the initial reference state. On each visited edge `next` receives the corresponding parent state and the stored edge. Return the successor state and its reference value, including afterstates and terminals. The callback can check the stored [backup](EdgeView::backup) against the simulator. It runs once per visited edge up to terminals or proven nodes. No model handles or copies of the root are required.
    ///
    /// The method uses the original rewards, discounts, and visit allocation. It does not ask what the tree would have visited under a different evaluator. A model can include reward shaping or a lambda transformation in its stored edges. Supply reference values in those same units. Inspect [`ActionBreakdown::max_residual`] before interpreting small differences.
    ///
    /// Traversal uses an explicit stack proportional to depth and scans only touched slots. Keyed games also track encountered nodes. Shared nodes, cycles and path terminals return [`ExplainError::Incomplete`].
    ///
    /// # Errors
    ///
    /// Returns [`ExplainError`] for a failed callback, an incomplete visited path, or arithmetic that cannot represent the contributions. The search remains usable.
    pub fn explain<S, E>(
        &self,
        root: &S,
        mut next: impl FnMut(&S, EdgeView<'a, G::Action, G::Utility>) -> Result<(S, G::Utility), E>,
    ) -> Rows<G::Action, G::Utility, E> {
        let mut results = Vec::new();
        self.walk(
            self.root_node().touched_edges().filter(|e| e.visits > 0),
            || ExplainError::Incomplete,
            None,
            None,
            |parent: Option<&Reference<S, G>>, edge, _, _| {
                let state = parent.map_or(root, |p| &p.0);
                let (successor, reference) = next(state, edge).map_err(ExplainError::Reference)?;
                Ok(Some((successor, Frame::new(edge, reference)?)))
            },
            |parent, edge, (_, frame), _| {
                let row = frame.finish()?;
                if let Some((_, parent)) = parent {
                    parent.add(row, edge.prior)?;
                } else {
                    results.push(row);
                }
                Ok(())
            },
        )?;
        Ok(results)
    }
}

#[derive(Clone, Copy)]
struct Frame<A, U> {
    backup: Backup<U>,
    weights: Weights,
    observed: U,
    // Accumulate in child coordinates until finishing the incoming edge.
    row: ActionBreakdown<A, U>,
    best: Option<U>,
}

impl<A: Copy, U: Utility> Frame<A, U> {
    fn new<E>(edge: EdgeView<'_, A, U>, reference: U) -> Result<Self, ExplainError<E>> {
        let node = edge.child.ok_or(ExplainError::Incomplete)?;
        let observed = node.value().ok_or(ExplainError::Incomplete)?;
        let weights = Weights::at(node).ok_or(ExplainError::Incomplete)?;
        let eval = if weights.boundary {
            observed
        } else {
            node.evaluation().unwrap_or(observed)
        };
        let prediction = if weights.prediction == 0. {
            U::zero()
        } else {
            eval.plus_scaled(reference, -1.).scaled(weights.prediction)
        };
        Ok(Self {
            weights,
            backup: edge.backup().ok_or(ExplainError::Incomplete)?,
            observed,
            row: ActionBreakdown {
                action: edge.action,
                visits: edge.visits,
                q: edge.value().ok_or(ExplainError::Incomplete)?,
                reference,
                predictions: prediction,
                choices: U::zero(),
                chance: U::zero(),
                greedy: eval,
                max_residual: 0.,
            },
            best: None,
        })
    }

    fn add<E>(&mut self, child: ActionBreakdown<A, U>, prior: f64) -> Result<(), ExplainError<E>> {
        let row = &mut self.row;
        // The difference between the child's reference Q and this node's baseline is the shaped reward on that edge. Assign it to whichever process chose the edge.
        let change = child.reference.plus_scaled(row.reference, -1.);
        let weight = self.weights.branch(child.visits, prior);
        match self.weights.kind {
            NodeKind::Decision(player) => {
                if self
                    .best
                    .is_none_or(|v| child.greedy.of(player) > v.of(player))
                {
                    self.best = Some(child.greedy);
                }
                row.choices = row.choices.plus_scaled(change, weight);
            }
            NodeKind::Chance => {
                let p = self.weights.probability(prior);
                self.best = Some(
                    self.best
                        .unwrap_or_else(U::zero)
                        .plus_scaled(child.greedy, p),
                );
                row.chance = row.chance.plus_scaled(change, weight);
            }
            _ => return Err(ExplainError::Incomplete),
        };
        row.predictions = row.predictions.plus_scaled(child.predictions, weight);
        row.choices = row.choices.plus_scaled(child.choices, weight);
        row.chance = row.chance.plus_scaled(child.chance, weight);
        row.max_residual = row.max_residual.max(child.max_residual);
        Ok(())
    }

    fn finish<E>(self) -> Result<ActionBreakdown<A, U>, ExplainError<E>> {
        let mut row = self.row;
        row.max_residual = row
            .max_residual
            .max(residual(self.observed, row.reconstructed())?);
        row.reference = self.backup.apply(row.reference);
        row.predictions = row.predictions.scaled(self.backup.discount);
        row.choices = row.choices.scaled(self.backup.discount);
        row.chance = row.chance.scaled(self.backup.discount);
        row.greedy = self.backup.apply(self.best.unwrap_or(row.greedy));
        row.max_residual = row.max_residual.max(residual(row.q, row.reconstructed())?);
        if (0..U::PLAYERS).any(|p| !row.greedy.of(p).is_finite()) {
            return Err(ExplainError::NonFinite);
        }
        Ok(row)
    }
}

fn residual<U: Utility, E>(a: U, b: U) -> Result<f64, ExplainError<E>> {
    let mut max = 0_f64;
    for p in 0..U::PLAYERS {
        let delta = (a.of(p) - b.of(p)).abs();
        if !delta.is_finite() {
            return Err(ExplainError::NonFinite);
        }
        max = max.max(delta);
    }
    Ok(max)
}
