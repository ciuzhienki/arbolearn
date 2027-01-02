//! Extend a deterministic model tree to check a short survival objective.
//! Reuse observed decisions and confirm ambiguous boundaries with the
//! underlying simulator. The search statistics remain unchanged.

use crate::model::ModelSearch;
use crate::rl::{Discrete, End, Step};
use crate::search::{EdgeView, NodeKind, NodeView};
use std::{fmt, num::NonZeroU32};

/// A statement about a particular first action and its continuations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Survival {
    /// At least one sequence remains active after the requested number of steps.
    Open,
    /// Every sequence terminates. The longest takes this many steps,
    /// including the first action and the terminating edge.
    Forced(u32),
    /// The query was skipped or stopped before reaching a conclusion.
    Unknown,
}

/// Review an action on a deterministic single-agent model tree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurvivalCheck<A> {
    /// Use the recommendation unless the other action demonstrably lasts longer.
    pub action: A,
    /// Evidence about the original recommendation at the requested horizon.
    pub recommended: Survival,
    /// When forced, test the alternative actions through the longest
    /// lifetime of the recommendation. For several alternatives report
    /// `Open` if any survives, `Forced` with the longest lifetime if all
    /// fail, and `Unknown` otherwise or when the check was skipped.
    pub alternative: Survival,
    /// Additional simulator calls across both checks.
    pub calls: u32,
    /// Stored decision transitions read in place of a simulator call.
    pub reused: u64,
}

/// An invalid tree, unrecognized action or unsuccessful simulator call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SurvivalError<E> {
    Tree,
    Action,
    Simulation(E),
}

impl<E: fmt::Display> fmt::Display for SurvivalError<E> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Tree => {
                f.write_str("expected a drained deterministic decision tree with legal actions")
            }
            Self::Action => f.write_str("both actions must be allowed at the root"),
            Self::Simulation(e) => write!(f, "survival simulation failed ({e})"),
        }
    }
}

impl<E: std::error::Error + 'static> std::error::Error for SurvivalError<E> {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Simulation(e) => Some(e),
            _ => None,
        }
    }
}

/// A bounded second check for tasks where termination is undesirable.
/// This is a readout. It never marks any node solved or changes training
/// targets. All evidence is conditional on the supplied model.
#[derive(Clone, Copy, Debug)]
pub struct SurvivalGuard {
    /// Count the root action as the first step.
    pub horizon: NonZeroU32,
    /// Maximum extra transitions per comparison, shared between actions.
    pub budget: u32,
}

enum Work<'a, S, A> {
    Stored(&'a S, EdgeView<'a, A, f64>),
    Frontier(Discrete<S, A>),
}

// Keep the most visited continuation at the top of the work stack.
// Retain zero-visit alternatives, including those with zero prior.
fn push_stored<'a, S: Clone, A: Copy + Eq + fmt::Debug>(
    pending: &mut Vec<(u32, Work<'a, S, A>)>,
    tree: &'a ModelSearch<S, A, f64>,
    node: NodeView<'a, A, f64>,
    depth: u32,
) -> Option<()> {
    let state = tree.node_handle(node)?;
    let mut best = None;
    let mut visits = 0;
    for edge in node.edges() {
        if best.is_none() || edge.visits > visits {
            visits = edge.visits;
            best = Some(pending.len());
        }
        pending.push((depth, Work::Stored(state, edge)));
    }
    let best = best?;
    let last = pending.len() - 1;
    pending.swap(best, last);
    Some(())
}

impl SurvivalGuard {
    /// Veto a short forced failure only after witnessing a longer path
    /// for `alternative`. Ties and inconclusive checks keep the original
    /// choice. A truncated or untested branch cannot prove failure.
    /// A surviving sibling still proves survival. Equal actions require
    /// no simulation.
    ///
    /// Use the same deterministic dynamics, state handles and complete
    /// legal menus as in `tree`. Omitting actions inside the tree (for
    /// example by retaining only the highest priors) can give a false
    /// proof of failure. Every terminal must be a failure. For a
    /// learned model a witness can fail in the real environment. The test
    /// ignores rewards and discounts. A horizon bootstrap, zero discount
    /// or positive-discount timeout can look terminal in a stored tree,
    /// so only *continuing decisions* are reused. Fresh continuations are
    /// tried in simulator order. Put a promising action first to find an
    /// open path early. Ruling out all continuations can take exponential
    /// work. Limit this cost with [`Self::budget`].
    ///
    /// # Errors
    ///
    /// Requires a drained tree with a decision root, two legal actions
    /// and successful simulator calls. Chance nodes and empty continuing
    /// menus encountered during the check are invalid.
    pub fn compare<S: Clone, A: Copy + Eq + fmt::Debug, E>(
        self,
        tree: &ModelSearch<S, A, f64>,
        recommended: A,
        alternative: A,
        step: impl FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
    ) -> Result<SurvivalCheck<A>, SurvivalError<E>> {
        self.verify(tree, recommended, Some(alternative), step, None)
    }

    /// Also return a continuation certifying a change. An empty path
    /// means the proposal stood. Otherwise the first action is the new
    /// choice and the last step still leaves the model active. Replanning
    /// at the next state can abandon this path and lose the advantage.
    ///
    /// # Errors
    ///
    /// The same failures as [`Self::compare`].
    pub fn compare_with_witness<S: Clone, A: Copy + Eq + fmt::Debug, E>(
        self,
        tree: &ModelSearch<S, A, f64>,
        recommended: A,
        alternative: A,
        step: impl FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
    ) -> Result<(SurvivalCheck<A>, Vec<A>), SurvivalError<E>> {
        let mut path = Vec::new();
        let check = self.verify(tree, recommended, Some(alternative), step, Some(&mut path))?;
        Ok((check, path))
    }

    /// Check all allowed alternatives in stored root order. Return the first
    /// provably longer path, including its root action, or the unchanged
    /// recommendation and an empty path. One call budget covers the whole
    /// menu. The proof about the proposed action is computed at most once.
    /// A single allowed action needs no check.
    ///
    /// # Errors
    ///
    /// The same requirements on the model, tree and legal actions as
    /// [`Self::compare`] apply.
    pub fn compare_all<S: Clone, A: Copy + Eq + fmt::Debug, E>(
        self,
        tree: &ModelSearch<S, A, f64>,
        recommended: A,
        step: impl FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
    ) -> Result<(SurvivalCheck<A>, Vec<A>), SurvivalError<E>> {
        let mut path = Vec::new();
        let check = self.verify(tree, recommended, None, step, Some(&mut path))?;
        Ok((check, path))
    }

    fn verify<S: Clone, A: Copy + Eq + fmt::Debug, E>(
        self,
        tree: &ModelSearch<S, A, f64>,
        recommended: A,
        alternative: Option<A>,
        mut step: impl FnMut(&S, A) -> Result<Step<Discrete<S, A>>, E>,
        mut witness: Option<&mut Vec<A>>,
    ) -> Result<SurvivalCheck<A>, SurvivalError<E>> {
        let outcome = tree.outcome();
        let root = outcome.root_node();
        if !tree.drained() || root.kind() != NodeKind::Decision(0) {
            return Err(SurvivalError::Tree);
        }
        if !outcome.allows(recommended) || alternative.is_some_and(|a| !outcome.allows(a)) {
            return Err(SurvivalError::Action);
        }
        let original = root.edge(recommended).ok_or(SurvivalError::Action)?;
        let mut others = outcome
            .allowed_edges()
            .filter(|edge| {
                edge.action != recommended && alternative.is_none_or(|a| a == edge.action)
            })
            .peekable();
        let state = tree.node_handle(root).ok_or(SurvivalError::Tree)?;
        let mut check = SurvivalCheck {
            action: recommended,
            recommended: Survival::Unknown,
            alternative: Survival::Unknown,
            calls: 0,
            reused: 0,
        };
        if others.peek().is_none() {
            return Ok(check);
        }

        let mut pending = Vec::new();
        let mut explore = |first,
                           limit,
                           mut path: Option<&mut Vec<A>>|
         -> Result<Survival, SurvivalError<E>> {
            pending.clear();
            pending.push((1, Work::Stored(state, first)));
            let mut longest = 0;
            let mut incomplete = false;
            while let Some((depth, work)) = pending.pop() {
                // The pending work is depth first. When a sibling is
                // popped only its ancestors remain on the witness path.
                if let Some(ref mut path) = path {
                    path.truncate(depth as usize - 1);
                    path.push(match &work {
                        Work::Stored(_, edge) => edge.action,
                        Work::Frontier(obs) => *obs.actions.last().ok_or(SurvivalError::Tree)?,
                    });
                }
                let transition = match work {
                    Work::Stored(parent, edge) => {
                        if let Some(node) = edge.child {
                            match node.kind() {
                                NodeKind::Decision(0) => {
                                    check.reused += 1;
                                    if depth == limit {
                                        return Ok(Survival::Open);
                                    }
                                    push_stored(&mut pending, tree, node, depth + 1)
                                        .ok_or(SurvivalError::Tree)?;
                                    continue;
                                }
                                NodeKind::Terminal | NodeKind::Awaiting => (),
                                _ => return Err(SurvivalError::Tree),
                            }
                        }
                        if check.calls == self.budget {
                            // Other cached branches can still prove survival.
                            incomplete = true;
                            continue;
                        }
                        step(parent, edge.action)
                    }
                    Work::Frontier(mut obs) => {
                        if check.calls == self.budget {
                            // Other cached branches can still prove survival.
                            incomplete = true;
                            continue;
                        }
                        let action = obs.actions.pop().ok_or(SurvivalError::Tree)?;
                        let result = step(&obs.state, action);
                        if !obs.actions.is_empty() {
                            pending.push((depth, Work::Frontier(obs)));
                        }
                        result
                    }
                };
                check.calls += 1;
                let row = transition.map_err(SurvivalError::Simulation)?;
                match row.end {
                    End::Terminated => longest = longest.max(depth),
                    End::Truncated => incomplete = true,
                    End::Continuing => {
                        let mut obs = row.observation;
                        if obs.actions.is_empty() {
                            return Err(SurvivalError::Tree);
                        }
                        if depth == limit {
                            return Ok(Survival::Open);
                        }
                        obs.actions.reverse();
                        pending.push((depth + 1, Work::Frontier(obs)));
                    }
                }
            }
            Ok(if incomplete {
                Survival::Unknown
            } else {
                Survival::Forced(longest)
            })
        };
        check.recommended = explore(original, self.horizon.get(), None)?;
        if let Survival::Forced(steps) = check.recommended {
            let mut longest = 0;
            let mut incomplete = false;
            for other in others {
                match explore(other, steps, witness.as_deref_mut())? {
                    Survival::Open => {
                        check.action = other.action;
                        check.alternative = Survival::Open;
                        return Ok(check);
                    }
                    Survival::Forced(n) => longest = longest.max(n),
                    Survival::Unknown => incomplete = true,
                }
            }
            if !incomplete {
                check.alternative = Survival::Forced(longest);
            }
            if let Some(path) = witness {
                path.clear();
            }
        }
        Ok(check)
    }
}

#[cfg(test)]
mod tests;
