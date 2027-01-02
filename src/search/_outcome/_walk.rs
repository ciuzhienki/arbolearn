//! Inspect a visited tree without relying on recursion, node ordering, or the evaluator.

use super::{EdgeView, Environment, NodeKind, NodeView, Outcome, Utility};
use std::collections::HashSet;

impl<'a, G: Environment> Outcome<'a, G> {
    // Each live frame belongs to one incoming edge. Enter may skip a subtree (for example beyond a zero discount). A proof replaces everything below its node.
    pub(super) fn walk<T, E>(
        &self,
        mut roots: impl Iterator<Item = EdgeView<'a, G::Action, G::Utility>>,
        incomplete: impl Fn() -> E,
        path_leaf: Option<fn() -> T>,
        horizon: Option<std::num::NonZeroU32>,
        mut enter: impl FnMut(
            Option<&T>,
            EdgeView<'a, G::Action, G::Utility>,
            NodeView<'a, G::Action, G::Utility>,
            usize,
        ) -> Result<Option<T>, E>,
        mut exit: impl FnMut(
            Option<&mut T>,
            EdgeView<'a, G::Action, G::Utility>,
            T,
            usize,
        ) -> Result<(), E>,
    ) -> Result<(), E> {
        let mut seen = self
            .search
            .store
            .has_keys()
            .then(|| HashSet::from([self.root_node().id()]));
        let mut path = Vec::new();
        let mut next = roots.next();
        while let Some(edge) = next {
            let terminal = edge.path_visits();
            if let Some(node) = edge.child {
                if terminal > 0 || seen.as_mut().is_some_and(|s| !s.insert(node.id())) {
                    return Err(incomplete());
                }
                let parent = path.last().map(|(state, _, _)| state);
                let depth = path.len() + 1;
                if let Some(state) = enter(parent, edge, node, depth)? {
                    // One frame per ancestor. A game chance node can
                    // lack a prediction, so descend to the next available one.
                    let stop = node.proof().is_some()
                        || horizon.is_some_and(|h| {
                            depth >= h.get() as usize && node.evaluation().is_some()
                        });
                    let children = node
                        .touched_edges()
                        .take_while(move |_| !stop)
                        .filter(|e| e.visits > 0);
                    path.push((state, edge, children));
                }
            } else if terminal > 0 && terminal == edge.visits {
                // There is no successor to revalue on a pure terminal
                // edge. Its stored Q includes the incoming payment.
                let state = path_leaf.ok_or_else(&incomplete)?();
                let depth = path.len() + 1;
                exit(path.last_mut().map(|p| &mut p.0), edge, state, depth)?;
            } else {
                return Err(incomplete());
            }
            // Finish every exhausted frame, stopping at the first
            // unvisited sibling or the next available root branch.
            next = loop {
                let Some((_, _, children)) = path.last_mut() else {
                    break roots.next();
                };
                if let Some(child) = children.next() {
                    break Some(child);
                }
                let (state, edge, _) = path.pop().ok_or_else(&incomplete)?;
                let depth = path.len() + 1;
                exit(path.last_mut().map(|p| &mut p.0), edge, state, depth)?;
            };
        }
        Ok(())
    }
}

/// Fractions in the search backup. A model afterstate includes one prediction.
/// A game chance node averages observed outcomes directly.
#[derive(Clone, Copy)]
pub(super) struct Weights {
    pub kind: NodeKind,
    pub boundary: bool,
    pub prediction: f64,
    count: f64,
    mass: f64,
}

impl Weights {
    pub fn at<A: Copy, U: Utility>(node: NodeView<'_, A, U>) -> Option<Self> {
        let kind = node.kind();
        let boundary = node.proof().is_some() || kind == NodeKind::Terminal && !node.bootstrapped();
        let visits = if boundary { 0. } else { node.visits() as f64 };
        let raw = f64::from(boundary || node.evaluation().is_some());
        let count = visits + raw;
        if count == 0. {
            return None;
        }
        let mass = if kind == NodeKind::Chance && visits > 0. {
            let mut mass = 0.;
            for edge in node.touched_edges() {
                if edge.visits > 0 {
                    mass += edge.prior;
                }
                // An unvisited proven outcome has no recorded transition to replay.
                else if edge.proof().is_some() && edge.prior > 0. {
                    return None;
                }
            }
            if !mass.is_finite() || mass <= 0. {
                return None;
            }
            mass
        } else {
            1.
        };
        Some(Self {
            kind,
            boundary,
            prediction: raw / count,
            count,
            mass,
        })
    }

    pub fn probability(self, prior: f64) -> f64 {
        prior / self.mass
    }

    pub fn branch(self, visits: u64, prior: f64) -> f64 {
        if self.kind == NodeKind::Chance {
            self.probability(prior) * (1. - self.prediction)
        } else {
            visits as f64 / self.count
        }
    }
}
