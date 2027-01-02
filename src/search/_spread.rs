//! The variance of the values of nodes, recomputed from their children in the same backup as the values and split into the noise that more visits average away and the luck that nature adds. See the section on variance and uncertainty of `docs/design/estimation.md`.

use super::_store::{Kind, NONE, Parts};
#[cfg(test)]
mod _experiments;
#[cfg(test)]
mod _strata;
#[cfg(test)]
mod _tests;

mod _mix;
use super::Search;
use crate::game::{Player, Utility};
use crate::search::Environment;
use _mix::{Mix, discounted};

/// How far a value spreads for one player: the variance of one visit in two parts, and the standard error of the value.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Spread {
    /// The variance of one visit that more visits average away, from the evaluations and from the moves tried; zero once the value is proven.
    pub noise: f64,
    /// The variance that nature adds to the result, which no search removes and which is no error of the value.
    pub luck: f64,
    /// Estimated standard error of the backed-up mean. Normally
    /// `sqrt(noise / (N - 1))`, counting the evaluation in `N`. At a fully
    /// covered chance node without an afterstate prediction, combine the
    /// conditional errors with the known probabilities. An unreplicated
    /// uncertain outcome leaves the error unknown. Proofs have zero error.
    /// These estimates cannot measure bias from the moves tried.
    pub error: Option<f64>,
}

impl<G: Environment> Search<G> {
    /// Recomputes the variance of a decision or chance node for every player from the current values and variances of its children.
    pub(super) fn refresh_spread(&mut self, node: u32) {
        // A search excluding the solver's move can visit other children. They do not replace the variance of the proof.
        if self.store.node(node).is_some_and(|n| n.certified) {
            return;
        }
        for p in 0..G::Utility::PLAYERS {
            let parts = if self.store.exact(node) {
                Parts {
                    noise: 0.0,
                    luck: self.proven_luck(node, p),
                }
            } else if self.is_chance(node) {
                self.chance_parts(node, p)
            } else {
                self.decision_parts(node, p)
            };
            self.store.set_spread(node, p, parts);
        }
    }

    /// The variance for player `p` of the result when both sides follow the proof of `node`: the luck of the edge that proves a decision node, or of the one with the best lower bound for its player when none is recorded, and at a chance node the luck of its outcomes with the scatter between them.
    ///
    /// An edge with zero discount can fix the return before the child's box closes. The discount also removes the child's contribution to variance.
    fn proven_luck(&self, node: u32, p: Player) -> f64 {
        let Some(info) = self.store.node(node) else {
            return 0.0;
        };
        let below = |i: usize| {
            if self.store.reward(i).1 == 0.0 {
                return Parts::default();
            }
            let child = self.store.stats.child.get(i).copied().unwrap_or(NONE);
            let luck = if self.store.exact(child) {
                self.store.spread(child, p).luck
            } else {
                self.proven_luck(child, p)
            };
            self.moved(i, Parts { noise: 0.0, luck })
        };
        let lower = |i: usize, p: Player| {
            let child = self.store.stats.child.get(i).copied().unwrap_or(NONE);
            self.store.edge_interval(i, child, p).map(|(low, _)| low)
        };
        match info.kind {
            Kind::Chance => {
                let mut outcomes = Mix::default();
                for i in self.store.touched(node) {
                    let edge = self.store.stats.edge.get(i).copied().unwrap_or(NONE);
                    if let Some(low) = lower(i, p) {
                        outcomes.add(self.store.probability(node, edge), low, below(i));
                    }
                }
                outcomes.parts(0.0).luck
            }
            Kind::Decision => {
                let proof = self.store.bound(node).map_or(NONE, |b| b.proof_edge);
                let best = if proof == NONE {
                    self.store
                        .touched(node)
                        .filter_map(|i| Some((i, lower(i, info.player)?)))
                        .max_by(|a, b| a.1.total_cmp(&b.1))
                        .map(|(i, _)| i)
                } else {
                    self.store.stat(node, proof)
                };
                best.map_or(0.0, |i| below(i).luck)
            }
            Kind::Awaiting | Kind::Terminal => 0.0,
        }
    }

    /// The parts of a decision node without a proof: its evaluation with the weight of one visit and its visited edges with theirs.
    fn decision_parts(&self, node: u32, p: Player) -> Parts {
        let Some(info) = self.store.node(node) else {
            return Parts::default();
        };
        let mut mix = Mix::default();
        mix.add(1.0, info.eval.of(p), Parts::default());
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            if let (Some(&visits), Some(q)) = (s.visits.get(i), s.q.get(i)) {
                mix.add(visits as f64, q.of(p), self.edge_parts(node, i, p));
            }
        }
        mix.parts(1.0)
    }

    /// The parts of a chance node without a proof: its outcomes with a value, weighted by their probabilities, whose scatter is luck but for the share of probability without a value, and the afterstate value with the weight of one visit.
    fn chance_parts(&self, node: u32, p: Player) -> Parts {
        let Some(info) = self.store.node(node) else {
            return Parts::default();
        };
        let mut outcomes = Mix::default();
        let mut visited = 0_u64;
        for i in self.store.touched(node) {
            let s = &self.store.stats;
            let (Some(&edge), Some(&visits), Some(&child), Some(q)) =
                (s.edge.get(i), s.visits.get(i), s.child.get(i), s.q.get(i))
            else {
                continue;
            };
            visited += visits;
            let value = if self.store.edge_proof(i, child).is_some() {
                self.store.through(i, self.store.value(child)).of(p)
            } else if visits > 0 {
                q.of(p)
            } else {
                continue;
            };
            let probability = self.store.probability(node, edge);
            outcomes.add(probability, value, self.edge_parts(node, i, p));
        }
        // The share of probability whose outcomes have no value yet; the probabilities sum to one but for rounding.
        let merged = outcomes.parts((1.0 - outcomes.weight).max(0.0));
        let mut mix = Mix::default();
        if info.afterstate {
            mix.add(1.0, info.eval.of(p), Parts::default());
        }
        mix.add(visited as f64, outcomes.mean, merged);
        mix.parts(1.0)
    }

    /// The parts of the variance of the touched edge with statistics index `i`: those of its child, mixed by visits with the path-dependent terminals that the edge reached, which count at their mean, and scaled by the discount.
    fn edge_parts(&self, node: u32, i: usize, p: Player) -> Parts {
        let s = &self.store.stats;
        let (Some(&edge), Some(&visits), Some(&child)) =
            (s.edge.get(i), s.visits.get(i), s.child.get(i))
        else {
            return Parts::default();
        };
        let parts = self.store.spread(child, p);
        let Some(path) = self.store.path_results(node, edge) else {
            return self.moved(i, parts);
        };
        let count = path.count;
        let mut mix = Mix::default();
        mix.add(
            visits.saturating_sub(count) as f64,
            self.store.value(child).of(p),
            parts,
        );
        mix.add(count as f64, path.coordinate(p), Parts::default());
        self.moved(i, mix.parts(1.0))
    }

    /// The parts of a variance seen through the edge with statistics index `i`: its reward moves every return alike, and its discount scales the variance by its square.
    fn moved(&self, i: usize, parts: Parts) -> Parts {
        let (_, g) = self.store.reward(i);
        discounted(g, parts)
    }

    /// The spread of the value of the root for player `p`, or `None` while the statistics are off.
    pub(super) fn root_spread(&self, p: Player) -> Option<Spread> {
        if p >= G::Utility::PLAYERS {
            return None;
        }
        self.store.variance.then(|| {
            let exact = self.store.exact(self.root);
            let visits = self.store.node(self.root).map_or(0, |n| n.count);
            let mut result = spread(self.store.spread(self.root, p), visits, exact);
            if !exact && self.is_chance(self.root) {
                result.error = self.chance_error(self.root, p, result.error);
            }
            result
        })
    }

    /// Report the error of an immediate chance successor in reward units.
    pub(super) fn root_edge_spread(&self, i: usize, p: Player) -> Option<Spread> {
        if !self.store.variance {
            return None;
        }
        let mut result = self.observed_edge(self.root, i, p)?;
        let edge = *self.store.stats.edge.get(i)?;
        let child = *self.store.stats.child.get(i)?;
        let discount = self.store.reward(i).1;
        if discount != 0.
            && self.is_chance(child)
            && !self.store.exact(child)
            && self.store.path_visits(self.root, edge) == 0
        {
            let pooled = spread(
                self.store.spread(child, p),
                self.store.node(child)?.count,
                false,
            );
            result.error = self
                .chance_error(child, p, pooled.error)
                .map(|e| e * discount.abs());
        }
        Some(result)
    }

    // Count recorded observations at the child, which can differ from
    // visits to this particular incoming edge on a graph. Include terminals
    // specific to this path. Never recurse down a potentially cyclic graph.
    fn observed_edge(&self, node: u32, i: usize, p: Player) -> Option<Spread> {
        let s = &self.store.stats;
        let (&edge, &child) = (s.edge.get(i)?, s.child.get(i)?);
        // A path terminal changes the continuation, but the immediate
        // reward is fixed on the edge even when histories share the node.
        if self.store.reward(i).1 == 0. {
            return Some(spread(Parts::default(), 0, true));
        }
        let paths = self.store.path_visits(node, edge);
        let visits = paths
            + self
                .store
                .node(child)
                .filter(|n| n.kind != Kind::Awaiting)
                .map_or(0, |n| n.count);
        Some(spread(
            self.edge_parts(node, i, p),
            visits,
            paths == 0 && self.store.exact(child),
        ))
    }

    // Separate the error of each estimated conditional mean from the
    // variance between outcomes. The latter is luck under full coverage.
    fn chance_error(&self, node: u32, p: Player, pooled: Option<f64>) -> Option<f64> {
        let info = self.store.node(node)?;
        let s = &self.store.stats;
        let mut known = 0;
        let mut mass = 0.;
        let mut error = 0_f64;
        for i in self.store.touched(node) {
            let probability = self.store.probability(node, *s.edge.get(i)?);
            if probability == 0. {
                continue;
            }
            let child = *s.child.get(i)?;
            if *s.visits.get(i)? == 0 && self.store.edge_proof(i, child).is_none() {
                continue;
            }
            let conditional = self.observed_edge(node, i, p)?.error?;
            known += 1;
            mass += probability;
            error = error.hypot(probability * conditional);
        }
        // Outcomes are sorted. Count them, since even a positive missing
        // probability can disappear when summing the represented mass.
        let full = self.store.probability(node, known) == 0.;
        if !full && known < 2 {
            return None;
        }
        if !full || info.afterstate || mass == 0. {
            return pooled;
        }
        Some(error / mass)
    }
}

/// The spread with the given parts over `visits` visits.
fn spread(parts: Parts, visits: u64, exact: bool) -> Spread {
    Spread {
        noise: parts.noise,
        luck: parts.luck,
        error: if exact {
            Some(0.0)
        } else {
            (visits >= 2).then(|| (parts.noise / (visits - 1) as f64).sqrt())
        },
    }
}
