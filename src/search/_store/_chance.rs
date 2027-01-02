//! Chance nodes in the store: their creation from the outcomes of a rules engine, and their afterstate evaluation.

use super::{Kind, NONE, Priors, Store};
use crate::game::Utility;

impl<A: Copy, U: Utility> Store<A, U> {
    /// Adds a chance node with the given outcomes and probabilities, normalized and sorted by decreasing probability with ties in the order of the game, and returns its index.
    ///
    /// With `afterstate`, the node awaits the evaluation of its afterstate value; otherwise it is created visited, with no visit of its own, so that its first visit routes straight into an outcome (`docs/design/estimation.md`, chance nodes).
    pub fn push_chance(&mut self, outcomes: &[(A, f64)], afterstate: bool) -> u32 {
        self.split_bounds();
        let n = self.push(Kind::Awaiting, 0, U::zero(), &[]);
        self.set_outcomes(n, outcomes, afterstate);
        n
    }

    /// Installs the outcomes supplied by rules or predicted by a model for a new chance node.
    pub fn set_outcomes(&mut self, n: u32, outcomes: &[(A, f64)], afterstate: bool) {
        debug_assert!(
            !outcomes.is_empty(),
            "a chance state has at least one outcome"
        );
        debug_assert!(
            outcomes.iter().all(|&(_, p)| p.is_finite() && p >= 0.0),
            "chance probabilities must be finite and not negative"
        );
        let mut total: f64 = outcomes.iter().map(|&(_, p)| clean(p)).sum();
        // Finite weights can overflow when added. Rescale only in that case so ordinary probabilities keep their rounding.
        let mut scale = 1.0;
        if !total.is_finite() {
            scale = outcomes.iter().map(|&(_, p)| clean(p)).fold(0.0, f64::max);
            total = outcomes.iter().map(|&(_, p)| clean(p) / scale).sum();
        }
        let uniform = 1.0 / outcomes.len().max(1) as f64;
        let mut pairs: Vec<(f64, A)> = outcomes
            .iter()
            .map(|&(a, p)| {
                (
                    if total > 0.0 {
                        (clean(p) / scale) / total
                    } else {
                        uniform
                    },
                    a,
                )
            })
            .collect();
        // A stable sort keeps the order of the game among equal probabilities.
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        let edges = u32::try_from(self.actions.len()).unwrap_or(NONE);
        self.actions.extend(pairs.iter().map(|&(_, a)| a));
        let probs = u32::try_from(self.probabilities.len()).unwrap_or(NONE);
        self.probabilities.extend(pairs.iter().map(|&(p, _)| p));
        let mass = pairs.iter().map(|&(p, _)| p).sum();
        if let Some(node) = self.node_mut(n) {
            debug_assert_eq!(node.len, 0);
            node.edges = edges;
            node.len = u32::try_from(pairs.len()).unwrap_or(0);
            node.chance = true;
            node.priors = Priors::Outcomes(probs);
            node.untouched_mass = mass;
            if !afterstate {
                node.kind = Kind::Chance;
                node.mean = U::zero();
                node.count = 0;
                node.visited = true;
            }
        }
    }

    /// Records the afterstate value of a chance node that awaited it; its outcomes and probabilities stay as the game gave them.
    pub fn evaluate_chance(&mut self, n: u32, eval: U) {
        if let Some(node) = self.node_mut(n) {
            node.kind = Kind::Chance;
            node.afterstate = true;
            node.eval = eval;
            node.mean = eval;
            node.count = 1;
        }
    }
}

/// A probability with negative and undefined values read as zero.
fn clean(p: f64) -> f64 {
    if p.is_finite() && p > 0.0 { p } else { 0.0 }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::ZeroSum;

    #[test]
    fn chance_nodes_normalize_and_sort_their_outcomes() {
        let mut store: Store<u8, ZeroSum> = Store::new();
        let n = store.push_chance(&[(1, 1.0), (2, 3.0), (3, -0.0), (4, 3.0), (5, 0.0)], false);
        assert_eq!(store.actions, vec![2, 4, 1, 3, 5]);
        assert_eq!(store.probability(n, 3).to_bits(), 0);
        let p: Vec<f64> = (0..5).map(|e| store.probability(n, e)).collect();
        assert_eq!(p, vec![3.0 / 7.0, 3.0 / 7.0, 1.0 / 7.0, 0.0, 0.0]);
        let node = store.node(n).unwrap();
        assert_eq!(
            (node.kind, node.count, node.visited, node.afterstate),
            (Kind::Chance, 0, true, false)
        );
        assert_eq!(store.visits_in_search(n), 0);
        assert_eq!(store.own_visits(n), 0);
        let m = store.push_chance(&[(5, 0.0), (6, 0.0)], true);
        assert_eq!(store.node(m).map(|x| x.kind), Some(Kind::Awaiting));
        assert_eq!(store.probability(m, 1), 0.5);
        store.evaluate_chance(m, ZeroSum(0.25));
        assert_eq!(store.value(m), ZeroSum(0.25));
        assert_eq!(store.own_visits(m), 1);
        let big = store.push_chance(&[(1, f64::MAX), (2, f64::MAX / 2.0)], false);
        assert_eq!(store.probability(big, 0), 2.0 / 3.0);
        assert_eq!(store.probability(big, 1), 1.0 / 3.0);
    }
}
