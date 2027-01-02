//! Cache the mean after each backup. Keep the usual summation order while it fits.

use super::{Environment, Search, Utility};
use crate::root::finite;

// Rounding can push a convex average outside the range of its inputs. Keep non-finite results visible. Check the mean before applying policy costs or residual corrections, either of which can legitimately move the value outside that range.
#[cold]
pub(in crate::search) fn within_inputs<U: Utility>(
    mean: U,
    mut inputs: impl Iterator<Item = U> + Clone,
) -> U {
    let Some(first) = inputs.next() else {
        return mean;
    };
    U::from_coordinates(|p| {
        let value = mean.of(p);
        if !value.is_finite() {
            return value;
        }
        let mut low = first.of(p);
        let mut high = low;
        for input in inputs.clone() {
            let x = input.of(p);
            low = low.min(x);
            high = high.max(x);
        }
        value.clamp(low, high)
    })
}

impl<G: Environment> Search<G> {
    #[inline]
    pub(super) fn save_decision_mean(&mut self, node: u32, sum: G::Utility) {
        let Some(n) = self.store.node(node) else {
            return;
        };
        let mut value = if finite(sum) {
            sum.scaled(1. / n.count.max(1) as f64)
        } else {
            self.decision_mean(node, sum)
        };
        // At three or more terms, rounding the sum or reciprocal can break an exact tie.
        // Check only coordinates that differ. Ignore cached edges without visits.
        let eval = n.eval;
        if n.count > 2 {
            let s = &self.store.stats;
            value = G::Utility::from_coordinates(|p| {
                let estimate = eval.of(p);
                if estimate != 0.
                    && value.of(p) != estimate
                    && self.store.touched(node).all(|i| {
                        s.visits.get(i) == Some(&0)
                            || s.q.get(i).is_some_and(|x| x.of(p) == estimate)
                    })
                {
                    estimate
                } else {
                    value.of(p)
                }
            });
        }
        if let Some(n) = self.store.node_mut(node) {
            n.mean = value;
        }
        self.guard_mean(node);
    }

    #[inline]
    pub(in crate::search) fn guard_mean(&mut self, node: u32) {
        if G::PAID && self.store.guard_returns && node != self.root {
            self.keep_in_range(node);
        }
    }

    // The model prediction and each path through this node passed the same checks on the way to the root. Keep visit and chance means within those limits even on cached visits, when no new model reply arrives.
    #[cold]
    fn keep_in_range(&mut self, node: u32) {
        let Some(n) = self.store.node(node) else {
            return;
        };
        let stats = &self.store.stats;
        let children = self.store.touched(node).filter_map(|i| {
            if *stats.visits.get(i)? > 0 {
                stats.q.get(i).copied()
            } else {
                None
            }
        });
        let mean = within_inputs(n.mean, std::iter::once(n.eval).chain(children));
        if let Some(n) = self.store.node_mut(node) {
            n.mean = mean;
        }
    }

    #[cold]
    fn decision_mean(&self, node: u32, sum: G::Utility) -> G::Utility {
        let store = &self.store;
        let Some(parent) = store.node(node) else {
            return G::Utility::zero();
        };
        // Preserve the original summation order for each player whose sum fits. Recompute only the coordinates that overflowed.
        let direct = sum.scaled(1. / parent.count.max(1) as f64);
        G::Utility::from_coordinates(|p| {
            let value = direct.of(p);
            if value.is_finite() {
                return value;
            }
            let first = std::iter::once((1., parent.eval.of(p)));
            let edges = store.touched(node).filter_map(|i| {
                Some((
                    *store.stats.visits.get(i)? as f64,
                    store.stats.q.get(i)?.of(p),
                ))
            });
            crate::root::conditional_mean(first.chain(edges)).unwrap_or(value)
        })
    }
}
