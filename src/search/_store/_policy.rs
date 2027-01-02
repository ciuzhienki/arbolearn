//! Order static edges only when installing a validated decision. A separate stream per allocated node avoids depending on the order in which outstanding evaluations complete.
use super::{Kind, NONE, Priors, Store, Utility};
use crate::{
    rng::{Rng, mix64},
    search::{Config, decision_priors},
};

fn order_rng(key: u64, node: u32) -> Rng {
    Rng::new(mix64(key.wrapping_add(u64::from(node))))
}

impl<A: Copy, U: Utility> Store<A, U> {
    pub fn configured(config: Config) -> Self {
        let mut result = Self::new();
        result.variance = config.variance || config.lower_bound.is_some();
        result.order_key = config
            .shuffle_equal_priors
            .then(|| mix64(config.seed ^ 0x4d43_5453_5449_4553));
        result
    }

    /// Preserve the order of copied edges. Allocate future tickets after every node of the old graph, including its discarded branches.
    pub fn after(mut self, previous: &Self) -> Self {
        self.order_key = previous
            .order_key
            .map(|key| key.wrapping_add(previous.nodes.len() as u64));
        self
    }

    /// Keep actions paired with their stored probabilities. Stable ties use evaluator order unless the caller opts into permutations.
    pub fn evaluate(&mut self, n: u32, eval: U, actions: &[A], priors: &[f32]) {
        debug_assert_eq!(actions.len(), priors.len(), "one prior per legal action");
        let Some(node) = self.nodes.get_mut(n as usize) else {
            return;
        };
        node.kind = Kind::Decision;
        node.eval = eval;
        node.mean = eval;
        node.count = 1;
        let (flat, normalized) = decision_priors(priors);
        if flat && let Some(first) = priors.first() {
            let p = normalized(*first);
            if node.len == 0 {
                node.edges = u32::try_from(self.actions.len()).unwrap_or(NONE);
                node.len = u32::try_from(actions.len()).unwrap_or(0);
                self.actions.extend_from_slice(actions);
            } else {
                let range = node.edges as usize..(node.edges + node.len) as usize;
                if let Some(dst) = self.actions.get_mut(range) {
                    dst.copy_from_slice(actions);
                }
            }
            if let Some(key) = self.order_key {
                let range = node.edges as usize..(node.edges + node.len) as usize;
                if let Some(dst) = self.actions.get_mut(range) {
                    order_rng(key, n).shuffle(dst);
                }
            }
            node.priors = Priors::Uniform(p);
            node.untouched_mass = f64::from(p) * actions.len() as f64;
            return;
        }
        let pairs = &mut self.pairs;
        pairs.clear();
        pairs.extend(
            priors
                .iter()
                .zip(actions)
                .map(|(&p, &a)| (normalized(p), a)),
        );
        pairs.sort_by(|a, b| b.0.total_cmp(&a.0));
        if let Some(key) = self.order_key {
            let mut rng = order_rng(key, n);
            for tied in pairs.chunk_by_mut(|a, b| a.0 == b.0) {
                if tied.len() > 1 {
                    rng.shuffle(tied);
                }
            }
        }
        if node.len == 0 {
            // New leaves have no reserved slice. Append once, in final order.
            node.edges = u32::try_from(self.actions.len()).unwrap_or(NONE);
            node.len = u32::try_from(actions.len()).unwrap_or(0);
            self.actions.extend(pairs.iter().map(|&(_, a)| a));
        } else {
            // The original root already reserved its edges before the first request.
            let range = node.edges as usize..(node.edges + node.len) as usize;
            if let Some(actions) = self.actions.get_mut(range) {
                for (action, &(_, a)) in actions.iter_mut().zip(pairs.iter()) {
                    *action = a;
                }
            }
        }
        node.priors = Priors::Policy(u32::try_from(self.priors.len()).unwrap_or(NONE));
        self.priors.extend(pairs.iter().map(|&(p, _)| p));
        node.untouched_mass = pairs.iter().map(|&(p, _)| f64::from(p)).sum();
        // Keep the sorting buffer for reuse, but a graph snapshot needs only the sorted edges.
        pairs.clear();
    }
}
