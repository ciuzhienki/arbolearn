//! Allocate a credit interval at each position. A queue per root batches the resulting tree across games.

use crate::{
    board::{Move, Othello},
    interface::{Decision, Leaf, Predict, terminal, value},
};
use arbolearn::{rng::Rng, root::PriorUpdate};
use std::ops::Range;

#[cfg(test)]
#[path = "recursive_test.rs"]
mod tests;

// Seed each generator from the node's fixed address in the root's credit interval.
// The odd numerator selects a midpoint on a grid of 2^63 points.
fn offset(seed: u64, slot: u32) -> u64 {
    let key = seed ^ u64::from(slot).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    Rng::new(key).next_u64() | 1
}

// Express every positive f32 prior as an integer in the smallest common binary unit.
// With integer total M and offset x, the count below draws * prefix / M depends only on floor(M x).
// Keep all boundaries exact on the midpoint grid, including the half-open convention at equality.
fn split(legal: &[(Move, f32)], draws: u32, odd: u64, mut assign: impl FnMut(Move, f32, u32, u32)) {
    let mut exponent = u32::MAX;
    for &(_, w) in legal {
        assert!(w > 0. && w.is_finite());
        exponent = exponent.min((w.to_bits() >> 23).max(1));
    }
    if let &[(action, prior)] = legal {
        assign(action, prior, 0, draws);
        return;
    }
    let units = |w: f32| {
        let e = w.to_bits() >> 23;
        let shift = e.max(1) - exponent;
        assert!(shift <= 104, "prior span exceeds the integer grid");
        let fraction = w.to_bits() & 0x7f_ffff;
        u128::from(fraction | (u32::from(e != 0) << 23)) << shift
    };
    let total = legal
        .iter()
        .try_fold(0_u128, |sum, &(_, w)| sum.checked_add(units(w)))
        .expect("prior sum exceeds the integer grid");
    assert!(
        total.checked_mul(u128::from(draws) + 1).is_some(),
        "credit grid overflow"
    );
    let odd = u128::from(odd);
    let ticket = (total >> 64) * odd + ((u128::from(total as u64) * odd) >> 64);
    let mut numerator = total - 1 - ticket;
    let mut start = 0;
    for &(action, prior) in legal {
        numerator += u128::from(draws) * units(prior);
        let end = (numerator / total) as u32;
        if end > start {
            assign(action, prior, start, end - start);
            start = end;
        }
    }
    debug_assert_eq!(start, draws);
}

struct Node {
    board: Othello,
    slot: u32,
    credits: u32,
    depth: u32,
    action: Move,
    prior: f32,
    children: Range<usize>,
    value: f64,
}

struct Tree {
    nodes: Vec<Node>,
    next: usize,
    seed: u64,
}

impl Tree {
    fn new(root: &Leaf, seed: u64, credits: u32) -> Self {
        assert!(
            !root.legal.is_empty(),
            "a decision needs an unfinished root"
        );
        let mut nodes = Vec::with_capacity(credits as usize);
        nodes.push(Node {
            board: root.board,
            slot: 0,
            credits,
            depth: 0,
            action: 0,
            prior: 1.,
            children: 0..0,
            value: root.value,
        });
        let mut tree = Self {
            nodes,
            next: 0,
            seed,
        };
        tree.expand(root);
        tree
    }

    fn expand(&mut self, leaf: &Leaf) {
        let index = self.next;
        self.next += 1;
        let node = &mut self.nodes[index];
        assert_eq!(node.board, leaf.board);
        assert!(leaf.value.is_finite());
        node.value = leaf.value;
        assert_eq!(leaf.legal.is_empty(), terminal(leaf.board));
        if leaf.legal.is_empty() {
            assert_eq!(leaf.value, value(leaf.board));
            return;
        }
        let draws = node.credits - 1;
        if draws == 0 {
            return;
        }
        let slot = node.slot;
        let depth = node.depth + 1;
        let start = self.nodes.len();
        split(
            &leaf.legal,
            draws,
            offset(self.seed, slot),
            |action, prior, before, credits| {
                self.nodes.push(Node {
                    board: leaf.play(action),
                    slot: slot + 1 + before,
                    credits,
                    depth,
                    action,
                    prior,
                    children: 0..0,
                    value: 0.,
                });
            },
        );
        self.nodes[index].children = start..self.nodes.len();
    }

    fn ready(&self, cap: usize) -> &[Node] {
        &self.nodes[self.next..self.nodes.len().min(self.next.saturating_add(cap))]
    }

    fn finish(mut self, root: &Leaf, c: f64) -> Decision {
        let mut scores = [0.; 65];
        let mut weights = [0.; 65];
        let mut posterior = [0.; 65];
        for index in (0..self.nodes.len()).rev() {
            let node = &self.nodes[index];
            let children = &self.nodes[node.children.clone()];
            let n = children.len();
            if n == 0 {
                continue;
            }
            let draws = f64::from(node.credits - 1);
            let expected = if n == 1 {
                posterior[0] = 1.;
                children[0].value
            } else {
                // The acting player optimizes in their own units. Store every backup in Black's units.
                let sign = if node.board.to_move == 0 { 1. } else { -1. };
                for (i, child) in children.iter().enumerate() {
                    scores[i] = sign * child.value;
                    weights[i] = f64::from(child.prior);
                }
                let update = PriorUpdate::reverse_kl(draws.sqrt() / c);
                sign * update
                    .write_targets(&scores[..n], &weights[..n], &mut posterior[..n])
                    .unwrap()
            };
            self.nodes[index].value = (node.value + draws * expected) / f64::from(node.credits);
        }
        let mut policy = [0.; 65];
        let mut counts = [0; 65];
        if self.nodes[0].credits == 1 {
            let mass: f64 = root.legal.iter().map(|&(_, w)| f64::from(w)).sum();
            for &(action, prior) in &root.legal {
                policy[action as usize] = f64::from(prior) / mass;
            }
        } else {
            for (i, child) in self.nodes[self.nodes[0].children.clone()]
                .iter()
                .enumerate()
            {
                policy[child.action as usize] = posterior[i];
                counts[child.action as usize] = child.credits;
            }
        }
        let mut action = 0;
        for i in 1..policy.len() {
            if policy[i] > policy[action] {
                action = i;
            }
        }
        Decision {
            action: action as Move,
            value: self.nodes[0].value,
            policy,
            counts,
            transitions: (self.nodes.len() - 1) as u32,
            depth: self.nodes.last().unwrap().depth,
        }
    }
}

/// Budget counts credits beyond the supplied root. Terminal positions keep their unused credits.
/// Each request takes up to cap positions per game from the front of its queue.
///
/// # Panics
///
/// Requires one seed per nonterminal root, a positive cap, and a positive finite C.
/// The credit count must fit in a u32. At each split the product of credits and total prior mass in units of the smallest f32 spacing must fit in a u128.
pub fn decide<P: Predict>(
    provider: &mut P,
    roots: &[Leaf],
    seeds: &[u64],
    c: f64,
    budget: usize,
    cap: usize,
) -> Vec<Decision> {
    assert_eq!(roots.len(), seeds.len());
    assert!(c > 0. && c.is_finite() && cap > 0);
    let credits = u32::try_from(budget).unwrap().checked_add(1).unwrap();
    let mut trees: Vec<_> = roots
        .iter()
        .zip(seeds)
        .map(|(root, &seed)| Tree::new(root, seed, credits))
        .collect();
    let mut boards = Vec::with_capacity(roots.len() * cap.min(budget));
    loop {
        boards.clear();
        for tree in &trees {
            boards.extend(tree.ready(cap).iter().map(|node| node.board));
        }
        if boards.is_empty() {
            break;
        }
        let leaves = provider.batch(&boards);
        assert_eq!(leaves.len(), boards.len());
        let mut leaves = leaves.iter();
        for tree in &mut trees {
            let ready = tree.ready(cap).len();
            for leaf in leaves.by_ref().take(ready) {
                tree.expand(leaf);
            }
        }
    }
    trees
        .into_iter()
        .zip(roots)
        .map(|(tree, root)| tree.finish(root, c))
        .collect()
}
