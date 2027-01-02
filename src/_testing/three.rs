//! A seeded three-player general-sum game on a random tree or graph, with an exact `max^n` reference solver.

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, GeneralSum, Player};

/// The modulus of the path summary on [`Three::graph`], small enough that distinct move orders transpose by the second ply.
const GRAPH_MODULUS: u64 = 5;

/// Mixes 64 bits with the `splitmix64` finalizer.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Hashes `(seed, depth, path)` with `tag` so that transitions and utilities depend only on the Markov core.
const fn hash_state(seed: u64, depth: u8, path: u64, tag: u64) -> u64 {
    let a = mix(seed ^ 0x9e37_79b9_7f4a_7c15);
    let b = mix(path.wrapping_add((depth as u64) << 32));
    mix(a ^ b ^ mix(tag))
}

/// Orders two three-player utility vectors lexicographically under [`f64::total_cmp`].
fn cmp_vec(&[a0, a1, a2]: &[f64; 3], &[b0, b1, b2]: &[f64; 3]) -> std::cmp::Ordering {
    a0.total_cmp(&b0)
        .then_with(|| a1.total_cmp(&b1))
        .then_with(|| a2.total_cmp(&b2))
}

/// A three-player general-sum game on a seeded random tree or directed acyclic graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Three {
    /// The seed that determines branching factors and terminal utilities.
    pub seed: u64,
    /// A hash of the action sequence so far on a tree, or a small modular Markov summary on a graph.
    pub path: u64,
    /// The number of plies played so far.
    pub depth: u8,
    /// The ply at which the game ends.
    pub max_depth: u8,
    /// The largest number of legal actions at a non-terminal state, at least two.
    pub width: u8,
    /// Whether the state exposes a 128-bit Markov key and merges transpositions.
    pub keyed: bool,
}

impl Three {
    /// Creates the root of a tree game without keys of depth `max_depth` and branching up to `width`.
    #[must_use]
    pub const fn tree(seed: u64, max_depth: u8, width: u8) -> Self {
        Self {
            seed,
            path: 0,
            depth: 0,
            max_depth,
            width,
            keyed: false,
        }
    }

    /// Creates the root of a keyed directed acyclic graph game with transpositions.
    #[must_use]
    pub const fn graph(seed: u64, max_depth: u8, width: u8) -> Self {
        Self {
            seed,
            path: 0,
            depth: 0,
            max_depth,
            width,
            keyed: true,
        }
    }

    /// The number of legal actions at a non-terminal state, in `2..=width.max(2)`, from `(seed, depth, path)`.
    fn action_count(&self) -> u8 {
        let span = u64::from(self.width.max(2) - 1);
        let h = hash_state(self.seed, self.depth, self.path, 0);
        2 + u8::try_from(h % span).unwrap_or(0)
    }
}

impl Game for Three {
    type Action = u8;
    type Utility = GeneralSum<3>;

    fn to_move(&self) -> Player {
        self.depth % 3
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.depth < self.max_depth {
            out.extend(0..self.action_count());
        }
    }

    fn play(&mut self, action: u8) {
        let step = u64::from(action) + 1;
        if self.keyed {
            self.path = (self.path + step) % GRAPH_MODULUS;
        } else {
            self.path = mix(self.path.wrapping_add(step));
        }
        self.depth += 1;
    }

    fn outcome(&self) -> Option<GeneralSum<3>> {
        (self.depth >= self.max_depth).then(|| {
            let coords = std::array::from_fn(|c| {
                let tag = 1 + u64::try_from(c).unwrap_or(0);
                let v = u8::try_from(hash_state(self.seed, self.depth, self.path, tag) % 3)
                    .unwrap_or(0);
                f64::from(v)
            });
            GeneralSum(coords)
        })
    }

    fn key(&self) -> Option<u128> {
        self.keyed.then(|| {
            (u128::from(self.seed) << 64)
                | (u128::from(self.depth) << 56)
                | (u128::from(self.path) & 0x00ff_ffff_ffff_ffff)
        })
    }

    fn utility_range(&self) -> Option<(GeneralSum<3>, GeneralSum<3>)> {
        Some((GeneralSum([0.0; 3]), GeneralSum([2.0; 3])))
    }

    fn constant_sum(&self) -> Option<f64> {
        None
    }
}

/// Midpoint values `[1.0; 3]` and uniform priors over the legal actions of [`Three`], mirroring [`super::Uniform`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ThreeEval;

impl Evaluator<Three> for ThreeEval {
    fn evaluate(&mut self, batch: &[&Three], out: &mut Vec<Evaluated<u8, GeneralSum<3>>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let n = actions.len().max(1) as f32;
            out.push(Evaluated {
                value: GeneralSum([1.0; 3]),
                actions: actions.clone(),
                priors: vec![1.0 / n; actions.len()],
            });
        }
    }
}

/// Deterministic pseudo-random values in `[0, 2]` per coordinate and priors derived from a hash of [`Three`], mirroring [`super::Hashed`].
#[derive(Clone, Copy, Debug, Default)]
pub struct ThreeHashed;

impl ThreeHashed {
    /// Draws a deterministic number in `[0, 1)` from `hasher` and `salt`.
    fn unit(hasher: &DefaultHasher, salt: u64) -> f64 {
        let mut h = hasher.clone();
        salt.hash(&mut h);
        (h.finish() >> 11) as f64 / (1_u64 << 53) as f64
    }
}

impl Evaluator<Three> for ThreeHashed {
    fn evaluate(&mut self, batch: &[&Three], out: &mut Vec<Evaluated<u8, GeneralSum<3>>>) {
        let mut actions = Vec::new();
        for state in batch {
            actions.clear();
            state.legal_actions(&mut actions);
            let mut hasher = DefaultHasher::new();
            state.hash(&mut hasher);
            let value = GeneralSum(std::array::from_fn(|c| 2.0 * Self::unit(&hasher, c as u64)));
            let priors = (0..actions.len())
                .map(|i| (0.05 + Self::unit(&hasher, i as u64 + 3)) as f32)
                .collect();
            out.push(Evaluated {
                value,
                actions: actions.clone(),
                priors,
            });
        }
    }
}

/// The sorted, deduplicated set of `max^n` value vectors of `state` over all tie-breaks, memoized by state.
///
/// A terminal gives its utility; at a decision node of mover `i`, the set holds every vector `v` from some child set `S(c)` for which every other child `c'` has some `w` in `S(c')` with `w[i] <= v[i]`. On a tree this is the exact set of subgame-perfect `max^n` outcomes across tie-breaking profiles, and on a graph with transpositions it is a superset that the box algebra still encloses.
pub fn maxn_values(state: &Three, memo: &mut HashMap<Three, Vec<[f64; 3]>>) -> Vec<[f64; 3]> {
    if let Some(cached) = memo.get(state) {
        return cached.clone();
    }
    if let Some(u) = state.outcome() {
        let values = vec![u.0];
        memo.insert(*state, values.clone());
        return values;
    }
    let mover = usize::from(state.to_move());
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let child_sets: Vec<Vec<[f64; 3]>> = actions
        .into_iter()
        .map(|a| {
            let mut child = *state;
            child.play(a);
            maxn_values(&child, memo)
        })
        .collect();
    let mut values = Vec::new();
    for (idx, set) in child_sets.iter().enumerate() {
        for &v in set {
            let vi = v.get(mover).copied().unwrap_or(0.0);
            let admissible = child_sets.iter().enumerate().all(|(other, other_set)| {
                other == idx
                    || other_set
                        .iter()
                        .any(|w| w.get(mover).copied().unwrap_or(0.0) <= vi)
            });
            if admissible {
                values.push(v);
            }
        }
    }
    values.sort_by(cmp_vec);
    values.dedup_by(|a, b| cmp_vec(a, b).is_eq());
    memo.insert(*state, values.clone());
    values
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Swapped move pairs transpose to the same state and key on a graph, and stay distinct on a tree.
    #[test]
    fn graph_merges_swapped_move_orders_while_tree_separates_them() {
        let mut g1 = Three::graph(7, 4, 3);
        let mut g2 = Three::graph(7, 4, 3);
        g1.play(0);
        g1.play(1);
        g2.play(1);
        g2.play(0);
        assert_eq!(g1, g2);
        assert!(g1.key().is_some());
        assert_eq!(g1.key(), g2.key());

        let mut t1 = Three::tree(7, 4, 3);
        let mut t2 = Three::tree(7, 4, 3);
        t1.play(0);
        t1.play(1);
        t2.play(1);
        t2.play(0);
        assert_ne!(t1, t2);
        assert_eq!(t1.key(), None);
    }

    /// At depth 1, mover 0 keeps every leaf utility whose first coordinate attains the maximum among siblings.
    #[test]
    fn maxn_values_keeps_all_tied_maxima_of_a_single_ply() {
        for seed in 0..30 {
            let root = Three::tree(seed, 1, 3);
            let mut actions = Vec::new();
            root.legal_actions(&mut actions);
            let leaves: Vec<[f64; 3]> = actions
                .into_iter()
                .map(|a| {
                    let mut c = root;
                    c.play(a);
                    c.outcome().unwrap().0
                })
                .collect();
            let best = leaves
                .iter()
                .map(|v| v[0])
                .fold(f64::NEG_INFINITY, f64::max);
            let mut expected: Vec<[f64; 3]> = leaves.into_iter().filter(|v| v[0] == best).collect();
            expected.sort_by(cmp_vec);
            expected.dedup_by(|a, b| cmp_vec(a, b).is_eq());
            assert_eq!(maxn_values(&root, &mut HashMap::new()), expected);
        }
    }
}
