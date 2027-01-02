//! Seeded random tree games with edge rewards, discounts, and optional chance plies, with an exact backward-induction solver.

use crate::driver::{Evaluated, Evaluator};
use crate::game::{Game, GeneralSum, Player, Utility, ZeroSum};

/// Hash domain tag for branching factors.
const TAG_COUNT: u64 = 0;
/// Hash domain tag for terminal utility coordinates.
const TAG_TERMINAL: u64 = 1;
/// Hash domain tag for chance outcome weights.
const TAG_PROB: u64 = 2;
/// Hash domain tag for edge reward coordinates.
const TAG_REWARD: u64 = 3;
/// Hash domain tag for edge discounts.
const TAG_DISCOUNT: u64 = 4;

/// Mixes 64 bits with the `splitmix64` finalizer.
const fn mix(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Hashes `(seed, path, depth)` with domain `tag` and sub-key `sub`.
const fn hash_at(seed: u64, path: u64, depth: u8, tag: u64, sub: u64) -> u64 {
    let a = mix(seed ^ 0x9e37_79b9_7f4a_7c15);
    let b = mix(path.wrapping_add((depth as u64) << 32));
    let c = mix(tag ^ mix(sub));
    mix(a ^ b ^ c)
}

/// Advances the path hash along `action`.
const fn step_path(path: u64, action: u8) -> u64 {
    mix(path.wrapping_add(action as u64 + 1))
}

/// Converts 64 hashed bits into a continuous value in `[0, 1)`.
fn unit(bits: u64) -> f64 {
    (bits >> 11) as f64 / (1_u64 << 53) as f64
}

/// Converts 64 hashed bits into a continuous value in `[-1, 1)`.
fn signed_unit(bits: u64) -> f64 {
    2.0 * unit(bits) - 1.0
}

/// The number of actions or outcomes at a non-terminal state, in `2..=width.max(2)`.
fn action_count(seed: u64, path: u64, depth: u8, width: u8) -> u8 {
    let span = u64::from(width.max(2) - 1);
    let h = hash_at(seed, path, depth, TAG_COUNT, 0);
    2 + u8::try_from(h % span).unwrap_or(0)
}

/// Coordinate `coord` of the terminal utility vector at `(seed, path, depth)`, in `[-1, 1]`.
fn terminal_coord(seed: u64, path: u64, depth: u8, coord: usize) -> f64 {
    let sub = u64::try_from(coord).unwrap_or(0);
    signed_unit(hash_at(seed, path, depth, TAG_TERMINAL, sub))
}

/// Coordinate `coord` of the reward paid by `action` at `(seed, path, depth)`, in `[-1, 1]`.
fn reward_coord(seed: u64, path: u64, depth: u8, action: u8, coord: usize) -> f64 {
    let sub = (u64::from(action) << 32) | u64::try_from(coord).unwrap_or(0);
    signed_unit(hash_at(seed, path, depth, TAG_REWARD, sub))
}

/// The discount in `[0.5, 1.0]` applied after `action` at `(seed, path, depth)`.
fn discount_of(seed: u64, path: u64, depth: u8, action: u8) -> f64 {
    0.5 + 0.5 * unit(hash_at(seed, path, depth, TAG_DISCOUNT, u64::from(action)))
}

/// Positive unnormalized probability weight of outcome `action` at a chance state.
fn chance_weight(seed: u64, path: u64, depth: u8, action: u8) -> f64 {
    0.1 + 0.9 * unit(hash_at(seed, path, depth, TAG_PROB, u64::from(action)))
}

/// An `N`-player general-sum game on a seeded random tree with edge rewards, discounts, and optional chance plies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Paid<const N: usize> {
    /// The seed that determines branching factors, probabilities, rewards, discounts, and terminal utilities.
    pub seed: u64,
    /// A hash of the action sequence played so far.
    pub path: u64,
    /// The number of plies played so far.
    pub depth: u8,
    /// The ply at which the game ends.
    pub max_depth: u8,
    /// The largest number of legal actions or outcomes at a non-terminal state, at least two.
    pub width: u8,
    /// Whether odd depths below `max_depth` are chance states.
    pub chance: bool,
}

impl<const N: usize> Paid<N> {
    /// Creates the root of a seeded tree game of depth `max_depth` and branching up to `width`.
    #[must_use]
    pub const fn new(seed: u64, max_depth: u8, width: u8, chance: bool) -> Self {
        Self {
            seed,
            path: 0,
            depth: 0,
            max_depth,
            width,
            chance,
        }
    }
}

impl<const N: usize> Game for Paid<N> {
    type Action = u8;
    type Utility = GeneralSum<N>;
    const REWARDS: bool = true;

    fn to_move(&self) -> Player {
        u8::try_from(usize::from(self.depth) % N.max(1)).unwrap_or(0)
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.depth < self.max_depth {
            out.extend(0..action_count(self.seed, self.path, self.depth, self.width));
        }
    }

    fn play(&mut self, action: u8) {
        self.path = step_path(self.path, action);
        self.depth += 1;
    }

    fn outcome(&self) -> Option<GeneralSum<N>> {
        (self.depth >= self.max_depth).then(|| {
            GeneralSum(std::array::from_fn(|c| {
                terminal_coord(self.seed, self.path, self.depth, c)
            }))
        })
    }

    fn reward(&self, action: u8) -> (GeneralSum<N>, f64) {
        let r = GeneralSum(std::array::from_fn(|c| {
            reward_coord(self.seed, self.path, self.depth, action, c)
        }));
        let g = discount_of(self.seed, self.path, self.depth, action);
        (r, g)
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if !self.chance || self.depth >= self.max_depth || self.depth.is_multiple_of(2) {
            return false;
        }
        let count = action_count(self.seed, self.path, self.depth, self.width);
        out.extend((0..count).map(|a| (a, chance_weight(self.seed, self.path, self.depth, a))));
        true
    }

    fn utility_range(&self) -> Option<(GeneralSum<N>, GeneralSum<N>)> {
        let bound = f64::from(self.max_depth) + 1.0;
        Some((GeneralSum([-bound; N]), GeneralSum([bound; N])))
    }
}

/// A two-player zero-sum game on a seeded random tree with edge rewards, discounts, and optional chance plies.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PaidZeroSum {
    /// The seed that determines branching factors, probabilities, rewards, discounts, and terminal utilities.
    pub seed: u64,
    /// A hash of the action sequence played so far.
    pub path: u64,
    /// The number of plies played so far.
    pub depth: u8,
    /// The ply at which the game ends.
    pub max_depth: u8,
    /// The largest number of legal actions or outcomes at a non-terminal state, at least two.
    pub width: u8,
    /// Whether odd depths below `max_depth` are chance states.
    pub chance: bool,
}

impl PaidZeroSum {
    /// Creates the root of a seeded zero-sum tree game of depth `max_depth` and branching up to `width`.
    #[must_use]
    pub const fn new(seed: u64, max_depth: u8, width: u8, chance: bool) -> Self {
        Self {
            seed,
            path: 0,
            depth: 0,
            max_depth,
            width,
            chance,
        }
    }
}

impl Game for PaidZeroSum {
    type Action = u8;
    type Utility = ZeroSum;
    const REWARDS: bool = true;

    fn to_move(&self) -> Player {
        self.depth % 2
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.depth < self.max_depth {
            out.extend(0..action_count(self.seed, self.path, self.depth, self.width));
        }
    }

    fn play(&mut self, action: u8) {
        self.path = step_path(self.path, action);
        self.depth += 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.depth >= self.max_depth)
            .then(|| ZeroSum(terminal_coord(self.seed, self.path, self.depth, 0)))
    }

    fn reward(&self, action: u8) -> (ZeroSum, f64) {
        let r = ZeroSum(reward_coord(self.seed, self.path, self.depth, action, 0));
        let g = discount_of(self.seed, self.path, self.depth, action);
        (r, g)
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if !self.chance || self.depth >= self.max_depth || self.depth.is_multiple_of(2) {
            return false;
        }
        let count = action_count(self.seed, self.path, self.depth, self.width);
        out.extend((0..count).map(|a| (a, chance_weight(self.seed, self.path, self.depth, a))));
        true
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        let d = f64::from(self.max_depth);
        Some((ZeroSum(-(d + 1.0)), ZeroSum(d + 1.0)))
    }
}

/// Computes the exact discounted utility vector of `state` by backward induction.
///
/// A terminal state returns [`Game::outcome`]; a chance state returns the probability-weighted mean of `r + g * V(child)` across [`Game::chance_outcomes`]; a decision state of player `i` returns `r + g * V(child)` of the first action maximizing coordinate `i`.
#[must_use]
pub fn exact_value<G: Game>(state: &G) -> G::Utility {
    if let Some(u) = state.outcome() {
        return u;
    }
    let edge_value = |action: G::Action| {
        let (r, g) = if G::REWARDS {
            state.reward(action)
        } else {
            (G::Utility::zero(), 1.0)
        };
        if g == 0. {
            return r;
        }
        let mut child = state.clone();
        child.play(action);
        let value = exact_value(&child);
        // Round each affine edge once, independently of the search's
        // backup and interval code. Chance weights are accumulated below.
        G::Utility::from_coordinates(|p| g.mul_add(value.of(p), r.of(p)))
    };
    let mut outcomes = Vec::new();
    if state.chance_outcomes(&mut outcomes) {
        let total: f64 = outcomes.iter().map(|&(_, p)| p).sum();
        if total <= 0.0 {
            return G::Utility::zero();
        }
        let mut sum = G::Utility::zero();
        for (action, p) in outcomes {
            sum = sum.plus_scaled(edge_value(action), p);
        }
        return sum.scaled(1.0 / total);
    }
    let mover = state.to_move();
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let mut best: Option<(f64, G::Utility)> = None;
    for action in actions {
        let value = edge_value(action);
        let score = value.of(mover);
        if best.is_none_or(|(best_score, _)| score > best_score) {
            best = Some((score, value));
        }
    }
    best.map_or_else(G::Utility::zero, |(_, value)| value)
}

/// Zero values and uniform priors in [`Game::legal_actions`] order, for [`Paid`] and [`PaidZeroSum`].
#[derive(Clone, Copy, Debug, Default)]
pub struct PaidEval;

/// Writes zero-valued, uniform-prior evaluations for every state in `batch` into `out`.
fn evaluate_uniform<G: Game>(batch: &[&G], out: &mut Vec<Evaluated<G::Action, G::Utility>>) {
    let mut actions = Vec::new();
    for state in batch {
        actions.clear();
        state.legal_actions(&mut actions);
        let n = actions.len().max(1) as f32;
        out.push(Evaluated {
            value: G::Utility::zero(),
            actions: actions.clone(),
            priors: vec![1.0 / n; actions.len()],
        });
    }
}

impl<const N: usize> Evaluator<Paid<N>> for PaidEval {
    fn evaluate(&mut self, batch: &[&Paid<N>], out: &mut Vec<Evaluated<u8, GeneralSum<N>>>) {
        evaluate_uniform(batch, out);
    }
}

impl Evaluator<PaidZeroSum> for PaidEval {
    fn evaluate(&mut self, batch: &[&PaidZeroSum], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        evaluate_uniform(batch, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Odd depths below `max_depth` are chance states when `chance` is on, and terminal depths never are.
    #[test]
    fn chance_plies_match_odd_non_terminal_depths() {
        let mut s = Paid::<3>::new(11, 3, 3, true);
        let mut outcomes = Vec::new();
        assert!(!s.chance_outcomes(&mut outcomes));
        s.play(0);
        assert_eq!(s.depth, 1);
        assert!(s.chance_outcomes(&mut outcomes));
        let actions = crate::_testing::legal(&s);
        let listed: Vec<u8> = outcomes.iter().map(|&(a, _)| a).collect();
        assert_eq!(actions, listed);
        assert!(outcomes.iter().all(|&(_, p)| p > 0.0));
        s.play(0);
        s.play(0);
        assert_eq!(s.depth, 3);
        outcomes.clear();
        assert!(!s.chance_outcomes(&mut outcomes));
        assert!(s.outcome().is_some());
    }

    /// Declared utility ranges enclose exact values across one-player, three-player, and zero-sum trees, and `PaidEval` outputs uniform priors.
    #[test]
    fn exact_values_lie_within_declared_ranges_and_evaluator_is_uniform() {
        for chance in [false, true] {
            for seed in 0..10 {
                let p1 = Paid::<1>::new(seed, 3, 3, chance);
                let (lo1, hi1) = p1.utility_range().unwrap();
                let v1 = exact_value(&p1);
                assert!(lo1.of(0) <= v1.of(0) && v1.of(0) <= hi1.of(0));

                let p3 = Paid::<3>::new(seed, 3, 3, chance);
                let (lo3, hi3) = p3.utility_range().unwrap();
                let v3 = exact_value(&p3);
                for c in 0..3_u8 {
                    assert!(lo3.of(c) <= v3.of(c) && v3.of(c) <= hi3.of(c));
                }

                let pz = PaidZeroSum::new(seed, 3, 3, chance);
                let (loz, hiz) = pz.utility_range().unwrap();
                let vz = exact_value(&pz);
                assert!(loz.0 <= vz.0 && vz.0 <= hiz.0);

                let mut out1 = Vec::new();
                PaidEval.evaluate(&[&p1], &mut out1);
                assert_eq!(out1[0].value, GeneralSum([0.0]));
                assert_eq!(out1[0].actions, crate::_testing::legal(&p1));
                assert_eq!(out1[0].priors.len(), out1[0].actions.len());

                let mut outz = Vec::new();
                PaidEval.evaluate(&[&pz], &mut outz);
                assert_eq!(outz[0].value, ZeroSum(0.0));
            }
        }
    }
}
