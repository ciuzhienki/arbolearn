//! Exact backward-induction solver for Solitaire Yahtzee over the 462 dice multisets of size `0..=5`.

mod _cell;

use std::sync::OnceLock;

pub use _cell::{Cell, Moments};

use super::{ALL_OPEN, Rules, UPPER_CAP, YAHTZEE_BOX, Yahtzee};

/// Number of multisets of `0..=5` six-sided dice (`1 + 6 + 21 + 56 + 126 + 252`).
const ALL_MULTISETS: usize = 462;

/// Number of multisets of `0..=4` six-sided dice (`1 + 6 + 21 + 56 + 126`), preceding the five-dice multisets.
const PARTIAL_MULTISETS: usize = 210;

/// Number of multisets of five six-sided dice.
const FIVE_DICE: usize = 252;

/// Sentinel index indicating that a face is absent from a multiset.
const NONE_IDX: u16 = u16::MAX;

/// Precomputed transitions across the 462 multisets of `0..=5` dice, ordered by increasing dice count.
struct Tables {
    /// The 252 five-dice multisets at indices `210..462`.
    rolls: [[u8; 6]; FIVE_DICE],
    /// For each multiset `k` in `0..210` (`|K| < 5`) and face `f` in `0..6`, the index of `K + f`.
    plus: [[u16; 6]; PARTIAL_MULTISETS],
    /// For each multiset `k` in `0..462` and face `f` in `0..6`, the index of `K - f`, or [`NONE_IDX`] when `K[f] == 0`.
    minus: [[u16; 6]; ALL_MULTISETS],
    /// Base-6 lookup from `[u8; 6]` (each count in `0..=5`) to its multiset index in `0..462`.
    lookup: Vec<u16>,
}

/// Encodes face counts `[d0, d1, d2, d3, d4, d5]` (each `0..=5`) into a base-6 key in `0..46_656`.
#[inline]
const fn encode_base6(dice: [u8; 6]) -> usize {
    let [d0, d1, d2, d3, d4, d5] = dice;
    ((((d0 as usize * 6 + d1 as usize) * 6 + d2 as usize) * 6 + d3 as usize) * 6 + d4 as usize) * 6
        + d5 as usize
}

/// Builds and caches the multiset transition tables on first use.
fn tables() -> &'static Tables {
    /// Global cache for the 462-multiset transition graph.
    static TABLES: OnceLock<Tables> = OnceLock::new();
    TABLES.get_or_init(|| {
        let mut all_dice = [[0_u8; 6]; ALL_MULTISETS];
        let mut rolls = [[0_u8; 6]; FIVE_DICE];
        let mut lookup = vec![NONE_IDX; 46_656];
        let mut idx = 0_usize;
        for size in 0..=5_u8 {
            for d0 in 0..=size {
                for d1 in 0..=(size - d0) {
                    for d2 in 0..=(size - d0 - d1) {
                        for d3 in 0..=(size - d0 - d1 - d2) {
                            for d4 in 0..=(size - d0 - d1 - d2 - d3) {
                                let d5 = size - d0 - d1 - d2 - d3 - d4;
                                let d = [d0, d1, d2, d3, d4, d5];
                                all_dice[idx] = d;
                                if size == 5 {
                                    rolls[idx - PARTIAL_MULTISETS] = d;
                                }
                                lookup[encode_base6(d)] = u16::try_from(idx).unwrap_or(NONE_IDX);
                                idx += 1;
                            }
                        }
                    }
                }
            }
        }
        let mut plus = [[0_u16; 6]; PARTIAL_MULTISETS];
        for (k, row) in plus.iter_mut().enumerate() {
            for (f, cell) in row.iter_mut().enumerate() {
                let mut next = all_dice[k];
                next[f] += 1;
                *cell = lookup[encode_base6(next)];
            }
        }
        let mut minus = [[NONE_IDX; 6]; ALL_MULTISETS];
        for (k, row) in minus.iter_mut().enumerate() {
            for (f, cell) in row.iter_mut().enumerate() {
                if all_dice[k][f] > 0 {
                    let mut prev = all_dice[k];
                    prev[f] -= 1;
                    *cell = lookup[encode_base6(prev)];
                }
            }
        }
        Tables {
            rolls,
            plus,
            minus,
            lookup,
        }
    })
}

/// Computes the flat table slot for `(subset, upper, fifty)`.
#[inline]
const fn slot(subset: u16, upper: u8, fifty: bool) -> usize {
    ((((subset as usize) << 6) | (upper as usize)) << 1) | (fifty as usize)
}

/// Computes `L0(R)` across all 252 five-dice rolls `R` by maximizing immediate score plus next-turn value over open categories.
fn compute_l0<C: Cell>(
    rules: Rules,
    table: &[C],
    tabs: &Tables,
    open: u16,
    upper: u8,
    fifty: bool,
) -> [C; FIVE_DICE] {
    if open == 0 {
        return [C::ZERO; FIVE_DICE];
    }
    let mut l0 = [C::WORST; FIVE_DICE];
    for c in 0..13_u8 {
        if (open & (1_u16 << c)) == 0 {
            continue;
        }
        for (val_out, &dice) in l0.iter_mut().zip(tabs.rolls.iter()) {
            if !Yahtzee::allowed(rules, open, fifty, dice, c) {
                continue;
            }
            let (reward, next_open, next_upper, next_fifty) =
                Yahtzee::score_turn(rules, open, upper, fifty, dice, c);
            let total = table[slot(next_open, next_upper, next_fifty)].after(f64::from(reward));
            *val_out = val_out.better(total);
        }
    }
    l0
}

/// Computes `expect(K)` for all 462 multisets `K` from a five-dice leaf array `leaf`.
fn compute_expect<C: Cell>(tabs: &Tables, leaf: &[C; FIVE_DICE]) -> [C; ALL_MULTISETS] {
    let mut expect = [C::ZERO; ALL_MULTISETS];
    expect[PARTIAL_MULTISETS..ALL_MULTISETS].copy_from_slice(leaf);
    for k in (0..PARTIAL_MULTISETS).rev() {
        expect[k] = C::mean(tabs.plus[k].map(|next| expect[usize::from(next)]));
    }
    expect
}

/// Computes `best(K) = max(expect(K), max_f best(K - f))` over all sub-multisets of `K`.
fn compute_best<C: Cell>(tabs: &Tables, expect: &[C; ALL_MULTISETS]) -> [C; ALL_MULTISETS] {
    let mut best = *expect;
    for k in 1..ALL_MULTISETS {
        let mut b = best[k];
        for &prev in &tabs.minus[k] {
            if prev != NONE_IDX {
                b = b.better(best[usize::from(prev)]);
            }
        }
        best[k] = b;
    }
    best
}

/// Solves all decision and chance arrays within the single turn `(open, upper, fifty)`.
fn build_turn<C: Cell>(
    rules: Rules,
    table: &[C],
    tabs: &Tables,
    open: u16,
    upper: u8,
    fifty: bool,
) -> Turn<C> {
    let l0 = compute_l0(rules, table, tabs, open, upper, fifty);
    let expect0 = compute_expect(tabs, &l0);
    let best0 = compute_best(tabs, &expect0);
    let l1: [C; FIVE_DICE] = std::array::from_fn(|r| l0[r].better(best0[PARTIAL_MULTISETS + r]));
    let expect1 = compute_expect(tabs, &l1);
    let best1 = compute_best(tabs, &expect1);
    let l2: [C; FIVE_DICE] =
        std::array::from_fn(|r| l0[r].better(l1[r]).better(best1[PARTIAL_MULTISETS + r]));
    let expect2 = compute_expect(tabs, &l2);
    Turn {
        l0,
        l1,
        l2,
        expect0,
        expect1,
        expect2,
    }
}

/// Solved expectation and decision arrays for every state within a single turn `(open, upper, fifty)`.
#[derive(Clone, Debug)]
pub struct Turn<C = f64> {
    /// Optimal decision values with zero rerolls left (`rolls == 0, rolling == false`).
    l0: [C; FIVE_DICE],
    /// Optimal decision values with one reroll left (`rolls == 1, rolling == false`).
    l1: [C; FIVE_DICE],
    /// Optimal decision values with two rerolls left (`rolls == 2, rolling == false`).
    l2: [C; FIVE_DICE],
    /// Chance values before the third roll (`rolls == 1, rolling == true`).
    expect0: [C; ALL_MULTISETS],
    /// Chance values before the second roll (`rolls == 2, rolling == true`).
    expect1: [C; ALL_MULTISETS],
    /// Chance values before the first roll (`rolls == 3, rolling == true`).
    expect2: [C; ALL_MULTISETS],
}

impl<C: Cell> Turn<C> {
    /// Returns the exact optimal expected future points of `state` within this turn.
    #[must_use]
    pub fn value(&self, state: &Yahtzee) -> C {
        if state.open == 0 {
            return C::ZERO;
        }
        let tabs = tables();
        let idx = usize::from(tabs.lookup[encode_base6(state.dice)]);
        if state.rolling {
            match state.rolls {
                1 => self.expect0[idx],
                2 => self.expect1[idx],
                3 => self.expect2[idx],
                _ => C::ZERO,
            }
        } else {
            let roll_idx = idx.saturating_sub(PARTIAL_MULTISETS);
            match state.rolls {
                0 => self.l0[roll_idx],
                1 => self.l1[roll_idx],
                _ => self.l2[roll_idx],
            }
        }
    }
}

/// Exact dynamic-programming table of start-of-turn optimal expected future scores across subsets of an open-category mask.
#[derive(Clone, Debug)]
pub struct Table<C> {
    /// Rule variant for which `table` was solved.
    rules: Rules,
    /// Dense table of length `8192 * 64 * 2` indexed by `(subset, upper, fifty)` via [`slot`].
    table: Vec<C>,
}

/// The solution of the expected points.
pub type Solver = Table<f64>;

impl<C: Cell> Table<C> {
    /// Solves start-of-turn optimal expected future points for all subsets of `open`, `upper` in `0..=63`, and reachable `fifty` flags, parallelized per popcount layer.
    #[must_use]
    pub fn new(rules: Rules, open: u16) -> Self {
        let open = open & ALL_OPEN;
        let tabs = tables();
        let mut table = vec![C::ZERO; (usize::from(ALL_OPEN) + 1) * 64 * 2];
        let mut layers: [Vec<u16>; 14] = std::array::from_fn(|_| Vec::new());
        let mut sub = open;
        while sub != 0 {
            layers[sub.count_ones() as usize].push(sub);
            sub = (sub - 1) & open;
        }
        for layer in &mut layers {
            layer.reverse();
        }
        let threads = std::thread::available_parallelism().map_or(1, std::num::NonZero::get);
        for layer in &layers[1..] {
            if layer.is_empty() {
                continue;
            }
            let chunk_size = layer.len().div_ceil(threads);
            let mut computed = vec![([C::ZERO; 64], [C::ZERO; 64]); layer.len()];
            let table_ref: &[C] = &table;
            std::thread::scope(|scope| {
                for (subsets, out_chunk) in layer
                    .chunks(chunk_size)
                    .zip(computed.chunks_mut(chunk_size))
                {
                    scope.spawn(move || {
                        for (&subset, out_pair) in subsets.iter().zip(out_chunk.iter_mut()) {
                            for upper in 0..=UPPER_CAP {
                                out_pair.0[usize::from(upper)] =
                                    build_turn(rules, table_ref, tabs, subset, upper, false)
                                        .expect2[0];
                            }
                            if rules.extra() && (subset & (1_u16 << YAHTZEE_BOX)) == 0 {
                                for upper in 0..=UPPER_CAP {
                                    out_pair.1[usize::from(upper)] =
                                        build_turn(rules, table_ref, tabs, subset, upper, true)
                                            .expect2[0];
                                }
                            }
                        }
                    });
                }
            });
            for (&subset, &(plain_row, fifty_row)) in layer.iter().zip(computed.iter()) {
                for upper in 0..=UPPER_CAP {
                    table[slot(subset, upper, false)] = plain_row[usize::from(upper)];
                }
                if rules.extra() && (subset & (1_u16 << YAHTZEE_BOX)) == 0 {
                    for upper in 0..=UPPER_CAP {
                        table[slot(subset, upper, true)] = fifty_row[usize::from(upper)];
                    }
                }
            }
        }
        Self { rules, table }
    }

    /// Builds the exact [`Turn`] value tables for `(open, upper, fifty)` from the solved next-turn table.
    #[must_use]
    pub fn turn(&self, open: u16, upper: u8, fifty: bool) -> Turn<C> {
        let open = open & ALL_OPEN;
        let upper = upper.min(UPPER_CAP);
        let fifty = self.rules.extra() && fifty;
        build_turn(self.rules, &self.table, tables(), open, upper, fifty)
    }

    /// Returns the exact optimal expected future points of `state` (zero when `state.open == 0`).
    #[must_use]
    pub fn value(&self, state: &Yahtzee) -> C {
        if state.open == 0 {
            return C::ZERO;
        }
        self.turn(state.open, state.upper, state.fifty).value(state)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Instant;

    use super::*;
    use crate::game::{Game, Utility};

    /// Computes exact expectimax value for player `0` using only [`Game`] trait methods and memoizing on [`Game::key`].
    fn expectimax<G: Game>(state: &G, memo: &mut HashMap<u128, f64>) -> f64 {
        if let Some(u) = state.outcome() {
            return u.of(0);
        }
        if let Some(k) = state.key()
            && let Some(&v) = memo.get(&k)
        {
            return v;
        }
        let step = |action: G::Action, memo: &mut HashMap<u128, f64>| {
            let (r, g) = if G::REWARDS {
                state.reward(action)
            } else {
                (G::Utility::zero(), 1.0)
            };
            let mut child = state.clone();
            child.play(action);
            r.of(0) + g * expectimax(&child, memo)
        };
        let mut outcomes = Vec::new();
        let value = if state.chance_outcomes(&mut outcomes) {
            let total: f64 = outcomes.iter().map(|&(_, p)| p).sum();
            outcomes
                .into_iter()
                .map(|(a, p)| (p / total) * step(a, memo))
                .sum()
        } else {
            let mut actions = Vec::new();
            state.legal_actions(&mut actions);
            actions
                .into_iter()
                .map(|a| step(a, memo))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        if let Some(k) = state.key() {
            memo.insert(k, value);
        }
        value
    }

    /// Builds an arbitrary mid-turn [`Yahtzee`] state for endgame tests.
    const fn pos(
        rules: Rules,
        open: u16,
        upper: u8,
        fifty: bool,
        dice: [u8; 6],
        rolls: u8,
        rolling: bool,
    ) -> Yahtzee {
        Yahtzee {
            rules,
            open,
            upper,
            fifty,
            dice,
            rolls,
            rolling,
        }
    }

    /// Compares [`Solver`] against generic [`Game`] expectimax on one-category endgames across both rule sets, including states where the upper bonus, joker, and extra Yahtzee bonus change optimal play.
    #[test]
    fn solver_matches_generic_game_expectimax_on_endgames() {
        let (o, u, p) = (Rules::Official, Rules::UpperFirst, Rules::Plain);
        let cases = [
            pos(o, 1 << 10, 63, true, [4, 1, 0, 0, 0, 0], 1, false),
            pos(o, 1 << 10, 63, false, [4, 1, 0, 0, 0, 0], 1, false),
            pos(p, 1 << 10, 63, false, [4, 1, 0, 0, 0, 0], 1, false),
            pos(o, 1 << 8, 40, true, [3, 0, 0, 0, 0, 0], 2, true),
            pos(p, 1 << 8, 40, false, [3, 0, 0, 0, 0, 0], 2, true),
            pos(o, 1 << 5, 51, true, [0, 0, 0, 2, 2, 1], 1, false),
            pos(o, 1 << 4 | 1 << 12, 20, true, [0, 0, 0, 0, 4, 1], 1, false),
            pos(u, 1 << 4 | 1 << 12, 20, true, [0, 0, 0, 0, 4, 1], 1, false),
            pos(p, 1 << 5, 51, false, [0, 0, 0, 0, 0, 3], 2, true),
        ];
        for state in cases {
            let solver = Solver::new(state.rules, state.open);
            let solved = solver.value(&state);
            let reference = expectimax(&state, &mut HashMap::new());
            assert!(
                (solved - reference).abs() < 1e-11,
                "{state:?}: solver = {solved}, expectimax = {reference}"
            );
            let (lo, hi) = state.utility_range().unwrap();
            assert!(lo.0[0] <= solved && solved <= hi.0[0]);
        }
        assert_eq!(
            Solver::new(Rules::Official, 0).value(&Yahtzee::turn(Rules::Official, 0, 63, true)),
            0.0
        );
    }

    /// The value of the whole game under each set of rules equals the published one: 254.5896 for the rules of Verhoeff, 245.87 without extra Yahtzees (Glenn, 2006), and for [`Rules::UpperFirst`] the exact fraction of Liese and Kelly, which <https://www-set.win.tue.nl/~wstomv/misc/yahtzee/trivia.html> prints beside the value of Verhoeff although the two differ in the fourth decimal.
    #[test]
    #[ignore = "solves the whole game; run in release mode"]
    fn full_game_expected_scores_match_the_literature() {
        for (rules, published, tolerance) in [
            (Rules::Official, 254.5896, 5e-5),
            (Rules::UpperFirst, 254.589_373_883_659_9, 1e-9),
            (Rules::Plain, 245.87, 5e-3),
        ] {
            let start = Instant::now();
            let value = Solver::new(rules, ALL_OPEN).value(&Yahtzee::new(rules));
            println!("{rules:?}: {value:.12} in {:?}", start.elapsed());
            assert!(
                (value - published).abs() < tolerance,
                "{rules:?}: {value} against {published}"
            );
        }
    }

    /// Moves of equal value leave the variance of the final score of optimal play open within a narrow range, which holds both published figures, the deviation 59.6117 and the variance 3553.52.
    #[test]
    #[ignore = "solves the whole game; run in release mode"]
    fn full_game_deviation_matches_the_literature() {
        let moments =
            Table::<Moments>::new(Rules::Official, ALL_OPEN).value(&Yahtzee::new(Rules::Official));
        let (low, high) = moments.variances();
        println!(
            "variance from {low} to {high}, deviation from {} to {}",
            low.sqrt(),
            high.sqrt()
        );
        assert!((moments.value - 254.5896).abs() < 5e-5);
        assert!(low.sqrt() < 59.6118 && high.sqrt() >= 59.6117);
        assert!(low < 3553.525 && high >= 3553.515);
        assert!(high - low < 0.05);
    }
}
