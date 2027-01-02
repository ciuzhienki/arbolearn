//! Solitaire Yahtzee under Verhoeff's rules (<https://www-set.win.tue.nl/~wstomv/misc/yahtzee/rules.html>), with an exact backward-induction solver.
//!
//! Five six-sided dice are rolled up to three times per turn across thirteen turns, each turn closing one open category. Points are paid as undiscounted edge rewards on [`Move::Score`], and the terminal outcome is zero.

mod _solver;
pub use _solver::{Moments, Solver, Table, Turn};

use crate::game::{Game, GeneralSum, Player};

/// Factorials `0!..=5!`, used for multinomial roll probabilities.
const FACT: [u32; 6] = [1, 1, 2, 6, 24, 120];

/// Powers `6^0..=6^5`, the denominators of multinomial roll probabilities.
const POW6: [u32; 6] = [1, 6, 36, 216, 1296, 7776];

/// Largest category points achievable in one turn for categories `0..=12`.
const MAX_CATEGORY: [u32; 13] = [5, 10, 15, 20, 25, 30, 30, 30, 25, 30, 40, 50, 30];

/// Bitmask of all thirteen categories `0..=12`.
const ALL_OPEN: u16 = 0x1fff;

/// Bitmask of the six upper categories `0..=5`.
const UPPER_MASK: u16 = 0x003f;

/// Index of the Yahtzee category.
const YAHTZEE_BOX: u8 = 11;

/// Cap on tracked upper-section category points, where the 35-point upper bonus triggers.
const UPPER_CAP: u8 = 63;

/// Whether extra Yahtzee bonuses and free-choice jokers apply.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Rules {
    /// Extra 100-point Yahtzee bonuses after scoring 50 in the Yahtzee box, and jokers in categories `8..=10` when both the Yahtzee box and the matching upper box are closed.
    Official,
    /// [`Rules::Official`], except that five equal dice that earn the extra Yahtzee bonus must be scored in the matching upper box while it is open.
    UpperFirst,
    /// Neither extra Yahtzee bonuses nor jokers.
    Plain,
}

impl Rules {
    /// Whether extra Yahtzee bonuses and jokers apply.
    const fn extra(self) -> bool {
        !matches!(self, Self::Plain)
    }
}

/// A player decision or nature roll in Solitaire Yahtzee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Move {
    /// Keeps the given sub-multiset of fewer than five dice and rerolls the rest.
    Keep([u8; 6]),
    /// Scores the five dice on the table in open category `0..=12` and advances to the next turn.
    Score(u8),
    /// Nature's roll of the missing dice, given as the face counts added to the kept dice.
    Roll([u8; 6]),
}

/// A Markov state of Solitaire Yahtzee.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Yahtzee {
    /// The active rule variant.
    pub rules: Rules,
    /// Bit `c` is set while category `c` (`0..=12`) is open; all thirteen bits are set at the start of a game.
    pub open: u16,
    /// Total category points scored in upper categories `0..=5` so far, capped at `63`.
    pub upper: u8,
    /// Whether category `11` was scored with `50`; always `false` under [`Rules::Plain`].
    pub fifty: bool,
    /// Counts of faces `1..=6`: the kept dice while `rolling`, otherwise the five dice on the table.
    pub dice: [u8; 6],
    /// Rolls left in this turn, including the pending roll while `rolling`.
    pub rolls: u8,
    /// Whether nature is about to roll the missing dice.
    pub rolling: bool,
}

impl Yahtzee {
    /// Creates the initial state of a thirteen-turn game under `rules`.
    #[must_use]
    pub const fn new(rules: Rules) -> Self {
        Self::turn(rules, ALL_OPEN, 0, false)
    }

    /// Creates the start of a turn with `open`, `upper`, and `fifty`, normalizing a finished state (`open == 0`) to `rolls = 0` and `rolling = false`.
    #[must_use]
    pub const fn turn(rules: Rules, open: u16, upper: u8, fifty: bool) -> Self {
        let open = open & ALL_OPEN;
        let upper = if upper > UPPER_CAP { UPPER_CAP } else { upper };
        let fifty = rules.extra() && fifty;
        if open == 0 {
            Self {
                rules,
                open: 0,
                upper,
                fifty,
                dice: [0; 6],
                rolls: 0,
                rolling: false,
            }
        } else {
            Self {
                rules,
                open,
                upper,
                fifty,
                dice: [0; 6],
                rolls: 3,
                rolling: true,
            }
        }
    }

    /// Returns `(category_points, extra_points)` for scoring `self.dice` in `category`, where `extra_points` sums any 35-point upper bonus and 100-point extra Yahtzee bonus.
    #[must_use]
    pub fn points(&self, category: u8) -> (u32, u32) {
        Self::score(
            self.rules, self.open, self.upper, self.fifty, self.dice, category,
        )
    }

    /// Single scoring implementation shared by [`Yahtzee::points`], [`Game`], and [`Solver`].
    #[inline]
    pub(super) fn score(
        rules: Rules,
        open: u16,
        upper: u8,
        fifty: bool,
        dice: [u8; 6],
        category: u8,
    ) -> (u32, u32) {
        let [d0, d1, d2, d3, d4, d5] = dice;
        let sum = u32::from(d0)
            + 2 * u32::from(d1)
            + 3 * u32::from(d2)
            + 4 * u32::from(d3)
            + 5 * u32::from(d4)
            + 6 * u32::from(d5);
        let five_face = dice
            .iter()
            .position(|&c| c == 5)
            .and_then(|i| u8::try_from(i).ok());
        let joker = match (rules, five_face) {
            (Rules::Plain, _) | (_, None) => false,
            (_, Some(face)) => {
                (open & (1_u16 << YAHTZEE_BOX)) == 0 && (open & (1_u16 << face)) == 0
            }
        };
        let cat = match category {
            0..=5 => (u32::from(category) + 1) * u32::from(dice[usize::from(category)]),
            6 if dice.iter().any(|&c| c >= 3) => sum,
            7 if dice.iter().any(|&c| c >= 4) => sum,
            8 if joker || (dice.contains(&3) && dice.contains(&2)) => 25,
            9 if joker || (0..3).any(|s| dice[s..s + 4].iter().all(|&c| c > 0)) => 30,
            10 if joker || (0..2).any(|s| dice[s..s + 5].iter().all(|&c| c > 0)) => 40,
            11 if five_face.is_some() => 50,
            12 => sum,
            _ => 0,
        };
        let upper_bonus =
            if category <= 5 && upper < UPPER_CAP && u32::from(upper) + cat >= u32::from(UPPER_CAP)
            {
                35
            } else {
                0
            };
        let extra_yahtzee =
            if rules.extra() && fifty && five_face.is_some() && category != YAHTZEE_BOX {
                100
            } else {
                0
            };
        (cat, upper_bonus + extra_yahtzee)
    }

    /// Whether the rules let `dice` be scored in the open `category`; shared by [`Game`] and [`Solver`].
    #[inline]
    pub(super) fn allowed(
        rules: Rules,
        open: u16,
        fifty: bool,
        dice: [u8; 6],
        category: u8,
    ) -> bool {
        if !(matches!(rules, Rules::UpperFirst) && fifty) {
            return true;
        }
        (0..6_u8)
            .zip(dice)
            .all(|(face, n)| n < 5 || face == category || open & (1_u16 << face) == 0)
    }

    /// Computes `(total_reward, next_open, next_upper, next_fifty)` when scoring `dice` in `category`.
    #[inline]
    pub(super) fn score_turn(
        rules: Rules,
        open: u16,
        upper: u8,
        fifty: bool,
        dice: [u8; 6],
        category: u8,
    ) -> (u32, u16, u8, bool) {
        let (cat, extra) = Self::score(rules, open, upper, fifty, dice, category);
        let next_open = open & !(1_u16 << category);
        let next_upper = if category <= 5 {
            u8::try_from((u32::from(upper) + cat).min(u32::from(UPPER_CAP))).unwrap_or(UPPER_CAP)
        } else {
            upper
        };
        let next_fifty = rules.extra() && (fifty || (category == YAHTZEE_BOX && cat == 50));
        (cat + extra, next_open, next_upper, next_fifty)
    }
}

/// Calls `f` with every multiset of `missing` rolled dice (`0..=5`) and its multinomial probability.
fn each_roll(missing: u8, mut f: impl FnMut([u8; 6], f64)) {
    let m = missing.min(5);
    let num = FACT[usize::from(m)];
    let den = f64::from(POW6[usize::from(m)]);
    for r0 in 0..=m {
        for r1 in 0..=(m - r0) {
            for r2 in 0..=(m - r0 - r1) {
                for r3 in 0..=(m - r0 - r1 - r2) {
                    for r4 in 0..=(m - r0 - r1 - r2 - r3) {
                        let r5 = m - r0 - r1 - r2 - r3 - r4;
                        let ways = num
                            / (FACT[usize::from(r0)]
                                * FACT[usize::from(r1)]
                                * FACT[usize::from(r2)]
                                * FACT[usize::from(r3)]
                                * FACT[usize::from(r4)]
                                * FACT[usize::from(r5)]);
                        f([r0, r1, r2, r3, r4, r5], f64::from(ways) / den);
                    }
                }
            }
        }
    }
}

impl Game for Yahtzee {
    type Action = Move;
    type Utility = GeneralSum<1>;
    const REWARDS: bool = true;

    fn to_move(&self) -> Player {
        0
    }

    fn legal_actions(&self, out: &mut Vec<Move>) {
        if self.open == 0 {
            return;
        }
        if self.rolling {
            let kept: u8 = self.dice.iter().sum();
            each_roll(5_u8.saturating_sub(kept), |r, _| out.push(Move::Roll(r)));
            return;
        }
        for c in 0..13_u8 {
            if (self.open & (1_u16 << c)) != 0
                && Self::allowed(self.rules, self.open, self.fifty, self.dice, c)
            {
                out.push(Move::Score(c));
            }
        }
        if self.rolls > 0 {
            let [d0, d1, d2, d3, d4, d5] = self.dice;
            for k0 in 0..=d0 {
                for k1 in 0..=d1 {
                    for k2 in 0..=d2 {
                        for k3 in 0..=d3 {
                            for k4 in 0..=d4 {
                                for k5 in 0..=d5 {
                                    if k0 + k1 + k2 + k3 + k4 + k5 < 5 {
                                        out.push(Move::Keep([k0, k1, k2, k3, k4, k5]));
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    fn play(&mut self, action: Move) {
        match action {
            Move::Roll(rolled) => {
                for (d, r) in self.dice.iter_mut().zip(rolled) {
                    *d += r;
                }
                self.rolls -= 1;
                self.rolling = false;
            }
            Move::Keep(kept) => {
                self.dice = kept;
                self.rolling = true;
            }
            Move::Score(c) => {
                let (_, next_open, next_upper, next_fifty) =
                    Self::score_turn(self.rules, self.open, self.upper, self.fifty, self.dice, c);
                *self = Self::turn(self.rules, next_open, next_upper, next_fifty);
            }
        }
    }

    fn outcome(&self) -> Option<GeneralSum<1>> {
        (self.open == 0).then_some(GeneralSum([0.0]))
    }

    fn reward(&self, action: Move) -> (GeneralSum<1>, f64) {
        match action {
            Move::Score(c) => {
                let (cat, extra) = self.points(c);
                (GeneralSum([f64::from(cat + extra)]), 1.0)
            }
            Move::Keep(_) | Move::Roll(_) => (GeneralSum([0.0]), 1.0),
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(Move, f64)>) -> bool {
        if self.open == 0 || !self.rolling {
            return false;
        }
        let kept: u8 = self.dice.iter().sum();
        each_roll(5_u8.saturating_sub(kept), |r, p| {
            out.push((Move::Roll(r), p));
        });
        true
    }

    fn key(&self) -> Option<u128> {
        let [d0, d1, d2, d3, d4, d5] = self.dice;
        Some(
            u128::from(self.open)
                | (u128::from(self.upper) << 16)
                | (u128::from(self.rolls) << 24)
                | (u128::from(self.fifty) << 32)
                | (u128::from(self.rolling) << 33)
                | ((self.rules as u128) << 34)
                | (u128::from(d0) << 40)
                | (u128::from(d1) << 48)
                | (u128::from(d2) << 56)
                | (u128::from(d3) << 64)
                | (u128::from(d4) << 72)
                | (u128::from(d5) << 80),
        )
    }

    fn utility_range(&self) -> Option<(GeneralSum<1>, GeneralSum<1>)> {
        let mut max = 0_u32;
        for (c, &best) in MAX_CATEGORY.iter().enumerate() {
            if (self.open & (1_u16 << c)) != 0 {
                max += best;
            }
        }
        if self.upper < UPPER_CAP && (self.open & UPPER_MASK) != 0 {
            max += 35;
        }
        if self.rules.extra() && (self.fifty || (self.open & (1_u16 << YAHTZEE_BOX)) != 0) {
            let non_yahtzee = (self.open & ALL_OPEN & !(1_u16 << YAHTZEE_BOX)).count_ones();
            max += 100 * non_yahtzee;
        }
        Some((GeneralSum([0.0]), GeneralSum([f64::from(max)])))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Asserts that `points(cat)` on a decision state with `(rules, open, upper, fifty, dice)` equals `want`.
    fn check(
        rules: Rules,
        open: u16,
        upper: u8,
        fifty: bool,
        dice: [u8; 6],
        cat: u8,
        want: (u32, u32),
    ) {
        let s = Yahtzee {
            rules,
            open,
            upper,
            fifty,
            dice,
            rolls: 0,
            rolling: false,
        };
        assert_eq!(s.points(cat), want, "{s:?} cat {cat}");
    }

    /// Table of scoring cases covering every category, jokers, extra Yahtzee bonuses, and the one-time upper bonus.
    #[test]
    fn scoring_covers_jokers_extra_bonuses_and_one_time_upper_bonus() {
        let (o, p) = (Rules::Official, Rules::Plain);
        check(o, ALL_OPEN, 0, false, [3, 0, 2, 0, 0, 0], 0, (3, 0));
        check(o, ALL_OPEN, 59, false, [3, 0, 2, 0, 0, 0], 0, (3, 0));
        check(o, ALL_OPEN, 60, false, [3, 0, 2, 0, 0, 0], 0, (3, 35));
        check(o, ALL_OPEN, 63, false, [0, 0, 0, 0, 0, 5], 5, (30, 0));
        check(p, ALL_OPEN, 0, false, [0, 3, 1, 1, 0, 0], 6, (13, 0));
        check(p, ALL_OPEN, 0, false, [0, 2, 2, 1, 0, 0], 6, (0, 0));
        check(p, ALL_OPEN, 0, false, [0, 0, 0, 4, 1, 0], 7, (21, 0));
        check(p, ALL_OPEN, 0, false, [0, 0, 0, 3, 2, 0], 7, (0, 0));
        check(p, ALL_OPEN, 0, false, [1, 1, 1, 1, 0, 1], 12, (16, 0));
        check(p, ALL_OPEN, 0, false, [0, 3, 0, 0, 2, 0], 8, (25, 0));
        check(p, ALL_OPEN, 0, false, [1, 1, 1, 1, 0, 1], 9, (30, 0));
        check(p, ALL_OPEN, 0, false, [1, 0, 1, 1, 1, 1], 9, (30, 0));
        check(p, ALL_OPEN, 0, false, [1, 1, 0, 1, 1, 1], 9, (0, 0));
        check(p, ALL_OPEN, 0, false, [0, 1, 1, 1, 1, 1], 10, (40, 0));
        check(p, ALL_OPEN, 0, false, [1, 1, 1, 1, 0, 1], 10, (0, 0));
        check(o, ALL_OPEN, 0, false, [0, 0, 5, 0, 0, 0], 11, (50, 0));
        check(o, ALL_OPEN, 0, false, [0, 0, 4, 1, 0, 0], 11, (0, 0));
        // Five equal dice in full house without joker (Plain, Yahtzee open, or matching upper box open).
        check(p, 1 << 8, 0, false, [0, 0, 5, 0, 0, 0], 8, (0, 0));
        check(
            o,
            (1 << 8) | (1 << 11),
            0,
            false,
            [0, 0, 5, 0, 0, 0],
            8,
            (0, 0),
        );
        check(
            o,
            (1 << 8) | (1 << 2),
            0,
            true,
            [0, 0, 5, 0, 0, 0],
            8,
            (0, 100),
        );
        // Five equal dice with joker (both Yahtzee box and matching upper box closed), with and without fifty.
        check(o, 1 << 8, 0, false, [0, 0, 5, 0, 0, 0], 8, (25, 0));
        check(o, 1 << 8, 0, true, [0, 0, 5, 0, 0, 0], 8, (25, 100));
        check(o, 1 << 9, 0, false, [0, 0, 5, 0, 0, 0], 9, (30, 0));
        check(o, 1 << 10, 0, true, [0, 0, 5, 0, 0, 0], 10, (40, 100));
        // Extra Yahtzee bonus combined with upper bonus, and absent under Plain.
        check(o, 1 << 5, 40, true, [0, 0, 0, 0, 0, 5], 5, (30, 135));
        check(p, 1 << 5, 40, false, [0, 0, 0, 0, 0, 5], 5, (30, 35));

        let mut s = Yahtzee {
            rules: Rules::Official,
            open: (1 << 4) | (1 << 5),
            upper: 50,
            fifty: false,
            dice: [0, 0, 0, 0, 3, 2],
            rolls: 0,
            rolling: false,
        };
        assert_eq!(s.reward(Move::Score(4)), (GeneralSum([50.0]), 1.0));
        s.play(Move::Score(4));
        assert_eq!((s.upper, s.open, s.rolls, s.rolling), (63, 1 << 5, 3, true));
        s.play(Move::Roll([0, 0, 0, 0, 0, 5]));
        assert_eq!(s.reward(Move::Score(5)), (GeneralSum([30.0]), 1.0));
        s.play(Move::Score(5));
        assert_eq!(s.outcome(), Some(GeneralSum([0.0])));
        assert_eq!((s.rolls, s.rolling), (0, false));
    }

    /// The first roll lists 252 distinct multisets whose probabilities sum to 1, and partial rerolls sum to 1 as well.
    #[test]
    fn chance_outcomes_have_252_first_rolls_and_unit_probability_sum() {
        let start = Yahtzee::new(Rules::Official);
        let mut outcomes = Vec::new();
        assert!(start.chance_outcomes(&mut outcomes));
        assert_eq!(outcomes.len(), 252);
        let legal = crate::_testing::legal(&start);
        let actions: Vec<Move> = outcomes.iter().map(|&(a, _)| a).collect();
        assert_eq!(legal, actions);
        let sum: f64 = outcomes.iter().map(|&(_, p)| p).sum();
        assert!((sum - 1.0).abs() < 1e-12, "sum = {sum}");

        for (kept, expected_len) in [
            ([1, 0, 0, 0, 0, 0], 126),
            ([1, 1, 0, 0, 0, 0], 56),
            ([2, 1, 0, 0, 0, 0], 21),
            ([2, 2, 0, 0, 0, 0], 6),
        ] {
            let s = Yahtzee {
                dice: kept,
                rolls: 2,
                rolling: true,
                ..start
            };
            outcomes.clear();
            assert!(s.chance_outcomes(&mut outcomes));
            assert_eq!(outcomes.len(), expected_len);
            let total: f64 = outcomes.iter().map(|&(_, p)| p).sum();
            assert!((total - 1.0).abs() < 1e-12);
        }
        let solver = crate::_testing::yahtzee::Solver::new(Rules::Plain, 1);
        let one = Yahtzee::turn(Rules::Plain, 1, 0, false);
        assert!((solver.turn(1, 0, false).value(&one) - solver.value(&one)).abs() < 1e-12);
    }
}
