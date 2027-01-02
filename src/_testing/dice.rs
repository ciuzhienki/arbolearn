//! A small dice game with chance nodes, solved exactly by expectimax in tests.
//!
//! Two players take turns for a fixed number of rounds. The player to move holds, scoring one point, rolls one of two dice, or pushes, scoring one point and rolling the safe die; nature then chooses the points of the die: the safe die gives 0, 1, or 2 points with equal probability, and the risky die gives 0, 3, or 5 points with probabilities 0.5, 0.3, and 0.2. The player with more points at the end wins. Equal scores reached by different moves share one key, and a push reaches the afterstate that rolling the safe die reaches from one point more, so the graph has transpositions at decision and chance nodes alike.

use std::collections::HashMap;

use crate::game::{Game, Player, ZeroSum};

/// Holding scores one point.
pub const HOLD: u8 = 0;
/// Rolling the safe die.
pub const SAFE: u8 = 1;
/// Rolling the risky die.
pub const RISKY: u8 = 2;
/// Scoring one point and rolling the safe die, which reaches the afterstates of the safe die from a point behind.
pub const PUSH: u8 = 3;
/// The outcome of a roll that scores `points`, as an action of nature.
pub const fn face(points: u8) -> u8 {
    10 + points
}

const SAFE_FACES: [(u8, f64); 3] = [(0, 1.0), (1, 1.0), (2, 1.0)];
const RISKY_FACES: [(u8, f64); 3] = [(0, 0.5), (3, 0.3), (5, 0.2)];

/// A position: the scores, the plies played, and the die in the air, if any.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Dice {
    pub scores: [u8; 2],
    /// Decisions made so far; the game ends after `2 * rounds`.
    pub plies: u8,
    pub rounds: u8,
    /// The die that the last decision rolled, while nature has not chosen its points.
    pub rolling: Option<u8>,
}

impl Dice {
    pub fn new(rounds: u8) -> Self {
        Self {
            scores: [0, 0],
            plies: 0,
            rounds,
            rolling: None,
        }
    }

    fn mover(&self) -> usize {
        (self.plies % 2) as usize
    }

    fn faces(die: u8) -> &'static [(u8, f64)] {
        if die == SAFE {
            &SAFE_FACES
        } else {
            &RISKY_FACES
        }
    }

    /// The exact value for the first player, by expectimax with a memo on the key.
    pub fn expectimax(&self) -> f64 {
        self.solve(&mut HashMap::new())
    }

    fn solve(&self, memo: &mut HashMap<u128, f64>) -> f64 {
        if let Some(u) = self.outcome() {
            return u.0;
        }
        let key = self.key().unwrap_or(0);
        if let Some(&v) = memo.get(&key) {
            return v;
        }
        let mut outcomes = Vec::new();
        let value = if self.chance_outcomes(&mut outcomes) {
            let total: f64 = outcomes.iter().map(|o| o.1).sum();
            outcomes
                .iter()
                .map(|&(a, p)| {
                    let mut next = *self;
                    next.play(a);
                    p / total * next.solve(memo)
                })
                .sum()
        } else {
            let values = [HOLD, SAFE, RISKY, PUSH].map(|a| {
                let mut next = *self;
                next.play(a);
                next.solve(memo)
            });
            if self.mover() == 0 {
                values.into_iter().fold(f64::NEG_INFINITY, f64::max)
            } else {
                values.into_iter().fold(f64::INFINITY, f64::min)
            }
        };
        memo.insert(key, value);
        value
    }
}

impl Game for Dice {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.mover() as Player
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_some() {
            return;
        }
        match self.rolling {
            Some(die) => out.extend(Self::faces(die).iter().map(|&(points, _)| face(points))),
            None => out.extend([HOLD, SAFE, RISKY, PUSH]),
        }
    }

    fn play(&mut self, action: u8) {
        let first_moves = self.mover() == 0;
        let [first, second] = &mut self.scores;
        let (current, previous) = if first_moves {
            (first, second)
        } else {
            (second, first)
        };
        match self.rolling.take() {
            // The roll scores for the player who chose it, who moved one ply ago.
            Some(_) => *previous += action - 10,
            None => {
                self.plies += 1;
                match action {
                    HOLD => *current += 1,
                    PUSH => {
                        *current += 1;
                        self.rolling = Some(SAFE);
                    }
                    die => self.rolling = Some(die),
                }
            }
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.rolling.is_none() && self.plies >= 2 * self.rounds).then(|| {
            ZeroSum(match self.scores[0].cmp(&self.scores[1]) {
                std::cmp::Ordering::Greater => 1.0,
                std::cmp::Ordering::Less => -1.0,
                std::cmp::Ordering::Equal => 0.0,
            })
        })
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        let Some(die) = self.rolling else {
            return false;
        };
        out.extend(
            Self::faces(die)
                .iter()
                .map(|&(points, p)| (face(points), p)),
        );
        true
    }

    fn key(&self) -> Option<u128> {
        let rolling = u128::from(self.rolling.unwrap_or(0));
        Some(
            u128::from(self.scores[0])
                | u128::from(self.scores[1]) << 8
                | u128::from(self.plies) << 16
                | u128::from(self.rounds) << 24
                | rolling << 32,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_roll_scores_for_the_player_who_chose_it() {
        let mut d = Dice::new(1);
        d.play(RISKY);
        assert!(d.chance_outcomes(&mut Vec::new()));
        assert_eq!(crate::_testing::legal(&d), vec![face(0), face(3), face(5)]);
        d.play(face(5));
        d.play(HOLD);
        assert_eq!(d.scores, [5, 1]);
        assert_eq!(d.outcome(), Some(ZeroSum(1.0)));
    }

    #[test]
    fn expectimax_values_the_last_ply_by_its_best_die() {
        // The second player, one point behind with one ply left: holding draws, the safe die and the risky die are even, and a push draws a third and wins the rest.
        let d = Dice {
            scores: [1, 0],
            plies: 1,
            rounds: 1,
            rolling: None,
        };
        assert!((d.expectimax() + 2.0 / 3.0).abs() < 1e-12);
        let d = Dice {
            scores: [3, 0],
            plies: 1,
            rounds: 1,
            rolling: None,
        };
        // Three behind: holding and the safe die lose, a push draws a third, and the risky die loses with 0.5, draws with 0.3, and wins with 0.2.
        assert!((d.expectimax() - 0.3).abs() < 1e-12);
    }
}
