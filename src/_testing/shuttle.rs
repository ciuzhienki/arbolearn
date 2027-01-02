//! A token that both players push along a line, with a rule against repetition: the smallest game whose keys admit cycles and whose path checks end them, for tests of path rules.
//!
//! The token starts at 0; reaching `+3` wins for player 0 and `-2` for player 1. Each move pushes it one step either way or stays, and two stays in a row end the game drawn. Under [`Repetition::Draw`], recreating an earlier state of the path is a draw, a path-dependent terminal, and under [`Repetition::Threefold`] recreating it a second time is; under [`Repetition::Illegal`], moving the token to a square it already visited is illegal, as positional superko is, and staying is always legal.

use crate::game::{Game, Player, Step, ZeroSum};

/// What a repetition does.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Repetition {
    /// A repeated state ends the game drawn.
    Draw,
    /// A move to a square visited before is illegal.
    Illegal,
    /// A state seen twice before ends the game drawn, so a key may recur once along a path.
    Threefold,
}

/// The actions: push left, stay, push right.
pub const LEFT: u8 = 0;
pub const STAY: u8 = 1;
pub const RIGHT: u8 = 2;

/// The squares that win for player 0 and for player 1; the second player gets the shorter way.
const GOAL: i8 = 3;
const OTHER_GOAL: i8 = -2;

/// A position with the history of its path.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Shuttle {
    pub at: i8,
    pub to_move: Player,
    pub passes: u8,
    pub rule: Repetition,
    /// The Markov cores seen on the path, the current one included.
    seen: Vec<(i8, Player, u8)>,
}

impl Shuttle {
    pub fn new(rule: Repetition) -> Self {
        Self {
            at: 0,
            to_move: 0,
            passes: 0,
            rule,
            seen: vec![(0, 0, 0)],
        }
    }

    fn core(&self) -> (i8, Player, u8) {
        (self.at, self.to_move, self.passes)
    }
}

impl Game for Shuttle {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.outcome().is_none() {
            out.extend([LEFT, STAY, RIGHT]);
        }
    }

    fn play(&mut self, action: u8) {
        match action {
            LEFT => self.at -= 1,
            RIGHT => self.at += 1,
            _ => self.passes += 1,
        }
        if action != STAY {
            self.passes = 0;
        }
        self.to_move ^= 1;
        self.seen.push(self.core());
    }

    fn try_play(&mut self, action: u8) -> Step<ZeroSum> {
        let mut next = self.clone();
        next.play(action);
        let repeated = match self.rule {
            Repetition::Draw => self.seen.contains(&next.core()),
            Repetition::Threefold => self.seen.iter().filter(|&&c| c == next.core()).count() >= 2,
            Repetition::Illegal => {
                action != STAY && self.seen.iter().any(|&(at, _, _)| at == next.at)
            }
        };
        match (repeated, self.rule) {
            (false, _) => {
                *self = next;
                Step::Legal
            }
            (true, Repetition::Draw | Repetition::Threefold) => Step::Terminal(ZeroSum(0.0)),
            (true, Repetition::Illegal) => Step::Illegal,
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        if self.at >= GOAL {
            Some(ZeroSum(1.0))
        } else if self.at <= OTHER_GOAL {
            Some(ZeroSum(-1.0))
        } else if self.passes >= 2 {
            Some(ZeroSum(0.0))
        } else {
            None
        }
    }

    fn key(&self) -> Option<u128> {
        let (at, to_move, passes) = self.core();
        Some(u128::from(at as u8) | u128::from(to_move) << 8 | u128::from(passes) << 16)
    }
}

/// The exact value for player 0 of `s` on its path, by minimax over path checks.
pub fn solve(s: &Shuttle) -> f64 {
    if let Some(u) = s.outcome() {
        return u.0;
    }
    let values = [LEFT, STAY, RIGHT].into_iter().filter_map(|a| {
        let mut c = s.clone();
        match c.try_play(a) {
            Step::Legal => Some(solve(&c)),
            Step::Terminal(u) => Some(u.0),
            Step::Illegal => None,
        }
    });
    if s.to_move == 0 {
        values.fold(f64::NEG_INFINITY, f64::max)
    } else {
        values.fold(f64::INFINITY, f64::min)
    }
}

/// The exact value for player 0 of each action at `s`, `None` for an illegal one.
pub fn action_values(s: &Shuttle) -> Vec<(u8, Option<f64>)> {
    [LEFT, STAY, RIGHT]
        .into_iter()
        .map(|a| {
            let mut c = s.clone();
            let v = match c.try_play(a) {
                Step::Legal => Some(solve(&c)),
                Step::Terminal(u) => Some(u.0),
                Step::Illegal => None,
            };
            (a, v)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn path_checks_leave_the_state_unchanged_unless_legal() {
        let mut s = Shuttle::new(Repetition::Illegal);
        assert_eq!(s.try_play(RIGHT), Step::Legal);
        let before = s.clone();
        assert_eq!(s.try_play(LEFT), Step::Illegal);
        assert_eq!(s, before);
        let mut d = Shuttle::new(Repetition::Draw);
        assert_eq!(d.try_play(RIGHT), Step::Legal);
        let before = d.clone();
        // Left recreates the starting state.
        assert_eq!(d.try_play(LEFT), Step::Terminal(ZeroSum(0.0)));
        assert_eq!(d, before);
    }

    #[test]
    fn both_rules_separate_the_actions() {
        // Under the draw rule pushing left loses and the rest draw; under the illegal rule only pushing right wins.
        let values = |rule| {
            action_values(&Shuttle::new(rule))
                .into_iter()
                .map(|(_, v)| v.unwrap())
                .collect::<Vec<_>>()
        };
        assert_eq!(values(Repetition::Draw), [-1.0, 0.0, 0.0]);
        assert_eq!(values(Repetition::Illegal), [-1.0, -1.0, 1.0]);
    }
}
