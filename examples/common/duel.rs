//! A single simultaneous turn shared by the strategies example and the web demo.

use arbolearn::game::{Player, ZeroSum};
use arbolearn::sampled::{Config, Error, Game, Session, Turn};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Hand {
    Rock,
    Paper,
    Scissors,
}

use Hand::{Paper, Rock, Scissors};

pub const HANDS: [Hand; 3] = [Rock, Paper, Scissors];

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Rules {
    /// Winning with this hand earns two points. The loser pays the same amount.
    pub bonus: Option<Hand>,
}

impl Rules {
    fn points(self, winner: Hand) -> i8 {
        if self.bonus == Some(winner) { 2 } else { 1 }
    }

    pub fn payoff(self, row: Hand, column: Hand) -> i8 {
        match (row, column) {
            (Rock, Scissors) | (Paper, Rock) | (Scissors, Paper) => self.points(row),
            (Rock, Paper) | (Paper, Scissors) | (Scissors, Rock) => -self.points(column),
            _ => 0,
        }
    }

    /// Make every pure reply worth zero against the mix.
    pub fn equilibrium(self) -> [f64; 3] {
        let weights = [Scissors, Rock, Paper].map(|hand| f64::from(self.points(hand)));
        let total = weights.iter().sum::<f64>();
        weights.map(|w| w / total)
    }

    fn best_reply(self, opponent: [u32; 3]) -> f64 {
        let total = opponent.iter().sum::<u32>();
        HANDS
            .into_iter()
            .map(|me| {
                HANDS
                    .into_iter()
                    .zip(opponent)
                    .map(|(other, count)| f64::from(count) * f64::from(self.payoff(me, other)))
                    .sum::<f64>()
                    / f64::from(total)
            })
            .fold(f64::NEG_INFINITY, f64::max)
    }
}

#[derive(Clone, Copy)]
struct Round {
    rules: Rules,
    result: Option<ZeroSum>,
}

impl Game for Round {
    type Action = Hand;
    type Key = ();
    type Utility = ZeroSum;

    fn turn(&self) -> Turn<ZeroSum> {
        self.result.map_or(Turn::Simultaneous, Turn::Terminal)
    }
    fn information(&self, _: Player) {}
    fn action_count(&self, _: Player) -> usize {
        HANDS.len()
    }
    fn action(&self, _: Player, index: usize) -> Hand {
        match index {
            0 => Rock,
            1 => Paper,
            _ => Scissors,
        }
    }
    fn play(&mut self, moves: &[Hand]) {
        if let &[row, column] = moves {
            self.result = Some(ZeroSum(f64::from(self.rules.payoff(row, column))));
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Report {
    pub trials: u32,
    pub row: [u32; 3],
    pub column: [u32; 3],
    pub gap: f64,
}

/// In this public game the same seed replays the joint simulations for each observer.
pub struct Strategies {
    rules: Rules,
    row: Session<Round>,
    column: Session<Round>,
}

impl Strategies {
    pub fn new(rules: Rules) -> Result<Self, Error> {
        let limit = if rules.bonus.is_some() { 2.0 } else { 1.0 };
        let config = Config {
            seed: 37,
            simulations: 1,
            joint_range: (-limit, limit),
            ..Config::default()
        };
        Ok(Self {
            rules,
            row: Session::new_portable(0, config)?,
            column: Session::new_portable(1, config)?,
        })
    }

    /// Raise the sample size. Asking for a smaller total leaves the search at its current size.
    pub fn run_to(&mut self, trials: u32) -> Result<Report, Error> {
        if trials == 0 {
            return Err(Error::InvalidConfig);
        }
        let rules = self.rules;
        let advance = |session: &mut Session<Round>| {
            session.extend_to(trials);
            session.rollouts(session.remaining(), |_| Round {
                rules,
                result: None,
            })?;
            Ok(HANDS.map(|hand| {
                session
                    .policy()
                    .find(|m| m.action == hand)
                    .map_or(0, |m| m.visits)
            }))
        };
        let row = advance(&mut self.row)?;
        let column = advance(&mut self.column)?;
        // For this antisymmetric payoff matrix, the gap max(Aq) - min(pA) is the sum of both best replies, measured in points per round.
        Ok(Report {
            trials: self.row.completed(),
            row,
            column,
            gap: rules.best_reply(column) + rules.best_reply(row),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_action_breaks_even_against_the_exact_mix() {
        assert_eq!(Rules::default().equilibrium(), [1.0 / 3.0; 3]);
        assert_eq!(Rules { bonus: Some(Rock) }.equilibrium(), [0.25, 0.5, 0.25]);
        for bonus in [None, Some(Rock), Some(Paper), Some(Scissors)] {
            let rules = Rules { bonus };
            let mix = rules.equilibrium();
            assert_eq!(mix.iter().sum::<f64>(), 1.0);
            for me in HANDS {
                let mut value = 0.0;
                for (other, prob) in HANDS.into_iter().zip(mix) {
                    let points = rules.payoff(me, other);
                    assert_eq!(points, -rules.payoff(other, me));
                    value += prob * f64::from(points);
                }
                assert_eq!(value, 0.0);
            }
        }
    }

    #[test]
    fn bonuses_apply_only_to_wins() {
        let rules = Rules { bonus: Some(Rock) };
        let mut round = Round {
            rules,
            result: None,
        };
        assert_eq!(round.turn(), Turn::Simultaneous);
        round.play(&[Scissors, Rock]);
        assert_eq!(round.turn(), Turn::Terminal(ZeroSum(-2.0)));
        assert_eq!(rules.payoff(Rock, Paper), -1);
        assert_eq!(rules.payoff(Paper, Paper), 0);
        assert_eq!(rules.best_reply([0, 0, 3]), 2.0);
        assert_eq!(rules.best_reply([2, 4, 2]), 0.0);
    }

    #[test]
    fn two_observers_agree_with_a_fresh_search_at_each_checkpoint() {
        for bonus in [None, Some(Rock), Some(Paper), Some(Scissors)] {
            let rules = Rules { bonus };
            let mut live = Strategies::new(rules).unwrap();
            assert_eq!(live.run_to(0), Err(Error::InvalidConfig));
            for total in [1, 16, 64, 256, 1024, 4096, 16384] {
                let report = live.run_to(total).unwrap();
                assert_eq!(report.trials, total);
                assert_eq!(report.row.iter().sum::<u32>(), total);
                assert_eq!(report.column.iter().sum::<u32>(), total);
                assert!((0.0..=4.0).contains(&report.gap));
                assert_eq!(live.run_to(1), Ok(report));
                assert_eq!(Strategies::new(rules).unwrap().run_to(total), Ok(report));
            }
        }
    }
}
