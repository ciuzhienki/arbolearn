//! Pay for both simultaneous moves and the intervening public chance event.
//! A player observes only its own previous move, the cue and its private bit.

use super::*;
use arbolearn::{rng::Rng, utility::Backup};
use std::array;

#[path = "multistage/fit.rs"]
mod fit;
#[path = "multistage/tests.rs"]
mod tests;

const BITS: [bool; 2] = [false, true];
const SWITCH: f64 = 0.125;
const CALLS: u32 = 672;
const RELIABILITY: u32 = 9;

type Pair = [bool; 2];
type Utility = GeneralSum<2>;

fn likelihood(bit: bool, cue: bool) -> u32 {
    if cue == bit {
        RELIABILITY
    } else {
        10 - RELIABILITY
    }
}

fn finish(bit: bool, first: Pair, last: Pair) -> Utility {
    let mut result = payoff(bit, last[0], last[1]);
    for p in 0..2 {
        if first[p] != last[p] {
            result.0[p] -= SWITCH;
        }
    }
    result
}

#[derive(Clone, Copy)]
enum Stage {
    Opening,
    Reveal(Pair),
    Closing(Pair, bool),
    Done(Utility),
}

struct Round<'a> {
    bit: bool,
    stage: Stage,
    calls: &'a Cell<u32>,
}

impl Game for Round<'_> {
    type Key = (Option<bool>, Option<(bool, bool)>);
    type Action = bool;
    type Utility = Utility;

    fn turn(&self) -> Turn<Utility> {
        match self.stage {
            Stage::Opening | Stage::Closing(..) => Turn::Simultaneous,
            Stage::Reveal(_) => Turn::Chance,
            Stage::Done(value) => Turn::Terminal(value),
        }
    }

    fn information(&self, player: Player) -> Self::Key {
        let signal = (player == 1).then_some(self.bit);
        let history = match self.stage {
            Stage::Closing(pair, cue) => Some((pair[usize::from(player)], cue)),
            _ => None,
        };
        (signal, history)
    }

    fn action_count(&self, _: Player) -> usize {
        2
    }

    fn action(&self, _: Player, index: usize) -> bool {
        index == 1
    }

    fn chance(&self, rng: &mut Rng) -> Option<bool> {
        Some(rng.open01() < f64::from(likelihood(self.bit, true)) / 10.)
    }

    fn play(&mut self, actions: &[bool]) {
        self.calls.set(self.calls.get() + 1);
        self.stage = match (self.stage, actions) {
            (Stage::Opening, &[g, r]) => Stage::Reveal([g, r]),
            (Stage::Reveal(first), &[cue]) => Stage::Closing(first, cue),
            (Stage::Closing(first, _), &[g, r]) => Stage::Done(finish(self.bit, first, [g, r])),
            _ => panic!("illegal stage or joint move"),
        };
    }

    // This backup is for the simulator. The first outcome is never part
    // of a player's observations. The last node sees only the suffix.
    fn last_transition(&self) -> Option<Backup<Utility>> {
        let Stage::Reveal([g, r]) = self.stage else {
            return None;
        };
        Some(Backup {
            reward: GeneralSum(payoff(self.bit, g, r).0.map(|x| 0.5 * x)),
            discount: 0.5,
        })
    }
}

#[derive(Clone, Copy)]
struct Prior {
    majority: bool,
    tenths: u32,
}

impl Prior {
    fn weight(self, bit: bool) -> u32 {
        if bit == self.majority {
            self.tenths
        } else {
            10 - self.tenths
        }
    }

    fn positive(self, cue: Option<bool>) -> f64 {
        let weights = BITS.map(|bit| self.weight(bit) * cue.map_or(1, |c| likelihood(bit, c)));
        f64::from(weights[1]) / f64::from(weights[0] + weights[1])
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Vote {
    visits: u32,
    yes: u32,
}

impl Vote {
    fn weight(self, choice: bool) -> u32 {
        if choice {
            self.yes
        } else {
            self.visits - self.yes
        }
    }

    fn probability(self, choice: bool) -> f64 {
        f64::from(self.weight(choice)) / f64::from(self.visits)
    }
}

// Opening indices are public, private false, private true. The other
// indices condition each such key on the cue and one's own first action.
fn closing(role: usize, cue: bool, own: bool) -> usize {
    3 + 4 * role + 2 * usize::from(cue) + usize::from(own)
}

#[derive(Debug)]
struct Profile([Vote; 15]);

impl Profile {
    fn score(&self, majority: bool) -> [f64; 2] {
        let truth = Prior {
            majority,
            tenths: 8,
        };
        let mut result = [0.; 2];
        for bit in BITS {
            let private = 1 + usize::from(bit);
            for g in BITS {
                for r in BITS {
                    let first = payoff(bit, g, r);
                    let opening = f64::from(truth.weight(bit)) / 10.
                        * self.0[0].probability(g)
                        * self.0[private].probability(r);
                    for cue in BITS {
                        let p = opening * f64::from(likelihood(bit, cue)) / 10.;
                        let guess = self.0[closing(0, cue, g)];
                        let report = self.0[closing(private, cue, r)];
                        for a in BITS {
                            for b in BITS {
                                let mass = p * guess.probability(a) * report.probability(b);
                                let last = finish(bit, [g, r], [a, b]);
                                for (i, value) in result.iter_mut().enumerate() {
                                    *value += 0.5 * mass * (first.0[i] + last.0[i]);
                                }
                            }
                        }
                    }
                }
            }
        }
        result
    }
}
