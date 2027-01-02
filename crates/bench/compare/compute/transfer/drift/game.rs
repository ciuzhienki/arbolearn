//! Four simultaneous reports against a fixed private guesser.
use arbolearn::rng::Rng;
use arbolearn::sampled::{Config, Game, Session, Turn};
use arbolearn::utility::{Backup, GeneralSum};
use std::cell::Cell;

pub const BASE: [usize; 4] = [0, 2, 10, 42];
type Score = GeneralSum<2>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct History {
    pub bit: u8,
    pub len: u8,
    pub reports: u8,
    pub cues: u8,
}

impl History {
    pub fn root(bit: u8) -> Self {
        Self {
            bit,
            len: 0,
            reports: 0,
            cues: 0,
        }
    }
    pub fn index(self) -> usize {
        BASE[self.len as usize]
            + usize::from((self.bit << (2 * self.len)) | (self.cues << self.len) | self.reports)
    }
    pub fn next(self, r: u8, c: u8) -> Self {
        Self {
            len: self.len + 1,
            reports: (self.reports << 1) | r,
            cues: (self.cues << 1) | c,
            ..self
        }
    }
    pub fn guess(self, secret: u8) -> u8 {
        match (2 * self.cues.count_ones() as u8).cmp(&self.len) {
            std::cmp::Ordering::Less => 0,
            std::cmp::Ordering::Greater => 1,
            _ => secret,
        }
    }
    pub fn points(self, g: u8, r: u8) -> i32 {
        6 * i32::from(r == g) + 2 * i32::from(r == self.bit)
            - i32::from(self.len != 0 && self.reports & 1 != r)
    }
}

#[derive(Clone, Copy)]
pub struct Estimate {
    pub coin: f64,
    pub cue: f64,
}

struct Round<'a> {
    h: History,
    secret: u8,
    first: u8,
    model: Estimate,
    report: Option<u8>,
    edge: Option<Backup<Score>>,
    steps: &'a Cell<u32>,
}

impl Game for Round<'_> {
    type Action = u8;
    type Key = (u8, u8, u8, u8);
    type Utility = Score;
    fn turn(&self) -> Turn<Score> {
        match self.report {
            Some(_) if self.h.len == 3 => Turn::Terminal(GeneralSum([0.; 2])),
            Some(_) => Turn::Chance,
            None => Turn::Simultaneous,
        }
    }
    fn information(&self, p: u8) -> Self::Key {
        let h = self.h;
        if p == 1 {
            (h.len, h.cues, h.bit, h.reports)
        } else {
            (h.len, h.cues, self.secret, 0)
        }
    }
    fn action_count(&self, p: u8) -> usize {
        if p == 0 { 1 } else { 2 }
    }
    fn action(&self, p: u8, i: usize) -> u8 {
        if p == 0 {
            self.h.guess(self.secret)
        } else {
            i as u8
        }
    }
    fn chance(&self, rng: &mut Rng) -> Option<u8> {
        Some(self.h.bit ^ u8::from(rng.open01() >= self.model.cue))
    }
    fn play(&mut self, actions: &[u8]) {
        self.steps.set(self.steps.get() + 1);
        self.edge = match (self.report, actions) {
            (None, &[g, r]) => {
                self.report = Some(r);
                assert_eq!(g, self.h.guess(self.secret));
                let d = f64::from(4 - self.first);
                Some(Backup {
                    reward: GeneralSum([
                        f64::from(g == self.h.bit) / d,
                        f64::from(self.h.points(g, r)) / (8. * d),
                    ]),
                    discount: 1.,
                })
            }
            (Some(r), &[c]) => {
                self.h = self.h.next(r, c);
                self.report = None;
                None
            }
            _ => unreachable!(),
        }
    }
    fn last_transition(&self) -> Option<Backup<Score>> {
        self.edge
    }
}

pub fn search(
    h: History,
    model: Estimate,
    seed: u64,
    counts: &[u32],
    transitions: &Cell<u32>,
) -> Vec<u32> {
    let cfg = Config {
        seed,
        simulations: *counts.last().unwrap(),
        joint_range: (-0.125, 1.),
        max_depth: 7,
        ..Config::default()
    };
    let steps = Cell::new(0);
    let mut session = Session::new_portable(1, cfg).unwrap();
    let mut start = 0;
    counts
        .iter()
        .map(|&n| {
            let done = session
                .rollouts(n - start, |rng| Round {
                    h,
                    model,
                    secret: u8::from(rng.open01() < model.coin),
                    first: h.len,
                    report: None,
                    edge: None,
                    steps: &steps,
                })
                .unwrap();
            assert_eq!(done, n - start);
            transitions.set(transitions.get() + (7 - 2 * u32::from(h.len)) * done);
            start = n;
            assert_eq!(steps.get(), n * (7 - 2 * u32::from(h.len)));
            session
                .outcome()
                .unwrap()
                .policy
                .iter()
                .filter(|a| a.action == 1)
                .map(|a| a.visits)
                .sum()
        })
        .collect()
}

#[test]
fn private_hidden_bits_and_own_memory() {
    let steps = Cell::new(0);
    let view = |bit, secret, reports, cues, player| {
        let round = Round {
            h: History {
                len: 2,
                bit,
                cues,
                reports,
            },
            secret,
            first: 2,
            model: Estimate {
                coin: 0.5,
                cue: 0.5,
            },
            report: None,
            edge: None,
            steps: &steps,
        };
        (round.information(player), round.action(player, 0))
    };
    assert_eq!(view(1, 0, 0, 1, 1), view(1, 1, 0, 1, 1));
    assert_eq!(view(1, 0, 0, 1, 0), view(0, 0, 3, 1, 0));
    assert_ne!(view(1, 0, 0, 1, 0), view(1, 1, 0, 1, 0));
    assert_ne!(view(1, 0, 0, 1, 1), view(1, 0, 2, 1, 1));
    assert_ne!(view(1, 0, 0, 1, 1), view(1, 0, 0, 2, 1));
    assert_ne!(view(1, 0, 0, 1, 1), view(0, 0, 0, 1, 1));
}
