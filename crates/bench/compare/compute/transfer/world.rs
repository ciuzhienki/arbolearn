//! Only the environment and the instructor can translate physical keys.

use arbolearn::{rl::options::Demonstration, rng::Rng};
use std::{array, collections::BTreeMap};

const INITIAL: [[usize; 2]; 7] = [[1, 2], [3, 4], [5, 6], [7, 9], [9, 10], [8, 9], [10, 11]];

#[derive(Clone, Copy)]
pub struct Law {
    pub name: &'static str,
    pub flip: usize,
    protection: [usize; 3],
    alternate: usize,
}

pub const STABLE: Law = Law {
    name: "stable",
    flip: 5,
    protection: [75; 3],
    alternate: 8,
};

pub const PILOT: [Law; 2] = [
    STABLE,
    Law {
        name: "reversal",
        protection: [85, 15, 15],
        ..STABLE
    },
];
pub const BLIND: [Law; 3] = [
    STABLE,
    Law {
        name: "drift",
        flip: 13,
        protection: [90, 10, 70],
        alternate: 8,
    },
    Law {
        name: "shift",
        flip: 9,
        protection: [65, 25, 85],
        alternate: 11,
    },
];

#[derive(Clone, Copy)]
pub struct Trial {
    pub cue: usize,
    guard: usize,
    flip: usize,
    phase: usize,
}

impl Trial {
    pub fn draw(horizon: usize, rng: &mut Rng) -> Vec<Self> {
        (0..horizon)
            .map(|step| Self {
                cue: draw(rng, 2),
                guard: draw(rng, 100),
                flip: draw(rng, 100),
                phase: step * 3 / horizon,
            })
            .collect()
    }
}

fn draw(rng: &mut Rng, n: usize) -> usize {
    rng.index(n).expect("positive range")
}

pub struct Lab {
    labels: [usize; 12],
    reverse: [usize; 7],
    pub calls: usize,
}

impl Lab {
    pub fn new(rng: &mut Rng) -> Self {
        let mut labels = array::from_fn(|i| i);
        rng.shuffle(&mut labels);
        Self {
            labels,
            reverse: array::from_fn(|_| draw(rng, 2)),
            calls: 0,
        }
    }

    fn advance(&mut self, node: usize, local: usize, flip: bool) -> usize {
        self.calls += 1;
        INITIAL[node][local ^ self.reverse[node] ^ usize::from(flip && node >= 3)]
    }

    // Every observation has two local actions. A resettable simulator returns each successor without any payment information.
    pub fn probe(&mut self, flip: usize, rng: &mut Rng) -> [usize; 8] {
        let mut edges = BTreeMap::new();
        for node in 0..7 {
            let successors: [usize; 2] = array::from_fn(|action| {
                let mut counts = [0; 12];
                for _ in 0..7 {
                    let next = self.advance(node, action, draw(rng, 100) < flip);
                    counts[self.labels[next]] += 1;
                }
                counts.iter().position(|&n| n >= 4).expect("two outcomes")
            });
            edges.insert(self.labels[node], successors);
        }
        array::from_fn(|plan| {
            (0..3)
                .rev()
                .fold(self.labels[0], |s, bit| edges[&s][(plan >> bit) & 1])
        })
    }

    fn translate(&self, plan: usize, from_physical: bool) -> usize {
        let mut out = 0;
        let mut state = 0;
        for bit in (0..3).rev() {
            let action = (plan >> bit) & 1;
            let other = action ^ self.reverse[state];
            out = 2 * out + other;
            state = INITIAL[state][if from_physical { action } else { other }];
        }
        out
    }

    pub fn correct(&self, target: &Lab, map: [usize; 8]) -> usize {
        (0..8)
            .filter(|&s| self.translate(s, false) == target.translate(map[s], false))
            .count()
    }

    pub fn demonstrate(&mut self, rng: &mut Rng, quality: usize) -> Vec<Demonstration<usize>> {
        let mut paths = Vec::new();
        let mut visits = [0; 8];
        let mut wins = [0; 8];
        for i in 0..24 {
            let plan = match i {
                0..8 => {
                    let start = draw(rng, 2) * 4;
                    let branch = if draw(rng, 100) < quality {
                        0
                    } else {
                        draw(rng, 4)
                    };
                    self.translate(start + branch, true)
                }
                8..16 => {
                    // With eight attempts the learner can always try a new plan until one wins.
                    wins.iter()
                        .position(|&n| n > 0)
                        .or_else(|| visits.iter().position(|&n| n == 0))
                        .expect("plan")
                }
                _ => draw(rng, 8),
            };
            let mut steps = Vec::new();
            let mut node = 0;
            for bit in (0..3).rev() {
                let action = (plan >> bit) & 1;
                steps.push((self.labels[node], action));
                node = self.advance(node, action, false);
            }
            let delivered = draw(rng, 100) >= 15 && matches!(node, 7 | 8);
            if (8..16).contains(&i) {
                visits[plan] += 1;
                wins[plan] += usize::from(delivered);
            }
            paths.push(Demonstration {
                steps,
                end: self.labels[node],
                gain: if delivered { 1. } else { -1. },
            });
        }
        paths
    }

    pub fn play(&mut self, plan: usize, trial: Trial, law: Law) -> i32 {
        let guard = trial.cue ^ usize::from(trial.guard >= law.protection[trial.phase]);
        let mut node = 0;
        for bit in (0..3).rev() {
            node = self.advance(node, (plan >> bit) & 1, trial.flip < law.flip);
        }
        if node != 7 && node != law.alternate {
            -2
        } else if plan / 4 == guard {
            -1
        } else {
            2
        }
    }
}
