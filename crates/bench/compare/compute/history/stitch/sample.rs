//! Independent outcomes indexed by block, position, stage, condition, action, and draw.
use super::{Obs, TRAIN_STEPS};
use arbolearn::rl::Discrete;

#[allow(dead_code, unused_imports)]
#[path = "../regions/task.rs"]
mod source;

pub const SLOTS: usize = 3;

#[derive(Clone, Copy, PartialEq)]
pub struct Identity {
    pub version: u8,
    pub position: usize,
    pub stage: usize,
    pub condition: usize,
    pub menu: [usize; 3],
}

impl Identity {
    fn state(self, steps: usize) -> usize {
        (self.position * steps + self.stage) * 2 + self.condition
    }

    fn obs(self, x: f64, steps: usize) -> Obs {
        Discrete::new(
            [
                (2. * x - 1.) as f32,
                (2. * self.stage as f64 / (steps - 1) as f64 - 1.) as f32,
                (2. * self.condition as f64 - 1.) as f32,
            ],
            self.menu,
        )
    }
}

#[derive(Clone, Copy)]
pub struct Edge {
    pub action: usize,
    pub reward: f32,
    pub next: Option<usize>,
}

pub struct Batch {
    pub rows: Vec<[Edge; SLOTS]>,
    pub live: Vec<usize>,
}

pub struct Tape {
    pub discount: f64,
    pub query: Vec<Obs>,
    pub trajectories: Vec<Batch>,
}

fn eligible(from: Identity, to: Identity) -> bool {
    from.version == to.version
        && from.position == to.position
        && to.stage == from.stage + 1
        && to.condition < 2
        && to.menu == from.menu
}

pub fn check() {
    let src = Identity {
        version: 0,
        position: 2,
        stage: 0,
        condition: 1,
        menu: [0, 1, 2],
    };
    let to = Identity { stage: 1, ..src };
    assert!(eligible(src, to));
    for x in [
        src,
        Identity { version: 1, ..to },
        Identity { position: 1, ..to },
        Identity {
            menu: [1, 2, 0],
            ..to
        },
        Identity { stage: 2, ..to },
    ] {
        assert!(!eligible(src, x));
    }
}

pub struct Samples {
    steps: usize,
    relay: bool,
    ids: Vec<Identity>,
    x: Vec<f64>,
    pub outcomes: String,
    pub phases: Vec<usize>,
}

impl Samples {
    pub fn generate(seeds: [u64; 4], relay: bool, panel: &str) -> Self {
        let steps = if relay { 6 } else { 3 };
        let [seed, _, layout, mask] = seeds;
        let mut x = source::support(layout).to_vec();
        if panel == "screen" {
            x.extend((0..8).map(|i| (9. + 2. * i as f64) / 32.));
        }
        if matches!(panel, "a" | "b") {
            x.extend((0..16).map(|i| {
                let q = source::midpoint(i * 6);
                assert_eq!(q, (17 + 2 * i) as f64 / 64.);
                q
            }));
        }
        let ids: Vec<_> = (0..x.len() * steps * 2)
            .map(|i| Identity {
                version: u8::from(relay),
                position: i / steps / 2,
                stage: i / 2 % steps,
                condition: i % 2,
                menu: [0, 1, 2],
            })
            .collect();
        let n = 5 * steps * 2;
        let phases = (0..n)
            .map(|i| (3. * source::draw(mask, i)) as usize)
            .collect();
        let mut outcomes = String::with_capacity(TRAIN_STEPS * 3 * n);
        for _block in 0..TRAIN_STEPS / 3 {
            for state in &ids[..n] {
                let c = state.condition as f64;
                let pos = x[state.position];
                for a in 0..3 {
                    let p = if relay {
                        0.05 + 0.78 * c + (0.08 + 0.20 * pos) * (1. - 0.75 * c) * [0., 1., 1.5][a]
                    } else {
                        1. - (1. - (0.50 + 0.35 * c) / (1. + 2. * pos * pos))
                            * 0.6_f64.powi(a as i32)
                    };
                    assert!((0.0..=1.).contains(&p));
                    for _ in 0..3 {
                        let event = source::draw(seed, outcomes.len()) < p;
                        outcomes.push(if event { '1' } else { '0' });
                    }
                }
            }
        }
        Self {
            steps,
            relay,
            ids,
            x,
            outcomes,
            phases,
        }
    }

    pub fn build(&self, sparse: bool) -> Tape {
        let query = self
            .ids
            .iter()
            .map(|s| s.obs(self.x[s.position], self.steps))
            .collect();
        let n = self.phases.len();
        let trajectories = (0..TRAIN_STEPS)
            .map(|t| {
                let mut reachable = vec![false; n];
                let mut rows = Vec::with_capacity(n);
                for (i, &state) in self.ids[..n].iter().enumerate() {
                    assert_eq!(state.state(self.steps), i);
                    let triplet = std::array::from_fn(|slot| {
                        let (action, draw) = if sparse {
                            ((self.phases[i] + t) % 3, slot)
                        } else {
                            (slot, t % 3)
                        };
                        let idx = ((t / 3 * n + i) * 3 + action) * 3 + draw;
                        let y = usize::from(self.outcomes.as_bytes()[idx] == b'1');
                        let terminal = state.stage + 1 == self.steps;
                        let reward = if self.relay {
                            f64::from(terminal && y == 1) - [0., 0.055, 0.127][action]
                        } else {
                            y as f64 - 0.18 * action as f64
                        };
                        let next = (!terminal).then(|| {
                            let j = (i / 2 + 1) * 2 + y;
                            assert!(
                                j < n && eligible(state, self.ids[j]) && self.ids[j].condition == y
                            );
                            reachable[j] = true;
                            j
                        });
                        Edge {
                            action,
                            reward: reward as f32,
                            next,
                        }
                    });
                    rows.push(triplet);
                }
                let live = (0..n).filter(|&s| reachable[s]).collect();
                Batch { rows, live }
            })
            .collect();
        Tape {
            discount: if self.relay { 15. / 16. } else { 0.95 },
            query,
            trajectories,
        }
    }
}
