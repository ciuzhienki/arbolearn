//! One decision schedules one whole job. Exact labels stay outside the evaluator.

use crate::Play;
use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, GeneralSum},
    rng::Rng,
    search::{Search, StopReason},
};
use std::sync::OnceLock;

const N: usize = 12;
const ALL: u16 = (1 << N) - 1;
const SCALE: f64 = 32768.;

#[derive(Clone, Copy)]
struct Job {
    span: u16,
    weight: u16,
    due: u16,
}

impl Job {
    fn score(self, start: u16) -> i32 {
        -i32::from(self.weight) * i32::from((start + self.span).saturating_sub(self.due))
    }
}

fn generate(seed: u64) -> [Job; N] {
    let mut rng = Rng::new(seed);
    let mut draw = |n: u16| rng.index(usize::from(n)).unwrap() as u16;
    let spans: [u16; N] = std::array::from_fn(|_| 1 + draw(100));
    let weights: [u16; N] = std::array::from_fn(|_| 1 + draw(10));
    let last = 2 * spans.iter().sum::<u16>() / 5;
    std::array::from_fn(|i| Job {
        span: spans[i],
        weight: weights[i],
        due: draw(last + 1),
    })
}

#[derive(Clone, Copy)]
struct Queue<'a> {
    jobs: &'a [Job; N],
    left: u16,
    elapsed: u16,
}

impl Game for Queue<'_> {
    type Action = u8;
    type Utility = GeneralSum<1>;
    const REWARDS: bool = true;
    const ACYCLIC_KEYS: bool = true;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        let mut left = self.left;
        while left != 0 {
            out.push(left.trailing_zeros() as u8);
            left &= left - 1;
        }
    }

    fn play(&mut self, action: u8) {
        let bit = 1 << action;
        assert_ne!(self.left & bit, 0);
        self.left ^= bit;
        self.elapsed += self.jobs[usize::from(action)].span;
    }

    fn reward(&self, action: u8) -> (Self::Utility, f64) {
        let score = self.jobs[usize::from(action)].score(self.elapsed);
        (GeneralSum([f64::from(score) / SCALE]), 1.)
    }

    fn key(&self) -> Option<u128> {
        // Elapsed time is the sum of all durations omitted from this mask.
        Some(u128::from(self.left))
    }

    fn outcome(&self) -> Option<Self::Utility> {
        (self.left == 0).then_some(GeneralSum([0.]))
    }
}

struct Leaves {
    seed: u64,
    informed: bool,
    copies: u64,
    rows: u64,
    moves: u64,
}

impl Leaves {
    fn menu(&mut self, queue: &Queue<'_>) -> Evaluated<u8, GeneralSum<1>> {
        self.rows += 1;
        let mut row = Uniform::predict(queue);
        Rng::new(!self.seed ^ u64::from(ALL ^ queue.left)).shuffle(&mut row.actions);
        if self.informed {
            for (&a, weight) in row.actions.iter().zip(&mut row.priors) {
                let job = queue.jobs[usize::from(a)];
                *weight = f32::from(job.weight) / f32::from(job.span);
            }
        }
        row
    }

    fn prior(&mut self, queue: &Queue<'_>) -> Play {
        let row = self.menu(queue);
        let best = (1..N).fold(0, |i, j| if row.priors[j] > row.priors[i] { j } else { i });
        Play {
            action: row.actions[best],
            rows: self.rows,
            ..Play::default()
        }
    }

    fn rollout(&mut self, mut queue: Queue<'_>, number: u64) -> i32 {
        let mut rng = Rng::new(self.seed ^ (number << N) ^ u64::from(queue.left));
        let mut value = 0;
        while queue.left != 0 {
            let a = sample(queue.left, &mut rng);
            let others = queue.left ^ (1 << a);
            let next = if others == 0 {
                a
            } else {
                let b = sample(others, &mut rng);
                if queue.jobs[usize::from(b)].due < queue.jobs[usize::from(a)].due {
                    b
                } else {
                    a
                }
            };
            value += queue.jobs[usize::from(next)].score(queue.elapsed);
            queue.play(next);
            self.moves += 1;
        }
        value
    }
}

fn sample(mut left: u16, rng: &mut Rng) -> u8 {
    let skip = rng.index(left.count_ones() as usize).unwrap();
    for _ in 0..skip {
        left &= left - 1;
    }
    left.trailing_zeros() as u8
}

impl Evaluator<Queue<'_>> for Leaves {
    fn evaluate(&mut self, batch: &[&Queue<'_>], out: &mut Vec<Evaluated<u8, GeneralSum<1>>>) {
        assert_eq!(batch.len(), 1);
        let mut row = self.menu(batch[0]);
        let total: i32 = (0..self.copies).map(|i| self.rollout(*batch[0], i)).sum();
        row.value = GeneralSum([f64::from(total) / (SCALE * self.copies as f64)]);
        out.push(row);
    }
}

pub struct Panel {
    seed: u64,
    jobs: [Job; N],
    labels: OnceLock<[i32; N]>,
}

impl Panel {
    pub fn new(seed: u64) -> Self {
        Self {
            seed,
            jobs: generate(seed),
            labels: OnceLock::new(),
        }
    }

    pub fn play(
        &self,
        slot: u8,
        seed: u64,
        informed: bool,
        rich: bool,
        visits: u32,
        root: &str,
    ) -> Play {
        assert_eq!(slot, 0);
        let state = Queue {
            jobs: &self.jobs,
            left: ALL,
            elapsed: 0,
        };
        let mut leaves = Leaves {
            seed,
            informed,
            copies: if rich { 4 } else { 1 },
            rows: 0,
            moves: 0,
        };
        if root == "Z" {
            return leaves.prior(&state);
        }
        let (config, spec) = crate::plan(root, visits, seed);
        let mut search = Search::new(state, config);
        search.begin(spec).unwrap();
        driver::single_until(&mut search, &mut leaves, 1, |s| {
            s.visits().1 >= u64::from(visits)
        })
        .unwrap();
        assert_eq!(search.in_flight(), 0);
        let out = search.outcome();
        assert_eq!(out.visits(), (u64::from(visits), u64::from(visits)));
        assert_eq!(out.stop_reason(), Some(StopReason::Budget));
        let mut chosen = Play {
            action: out.played_action().unwrap(),
            visits: u64::from(visits),
            rows: leaves.rows,
            moves: leaves.moves,
            admitted: out.halving().map_or(u64::from(ALL), |view| {
                view.candidates().fold(0, |mask, a| mask | (1 << a))
            }),
            ..Play::default()
        };
        for (a, n, added) in out.visit_counts() {
            assert_eq!(n, added);
            if n > 0 {
                chosen.tried |= 1 << a;
                chosen.peak = chosen.peak.max(n);
            }
        }
        assert!(chosen.rows <= chosen.visits + 1);
        assert!(chosen.moves <= leaves.copies * N as u64 * chosen.rows);
        chosen
    }

    fn scores(&self) -> &[i32; N] {
        self.labels.get_or_init(|| solve(&self.jobs))
    }

    pub fn solve(&self) -> u64 {
        self.scores().len() as u64
    }

    pub fn describe(&self, slot: u8) -> String {
        assert_eq!(slot, 0);
        let jobs = self
            .jobs
            .map(|j| format!("{}:{}:{}", j.span, j.weight, j.due))
            .join(",");
        let values = self
            .scores()
            .iter()
            .enumerate()
            .map(|(a, q)| format!("{a}:{q}"))
            .collect::<Vec<_>>()
            .join(",");
        format!("J|{}|{jobs}|{values}", self.seed)
    }
}

// Choose the first job of a remaining set. Each child has a smaller mask.
fn solve(jobs: &[Job; N]) -> [i32; N] {
    let mut time = vec![0u16; 1 << N];
    let mut value = vec![0i32; 1 << N];
    let mut scores = [0; N];
    time[0] = jobs.iter().map(|job| job.span).sum();
    for mask in 1..=usize::from(ALL) {
        time[mask] = time[mask & (mask - 1)] - jobs[mask.trailing_zeros() as usize].span;
        let mut remaining = mask;
        let mut best = i32::MIN;
        while remaining != 0 {
            let i = remaining.trailing_zeros() as usize;
            let q = jobs[i].score(time[mask]) + value[mask ^ (1 << i)];
            if mask == usize::from(ALL) {
                scores[i] = q;
            }
            best = best.max(q);
            remaining &= remaining - 1;
        }
        value[mask] = best;
    }
    scores
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture() -> [Job; N] {
        let mut jobs = [Job {
            span: 1,
            weight: 1,
            due: 0,
        }; N];
        jobs[0] = Job {
            span: 1,
            weight: 10,
            due: 3,
        };
        jobs[1] = Job {
            span: 2,
            weight: 9,
            due: 2,
        };
        jobs
    }

    #[test]
    fn same_suffix_after_different_rewards() {
        let jobs = fixture();
        let mut a = Queue {
            jobs: &jobs,
            left: ALL,
            elapsed: 0,
        };
        let mut b = a;
        for (q, i) in [(&mut a, 0), (&mut b, 1)] {
            assert_eq!(q.to_move(), 0);
            assert_eq!(q.reward(i), (GeneralSum([0.]), 1.));
            q.play(i);
            assert_eq!(q.to_move(), 0);
        }
        assert_eq!(a.reward(1), (GeneralSum([-9. / SCALE]), 1.));
        assert_eq!(b.reward(0), (GeneralSum([0.]), 1.));
        a.play(1);
        b.play(0);
        assert_eq!(a.key(), b.key());
        assert_eq!(a.elapsed, b.elapsed);
        let mut leaves = Leaves {
            seed: 32,
            informed: false,
            copies: 4,
            rows: 0,
            moves: 0,
        };
        assert_eq!(leaves.rollout(a, 0), -85);
        assert_eq!(leaves.rollout(b, 0), -85);
        assert_eq!(leaves.moves, 20);
        let labels = solve(&jobs);
        assert_eq!(labels[0], -94);
        assert_eq!(labels[1], -85);
        assert_eq!(labels.iter().max(), Some(&-85));
    }

    #[test]
    fn every_step_is_charged_once() {
        let jobs = [Job {
            span: 100,
            weight: 10,
            due: 0,
        }; N];
        assert_eq!(solve(&jobs), [-78000; N]);
        let mut state = Queue {
            jobs: &jobs,
            left: ALL,
            elapsed: 0,
        };
        let mut leaves = Leaves {
            seed: 33,
            informed: true,
            copies: 4,
            rows: 0,
            moves: 0,
        };
        let mut rows = Vec::new();
        leaves.evaluate(&[&state], &mut rows);
        assert_eq!(rows[0].value, GeneralSum([-78000. / SCALE]));
        assert_eq!((leaves.rows, leaves.moves), (1, 48));
        let mut total = 0.;
        for a in 0..N as u8 {
            assert!(state.outcome().is_none());
            total += state.reward(a).0.0[0];
            state.play(a);
        }
        assert_eq!(total, -78000. / SCALE);
        assert_eq!(state.outcome(), Some(GeneralSum([0.])));
    }

    #[test]
    fn prior_and_rollout_budget() {
        let p = Panel::new(77);
        for (informed, action) in [(false, 2), (true, 4)] {
            let z = p.play(0, 32, informed, false, 64, "Z");
            assert_eq!(
                z,
                Play {
                    action,
                    rows: 1,
                    ..Play::default()
                }
            );
            assert_eq!(z, p.play(0, 32, informed, true, 128, "Z"));
            let x = p.play(0, 32, informed, true, 64, "T16");
            assert_eq!((x.admitted, x.tried), (u64::from(ALL), u64::from(ALL)));
            assert_eq!((x.visits, x.moves % 4), (64, 0));
            assert!(x.peak * 12 >= 64);
            assert!(x.rows <= 65 && x.moves <= 48 * x.rows);
        }
        assert!(p.labels.get().is_none());
        assert_eq!(p.solve(), 12);
        assert_eq!(p.scores()[2], -5756);
        assert!(p.describe(0).contains("4:-5827,"));
    }
}
