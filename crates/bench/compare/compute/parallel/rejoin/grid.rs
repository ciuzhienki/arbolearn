//! Full native trajectories and the exact condition for sharing a suffix.

use arbolearn::{
    rl::{
        Discrete,
        control::{EpsilonGreedy, QTable},
    },
    rng::Rng,
};
use arbolearn_envs::{CliffWalking, Error, FrozenLake, Task};
use std::num::NonZeroUsize;

pub trait Grid:
    Task<Observation = Discrete<usize, usize>, Action = usize, Error = Error> + Clone
{
    const LIMIT: usize;
    const START: usize;
    const GOAL: usize;
    const CELLS: usize;
    const FIT: usize;
    const SEED: u64;
}

impl Grid for CliffWalking {
    const LIMIT: usize = 200;
    const START: usize = 36;
    const GOAL: usize = 47;
    const CELLS: usize = 48;
    const FIT: usize = 60_000;
    const SEED: u64 = 731;
}

impl Grid for FrozenLake {
    const LIMIT: usize = 100;
    const START: usize = 0;
    const GOAL: usize = 15;
    const CELLS: usize = 16;
    const FIT: usize = 150_000;
    const SEED: u64 = 739;
}

pub fn fit<G: Grid>(task: G) -> Vec<usize> {
    let mut runner = task
        .runner(G::SEED)
        .with_time_limit(NonZeroUsize::new(G::LIMIT).unwrap());
    let mut table = QTable::default();
    let explore = EpsilonGreedy::new(0.15).unwrap();
    for i in 0..G::FIT {
        let row = runner.step(&mut table.policy(explore)).unwrap();
        let rate = 0.35 / (1. + 20. * i as f64 / G::FIT as f64);
        table.q_learning(&row, rate, 0.98).unwrap();
    }
    (0..G::CELLS)
        .map(|s| {
            (0..4)
                .min_by(|a, b| table.value(&s, b).partial_cmp(&table.value(&s, a)).unwrap())
                .unwrap()
        })
        .collect()
}

pub struct Snapshot<G> {
    pub env: G,
    pub cell: usize,
    pub walk: usize,
}

impl<G: Grid> Snapshot<G> {
    pub fn new(mut env: G, moves: u64, world: u64) -> Self {
        let mut rng = Rng::new(world);
        let mut choose = Rng::new(moves);
        let mut cell = env.reset(&mut rng).unwrap().state;
        let walk = choose.index(32).unwrap();
        for _ in 0..walk {
            let step = env.step(&choose.index(4).unwrap(), &mut rng).unwrap();
            cell = if step.end.done() {
                env.reset(&mut rng).unwrap().state
            } else {
                step.observation.state
            };
        }
        Self { env, cell, walk }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Trial {
    pub reward: i32,
    pub starts: i32,
    pub failures: [u64; 4],
    pub cell: usize,
    pub steps: usize,
    pub done: bool,
    pub random: [u64; 4],
}

impl Trial {
    // Subtract the earlier prefix when linking. Restore its full result later.
    // The failure mask uses disjoint bits by depth, so XOR undoes itself.
    fn adjust(&mut self, other: Self, sign: i32) {
        self.reward += sign * other.reward;
        self.starts += sign * other.starts;
        for (dst, val) in self.failures.iter_mut().zip(other.failures) {
            *dst ^= val;
        }
        if sign > 0 {
            self.steps = other.steps;
            self.done = other.done;
            self.cell = other.cell;
            self.random = other.random;
        }
    }
}

struct Lane<G> {
    env: G,
    rng: Rng,
    cell: usize,
}

impl<G: Grid> Lane<G> {
    fn new(root: &Snapshot<G>, seed: u64) -> Self {
        Self {
            env: root.env.clone(),
            rng: Rng::new(seed),
            cell: root.cell,
        }
    }

    fn advance(&mut self, arm: usize, policy: &[usize], t: usize, row: &mut Trial) -> bool {
        let action = if t == 0 { arm } else { policy[self.cell] };
        let step = self.env.step(&action, &mut self.rng).unwrap();
        self.cell = step.observation.state;
        row.reward += step.reward as i32;
        row.starts += i32::from(self.cell == G::START);
        if step.reward == -100. || (step.end.done() && self.cell != G::GOAL) {
            row.failures[t / 64] |= 1 << (t % 64);
        }
        if step.end.done() || t + 1 == G::LIMIT {
            row.done = step.end.done();
            row.cell = self.cell;
            row.steps = t + 1;
            row.random = self.rng.state();
            return false;
        }
        true
    }

    fn meets(&self, other: &Self) -> bool {
        self.cell == other.cell && self.rng == other.rng
    }
}

pub const PLAIN: usize = 0;
pub const WAVE: usize = 1;
pub const JOIN: usize = 2;

pub fn batch<G: Grid, const MODE: usize>(
    root: &Snapshot<G>,
    policy: &[usize],
    arms: &[usize],
    seeds: &[u64],
    rows: &mut [Trial],
) -> usize {
    let n = arms.len();
    assert!(n > 0 && n <= 4 && n == seeds.len() && n == rows.len());
    if MODE == PLAIN {
        let mut calls = 0;
        for i in 0..n {
            let mut lane = Lane::new(root, seeds[i]);
            for t in 0..G::LIMIT {
                calls += 1;
                if !lane.advance(arms[i], policy, t, &mut rows[i]) {
                    break;
                }
            }
        }
        return calls;
    }
    let mut lanes: [Option<Lane<G>>; 4] =
        std::array::from_fn(|i| (i < n).then(|| Lane::new(root, seeds[i])));
    let mut links = [0, 1, 2, 3];
    let mut live = [0, 1, 2, 3];
    let mut count = n;
    let mut calls = 0;
    for t in 0..G::LIMIT {
        calls += count;
        let old = count;
        count = 0;
        for r in 0..old {
            let i = live[r];
            let lane = lanes[i].as_mut().unwrap();
            if !lane.advance(arms[i], policy, t, &mut rows[i]) {
                continue;
            }
            if MODE == JOIN
                && let Some(j) = live[..count]
                    .iter()
                    .copied()
                    .find(|&j| lanes[i].as_ref().unwrap().meets(lanes[j].as_ref().unwrap()))
            {
                assert!(j < i);
                links[i] = j;
                let other = rows[j];
                rows[i].adjust(other, -1);
                continue;
            }
            live[count] = i;
            count += 1;
        }
        if count == 0 {
            break;
        }
    }
    if MODE == JOIN {
        for i in 0..n {
            if links[i] != i {
                let other = rows[links[i]];
                rows[i].adjust(other, 1);
            }
        }
    }
    calls
}
