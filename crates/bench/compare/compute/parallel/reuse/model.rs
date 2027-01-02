//! A finite dispatch model with supplied distances or directed road costs.

use crate::packed::Graph;
use std::{cmp::Reverse, collections::BinaryHeap};

pub const SIDE: usize = 32;
const CELLS: usize = SIDE * SIDE;
const INF: u32 = u32::MAX;

#[derive(Clone, Copy)]
pub struct Case {
    pub name: &'static str,
    pub hubs: usize,
    pub roots: usize,
    pub depth: usize,
    pub outcomes: usize,
    pub forced: usize,
}

pub const CASES: [Case; 5] = [
    Case {
        name: "local",
        hubs: 12,
        roots: 1,
        depth: 5,
        outcomes: 1,
        forced: 0,
    },
    Case {
        name: "fleet",
        hubs: 64,
        roots: 64,
        depth: 3,
        outcomes: 8,
        forced: 0,
    },
    Case {
        name: "last",
        hubs: 64,
        roots: 64,
        depth: 1,
        outcomes: 8,
        forced: 0,
    },
    Case {
        name: "depot",
        hubs: 64,
        roots: 64,
        depth: 2,
        outcomes: 8,
        forced: 64,
    },
    Case {
        name: "mixed",
        hubs: 64,
        roots: 64,
        depth: 2,
        outcomes: 8,
        forced: 32,
    },
];

impl Case {
    pub fn shape(self) -> (usize, usize, usize) {
        let n = self.hubs;
        let leaves = if self.forced == n { 1 } else { n };
        let states = self.roots + (self.depth - 1) * n + leaves;
        let forced = self.forced;
        let regular = (states - leaves - forced) * n;
        (states, regular + forced, regular * self.outcomes + forced)
    }
}

pub struct Street {
    costs: Vec<[u32; 4]>,
}

fn hub(i: usize) -> usize {
    (i * 313 + 27) % CELLS
}

fn neighbors(i: usize) -> [usize; 4] {
    [
        if i.is_multiple_of(SIDE) { i } else { i - 1 },
        if i % SIDE == SIDE - 1 { i } else { i + 1 },
        if i < SIDE { i } else { i - SIDE },
        if i + SIDE >= CELLS { i } else { i + SIDE },
    ]
}

impl Street {
    pub fn new(epoch: usize) -> Self {
        let costs = (0..CELLS)
            .map(|i| {
                std::array::from_fn(|d| {
                    let z = (i as u32 + 4_099 * epoch as u32 + 23_723 * d as u32)
                        .wrapping_mul(0x9e37_79b9);
                    1 + ((z >> 15) ^ z) % 17
                })
            })
            .collect();
        Self { costs }
    }

    pub fn distances(&self, case: Case) -> Vec<u32> {
        let n = case.hubs;
        let mut goals = [false; CELLS];
        for i in 0..n {
            goals[hub(i)] = true;
        }
        let mut result = Vec::with_capacity(n * n);
        let mut queue = BinaryHeap::new();
        for i in 0..n {
            let mut dist = [INF; CELLS];
            dist[hub(i)] = 0;
            queue.clear();
            queue.push(Reverse((0, hub(i))));
            let mut remaining = n;
            while let Some(Reverse((d, u))) = queue.pop() {
                if d != dist[u] {
                    continue;
                }
                remaining -= usize::from(goals[u]);
                if remaining == 0 {
                    break;
                }
                for (v, cost) in neighbors(u).into_iter().zip(self.costs[u]) {
                    if d + cost < dist[v] {
                        dist[v] = d + cost;
                        queue.push(Reverse((dist[v], v)));
                    }
                }
            }
            assert_eq!(remaining, 0);
            result.extend((0..n).map(|j| dist[hub(j)]));
        }
        result
    }
}

pub struct Rows {
    pub levels: Vec<usize>,
    pub states: Vec<(f64, f64, f64, usize)>,
    pub actions: Vec<(f64, usize)>,
    pub outcomes: Vec<(f64, f64, f64, usize)>,
}

impl Rows {
    pub fn build(case: Case, distances: &[u32], epoch: usize) -> Self {
        let (s, a, e) = case.shape();
        let mut levels = Vec::with_capacity(case.depth + 2);
        let mut states = Vec::with_capacity(s);
        let mut actions = Vec::with_capacity(a);
        let mut outcomes = Vec::with_capacity(e);
        let n = case.hubs;
        levels.push(0);
        for t in 0..case.depth {
            let count = if t == 0 { case.roots } else { n };
            let begin_next = states.len() + count;
            for i in 0..count {
                let u = if t == 0 { (i + epoch) % n } else { i };
                let forced = t + 1 == case.depth && u < case.forced;
                for target in 0..if forced { 1 } else { n } {
                    let k = if forced { 1 } else { case.outcomes };
                    for delta in 0..k {
                        let j = (target + delta) % n;
                        let pay = if forced {
                            0
                        } else {
                            32 + ((j * 73 + t * 43 + epoch * 19) % 113)
                        };
                        let margin = pay as f64 - f64::from(distances[u * n + j]);
                        outcomes.push(((k - delta) as f64, margin / 128., 0.97, begin_next + j));
                    }
                    let prior = 1. / (1. + f64::from(distances[u * n + target]));
                    actions.push((prior, outcomes.len()));
                }
                states.push((0., 0., 0.25, actions.len()));
            }
            levels.push(states.len());
        }
        for j in 0..if case.forced == n { 1 } else { n } {
            states.push((-f64::from(distances[j * n]) / 128., 1., 0.25, actions.len()));
        }
        levels.push(states.len());
        assert_eq!((states.len(), actions.len(), outcomes.len()), (s, a, e));
        Self {
            levels,
            states,
            actions,
            outcomes,
        }
    }

    pub fn graph(&self) -> Result<Graph, String> {
        Graph::new(&self.levels, &self.states, &self.actions, &self.outcomes)
    }
}

#[cfg(test)]
pub fn check_grid() {
    let uniform = Street {
        costs: vec![[1; 4]; CELLS],
    };
    let case = CASES[0];
    let matrix = uniform.distances(case);
    for u in 0..case.hubs {
        for v in 0..case.hubs {
            let x = hub(u);
            let y = hub(v);
            let exact = (x / SIDE).abs_diff(y / SIDE) + (x % SIDE).abs_diff(y % SIDE);
            assert_eq!(matrix[u * case.hubs + v] as usize, exact);
        }
    }
}
