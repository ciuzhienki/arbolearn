//! Flat allocation and the library's forced continuation control.

use crate::world::World;
use arbolearn::game::{Game, ZeroSum};
use arbolearn::search::{Config, Evaluation, Noise, RootPolicy, Search, Spec, Statistics, Status};
use std::cmp::Ordering;

pub struct Trial<'a> {
    world: &'a World,
    sums: Vec<u64>,
    pub visits: Vec<u32>,
    pub trace: Vec<(usize, u32)>,
    pub initial: u32,
}

impl<'a> Trial<'a> {
    pub fn new(world: &'a World, budget: usize) -> Self {
        Self {
            world,
            sums: vec![0; world.width()],
            visits: vec![0; world.width()],
            trace: Vec::with_capacity(budget),
            initial: 0,
        }
    }

    fn pull(&mut self, i: usize) -> u32 {
        let x = self.world.sample(i, self.visits[i]);
        self.trace.push((i, x));
        self.visits[i] += 1;
        self.sums[i] += u64::from(x);
        x
    }

    fn order(&self, i: usize, j: usize) -> Ordering {
        (self.sums[j] * u64::from(self.visits[i]))
            .cmp(&(self.sums[i] * u64::from(self.visits[j])))
            .then(i.cmp(&j))
    }

    fn leader(&self, indices: impl Iterator<Item = usize>) -> usize {
        indices
            .filter(|&i| self.visits[i] > 0)
            .min_by(|&i, &j| self.order(i, j))
            .expect("no sample")
    }

    fn cyclic(&mut self, budget: usize, halve: bool) -> usize {
        let n = self.visits.len();
        let mut active: Vec<_> = (0..n).collect();
        let mut passes = 1;
        'stages: loop {
            for _ in 0..passes {
                for &i in &active {
                    self.pull(i);
                    if self.trace.len() == budget {
                        break 'stages;
                    }
                }
            }
            if halve {
                active.sort_unstable_by(|&a, &b| self.order(a, b));
                active.truncate(active.len().div_ceil(2));
                passes *= 2;
                if active.len() == 1 {
                    active = (0..n).collect();
                    passes = 1;
                }
            }
        }
        self.leader(0..n)
    }

    fn thirds(&mut self, budget: usize) -> usize {
        const LIFT: [usize; 8] = [1, 2, 3, 6, 9, 16, 27, 47];
        let mut boxes = vec![vec![Vec::<usize>::new(); 8]; 8];
        let mut fresh = 0;
        let mut top = 0;
        'sweep: while self.trace.len() < budget {
            for level in (0..=top).rev() {
                let Some(last) = boxes[level].iter().rposition(|b| !b.is_empty()) else {
                    continue;
                };
                for j in (0..=last).rev() {
                    if boxes[level][j].len() != 3
                        || boxes[level + 1][0].len() == 3
                        || boxes[level][j + 1].len() == 3
                    {
                        continue;
                    }
                    let mut full = std::mem::take(&mut boxes[level][j]);
                    full.sort_unstable_by(|&a, &b| self.order(a, b));
                    let extra = LIFT[level + 1];
                    assert!(self.trace.len() + extra <= budget, "unfinished promotion");
                    for _ in 0..extra {
                        self.pull(full[0]);
                    }
                    boxes[level + 1][0].push(full[0]);
                    boxes[level][j + 1].push(full[1]);
                    top = top.max(level + 1);
                    if self.trace.len() == budget {
                        break 'sweep;
                    }
                }
            }
            if boxes[0][0].len() < 3 {
                assert!(fresh < self.visits.len());
                self.pull(fresh);
                boxes[0][0].push(fresh);
                fresh += 1;
            }
        }
        self.leader(boxes[top][0].iter().copied())
    }

    pub fn play(&mut self, name: &str, budget: usize, seed: u64, tuned: u32) -> usize {
        match name {
            "B3" => self.thirds(budget),
            "ASH" => self.cyclic(budget, true),
            "Cycle" => self.cyclic(budget, false),
            _ => self.native(name, budget as u32, seed, tuned),
        }
    }

    fn native(&mut self, name: &str, budget: u32, seed: u64, tuned: u32) -> usize {
        let actions: Vec<_> = (0..self.visits.len()).collect();
        let priors = vec![1_f32; actions.len()];
        let game = Arm {
            n: actions.len(),
            arm: None,
        };
        let mut search = Search::new(
            game,
            Config {
                seed,
                ..Config::default()
            },
        );
        let resume = name == "Resume" && budget > 64;
        let mut spec = Spec::halving(if resume { 64 } else { budget });
        if name != "Drawn" {
            spec.noise = Noise::Zero;
        }
        spec.root = match name {
            "Resume" | "T16" | "Drawn" => spec.root,
            "Matched" => RootPolicy::from_candidates(if budget == 64 { 26 } else { 140 }),
            "Adaptive" => RootPolicy::adaptive(budget),
            "Tuned" => RootPolicy::from_candidates(tuned),
            _ => RootPolicy::from_candidates(name.strip_prefix('K').unwrap().parse().unwrap()),
        };
        let mut pending = Vec::new();
        let mut choice = 0;
        let count = if resume { 2 } else { 1 };
        for phase in 0..count {
            if phase == 1 {
                spec.root = RootPolicy::Interior;
                spec.budget = Some(budget - 64);
                spec.statistics = Statistics::Keep;
            }
            search.begin(spec.clone()).unwrap();
            loop {
                let report = search.step(1, &mut pending);
                if matches!(report.status, Status::Finished(_)) {
                    break;
                }
                assert!(report.placed > 0 || !pending.is_empty());
                for req in pending.drain(..) {
                    let evaluation = if let Some(i) = req.state.arm {
                        Evaluation {
                            value: ZeroSum(f64::from(self.pull(i)) / f64::from(self.world.scale)),
                            actions: &[0],
                            priors: &[1.0],
                        }
                    } else {
                        self.initial += 1;
                        Evaluation {
                            value: ZeroSum(0.5),
                            actions: &actions,
                            priors: &priors,
                        }
                    };
                    search.resolve(req.token, evaluation).unwrap();
                }
            }
            choice = search.outcome().played_action().unwrap();
        }
        choice
    }
}

#[derive(Clone)]
struct Arm {
    n: usize,
    arm: Option<usize>,
}

impl Game for Arm {
    type Action = usize;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<usize>) {
        if self.arm.is_some() {
            out.push(0);
        } else {
            out.extend(0..self.n);
        }
    }
    fn play(&mut self, action: usize) {
        self.arm.get_or_insert(action);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}
