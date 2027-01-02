//! Replay and query coordinates. No evaluation labels enter the worker.
use super::{Input, Item, Observation};
use crate::common::draw;
use arbolearn::rl::{Discrete, Step, Transition};

pub const TRAIN: usize = 192;
pub const ACTIONS: [(i32, i32); 8] = [
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
];

#[derive(Clone, Copy)]
struct Point {
    i: i32,
    j: i32,
    t: i32,
}

fn reflect(i: i32) -> i32 {
    if i > 15 {
        30 - i
    } else if i < -15 {
        -30 - i
    } else {
        i
    }
}

impl Point {
    fn coordinates(self) -> (f64, f64) {
        (self.i as f64 / 16., self.j as f64 / 16.)
    }
    fn observe(self) -> Observation {
        let (x, y) = self.coordinates();
        Discrete::new(
            [x as f32, y as f32, (self.t - 1) as f32],
            [0, 1, 2, 3, 4, 5, 6, 7],
        )
    }
    fn next(self, a: usize, moved: bool) -> Self {
        let (u, v) = if moved { ACTIONS[a] } else { (0, 0) };
        Self {
            i: reflect(self.i + 4 * u),
            j: reflect(self.j + 4 * v),
            t: self.t + 1,
        }
    }
    fn quote(self, a: usize) -> f64 {
        let (x, y) = self.coordinates();
        let t = (self.t - 1) as f64;
        let (u, v) = ACTIONS[a];
        let scale = if u * v != 0 { 0.75 } else { 1. };
        0.38 * scale * ((u as f64) * (x + 0.25 * t) + (v as f64) * (y - 0.25 * t))
    }
    fn courier(self, a: usize) -> f64 {
        let (p, q) = [(-0.5, 0.25), (0.25, 0.5), (0.5, -0.25)][self.t as usize];
        let (x, y) = self.coordinates();
        let (u, v) = ACTIONS[a];
        0.45 - 0.23 * ((x - p) * (x - p) + (y - q) * (y - q))
            + 0.10 * ((p - x) * (u as f64) + (q - y) * (v as f64))
            - 0.04 * ((u * u + v * v) as f64)
    }
    fn item(self, action: usize, moved: bool, positive: bool, pairs: bool) -> Item {
        let live = self.t < 2;
        let next = self.next(action, moved);
        let reward = if pairs {
            let best = if live {
                (0..8)
                    .map(|a| next.quote(a))
                    .fold(f64::NEG_INFINITY, f64::max)
            } else {
                0.
            };
            self.quote(action) - 0.95 * best
        } else {
            self.courier(action)
        };
        let payment = reward + if positive { 0.30 } else { -0.30 };
        let next = if live {
            Step::new(next.observe(), payment)
        } else {
            Step::terminal(Discrete::new([0.; 3], []), payment)
        };
        Transition {
            observation: self.observe(),
            action,
            next,
            info: (),
        }
    }
}
fn grid(start_i: i32, start_j: i32) -> Vec<Point> {
    let mut points = Vec::new();
    for t in 0..3 {
        for i in (start_i..=15).step_by(4) {
            for j in (start_j..=15).step_by(4) {
                points.push(Point { i, j, t });
            }
        }
    }
    points
}

pub struct Tape {
    pub batches: Vec<Vec<Item>>,
    pub queries: Vec<Observation>,
    pub support: Vec<Vec<usize>>,
    pub trace: Vec<u8>,
    pub replay: Vec<usize>,
}

pub fn generate(req: &Input) -> Tape {
    let [replay, _, mask] = req.seeds;
    let pairs = match req.task.as_str() {
        "Courier3" | "Courier6" => false,
        "Pairs3" => true,
        _ => panic!("task"),
    };
    let width = if req.task == "Courier6" { 6 } else { 3 };
    let states = grid(-15, -13);
    assert_eq!(states.len(), TRAIN);
    let holdout = grid(-13, -15);
    let queries = states.iter().chain(&holdout).map(|s| s.observe()).collect();
    let support = (0..TRAIN)
        .map(|r| {
            let mut order = [0, 1, 2, 3, 4, 5, 6, 7];
            order.sort_by(|&a, &b| {
                draw(mask, 8 * r + a)
                    .total_cmp(&draw(mask, 8 * r + b))
                    .then(a.cmp(&b))
            });
            order[..width].to_vec()
        })
        .collect::<Vec<_>>();
    let mut trace = Vec::with_capacity(TRAIN * 120);
    let mut batches = Vec::new();
    for k in 0..120 {
        let mut batch = Vec::with_capacity(TRAIN);
        for (r, &s) in states.iter().enumerate() {
            let j = 3 * (k * TRAIN + r);
            let a = support[r][(draw(replay, j) * 6.) as usize % width];
            let moved = draw(replay, j + 1) < 0.75;
            let positive = draw(replay, j + 2) < 0.5;
            trace.push(a as u8 | ((moved as u8) << 3) | ((positive as u8) << 4));
            batch.push(s.item(a, moved, positive, pairs));
        }
        assert_eq!(
            batch
                .iter()
                .filter(|r| r.next.backup(0.95).discount > 0.)
                .count(),
            128
        );
        batches.push(batch);
    }
    let mut order: Vec<usize> = (0..120).collect();
    for pass in 0..2 {
        let mut indices: Vec<usize> = (0..120).collect();
        let base = 3 * TRAIN * 120 + 120 * pass;
        indices.sort_by(|&a, &b| {
            draw(replay, base + a)
                .total_cmp(&draw(replay, base + b))
                .then(a.cmp(&b))
        });
        order.extend(indices);
    }
    order.truncate(334);
    Tape {
        replay: order,
        batches,
        queries,
        support,
        trace,
    }
}
