//! Impute only absent entries. Plan from empirical rewards and transition counts.
use super::{TRAIN, Table, greedy, timed};
use crate::task::GAMMA;

type Pair = (f64, f64);
type Model = [Pair; 90];

pub fn complete(xs: [f64; 5], data: &Table) -> Model {
    let means: [Option<Pair>; 90] =
        data.map(|(r, k, n)| (n > 0).then(|| (r / f64::from(n), f64::from(k) / f64::from(n))));
    std::array::from_fn(|i| {
        means[i].unwrap_or_else(|| {
            let index = i / 18;
            let at = |j: usize| means[18 * j + i % 18];
            let left = (0..index).rev().find(|&j| at(j).is_some());
            let right = (index + 1..5).find(|&j| at(j).is_some());
            if let (Some(lo), Some(hi)) = (left, right) {
                let p = (xs[index] - xs[lo]) / (xs[hi] - xs[lo]);
                let (a, b) = at(lo).unwrap();
                let (c, d) = at(hi).unwrap();
                ((1. - p) * a + p * c, (1. - p) * b + p * d)
            } else {
                at(left.or(right).expect("one donor per cell")).unwrap()
            }
        })
    })
}

fn backup(i: usize, (r, p): Pair, v: &[f64]) -> f64 {
    let j = i / 6 * 2 + 2;
    if i % 18 < 12 {
        r + GAMMA * ((1. - p) * v[j] + p * v[j + 1])
    } else {
        r
    }
}

fn solve<const N: usize>(model: &[Pair; N]) -> [f64; N] {
    let mut q = [0.; N];
    let mut v = [f64::NEG_INFINITY; TRAIN];
    for i in (0..N).rev() {
        q[i] = backup(i, model[i], &v);
        v[i / 3] = v[i / 3].max(q[i]);
    }
    q
}

pub fn rank(data: &Model, candidates: &[[u8; TRAIN]; 7], fixed: usize) -> (usize, [f64; 7]) {
    let scores = candidates.each_ref().map(|actions| {
        let mut v = [0.; TRAIN];
        for j in (0..TRAIN).rev() {
            let i = j * 3 + usize::from(actions[j]);
            v[j] = backup(i, data[i], &v);
        }
        v.iter().sum::<f64>() / TRAIN as f64
    });
    let best = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let chosen = std::iter::once(fixed)
        .chain(0..7)
        .find(|&k| best - scores[k] <= 1e-10);
    (chosen.unwrap(), scores)
}

pub fn pool(data: &Table) -> [Pair; 18] {
    std::array::from_fn(|j| {
        let (r, k, n) = data[j..]
            .iter()
            .step_by(18)
            .fold((0., 0u16, 0u16), |(s, a, b), &(y, c, m)| {
                (s + y, a + c, b + m)
            });
        assert!(n > 0);
        (r / f64::from(n), f64::from(k) / f64::from(n))
    })
}

pub fn fill_from_pool(data: &Table, pooled: &[Pair; 18]) -> Model {
    std::array::from_fn(|j| {
        let (r, k, n) = data[j];
        if n == 0 {
            pooled[j % 18]
        } else {
            (r / f64::from(n), f64::from(k) / f64::from(n))
        }
    })
}

pub struct Plans {
    left: usize,
    local: [f64; 90],
    coefficients: [[f64; 3]; 18],
    pooled: [f64; 18],
}

impl Plans {
    pub fn new(xs: [f64; 5], pool: &[Pair; 18], model: &Model, ns: &mut [u128]) -> Self {
        let local = timed(&mut ns[0], || solve(model));
        let coefficients = timed(&mut ns[1], || {
            let dot = |a: [f64; 5], b: [f64; 5]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f64>();
            let mean = dot(xs, [1.; 5]) / 5.;
            let square = xs.map(|x| x * x);
            let second = dot(square, [1.; 5]) / 5.;
            let u = xs.map(|x| x - mean);
            let slope = dot(u, square) / dot(u, u);
            let w = xs.map(|x| x * x - second - slope * (x - mean));
            std::array::from_fn(|j| {
                let y = std::array::from_fn(|i| local[18 * i + j]);
                let a = dot(w, y) / dot(w, w);
                let b = dot(u, y) / dot(u, u) - slope * a;
                [dot(y, [1.; 5]) / 5. - mean * b - second * a, b, a]
            })
        });
        let pooled = timed(&mut ns[2], || solve(pool));
        Self {
            left: if xs[1] == 0.25 { 18 } else { 36 },
            local,
            coefficients,
            pooled,
        }
    }

    pub fn act(&self, method: usize, row: usize, x: f64, gap: bool) -> u8 {
        greedy(std::array::from_fn(|a| {
            let j = 3 * (row % 6) + a;
            match method {
                0 if gap => {
                    let k = self.left + j;
                    let p = 2. * (x - 0.25);
                    (1. - p) * self.local[k] + p * self.local[k + 18]
                }
                0 => self.local[3 * row + a],
                1 => {
                    let [c, b, a] = self.coefficients[j];
                    c + x * (b + a * x)
                }
                2 => self.pooled[j],
                _ => unreachable!(),
            }
        }))
    }
}

#[test]
fn observed_entries_and_unilateral_donors() {
    let mut data = [(0., 0, 0); 90];
    data[..18].fill((1., 1, 2));
    data[72] = (0., 0, 2);
    let fit = complete([0., 0.125, 0.25, 0.75, 1.], &data);
    assert_eq!(fit[0], (0.5, 0.5));
    assert_eq!(fit[18], (0.4375, 0.4375));
    assert_eq!(fit[36], (0.375, 0.375));
    assert_eq!(fit[89], (0.5, 0.5));
    assert_eq!(fit[72], (0., 0.));
    let candidates = [[0; TRAIN]; 7];
    assert_eq!(rank(&fit, &candidates, 6).0, 6);
}
