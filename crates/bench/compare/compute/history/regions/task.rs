//! Run one fit per process. The fitted task can sample only observed contexts.

#[allow(dead_code)]
#[path = "../task.rs"]
mod common;
pub use common::{ACTIONS, GAMMA, Row, Sample, TRAIN, draw};
use std::sync::OnceLock;

pub static ANCHORS: OnceLock<[f64; 5]> = OnceLock::new();
pub const TEST: usize = 96;

pub fn midpoint(row: usize) -> f64 {
    assert!(row < TEST);
    (17 + 2 * (row / 6)) as f64 / 64.
}

pub fn support(layout: u64) -> [f64; 5] {
    if layout.is_multiple_of(2) {
        [0., 0.125, 0.25, 0.75, 1.]
    } else {
        [0., 0.25, 0.75, 0.875, 1.]
    }
}

pub fn features(row: usize) -> [f64; 3] {
    encode(row, ANCHORS.get().unwrap())
}

fn encode(row: usize, xs: &[f64; 5]) -> [f64; 3] {
    let x = if row < TRAIN {
        xs[row / 6]
    } else {
        midpoint(row - TRAIN)
    };
    [
        2. * x - 1.,
        (row / 2 % 3) as f64 - 1.,
        2. * (row % 2) as f64 - 1.,
    ]
}

pub fn batch(target: bool, seed: u64, index: usize) -> [[Sample; ACTIONS]; TRAIN] {
    let xs = ANCHORS.get().unwrap();
    std::array::from_fn(|i| {
        let x = xs[i / 6];
        let (s, t) = ((i % 2) as f64, i / 2 % 3);
        std::array::from_fn(|j| {
            let a = j as f64;
            let p = if target {
                (0.60 + 0.30 * s) / (1. + x).powi(j as i32)
            } else {
                let base = (0.50 + 0.35 * s) / (1. + 2. * x * x);
                1. - (1. - base) * 0.6_f64.powi(j as i32)
            };
            assert!((0.15 - 1e-12..=0.946 + 1e-12).contains(&p));
            let y = f64::from(draw(seed, (index * TRAIN + i) * ACTIONS + j) < p);
            let reward = if target {
                0.16 * a - 0.06 * f64::from(j == 2) + 0.20 * s - (1. - y) * (0.25 + 0.25 * t as f64)
            } else {
                y - 0.18 * a
            };
            Sample {
                reward,
                next: (t < 2).then_some(i / 2 * 2 + 2 + y as usize),
            }
        })
    })
}

#[test]
fn separated_regions() {
    for side in [0, 1] {
        let xs = support(side);
        assert!(xs.iter().all(|&x| x <= 0.25 || x >= 0.75));
        assert!(xs.windows(2).all(|x| x[0] < x[1]));
        let extra = if side == 0 { 6 } else { 18 };
        assert_eq!(
            encode(extra, &xs),
            [if side == 0 { -0.75 } else { 0.75 }, -1., -1.]
        );
    }
    assert!((0..TEST).map(midpoint).all(|x| x > 0.25 && x < 0.75));
    assert_eq!(
        (0..TEST)
            .step_by(6)
            .map(midpoint)
            .filter(|&x| x > 0.5 && x < 16. / 29.)
            .count(),
        2
    );
}

#[test]
fn no_transition_crosses_an_anchor() {
    ANCHORS.set(support(1)).unwrap();
    for target in [false, true] {
        for (row, samples) in batch(target, 0, 0).into_iter().enumerate() {
            let x = support(1)[row / 6];
            assert_eq!(features(row)[0], 2. * x - 1.);
            for sample in samples {
                assert_eq!(sample.next.is_none(), row % 6 >= 4);
                if let Some(j) = sample.next {
                    assert!(j < TRAIN);
                    assert_eq!(j / 6, row / 6);
                    assert_eq!(j / 2, row / 2 + 1);
                }
            }
        }
    }
}
