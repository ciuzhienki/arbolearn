//! Use only the observations and the frozen development controls for routing.

use super::{TRAIN, Table, timed};
use crate::planning::{complete, pool};
use crate::task::GAMMA;
type Pair = (f64, f64);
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

pub struct Plans {
    xs: [f64; 5],
    local: [f64; 90],
    coefficients: [[f64; 3]; 18],
    pooled: [f64; 18],
}

impl Plans {
    pub fn new(xs: [f64; 5], data: &Table, clock: &mut [u128]) -> Self {
        let model = timed(&mut clock[0], || complete(xs, data));
        let pool = timed(&mut clock[1], || pool(data));
        let ns = &mut clock[2..5];
        let local = timed(&mut ns[0], || solve(&model));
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
        let pooled = timed(&mut ns[2], || solve(&pool));
        Self {
            xs,
            local,
            coefficients,
            pooled,
        }
    }

    pub fn predict(&self, method: usize, i: usize, x: f64) -> [f64; 3] {
        std::array::from_fn(|a| {
            let j = i % 6 * 3 + a;
            match method {
                0 => {
                    let hi = self.xs.partition_point(|v| *v < x);
                    let k = (hi - 1) * 18 + j;
                    let w = (x - self.xs[hi - 1]) / (self.xs[hi] - self.xs[hi - 1]);
                    (1. - w) * self.local[k] + w * self.local[k + 18]
                }
                1 => {
                    let [c, b, a] = self.coefficients[j];
                    c + x * (b + a * x)
                }
                2 => self.pooled[j],
                _ => unreachable!(),
            }
        })
    }
}

#[derive(Default)]
struct Covariance {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}

impl Covariance {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1.;
        let dx = x - self.x;
        let dy = y - self.y;
        self.x += dx / self.n;
        self.y += dy / self.n;
        self.xx += dx * (x - self.x);
        self.yy += dy * (y - self.y);
        self.xy += dx * (y - self.y);
    }

    fn correlation(&self) -> f64 {
        if self.xx <= self.n * (1e-12 * self.x.abs().max(1.)).powi(2)
            || self.yy <= self.n * (1e-12 * self.y.abs().max(1.)).powi(2)
        {
            0.
        } else {
            self.xy / (self.xx * self.yy).sqrt()
        }
    }
}

pub fn reliability(xs: [f64; 5], data: &Table) -> f64 {
    let mut rewards = Covariance::default();
    let mut successors = Covariance::default();
    for (i, &(r, k, n)) in data.iter().enumerate() {
        if n == 0 {
            continue;
        }
        for j in (i + 18..90).step_by(18) {
            let (s, h, m) = data[j];
            if m == 0 {
                continue;
            }
            let x = (xs[j / 18] - xs[i / 18]).abs();
            rewards.add(x, (r / f64::from(n) - s / f64::from(m)).powi(2));
            if i % 18 < 12 {
                successors.add(
                    x,
                    (f64::from(k) / f64::from(n) - f64::from(h) / f64::from(m)).powi(2),
                );
            }
        }
    }
    (rewards.correlation() + successors.correlation()) * 0.5
}

pub fn decode(id: u8) -> (usize, usize, f64) {
    match usize::from(id) {
        t @ 0..=2 => (0, t, 0.),
        n @ 3..=9 => (n - 3, 0, 1.),
        z @ 10..=156 => (
            (z - 10) / 21,
            (z - 10) % 21 / 7,
            ((z - 10) % 7 + 1) as f64 / 8.,
        ),
        _ => panic!("wrong blend index"),
    }
}

pub fn route(control: &[u64], coverage: f64, quality: f64) -> [u8; 7] {
    let &[
        neural,
        table,
        fixed,
        left,
        right,
        feature,
        bits,
        lower,
        higher,
        interior,
    ] = control
    else {
        panic!("missing rule")
    };
    let threshold = f64::from_bits(bits);
    assert!(threshold.is_finite());
    let split = match feature {
        0 => true,
        1 => coverage <= threshold,
        2 => quality <= threshold,
        _ => panic!("feature identifier"),
    };
    [
        if split { lower } else { higher },
        fixed,
        if coverage <= 1.5 { left } else { right },
        neural,
        table,
        2,
        interior,
    ]
    .map(|v| u8::try_from(v).unwrap())
}

#[test]
fn gates_and_endpoints() {
    let mut tiny = Covariance::default();
    tiny.add(1., 1.);
    tiny.add(2., 1. + 1e-14);
    assert_eq!(tiny.correlation(), 0.);
    assert_eq!(decode(2), (0, 2, 0.));
    assert_eq!(decode(9), (6, 0, 1.));
    assert_eq!(decode(10), (0, 0, 0.125));
    assert_eq!(decode(156), (6, 2, 0.875));
    let test = [3, 2, 10, 0, 3, 2, 0.5f64.to_bits(), 42, 111, 67];
    assert_eq!(route(&test, 1.5, 0.5), [42, 10, 0, 3, 2, 2, 67]);
    assert_eq!(route(&test, 2., 0.51), [111, 10, 3, 3, 2, 2, 67]);
    assert_eq!(
        reliability([0., 0.125, 0.25, 0.75, 1.], &[(1., 0, 1); 90]),
        0.
    );
}
