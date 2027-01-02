//! The clock counts actual updates. The parameter sums have no effect on learning.
use crate::model::{Point, Weights, norm};
use crate::task::{GAMMA, Row, Sample, TRAIN};
use std::array;

pub const UM: usize = 0;
pub const K: usize = 1;
pub const HUBER: usize = 2;
pub const ADAM: usize = 3;
pub const CODES: usize = 19;
pub const CELLS: usize = 90;
pub type Batch = [[Sample; 3]; TRAIN];
pub type Cache = [Row; TRAIN];

#[derive(Clone, Debug, PartialEq)]
pub struct Adam<const N: usize> {
    pub first: Weights<N>,
    pub second: Weights<N>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Fit<const N: usize> {
    pub m: Weights<N>,
    pub sum: Weights<N>,
    pub count: usize,
    pub code: usize,
    pub adam: Option<Box<Adam<N>>>,
    pub frozen: Option<Box<Cache>>,
}

fn cache<const N: usize>(m: &Weights<N>) -> Box<Cache> {
    Box::new(array::from_fn(|i| Point::new(m, i).q))
}

fn score(values: &[Point; TRAIN], frozen: Option<&Cache>, j: usize) -> f64 {
    let q = values[j].q;
    let best = (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a });
    frozen.map_or(q[best], |saved| saved[j][best])
}

pub fn direction<const N: usize>(
    m: &Weights<N>,
    frozen: Option<&Cache>,
    code: usize,
    batch: &Batch,
    keys: &[usize],
) -> (Weights<N>, f64, bool) {
    let mut used = [false; TRAIN];
    let mut requested = [false; TRAIN];
    for &k in keys {
        let i = k / 3;
        used[i] = true;
        requested[i] = true;
        if let Some(j) = batch[i][k % 3].next {
            requested[j] = true;
        }
    }
    let q: [Point; TRAIN] = array::from_fn(|i| {
        if requested[i] {
            Point::new(m, i)
        } else {
            Point::default()
        }
    });
    let mut slopes = [[0.; 3]; TRAIN];
    let mut pooled = [[0.; 3]; TRAIN];
    for &k in keys {
        let (i, a) = (k / 3, k % 3);
        let r = batch[i][a];
        let y = r.reward + r.next.map_or(0., |j| GAMMA * score(&q, frozen, j));
        let e = q[i].q[a] - y;
        assert!(e.is_finite(), "invalid residual");
        slopes[i][a] = if code == K {
            pooled[i][a] = e;
            let z = q[i].row_norm2(m, a);
            assert!(z.is_finite());
            if z > 0. { e / z } else { 0. }
        } else if code == HUBER || code >= ADAM + 8 {
            e.clamp(-1., 1.)
        } else {
            e
        };
    }
    let mut g = [0.; N];
    for i in 0..TRAIN {
        if used[i] {
            q[i].add(m, slopes[i], &mut g);
        }
    }
    for v in &mut g {
        *v /= keys.len() as f64;
    }
    assert!(g.iter().all(|z| z.is_finite()), "invalid gradient");
    if code < ADAM {
        let deriv: Cache = array::from_fn(|i| {
            if used[i] {
                q[i].tangent(m, &g)
            } else {
                [0.; 3]
            }
        });
        let c = keys.iter().fold(0., |s, &k| {
            let y = deriv[k / 3][k % 3];
            s + y * y
        }) / keys.len() as f64;
        let mut blocked = false;
        let n = if code == K {
            let mut raw = [0.; N];
            for i in 0..TRAIN {
                if used[i] {
                    q[i].add(m, pooled[i], &mut raw);
                }
            }
            let d = g
                .iter()
                .zip(&raw)
                .fold(0., |s, (u, v)| s + u * (v / keys.len() as f64));
            assert!(d.is_finite());
            blocked = d <= 0. && raw.iter().any(|x| *x != 0.);
            d.max(0.)
        } else {
            norm(&g)
        };
        assert!(
            c.is_finite() && n.is_finite() && (c != 0. || g.iter().all(|x| *x == 0.)),
            "invalid curvature"
        );
        let rate = if c == 0. { 0. } else { n / c };
        assert!(rate.is_finite(), "step overflow");
        (g, rate, blocked)
    } else {
        (g, [0.004, 0.008, 0.016, 0.032][(code - ADAM) % 4], false)
    }
}

impl<const N: usize> Fit<N> {
    pub fn new(m: Weights<N>, code: usize) -> Self {
        assert!(code < CODES);
        let frozen = (code >= ADAM && (code - ADAM) % 8 >= 4).then(|| cache(&m));
        let adam = (code >= ADAM).then(|| {
            Box::new(Adam {
                first: [0.; N],
                second: [0.; N],
            })
        });
        Self {
            m,
            sum: [0.; N],
            count: 0,
            code,
            adam,
            frozen,
        }
    }

    pub fn advance(&mut self, batch: &Batch, keys: &[usize]) -> (f64, bool) {
        let (g, rate, blocked) = direction(&self.m, self.frozen.as_deref(), self.code, batch, keys);
        self.count += 1;
        if let Some(state) = &mut self.adam {
            let b = 1. - 0.9_f64.powi(self.count as i32);
            let d = 1. - 0.999_f64.powi(self.count as i32);
            for (i, v) in g.iter().enumerate() {
                state.first[i] = 0.9 * state.first[i] + 0.1 * v;
                state.second[i] = 0.999 * state.second[i] + 0.001 * v * v;
                self.m[i] -= rate * (state.first[i] / b) / ((state.second[i] / d).sqrt() + 1e-8);
            }
        } else {
            for (x, y) in self.m.iter_mut().zip(g) {
                *x -= rate * y;
            }
        }
        assert!(self.m.iter().all(|v| v.is_finite()), "invalid weight");
        if let Some(frozen) = &mut self.frozen
            && self.count.is_multiple_of(14)
        {
            **frozen = array::from_fn(|i| Point::new(&self.m, i).q);
        }
        (rate, blocked)
    }

    pub fn add(&mut self) {
        for (s, x) in self.sum.iter_mut().zip(&self.m) {
            *s += x;
        }
    }

    pub fn mean(&self) -> Weights<N> {
        assert!(self.count > 0);
        self.sum.map(|s| s / self.count as f64)
    }
}

// Average all six gradients at the same weights. The direction of each update is a decrement.
pub fn split<const N: usize>(
    m: &Weights<N>,
    batch: &Batch,
    all: &[usize],
    order: &[usize],
) -> [f64; 6] {
    let (g, rate, _) = direction(m, None, UM, batch, all);
    let groups: Vec<_> = order
        .as_chunks::<15>()
        .0
        .iter()
        .map(|keys| direction(m, None, UM, batch, keys))
        .collect();
    let r = groups.iter().fold(0., |s, (_, z, _)| s + z) / 6.;
    let mut variance = 0.;
    let mut covariance = [0.; N];
    let mut delta = [0.; N];
    let mut mean = [0.; N];
    for (local, z, _) in &groups {
        for i in 0..N {
            let d = local[i] - g[i];
            variance += d * d;
            mean[i] += local[i] / 6.;
            covariance[i] += (z - r) * d / 6.;
            delta[i] += z * local[i] / 6.;
        }
    }
    let mut err = 0.0_f64;
    for i in 0..N {
        delta[i] -= rate * g[i];
        let residual = delta[i] - (r - rate) * g[i] - covariance[i];
        err = err.max(residual.abs()).max((mean[i] - g[i]).abs());
    }
    assert!(err < 1e-9);
    [
        (variance / 6.).sqrt(),
        (r - rate).abs() * norm(&g).sqrt(),
        norm(&covariance).sqrt(),
        norm(&delta).sqrt(),
        rate,
        r,
    ]
}
