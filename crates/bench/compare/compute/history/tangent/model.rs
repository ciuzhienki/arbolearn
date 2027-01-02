//! Dense ReLU networks with one pooled direction and a separate row-norm calculation.
use crate::task::{Row, draw, features};

pub const SHALLOW: usize = 227;
pub const DEEP: usize = 387;
pub type Weights<const N: usize> = [f64; N];

fn width<const N: usize>() -> usize {
    match N {
        SHALLOW => 32,
        DEEP => 16,
        _ => panic!("unexpected architecture"),
    }
}

fn relu(z: f64) -> f64 {
    assert!(z.is_finite(), "invalid hidden value");
    z.max(0.)
}

pub fn initial<const N: usize>(seed: u64) -> Weights<N> {
    let k = width::<N>();
    let outer = (6.0 / (3 + k) as f64).sqrt();
    std::array::from_fn(|i| {
        let scale = if i < 3 * k || (N - 3 - 3 * k..N - 3).contains(&i) {
            outer
        } else if N == DEEP && (64..320).contains(&i) {
            (6.0_f64 / 32.).sqrt()
        } else {
            return 0.;
        };
        (2. * draw(seed, i) - 1.) * scale
    })
}

#[derive(Clone, Copy, Default)]
pub struct Point {
    pub q: Row,
    x: Row,
    h: [f64; 32],
}

impl Point {
    pub fn new<const N: usize>(m: &Weights<N>, row: usize) -> Self {
        let x = features(row);
        let k = width::<N>();
        let mut h = [0.; 32];
        for j in 0..k {
            h[j] = relu(m[3 * k + j] + x[0] * m[j] + x[1] * m[k + j] + x[2] * m[2 * k + j]);
        }
        if N == DEEP {
            for j in 0..16 {
                h[16 + j] = relu((0..16).fold(m[320 + j], |s, i| s + h[i] * m[64 + i * 16 + j]));
            }
        }
        let q = std::array::from_fn(|a| {
            let base = N - 3 - (3 - a) * k;
            (0..k).fold(m[N - 3 + a], |s, i| s + m[base + i] * h[32 - k + i])
        });
        assert!(q.iter().all(|x| x.is_finite()), "invalid forecast");
        Self { q, x, h }
    }

    // The first k entries are the first layer. With two layers the others are the second layer.
    fn back<const N: usize>(&self, m: &Weights<N>, weights: Row) -> [f64; 32] {
        let k = width::<N>();
        let mut slope = [0.; 32];
        for j in 0..k {
            if self.h[32 - k + j] > 0. {
                slope[32 - k + j] =
                    (0..3).fold(0., |s, a| s + m[N - 3 - (3 - a) * k + j] * weights[a]);
            }
        }
        if N == DEEP {
            for i in 0..16 {
                if self.h[i] > 0. {
                    slope[i] = (0..16).fold(0., |s, j| s + m[64 + i * 16 + j] * slope[16 + j]);
                }
            }
        }
        slope
    }

    pub fn add<const N: usize>(&self, m: &Weights<N>, weights: Row, out: &mut Weights<N>) {
        let k = width::<N>();
        let slope = self.back(m, weights);
        for (a, scale) in weights.iter().enumerate() {
            out[N - 3 + a] += scale;
            for j in 0..k {
                out[N - 3 - (3 - a) * k + j] += self.h[32 - k + j] * scale;
            }
        }
        if N == DEEP {
            for j in 0..16 {
                out[320 + j] += slope[16 + j];
                for i in 0..16 {
                    out[64 + i * 16 + j] += self.h[i] * slope[16 + j];
                }
            }
        }
        for (j, &t) in slope[..k].iter().enumerate() {
            out[3 * k + j] += t;
            for i in 0..3 {
                out[i * k + j] += self.x[i] * t;
            }
        }
    }

    // A weight block is the outer product of its input and output derivative.
    pub fn row_norm2<const N: usize>(&self, m: &Weights<N>, a: usize) -> f64 {
        let k = width::<N>();
        let mut one = [0.; 3];
        one[a] = 1.;
        let slope = self.back(m, one);
        let mut v = 1. + norm(&self.h[32 - k..]);
        if N == DEEP {
            v += (1. + norm(&self.h[..16])) * norm(&slope[16..]);
        }
        v + (1. + norm(&self.x)) * norm(&slope[..k])
    }

    pub fn tangent<const N: usize>(&self, m: &Weights<N>, g: &Weights<N>) -> Row {
        let k = width::<N>();
        let mut derivative = [0.; 32];
        for j in 0..k {
            if self.h[j] > 0. {
                derivative[j] = g[3 * k + j]
                    + self.x[0] * g[j]
                    + self.x[1] * g[k + j]
                    + self.x[2] * g[2 * k + j];
            }
        }
        if N == DEEP {
            for j in 0..16 {
                if self.h[16 + j] > 0. {
                    derivative[16 + j] = (0..16).fold(g[320 + j], |s, i| {
                        let pos = 64 + i * 16 + j;
                        s + (self.h[i] * g[pos] + m[pos] * derivative[i])
                    });
                }
            }
        }
        std::array::from_fn(|a| {
            (0..k).fold(g[N - 3 + a], |s, j| {
                let i = N - 3 - (3 - a) * k + j;
                s + (self.h[32 - k + j] * g[i] + m[i] * derivative[32 - k + j])
            })
        })
    }
}

pub fn norm(v: &[f64]) -> f64 {
    v.iter().fold(0., |s, y| s + y * y)
}
