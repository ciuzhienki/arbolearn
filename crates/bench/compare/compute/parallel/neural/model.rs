//! Stations value prediction. Evaluation reads public tariffs and frozen weights only.

use std::{array, fs, io, path::Path};

pub const I: usize = 96;
pub const H: usize = 128;
pub const STATES: usize = 8193;
pub const PARAMETERS: usize = I * H + 2 * H + 1;

pub struct Model {
    pub w1: Vec<f32>,
    pub b1: Vec<f32>,
    pub w2: Vec<f32>,
    pub b2: f32,
}

impl Model {
    pub fn read(path: &Path) -> io::Result<Self> {
        let bytes = fs::read(path)?;
        if bytes.len() != 4 * PARAMETERS {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "wrong model length",
            ));
        }
        let p: Vec<_> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .copied()
            .map(f32::from_le_bytes)
            .collect();
        if !p.iter().all(|v| v.is_finite()) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "nonfinite parameter",
            ));
        }
        Ok(Self {
            w1: p[..I * H].to_vec(),
            b1: p[I * H..(I + 1) * H].to_vec(),
            w2: p[(I + 1) * H..(I + 2) * H].to_vec(),
            b2: p[PARAMETERS - 1],
        })
    }

    pub fn packed(&self) -> Vec<f32> {
        let mut p = Vec::with_capacity(PARAMETERS);
        p.extend_from_slice(&self.w1);
        p.extend_from_slice(&self.b1);
        p.extend_from_slice(&self.w2);
        p.push(self.b2);
        p
    }

    pub fn value(&self, x: &[f32], s: usize) -> f64 {
        assert!(s < STATES && x.len() == STATES * I);
        if s == STATES - 1 {
            return 0.;
        }
        f64::from(predict(self, &x[s * I..(s + 1) * I]))
    }

    pub(super) fn forward(&self, row: &[f32], hidden: &mut [f32; H]) -> f32 {
        assert_eq!(row.len(), I);
        assert_eq!(self.w1.len(), I * H);
        assert_eq!(self.w2.len(), H);
        hidden.copy_from_slice(&self.b1);
        for (&x, weights) in row.iter().zip(self.w1.as_chunks::<H>().0) {
            for j in 0..H {
                hidden[j] = x.mul_add(weights[j], hidden[j]);
            }
        }
        let mut value = f64::from(self.b2);
        for (h, &w) in hidden.iter_mut().zip(&self.w2) {
            *h = h.max(0.);
            value += f64::from(*h) * f64::from(w);
        }
        value as f32
    }
}

/// Predict a live state from one input row. The absorbing state bypasses the model.
pub fn predict(m: &Model, row: &[f32]) -> f32 {
    m.forward(row, &mut [0.; H])
}

fn fare(seed: u32, index: usize) -> i32 {
    let address = (u64::from(seed) << 32) | (32 << 24) | index as u64;
    let mut z = address.wrapping_add(0x9e37_79b9_7f4a_7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 60) as i32
}

fn distance(a: usize, b: usize) -> i32 {
    let x = (a % 8).abs_diff(b % 8);
    let y = (a / 8).abs_diff(b / 8);
    (x.min(8 - x) + y.min(4 - y)) as i32
}

pub(super) struct Board {
    fares: [[i32; 32]; 8],
    means: [f32; 8],
    busy: [f32; 8],
}

impl Board {
    pub(super) fn new(seed: u32) -> Self {
        let fares: [[_; 32]; 8] = array::from_fn(|t| array::from_fn(|a| fare(seed, 32 * t + a)));
        let means = fares.map(|row| (row.iter().sum::<i32>() - 240) as f32 / 128.);
        let busy = fares.map(|row| (row.iter().filter(|&&v| v >= 12).count() as f32 - 8.) / 8.);
        Self { fares, means, busy }
    }

    pub(super) fn gain(&self, t: usize, previous: usize, here: usize, a: usize) -> i32 {
        self.fares[t][a]
            - 8
            - 2 * distance(here, a)
            - (6 - 2 * distance(previous, a)).max(0)
            - 4 * i32::from(here == a)
    }

    pub(super) fn row(&self, s: usize) -> [f32; I] {
        let mut x = [0.; I];
        if s == STATES - 1 {
            return x;
        }
        let (t, previous, here) = (s / 1024, s / 32 % 32, s % 32);
        let mut gains = [0; 32];
        for j in 0..32 {
            // Relative offsets preserve the same neighborhood at every station.
            let a = (here + j) % 8 + 8 * ((here / 8 + j / 8) % 4);
            gains[j] = self.gain(t, previous, here, a);
            x[j] = gains[j] as f32 / 16.;
            if t < 7 {
                x[32 + j] = (2 * self.fares[t + 1][a] - 15) as f32 / 16.;
            }
        }
        gains.sort_unstable();
        for j in 0..8 {
            x[64 + j] = gains[31 - j] as f32 / 8.;
            if t + j < 8 {
                x[72 + j] = 1.;
                x[80 + j] = self.means[t + j];
                x[88 + j] = self.busy[t + j];
            }
        }
        x
    }
}

/// Row-major public inputs, including a zero row for the absorbing state.
pub fn features(seed: u32) -> Vec<f32> {
    let board = Board::new(seed);
    let mut x = Vec::with_capacity(STATES * I);
    for s in 0..STATES {
        x.extend_from_slice(&board.row(s));
    }
    x
}
