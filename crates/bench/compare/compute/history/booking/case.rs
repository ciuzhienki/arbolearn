//! The simulator and exact scorer receive a law. The estimators receive observations.
use crate::source::draw;
use std::array;

pub const CELLS: usize = 56;
pub const STARTS: usize = 64;
pub const STOPS: [usize; 2] = [4, 32];
pub type Frame = [f64; CELLS];

#[derive(Clone, Copy, Debug)]
pub struct Law(pub i32, pub i32);

impl Law {
    pub fn name(tag: &str) -> Self {
        match tag {
            "external" => Self(0, 0),
            "feedback" => Self(12, 0),
            "weak" => Self(12, 4),
            "strong" => Self(12, 14),
            _ => panic!("unknown law"),
        }
    }

    pub fn numerator(self, k: usize) -> i32 {
        let (t, z, j) = position(k);
        let num = 32
            + 4 * ((t % 3) as i32 - 1)
            + self.0 * (if z >= 3 { 1 } else { -1 })
            + self.1 * (2 * j as i32 - 1);
        assert!((1..64).contains(&num));
        num
    }

    pub fn generate(self, stream: u64, pass: usize) -> Frame {
        array::from_fn(|i| {
            let k = 2 * (pass * CELLS + i);
            let band = f64::from(draw(stream, k) * 64. < self.numerator(i) as f64);
            let u =
                ((draw(stream, k + 1) * (1_u64 << 51) as f64).floor() + 0.5) / (1_u64 << 51) as f64;
            (band + u) / 2.
        })
    }
}

pub fn position(k: usize) -> (usize, usize, usize) {
    (k / 8, k % 8 / 2 + 1, k % 2)
}

pub fn index(t: usize, z: usize, j: usize) -> usize {
    assert!(t < 7 && (1..=4).contains(&z) && j < 2);
    8 * t + 2 * (z - 1) + j
}

pub fn high(x: f64) -> usize {
    assert!((0.0..1.).contains(&x), "missing bid");
    usize::from(x >= 0.5)
}

#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    pub data: Vec<f64>,
}

impl Plan {
    pub fn empty(size: usize) -> Self {
        Self {
            data: vec![f64::NAN; size],
        }
    }

    pub fn location(&self, t: usize, z: usize, j: usize, a: usize) -> usize {
        let k = index(t, z, j);
        assert!(a <= 1 && z + a <= 4);
        match self.data.len() {
            28 => k / 2,
            56 => k,
            98 => 14 * t + 4 * (z - 1) + if z == 4 { j } else { 2 * j + a },
            _ => panic!("invalid plan length"),
        }
    }

    pub fn put(&mut self, t: usize, z: usize, j: usize, a: usize, value: f64) {
        let k = self.location(t, z, j, a);
        assert!(value.is_finite() && self.data[k].is_nan());
        self.data[k] = value;
    }

    pub fn get(&self, t: usize, z: usize, j: usize, a: usize) -> f64 {
        if t == 7 || z == 0 {
            return 0.;
        }
        let v = self.data[self.location(t, z, j, a)];
        assert!(v.is_finite());
        v
    }

    pub fn cuts(&self, t: usize, b: usize, j: usize) -> f64 {
        (4. * (self.get(t, b, j, 0) - self.get(t, b - 1, j, 1)))
            .clamp(j as f64 / 2., (j + 1) as f64 / 2.)
    }

    pub fn value(&self, t: usize, b: usize, x: f64) -> f64 {
        let j = high(x);
        self.get(t, b, j, 0).max(x / 4. + self.get(t, b - 1, j, 1))
    }

    pub fn average(&self, t: usize, b: usize, j: usize) -> f64 {
        let lo = j as f64 / 2.;
        let hi = lo + 0.5;
        let cut = self.cuts(t, b, j);
        2. * ((cut - lo) * self.get(t, b, j, 0)
            + (hi - cut) * (self.get(t, b - 1, j, 1) + (hi + cut) / 8.))
    }

    pub fn queries(&self) -> [bool; STARTS] {
        array::from_fn(|k| {
            let (t, b, j) = position(k);
            self.cuts(t, b, j) < j as f64 * 0.5 + 0.25
        })
    }
}

// Exact integration over the continuous bids under the evaluation law.
pub fn grade(law: Law, policy: &Plan, oracle: &Plan) -> (f64, f64) {
    let mut next = [0.; 8];
    let mut changes = 0.;
    for t in (0..8).rev() {
        let side = |b, j| {
            if t == 7 || b == 0 {
                0.
            } else {
                let k = index(t, b, j);
                let p = law.numerator(k) as f64 / 64.;
                next[2 * (b - 1)] * (1. - p) + next[2 * (b - 1) + 1] * p
            }
        };
        next = array::from_fn(|k| {
            let (_, b, j) = position(k);
            let hi = (j + 1) as f64 / 2.;
            let cut = policy.cuts(t, b, j);
            changes += 2. * (cut - oracle.cuts(t, b, j)).abs();
            let accept = 2. * (hi - cut);
            (1. - accept) * side(b, j) + accept * (side(b - 1, j) + (hi + cut) / 8.)
        });
    }
    (next.into_iter().sum::<f64>() / 8., changes / 64.)
}
