//! Shared offsets for the host emulator, CUDA kernel, and readback.
use crate::packed::{Output, Rule};
use std::{
    fmt::Debug,
    ops::{Add, Div, Mul, Sub},
};

pub const RULES: [Rule; 3] = [Rule::Prior, Rule::Max, Rule::Forward];
pub type Report = [Output; 3];
pub trait Number:
    Copy
    + Debug
    + Into<f64>
    + PartialOrd
    + Add<Output = Self>
    + Sub<Output = Self>
    + Mul<Output = Self>
    + Div<Output = Self>
{
    const EPS: f64;
    fn narrow(x: f64) -> Self;
    fn exponential(self) -> Self;
}
impl Number for f64 {
    const EPS: f64 = f64::EPSILON;
    fn narrow(x: f64) -> Self {
        x
    }
    fn exponential(self) -> Self {
        self.exp()
    }
}
impl Number for f32 {
    const EPS: f64 = f32::EPSILON as f64;
    fn narrow(x: f64) -> Self {
        x as f32
    }
    fn exponential(self) -> Self {
        self.exp()
    }
}

pub struct Shape {
    pub levels: Vec<usize>,
    pub s: usize,
    pub a: usize,
    pub e: usize,
}

impl Shape {
    pub fn check(&self) -> Result<(), String> {
        let (s, a, e) = (self.s as u64, self.a as u64, self.e as u64);
        let limit = u32::MAX as u64;
        if s > limit
            || a > limit
            || e > limit
            || 96 * s + 127 > limit
            || [
                4 * (s + a + 2 + e),
                8 * (3 * s + 2 * a + 3 * e),
                8 * (3 * s + 6 * a),
                24 * s,
            ]
            .into_iter()
            .any(|n| n > limit)
        {
            return Err("matrix length or padded thread count exceeds limit".into());
        }
        Ok(())
    }

    // The rule index selects independent planes in both work arrays.
    pub fn visits(&self, joint: bool, mut pass: impl FnMut(usize, usize, usize, usize)) {
        let count = if joint { 3 } else { 1 };
        for role in (0..3).step_by(count) {
            for pair in self.levels.windows(2).rev() {
                pass(pair[0], pair[1] - pair[0], role, count);
            }
        }
    }
}

pub struct Image<F> {
    pub index: Vec<u32>,
    pub data: Vec<F>,
}

pub struct Buffers<F> {
    pub out: Vec<F>,
    pub picks: Vec<u32>,
}

impl<F: Number> Buffers<F> {
    pub fn new(d: &Shape) -> Self {
        Self {
            out: vec![F::narrow(f64::NAN); 3 * d.s + 6 * d.a],
            picks: vec![u32::MAX - 1; 6 * d.s],
        }
    }

    pub fn unpack(&self, d: &Shape, dest: &mut Report) -> Result<(), String> {
        let signed = |x| match x {
            u32::MAX => Ok(-1),
            v if v == u32::MAX - 1 => Err("invalid arithmetic or missing state".to_owned()),
            v => Ok(v as isize),
        };
        for (role, report) in dest.iter_mut().enumerate() {
            for i in 0..d.s {
                let slot = role * d.s + i;
                report.values[i] = self.out[slot].into();
                report.best[i] = signed(self.picks[slot])?;
                report.mode[i] = signed(self.picks[3 * d.s + slot])?;
            }
            for j in 0..d.a {
                let slot = 3 * d.s + role * d.a + j;
                report.q[j] = self.out[slot].into();
                report.policy[j] = self.out[slot + 3 * d.a].into();
            }
        }
        Ok(())
    }
}
