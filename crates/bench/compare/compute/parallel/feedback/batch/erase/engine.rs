//! Conditional gradient from first-discovery order only, for the numerical study.
mod grid;
mod term;
use grid::{Grid, Row, gates};
use term::Moments;

const LIMIT: usize = 8;

#[derive(Clone, Copy, Default)]
struct Event {
    hidden: f64, // numerator of a hidden answer at this slot
    inverse: f64,
    stop: f64,
    take: f64,
    reject: f64,
}

#[derive(Clone, Copy, Default)]
struct Gap {
    base: f64,
    seen: f64,
    advance: f64,
    events: [Event; 2],
    transition: [[f64; 2]; LIMIT],
}

#[derive(Clone, Copy)]
pub struct Order<'a> {
    pub k: usize,
    pub total: u128,
    pub lo: u64,
    pub hi: u64,
    pub counts: &'a [u64],
    pub student: &'a [u64],
    pub teacher: &'a [u64],
}

pub fn contrast(m: u64, x: u64, n: u64, y: u64) -> f64 {
    let a = u128::from(m) * u128::from(y);
    let b = u128::from(n) * u128::from(x);
    let value = a.abs_diff(b) as f64 / (a as f64 + b as f64);
    if a < b { -value } else { value }
}

impl Order<'_> {
    fn gaps(self) -> Option<Vec<Gap>> {
        let scores = [self.student, self.teacher];
        let d = self.counts.len();
        if !(2..=LIMIT).contains(&self.k)
            || !(1..=1024).contains(&d)
            || scores.iter().any(|v| v.len() != d)
            || self.lo == 0
            || self.hi < self.lo
            || (self.hi == self.lo && d > self.k)
        {
            return None;
        }
        let upper = self.total.checked_mul(self.hi.into())?;
        let range = self.hi - self.lo;
        let mut sum = 0;
        let mut hidden = [0; 2];
        let mut gaps = vec![Gap::default(); d + 1];
        for pos in 1..=d {
            let n = u128::from(self.counts[pos - 1]);
            sum += n;
            if n == 0 || sum > self.total {
                return None;
            }
            let base = upper - sum * u128::from(range);
            let gap = &mut gaps[pos];
            gap.base = base as f64;
            gap.seen = sum as f64 / self.total as f64;
            gap.advance = (self.total * u128::from(range)) as f64 / gap.base;
            for j in 0..2 {
                let event = &mut gap.events[j];
                let value = scores[j][pos - 1];
                if !(self.lo..=self.hi).contains(&value) {
                    return None;
                }
                let a = n * u128::from(value - self.lo);
                hidden[j] += a;
                let denom = (base + hidden[j]) as f64;
                event.hidden = a as f64;
                event.inverse = 1. / denom;
                event.stop = gap.base / denom;
                if pos < d && range > 0 {
                    let next = scores[j][pos];
                    if !(self.lo..=self.hi).contains(&next) {
                        return None;
                    }
                    event.take = event.stop * ((next - self.lo) as f64 / range as f64);
                    event.reject = event.stop * ((self.hi - next) as f64 / range as f64);
                }
            }
        }
        Some(gaps)
    }

    pub fn gradient(self) -> Option<(Vec<f64>, f64)> {
        let d = self.counts.len();
        let k = self.k;
        let mut gaps = self.gaps()?;
        let width = d + 1;
        let max = k.min(d);
        let masses = gates(&mut gaps, k, max);
        if !masses.iter().all(|p| p.is_finite() && *p >= 0.) {
            return None;
        }
        let mut matrix = vec![0.; width * width];
        let mut grid = Grid {
            gaps: &gaps,
            width,
            k,
            rows: &mut vec![Row::new(width); k + 1],
            hidden: &mut vec![0.; width * width],
            suffix: &mut vec![0.; width],
            matrix: &mut matrix,
        };
        for r in 1..=max {
            if self.lo == self.hi && r < d {
                continue;
            }
            if masses[r - 1] <= 0. {
                return None;
            }
            for role in 0..2 {
                grid.pass(r, masses[r - 1], role);
            }
            Moments::new(&self.counts[..r], k).fill(grid.matrix, width, r);
        }
        let mut answer = vec![0.; d];
        let scale = 1. / (k * (k - 1)) as f64;
        let mut closure = 0.;
        for j in 0..d {
            let column = (j + 1) * width;
            let mut weight = matrix[column + j + 1];
            let mut value = 0.;
            for i in 0..j {
                let v = matrix[column + i + 1] + matrix[(i + 1) * width + j + 1];
                weight += v;
                let gain = v
                    * scale
                    * contrast(
                        self.student[i],
                        self.teacher[i],
                        self.student[j],
                        self.teacher[j],
                    );
                answer[i] += gain;
                value -= gain;
            }
            answer[j] = value;
            closure += weight;
        }
        let error = (scale * closure - 1.).abs();
        (error <= 1e-10 && answer.iter().all(|v| v.is_finite())).then_some((answer, error))
    }
}
