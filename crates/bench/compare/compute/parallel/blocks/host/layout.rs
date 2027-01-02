//! Wire layout shared with the device. Files contain only little-endian binary64 words.
use crate::{Decision, Result, Row, require};
use std::fs::{File, OpenOptions};
use std::io::{BufWriter, Read, Write};
use std::path::Path;

pub fn load(path: &Path, words: usize) -> Result<Vec<f64>> {
    let mut f = File::open(path)?;
    require(
        f.metadata()?.len() == 8 * words as u64,
        "wrong input length",
    )?;
    let mut values = Vec::with_capacity(words);
    let mut bytes = [0; 32768];
    while values.len() < words {
        let size = bytes.len().min(8 * (words - values.len()));
        f.read_exact(&mut bytes[..size])?;
        values.extend(
            bytes[..size]
                .as_chunks::<8>()
                .0
                .iter()
                .copied()
                .map(f64::from_le_bytes),
        );
    }
    require(f.read(&mut bytes[..1])? == 0, "trailing input")?;
    Ok(values)
}

pub fn save(path: &Path, data: &[f64]) -> Result<()> {
    let f = OpenOptions::new().write(true).create_new(true).open(path)?;
    let mut out = BufWriter::with_capacity(65536, f);
    for x in data {
        out.write_all(&x.to_le_bytes())?;
    }
    out.flush()?;
    Ok(())
}

pub struct Packed {
    pub h: usize,
    pub b: usize,
    pub rows: Vec<f64>,
    pub tail: Vec<f64>,
}

pub struct Model {
    pub rows: Vec<[Row; 2]>,
    pub terminal: Vec<[f64; 2]>,
}

// If base plus delta loses any bits the reconstructed row is not the row the
// sender promised. An ordinary subtraction round trip alone misses this case.
fn exact(base: f64, delta: f64) -> bool {
    let z = base + delta;
    let part = z - base;
    z.is_finite() && (base - (z - part)) + (delta - part) == 0.
}

impl Packed {
    pub fn read(h: usize, b: usize, rows: &Path, tail: &Path) -> Result<Self> {
        require(
            (1..=2048).contains(&h) && (1..=1024).contains(&b),
            "unsupported dimensions",
        )?;
        Ok(Self {
            h,
            b,
            rows: load(rows, h * b * 10)?,
            tail: load(tail, b * 3)?,
        })
    }

    #[inline(always)]
    fn pair(&self, t: usize, i: usize) -> [Row; 2] {
        let v = |k: usize| self.rows[(10 * t + k) * self.b + i];
        let row = |r: f64, q: f64, k: usize| Row {
            p: v(k + 2),
            penalty: self.tail[2 * self.b + i],
            reward: [r, r + v(k)],
            next: [q, q + v(k + 1)],
        };
        [row(v(0), v(1), 4), row(v(0) + v(2), v(1) + v(3), 7)]
    }

    /// One untimed audit of immutable input. Every decode uses these same coefficients.
    pub fn validate(&self) -> Result<()> {
        const LIM: f64 = 16_777_216.;
        const MIN: f64 = 1. / 1_048_576.;
        for i in 0..self.b {
            let c = self.tail[i];
            let delta = self.tail[self.b + i];
            let lambda = self.tail[2 * self.b + i];
            require(
                (1. / LIM..=256.).contains(&lambda) && c.abs() <= LIM && exact(c, delta),
                "invalid terminal or price",
            )?;
            let mut span = delta.abs();
            for t in 0..self.h {
                let [left, right] = self.pair(t, i);
                let v = |k: usize| self.rows[(10 * t + k) * self.b + i];
                let [a, b] = left.reward;
                let [d, e] = right.reward;
                let valid = exact(a, v(2))
                    && exact(left.next[0], v(3))
                    && exact(a, v(4))
                    && exact(left.next[0], v(5))
                    && exact(d, v(7))
                    && exact(right.next[0], v(8))
                    && [left, right].iter().all(|row| {
                        (MIN..=1. - MIN).contains(&row.p)
                            && row.reward.iter().all(|r| r.abs() <= LIM)
                            && row.next.iter().all(|p| (0.0..=1.0).contains(p))
                    });
                if !valid {
                    return Err(format!("invalid coefficients at chain {i}, time {t}").into());
                }
                span += a.max(b).max(d).max(e) - a.min(b).min(d).min(e);
            }
            require(span <= LIM, "cumulative span too large")?;
        }
        Ok(())
    }

    pub fn allocate(&self) -> Model {
        let blank = Row {
            p: 0.,
            penalty: 0.,
            reward: [0.; 2],
            next: [0.; 2],
        };
        Model {
            rows: vec![[blank; 2]; self.h * self.b],
            terminal: vec![[0.; 2]; self.b],
        }
    }

    pub fn unpack(&self, model: &mut Model) {
        for (i, dst) in model.terminal.iter_mut().enumerate() {
            *dst = [self.tail[i], self.tail[i] + self.tail[self.b + i]];
        }
        // Eight neighboring chains use the same cache line of each incoming field.
        for first in (0..self.b).step_by(8) {
            for t in 0..self.h {
                for i in first..self.b.min(first + 8) {
                    model.rows[i * self.h + t] = self.pair(t, i);
                }
            }
        }
    }

    pub fn encode(&self, table: &[[Decision; 2]], dst: &mut [f64]) {
        for first in (0..self.b).step_by(8) {
            for t in 0..self.h {
                for i in first..self.b.min(first + 8) {
                    let [a, b] = table[i * self.h + t];
                    let fields = [a.value, b.value, a.gap, b.gap, a.probability, b.probability];
                    for (k, x) in fields.into_iter().enumerate() {
                        dst[(6 * t + k) * self.b + i] = x;
                    }
                }
            }
        }
    }

    pub fn decode_table(&self, table: &[f64], i: usize, out: &mut [[Decision; 2]]) -> usize {
        let mut bad = 0;
        for (t, pair) in out.iter_mut().enumerate() {
            let field = |k: usize| table[(6 * t + k) * self.b + i];
            for (s, d) in pair.iter_mut().enumerate() {
                let value = field(s);
                let gap = field(2 + s);
                let probability = field(4 + s);
                bad += usize::from(!value.is_finite())
                    + usize::from(!gap.is_finite())
                    + usize::from(!(0.0..=1.).contains(&probability));
                *d = Decision {
                    value,
                    gap,
                    probability,
                    greedy: u8::from(gap > 0.),
                };
            }
        }
        bad
    }
}
