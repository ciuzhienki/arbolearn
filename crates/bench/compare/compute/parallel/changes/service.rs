//! Stateless and cached decisions on a validated full array. No change index is supplied.
use super::score::{Answer, Row};

pub const WIDTH: usize = 257;
pub const ORDERS: usize = 4096;

#[derive(Clone, Copy)]
pub struct Snapshot<'a> {
    width: usize,
    values: &'a [u8],
}

impl<'a> Snapshot<'a> {
    pub fn new(width: usize, values: &'a [u8]) -> Result<Self, &'static str> {
        if !(2..=WIDTH).contains(&width)
            || !values.len().is_multiple_of(width)
            || !(1..=ORDERS).contains(&(values.len() / width))
            || values.iter().fold(0, |x, &v| x | v) > 15
        {
            return Err("invalid snapshot");
        }
        Ok(Self { width, values })
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Method {
    Scan,
    Blocks,
    Rows,
    Changes,
}

#[derive(Default, Debug)]
pub struct Work {
    pub reused: usize,
    pub patched: usize,
    pub restarted: usize,
    pub full: usize,
}

// Each marked byte is at most 15 before adding 127. Carries cannot cross byte boundaries.
fn mask(delta: u64) -> u64 {
    (delta + 0x7f7f_7f7f_7f7f_7f7f) & 0x8080_8080_8080_8080
}

struct Marks {
    words: [(usize, u64); WIDTH.div_ceil(8)],
    length: usize,
}

impl Marks {
    // Stop as soon as evaluating old and new contributions costs a full row in slot visits.
    fn sparse(&mut self, last: &[u8], now: &[u8]) -> bool {
        self.length = 0;
        let (old, a) = last.as_chunks::<8>();
        let (new, b) = now.as_chunks::<8>();
        let mut count = 0;
        for (block, (x, y)) in old.iter().zip(new).enumerate() {
            let changed = u64::from_le_bytes(*x) ^ u64::from_le_bytes(*y);
            if changed != 0 {
                let bits = mask(changed);
                count += bits.count_ones() as usize;
                if 2 * count >= now.len() {
                    return false;
                }
                self.words[self.length] = (8 * block, bits);
                self.length += 1;
            }
        }
        let mut bits = 0;
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            if x != y {
                bits |= 0x80_u64 << (8 * i);
                count += 1;
            }
        }
        if bits != 0 {
            self.words[self.length] = (8 * old.len(), bits);
            self.length += 1;
        }
        2 * count < now.len()
    }

    fn revise<A: Answer, const MATCH: bool>(
        &self,
        row: Row<'_>,
        last: &mut [u8],
        now: &[u8],
        answer: A,
    ) -> Option<A> {
        let mut before = A::default();
        let mut after = A::default();
        for &(offset, mut word) in &self.words[..self.length] {
            while word != 0 {
                let i = offset + word.trailing_zeros() as usize / 8;
                word &= word - 1;
                let (d, p) = (row.targets[i], row.weights[i]);
                before = before.merge(A::item::<MATCH>(last[i], d, p, i));
                after = after.merge(A::item::<MATCH>(now[i], d, p, i));
                last[i] = now[i];
            }
        }
        answer.replace(before, after)
    }
}

pub struct Service<'a, A: Answer, const MATCH: bool> {
    width: usize,
    targets: &'a [u8],
    weights: &'a [u8],
    prior: Vec<(u16, u16)>,
    method: Method,
    old: Vec<u8>,
    saved: Vec<A>,
}

impl<'a, A: Answer, const MATCH: bool> Service<'a, A, MATCH> {
    pub fn new(
        targets: &'a [u8],
        weights: &'a [u8],
        initial: Snapshot<'_>,
        method: Method,
        out: &mut [A],
    ) -> Result<Self, &'static str> {
        let width = initial.width;
        let n = initial.values.len() / width;
        if out.len() != n
            || targets.len() != initial.values.len()
            || targets.iter().any(|&x| x > 15)
            || weights.len() != targets.len()
            || weights.iter().any(|&p| !(1..=8).contains(&p))
        {
            return Err("invalid plan or output");
        }
        let mut prior = Vec::new();
        if A::THREE {
            prior.reserve_exact(n);
            for row in weights.chunks_exact(width) {
                let mut best = 0;
                let mut mass = 0;
                for (i, &p) in row.iter().enumerate() {
                    mass += u16::from(p);
                    if p > row[best] {
                        best = i;
                    }
                }
                prior.push((mass, best as u16));
            }
        }
        let mut state = Self {
            width,
            targets,
            weights,
            prior,
            method,
            old: Vec::new(),
            saved: Vec::new(),
        };
        for (r, values) in initial.values.chunks_exact(width).enumerate() {
            let row = state.row(r);
            out[r] = match method {
                Method::Scan => A::scan::<MATCH>(row, values),
                Method::Blocks => A::blocks::<MATCH>(row, values),
                _ => A::rebuild::<MATCH>(row, values),
            };
        }
        if matches!(method, Method::Rows | Method::Changes) {
            state.old = initial.values.to_vec();
            state.saved = out.to_vec();
        }
        Ok(state)
    }

    pub fn storage(&self) -> usize {
        self.old.len() + size_of_val(&self.saved[..]) + size_of_val(&self.prior[..])
    }

    fn row(&self, r: usize) -> Row<'a> {
        let k = r * self.width;
        Row {
            targets: &self.targets[k..k + self.width],
            weights: &self.weights[k..k + self.width],
            prior: if A::THREE { self.prior[r] } else { (0, 0) },
        }
    }

    pub fn run(&mut self, input: Snapshot<'_>, out: &mut [A]) -> Result<Work, &'static str> {
        if input.width != self.width
            || input.values.len() != self.targets.len()
            || out.len() != self.targets.len() / self.width
        {
            return Err("snapshot or output shape changed");
        }
        let mut work = Work::default();
        let mut touched = Marks {
            words: [(0, 0); WIDTH.div_ceil(8)],
            length: 0,
        };
        for (r, now) in input.values.chunks_exact(self.width).enumerate() {
            let row = self.row(r);
            if self.old.is_empty() {
                out[r] = if self.method == Method::Scan {
                    A::scan::<MATCH>(row, now)
                } else {
                    A::blocks::<MATCH>(row, now)
                };
                work.full += 1;
                continue;
            }
            let last = &mut self.old[r * self.width..(r + 1) * self.width];
            let saved = &mut self.saved[r];
            if self.method == Method::Rows && last == now {
                work.reused += 1;
            } else if self.method == Method::Changes && touched.sparse(last, now) {
                if touched.length == 0 {
                    work.reused += 1;
                } else if let Some(new) = touched.revise::<A, MATCH>(row, last, now, *saved) {
                    *saved = new;
                    work.patched += 1;
                } else {
                    *saved = A::rebuild::<MATCH>(row, now);
                    work.restarted += 1;
                }
            } else {
                last.copy_from_slice(now);
                *saved = A::rebuild::<MATCH>(row, now);
                work.full += 1;
            }
            out[r] = *saved;
        }
        Ok(work)
    }
}
