//! Rolling path weights for one ordering of the two marked lists.
use super::{Gap, LIMIT};

#[derive(Clone)]
pub(super) struct Row {
    mass: f64,
    reach: f64,
    totals: Vec<f64>,
    waiting: Vec<f64>,
}

impl Row {
    pub fn new(n: usize) -> Self {
        Self {
            mass: 0.,
            reach: 0.,
            totals: vec![0.; n],
            waiting: vec![0.; n],
        }
    }

    fn reset(&mut self) {
        self.mass = 0.;
        self.reach = 0.;
        self.totals.fill(0.);
        self.waiting.fill(0.);
    }
}

pub(super) struct Grid<'a> {
    pub gaps: &'a [Gap],
    pub width: usize,
    pub k: usize,
    pub rows: &'a mut [Row],
    pub hidden: &'a mut [f64],
    pub suffix: &'a mut [f64],
    pub matrix: &'a mut [f64],
}

impl Grid<'_> {
    pub fn pass(&mut self, start: usize, mass: f64, role: usize) {
        let width = self.width;
        for row in self.rows.iter_mut() {
            row.reset();
        }
        self.rows[0].mass = mass;
        self.rows[0].reach = mass;
        let (terminal, direct) = self.matrix.split_at_mut(width);
        for pos in start..width {
            let gap = &self.gaps[pos];
            let first = gap.events[role];
            let second = gap.events[1 - role];
            let accum = &mut self.hidden[pos * width..][..width];
            accum[..=pos].fill(0.);
            let birth = if pos + 1 < width { pos * width } else { 0 };
            let born = &mut direct[birth..][..width];
            for n in 0..self.k {
                let rem = self.k - 1 - n;
                let [end, next] = gap.transition[rem];
                // The sentinel row after the final list is never consumed.
                let (prefix, tail) = self.rows.split_at_mut(n + 1);
                let state = &mut prefix[n];
                let dst = &mut tail[0];
                let scale = state.reach * first.inverse;
                let stop = state.reach * first.stop;
                let continuation = next * second.reject;
                let arrival = next * second.take;
                let response = end * second.stop;
                let len = pos + 1;
                let total = &mut state.totals[..len];
                let waiting = &mut state.waiting[..len];
                let carry = &mut dst.totals[..len];
                let joint = &mut dst.waiting[..len];
                for i in 0..len {
                    let v = waiting[i];
                    accum[i] += v * second.inverse;
                    terminal[i] += v * response;
                    born[i] += v * arrival;
                    let all = total[i] + scale * self.gaps[i].events[role].hidden;
                    let ready = end * all;
                    carry[i] += ready;
                    joint[i] += ready;
                    total[i] = next * all;
                    waiting[i] = continuation * v;
                }
                carry[0] += end * stop;
                joint[0] += end * stop;
                if pos + 1 < width {
                    state.totals[pos + 1] = next * state.reach * first.take;
                }
                dst.mass += end * state.mass;
                dst.reach += end * state.mass;
                state.mass *= next;
                state.reach *= next * first.reject;
            }
        }
        self.suffix.fill(0.);
        for pos in (1..width).rev() {
            if pos >= start {
                let a = &self.hidden[pos * width..][..width];
                for i in 0..=pos {
                    self.suffix[i] += a[i];
                }
            }
            let hidden = self.gaps[pos].events[1 - role].hidden;
            let row = &mut self.matrix[pos * width..][..width];
            for (v, &s) in row.iter_mut().zip(self.suffix.iter()) {
                *v += hidden * s;
            }
        }
    }
}

pub(super) fn gates(gaps: &mut [Gap], k: usize, max: usize) -> [f64; LIMIT] {
    let mut prefixes = [0.; LIMIT];
    let mut h = [0.; LIMIT];
    h[0] = 1.;
    for r in 1..=max {
        let gap = &gaps[r];
        for n in 1..=k - r {
            h[n] += gap.seen * h[n - 1];
        }
        prefixes[r - 1] = h[k - r];
    }
    // The stop weights are rescaled by the final one. Common powers cancel.
    let last = gaps.len() - 1;
    let base = gaps[last].base;
    let mut earlier = 1.;
    let mut suffix = [1.; LIMIT];
    gaps[last].transition.fill([1., 0.]);
    if last == max {
        prefixes[max - 1] *= suffix[k - 1];
    }
    for pos in (1..last).rev() {
        let gap = &mut gaps[pos];
        let ratio = base / gap.base;
        gap.transition[0] = [0., 1.];
        for j in 1..k {
            let next = suffix[j];
            let end = ratio * suffix[j - 1];
            suffix[j] = end + next;
            gap.transition[j] = [end / suffix[j], next / suffix[j]];
        }
        if pos <= max {
            if pos < max {
                earlier *= gap.advance;
            }
            prefixes[pos - 1] *= earlier * suffix[k - 1];
        }
    }
    let norm = prefixes.iter().sum::<f64>();
    for mass in &mut prefixes[..max] {
        *mass /= norm;
    }
    prefixes
}
