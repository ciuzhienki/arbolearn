//! Exercise the same layout and lane grouping on a CPU without a CUDA runtime.
use crate::image::{Buffers, Image, Number, Shape};

fn plane<F: Number>(len: usize, mut value: impl FnMut(usize) -> F) -> F {
    let mut partial = [F::narrow(0.); 32];
    for i in 0..len {
        partial[i % 32] = partial[i % 32] + value(i);
    }
    for width in [1, 2, 4, 8, 16] {
        for j in (0..32).step_by(2 * width) {
            partial[j] = partial[j] + partial[j + width];
        }
    }
    partial[0]
}

fn argmax<F: Number>(row: &[F]) -> usize {
    let mut best = 0;
    for lane in 0..row.len().min(32) {
        let mut local = lane;
        for i in (lane + 32..row.len()).step_by(32) {
            if row[i] > row[local] {
                local = i;
            }
        }
        if row[local] > row[best] || (row[local] == row[best] && local < best) {
            best = local;
        }
    }
    best
}

fn conditional<F: Number>(image: &Image<F>, d: &Shape, values: &[F], i: usize) -> F {
    let base = 3 * d.s + 2 * d.a;
    let first = image.index[d.s + 1 + i] as usize;
    let end = image.index[d.s + 2 + i] as usize;
    let data = &image.data;
    let mut sum = F::narrow(0.);
    let mut tail = sum;
    let mut initial = sum;
    let mut constant = true;
    for k in first..end {
        let child = image.index[d.s + d.a + 2 + k] as usize;
        let x = data[base + d.e + k] + data[base + 2 * d.e + k] * values[child];
        if first == k {
            initial = x;
        } else {
            constant &= initial == x;
        }
        let term = x * data[base + k];
        let y = sum + term;
        tail = tail
            + if term.into().abs() > sum.into().abs() {
                (term - y) + sum
            } else {
                (sum - y) + term
            };
        sum = y;
    }
    if constant { initial } else { sum + tail }
}

fn state<F: Number>(image: &Image<F>, d: &Shape, work: &mut Buffers<F>, role: usize, row: usize) {
    let i = role * d.s + row;
    let first = image.index[row] as usize;
    let end = image.index[row + 1] as usize;
    let v = image.data[row];
    if first == end {
        work.out[i] = v;
        work.picks[i] = u32::MAX;
        work.picks[3 * d.s + i] = u32::MAX;
        return;
    }
    let (values, rest) = work.out.split_at_mut(3 * d.s);
    let (scores, policies) = rest.split_at_mut(3 * d.a);
    let slots = role * d.a + first..role * d.a + end;
    let q = &mut scores[slots.clone()];
    let pi = &mut policies[slots];
    for (k, x) in q.iter_mut().enumerate() {
        *x = conditional(image, d, &values[role * d.s..], first + k);
    }
    let chosen = argmax(q);
    let tied = q.iter().all(|x| *x == q[chosen]);
    let mut bad = q.iter().any(|&x| !x.into().is_finite());
    let one = F::narrow(1.);
    if role == 1 {
        pi.fill(F::narrow(0.));
        pi[chosen] = one;
    } else if role == 0 || tied {
        pi.copy_from_slice(&image.data[3 * d.s + first..3 * d.s + end]);
    } else {
        let t = image.data[2 * d.s + row];
        let half = F::narrow(0.5);
        for (k, p) in pi.iter_mut().enumerate() {
            let delta = q[chosen] - q[k];
            let gap = if delta.into().is_finite() {
                delta / t
            } else {
                (half * q[chosen] - half * q[k]) / (half * t)
            };
            bad |= !gap.into().is_finite();
            *p = image.data[3 * d.s + d.a + first + k] - gap;
        }
        let peak = pi[argmax(pi)];
        for p in pi.iter_mut() {
            *p = (*p - peak).exponential();
        }
        let sum = plane(pi.len(), |k| pi[k]);
        for p in pi.iter_mut() {
            *p = *p / sum;
        }
    }
    let x = if tied {
        q[0]
    } else {
        plane(q.len(), |k| pi[k] * q[k])
    };
    let m = image.data[d.s + row];
    values[i] = if v == x { v } else { m * v + (one - m) * x };
    work.picks[i] = if bad { u32::MAX - 1 } else { chosen as u32 };
    work.picks[3 * d.s + i] = argmax(pi) as u32;
}

pub fn solve<F: Number>(image: &Image<F>, d: &Shape, work: &mut Buffers<F>, joint: bool) {
    d.visits(joint, |start, width, base, passes| {
        for role in base..base + passes {
            for row in start..start + width {
                state(image, d, work, role, row);
            }
        }
    });
}
