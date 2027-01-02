//! Earlier recursion on just the final list. Project on the same eight orders as the full two-stage control.

use crate::{
    control::Paid,
    input::{HIGH, LOW},
    sampler::Plan,
};

fn estimate<'a>(
    p: &Paid,
    m: &[u64],
    q: &[f64],
    path: impl Iterator<Item = &'a usize>,
    seen: &mut [u8],
    epoch: u8,
) -> f64 {
    let total = p.total as f64;
    let s = LOW as f64 / HIGH as f64;
    let v = (HIGH - LOW) as f64 / HIGH as f64;
    let paid = p.counts.iter().sum::<u64>();
    let end = ((p.total - paid) as f64 + s * paid as f64) / total;
    let (mut count, mut missing) = (0, m.len());
    let (mut g, mut cap, mut a, mut r, mut t, mut n) = (1., 1., 0., 0., 0., 0.);
    let (mut carry, mut norm, mut output, mut adjacent) = (0., 0., 0., 0.);
    let (mut one, mut two, mut pilots) = (0., 0., 0.);
    let mut last = None::<usize>;
    for &i in path {
        if seen[i] == epoch {
            continue;
        }
        seen[i] = epoch;
        missing -= 1;
        let b = count as f64 / total;
        let x = m[i] as f64 / HIGH as f64;
        let c = q[i];
        let cross = b * x * c - x * r - a * c + t;
        let w = carry / cap;
        output += w * (n + g * cross);
        if let Some(k) = last {
            let diff = (i128::from(m[k]) - i128::from(m[i])) as f64 / (HIGH - LOW) as f64;
            output += adjacent * g * 0.5 * diff * (q[k] - c);
        }
        last = Some(i);
        adjacent = w * g;
        carry = adjacent * ((HIGH - m[i]) as f64 / (HIGH - LOW) as f64);
        count += p.counts[i];
        let mass = p.counts[i] as f64 / total;
        a += mass * x;
        r += mass * c;
        t += mass * x * c;
        n += mass * cross;
        g = ((p.total - count) as f64 + s * count as f64) / total;
        cap = a + (p.total - count) as f64 / total;
        let rho = end / g;
        let repeat = v * (count as f64 / total);
        pilots += two;
        two = rho * (one + repeat * rho);
        one += rho;
        let start = rho * (pilots + repeat * two);
        let stop = if missing == 0 { repeat } else { 1. };
        norm += start * stop;
        carry = (carry + start) * stop;
        if missing == 0 {
            break;
        }
    }
    (output + carry * n / cap) / norm
}

pub fn evaluate(plan: &Plan, p: &Paid, m: &[u64], q: &[f64]) -> f64 {
    let mut seen = vec![0; m.len()];
    let mut total = 0.;
    for k in 0..4 {
        let (a, b) = plan.lists().split_at(k);
        let path = b.iter().chain(a).flatten();
        total += estimate(p, m, q, path.clone(), &mut seen, 2 * k as u8 + 1);
        total += estimate(p, m, q, path.rev(), &mut seen, 2 * k as u8 + 2);
    }
    total / 8.
}
