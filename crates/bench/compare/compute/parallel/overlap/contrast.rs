//! Score differences in fixed public units. No floating point comparisons.
use crate::model::{cumulative, Design, Record, D, I, Q, R, UNIT};

pub const TICKS: I = 1 << 24;
pub const METHODS: usize = 40;
pub const NAMES: [&str; 10] = [
    "Direct", "Pair", "All", "T", "U", "Overlap", "Row", "Zero", "Forecast", "Mid",
];

// Every subset of two A records once. The last two entries go to B.
const SUBSETS: [[usize; 4]; 6] = [
    [0, 1, 2, 3],
    [0, 2, 1, 3],
    [0, 3, 1, 2],
    [1, 2, 0, 3],
    [1, 3, 0, 2],
    [2, 3, 0, 1],
];

pub fn tick(n: I, d: I) -> i32 {
    assert!(d > 0);
    // The common factor between the value and reporting scales is 2^19.
    let num = n * (TICKS / (1 << 19));
    let den = d * (UNIT / (1 << 19));
    let ceiling = -((-num).div_euclid(den));
    assert!((ceiling - 1) * den < num && num <= ceiling * den);
    i32::try_from(ceiling).expect("score out of range")
}

fn margin(y: [I; 4], [a, b, c, d]: [usize; 4]) -> I {
    y[a] + y[b] - y[c] - y[d]
}

fn pair(d: [I; 4], y: [I; 4]) -> i32 {
    let single = |i: usize, j: usize| {
        let keep = (R + d[i]) * (R - d[j]);
        let swap = (R - d[i]) * (R + d[j]);
        ((keep - swap) * (y[i] - y[j]), keep + swap)
    };
    let (a, b) = single(0, 2);
    let (c, e) = single(1, 3);
    tick(a * e + c * b, 2 * b * e)
}

fn full(d: [I; 4], y: [I; 4]) -> i32 {
    let mut n = 0;
    let mut s = 0;
    for order @ [a, b, c, e] in SUBSETS {
        let likelihood = (R + d[a]) * (R + d[b]) * (R - d[c]) * (R - d[e]);
        n += likelihood * margin(y, order);
        s += likelihood;
    }
    tick(n, 2 * s)
}

pub fn split_mass(a: I, b: I, half: I) -> [I; 2] {
    [b.min(half) - a.min(half), b.max(half) - a.max(half)]
}

/// Intersection with a stratum in rank space. A boundary can split one bin.
pub fn slots(bin: I, tilt: I) -> [I; 4] {
    let split = |l: I| {
        let a = cumulative(bin, l, false);
        let b = cumulative(bin + 1, l, false);
        split_mass(a, b, D / 2)
    };
    let [a, b] = split(tilt);
    let [c, d] = split(-tilt);
    [a, b, c, d]
}

fn strata(rows: [Record; 4], tilt: I) -> i32 {
    let w = rows.map(|x| slots(x.bin, tilt));
    let y = rows.map(|x| x.y);
    let mut n = 0;
    let mut s = 0;
    for order @ [a, b, c, d] in SUBSETS {
        for (u, v) in [(a, b), (b, a)] {
            for (k, l) in [(c, d), (d, c)] {
                let likelihood = w[u][0] * w[v][1] * w[k][2] * w[l][3];
                n += likelihood * margin(y, order);
                s += likelihood;
            }
        }
    }
    tick(n, 2 * s)
}

fn ordinary(rows: [Record; 4], tilt: I, forecast: I, out: &mut [i32]) {
    let d = rows.map(|x| tilt * (2 * x.bin + 1 - Q));
    let y = rows.map(|x| x.y);
    let mut sum_d = 0;
    let mut sum_y = 0;
    let mut prod = 0;
    let mut squares = 0;
    let mut shared = 0;
    for (d, y) in d.into_iter().zip(y) {
        sum_d += d;
        sum_y += y;
        prod += d * y;
        squares += d * d;
        shared += (R * R - d * d) * y;
    }
    let cov = 4 * prod - sum_d * sum_y;
    let mass = 4 * R * R - squares;
    out[1] = pair(d, y);
    out[2] = full(d, y);
    out[3] = tick(3 * R * cov, 2 * (9 * R * R + tilt * tilt * (Q * Q - 1)));
    out[4] = tick(2 * R * cov, 12 * R * R + squares);
    out[5] = tick(prod * mass - sum_d * shared, 2 * R * mass);
    out[6] = tick(2 * R * cov, 16 * R * R - sum_d * sum_d);
    for (center, result) in [0, forecast, forecast - UNIT / 2]
        .into_iter()
        .zip(&mut out[7..])
    {
        *result = tick(prod - sum_d * center, 2 * R);
    }
    if out.len() == NAMES.len() + 2 {
        // Hold out one A and one B. Estimate their center from the other pair.
        let hold = |i: usize| {
            let prior = y[1 - i] + y[3 - i];
            (2 * y[i] - prior) * d[i] + (2 * y[2 + i] - prior) * d[2 + i]
        };
        out[10] = tick(hold(1), 2 * R);
        out[11] = tick(hold(0) + hold(1), 4 * R);
    }
}

pub fn width(plan: Design) -> usize {
    use Design::*;
    match plan {
        Independent => NAMES.len() + 2,
        Global => NAMES.len(),
        Strata | Both => 5,
        _ => 1,
    }
}

pub fn estimate(plan: Design, rows: [Record; 4], tilt: I, forecast: I, out: &mut [i32]) {
    assert_eq!(out.len(), width(plan));
    let diff = margin(rows.map(|x| x.y), SUBSETS[0]);
    out[0] = if plan.uses_residual() {
        tick(tilt * diff, 16)
    } else {
        tick(diff, 2)
    };
    use Design::*;
    match plan {
        Independent | Global => ordinary(rows, tilt, forecast, out),
        Strata | Both => {
            out[1] = strata(rows, tilt);
            let mut sum = 0;
            let mut prod = 0;
            for record in rows {
                let d = tilt * (2 * record.bin + 1 - Q);
                sum += d;
                prod += d * record.y;
            }
            for (c, result) in [0, forecast, forecast - UNIT / 2]
                .into_iter()
                .zip(&mut out[2..])
            {
                *result = tick(prod - c * sum, 2 * R);
            }
        }
        _ => {}
    }
}
