//! Structural estimates from independent date blocks. No selector sees the transition law.
use crate::case::{Frame, Law, Plan, high, index};
use std::array;

pub const COMPLETE: &str = "DFEWXBTL";
pub const GAP: &str = "EJXL";

pub fn supported(z: usize, gap: bool) -> bool {
    !(gap && z == 2)
}

pub fn observed(gap: bool) -> usize {
    if gap { 42 } else { 56 }
}

pub fn incoming(z: usize, pass: usize) -> usize {
    if z == 4 { 0 } else { pass % 2 }
}

pub fn empirical(code: u8, gap: bool, rows: &[Frame]) -> Plan {
    assert!(!rows.is_empty() && rows.len() % 2 == 0);
    assert!(match code {
        b'E' => true,
        b'J' => gap,
        b'W' | b'D' | b'F' => !gap,
        _ => false,
    });
    let size = match code {
        b'D' => 98,
        b'F' => 56,
        _ => 28,
    };
    let mut policy = Plan::empty(size);
    for t in (0..7).rev() {
        let mut sums = [0.; 14];
        let mut weights = [0; 14];
        let offset = t * (size / 7);
        for (pass, frame) in rows.iter().enumerate() {
            for z in 1..=4 {
                if supported(z, gap) {
                    for j in 0..2 {
                        let bid = frame[index(t, z, j)];
                        if code == b'E' {
                            for b in 1..=4 {
                                sums[b - 1] += policy.value(t + 1, b, bid);
                                weights[b - 1] += 1;
                            }
                        } else {
                            let a = if code == b'D' { incoming(z, pass) } else { 0 };
                            let i = policy.location(t, z, j, a) - offset;
                            sums[i] += policy.value(t + 1, z, bid);
                            weights[i] += 1;
                        }
                    }
                }
            }
        }
        for k in 0..size / 7 {
            if code == b'J' && k == 1 {
                continue;
            }
            assert!(weights[k] > 0, "unobserved continuation");
            policy.data[offset + k] = sums[k] / f64::from(weights[k]);
        }
        if code == b'J' {
            policy.put(
                t,
                2,
                0,
                0,
                (policy.get(t, 1, 0, 0) + policy.get(t, 3, 0, 0)) * 0.5,
            );
        }
    }
    policy
}

pub type Counts = [[i64; 2]; 4];

pub fn histogram(t: usize, rows: &[Frame], gap: bool) -> Counts {
    array::from_fn(|k| {
        if supported(k + 1, gap) {
            array::from_fn(|j| {
                rows.iter()
                    .map(|v| high(v[index(t, k + 1, j)]) as i64)
                    .sum()
            })
        } else {
            [0; 2]
        }
    })
}

// On a balanced design the centered columns are orthogonal. Integer contrasts make clipping at exactly zero or one independent of summation order.
pub fn project(code: u8, counts: &Counts, n: i64, gap: bool) -> ([[f64; 2]; 4], usize) {
    let (m, sum) = if gap { (3, 8) } else { (4, 10) };
    let x = |z: usize| m * z as i64 - sum;
    let mut total = 0;
    let mut band = 0;
    let mut stock = 0;
    let mut xx = 0;
    for z in 1..=4 {
        if supported(z, gap) {
            let [lo, hi] = counts[z - 1];
            assert!(lo >= 0 && lo <= n && hi >= 0 && hi <= n);
            total += lo + hi;
            band += hi - lo;
            stock += (lo + hi) * x(z);
            xx += 2 * x(z) * x(z);
        }
    }
    let mut clipped = 0;
    let result = array::from_fn(|k| {
        array::from_fn(|j| {
            let (a, b) = match code {
                b'X' => (total, 2 * m * n),
                b'B' => (counts[k][0] + counts[k][1], 2 * n),
                b'T' => (counts[k][j], n),
                b'L' => (
                    (total + (2 * j as i64 - 1) * band) * xx + stock * x(k + 1) * 2 * m,
                    2 * m * xx * n,
                ),
                _ => panic!("unknown design"),
            };
            clipped += usize::from(a < 0 || a > b);
            a.clamp(0, b) as f64 / b as f64
        })
    });
    (result, clipped)
}

pub fn integrate(code: u8, gap: bool, n: i64, cells: impl Fn(usize) -> Counts) -> (Plan, usize) {
    assert!(n > 0 && (!gap || matches!(code, b'X' | b'L')));
    let pooled = matches!(code, b'X' | b'B');
    let mut policy = Plan::empty(if pooled { 28 } else { 56 });
    let mut cuts = 0;
    for t in (0..7).rev() {
        let (frequencies, clipped) = project(code, &cells(t), n, gap);
        cuts += clipped;
        for z in 1..=4 {
            let low = policy.average(t + 1, z, 0);
            let high = policy.average(t + 1, z, 1);
            for (j, &p) in frequencies[z - 1]
                .iter()
                .take(if pooled { 1 } else { 2 })
                .enumerate()
            {
                policy.put(t, z, j, 0, low * (1. - p) + high * p);
            }
        }
    }
    (policy, cuts)
}

pub fn fit(code: u8, gap: bool, rows: &[Frame]) -> (Plan, usize) {
    if matches!(code, b'D' | b'E' | b'F' | b'W' | b'J') {
        (empirical(code, gap, rows), 0)
    } else {
        integrate(code, gap, rows.len() as i64, |t| histogram(t, rows, gap))
    }
}

pub fn known(law: Law) -> Plan {
    integrate(b'T', false, 64, |t| {
        array::from_fn(|k| array::from_fn(|j| law.numerator(index(t, k + 1, j)) as i64))
    })
    .0
}
