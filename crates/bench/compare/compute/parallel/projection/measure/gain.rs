//! Estimate the change in expected score with the same four proposals and no extra queries.

use crate::{
    Rng,
    input::{HIGH, LOW},
    sampler::{Pair, Plan},
};

pub const CENTERS: [u64; 5] = [
    LOW,
    1 << 24,
    LOW + (HIGH - LOW) / 2,
    LOW + (HIGH - LOW) / 4,
    HIGH,
];
pub const GAINS: [&str; 25] = [
    "Raw",
    "Move",
    "Ordered",
    "Pair",
    "Cross",
    "ValueFirst",
    "Low8",
    "Unit8",
    "Middle8",
    "Quarter8",
    "High8",
    "Low2",
    "Unit2",
    "Middle2",
    "Quarter2",
    "High2",
    "Flow8",
    "Stages8",
    "Stages2",
    "Stages4",
    "Low4",
    "Unit4",
    "Middle4",
    "Quarter4",
    "High4",
];

pub fn cross(pairs: &[Pair], m: &[u64], q: &[f64]) -> f64 {
    let mut total = 0.;
    for (k, left) in pairs.iter().enumerate() {
        for (l, right) in pairs.iter().enumerate() {
            if k == l {
                continue;
            }
            let i = left.first();
            let j = right.winner();
            let (a, b) = (m[i], m[j]);
            let change = if b > a { q[j] - q[i] } else { q[i] - q[j] };
            total += change * (b.abs_diff(a) as f64 / (u128::from(a) + u128::from(b)) as f64);
        }
    }
    total / 12.
}

pub const TWO: &[usize] = &[0];
pub const FOUR: &[usize] = &[0, 2];
pub const EIGHT: &[usize] = &[0, 1, 2, 3];

pub fn read(
    plan: &Plan,
    p: &crate::control::Paid,
    m: &[u64],
    q: &[f64],
    value: f64,
) -> [f64; GAINS.len()] {
    let mut gains = [0.; GAINS.len()];
    for (j, &c) in CENTERS.iter().enumerate() {
        let answer = value - plan.value(&vec![c; q.len()], q).unwrap();
        gains[6 + j] = crate::control::joint(plan, p, m, q, c, EIGHT);
        gains[11 + j] = crate::control::joint(plan, p, m, q, c, TWO);
        gains[20 + j] = crate::control::joint(plan, p, m, q, c, FOUR);
        assert!((gains[6 + j] - answer).abs() < 1e-11);
    }
    gains[16] = crate::flow::evaluate(plan, p, m, q);
    gains[17] = plan.improvement_on(m, q, EIGHT).unwrap();
    gains[18] = plan.improvement(m, q).unwrap();
    gains[19] = plan.improvement_on(m, q, FOUR).unwrap();
    assert!(gains[16..20].iter().all(|&x| x >= -1e-12));
    gains
}

pub fn estimate(
    pairs: &[Pair],
    rng: &mut Rng,
    m: &[u64],
    q: &[f64],
    value: f64,
    change: &mut [f64; GAINS.len()],
    moves: &mut [usize; 6],
) {
    let mut first = 0.;
    for pair in pairs {
        let i = pair.first();
        let win = pair.winner();
        let played = pair.play(&mut || rng.next_u64());
        assert!(m[played] >= m[i] && q[played] >= q[i]);
        assert!(pair.probability(played) > 0.);
        for (k, j) in [win, played].into_iter().enumerate() {
            moves[3 * k] += usize::from(q[j] < q[i]);
            moves[3 * k + 1] += usize::from(q[j] > q[i]);
            moves[3 * k + 2] += usize::from(m[j] != m[i]);
        }
        first += 0.25 * q[i];
        let raw = q[win] - q[i];
        change[0] += 0.25 * raw;
        change[1] += 0.25 * (q[played] - q[i]);
        if win != i {
            change[2] += 0.25 * raw * pair.probability(win);
        }
        change[3] += 0.25 * pair.gain(q).unwrap();
    }
    change[4] = cross(pairs, m, q);
    assert!(change[1..5].iter().all(|&x| x >= 0.));
    change[5] = value - first;
}
