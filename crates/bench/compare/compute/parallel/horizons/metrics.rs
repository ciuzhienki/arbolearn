//! Policy outcomes, exact-horizon controls and checks from the returned table.
use crate::enclose::certify;
use crate::serial::{Arithmetic, Chain, Decision, Row};

pub type Table = Vec<[Decision; 2]>;

#[derive(Debug)]
pub struct Reference {
    pub decisions: Table,
    pub path: Arithmetic,
    pub payoff: [f64; 5],
    pub changes: usize,
    pub ties: usize,
    pub serial_error: f64,
    pub serial_value_bound: f64,
    pub serial_return_bound: f64,
    pub serial_strict: bool,
    pub serial_return: bool,
}

fn mix(p: f64, x: [f64; 2]) -> f64 {
    p.mul_add(x[1] - x[0], x[0])
}

fn scores(row: Row, child: [f64; 2]) -> [f64; 2] {
    std::array::from_fn(|a| row.reward[a] + mix(row.next[a], child))
}

// Closed form for a myopic control. The gap has no transition term.
fn immediate(row: Row) -> f64 {
    let g = row.reward[1] - row.reward[0];
    if g == 0. {
        return row.p;
    }
    let cost = row.penalty;
    let z = g - cost;
    let d = (g + cost * (2. * row.p - 1.)).hypot(2. * cost * (row.p * (1. - row.p)).sqrt());
    if z > 0. {
        (d + z) / (2. * g)
    } else {
        2. * cost * row.p / (d - z)
    }
}

fn pass(bound: f64, units: usize) -> bool {
    // The thresholds are mathematical ratios. Round inward for the certificate.
    bound <= (units as f64 / 10000.).next_down()
}

impl Reference {
    pub fn new(rows: &[[Row; 2]], terminal: [f64; 2], initial: f64) -> Self {
        assert!((0.0..=1.0).contains(&initial));
        let mut decisions = vec![[Decision::default(); 2]; rows.len()];
        let path = Chain::new(rows)
            .unwrap()
            .solve(terminal, &mut decisions)
            .unwrap();
        let cert = certify(rows, terminal, &decisions);
        let mut values = [terminal; 5];
        let (mut changes, mut ties, mut serial_error) = (0, 0, 0_f64);
        for (pair, out) in rows.iter().zip(&decisions).rev() {
            let mut next = [[0.; 2]; 5];
            for (s, (&row, d)) in pair.iter().zip(out).enumerate() {
                let winner = u8::from(row.reward[1] > row.reward[0]);
                changes += usize::from(winner != d.greedy);
                ties += usize::from(d.gap == 0.);
                let weights = [row.p, f64::from(winner), immediate(row), d.probability];
                for (i, p) in weights.into_iter().enumerate() {
                    assert!((0.0..=1.0).contains(&p));
                    next[i][s] = mix(p, scores(row, values[i]));
                }
                let [a, b] = scores(row, values[4]);
                next[4][s] = a.max(b);
                serial_error = serial_error.max((next[3][s] - d.value).abs());
                assert!(
                    next.iter()
                        .all(|xs| xs[s].is_finite() && xs[s] <= next[4][s] + 1e-8)
                );
            }
            values = next;
        }
        assert!(serial_error <= 1e-8);
        let payoff = values.map(|x| mix(initial, x));
        Self {
            decisions,
            path,
            payoff,
            changes,
            ties,
            serial_error,
            serial_value_bound: cert.value,
            serial_return_bound: cert.execution,
            serial_strict: pass(cert.value, 1)
                && pass(cert.execution, 1)
                && cert.probability
                && cert.uncertain == 0,
            serial_return: pass(cert.execution, rows.len()),
        }
    }
}

#[derive(Default, Debug)]
pub struct Error {
    pub value: f64,
    pub gap: f64,
    pub probability: f64,
    pub changed: usize,
    pub near: usize,
    pub remaining: f64,
    pub ties: usize,
    pub reversed: f64,
    pub gain: f64,
    pub loss: f64,
    pub loss_time: usize,
    pub loss_state: usize,
    pub root: f64,
    pub regret: f64,
    pub mode_root: f64,
    pub greedy_root: f64,
}

pub fn execute(
    rows: &[[Row; 2]],
    terminal: [f64; 2],
    initial: f64,
    reference: &Reference,
    table: &[[Decision; 2]],
) -> Error {
    assert_eq!(rows.len(), table.len());
    assert_eq!(rows.len(), reference.decisions.len());
    let mut err = Error::default();
    let mut values = [terminal; 3];
    for t in (0..rows.len()).rev() {
        let mut next = [[0.; 2]; 3];
        for (s, &row) in rows[t].iter().enumerate() {
            let d = table[t][s];
            let truth = reference.decisions[t][s];
            assert!(
                d.value.is_finite() && d.gap.is_finite() && (0.0..=1.0).contains(&d.probability)
            );
            assert_eq!(d.greedy, u8::from(d.gap > 0.));
            err.value = err.value.max((d.value - truth.value).abs());
            err.probability = err
                .probability
                .max((d.probability - truth.probability).abs());
            err.gap = err.gap.max((d.gap - truth.gap).abs());
            if d.greedy != truth.greedy {
                err.changed += 1;
                err.near += usize::from(truth.gap.abs() <= 1e-8);
                err.reversed = err.reversed.max(truth.gap.abs());
            }
            err.ties += usize::from(d.gap == 0.);
            let weights = [
                d.probability,
                f64::from(d.greedy),
                f64::from(u8::from(d.probability > 0.5)),
            ];
            for (i, p) in weights.into_iter().enumerate() {
                next[i][s] = mix(p, scores(row, values[i]));
                assert!(next[i][s].is_finite());
            }
            let diff = next[0][s] - truth.value;
            err.gain = err.gain.max(diff);
            err.remaining = err.remaining.max(diff.abs() / (rows.len() - t) as f64);
            if -diff > err.loss {
                err.loss = -diff;
                err.loss_time = t;
                err.loss_state = s;
            }
        }
        values = next;
    }
    let [actual, greedy, mode] = values.map(|x| mix(initial, x));
    err.root = actual - reference.payoff[3];
    err.regret = reference.payoff[4] - actual;
    err.greedy_root = greedy - reference.payoff[3];
    err.mode_root = mode - reference.payoff[3];
    assert!(err.regret >= -1e-8);
    err
}

#[derive(Default, Debug)]
pub struct Ranges {
    pub readout: f64,
    pub plain: f64,
    pub weighted: f64,
    pub signed: f64,
}

pub fn ranges(rows: &[[Row; 2]], residual: &[f64]) -> Ranges {
    assert_eq!(rows.len(), residual.len());
    assert_eq!(residual[0], 0.);
    let mut result = Ranges::default();
    let mut h = 0.;
    let mut w = 0.;
    // Suffix form for the signed potential, prefix form for fixed weights.
    for t in (0..rows.len()).rev() {
        let [a, b] = rows[t].map(|r| [r.next[0].min(r.next[1]), r.next[0].max(r.next[1])]);
        let low = b[0] - a[0];
        let high = b[1] - a[1];
        let k = 0_f64.clamp(low.min(high), low.max(high));
        let width = (a[1] - a[0]).max(b[1] - b[0]);
        let r = residual.get(t + 1).copied().unwrap_or(0.);
        let z = r + h;
        result.readout += a[1].max(b[1]) * r.abs();
        result.plain += (width + k.abs()) * r.abs();
        result.signed += width * z.abs();
        h = k * z;
    }
    for t in 0..rows.len() - 1 {
        let [a, b] = rows[t].map(|r| r.next);
        let all = a.into_iter().chain(b);
        let spread = all.clone().fold(0., f64::max) - all.fold(1., f64::min);
        let width = (a[1] - a[0]).abs().max((b[1] - b[0]).abs());
        w = width + (spread - width) * w;
        result.weighted += w * residual[t + 1].abs();
    }
    result
}

#[derive(Debug)]
pub struct Quality {
    pub value_bound: f64,
    pub execution_bound: f64,
    pub gap_bound: f64,
    pub proven_probability: bool,
    pub uncertain: usize,
    pub strict: bool,
    pub policy: bool,
}

pub fn verify(
    rows: &[[Row; 2]],
    terminal: [f64; 2],
    out: &[[Decision; 2]],
    err: &Error,
) -> Quality {
    let test = certify(rows, terminal, out);
    let execution = err.loss.max(err.gain);
    assert!(execution <= test.execution + 1e-8 && err.value <= test.value + 1e-8);
    assert!(err.gap <= test.gap + 1e-8 && (!test.probability || err.probability <= 1e-5 + 1e-10));
    Quality {
        value_bound: test.value,
        execution_bound: test.execution,
        gap_bound: test.gap,
        proven_probability: test.probability,
        uncertain: test.uncertain,
        strict: test.uncertain == 0
            && test.probability
            && pass(test.value, 1)
            && pass(test.execution, 1)
            && err.changed == 0
            && err.value <= 1e-4
            && execution <= 1e-4
            && err.probability <= 1e-5,
        policy: pass(test.execution, rows.len()) && execution <= rows.len() as f64 / 10000.,
    }
}
