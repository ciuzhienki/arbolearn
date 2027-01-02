//! Per-chain diagnostics in the same units as horizons/metrics.rs.
use crate::{
    Decision, Result, enclose,
    layout::Packed,
    metrics::{self, Reference},
    require,
};
use std::io::Write;

const HEADER: &str = "horizon batch chain status invalid strict_failed policy_failed
    prior immediate myopic serial hard reversals serial_ties path serial_error
    reference_value_bound reference_return_bound reference_strict reference_policy
    value_error gap_error probability_error changed ties worst_gap
    gain loss loss_time loss_state near remaining root regret greedy_delta mode_delta
    value_bound execution_bound gap_bound probability_ok uncertain strict policy
    bit_differences endpoints reference_gap_bound reference_calibrated reference_uncertain";

// Both tables approximate a real recursion. Only a bound on each side
// constrains their difference. Execution also rounds during the replay.
fn disagreement(
    c: enclose::Certificate,
    r: enclose::Certificate,
    e: &metrics::Error,
    h: usize,
) -> bool {
    let replay = 256. * f64::EPSILON * ((h + 1) * (h + 1)) as f64;
    e.gain.max(e.loss) > ((c.execution + r.value).next_up() + replay).next_up()
        || e.value > (c.value + r.value).next_up()
        || e.gap > (c.gap + r.gap).next_up()
        || (c.probability && r.probability && e.probability > 2e-5_f64.next_up())
        || (c.uncertain == 0 && r.uncertain == 0 && e.changed != 0)
}

fn targets(c: enclose::Certificate, e: &metrics::Error, h: usize) -> (bool, bool) {
    let execution = e.gain.max(e.loss);
    let pass = |bound: f64, n: usize| bound <= (n as f64 / 10000.).next_down();
    let strict = c.uncertain == 0
        && c.probability
        && pass(c.value, 1)
        && pass(c.execution, 1)
        && e.changed == 0
        && e.value <= 1e-4
        && execution <= 1e-4
        && e.probability <= 1e-5;
    (
        strict,
        pass(c.execution, h) && execution <= h as f64 / 10000.,
    )
}

pub fn verify(input: &Packed, initial: &[f64], table: &[f64], dst: &mut impl Write) -> Result<()> {
    let (h, b) = (input.h, input.b);
    require(
        initial.len() == b && initial.iter().all(|p| (0.0..=1.0).contains(p)),
        "invalid initial masses",
    )?;
    require(table.len() == 6 * h * b, "wrong table size")?;
    let mut model = input.allocate();
    input.unpack(&mut model);
    // Packing constrains differences. The reference also tests absolute
    // errors in accumulated rewards at the scale of the registered tasks.
    for (rows, tail) in model.rows.chunks_exact(h).zip(&model.terminal) {
        let mut magnitude = tail
            .iter()
            .chain(rows.iter().flatten().flat_map(|r| &r.reward));
        require(
            magnitude.all(|x| x.abs() <= 8.),
            "outside the forecast scoring range",
        )?;
    }
    let mut out = vec![[Decision::default(); 2]; h];
    let headers: Vec<_> = HEADER.split_ascii_whitespace().collect();
    writeln!(dst, "{}", headers.join("\t"))?;
    let mut invalid = 0;
    for (i, &mass) in initial.iter().enumerate() {
        let rows = &model.rows[i * h..(i + 1) * h];
        let terminal = model.terminal[i];
        let bad = input.decode_table(table, i, &mut out);
        if bad != 0 {
            invalid += bad;
            write!(dst, "{h}\t{b}\t{i}\tinvalid\t{bad}\t1\t1")?;
            for _ in &headers[7..] {
                write!(dst, "\tNA")?;
            }
            writeln!(dst)?;
            continue;
        }
        let (reference, e) = std::panic::catch_unwind(|| {
            let reference = Reference::new(rows, terminal, mass);
            let e = metrics::execute(rows, terminal, mass, &reference, &out);
            (reference, e)
        })
        .map_err(|_| format!("forecast reference consistency failure at chain {i}"))?;
        let cert = enclose::certify(rows, terminal, &out);
        let control = enclose::certify(rows, terminal, &reference.decisions);
        let conflict = disagreement(cert, control, &e, h);
        let (strict, policy) = if conflict {
            (false, false)
        } else {
            targets(cert, &e, h)
        };
        let status = if conflict {
            "contradiction"
        } else if !cert.value.is_finite() {
            "unbounded"
        } else {
            "checked"
        };
        write!(
            dst,
            "{h}\t{b}\t{i}\t{status}\t0\t{}\t{}",
            u8::from(!strict),
            u8::from(!policy)
        )?;
        for v in reference.payoff {
            write!(dst, "\t{v}")?;
        }
        write!(
            dst,
            "\t{}\t{}\t{:?}\t{}\t{}\t{}\t{}\t{}",
            reference.changes,
            reference.ties,
            reference.path,
            reference.serial_error,
            reference.serial_value_bound,
            reference.serial_return_bound,
            u8::from(reference.serial_strict),
            u8::from(reference.serial_return)
        )?;
        write!(
            dst,
            "\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
            e.value,
            e.gap,
            e.probability,
            e.changed,
            e.ties,
            e.reversed,
            e.gain,
            e.loss,
            e.loss_time,
            e.loss_state,
            e.near
        )?;
        for v in [
            e.remaining,
            e.root,
            e.regret,
            e.greedy_root,
            e.mode_root,
            cert.value,
            cert.execution,
            cert.gap,
        ] {
            write!(dst, "\t{v}")?;
        }
        let mut different = 0;
        let mut endpoints = 0;
        for (a, r) in out
            .iter()
            .flatten()
            .zip(reference.decisions.iter().flatten())
        {
            different += usize::from(a.value.to_bits() != r.value.to_bits())
                + usize::from(a.probability.to_bits() != r.probability.to_bits())
                + usize::from(a.gap.to_bits() != r.gap.to_bits());
            endpoints += usize::from(a.probability == 0. || a.probability == 1.);
        }
        writeln!(
            dst,
            "\t{}\t{}\t{}\t{}\t{different}\t{endpoints}\t{}\t{}\t{}",
            u8::from(cert.probability),
            cert.uncertain,
            u8::from(strict),
            u8::from(policy),
            control.gap,
            u8::from(control.probability),
            control.uncertain,
        )?;
        if conflict {
            return Err(format!("certificate contradiction at chain {i}").into());
        }
    }
    require(invalid == 0, "invalid values in the delivered table")
}

#[test]
fn wide_intervals_and_contradictions_are_distinct() {
    let mut c = enclose::Certificate {
        value: f64::INFINITY,
        execution: f64::INFINITY,
        gap: f64::INFINITY,
        probability: false,
        uncertain: 4,
    };
    let e = metrics::Error {
        value: 0.25,
        changed: 1,
        ..Default::default()
    };
    let r = enclose::Certificate {
        value: 0.3,
        execution: 0.,
        gap: 0.,
        probability: true,
        uncertain: 0,
    };
    assert!(!disagreement(c, r, &e, 128));
    c.value = 0.01;
    assert!(!disagreement(c, r, &e, 128));
    assert!(disagreement(
        c,
        enclose::Certificate { value: 0., ..r },
        &e,
        128
    ));
    c.uncertain = 0;
    assert!(disagreement(c, r, &e, 128));
}

#[test]
fn disagreement_is_distinct_from_missing_the_quality_target() {
    let c = enclose::Certificate {
        value: 1e-7,
        execution: 1e-9,
        gap: 1e-8,
        probability: true,
        uncertain: 0,
    };
    let mut e = metrics::Error {
        value: 2e-7,
        gain: 1e-7,
        gap: 2e-8,
        probability: 1.5e-5,
        ..Default::default()
    };
    assert!(!disagreement(c, c, &e, 128));
    assert_eq!(targets(c, &e, 128), (false, true));
    e.probability = 3e-5;
    assert!(disagreement(c, c, &e, 128));
    e.probability = 1e-6;
    assert_eq!(targets(c, &e, 128), (true, true));
}
