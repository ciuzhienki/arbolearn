//! A deterministic comparison of one live successor with batched evaluation.
//! Build as a Burn example. The check permits either rounding at the ReLU boundary.

use arbolearn::rl::{Discrete, Step, Transition};
use arbolearn::root;
use arbolearn_burn::{
    Checkpoint, Device, Dqn, DqnConfig, Mlp, MlpWeights,
    dqn::{Row, Rule},
};

type R = Row<[f32; 3], ()>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
// The first action scores H. The second scores zero or twice H.
const H: f64 = 1.0 / ((1u64 << 51) as f64);
const X: [f32; 3] = [1., (1. + f32::EPSILON) / 16., 0.];
const Z: [f32; 3] = [0.; 3];
const A: [[usize; 3]; 2] = [[0, 1, 2], [3, 4, 5]];
const B: [[usize; 3]; 2] = [[0, 1, 3], [2, 4, 5]];
fn weights(shift: f64) -> MlpWeights {
    MlpWeights {
        inputs: 3,
        hidden: 2,
        outputs: 2,
        data: vec![
            1. / 16.,
            0.,
            f64::from(f32::EPSILON) - 1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.,
            H,
            -shift,
        ],
    }
}

fn cfg(rule: Rule) -> DqnConfig {
    DqnConfig {
        rule,
        gamma: 1.,
        learning_rate: 0.125,
        sync_every: 3,
    }
}

fn agent(rule: Rule, reduce: bool, shift: f64) -> Result<Dqn<Mlp>> {
    let d = Device::flex();
    let m = Mlp::from_weights(&weights(shift), &d)?;
    Ok(Dqn::new(
        if reduce { m.with_reductions() } else { m },
        &d,
        cfg(rule),
    )?)
}

fn warm() -> R {
    Transition {
        observation: Discrete::new(Z, [0, 1]),
        action: 1,
        next: Step::terminal(Discrete::new(Z, []), 2.),
        info: (),
    }
}
// Rows 2 and 3 have identical current inputs, and both targets equal H.
fn row(i: usize) -> R {
    let obs = if i == 3 { 2 } else { i };
    let next = match i {
        0 => Step::new(Discrete::new(X, [0, 1]), 0.),
        1 | 2 => Step::terminal(Discrete::new(Z, []), H),
        _ => Step::new(Discrete::new(Z, [0]), 0.),
    };
    Transition {
        observation: Discrete::new([0., 0., obs as f32], [0, 1]),
        action: 0,
        next,
        info: (),
    }
}

fn same(l: &Dqn<Mlp>, r: &Dqn<Mlp>) -> Result<()> {
    assert_eq!(l.updates(), r.updates());
    for (a, b) in [(l.model(), r.model()), (l.target(), r.target())] {
        assert_eq!(
            a.export()?
                .data
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>(),
            b.export()?
                .data
                .into_iter()
                .map(f64::to_bits)
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

fn evaluate(a: &Dqn<Mlp>, r: &[R; 6], groups: [[usize; 3]; 2]) -> Result<[f32; 6]> {
    let mut y = [f32::NAN; 6];
    for ix in groups {
        let rows = ix.map(|i| &r[i]);
        for (j, t) in ix.into_iter().zip(a.targets(&rows)?) {
            y[j] = t;
        }
    }
    assert!(y.iter().all(|v| v.is_finite()));
    Ok(y)
}

fn bits(v: f64) -> u32 {
    (v as f32).to_bits()
}

fn run(rule: Rule, reduce: bool) -> Result<()> {
    // A saturated step isolates the second bias. Repeat it from minus that displacement without editing Adam.

    let mut calibrate = agent(rule, reduce, 0.)?;
    calibrate.update(&[&warm()])?;
    let shift = calibrate.model().export()?.data[13];
    assert!(shift > 0.1 && shift < 0.15);
    let mut start = agent(rule, reduce, shift)?;
    start.update(&[&warm()])?;
    let mut expected = weights(0.);
    expected.data[13] = 0.;
    assert_eq!(start.model().export()?, expected);
    assert_eq!(start.target().export()?, weights(shift));
    let view = Discrete::new(X, [0, 1]);
    let scores = start.policy(root::Rule::Argmax);
    let one = scores.values(&[&view])?[0].clone();
    let two = scores.values(&[&view, &view])?;
    assert_eq!(two[0], two[1]);
    assert_eq!(one[0], H);
    assert_eq!(two[0][0], H);
    for score in [one[1], two[0][1]] {
        assert!(score == 0. || score == 2. * H);
    }
    let rows = std::array::from_fn(row);
    // Hold the model fixed for two calls with four live rows in total.
    let a = evaluate(&start, &rows, A)?;
    let b = evaluate(&start, &rows, B)?;
    for (score, target) in [(one[1], a[0]), (two[0][1], b[0])] {
        let expected = if rule == Rule::Double && score > H {
            -shift
        } else {
            H
        };
        assert_eq!(f64::from(target), expected);
    }
    assert_eq!(a[1..], b[1..]);
    assert!(a[1..].iter().all(|&v| v == H as f32));
    let pa = A[0].map(|i| &rows[i]);
    let pb = B[0].map(|i| &rows[i]);
    // The padded readout duplicates a live row, never an optimizer sample.
    let y = start.targets(&[pa[0], pa[1], pa[2], pa[0]])?;
    assert_eq!(y[..3], b[..3]);
    assert_eq!(y[0], y[3]);
    // Independent one-step branches from the same serialized state.
    let ticket = Checkpoint::from_bytes(start.checkpoint()?.to_bytes()?)?;
    let fresh = || -> Result<Dqn<Mlp>> {
        let mut n = agent(rule, reduce, 0.)?;
        n.restore(&ticket)?;
        same(&n, &start)?;
        Ok(n)
    };
    let mut left = fresh()?;
    let mut right = fresh()?;
    let la = left.update(&pa)?.loss;
    let lb = right.update(&pb)?.loss;
    assert_eq!(la == 0., a[0] == H as f32);
    assert_eq!(lb == 0., b[0] == H as f32);
    let mut pad = fresh()?;
    let lp = pad
        .update_returns(
            &pa,
            &y[..3].iter().copied().map(f64::from).collect::<Vec<_>>(),
        )?
        .loss;
    assert_eq!(lp.to_bits(), lb.to_bits());
    same(&pad, &right)?;
    let changed = left
        .model()
        .export()?
        .data
        .iter()
        .zip(right.model().export()?.data)
        .filter(|(a, b)| a.to_bits() != b.to_bits())
        .count();
    assert_eq!(changed == 0, a[0] == b[0]);
    // Compare grouping and recovery only for the same sequence of batches.
    let mut restored_steps = 0;
    for (batch, first, loss) in [(pa, &left, la), (pb, &right, lb)] {
        let fixed = start.prepare_with_rule(&batch, root::Rule::Argmax)?;
        let mut plain = fresh()?;
        let mut resumed = fresh()?;
        let mut grouped = fresh()?;
        let reports = grouped.fit_prepared([&fixed; 5])?;
        for (index, report) in reports.into_iter().enumerate() {
            let expected = plain.update_prepared(&fixed)?;
            if index == 0 {
                assert_eq!(expected.loss.to_bits(), loss.to_bits());
                same(first, &plain)?;
            }
            let current = Checkpoint::from_bytes(resumed.checkpoint()?.to_bytes()?)?;
            resumed = agent(rule, reduce, 0.)?;
            resumed.restore(&current)?;
            let rebuilt = resumed.prepare_with_rule(&batch, root::Rule::Argmax)?;
            let got = resumed.update_prepared(&rebuilt)?;
            assert_eq!(got, expected);
            assert_eq!(report, expected);
            same(&plain, &resumed)?;
            restored_steps += 1;
        }
        same(&plain, &grouped)?;
    }
    println!(
        "dqn\t{rule:?}\t{reduce}\t{:08x}\t{:08x}\t{:08x}\t{:08x}\t{:08x}\t{:08x}\t{:08x}\t{:08x}\t{changed}\t{restored_steps}",
        bits(shift),
        bits(one[0]),
        bits(one[1]),
        bits(two[0][1]),
        a[0].to_bits(),
        b[0].to_bits(),
        la.to_bits(),
        lb.to_bits()
    );
    Ok(())
}

fn main() -> Result<()> {
    assert_eq!(X[1].mul_add(f32::EPSILON - 1., 1. / 16.), 2. * H as f32);
    assert_eq!(X[1] * (f32::EPSILON - 1.) + 1. / 16., 0.);
    for rule in [Rule::Dqn, Rule::Double] {
        for reduce in [false, true] {
            run(rule, reduce)?;
        }
    }
    #[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
    plans()?;
    Ok(())
}

#[cfg(all(feature = "mlp-plan", feature = "cpu-fast"))]
fn plans() -> Result<()> {
    use arbolearn_burn::dqn::plan::{DecisionLoss, MlpSchedule};
    let rows: [R; 6] = std::array::from_fn(row);
    let mut repeated = MlpSchedule::new(3, 2, cfg(Rule::Double))?;
    repeated.push(&[&rows[0], &rows[0]])?;
    assert!(matches!(
        repeated.decisions(),
        Err(arbolearn_burn::Error::DuplicateSlot)
    ));
    for (id, indices) in [A[0], B[0]].into_iter().enumerate() {
        let chunk = indices.map(|k| &rows[k]);
        let mut program = MlpSchedule::new(3, 2, cfg(Rule::Double))?;
        program.push(&[&warm()])?;
        for _ in 0..5 {
            program.push(&chunk)?;
        }
        let plan = program.decisions()?;
        let mut calibration = plan.start(&weights(0.), DecisionLoss::Huber)?;
        calibration.advance()?.unwrap();
        let shift = calibration.models()?.0.data[13];
        let init = weights(shift);
        let baseline = program.fit_cpu(&init)?;
        let mut left = plan.start(&init, DecisionLoss::Huber)?;
        let mut right = plan.start(&init, DecisionLoss::Huber)?;
        let mut one = 0;
        let mut two = 0;
        for (k, report) in baseline.updates.iter().enumerate() {
            if k == 1 {
                one = left.predict(&X)?[1].to_bits();
                two = left.predict(&X.repeat(2))?[1].to_bits();
            }
            right = right.checkpoint().resume()?;
            let exp = left.advance()?.unwrap();
            assert_eq!(exp.huber.to_bits(), report.loss.to_bits());
            assert_eq!(right.advance()?.unwrap(), exp);
            if report.synced {
                left.sync();
                right.sync();
            }
            assert_eq!(left.models()?, right.models()?);
        }
        assert_eq!(left.models()?, (baseline.online, baseline.target));
        println!(
            "plan\t{id}\t{:08x}\t{one:08x}\t{two:08x}\t{:08x}\t6",
            bits(shift),
            baseline.updates[1].loss.to_bits()
        );
    }
    Ok(())
}
