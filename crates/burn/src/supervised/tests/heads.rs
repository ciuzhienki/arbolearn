use super::*;
use crate::_checkpoint::{Kind, Spec};
use crate::planning::{PolicyValue, Position, Target};

const PAIR: [(usize, Objective); 2] = [(2, CrossEntropy), (1, MeanSquaredError)];
const TRIPLE: [(usize, Objective); 3] =
    [(2, CrossEntropy), (2, MeanSquaredError), (3, CrossEntropy)];

#[test]
fn soft_policy_and_value_match_indexed_search_training_step_for_step() -> TestResult {
    let device = default_device();
    let network = learner(&device, CrossEntropy)?.model().clone();
    let mut indexed = PolicyValue::indexed(network.clone(), 1, &device, RATE)?;
    let mut fit = Supervised::with_heads(network, &device, &PAIR, RATE)?;
    let rows: [Row; 2] = [(HARD.0, [3., 1., -0.75]), (SOFT.0, [1., 7., 0.75])];
    let batch = fit.prepare(&rows.each_ref())?;
    let targets = [
        Target {
            position: Position {
                features: &HARD.0,
                legal: &[0, 1],
            },
            policy: &[0.75, 0.25],
            value: &[-0.75],
        },
        Target {
            position: Position {
                features: &SOFT.0,
                legal: &[0, 1],
            },
            policy: &[0.125, 0.875],
            value: &[0.75],
        },
    ];
    let [[a, b, x], [c, d, y]] = SCORES;
    let expected = (cross_entropy(&[a, b], &[3., 1.])?
        + cross_entropy(&[c, d], &[1., 7.])?
        + (x + 0.75).powi(2)
        + (y - 0.75).powi(2))
        / 2.;
    for step in 0..3 {
        let loss = f64::from(fit.update_prepared(&batch)?);
        if step == 0 {
            close(loss, expected);
        }
        close(
            loss,
            f64::from(indexed.update_indexed(&targets.each_ref())?),
        );
        let actual = fit.model().export()?.data;
        let reference = indexed.model().export()?.data;
        same_values(&actual, &reference);
    }
    Ok(())
}

#[test]
fn each_class_block_normalizes_locally_and_regression_averages_its_own_width() -> TestResult {
    let device = default_device();
    // Only the output biases contribute to the initial scores.
    let weights = MlpWeights {
        inputs: 2,
        hidden: 1,
        outputs: 7,
        data: vec![
            1., 1., 0., // hidden layer
            0., 0., 0., 0., 0., 0., 0., // output weights
            0.5, -1., 3., 0., -0.25, 1.5, 0., // output biases
        ],
    };
    let make = || {
        Supervised::with_heads(
            Mlp::from_weights(&weights, &device)?.with_reductions(),
            &device,
            &TRIPLE,
            RATE,
        )
    };
    let mut counts = make()?;
    let mut normalized = make()?;
    let row = (HARD.0, [1., 3., 1., -1., 2., 0., 6.]);
    let unit = (HARD.0, [0.25, 0.75, 1., -1., 0.25, 0., 0.75]);
    let expected = cross_entropy(&[0.5, -1.], &[1., 3.])?
        + (4. + 1.) / 2.
        + cross_entropy(&[-0.25, 1.5, 0.], &[2., 0., 6.])?;
    let batch = counts.prepare(&[&row])?;
    let losses = counts.fit_prepared([&batch, &batch])?;
    let first = normalized.update(&[&unit])?;
    close(f64::from(first), expected);
    // Each bias has a nonzero gradient. A detached head would still contribute to the loss but leave its biases unchanged.
    let after = normalized.model().export()?;
    for (old, new) in weights
        .data
        .iter()
        .zip(after.data)
        .rev()
        .take(weights.outputs)
    {
        assert!((new - old).abs() > 0.);
    }
    same_values(&losses, &[first, normalized.update(&[&unit])?]);
    same_model(&counts, &normalized)?;
    Ok(())
}

#[test]
fn malformed_blocks_and_invalid_later_targets_are_rejected() -> TestResult {
    let device = default_device();
    let model = learner(&device, CrossEntropy)?.model().clone();
    let single = Mlp::new(2, 4, 1, &device, 31)?;
    assert_eq!(
        Supervised::new(single.clone(), &device, CrossEntropy, RATE).err(),
        Some(Error::Dimensions)
    );
    Supervised::new(single, &device, MeanSquaredError, RATE)?;
    let invalid: [&[(usize, Objective)]; 6] = [
        &[],
        &[(2, MeanSquaredError), (1, CrossEntropy)],
        &[(0, CrossEntropy), (3, MeanSquaredError)],
        &[(2, CrossEntropy)],
        &[(4, MeanSquaredError)],
        &[(usize::MAX, CrossEntropy), (4, MeanSquaredError)],
    ];
    for bad in invalid {
        assert_eq!(
            Supervised::with_heads(model.clone(), &device, bad, RATE).err(),
            Some(Error::Dimensions)
        );
    }
    let net = Mlp::new(2, 4, 7, &device, 31)?;
    let mut fit = Supervised::with_heads(net, &device, &TRIPLE, RATE)?;
    let before = fit.model().export()?;
    let good = (HARD.0, [1.; 7]);
    for (target, error) in [
        ([1., 1., 1., 1., 0., 0., 0.], Error::PolicyTarget),
        ([1., 1., 1., 1., 1., -1., 1.], Error::PolicyTarget),
        ([1., 1., 1., f32::NAN, 1., 1., 1.], Error::ValueTarget),
    ] {
        assert_eq!(fit.update(&[&good, &(SOFT.0, target)]), Err(error));
    }
    assert!(fit.update(&[&(HARD.0, [1.; 6])]).is_err());
    assert!(fit.update(&[&(HARD.0, [1.; 8])]).is_err());
    assert_eq!(fit.model().export()?, before);
    Ok(())
}

#[test]
fn batches_and_checkpoints_require_the_same_boundaries_and_objectives() -> TestResult {
    let device = default_device();
    let model = Mlp::new(2, 4, 7, &device, 31)?.with_reductions();
    let make =
        |heads: &[(usize, Objective)]| Supervised::with_heads(model.clone(), &device, heads, RATE);
    let mut fit = make(&TRIPLE)?;
    let batch = fit.prepare(&[&(HARD.0, [1.; 7])])?;
    fit.update_prepared(&batch)?;
    let saved = Checkpoint::from_bytes(fit.checkpoint()?.to_bytes()?)?;
    for layout in [
        [(3, CrossEntropy), (1, MeanSquaredError), (3, CrossEntropy)],
        [
            (2, CrossEntropy),
            (2, MeanSquaredError),
            (3, MeanSquaredError),
        ],
    ] {
        let mut wrong = make(&layout)?;
        let before = wrong.model().export()?;
        assert_eq!(wrong.update_prepared(&batch), Err(Error::Dimensions));
        assert!(wrong.restore(&saved).is_err());
        assert_eq!(wrong.model().export()?, before);
    }
    let mut resumed = make(&TRIPLE)?;
    resumed.restore(&saved)?;
    resumed.update_prepared(&batch)?;
    fit.update_prepared(&batch)?;
    same_model(&resumed, &fit)?;
    Ok(())
}

#[test]
fn explicit_single_heads_preserve_the_original_checkpoint_format() -> TestResult {
    let device = default_device();
    for (objective, code) in [(CrossEntropy, 1_usize), (MeanSquaredError, 2)] {
        let mut single = learner(&device, objective)?;
        let mut explicit =
            Supervised::with_heads(single.model().clone(), &device, &[(3, objective)], RATE)?;
        let legacy = Spec::new(
            Kind::Supervised,
            single.model(),
            &[("objective", code.into()), ("rate", RATE.into())],
        );
        assert_eq!(explicit.spec(), legacy);
        single.update(&[&HARD])?;
        explicit.restore(&single.checkpoint()?)?;
        let batch = single.prepare(&[&SOFT])?;
        explicit.update_prepared(&batch)?;
        single.update_prepared(&batch)?;
        same_model(&single, &explicit)?;
        single.restore(&explicit.checkpoint()?)?;
    }
    Ok(())
}

#[test]
fn dense_validation_preserves_head_order_and_counts_only_live_rows() -> TestResult {
    use arbolearn::{
        learning::{evaluate, evaluate_batches},
        utility::GeneralSum,
    };
    let device = default_device();
    let network = learner(&device, CrossEntropy)?.model().clone();
    let mut fit = Supervised::with_heads(network, &device, &PAIR, RATE)?;
    let hard = (HARD.0, [1., 0., -0.5]);
    let soft = (SOFT.0, [0.25, 0.75, 2.]);
    let rows = [hard, soft, soft, hard, soft];
    let snapshot = fit.predictor().with_batch_size(3)?;
    let empty = snapshot.predict_batch(std::iter::empty::<[f32; 2]>())?;
    assert!(empty.as_flattened().is_empty());
    assert_eq!(empty.iter().len(), 0);
    assert_eq!(
        snapshot.predict_batch([[1., f32::NAN]]),
        Err(Error::Observation)
    );
    let inputs = rows.map(|r| r.0);
    let old = snapshot.predict(&inputs)?;
    let dense = snapshot.predict_batch(inputs)?;
    assert!(dense.iter().eq(old.iter().map(Vec::as_slice)));
    for (i, row) in dense.iter().enumerate() {
        assert!(std::ptr::eq(row, &dense.as_flattened()[3 * i..3 * i + 3]));
    }
    let score = |row: &Row, values: &[f32]| -> Result<_, Error> {
        let logits = [f64::from(values[0]), f64::from(values[1])];
        let [a, b, value] = row.1.map(f64::from);
        Ok(GeneralSum([
            -cross_entropy(&logits, &[a, b])?,
            -(f64::from(values[2]) - value).powi(2),
        ]))
    };
    let expected = evaluate(&snapshot, rows.iter().zip(&old), |_, (row, prediction)| {
        score(row, prediction)
    })?;
    fit.update(&rows.each_ref())?;
    for width in [1, 2, 3, 5, 7] {
        let branch = evaluate_batches(
            &snapshot,
            &rows,
            width.try_into()?,
            |m, batch| m.predict_batch(batch.iter().map(|r| &r.0)),
            score,
        )?;
        assert_eq!((branch.visits, branch.value), (5, expected.value));
    }
    Ok(())
}
