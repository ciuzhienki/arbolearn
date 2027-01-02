use super::{Objective, Predictor, Supervised};
use crate::{Checkpoint, Device, Error, Mlp, MlpWeights, default_device};
use Objective::{CrossEntropy, MeanSquaredError};
use arbolearn::learning::{Learner, cross_entropy};

mod cursor;
mod heads;
mod policy;

#[cfg(all(
    feature = "cuda-graph",
    feature = "cube-adam",
    feature = "cube-loss",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
mod graph;

#[cfg(all(
    feature = "profile-rolling",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
mod window;

type Row = ([f32; 2], [f32; 3]);
type TestResult = Result<(), Box<dyn std::error::Error>>;
const HARD: Row = ([1., 0.], [0., 7., 0.]);
const SOFT: Row = ([0., 1.], [1., 2., 5.]);
const THIRD: Row = ([1., 1.], [0., f32::MAX, f32::MAX]);
const SCORES: [[f64; 3]; 2] = [[1.75, -1.5, 0.25], [0.25, 0.5, -1.25]];
const RATE: f64 = 0.02;

fn learner(device: &Device, objective: Objective) -> Result<Supervised<Mlp>, Error> {
    // The two basis inputs activate both hidden units. All weights and
    // test inputs are exact in binary, including the negative raw scores.
    let weights = MlpWeights {
        inputs: 2,
        hidden: 2,
        outputs: 3,
        data: vec![
            1., 0., 0., 1., 0.5, 0.5, // identity plus bias
            1., -1., 0.5, -0.5, 1., -1., // output matrix
            0.5, -0.5, 0.,
        ],
    };
    let model = Mlp::from_weights(&weights, device)?.with_reductions();
    Supervised::new(model, device, objective, RATE)
}

fn close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 5e-5 * (1. + expected.abs()),
        "got {actual}, expected {expected}"
    );
}

fn initial_scores(snapshot: &Predictor<Mlp>) -> Result<(), Error> {
    let scores = snapshot.predict(&[HARD.0, SOFT.0])?;
    assert_eq!(scores.len(), SCORES.len());
    for (row, expected) in scores.iter().zip(SCORES) {
        assert_eq!(row.len(), expected.len());
        for (&actual, z) in row.iter().zip(expected) {
            close(f64::from(actual), z);
        }
    }
    Ok(())
}

fn same_model(a: &Supervised<Mlp>, b: &Supervised<Mlp>) -> Result<(), Error> {
    let a = a.model().export()?.data;
    let b = b.model().export()?.data;
    same_values(&a, &b);
    Ok(())
}

fn same_values<T: Copy + Into<f64>>(actual: &[T], expected: &[T]) {
    assert_eq!(actual.len(), expected.len());
    for (&x, &y) in actual.iter().zip(expected) {
        close(x.into(), y.into());
    }
}

#[test]
fn raw_scores_and_both_kinds_of_class_targets_match_the_core() -> TestResult {
    let mut fit = learner(&default_device(), CrossEntropy)?;
    let frozen = fit.predictor();
    initial_scores(&frozen)?;
    let mut loss = 0.;
    for (z, (_, target)) in SCORES.into_iter().zip([HARD, SOFT]) {
        loss += cross_entropy(&z, &target.map(f64::from))?;
    }
    let batch = [&HARD, &SOFT];
    let first = fit.update(&batch)?;
    close(f64::from(first), loss / 2.);
    assert!(fit.update(&batch)? < first);
    initial_scores(&frozen)?;
    let updated = fit.predictor().predict(&[HARD.0, SOFT.0])?;
    assert!(
        updated
            .iter()
            .flatten()
            .zip(SCORES.iter().flatten())
            .any(|(&a, &b)| (f64::from(a) - b).abs() > 1e-3)
    );
    Ok(())
}

#[test]
fn regression_averages_the_square_over_every_output() -> TestResult {
    let mut fit = learner(&default_device(), MeanSquaredError)?;
    // Residuals are (1, -1, 0) and (0, 0, 3).
    let rows: [Row; 2] = [(HARD.0, [0.75, -0.5, 0.25]), (SOFT.0, [0.25, 0.5, -4.25])];
    let first = fit.update(&rows.each_ref())?;
    close(f64::from(first), 11. / 6.);
    assert!(fit.update(&rows.each_ref())? < first);
    Ok(())
}

#[test]
fn prepared_rows_reuse_labels_and_weight_uneven_shards_by_row_count() -> TestResult {
    let device = default_device();
    let mut single = learner(&device, CrossEntropy)?;
    let mut split = learner(&device, CrossEntropy)?;
    let rows = [&HARD, &SOFT, &THIRD];
    // The third row's finite counts overflow a float32 sum.
    let normalized: [Row; 3] = [
        (HARD.0, [0., 1., 0.]),
        (SOFT.0, [0.125, 0.25, 0.625]),
        (THIRD.0, [0., 0.5, 0.5]),
    ];
    let one = single.prepare(&rows)?;
    split.set_replicas(std::slice::from_ref(&device));
    assert_eq!(split.update_prepared(&one), Err(Error::Dimensions));
    let two = split.prepare(&rows)?;
    assert_eq!(two.rows(), 3);
    for _ in 0..2 {
        let expected = single.update(&normalized.each_ref())?;
        close(f64::from(split.update_prepared(&two)?), f64::from(expected));
        same_model(&single, &split)?;
    }
    let mut wrong = learner(&device, MeanSquaredError)?;
    assert_eq!(wrong.update_prepared(&one), Err(Error::Dimensions));
    Ok(())
}

#[test]
fn grouped_updates_match_stepwise_losses_and_resume_with_the_same_adam_history() -> TestResult {
    let device = default_device();
    let third: Row = (THIRD.0, [0.125, 0.5, 0.375]);
    let full = [&HARD, &SOFT, &third];
    let tail = [&SOFT];
    for objective in [CrossEntropy, MeanSquaredError] {
        for replicated in [false, true] {
            let mut reference = learner(&device, objective)?;
            let mut grouped = learner(&device, objective)?;
            if replicated {
                // Split three rows 2:1 and leave the replica idle for the tail.
                grouped.set_replicas(std::slice::from_ref(&device));
            }
            reference.update(&[&HARD])?;
            grouped.update(&[&HARD])?;
            let a = grouped.prepare(&full)?;
            let b = grouped.prepare(&tail)?;
            let losses = grouped.fit_prepared([&a, &b, &a, &b])?;
            let expected = [
                reference.update(&full)?,
                reference.update(&tail)?,
                reference.update(&full)?,
                reference.update(&tail)?,
            ];
            same_values(&losses, &expected);
            same_model(&grouped, &reference)?;

            let mut resumed = learner(&device, objective)?;
            resumed.restore(&grouped.checkpoint()?)?;
            let next = reference.update(&[&third])?;
            for fit in [&mut grouped, &mut resumed] {
                close(f64::from(fit.update(&[&third])?), f64::from(next));
                same_model(fit, &reference)?;
            }
        }
    }
    Ok(())
}

#[test]
fn failed_groups_commit_no_prefix_or_adam_state() -> TestResult {
    let device = default_device();
    let wrong = learner(&device, CrossEntropy)?.prepare(&[&HARD])?;
    for replicated in [false, true] {
        let mut fit = learner(&device, MeanSquaredError)?;
        if replicated {
            fit.set_replicas(std::slice::from_ref(&device));
        }
        fit.update(&[&SOFT])?;
        let before = fit.model().export()?;
        let mut peer = learner(&device, MeanSquaredError)?;
        peer.restore(&fit.checkpoint()?)?;
        let good = fit.prepare(&[&HARD, &SOFT])?;
        // Only the final shard contains the finite label whose square overflows.
        let bad = fit.prepare(&[&HARD, &SOFT, &THIRD])?;
        assert_eq!(fit.fit_prepared([]), Err(Error::EmptyBatch));
        // Validate the whole schedule before computing even the first loss.
        assert_eq!(fit.fit_prepared([&bad, &wrong]), Err(Error::Dimensions));
        assert_eq!(
            fit.fit_prepared([&good, &bad, &good]),
            Err(Error::NonFiniteLoss)
        );
        assert_eq!(fit.model().export()?, before);
        let actual = fit.fit_prepared([&good])?;
        same_values(&actual, &[peer.update(&[&HARD, &SOFT])?]);
        same_model(&fit, &peer)?;
    }
    Ok(())
}

#[test]
fn checkpoints_restore_adam_and_keep_predictions_independent() -> TestResult {
    let device = default_device();
    let mut source = learner(&device, CrossEntropy)?;
    source.update(&[&HARD, &SOFT])?;
    let saved = Checkpoint::from_bytes(source.checkpoint()?.to_bytes()?)?;
    let mut resumed = learner(&device, CrossEntropy)?;
    let frozen = resumed.predictor();
    resumed.restore(&saved)?;
    same_model(&resumed, &source)?;
    let mut fresh = Supervised::new(source.model().clone(), &device, CrossEntropy, RATE)?;
    // Reverse the gradient so a reset of either Adam history is visible.
    let reverse: Row = (HARD.0, [1., 0., 0.]);
    let batch = [&reverse];
    let next = source.update(&batch)?;
    close(f64::from(resumed.update(&batch)?), f64::from(next));
    same_model(&resumed, &source)?;
    fresh.update(&batch)?;
    let reset = fresh.model().export()?.data;
    assert!(
        source
            .model()
            .export()?
            .data
            .into_iter()
            .zip(reset)
            .any(|(a, b)| (a - b).abs() > 1e-3)
    );
    initial_scores(&frozen)?;
    let mut wrong = learner(&device, MeanSquaredError)?;
    let before = wrong.model().export()?;
    assert!(wrong.restore(&saved).is_err());
    assert_eq!(wrong.model().export()?, before);
    Ok(())
}

#[test]
fn rejected_rows_leave_parameters_and_the_next_adam_step_intact() -> TestResult {
    let device = default_device();
    let mut fit = learner(&device, CrossEntropy)?;
    let empty: [&Row; 0] = [];
    assert_eq!(fit.update(&empty), Err(Error::EmptyBatch));
    let prediction = fit.predictor();
    assert!(prediction.predict::<[f32; 2]>(&[])?.is_empty());
    assert_eq!(prediction.predict(&[[0.]]), Err(Error::Observation));
    fit.update(&[&SOFT])?;
    let before = fit.model().export()?;
    let mut peer = learner(&device, CrossEntropy)?;
    peer.restore(&fit.checkpoint()?)?;
    let x = HARD.0.as_slice();
    let y = HARD.1.as_slice();
    let good = (x, y);
    for (bad, error) in [
        (([1.].as_slice(), y), Error::Observation),
        (([f32::NAN, 1.].as_slice(), y), Error::Observation),
        ((x, [1., 0.].as_slice()), Error::PolicyTarget),
        ((x, [0.; 3].as_slice()), Error::PolicyTarget),
        ((x, [-1., 2., 0.].as_slice()), Error::PolicyTarget),
        ((x, [0., 1., f32::INFINITY].as_slice()), Error::PolicyTarget),
    ] {
        assert_eq!(fit.update(&[&good, &bad]), Err(error));
    }
    assert_eq!(fit.model().export()?, before);
    fit.update(&[&HARD])?;
    peer.update(&[&HARD])?;
    same_model(&fit, &peer)?;
    Ok(())
}

#[test]
fn rate_schedule_preserves_adam_and_the_default_in_checkpoints() -> TestResult {
    use arbolearn::learning::{cosine_decay, linear_warmup};

    let device = default_device();
    let mut direct = learner(&device, CrossEntropy)?;
    let mut retained = learner(&device, CrossEntropy)?;
    let rows = [&HARD, &SOFT];
    let batch = retained.prepare(&rows)?;
    // Check the first scheduled step against a learner configured at half rate.
    let mut half = Supervised::new(direct.model().clone(), &device, CrossEntropy, RATE / 2.)?;
    half.update(&rows)?;
    let rates = linear_warmup(2, RATE)
        .ok_or(Error::InvalidRate)?
        .chain(cosine_decay(3, RATE, RATE / 4.).ok_or(Error::InvalidRate)?);
    for (i, rate) in rates.enumerate() {
        let loss = direct.update_with_rate(&rows, rate)?;
        let actual = retained.update_prepared_with_rate(&batch, rate)?;
        close(f64::from(actual), f64::from(loss));
        same_model(&direct, &retained)?;
        if i == 0 {
            same_model(&direct, &half)?;
        }
    }

    let saved = Checkpoint::from_bytes(retained.checkpoint()?.to_bytes()?)?;
    let mut resumed = learner(&device, CrossEntropy)?;
    resumed.restore(&saved)?;
    let mut wrong = Supervised::new(direct.model().clone(), &device, CrossEntropy, RATE / 4.)?;
    assert!(wrong.restore(&saved).is_err());

    let reverse: Row = (HARD.0, [1., 0., 0.]);
    let next = retained.prepare(&[&reverse])?;
    resumed.update_with_rate(&[&reverse], RATE)?;
    direct.update(&[&reverse])?;
    retained.update_prepared(&next)?;
    same_model(&resumed, &direct)?;
    same_model(&resumed, &retained)?;
    Ok(())
}

#[test]
fn rates_are_checked_before_encoding_or_changing_adam() -> TestResult {
    let device = default_device();
    let mut fit = learner(&device, MeanSquaredError)?;
    fit.update(&[&SOFT])?;
    let before = fit.model().export()?;
    let mut peer = learner(&device, MeanSquaredError)?;
    peer.restore(&fit.checkpoint()?)?;
    let batch = fit.prepare(&[&HARD])?;
    let invalid = ([f32::NAN; 2], HARD.1);
    for rate in [
        0.,
        -1.,
        f64::NAN,
        f64::INFINITY,
        f64::MIN_POSITIVE,
        f64::MAX,
    ] {
        assert_eq!(
            fit.update_with_rate(&[&invalid], rate),
            Err(Error::InvalidRate)
        );
        assert_eq!(
            fit.update_prepared_with_rate(&batch, rate),
            Err(Error::InvalidRate)
        );
    }
    assert_eq!(fit.model().export()?, before);
    fit.update_prepared(&batch)?;
    peer.update(&[&HARD])?;
    same_model(&fit, &peer)?;
    Ok(())
}

#[test]
fn bounded_prediction_keeps_order_and_discards_padded_rows() -> TestResult {
    let fit = learner(&default_device(), CrossEntropy)?;
    for invalid in [0, i32::MAX as usize / 3 + 1, usize::MAX] {
        assert_eq!(
            fit.predictor().with_batch_size(invalid).err(),
            Some(Error::Dimensions)
        );
    }
    let rows = [HARD.0, SOFT.0, THIRD.0, [-1., 0.5], [0.25, -0.25]];
    let expected = fit.predictor().predict(&rows)?;
    for size in [1, 2, 3, 8] {
        let bounded = fit.predictor().with_batch_size(size)?;
        assert!(bounded.predict::<[f32; 2]>(&[])?.is_empty());
        let bad = [HARD.0, SOFT.0, [f32::NAN, 0.]];
        assert_eq!(bounded.predict(&bad), Err(Error::Observation));
        // The inputs and all intermediate products are exact dyadic values.
        assert_eq!(bounded.predict(&rows)?, expected);
    }
    Ok(())
}

#[test]
fn invalid_regression_targets_and_overflow_cannot_commit_an_update() -> TestResult {
    let device = default_device();
    let mut fit = learner(&device, MeanSquaredError)?;
    fit.update(&[&HARD])?;
    let before = fit.model().export()?;
    let mut peer = learner(&device, MeanSquaredError)?;
    peer.restore(&fit.checkpoint()?)?;
    assert_eq!(fit.update(&[&(HARD.0, [1.])]), Err(Error::ValueTarget));
    assert_eq!(
        fit.update(&[&(HARD.0, [f32::NAN; 3])]),
        Err(Error::ValueTarget)
    );
    assert_eq!(
        fit.update(&[&(HARD.0, [f32::MAX; 3])]),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(fit.model().export()?, before);
    fit.update(&[&SOFT])?;
    peer.update(&[&SOFT])?;
    same_model(&fit, &peer)?;
    Ok(())
}

#[cfg(all(feature = "cpu", feature = "cuda"))]
#[test]
fn cuda_matches_flex_across_prepared_batches_and_an_adam_restart() -> TestResult {
    if !crate::cuda_tests_enabled() {
        return Ok(());
    }
    let (cpu, gpu) = (Device::flex(), Device::cuda(0));
    let initial = Mlp::new(3, 7, 3, &cpu, 17)?.export()?;
    let rows: [([f32; 3], [f32; 3]); 5] = [
        ([1., -0.5, 0.25], [0., 3., 0.]),
        ([-0.5, 0.25, 1.], [1., 2., 5.]),
        ([0.25, 1., -0.5], [1., 1., 0.]),
        ([0.5, 0.5, 0.125], [1., 0., 0.]),
        ([-0.125, -0.25, -0.5], [0., 1., 2.]),
    ];
    let batch = rows.each_ref();
    let tail = [([1_f32, -0.5, 0.25], [2_f32, 0., 0.])];
    for objective in [CrossEntropy, MeanSquaredError] {
        let make = |device: &Device| {
            // Keep both projections in f32. Device reduction order may differ.
            let net = Mlp::from_weights(&initial, device)?.with_reductions();
            Supervised::new(net, device, objective, RATE)
        };
        let mut reference = make(&cpu)?;
        let mut trained = make(&gpu)?;
        let prepared = trained.prepare(&batch)?;
        let first = reference.update(&batch)?;
        close(
            f64::from(trained.update_prepared(&prepared)?),
            f64::from(first),
        );
        assert_ne!(trained.model().export()?, initial);
        same_model(&trained, &reference)?;

        // Change the target for the first input. Losing Adam's moments on
        // restore now changes the next step even with identical weights.
        let saved = Checkpoint::from_bytes(trained.checkpoint()?.to_bytes()?)?;
        let mut resumed = make(&gpu)?;
        resumed.restore(&saved)?;
        let next = reference.update(&tail.each_ref())?;
        close(
            f64::from(resumed.update(&tail.each_ref())?),
            f64::from(next),
        );
        same_model(&resumed, &reference)?;

        let last = reference.update(&batch)?;
        close(
            f64::from(resumed.update_prepared(&prepared)?),
            f64::from(last),
        );
        same_model(&resumed, &reference)?;

        let short = resumed.prepare(&tail.each_ref())?;
        let grouped = resumed.fit_prepared([&short, &prepared])?;
        same_values(
            &grouped,
            &[
                reference.update(&tail.each_ref())?,
                reference.update(&batch)?,
            ],
        );
        same_model(&resumed, &reference)?;
    }
    Ok(())
}
