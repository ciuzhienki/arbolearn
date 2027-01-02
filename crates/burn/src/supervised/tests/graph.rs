//! Use the same step, layout and restart checks with a recorded CUDA gradient.
use super::*;
use crate::{CudaUpdate, PrepareCudaGraph, PrepareCudaUpdate};

#[test]
fn recorded_inference_handles_an_empty_request_and_a_short_tail() -> TestResult {
    let mut fit = learner(&Device::cuda(0), CrossEntropy)?;
    let graph = fit.predictor().prepare_cuda_graph(0, 2)?;
    assert!(graph.predict::<[f32; 2]>(&[])?.is_empty());
    let rows = [SOFT.0, HARD.0, SOFT.0];
    let expected = fit.predictor().predict(&rows)?;
    fit.update(&[&SOFT, &HARD])?;
    for (a, b) in graph.predict(&rows)?.iter().zip(&expected) {
        same_values(a, b);
    }
    assert_eq!(graph.predict(&rows)?.len(), rows.len());
    assert!(matches!(graph.with_batch_size(1), Err(Error::Dimensions)));
    Ok(())
}

#[test]
fn recorded_training_matches_live_adam_across_batches_rates_and_restores() -> TestResult {
    let device = Device::cuda(0);
    for objective in [CrossEntropy, MeanSquaredError] {
        let mut live = learner(&device, objective)?;
        let mut peer = learner(&device, objective)?;
        let first = live.prepare(&[&SOFT, &HARD])?;
        let other = live.prepare(&[&SOFT, &SOFT])?;
        let short = live.prepare(&[&HARD])?;
        let mut tape = live.prepare_cuda_update(&first)?;
        same_model(&live, &peer)?;
        assert_eq!(tape.fit(&mut live, &[]), Err(Error::EmptyBatch));
        assert_eq!(
            tape.fit(&mut live, &[(&first, RATE), (&short, RATE)]),
            Err(Error::Dimensions)
        );
        assert!(
            tape.fit(&mut live, &[(&first, RATE), (&other, f64::NAN)])
                .is_err()
        );
        // Changing all the inputs, including the recording example, must
        // leave both the earlier batch and its optimizer history reusable.
        let saved = live.checkpoint()?;
        let steps = [(&other, RATE * 0.6), (&first, RATE), (&other, RATE * 0.2)];
        for _ in 0..2 {
            live.restore(&saved)?;
            peer.restore(&saved)?;
            let losses = tape.fit(&mut live, &steps)?;
            let expected = steps
                .iter()
                .map(|&(batch, rate)| peer.update_prepared_with_rate(batch, rate))
                .collect::<Result<Vec<_>, _>>()?;
            same_values(&losses, &expected);
            same_model(&live, &peer)?;
            let actual = tape.update(&mut live, &first, RATE)?;
            let expected = peer.update(&[&SOFT, &HARD])?;
            close(f64::from(actual), f64::from(expected));
            same_model(&live, &peer)?;
        }
    }
    Ok(())
}

#[test]
fn same_width_other_objective_and_failed_middle_update_leave_no_state() -> TestResult {
    let device = Device::cuda(0);
    let mut live = learner(&device, MeanSquaredError)?;
    let mut other = learner(&device, CrossEntropy)?;
    let mut peer = learner(&device, MeanSquaredError)?;
    let good = live.prepare(&[&SOFT, &HARD])?;
    let bad = live.prepare(&[&SOFT, &THIRD])?;
    let classes = other.prepare(&[&SOFT, &HARD])?;
    let mut tape = live.prepare_cuda_update(&good)?;
    assert_eq!(
        tape.update(&mut other, &classes, RATE),
        Err(Error::Dimensions)
    );
    // Same shapes and objective, different reduction mode. That part of
    // the forward computation belongs to the recording, not to its inputs.
    let plain = Mlp::from_weights(&live.model().export()?, &device)?;
    let mut other_layout = Supervised::new(plain, &device, MeanSquaredError, RATE)?;
    assert_eq!(
        tape.update(&mut other_layout, &good, RATE),
        Err(Error::Dimensions)
    );
    live.update(&[&HARD])?;
    peer.restore(&live.checkpoint()?)?;
    let before = live.model().export()?;
    assert_eq!(
        tape.fit(&mut live, &[(&good, RATE), (&bad, RATE), (&good, RATE)]),
        Err(Error::NonFiniteLoss)
    );
    assert_eq!(live.model().export()?, before);
    // A fresh recording on a separate optimizer must see the same next
    // gradient and update as the failed recording with warmed Adam moments.
    let mut fresh = peer.prepare_cuda_update(&good)?;
    for batch in [&good, &live.prepare(&[&HARD, &HARD])?] {
        let loss = tape.update(&mut live, batch, RATE)?;
        let expected = fresh.update(&mut peer, batch, RATE)?;
        assert_eq!(loss, expected);
        assert_eq!(live.model().export()?, peer.model().export()?);
    }
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn full_sequence_resumes_both_moments_from_the_first_update() -> TestResult {
    use crate::supervised::Sequence;

    let device = Device::cuda(0);
    for (objective, width) in [
        (MeanSquaredError, 1),
        (CrossEntropy, 2),
        (MeanSquaredError, 3),
        (CrossEntropy, 6),
    ] {
        let fit = learner(&device, objective)?;
        let initial = fit.model().export()?;
        let mut eager = learner(&device, objective)?;
        let data = (0..7)
            .map(|step| {
                let second = if step % 2 == 0 { &SOFT } else { &HARD };
                fit.prepare(&[&HARD, second])
            })
            .collect::<Result<Vec<_>, _>>()?;
        assert!(matches!(
            Sequence::record(&fit, &data, 4),
            Err(Error::Dimensions)
        ));
        let mut run = Sequence::record(&fit, &data, width)?;
        let expected = eager.fit_prepared(&data)?;
        let weights = eager.model().export()?;
        let rows = [SOFT.0.to_vec(), HARD.0.to_vec()];
        let scores = eager.predictor().predict(&rows)?;
        assert_eq!(fit.model().export()?, initial);
        drop(data);
        drop(fit);
        assert_eq!(run.finish(), Err(Error::Output));
        for _ in 0..2 {
            let mut actual = vec![run.start()?];
            assert_eq!(run.weights(), Err(Error::Output));
            assert_eq!(run.predict(&rows), Err(Error::Output));
            actual.extend(run.finish()?);
            same_values(&actual, &expected);
            assert_eq!(run.finish(), Err(Error::Output));
            let result = run.weights()?;
            same_values(&result.data, &weights.data);
            for (x, y) in run.predict(&rows)?.iter().zip(&scores) {
                same_values(x, y);
            }
        }
    }
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn full_sequence_hides_a_failed_suffix_and_rejects_it_again_after_reset() -> TestResult {
    use crate::supervised::Sequence;
    let fit = learner(&Device::cuda(0), MeanSquaredError)?;
    let initial = fit.model().export()?;
    let data = [
        fit.prepare(&[&SOFT, &HARD])?,
        fit.prepare(&[&SOFT, &THIRD])?,
        fit.prepare(&[&HARD, &SOFT])?,
    ];
    let mut run = Sequence::record(&fit, &data, 1)?;
    let mut one = Sequence::record(
        &fit,
        std::slice::from_ref(data.first().ok_or(Error::EmptyBatch)?),
        1,
    )?;
    for _ in 0..2 {
        assert_eq!(one.start()?, run.start()?);
        assert!(one.finish()?.is_empty());
        assert_ne!(one.weights()?, initial);
        assert_eq!(run.finish(), Err(Error::NonFiniteLoss));
        assert_eq!(run.weights(), Err(Error::Output));
        assert_eq!(run.finish(), Err(Error::Output));
        assert_eq!(fit.model().export()?, initial);
    }
    Ok(())
}

#[test]
fn recorded_joint_objectives_reject_a_different_split_and_replay_new_labels() -> TestResult {
    let device = Device::cuda(0);
    let make = |layout: &[(usize, Objective)]| {
        let model = learner(&device, MeanSquaredError)?.model().clone();
        Supervised::with_heads(model, &device, layout, RATE)
    };
    for heads in [
        &[(2, CrossEntropy), (1, MeanSquaredError)][..],
        &[(1, MeanSquaredError), (2, CrossEntropy)],
        &[
            (1, MeanSquaredError),
            (1, MeanSquaredError),
            (1, MeanSquaredError),
        ],
    ] {
        let mut fit = make(heads)?;
        let mut reference = make(heads)?;
        let first = fit.prepare(&[&HARD, &SOFT])?;
        let other = fit.prepare(&[&SOFT, &SOFT])?;
        let mut tape = fit.prepare_cuda_update(&first)?;
        let mut wrong = learner(&device, MeanSquaredError)?;
        let foreign = wrong.prepare(&[&HARD, &SOFT])?;
        assert_eq!(
            tape.update(&mut wrong, &foreign, RATE),
            Err(Error::Dimensions)
        );
        let actual = tape.fit(&mut fit, &[(&other, RATE), (&first, RATE)])?;
        let expected = reference.fit_prepared([&other, &first])?;
        same_values(&actual, &expected);
        same_model(&fit, &reference)?;
        #[cfg(feature = "profile-rolling")]
        {
            let fit = make(heads)?;
            let mut reference = make(heads)?;
            let data = [first, other, fit.prepare(&[&HARD, &HARD])?];
            let mut recorded = crate::supervised::Sequence::record(&fit, &data, 2)?;
            let mut losses = vec![recorded.start()?];
            losses.extend(recorded.finish()?);
            same_values(&losses, &reference.fit_prepared(&data)?);
            let got = recorded.weights()?;
            let want = reference.model().export()?;
            same_values(&got.data, &want.data);
        }
    }
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn packed_columns_refresh_features_and_labels_across_groups() -> TestResult {
    use crate::{_capture::gradient::Labelled, supervised::Sequence};
    let device = Device::cuda(0);
    for (objective, width) in [(CrossEntropy, 8), (MeanSquaredError, 3)] {
        let fit = learner(&device, objective)?;
        let mut eager = learner(&device, objective)?;
        // Change features alone, then labels alone. None of the three
        // groups can reuse the first pair of resident columns.
        let changed = (SOFT.0, HARD.1);
        let mut data = vec![fit.prepare(&[&SOFT, &HARD])?];
        for row in [&HARD, &changed, &SOFT] {
            for i in 0..width {
                let second = if i % 2 == 0 { &HARD } else { &SOFT };
                data.push(fit.prepare(&[row, second])?);
            }
        }
        let frames = fit.columns(&data[1..], width)?.ok_or(Error::Output)?;
        assert_eq!(frames.batches.slots.len(), 2);
        assert_eq!(frames.batches.sources.len(), 3);
        assert!(
            frames
                .batches
                .sources
                .iter()
                .all(|fields| fields.len() == 2)
        );
        drop(frames);
        let mut packed = Sequence::record_packed(&fit, &data, width)?;
        let expected = eager.fit_prepared(&data)?;
        let weights = eager.model().export()?;
        drop(data);
        drop(fit);
        for _ in 0..2 {
            let mut losses = vec![packed.start()?];
            losses.extend(packed.finish()?);
            same_values(&losses, &expected);
            same_values(&packed.weights()?.data, &weights.data);
        }
    }
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn packed_columns_reject_invalid_batches_and_hide_failed_updates() -> TestResult {
    use crate::supervised::Sequence;
    let device = Device::cuda(0);
    let fit = learner(&device, MeanSquaredError)?;
    let initial = fit.model().export()?;
    let mut data = (0..4)
        .map(|_| fit.prepare(&[&HARD, &SOFT]))
        .collect::<Result<Vec<_>, _>>()?;
    let foreign = learner(&device, CrossEntropy)?;
    for invalid in [foreign.prepare(&[&HARD, &SOFT])?, fit.prepare(&[&SOFT])?] {
        data.push(invalid);
        assert!(matches!(
            Sequence::record_packed(&fit, &data, 2),
            Err(Error::Dimensions)
        ));
        data.pop();
    }
    data.push(fit.prepare(&[&SOFT, &THIRD])?);
    let mut packed = Sequence::record_packed(&fit, &data, 2)?;
    for _ in 0..2 {
        packed.start()?;
        assert_eq!(packed.finish(), Err(Error::NonFiniteLoss));
        assert_eq!(packed.weights(), Err(Error::Output));
        assert_eq!(packed.finish(), Err(Error::Output));
        assert_eq!(fit.model().export()?, initial);
    }
    // A whole group with the same flat length would fit the column slots.
    // It must still fail the original matrix layout check before packing.
    for batch in data.iter_mut().skip(3) {
        let mut row = batch.data.single().ok_or(Error::Dimensions)?.clone();
        row.targets = row.targets.reshape([3, 2]);
        batch.data = fit.devices.prepare(2, |_, _| Ok(row.clone()))?;
    }
    assert!(matches!(
        Sequence::record_packed(&fit, &data, 2),
        Err(Error::Dimensions)
    ));
    Ok(())
}

#[cfg(feature = "profile-rolling")]
#[test]
fn fixed_replays_keep_private_labels_when_alternated() -> TestResult {
    use crate::supervised::Sequence;

    let device = Device::cuda(0);
    let make = |label: &Row| -> Result<_, Error> {
        let mut fit = learner(&device, CrossEntropy)?;
        let data = [
            fit.prepare(&[&SOFT, &HARD])?,
            fit.prepare(&[label, &HARD])?,
            fit.prepare(&[&SOFT, label])?,
        ];
        let run = Sequence::record_packed(&fit, &data, 2)?;
        let losses = fit.fit_prepared(&data)?;
        Ok((run, losses, fit.model().export()?.data))
    };
    let (mut hard, a, wa) = make(&HARD)?;
    let (mut soft, b, wb) = make(&SOFT)?;
    assert_ne!(wa, wb);
    for _ in 0..2 {
        let x = hard.start()?;
        let y = soft.start()?;
        let mut second = vec![y];
        second.extend(soft.finish()?);
        let mut first = vec![x];
        first.extend(hard.finish()?);
        same_values(&a, &first);
        same_values(&b, &second);
        same_values(&wa, &hard.weights()?.data);
        same_values(&wb, &soft.weights()?.data);
    }
    Ok(())
}
