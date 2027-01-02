//! Multiple groups must preserve moments without keeping a target model.
use super::*;
use crate::planning::profile::Student;

fn sample<M: Snapshot>(
    agent: &PolicyValue<M>,
    separate: bool,
) -> Result<Vec<PreparedBatch>, Error> {
    (0..6)
        .map(|i| targets(agent, 7, i, separate, separate.then_some(0.375)))
        .collect()
}

fn close(x: &[f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (i, (x, y)) in x.iter().zip(y).enumerate() {
        assert!(
            (x - y).abs() < 2e-5 * (1. + y.abs()),
            "slot {i}, {x} vs {y}"
        );
    }
}

#[test]
fn recording_search_labels_keeps_no_caller_state_or_stale_moments() -> Result<(), Error> {
    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Ok(());
    }
    for (width, separate) in [(1, false), (2, true), (3, false), (6, false), (6, true)] {
        let model = Mlp::new(18, 7, 5, &device, 5)?;
        let before = model.export()?;
        let mut eager = PolicyValue::indexed(model.snapshot(&device)?, 2, &device, 0.002)?;
        let agent = PolicyValue::indexed(model, 2, &device, 0.002)?;
        let batches = sample(&agent, separate)?;
        let mut run = Student::<Mlp>::record(&agent, &batches, width)?;
        assert_eq!(run.weights(), Err(Error::Output));
        let expected = eager.fit_prepared(&batches)?;
        let weights =
            |x: crate::MlpWeights| x.data.into_iter().map(|v| v as f32).collect::<Vec<_>>();
        for _ in 0..2 {
            close(&run.fit()?, &expected);
            close(&weights(run.weights()?), &weights(eager.model().export()?));
        }
        assert_eq!(agent.model().export()?, before);
        // A fresh fit is independent of the original learner and inputs.
        drop(batches);
        drop(agent);
        close(&run.fit()?, &expected);
    }
    Ok(())
}

#[test]
fn recorded_residual_groups_continue_adam_across_parameter_chunks() -> Result<(), Error> {
    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Ok(());
    }
    // Five parameters, including three convolution filters. An automatic
    // flush after four would miss the recorded schedule for the stem.
    let model = residual(&device)?;
    let before = model.export()?;
    let mut eager = PolicyValue::indexed(model.snapshot(&device)?, 2, &device, 0.002)?;
    let mut partial = PolicyValue::indexed(model.snapshot(&device)?, 2, &device, 0.002)?;
    let agent = PolicyValue::indexed(model, 2, &device, 0.002)?;
    let batches = sample(&agent, true)?;
    let expected = eager.fit_prepared(&batches)?;
    let mut checkpoints = Vec::new();
    let (groups, remainder) = batches.as_chunks::<2>();
    assert!(remainder.is_empty());
    for group in groups {
        let losses = partial.fit_prepared(group)?;
        checkpoints.push((losses, partial.model().export()?));
    }
    let mut run = Student::<ResidualNet>::record(&agent, &batches, 2)?;
    let deferred = run.fit()?;
    let end = run.weights()?;
    close(&deferred, &expected);
    close(&end, &eager.model().export()?);

    let mut reference = checkpoints.iter();
    let mut traced = Vec::new();
    run.trace(|step, losses, weights| -> Result<(), Error> {
        let (group, model) = reference.next().ok_or(Error::Output)?;
        close(losses, group);
        close(weights, model);
        traced.extend_from_slice(losses);
        assert_eq!(step, traced.len());
        if step == batches.len() {
            close(weights, &end);
        }
        Ok(())
    })?;
    assert!(reference.next().is_none());
    close(&traced, &deferred);
    close(&run.weights()?, &end);

    // A failed consumer cannot expose an incomplete model as the final one.
    let mut stopped = 0;
    let abort = run.trace(|step, _, _| {
        stopped = step;
        if step == 4 {
            Err(Error::Output)
        } else {
            Ok(())
        }
    });
    assert_eq!((abort, stopped), (Err(Error::Output), 4));
    assert_eq!(run.weights(), Err(Error::Output));
    close(&run.fit()?, &deferred);
    close(&run.weights()?, &end);
    assert_eq!(agent.model().export()?, before);
    Ok(())
}

#[test]
fn student_validates_every_batch_before_recording() -> Result<(), Error> {
    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Ok(());
    }
    let agent = PolicyValue::indexed(Mlp::new(18, 7, 5, &device, 5)?, 2, &device, 0.002)?;
    let mut batches = sample(&agent, true)?;
    assert!(matches!(
        Student::<Mlp>::record(&agent, &[], 1),
        Err(Error::EmptyBatch)
    ));
    for width in [0, 4, usize::MAX] {
        assert!(matches!(
            Student::<Mlp>::record(&agent, &batches, width),
            Err(Error::Dimensions)
        ));
    }
    for batch in [
        targets(&agent, 7, 0, false, None)?,
        targets(&agent, 6, 0, true, Some(0.375))?,
        targets(&agent, 7, 0, true, Some(0.125))?,
    ] {
        *batches.last_mut().ok_or(Error::Output)? = batch;
        assert!(matches!(
            Student::<Mlp>::record(&agent, &batches, 2),
            Err(Error::Dimensions)
        ));
    }
    Ok(())
}

#[test]
fn all_parameter_chunks_share_a_mid_group_target_refresh() -> Result<(), Error> {
    use crate::_capture::groups::{Batches, Groups};
    use burn::module::Module;

    let device = Device::cuda(0);
    if !eager_cuda(&device) {
        return Ok(());
    }
    let mut eager = PolicyValue::indexed(residual(&device)?, 2, &device, 0.002)?;
    let batches = sample(&eager, false)?;
    let first = batches
        .first()
        .and_then(|b| b.data.single())
        .ok_or(Error::Dimensions)?;
    let views = [private(first, &device), private(first, &device)];
    let mut slots = Vec::new();
    for view in &views {
        slots.extend(inputs(view)?);
    }
    let mut sources = Vec::new();
    for pair in batches.as_chunks::<2>().0 {
        let mut src = Vec::new();
        for b in pair {
            src.extend(inputs(b.data.single().ok_or(Error::Dimensions)?)?);
        }
        sources.push(src);
    }
    // The learner attaches autograd. The constructor alone returns an
    // inference model, which may only serve as a bootstrap here.
    let online = eager.model();
    let frozen = online.valid();
    // SAFETY: slots retain the fresh views and all computations use
    // the sealed residual loss. No model alias escapes the capture.
    let mut run = unsafe {
        Groups::record(
            &device,
            online,
            Some(&frozen),
            0.002,
            Batches {
                width: 2,
                slots,
                sources,
            },
            |step| ((), step == 5),
            |i, current, _| views.get(i).ok_or(Error::Dimensions)?.clone().loss(current),
        )?
    };
    let mut losses = eager.fit_prepared(batches.iter().take(5))?;
    let checkpoint = eager.model().export()?;
    losses.push(eager.update_prepared(batches.last().ok_or(Error::Output)?)?);
    let last = eager.model().export()?;
    assert_ne!(checkpoint, last);
    for deferred in [false, true] {
        if deferred {
            run.defer_losses()?;
        }
        close(&run.fit(|(), loss| loss)?, &losses);
        close(&run.weights()?, &last);
        close(&run.target_weights()?, &checkpoint);
    }
    Ok(())
}
