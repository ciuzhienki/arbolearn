//! Validate the owner against ordinary updates and independent checkpoints.
use super::*;
use crate::_capture::groups::sequence::resume::Session;
use burn_pack::{DType, Reader};

fn history(a: &Supervised<Mlp>, b: &Supervised<Mlp>) -> TestResult {
    same_model(a, b)?;
    let [a, b] = [
        Reader::from_bytes(a.optimizer.into_bytes()?)?,
        Reader::from_bytes(b.optimizer.into_bytes()?)?,
    ];
    assert_eq!(a.scalars(), b.scalars());
    assert_eq!(a.metadata(), b.metadata());
    let [a, b] = [a.into_tensors()?, b.into_tensors()?].map(|mut items| {
        items.sort_by(|x, y| x.name.cmp(&y.name));
        items
    });
    // First and second moments for each matrix and each bias.
    assert_eq!((a.len(), b.len()), (8, 8));
    for (a, b) in a.into_iter().zip(b) {
        let (n, t, s, id, x) = a.into_parts()?;
        let (m, u, d, other, y) = b.into_parts()?;
        assert!(matches!(t, DType::F32 | DType::Flex32));
        assert_eq!((n, t, s, id), (m, u, d, other));
        let values = |bytes: &[u8]| {
            let (words, rest) = bytes.as_chunks::<4>();
            assert!(rest.is_empty());
            words
                .iter()
                .copied()
                .map(f32::from_le_bytes)
                .collect::<Vec<_>>()
        };
        same_values(&values(&x), &values(&y));
    }
    Ok(())
}

#[test]
fn resume_from_ordinary_adam_and_resume_without_the_recording() -> TestResult {
    let d = Device::cuda(0);
    for (objective, width, groups) in [(CrossEntropy, 2, 1), (MeanSquaredError, 3, 2)] {
        let mut peer = learner(&d, objective)?;
        // The second regression group changes both recorded input columns.
        let samples = [(SOFT.0, HARD.1), SOFT, HARD, (HARD.0, SOFT.1), HARD, SOFT];
        let rows = samples.get(..width * groups).ok_or(Error::Dimensions)?;
        if groups > 1 {
            assert!(
                rows.iter()
                    .zip(rows.iter().skip(width))
                    .any(|(a, b)| a.0 != b.0 && a.1 != b.1),
                "replay must refresh both features and labels"
            );
        }
        let data: Vec<_> = rows
            .iter()
            .map(|row| peer.prepare(&[row, &SOFT]))
            .collect::<Result<_, _>>()?;
        let first = data.first().ok_or(Error::EmptyBatch)?;
        let mut live = learner(&d, objective)?;
        assert!(Session::new(&mut live, &data, width).is_err());
        same_model(&live, &peer)?;
        peer.fit_prepared([first, first, first])?;
        live.restore(&peer.checkpoint()?)?;
        history(&live, &peer)?;
        let frozen = live.predictor();
        let before = frozen.predict(&[SOFT.0, HARD.0])?;
        let mut session = Session::new(&mut live, &data, width)?;
        let mut step = 3;
        for i in 0..groups + 1 {
            let index = i % groups;
            let rates: Vec<_> = (0..width).map(|j| RATE / (step + j) as f64).collect();
            let observed = session.advance(index, &rates)?;
            let inputs = data
                .chunks_exact(width)
                .nth(index)
                .ok_or(Error::Dimensions)?;
            let expected = inputs
                .iter()
                .zip(rates)
                .map(|(row, rate)| peer.update_prepared_with_rate(row, rate))
                .collect::<Result<Vec<_>, _>>()?;
            same_values(&observed, &expected);
            step += width;
            assert_eq!(session.clock(), step);
            history(session.learner(), &peer)?;
        }
        let order = [groups - 1, 0];
        let rates: Vec<_> = (0..2 * width).map(|i| RATE / (step + i) as f64).collect();
        let observed = session.transaction(&order, &rates)?;
        let expected = order
            .into_iter()
            .flat_map(|group| data.iter().skip(group * width).take(width))
            .zip(rates)
            .map(|(row, rate)| peer.update_prepared_with_rate(row, rate))
            .collect::<Result<Vec<_>, _>>()?;
        same_values(&observed, &expected);
        assert_eq!(session.clock(), step + 2 * width);
        history(session.learner(), &peer)?;
        if groups > 1 {
            // Reorder and reuse the same slots. The latest committed Adam
            // time must drive both recorded schedules.
            for selected in [order, [0, 0]] {
                let observed = session.window(&selected, &[RATE; 6])?;
                let expected = peer.fit_prepared(
                    selected
                        .into_iter()
                        .flat_map(|group| data.iter().skip(group * width).take(width)),
                )?;
                same_values(&observed, &expected);
                history(session.learner(), &peer)?;
            }
        }
        drop(session);
        assert_eq!(before, frozen.predict(&[SOFT.0, HARD.0])?);
        let mut restored = learner(&d, objective)?;
        restored.restore(&Checkpoint::from_bytes(live.checkpoint()?.to_bytes()?)?)?;
        let expected = peer.update_prepared(first)?;
        for fit in [&mut live, &mut restored] {
            close(fit.update_prepared(first)?.into(), expected.into());
            history(fit, &peer)?;
        }
    }
    Ok(())
}

#[test]
fn a_partial_group_cannot_publish_earlier_steps() -> TestResult {
    let device = Device::cuda(0);
    let mut reference = learner(&device, MeanSquaredError)?;
    let mut live = learner(&device, MeanSquaredError)?;
    let data = [&HARD, &SOFT, &SOFT, &THIRD]
        .map(|row| reference.prepare(&[row, &HARD]))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let first = data.first().ok_or(Error::EmptyBatch)?;
    reference.update_prepared(first)?;
    live.restore(&reference.checkpoint()?)?;
    let mut session = Session::new(&mut live, &data, 2)?;
    let valid = &[RATE; 2];
    for pass in 0..2 {
        assert_eq!(session.transaction(&[], &[]), Err(Error::Dimensions));
        assert_eq!(session.advance(2, valid), Err(Error::Dimensions));
        assert_eq!(session.advance(0, &[RATE]), Err(Error::Dimensions));
        assert!(session.advance(0, &[RATE, f64::NAN]).is_err());
        assert_eq!(session.advance(1, valid), Err(Error::NonFiniteLoss));
        assert_eq!(
            session.transaction(&[0, 1], &[RATE; 4]),
            Err(Error::NonFiniteLoss)
        );
        assert_eq!(
            session.transaction(&[0, 2], &[RATE; 4]),
            Err(Error::Dimensions)
        );
        for invalid in [[0, 1], [1, 0]] {
            assert_eq!(
                session.window(&invalid, &[RATE; 4]),
                Err(Error::NonFiniteLoss)
            );
            history(session.learner(), &reference)?;
        }
        assert_eq!(session.window(&[0, 2], &[RATE; 4]), Err(Error::Dimensions));
        assert_eq!(session.window(&[0], &[RATE; 2]), Err(Error::Dimensions));
        assert_eq!(
            session.window(&[0, 0, 0], &[RATE; 6]),
            Err(Error::Dimensions)
        );
        // All graph replays succeed. Force the error during optimizer installation.
        for parameter in 1..=4 {
            assert_eq!(
                session.try_transaction(&[0, 0], &[RATE; 4], parameter),
                Err(Error::Output)
            );
            history(session.learner(), &reference)?;
        }
        assert_eq!(session.clock(), 1 + 2 * pass);
        history(session.learner(), &reference)?;
        let losses = session.advance(0, valid)?;
        let expected = reference.fit_prepared(data.iter().take(2))?;
        same_values(&losses, &expected);
        history(session.learner(), &reference)?;
    }
    assert_eq!(
        session.try_transaction(&[0, 0], &[RATE; 4], 4),
        Err(Error::Output)
    );
    drop(session);
    close(
        live.update_prepared(first)?.into(),
        reference.update_prepared(first)?.into(),
    );
    history(&live, &reference)?;
    Ok(())
}

#[test]
fn two_sessions_from_one_checkpoint_recover_independently() -> TestResult {
    let device = Device::cuda(0);
    let make = || learner(&device, MeanSquaredError);
    let mut left = make()?;
    let prefix = left.prepare(&[&HARD, &SOFT])?;
    left.update_prepared(&prefix)?;
    let start = left.checkpoint()?;
    let (mut right, mut a, mut b) = (make()?, make()?, make()?);
    // Both recordings have the same parameter IDs but different groups and clocks.
    for fit in [&mut right, &mut a, &mut b] {
        fit.restore(&start)?;
    }
    let x = [&HARD, &SOFT, &HARD, &THIRD]
        .map(|row| left.prepare(&[row, &SOFT]))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let y = [&SOFT, &HARD, &HARD, &SOFT, &SOFT, &HARD]
        .map(|row| right.prepare(&[&HARD, row]))
        .into_iter()
        .collect::<Result<Vec<_>, _>>()?;
    let mut first = Session::new(&mut a, &x, 2)?;
    let mut second = Session::new(&mut b, &y, 3)?;
    assert_eq!(first.window(&[0, 1], &[RATE; 4]), Err(Error::NonFiniteLoss));
    same_values(
        &second.window(&[0, 1], &[RATE; 6])?,
        &right.fit_prepared(&y)?,
    );
    assert_eq!((first.clock(), second.clock()), (1, 7));
    history(first.learner(), &left)?;
    history(second.learner(), &right)?;

    // A failure while installing the second optimizer cannot affect the first retry.
    assert_eq!(
        second.try_transaction(&[1, 0], &[RATE; 6], 4),
        Err(Error::Output)
    );
    let retry = first.window(&[0, 0], &[RATE; 4])?;
    let expected = left.fit_prepared(x.iter().take(2).cycle().take(4))?;
    same_values(&retry, &expected);
    assert_eq!((first.clock(), second.clock()), (5, 7));
    history(first.learner(), &left)?;
    history(second.learner(), &right)?;

    // Returning one learner to ordinary updates must leave the other recording usable.
    drop(first);
    close(
        a.update_prepared(&prefix)?.into(),
        left.update_prepared(&prefix)?.into(),
    );
    let more = second.window(&[1, 0], &[RATE; 6])?;
    let expected = right.fit_prepared(y.chunks_exact(3).rev().flatten())?;
    same_values(&more, &expected);
    assert_eq!(second.clock(), 13);
    drop(second);
    history(&a, &left)?;
    history(&b, &right)
}

#[test]
fn windows_resume_after_two_root_cleanup_intervals() -> TestResult {
    let device = Device::cuda(0);
    let mut reference = learner(&device, CrossEntropy)?;
    let data = [
        reference.prepare(&[&SOFT, &HARD])?,
        reference.prepare(&[&HARD, &HARD])?,
    ];
    let first = data.first().ok_or(Error::EmptyBatch)?;
    reference.update_prepared(first)?;
    let mut live = learner(&device, CrossEntropy)?;
    live.restore(&reference.checkpoint()?)?;

    // Eager backward would collect roots during the experiment. Finish all
    // reference updates before recording. Keep only six weight snapshots.
    let mut oracle = Vec::with_capacity(129);
    for n in 1..=129 {
        let losses = reference.fit_prepared(&data)?;
        let weights = matches!(n, 63..=65 | 127..=129)
            .then(|| reference.model().export())
            .transpose()?;
        oracle.push((losses, weights));
    }

    // Four parameter tensors per publication reach the 256-root interval
    // at windows 64 and 128, independent of the number of steps per window.
    let mut session = Session::new(&mut live, &data, 1)?;
    for (i, (expected, weights)) in oracle.into_iter().enumerate() {
        let observed = session.window(&[0, 1], &[RATE; 2])?;
        same_values(&observed, &expected);
        assert_eq!(session.clock(), 1 + 2 * (i + 1));
        if let Some(snapshot) = weights {
            same_values(&session.learner().model().export()?.data, &snapshot.data);
        }
    }
    drop(session);
    history(&live, &reference)?;
    close(
        live.update_prepared(first)?.into(),
        reference.update_prepared(first)?.into(),
    );
    history(&live, &reference)
}
