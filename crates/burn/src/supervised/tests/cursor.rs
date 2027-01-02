use super::*;
use arbolearn::{
    learning::{BatchCursor, EpochOrder},
    rng::Rng,
};
use std::num::NonZeroUsize;

#[test]
fn retrying_a_resumed_short_tail_preserves_adam_schedule_and_next_shuffle() -> TestResult {
    let rows: [Row; 5] = [
        HARD,
        SOFT,
        (THIRD.0, [1., 0., -1.]),
        ([0.5, 0.25], [0., -1., 2.]),
        ([-0.25, 1.], [2., 1., 0.]),
    ];
    let gather = |ids: &[usize]| {
        ids.iter()
            .map(|&i| rows.get(i).ok_or(Error::Dimensions))
            .collect::<Result<Vec<_>, _>>()
    };
    let rate = |step: u64| RATE / (step + 1) as f64;
    let size = NonZeroUsize::new(2).ok_or(Error::Dimensions)?;
    let device = default_device();
    let mut reference = learner(&device, MeanSquaredError)?;
    let mut fit = learner(&device, MeanSquaredError)?;
    let mut rng = Rng::new(91);
    let mut cursor = EpochOrder::flat(rows.len())?
        .cursor(rng.clone())
        .ok_or(Error::EmptyBatch)?;

    // The uninterrupted reference shuffles and chunks independently.
    let mut order = EpochOrder::flat(rows.len())?;
    let mut completed = 0;
    for _ in 0..2 {
        for expected in order.shuffle(&mut rng).chunks(size.get()) {
            if completed == 2 {
                assert_eq!(expected.len(), 1);
                let state = cursor.state();
                let checkpoint = Checkpoint::from_bytes(fit.checkpoint()?.to_bytes()?)?;
                fit = learner(&device, MeanSquaredError)?;
                fit.restore(&checkpoint)?;
                cursor = BatchCursor::from_state(&state).ok_or(Error::Dimensions)?;
                same_model(&fit, &reference)?;

                // Corrupt only the target, then retry the same row and rate.
                let before = fit.model().export()?;
                let lr = rate(cursor.batches());
                let rejected = cursor.try_step(size, |ids| {
                    assert_eq!(ids, expected);
                    let x = gather(ids)?.first().ok_or(Error::EmptyBatch)?.0;
                    fit.update_with_rate(&[&(x, THIRD.1)], lr)
                });
                assert_eq!(rejected, Err(Error::NonFiniteLoss));
                assert_eq!(cursor.state(), state);
                assert_eq!(fit.model().export()?, before);
            }

            assert_eq!(cursor.batches(), completed);
            let lr = rate(cursor.batches());
            let loss = cursor.try_step(size, |ids| {
                assert_eq!(ids, expected);
                fit.update_with_rate(&gather(ids)?, lr)
            })?;
            let want = reference.update_with_rate(&gather(expected)?, rate(completed))?;
            close(f64::from(loss), f64::from(want));
            same_model(&fit, &reference)?;
            completed += 1;
        }
    }
    assert_eq!((cursor.epochs(), cursor.batches()), (2, 6));
    Ok(())
}
