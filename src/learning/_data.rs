//! Slices, iterators, and borrowed mini-batches. Learners own any device buffers.

use super::Learner;
use crate::{
    rng::Rng,
    root::{Branch, BranchSamples, Error},
    utility::Utility,
};
use std::num::NonZeroUsize;

/// Shuffle independent rows once and return (training, held out) references. Use [`super::grouped_folds`] when rows share observations. No row is cloned. An empty partition returns `None` without drawing.
///
/// Split trajectories or groups **before** generating correlated windows. Use a chronological split for prediction across a time boundary.
pub fn split<'a, T>(
    rows: &'a [T],
    held_out: usize,
    rng: &mut Rng,
) -> Option<(Vec<&'a T>, Vec<&'a T>)> {
    if held_out == 0 || held_out >= rows.len() {
        return None;
    }
    let mut train: Vec<_> = rows.iter().collect();
    rng.shuffle(&mut train);
    let test = train.split_off(train.len() - held_out);
    Some((train, test))
}

/// Update on consecutive batches, including a short final batch. Reuse one buffer of references. The learner sees only nonempty batches. Iteration stops at the first error, leaving later input unread. The failing batch has already been consumed. Previous updates stay committed. Weight batch means by their row counts when computing a mean for the full epoch.
///
/// The iterator is lazy. Consume its reports to perform the updates. To change order between epochs, shuffle a training split or use [`super::EpochOrder`].
///
/// ```
/// use arbolearn::learning::train_batches;
/// let mut learner = |rows: &[&u32]| Ok::<_, ()>(rows.iter().copied().sum::<u32>());
/// let mut batches = train_batches(&mut learner, &[1, 2, 3], 2.try_into().unwrap());
/// assert_eq!(batches.next(), Some(Ok(3)));
/// assert_eq!(batches.next(), Some(Ok(3)));
/// assert_eq!(batches.next(), None);
/// ```
pub fn train_batches<'a, T: ?Sized + 'a, L: Learner<T> + ?Sized>(
    learner: &mut L,
    rows: impl IntoIterator<Item = &'a T>,
    size: NonZeroUsize,
) -> impl Iterator<Item = Result<L::Report, L::Error>> {
    batches(rows, size, |batch| learner.update(batch))
}

fn batches<'a, T: ?Sized + 'a, R, E>(
    rows: impl IntoIterator<Item = &'a T>,
    size: NonZeroUsize,
    mut apply: impl FnMut(&[&'a T]) -> Result<R, E>,
) -> impl Iterator<Item = Result<R, E>> {
    let mut rows = rows.into_iter();
    let mut batch = Vec::new();
    let mut done = false;
    std::iter::from_fn(move || {
        if done {
            return None;
        }
        batch.clear();
        batch.extend(rows.by_ref().take(size.get()));
        done = batch.len() < size.get();
        if batch.is_empty() {
            return None;
        }
        let report = apply(&batch);
        done |= report.is_err();
        Some(report)
    })
}

/// Evaluate a frozen model on one observation per row. Returns the same [`Branch`] as a one-step search with these observed returns. Each row has equal weight, including rows in a short final batch. For a loss, supply its negative when the next decision maximizes the score.
///
/// The score can also compare several objectives via [`crate::utility::GeneralSum`]. Visits count observations. Correlated rows do not become independent trials.
///
/// ```
/// use arbolearn::{learning::evaluate, root::{Error, Rule}};
/// let validation = [2_f64, 4., 6.];
/// let forecasts = [0_f64, 4.];
/// let results = forecasts.iter().map(|model| {
///     evaluate(model, validation, |&x, y| Ok::<_, Error>(-(x - y).abs()))
/// }).collect::<Result<Vec<_>, _>>()?;
/// assert_eq!(results[1].visits, 3);
/// assert_eq!(Rule::GREEDY.targets(0, results)?.policy[1].1, 1.);
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Stops on a scoring error or non-finite coordinate. Rejects empty data and counts exceeding `u64::MAX`.
pub fn evaluate<M: ?Sized, R, U: Utility, E: From<Error>>(
    model: &M,
    rows: impl IntoIterator<Item = R>,
    mut score: impl FnMut(&M, R) -> Result<U, E>,
) -> Result<Branch<&M, U>, E> {
    let mut sample = BranchSamples::new();
    for row in rows {
        sample.observe(score(model, row)?)?;
    }
    Ok(sample.branch(model)?)
}

/// Evaluate a frozen predictor on bounded batches. Like [`evaluate`], this gives every row one visit and equal weight, even in the last short batch. Only prediction is batched. Return one output per input, in the same order. The scoring function sees the original row and a borrowed prediction. The output can be a vector, an array, or a dense buffer that yields slices when borrowed.
///
/// This uses the same borrowed batch buffer as [`train_batches`]. Neither the model nor the rows need to be cloned. Input can include labels, hidden state, or other data that should stay out of the predictor.
///
/// ```
/// use arbolearn::learning::evaluate_batches;
/// use arbolearn::root::Error;
/// let rows = [(1., 2.), (2., 4.), (3., 9.)];
/// let value = evaluate_batches(
///     &2., &rows, 2.try_into().unwrap(),
///     |&slope, batch| Ok::<_, Error>(
///         batch.iter().map(|row| row.0 * slope).collect::<Vec<f64>>()
///     ),
///     |row, &prediction| Ok(-(row.1 - prediction).powi(2)),
/// )?;
/// assert_eq!((value.visits, value.value), (3, -3.));
/// # Ok::<(), Error>(())
/// ```
///
/// # Errors
///
/// Reports [`Error::Dimensions`] for too few or too many predictions and the same errors as [`evaluate`] for invalid scores or counts. Any error stops iteration before reading the next batch. If the output count is unknown, scoring may have started on the failing batch.
pub fn evaluate_batches<
    'a,
    'm,
    T: ?Sized + 'a,
    M: ?Sized,
    P,
    Y: ?Sized,
    U: Utility,
    E: From<Error>,
>(
    model: &'m M,
    rows: impl IntoIterator<Item = &'a T>,
    size: NonZeroUsize,
    mut predict: impl FnMut(&M, &[&'a T]) -> Result<P, E>,
    mut score: impl FnMut(&'a T, &Y) -> Result<U, E>,
) -> Result<Branch<&'m M, U>, E>
where
    for<'p> &'p P: IntoIterator<Item = &'p Y>,
{
    let mut sample = BranchSamples::new();
    for result in batches(rows, size, |batch| {
        let output = predict(model, batch)?;
        let mut predictions = (&output).into_iter();
        let (min, max) = predictions.size_hint();
        if min > batch.len() || max.is_some_and(|max| max < batch.len()) {
            return Err(E::from(Error::Dimensions));
        }
        for &row in batch {
            let prediction = predictions.next().ok_or(Error::Dimensions)?;
            sample.observe(score(row, prediction)?)?;
        }
        if predictions.next().is_some() {
            return Err(E::from(Error::Dimensions));
        }
        Ok(())
    }) {
        result?;
    }
    Ok(sample.branch(model)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fitted_models_report_the_same_errors_for_rows_and_batches()
    -> Result<(), crate::learning::FitError> {
        use crate::learning::{FitError, KMeans};
        let model = KMeans::from_clusters(vec![([2.], 1)])?;
        for rows in [&[[1.], [2.], [4.]][..], &[], &[[f64::NAN]]] {
            let single = evaluate(&model, rows, |m, &x| m.predict(x).map(|(_, d)| d));
            let batch = evaluate_batches(
                &model,
                rows,
                2.try_into().unwrap(),
                |m, xs| {
                    xs.iter()
                        .map(|&&x| m.predict(x))
                        .collect::<Result<Vec<_>, _>>()
                },
                |_, &(_, d)| Ok(d),
            );
            assert_eq!(batch, single);
            match rows.len() {
                0 => assert_eq!(single, Err(FitError::Empty)),
                1 => assert_eq!(single, Err(FitError::NonFinite)),
                _ => assert_eq!(single?.value, 5. / 3.),
            }
        }
        Ok(())
    }

    #[test]
    fn shuffle_preserves_row_identity_and_rejects_empty_folds_without_draws() {
        struct Item(usize);
        let rows: [Item; 13] = std::array::from_fn(Item);
        let mut rng = Rng::new(17);
        for size in [0, rows.len(), usize::MAX] {
            assert!(split(&rows, size, &mut rng).is_none());
        }
        let (train, test) = split(&rows, 4, &mut rng).unwrap();
        assert_eq!((train.len(), test.len()), (9, 4));
        let mut expected: Vec<_> = (0..rows.len()).collect();
        Rng::new(17).shuffle(&mut expected);
        for (row, index) in train.into_iter().chain(test).zip(expected) {
            assert_eq!(row.0, index);
            assert!(std::ptr::eq(row, rows.get(index).unwrap()));
        }
    }

    #[test]
    fn batches_borrow_variable_length_sequences_including_empty_rows() {
        let rows: [&[f64]; 3] = [&[1., 2.], &[], &[3., 4., 5.]];
        let mut count = |batch: &[&[f64]]| {
            let items = batch.iter().map(|row| row.len()).sum::<usize>();
            Ok::<_, ()>((batch.len(), items))
        };
        let reports: Vec<_> = train_batches(&mut count, rows, 2.try_into().unwrap()).collect();
        assert_eq!(reports, [Ok((2, 2)), Ok((1, 3))]);
    }

    #[test]
    fn early_failure_leaves_the_rest_of_an_online_stream_unread() {
        let data = [0, 1, 2, 3, 4, 5, 6];
        let mut rows = data.iter();
        let mut learner = |batch: &[&i32]| {
            if batch.contains(&&4) {
                Err(())
            } else {
                Ok(batch.len())
            }
        };
        let reports: Vec<_> =
            train_batches(&mut learner, &mut rows, 3.try_into().unwrap()).collect();
        assert_eq!(reports, [Ok(3), Err(())]);
        assert_eq!(rows.next(), Some(&6));
        assert_eq!(
            train_batches(&mut learner, std::iter::empty::<&i32>(), NonZeroUsize::MAX).count(),
            0
        );
    }

    #[test]
    fn frozen_predictions_use_row_weights_and_preserve_metrics() -> Result<(), Error> {
        use crate::utility::GeneralSum;
        let rows = [(1., 2.), (2., 4.), (3., 9.)];
        let score = |&(x, y): &(f64, f64), &prediction: &f64| {
            Ok::<_, Error>(GeneralSum([-(y - prediction).powi(2), x]))
        };
        let model: &dyn Fn(f64) -> f64 = &|x| 2. * x;
        let expected = evaluate(model, &rows, |predict, row| score(row, &predict(row.0)))?;
        assert_eq!((expected.visits, expected.value.0), (3, [-3., 2.]));
        assert!(std::ptr::eq(expected.action, model));
        for size in [1, 2, 3, usize::MAX] {
            let mut calls = Vec::new();
            let result = evaluate_batches(
                model,
                &rows,
                size.try_into().unwrap(),
                |predict, batch| {
                    calls.push(batch.len());
                    Ok(batch.iter().map(|row| predict(row.0)).collect::<Vec<_>>())
                },
                score,
            )?;
            assert_eq!(calls, rows.chunks(size).map(<[_]>::len).collect::<Vec<_>>());
            assert_eq!(
                (result.visits, result.value),
                (expected.visits, expected.value)
            );
            assert!(std::ptr::eq(result.action, model));
        }
        Ok(())
    }

    #[test]
    fn invalid_batched_predictions_never_consume_the_next_batch() {
        let size = NonZeroUsize::new(2).unwrap();
        let values = [0., 1., 2., 3., 4.];
        let evaluate_stream = |outputs: Result<Vec<f64>, Error>| {
            let mut stream = values.iter();
            let result = evaluate_batches(
                &values,
                &mut stream,
                size,
                |_, _| outputs.clone(),
                |_, &y| {
                    if y < 0. {
                        Err(Error::InvalidRule)
                    } else {
                        Ok(y)
                    }
                },
            );
            (result.unwrap_err(), stream.next().copied())
        };
        for bad in [vec![], vec![-1.], vec![-1., 0., 1.]] {
            assert_eq!(evaluate_stream(Ok(bad)), (Error::Dimensions, Some(2.)));
        }
        assert_eq!(
            evaluate_stream(Err(Error::NoDecision)),
            (Error::NoDecision, Some(2.))
        );
        assert_eq!(
            evaluate_stream(Ok(vec![0., -1.])),
            (Error::InvalidRule, Some(2.))
        );
        assert_eq!(
            evaluate_stream(Ok(vec![f64::NAN, 0.])),
            (Error::NonFinite, Some(2.))
        );
        let predict = |_: &(), _: &[&f64]| Ok::<_, Error>([1., 2.]);
        assert_eq!(
            evaluate_batches(&(), &values, size, predict, |_, &x| Ok(x)),
            Err(Error::Dimensions)
        );
        assert_eq!(
            evaluate_batches(&(), &[], size, predict, |_, &x| Ok(x)),
            Err(Error::NoVisits)
        );
    }

    #[test]
    fn predictions_with_an_unknown_count_are_checked_in_both_directions() {
        struct Output([Option<f64>; 3]);
        impl<'a> IntoIterator for &'a Output {
            type Item = &'a f64;
            type IntoIter = std::iter::Flatten<std::slice::Iter<'a, Option<f64>>>;
            fn into_iter(self) -> Self::IntoIter {
                self.0.iter().flatten()
            }
        }
        let run = |last, mid| {
            evaluate_batches(
                &(),
                &[1., 2.],
                2.try_into().unwrap(),
                |_, _| Ok::<_, Error>(Output([Some(1.), mid, last])),
                |x, y| Ok(x - y),
            )
        };
        assert_eq!(run(None, None), Err(Error::Dimensions));
        assert_eq!(run(Some(3.), Some(2.)), Err(Error::Dimensions));
        assert_eq!(run(Some(2.), None).unwrap().value, 0.);
    }

    #[test]
    fn one_step_selection_accepts_batched_unlabeled_predictions()
    -> Result<(), Box<dyn std::error::Error>> {
        use crate::{learning::KMeans, root::Rule};
        let models = [
            KMeans::from_clusters(vec![([0.], 2)])?,
            KMeans::from_clusters(vec![([-2.], 1), ([2.], 1)])?,
        ];
        let mut branches = Vec::new();
        for model in &models {
            branches.push(evaluate_batches(
                model,
                &[[-1.], [1.], [2.]],
                2.try_into()?,
                |m, rows| -> Result<Vec<_>, Box<dyn std::error::Error>> {
                    rows.iter().map(|&&x| Ok(m.predict(x)?)).collect()
                },
                |_, (_, distance)| Ok(-distance),
            )?);
        }
        assert_eq!(branches[0].value, -2.);
        assert_eq!(branches[1].value, -2. / 3.);
        let target = Rule::GREEDY.targets(0, branches)?;
        assert_eq!(target.policy[1].1, 1.);
        assert!(std::ptr::eq(target.policy[1].0, &models[1]));
        Ok(())
    }

    #[test]
    fn evaluation_pools_observations_before_averaging() -> Result<(), Error> {
        let mse = |&x: &f64, y: f64| Ok::<_, Error>((x - y).powi(2));
        let model = 0.;
        let result = evaluate(
            &model,
            [[0., 0.].as_slice(), &[3.]].into_iter().flatten().copied(),
            mse,
        )?;
        assert_eq!((result.value, result.visits), (3., 3));
        assert!(std::ptr::eq(result.action, &model));
        assert_eq!(evaluate(&model, [], mse), Err(Error::NoVisits));
        assert_eq!(evaluate(&model, [f64::NAN], mse), Err(Error::NonFinite));
        Ok(())
    }
}
