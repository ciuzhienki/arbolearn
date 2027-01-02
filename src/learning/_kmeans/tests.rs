use crate::{
    learning::{FitError, KMeans, Learner, train_batches},
    rng::Rng,
};

fn close(actual: f64, expected: f64) {
    assert!((actual - expected).abs() < 1e-11, "{actual} vs {expected}");
}

#[test]
fn fit_counts_duplicates_and_separates_held_out_rows() -> Result<(), FitError> {
    let rows = [
        [0., -12.],
        [0., 8.],
        [6., -6.],
        [4., 12.],
        [2., -10.],
        [0., -12.],
    ];
    for seed in 0..8 {
        let model = KMeans::fit(&rows, 2, &mut Rng::new(seed))?;
        // Identify the groups by held-out predictions. Cluster IDs can vary with the seed.
        assert_eq!(model.clusters().len(), 2);
        for (sign, count) in [(-1., 4), (1., 2)] {
            let (id, loss) = model.predict([5., sign * 6.])?;
            let (other, other_loss) = model.predict([-2., sign * 7.])?;
            assert_eq!(id, other);
            close(loss, 25.);
            close(other_loss, 25.);
            let ([x, y], n) = model.clusters()[id];
            assert_eq!(n, count);
            close(x, 2.);
            close(y, sign * 10.);
        }
        let mut total = 0.;
        for row in rows {
            total += model.predict(row)?.1;
        }
        // Squared deviations sum to 8 + 8 + 0 + 32 below and 8 + 8 above.
        close(total, 64.);

        // Another pass at a fixed point doubles the counts while preserving both means.
        let mut online = KMeans::from_clusters(model.clusters().to_vec())?;
        close(online.update(&rows.each_ref())?, total / rows.len() as f64);
        for (&(old, n), &(new, m)) in model.clusters().iter().zip(online.clusters()) {
            assert_eq!(m, 2 * n);
            for (actual, expected) in new.into_iter().zip(old) {
                close(actual, expected);
            }
        }
    }
    Ok(())
}

#[test]
fn one_cluster_per_distinct_point_preserves_multiplicity() -> Result<(), FitError> {
    let rows = [[3.], [-2.], [3.], [5.], [-2.], [3.]];
    let mut rng = Rng::new(17);
    let model = KMeans::fit(&rows, 3, &mut rng)?;
    for (x, count) in [(3., 3), (-2., 2), (5., 1)] {
        let (id, loss) = model.predict([x])?;
        assert_eq!(model.clusters()[id].1, count);
        close(loss, 0.);
    }
    assert_eq!(
        KMeans::fit(&rows, 4, &mut rng).err(),
        Some(FitError::Dimensions)
    );
    Ok(())
}

#[test]
fn nearest_uses_squared_distance_and_breaks_ties_by_index() -> Result<(), FitError> {
    let mut model = KMeans::from_clusters(vec![([3., 4.], 0), ([0., 6.], 20)])?;
    assert_eq!(model.predict([0., 0.])?, (0, 25.));
    let midpoint = [1.5, 5.];
    assert_eq!(model.predict(midpoint)?, (0, 3.25));
    close(model.update(&[&midpoint])?, 3.25);
    assert_eq!(model.clusters(), &[(midpoint, 1), ([0., 6.], 20)]);
    Ok(())
}

#[test]
fn assignments_and_loss_use_the_centers_before_the_batch() -> Result<(), FitError> {
    let state = vec![([0.], 1), ([10.], 3), ([-50.], 9)];
    let mut model = KMeans::from_clusters(state.clone())?;
    let rows = [&[4.], &[5.5], &[10.5], &[12.]];
    close(model.update(&rows)?, (16. + 20.25 + 0.25 + 4.) / 4.);
    let clusters = model.clusters();
    assert_eq!(clusters[0], ([2.], 2));
    assert_eq!(clusters[1].1, 6);
    close(clusters[1].0[0], (3. * 10. + 5.5 + 10.5 + 12.) / 6.);
    assert_eq!(clusters[2], state[2]);

    // Splitting after 4 moves the boundary from 5 to 6, so 5.5 changes sides.
    let mut online = KMeans::from_clusters(state)?;
    close(online.update(&rows[..1])?, 16.);
    close(online.update(&rows[1..2])?, 12.25);
    assert_eq!(online.clusters()[0].1, 3);
    assert_eq!(online.clusters()[1], ([10.], 3));
    Ok(())
}

#[test]
fn a_snapshot_resumes_the_running_mean_across_a_short_last_batch() -> Result<(), FitError> {
    let rows = [[1.], [2.], [3.], [6.]];
    let mut model = KMeans::fit(&rows, 1, &mut Rng::new(9))?;
    close(model.update(&[&[4.], &[5.]])?, 2.5);
    let mut resumed = KMeans::from_clusters(model.clusters().to_vec())?;
    let next = [[7.], [-1.], [3.]];
    let size = 2.try_into().unwrap();
    let run = train_batches(&mut model, &next, size).collect::<Result<Vec<_>, _>>()?;
    let replay = train_batches(&mut resumed, &next, size).collect::<Result<Vec<_>, _>>()?;
    assert_eq!(run, replay);
    assert_eq!(model.clusters(), resumed.clusters());
    assert_eq!(run.len(), 2);
    close(run[0], (3.5_f64.powi(2) + 4.5_f64.powi(2)) / 2.);
    close(run[1], (27. / 8. - 3_f64).powi(2));
    assert_eq!(model.clusters()[0].1, 9);
    close(model.clusters()[0].0[0], 30. / 9.);
    Ok(())
}

#[test]
fn invalid_input_cannot_partially_update_the_model() -> Result<(), FitError> {
    let state = vec![([0.], 2), ([10.], 3)];
    let mut model = KMeans::from_clusters(state.clone())?;
    assert_eq!(model.update(&[]), Err(FitError::Empty));
    for bad in [f64::NAN, f64::INFINITY] {
        assert_eq!(model.predict([bad]), Err(FitError::NonFinite));
        assert_eq!(
            model.update(&[&[2.], &[9.], &[bad]]),
            Err(FitError::NonFinite)
        );
        assert_eq!(model.clusters(), state.as_slice());
        let fit = KMeans::fit(&[[0.], [bad]], 1, &mut Rng::new(1));
        assert_eq!(fit.err(), Some(FitError::NonFinite));
        let restored = KMeans::from_clusters(vec![([0.], 2), ([bad], 0)]);
        assert_eq!(restored.err(), Some(FitError::NonFinite));
    }
    Ok(())
}

#[test]
fn fitting_needs_rows_features_and_centers() {
    let mut rng = Rng::new(42);
    assert_eq!(
        KMeans::<1>::fit(&[], 1, &mut rng).err(),
        Some(FitError::Empty)
    );
    for error in [
        KMeans::fit(&[[]], 1, &mut rng).err(),
        KMeans::fit(&[[1.]], 0, &mut rng).err(),
        KMeans::from_clusters(vec![([], 0)]).err(),
    ] {
        assert_eq!(error, Some(FitError::Dimensions));
    }
    assert!(KMeans::<1>::from_clusters(vec![]).is_err());
}

#[test]
fn count_overflow_after_an_ordinary_assignment_does_not_commit() -> Result<(), FitError> {
    let snapshot = vec![([2.], 1), ([8.], u64::MAX)];
    let mut model = KMeans::from_clusters(snapshot.clone())?;
    assert_eq!(model.update(&[&[1.], &[9.]]), Err(FitError::Dimensions));
    assert_eq!(model.clusters(), snapshot.as_slice());
    Ok(())
}
