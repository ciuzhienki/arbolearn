use super::*;
use arbolearn::{rl::mdp::Branch, utility::Backup};

#[test]
fn removing_covariance_makes_five_copies_look_independent() -> Result<()> {
    let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
    for estimate in [4., 8.] {
        let steps = (1..=LIMIT).map(|_| (Backup::identity(), estimate));
        fit.observe(fit.freeze().edges(steps)?, 0.)?;
    }
    let full = fit.freeze();
    let diagonal = moments::diagonal(&fit)?;
    assert_eq!(moments::components(&fit, &full), [6., 4., 0.]);
    assert!(diagonal.weights().all(|(_, w)| (w - 0.2).abs() < 1e-12));
    // Averaging all five forecasts cannot remove the shared variance.
    let [bias, within, across] = moments::components(&fit, &diagonal);
    assert!((bias - 6.).abs() < 1e-12);
    assert!((within - 0.8).abs() < 1e-12);
    assert!((across - 3.2).abs() < 1e-12);
    Ok(())
}

#[test]
fn opposing_errors_cancel_only_with_the_right_weights() -> Result<()> {
    let mut fit = ReturnFit::new(NonZeroUsize::try_from(LIMIT)?);
    for x in [-1., 1.] {
        let steps = (1..=LIMIT).map(|t| (Backup::identity(), if t == LIMIT { -x } else { x }));
        fit.observe(fit.freeze().edges(steps)?, 0.)?;
    }
    let [_, within, across] = moments::components(&fit, &fit.freeze());
    assert_eq!(within, 0.5);
    assert_eq!(across, -0.5);
    let [_, within, across] = moments::components(&fit, &moments::diagonal(&fit)?);
    assert!((within + across - 0.36).abs() < 1e-12);
    Ok(())
}

#[test]
fn terminal_reset_has_one_draw_and_no_bootstrap_in_every_arm() -> Result<()> {
    let task = Mdp::new(0, vec![vec![vec![Branch::new(1., 1, 1.)]], vec![vec![]]])?;
    let rows = trial("terminal", &task, &values(&task)?, 7, false)?;
    assert_eq!(rows.len(), 24);
    for row in rows {
        let fields = row.split(',');
        assert_eq!(fields.clone().count(), HEADER.split(',').count());
        for (key, value) in HEADER.split(',').zip(fields) {
            if key.ends_with("_mse") || key.ends_with("_leaves") || key.ends_with("_bias") {
                assert_eq!(value.parse::<f64>()?, 0.);
            }
            if matches!(
                key,
                "test_steps" | "single_steps" | "full_steps" | "diag_steps"
            ) {
                assert_eq!(value.parse::<usize>()?, TEST);
            }
        }
    }
    Ok(())
}

// Replay the largest observed loss against diagonal fitting on each task. Check the training and test rankings separately so that a better calibration score alone cannot erase a counterexample.
fn replay(task: Mdp, seed: u64, source: &str, critic: &str, train: usize) -> Result<[f64; 4]> {
    let prefix = format!("replay,{seed},{source},{critic},rollout,{train},");
    let rows = trial("replay", &task, &values(&task)?, seed, false)?;
    let row = rows
        .iter()
        .find(|row| row.starts_with(&prefix))
        .ok_or("missing condition")?;
    let read = |key: &str| -> Result<f64> {
        let (_, x) = HEADER
            .split(',')
            .zip(row.split(','))
            .find(|(k, _)| *k == key)
            .ok_or("missing result")?;
        Ok(x.parse()?)
    };
    let training = |plan: &str| -> Result<f64> {
        Ok(read(&format!("{plan}_bias"))?.powi(2)
            + read(&format!("{plan}_diagonal"))?
            + read(&format!("{plan}_cross"))?)
    };
    assert!(training("full")? < training("diag")?);
    Ok([
        read("one_mse")?,
        read("single_mse")?,
        read("full_mse")?,
        read("diag_mse")?,
    ])
}

#[test]
fn sparse_rewards_can_hide_a_good_first_prediction_even_after_512_paths() -> Result<()> {
    let [one, single, full, diag] = replay(
        FrozenLake::default().model()?,
        9_113_001,
        "real",
        "exact",
        512,
    )?;
    assert!(one < diag && diag < full && full < single);
    Ok(())
}

#[test]
fn cliff_calibration_can_prefer_too_much_short_horizon_bias() -> Result<()> {
    let [one, single, full, diag] = replay(
        CliffWalking::slippery().model()?,
        9_114_062,
        "real",
        "zero",
        32,
    )?;
    assert!(diag < single && single < full && full < one);
    Ok(())
}

#[test]
fn a_fitted_inventory_model_can_make_the_long_path_look_too_good() -> Result<()> {
    let [one, single, full, diag] = replay(inventory::model()?, 9_115_007, "hybrid", "fitted", 32)?;
    assert!(one < diag && diag < full && full < single);
    Ok(())
}
