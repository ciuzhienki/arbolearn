use super::*;

fn edge(next: usize, reward: f64) -> Vec<Branch> {
    vec![Branch::new(1., next, reward)]
}

fn first(model: &Mdp) -> Result<Setup> {
    // Every tie uses the smallest legal action.
    prepare(model, &vec![vec![1.; model.actions()]; model.states()])
}

#[test]
fn permanent_payments_ignore_the_critic_after_the_first_update() -> Result<()> {
    let model = Mdp::new(
        0,
        vec![
            vec![edge(1, 0.), edge(2, 0.)],
            vec![edge(1, 0.75), vec![]],
            vec![edge(2, 0.25), vec![]],
        ],
    )?;
    let setup = first(&model)?;
    assert_eq!((setup.roots, setup.live, setup.legal_rows), (1, 3, 4));
    assert_eq!((setup.bound, setup.reserved), (10, 10));
    let long = vec![Some(1), Some(0), Some(0)];
    let critic = [0., -20., 20.];
    let (selected, check) = revise(&model, &setup, &long, &critic)?;
    assert_eq!(check.select(&model, &long, &critic)?, long);
    assert_eq!(check.jacobi(&model, &long, &critic)?, long);
    assert_eq!(selected, setup.prior);
    assert_eq!(selected, check.full(&model, &long)?);
    assert_eq!((check.work.rows(), check.work.slots()), (8, 8));
    assert_eq!((check.work.loops, check.work.max_self), (2, GAMMA));
    Ok(())
}

#[test]
fn repeated_outcomes_keep_their_own_rewards_and_discounts() -> Result<()> {
    let mut partial = Branch::new(0.25, 0, 2.);
    partial.discount = 0.5;
    let mut stop = Branch::new(0.25, 0, 4.);
    stop.discount = 0.;
    let mut leave = Branch::new(0.25, 1, 3.);
    leave.discount = 0.75;
    let distribution = vec![partial, Branch::new(0.25, 0, -1.), stop, leave];
    let model = Mdp::new(0, vec![vec![distribution], vec![edge(1, 1.)]])?;
    let w = 0.25 * GAMMA * 1.5;
    let b = 0.25 * (2. - 1. + 4. + 3. + GAMMA * 0.75 * 8.);
    for boundary in [-100., 100.] {
        let mut values = [boundary, 8.];
        let mut work = Work::default();
        let x = first_exit(&model, 0, 0, &mut values, &mut work)?;
        assert_eq!(values, [boundary, 8.]);
        assert!((x - b / (1. - w)).abs() < 1e-12);
        assert!((model.action_value(0, 0, GAMMA, &[x, 8.])? - x).abs() < 1e-12);
        assert_eq!((work.target_slots, work.loops), (4, 1));
    }
    Ok(())
}

#[test]
fn duplicate_successors_share_work_and_zero_discount_does_not_open_a_row() -> Result<()> {
    let mut stop = Branch::new(0.25, 3, 0.);
    stop.discount = 0.;
    let repeated = Branch::new(0.5, 1, 0.);
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![repeated, repeated],
                vec![repeated, Branch::new(0.25, 2, 0.), stop],
            ],
            vec![edge(2, 0.), vec![]],
            vec![vec![], vec![]],
            vec![edge(3, 1.), vec![]],
        ],
    )?;
    let long = vec![Some(1), Some(0), None, Some(0)];
    let critic = [0., 1., 7., 4.];
    let (selected, check) = revise(&model, &first(&model)?, &long, &critic)?;
    assert_eq!(check.targets, [1]);
    assert_eq!((check.work.rows(), check.work.slots()), (6, 12));
    assert_eq!(check.work.loops, 0);
    assert_eq!(selected, check.jacobi(&model, &long, &critic)?);
    assert_eq!(selected, long);
    Ok(())
}

#[test]
fn every_comparison_uses_the_original_incumbent() -> Result<()> {
    let model = Mdp::new(
        0,
        vec![
            vec![edge(1, 0.), edge(2, 0.5)],
            vec![edge(2, 2.), edge(2, 0.)],
            vec![vec![], vec![]],
        ],
    )?;
    let long = vec![Some(1), Some(1), None];
    let setup = first(&model)?;
    let (selected, check) = revise(&model, &setup, &long, &[0.; 3])?;
    assert_eq!(check.work.differ, 2);
    assert_eq!(selected, [Some(1), Some(0), None]);
    let (unchanged, empty) = revise(&model, &setup, &setup.prior, &[0.; 3])?;
    assert_eq!(unchanged, setup.prior);
    assert_eq!((empty.work.rows(), empty.work.slots()), (0, 0));
    Ok(())
}

#[test]
fn an_overoptimistic_exit_can_still_make_the_policy_worse() -> Result<()> {
    let next = vec![Branch::new(0.5, 1, 0.), Branch::new(0.5, 2, 0.)];
    let model = Mdp::new(
        0,
        vec![
            vec![edge(1, 0.), edge(3, 1.)],
            vec![next, vec![]],
            vec![edge(3, 0.), vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let long = vec![Some(1), Some(0), Some(0), None];
    let (selected, check) = revise(&model, &first(&model)?, &long, &[0., 0., 10., 0.])?;
    assert_eq!(check.full(&model, &long)?, long);
    assert_eq!(score(&model, &long)?, 1.);
    assert_eq!(score(&model, &selected)?, 0.);
    Ok(())
}

#[test]
fn reject_a_reservation_that_would_consume_the_whole_budget() -> Result<()> {
    let many = vec![Branch::new(1. / 32., 0, 1.); 32];
    let model = Mdp::new(0, vec![vec![many, edge(0, 1.)]])?;
    assert!(first(&model).is_err());
    Ok(())
}

// Replay only the archived moves, so a future planner is free to avoid the
// original mistake. The compact strings use the same encoding as exit-cases.csv.
fn witness(
    task: Task,
    seed: u64,
    baseline: &str,
    changes: &[(usize, usize)],
    gain: f64,
) -> Result<(Mdp, Policy, Policy)> {
    let (scenario, a, b) = sample(task, seed)?;
    let before: Policy = baseline
        .chars()
        .map(|c| c.to_digit(10).map(|d| d as usize))
        .collect();
    assert_eq!(moves(&before)?, baseline);
    let mut after = before.clone();
    for &(state, action) in changes {
        let slot = after.get_mut(state).ok_or("missing archived state")?;
        assert_ne!(*slot, Some(action));
        *slot = Some(action);
    }
    let delta = score(&scenario.task, &after)? - score(&scenario.task, &before)?;
    assert!((gain - delta).abs() < 1e-9, "{task:?} {seed}: {delta}");
    Ok((scenario.model(&a.pooled(&b))?, before, after))
}

#[test]
fn the_fitted_continuation_favored_every_cliff_change_that_lost_as_a_group() -> Result<()> {
    let changes = [(17, 1), (21, 2), (24, 1)];
    let (model, long, revised) = witness(
        Task::Cliff,
        9_020_230,
        "0201111111110001000011210000000000013xxxxxxxxxxx",
        &changes,
        -0.005_613_778_792,
    )?;
    let values = model.evaluate_policy(&long, GAMMA, STEPS - 1)?;
    for (state, _) in changes {
        let q = |policy: &[Option<usize>]| -> Result<f64> {
            Ok(model.action_value(state, incumbent(policy, state)?, GAMMA, &values)?)
        };
        assert!(q(&revised)? > q(&long)?);
    }
    Ok(())
}

#[test]
fn separate_losses_from_local_updates_continued_self_transitions_and_fewer_visits() -> Result<()> {
    // L128 to X128, even though J and X agreed.
    witness(
        Task::Lake,
        9_021_147,
        "03030x0x311xx21x",
        &[(2, 1), (8, 1)],
        -0.020_958_591_912,
    )?;
    // J128 to X128. More accurate evaluation of the fitted law can hurt.
    witness(
        Task::Lake,
        9_021_029,
        "03030x0x310xx21x",
        &[(9, 2)],
        -0.016_942_523_129,
    )?;
    witness(
        Task::Contracts,
        9_021_040,
        "600000000",
        &[(0, 7)],
        -2.013_314_616_004,
    )?;
    // L128 to Lr. On this fit Lr and the prior already agree.
    witness(
        Task::Contracts,
        9_021_214,
        "300000000",
        &[(0, 1)],
        -1.018_144_580_367,
    )?;
    Ok(())
}
