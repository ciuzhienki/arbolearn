use super::super::super::audit;
use super::*;

fn close(a: f64, b: f64) {
    assert!((a - b).abs() < 1e-10, "{a} != {b}");
}

#[test]
fn a_terminal_side_and_its_partner_share_the_same_slip_and_clock() -> Result<()> {
    let actions = |a| vec![Some(a), Some(0), None];
    let world = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 1, 2.), Branch::new(0.75, 2, 0.)],
                vec![Branch::new(0.25, 2, 2.), Branch::new(0.75, 1, 0.)],
            ],
            vec![vec![Branch::new(1., 2, 1.)], vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let (a, b) = (actions(0), actions(1));
    // Both see the same immediate reward. Only one will pay on step two.
    let first = moments::estimate(&world, [&a, &b], false, 1)?;
    close(first.action, 1.);
    close(first.reward, 0.);
    close(first.variance(), 0.);
    for (pair, sign) in [([&a, &b], 1.), ([&b, &a], -1.)] {
        let result = moments::estimate(&world, pair, false, 3)?;
        let mean = sign * (0.75 - 0.25) * GAMMA;
        close(result.mean, mean);
        close(result.variance(), GAMMA - mean * mean);
        close(result.reward, GAMMA);
        close(result.steps, 2. + GAMMA);
    }
    let same = moments::estimate(&world, [&a, &a], false, 3)?;
    close(same.action, 0.);
    close(same.reward, 0.);
    close(same.variance(), 0.);
    Ok(())
}

#[test]
fn a_single_shared_uniform_can_distinguish_two_payment_rates() -> Result<()> {
    let world = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 0.)], vec![Branch::new(1., 2, 0.)]],
            vec![vec![Branch::new(1., 1, 0.25)], vec![]],
            vec![vec![Branch::new(1., 2, 0.75)], vec![]],
        ],
    )?;
    let a = vec![Some(0), Some(0), Some(0)];
    let b = vec![Some(1), Some(0), Some(0)];
    let result = moments::estimate(&world, [&a, &b], true, STEPS)?;
    let mean = 0.5 * GAMMA / (1. - GAMMA);
    close(result.mean, mean);
    close(result.reward, mean / (1. + mean));
    close(result.variance(), mean + mean * mean);
    close(result.steps, 2. / (1. - GAMMA));
    Ok(())
}

#[test]
fn the_replay_keeps_the_original_schedule_and_refreshes_only_dynamics() -> Result<()> {
    for (task, seed, trust) in [
        (Task::Lake, 9_030_005, 1.184_797_606_342_615),
        (Task::Cliff, 9_030_003, 1.423_262_749_100_071_8),
        (Task::Contracts, 9_030_017, 2.487_458_910_958_645_6),
    ] {
        let p = replay::decide(task, seed, trust)?.finish()?;
        let (mut scenario, a, b) = sample(task, seed)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let reference = plan(&fit, CAP)?;
        assert_eq!(p.more, reference.policy);
        assert_eq!(
            p.common_rows() + p.more_rows.iter().sum::<usize>(),
            reference.work.recurrent_rows
        );
        let fresh = scenario.observe()?;
        let updated = scenario.model(&a.pooled(&b).pooled(&fresh))?;
        let mut model = Measured::new(FiniteModel::with_policy(
            &updated,
            GAMMA,
            &fit.critic,
            &fit.priors,
        )?);
        // Check the restarted 16-visit read on the 128-visit schedule separately.
        for (s, &choice) in p.fresh.iter().enumerate() {
            let legal = updated.legal(s).ok_or("missing state")?;
            if legal.len() > 1 {
                let mut tree =
                    audit::begin(&mut model, s, legal.len(), audit::schedule(CAP), None)?;
                audit::advance(&mut tree, &mut model, 16)?;
                assert_eq!(choice, tree.outcome().played_action());
            }
        }
        let identical = matched(&p, &p);
        assert_eq!(identical, p.frozen.jobs);
    }
    Ok(())
}
