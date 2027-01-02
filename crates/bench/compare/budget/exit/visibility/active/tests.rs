use super::*;

#[test]
fn credit_pays_only_for_work_after_a_shared_prefix() -> Result<()> {
    let mut states = Vec::new();
    for i in 0..5 {
        states.push(vec![vec![Branch::new(1., i + 1, 0.)], vec![]])
    }
    states.push(vec![
        vec![Branch::new(1., 6, 0.)],
        vec![Branch::new(1., 6, 1.)],
    ]);
    states.push(vec![vec![], vec![]]);
    let mdp = Mdp::new(0, states)?;
    let policy = |choice| {
        vec![
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(0),
            Some(choice),
            None,
        ]
    };
    let (a, b) = (policy(0), policy(1));
    let input = Comparison {
        policies: [&a, &b],
        model: &mdp,
        critic: &[0.; 7],
        payments: false,
    };
    let (values, ledger, _) = input.estimate(7, &|s, a, n| observe(&mdp, s, a, n, false))?;
    assert!(ledger.hits > 0);
    assert_eq!(ledger.model, 4 * ledger.hits);
    assert_eq!(ledger.suffix, 2 * ledger.hits);
    for x in values.iter().take(7) {
        assert_eq!(*x, ledger.hits as f64 / N as f64);
    }
    let same = Comparison {
        policies: [&a, &a],
        ..input
    };
    let (_, _, size) = same.estimate(7, &|_, _, _| Err("unexpected call".into()))?;
    assert_eq!(size, 0);
    Ok(())
}

#[test]
fn the_model_payment_residual_has_zero_conditional_mean() -> Result<()> {
    let mdp = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, 0.25)]]])?;
    let p = vec![Some(0)];
    let input = Comparison {
        policies: [&p, &p],
        model: &mdp,
        critic: &[2.5],
        payments: true,
    };
    let x = input.reference(0, 0, Noise { seed: 0, pay: 0.1 }, GAMMA)?;
    let y = input.reference(0, 0, Noise { seed: 0, pay: 0.8 }, GAMMA)?;
    assert_eq!(x, 0.75);
    assert_eq!(y, -0.25);
    assert_eq!(x + 3. * y, 0.);
    Ok(())
}

// Replay the two largest losses among switches on raw ties in the continuation panels. Freezing the policies lets future searches make other choices.
#[test]
fn the_paid_correction_can_turn_a_tie_into_a_harmful_switch() -> Result<()> {
    let decode = |s: &str| {
        s.chars()
            .map(|c| c.to_digit(10).map(|a| a as usize))
            .collect::<Policy>()
    };
    for (seed, x, y, estimate, delta) in [
        (
            9_040_224,
            "1111111211110011111111130000000000013xxxxxxxxxxx",
            "1111111211110000000000030000000000013xxxxxxxxxxx",
            0.006_017_811_190_380_899,
            -0.029_753_619_873_448_045,
        ),
        (
            9_041_053,
            "2121211211130111111111120000000000013xxxxxxxxxxx",
            "2121211202130002120101120000000000013xxxxxxxxxxx",
            0.006_204_878_897_330_15,
            -0.026_930_504_609_193_662,
        ),
    ] {
        let (scenario, a, b) = sample(Task::Cliff, seed)?;
        let model = scenario.model(&a.pooled(&b))?;
        let critic = crate::tasks::solve(&scenario.model(&b)?)?;
        let (left, right) = (decode(x), decode(y));
        let world = &scenario.task;
        let plan = Comparison {
            policies: [&left, &right],
            model: &model,
            critic: &critic,
            payments: false,
        };
        let (scores, _, _) = plan.estimate(stream(Task::Cliff, seed, 1), &|s, a, z| {
            observe(world, s, a, z, false)
        })?;
        assert_eq!(scores[0], 0.);
        assert!((scores[3] - estimate).abs() < 1e-9);
        assert!(scores[6] < 0.);
        assert!((score(world, &right)? - score(world, &left)? - delta).abs() < 1e-9);
        for policy in [&left, &right] {
            assert_eq!(support(world, policy)?, (-1., -1., true));
        }
    }
    Ok(())
}
