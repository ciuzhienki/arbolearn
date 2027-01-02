use super::*;
use arbolearn::rl::mdp::Branch;

fn policies() -> [Policy; 2] {
    [0, 1].map(|action| vec![Some(action), Some(0), None])
}

// Either take one immediately or take two payments, then terminate.
fn payments(first: f64, second: f64, discount: f64) -> Result<Mdp> {
    Ok(Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(1., 2, 1.)],
                vec![Branch {
                    discount,
                    ..Branch::new(1., 1, first)
                }],
            ],
            vec![vec![Branch::new(1., 2, second)], vec![]],
            vec![vec![], vec![]],
        ],
    )?)
}

#[test]
fn two_whole_models_can_agree_while_a_row_mixture_loses() -> Result<()> {
    let a = payments(0., 2., 1.)?;
    let b = payments(2., 0., 1.)?;
    let ab = payments(1., 1., 1.)?;
    let [s, l] = policies();
    let result = filter::compare([&a, &b], &ab, &s, &l)?;
    let [pooled, pair, robust] = result.guards;
    assert_eq!(pooled.policy, l);
    assert_eq!(pair.policy, l);
    assert_eq!(robust.policy, s);
    let mixed = payments(0., 0., 1.)?;
    assert_eq!(mixed.compare_policies(&s, &l, GAMMA, STEPS)?.change(), -1.);
    assert_eq!(result.error, 0.);
    Ok(())
}

#[test]
fn repeated_successors_share_their_discounted_continuation() -> Result<()> {
    let edge = |p, r, discount| Branch {
        discount,
        ..Branch::new(p, 1, r)
    };
    let task = |tail| {
        Mdp::new(
            0,
            vec![
                vec![
                    vec![edge(1., 0., 0.5)],
                    vec![edge(0.25, -2., 0.2), edge(0.75, 0.68, 0.6)],
                ],
                vec![vec![Branch::new(1., 2, tail)], vec![]],
                vec![vec![], vec![]],
            ],
        )
    };
    let (a, b, ab) = (task(-100.)?, task(100.)?, task(0.)?);
    let [s, l] = policies();
    let result = filter::compare([&a, &b], &ab, &s, &l)?;
    for guard in result.guards {
        assert_eq!(guard.policy, l);
        assert!(guard.work.slots > guard.work.rows);
    }
    for tail in [-100., -17., 0., 9., 100.] {
        let gain = task(tail)?.compare_policies(&s, &l, GAMMA, STEPS)?.change();
        assert!((gain - 0.01).abs() < EPS);
    }
    Ok(())
}

#[test]
fn task_discounts_and_early_termination_change_the_choice() -> Result<()> {
    let [s, l] = policies();
    for (discount, expected) in [(0., &s), (0.25, &s), (1., &l)] {
        let ab = payments(0., 2., discount)?;
        let checks = filter::compare([&ab, &ab], &ab, &s, &l)?;
        for guard in &checks.guards {
            assert_eq!(&guard.policy, expected);
        }
        let [pooled, pair, robust] = checks.guards;
        // S terminates after one step from either live state. One update,
        // one residual sweep and two action rows for the disagreement.
        assert_eq!(pooled.work.rows, 6);
        assert_eq!(pair.work.rows, 2 * pooled.work.rows);
        assert_eq!(robust.work.rows, 4 * (pooled.work.rows - 2) + 16);
    }
    Ok(())
}

#[test]
fn agreement_skips_all_additional_work_but_cannot_predict_a_missing_event() -> Result<()> {
    let [s, l] = policies();
    let model = payments(0., 2., 1.)?;
    let checks = filter::compare([&model, &model], &model, &s, &s)?;
    assert_eq!((checks.changed, checks.error), (0, 0.));
    for guard in checks.guards {
        assert_eq!(guard.policy, s);
        assert_eq!(guard.work, Work::default());
    }
    let checks = filter::compare([&model, &model], &model, &s, &l)?;
    let truth = payments(0., -2., 1.)?;
    for guard in checks.guards {
        assert_eq!(guard.policy, l);
        assert!(
            truth
                .compare_policies(&s, &guard.policy, GAMMA, STEPS)?
                .change()
                < 0.
        );
    }
    Ok(())
}

#[test]
fn historical_input_rejects_scores_bad_actions_and_wrong_sources() -> Result<()> {
    let model = payments(0., 2., 1.)?;
    let read = |line| Pair::read(line, Task::Lake, 1, "A", &model);
    let valid = read("Lake,1,A,2,3,00x,10x")?;
    valid.check(&model, 1)?;
    assert!(read("Lake,1,B,2,3,00x,10x").is_err());
    assert!(read("Lake,1,A,2,3,00x,10x,1.4").is_err());
    assert!(read("Lake,1,A,2,3,00x,11x")?.check(&model, 1).is_err());
    assert!(read("Lake,1,A,2,3,00x,100")?.check(&model, 1).is_err());
    Ok(())
}
