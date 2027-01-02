//! Keep adjacent prior weights distinguishable when the logs coincide.
use super::*;

fn bandit_with(q: [f64; 2], critics: [f64; 2]) -> Result<Table, Error> {
    let leaf = State {
        player: 0,
        chance: false,
        value: vec![0., 0.],
        actions: vec![None; 2],
    };
    let actions = q.into_iter().zip(critics).map(|(score, critic)| {
        Some(Edge {
            child: 1,
            prior: 1.,
            reward: vec![score, critic],
            discount: 0.,
        })
    });
    Table::new(&[
        State {
            actions: actions.collect(),
            ..leaf.clone()
        },
        leaf,
    ])
}

fn bandit(q: [f64; 2]) -> Result<Table, Error> {
    let c = 2_f64.powi(54);
    bandit_with(q, [-c, c])
}

#[test]
fn a_small_prior_can_balance_a_large_payoff_exactly() -> Result<(), Error> {
    let model = bandit_with([0.; 2], [-2_f64.powi(54), 2_f64.powi(154)])?;
    let roots = [Root::new(0)];
    let config = Config {
        budget: 2,
        ..config()
    };
    let mut forest = model.search_forest(&roots, config, 1)?;
    #[cfg(feature = "cuda")]
    let mut gpu = model.cuda(0).search_forest(&roots, config)?;
    let t = 2_f64.powi(500);
    let r = 2_f64.powi(-100);
    for x in [r.next_down(), r, r.next_up()] {
        let expected = forest.columns().prior_targets(&[0], &[1., x], 1., 1)?;
        if x == r {
            assert_eq!(expected.value, [0., 0.]);
        }
        let prior = [t, t * x];
        let got = forest.prior_targets(Rule::Visits, &prior, 1., 1)?;
        assert_eq!(got.policy, expected.policy);
        assert_eq!(got.value, expected.value);
        #[cfg(feature = "cuda")]
        {
            let actual = gpu.prior_targets(Rule::Visits, &prior, 1.)?;
            assert_eq!(actual.policy, expected.policy);
            assert_eq!(actual.value, expected.value);
        }
    }
    Ok(())
}

#[test]
fn adjacent_priors_keep_the_same_critic_under_rescaling() -> Result<(), Error> {
    let model = bandit([0., 0.])?;
    let roots = [Root::new(0)];
    for max_depth in [None, Some(1)] {
        let config = Config {
            budget: 2,
            max_depth,
            ..config()
        };
        let mut forest = model.search_forest(&roots, config, 1)?;
        #[cfg(feature = "cuda")]
        let mut gpu = model.cuda(0).search_forest(&roots, config)?;
        let reference = forest
            .columns()
            .prior_targets(&[0], &[1_f64.next_down(), 1.], 2., 1)?;
        assert!(reference.policy[0] < reference.policy[1]);
        assert_eq!(reference.value, [0., 1.]);
        for t in [2_f64.powi(-500), 2_f64.powi(500)] {
            let prior = [t.next_down(), t];
            for update in [PriorUpdate::new(2.), PriorUpdate::new(2.).with_max_kl(0.)] {
                let got = forest.prior_targets(Rule::Visits, &prior, update, 1)?;
                assert_eq!(got.policy, reference.policy);
                assert_eq!(got.value, reference.value);
                #[cfg(feature = "cuda")]
                {
                    let actual = gpu.prior_targets(Rule::Visits, &prior, update)?;
                    assert_eq!(actual.policy, reference.policy);
                    assert_eq!(actual.value, reference.value);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn a_competitive_low_score_can_leave_a_positive_overflowing_gap() -> Result<(), Error> {
    let model = bandit([-f64::MAX, f64::MAX])?;
    let roots = [Root::new(0)];
    let config = Config {
        budget: 2,
        max_depth: Some(1),
        ..config()
    };
    let mut forest = model.search_forest(&roots, config, 1)?;
    let raw = [2_f64.powi(500), 2_f64.powi(476)];
    let update = PriorUpdate::new(8. / f64::MAX);
    let expected = forest.columns().prior_targets(&[0], &raw, update, 1)?;
    assert!(expected.policy[1] > 0.3 && expected.policy[1] < 0.4);
    let got = forest.prior_targets(Rule::Visits, &raw, update, 1)?;
    assert_eq!(got.policy, expected.policy);
    assert_eq!(got.value, expected.value);
    #[cfg(feature = "cuda")]
    {
        let mut gpu = model.cuda(0).search_forest(&roots, config)?;
        close(
            &gpu.prior_targets(Rule::Visits, &raw, update)?.policy,
            &expected.policy,
        );
    }
    Ok(())
}
