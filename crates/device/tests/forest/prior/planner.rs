//! Search and estimator views of the masked prior.

use super::*;

#[test]
fn planner_conditions_the_unperturbed_prior_after_each_root_mask() -> Result<(), Error> {
    use arbolearn::rl::{
        ActionEvaluator, ActionQuery, Discrete, Policy,
        planning::{Play, TreePlanner},
    };
    use arbolearn::rng::Rng;
    use arbolearn_device::{Edge, ForestPlanner, State};

    let terminal = State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![None; 3],
    };
    let row = |p: [f64; 3]| State {
        actions: p
            .into_iter()
            .enumerate()
            .map(|(a, prior)| {
                Some(Edge {
                    child: 2,
                    prior,
                    reward: vec![a as f64],
                    discount: 1.,
                })
            })
            .collect(),
        ..terminal.clone()
    };
    let model = Table::new(&[row([1., 0., 0.]), row([1., 2., 1.]), terminal])?;
    let small = model.to_f32()?;
    let cfg = Config {
        budget: 17,
        gumbel_scale: 2.,
        ..config()
    };
    let check = |planner: TreePlanner<ForestPlanner<'_, f64>>| -> Result<(), Error> {
        let mut planner = planner.with_prior(0.);
        planner.inner.play = Play::Mode;
        let obs = [
            Discrete::new(1, [2, 0, 1]),
            Discrete::new(0, [2, 1]),
            Discrete::new(1, [0, 2]),
            Discrete::new(0, [0, 2, 1]),
        ];
        let queries = obs
            .iter()
            .map(|o| ActionQuery {
                observation: o,
                action: o.actions.first(),
                seed: 42,
            })
            .collect::<Vec<_>>();
        // Halving skips zero priors when an unmasked positive one remains.
        let mut missing = obs
            .iter()
            .map(|o| ActionQuery {
                observation: o,
                action: None,
                seed: 42,
            })
            .collect::<Vec<_>>();
        missing[3].action = Some(&1);
        assert_eq!(
            planner.evaluate_actions(&missing).err(),
            Some(Error::Root { row: 3 })
        );
        let estimates = planner.evaluate_actions(&queries)?;
        let mut planner = planner.with_tree_policy(arbolearn::root::TreeReadout::regularized(
            PriorUpdate::new(0.),
        ));
        assert_eq!(planner.evaluate_actions(&queries)?, estimates);
        let expected = [
            [(0, 0.25), (1, 0.5), (2, 0.25)].to_vec(),
            vec![(1, 0.5), (2, 0.5)],
            vec![(0, 0.5), (2, 0.5)],
            vec![(0, 1.)],
        ];
        for ((o, q), p) in obs.iter().zip(estimates).zip(expected) {
            let mut rng = Rng::new(42);
            let step = planner.act(o, &mut rng)?;
            assert_eq!(step.info.policy, p);
            assert_eq!(step.info.value, Some(q.value));
            assert_eq!(q.q, o.actions[0] as f64);
            assert_eq!(
                Some(q.probability),
                step.info
                    .probability_of(Selection::Sample, |&a| a == o.actions[0])
            );
        }
        let beta = 3_f64.ln() * 0.5;
        let soft = PriorUpdate::new(beta).with_value(PriorValue::Soft);
        let mut planner = planner.with_tree_policy(arbolearn::root::TreeReadout::regularized(soft));
        let priced = planner
            .evaluate_action_costs(&queries)?
            .into_rows()
            .collect::<Vec<_>>();
        let v = 2_f64.ln() / beta;
        let fee = 1.5 - v;
        close(&[priced[2].0.value, priced[2].0.probability], &[v, 0.25]);
        assert!(priced[3].1.is_zero());
        for (o, (row, cost)) in obs.iter().zip(&priced) {
            let (decision, price) = planner.act_with_cost(o, &mut Rng::new(42))?;
            assert_eq!(price, *cost);
            assert_eq!(decision.info.value, Some(row.value));
        }
        missing[3].action = None;
        for ((row, cost), (with_action, expected)) in planner
            .evaluate_action_costs(&missing)?
            .into_rows()
            .zip(&priced)
        {
            assert_eq!(row.value, with_action.value);
            assert_eq!(cost, *expected);
        }
        assert!((priced[2].1.apply(0.).unwrap() + fee).abs() < 1e-12);
        let rows = [arbolearn::rl::Transition {
            observation: obs[2].clone(),
            action: 0,
            info: 0.25,
            next: arbolearn::rl::Step::terminal(obs[0].clone(), 0.),
        }];
        let state = arbolearn::rl::returns::reanalyze_vtrace(
            &rows,
            &mut planner,
            arbolearn::rl::returns::TraceConfig {
                seed: 42,
                ..Default::default()
            },
            |&p| p,
        )
        .unwrap();
        close(&[state[0].target, state[0].advantage], &[-fee, -1.5]);
        let mut rng = Rng::new(51);
        assert!(planner.act(&Discrete::new(1, [8]), &mut rng).is_err());
        assert_eq!(rng, Rng::new(51));
        Ok(())
    };
    check(model.tree_planner(cfg, TreePolicy::PREDICTED, 2))?;
    check(small.tree_planner(cfg, TreePolicy::PREDICTED, 2))?;
    #[cfg(feature = "cuda")]
    {
        check(model.cuda(0).tree_planner(cfg, TreePolicy::PREDICTED))?;
        check(small.cuda(0).tree_planner(cfg, TreePolicy::PREDICTED))?;
    }
    Ok(())
}

#[test]
fn regularized_root_queries_project_the_transfer_on_both_players() -> Result<(), Error> {
    use arbolearn::rl::{ActionEvaluator, ActionQuery, Discrete, Policy};
    use arbolearn::rng::Rng;
    let model = table(false);
    let observed = Discrete::new(1, [2, 0, 1, 3]);
    let queries = [Some(&0), Some(&1), Some(&2), Some(&3), None].map(|action| ActionQuery {
        observation: &observed,
        seed: 192,
        action,
    });
    for update in [
        PriorUpdate::new(1.),
        PriorUpdate::reverse_kl(5.).with_max_kl(0.025),
    ] {
        let update = update.with_value(PriorValue::Transfer);
        let check = |mut planner: arbolearn_device::Planner<'_>| -> Result<(), Error> {
            let (decision, actor_cost) = planner.act_with_cost(&observed, &mut Rng::new(192))?;
            let batch: arbolearn::rl::PolicyBatch<ActionEstimate<GeneralSum<2>>> =
                planner.evaluate_action_costs(&queries)?;
            let rows = batch.into_rows().collect::<Vec<_>>();
            let price = rows[0].1;
            assert_eq!(actor_cost, price);
            assert_eq!(price.actor(), Some(1));
            assert!(price.is_transfer() && price.units().0 > 0.);
            let mut raw = [0.; 2];
            for ((v, c), q) in rows.iter().zip(&queries) {
                assert_eq!(price, *c);
                assert_eq!(decision.info.policy_value, v.value.0);
                if let Some(&a) = q.action {
                    assert_eq!(
                        Some(v.probability),
                        Selection::Sample.probability(decision.info.improved.iter().copied(), a)
                    );
                    assert_eq!(v.q.0, RETURNS[a]);
                    for (sum, x) in raw.iter_mut().zip(v.q.0) {
                        *sum += decision.info.improved[a] * x;
                    }
                }
            }
            close(
                &price.apply(GeneralSum(raw)).unwrap().0,
                &decision.info.policy_value,
            );
            for p in 0..2 {
                let mut projected = planner.for_player(p);
                let plain = projected.evaluate_actions(&queries)?;
                let scalar = projected.evaluate_action_costs(&queries)?;
                for (i, (v, cost)) in scalar.into_rows().enumerate() {
                    assert_eq!(v, plain[i]);
                    assert_eq!(v.value, rows[i].0.value.0[p]);
                    assert_eq!(cost, price.for_player(2, p).unwrap());
                    assert_eq!(cost.apply(raw[p]).unwrap(), v.value);
                }
            }
            Ok(())
        };
        check(model.planner(config()).with_rule(update))?;
        check(model.to_f32()?.planner(config()).with_rule(update))?;
        #[cfg(feature = "cuda")]
        check(model.cuda(0).planner(config()).with_rule(update))?;
    }
    Ok(())
}
