use super::*;
use crate::rl::{PerLane, returns::reanalyze_vtrace};
use crate::root::{PriorUpdate, PriorValue};

#[test]
fn preserve_the_selectors_charge_across_critics_and_per_lane_collection() {
    let mut online = QTable::default();
    online.set(0, 1, 2.).unwrap();
    let middle = QTable::new(-7.).unwrap();
    let critic = QTable::new(4.).unwrap();
    let obs = Discrete::new(0, [0, 1]);
    let forced = Discrete::new(0, [1]);
    let queries = [
        (&forced, None),
        (&obs, Some(&1)),
        (&obs, None),
        (&forced, Some(&1)),
    ]
    .map(|(observation, action)| ActionQuery {
        observation,
        action,
        seed: 35,
    });
    for rule in [
        PriorUpdate::new(0.8),
        PriorUpdate::reverse_kl(1.2).with_max_kl(0.05),
    ] {
        let rule = rule.with_value(PriorValue::Soft);
        let mut actor = ValuePolicy::new(&online, rule);
        let mut joint = actor.with_critic(&critic);
        let mut two = PolicyWithCritic::new(PolicyWithCritic::new(actor, &middle), &critic);
        let mut mixed = PolicyWithCritic::new(actor.with_critic(&middle), &critic);
        let (expected, cost) = actor.act_with_cost(&obs, &mut Rng::new(35)).unwrap();
        assert!(!cost.is_zero());
        let v = cost.apply(4.).unwrap();
        let (chosen, charge) = two.act_with_cost(&obs, &mut Rng::new(35)).unwrap();
        assert_eq!(charge, cost);
        assert_eq!(chosen.action, expected.action);
        assert_eq!(chosen.info.policy, expected.info.policy);
        assert_eq!(chosen.info.value, Some(v));
        let replay = two.evaluate_action_costs(&queries).unwrap();
        assert_eq!(replay, mixed.evaluate_action_costs(&queries).unwrap());
        let fused = joint.evaluate_action_costs(&queries).unwrap();
        for (i, ((a, c), (b, d))) in replay.into_rows().zip(fused.into_rows()).enumerate() {
            assert_eq!(c, d);
            assert_eq!(c.is_zero(), i == 0 || i == 3);
            assert_eq!(a.probability, b.probability);
            assert!((a.value - b.value).abs() < 1e-13);
            assert_eq!(a.value, c.apply(4.).unwrap());
            if queries[i].action.is_some() {
                assert_eq!(a.q, 4.);
            }
        }
        let mut lanes = PerLane::new(|_| Collector::new(two));
        let mut inputs = BatchInput::for_reanalysis(queries.map(|q| (q.seed, q.observation)));
        let batch = lanes.act_batch_with_costs(&mut inputs).unwrap();
        let (row, c) = batch.into_rows().nth(1).unwrap();
        assert_eq!((row.info.targets, c), (chosen.info, cost));
        let tr = Transition {
            observation: obs.clone(),
            action: 1,
            info: 1e-5,
            next: Step::terminal(forced.clone(), 11.),
        };
        let targets = reanalyze_vtrace(&[tr], &mut two, TraceConfig::default(), |&p| p).unwrap();
        assert!((targets[0].target - cost.apply(11.).unwrap()).abs() < 1e-12);
    }
}

#[cfg(feature = "search")]
#[test]
fn model_readouts_preserve_their_root_cost_with_a_frozen_critic() {
    use crate::rl::planning::{ActionValues, Planner};
    let obs = Discrete::new(0, [0, 1]);
    let critic = QTable::new(3.).unwrap();
    let rule = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    let mut p = Planner::new(ActionValues::new(|_: &i32, a: i32| f64::from(a)), 8).with_rule(rule);
    p.spec.noise = crate::search::Noise::Zero;
    let queries = [None, Some(&0), Some(&1)].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 21,
    });
    fn check<P>(
        mut actor: P,
        obs: &Discrete<i32, i32>,
        critic: &QTable<i32, i32>,
        queries: &[ActionQuery<'_, Discrete<i32, i32>, i32>],
    ) where
        P: Policy<
                Discrete<i32, i32>,
                Action = i32,
                Info = TrainingTargets<i32>,
                Error = crate::rl::planning::PlanError,
            > + BatchPolicy<
                Discrete<i32, i32>,
                Action = i32,
                Info = TrainingTargets<i32>,
                Error = crate::rl::planning::PlanError,
            >,
    {
        let (before, cost) = actor.act_with_cost(obs, &mut Rng::new(21)).unwrap();
        assert!(!cost.is_zero());
        let mut combined = PolicyWithCritic::new(actor, critic);
        let (after, c) = combined.act_with_cost(obs, &mut Rng::new(21)).unwrap();
        assert_eq!(cost, c);
        assert_eq!(after.info.policy, before.info.policy);
        assert!((after.info.value.unwrap() - cost.apply(3.).unwrap()).abs() < 1e-12);
        for (row, price) in combined.evaluate_action_costs(queries).unwrap().into_rows() {
            assert_eq!(price, cost);
            assert_eq!(row.value, after.info.value.unwrap());
        }
    }
    check(p.recurrent(), &obs, &critic, &queries);
    check(
        p.recurrent()
            .with_tree_policy(crate::root::TreeReadout::regularized(rule)),
        &obs,
        &critic,
        &queries,
    );
}
