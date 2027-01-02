use super::*;
use crate::rl::{
    Transition,
    planning::Nested,
    returns::{TraceConfig, reanalyze_vtrace},
};
use crate::root::{PolicyCost, PriorUpdate, PriorValue};

fn check_actor<P: LeafEvaluator<i32, usize, Error: std::fmt::Debug>>(
    policy: P,
    expected: PolicyCost,
    value: f64,
) {
    let obs = Obs::new(0, [0, 1]);
    let forced = Obs::new(0, [0]);
    let mut actor = LeafProposal::new(policy).with_selection(Selection::Mode);
    let (choice, charge) = actor.act_with_cost(&obs, &mut Rng::new(35)).unwrap();
    assert_eq!(charge, expected);
    assert!((choice.info.value.unwrap() - value).abs() < 1e-12);

    // Ensure that an omitted suffix of free decisions in a nested
    // teacher does not shift the charge in a later batch.
    let queries = [
        (&forced, Some(&0)),
        (&obs, Some(&1)),
        (&obs, None),
        (&forced, None),
    ]
    .map(|(observation, action)| ActionQuery {
        observation,
        action,
        seed: 35,
    });
    let mut inputs = BatchInput::for_reanalysis(queries.map(|q| (q.seed, q.observation)));
    let decisions = actor.act_batch_with_costs(&mut inputs).unwrap();
    let replay = actor.evaluate_policy_costs(&queries).unwrap();
    assert_eq!(decisions.len(), queries.len());
    assert_eq!(replay.len(), queries.len());
    for (i, ((decision, c), (estimate, d))) in
        decisions.into_rows().zip(replay.into_rows()).enumerate()
    {
        assert_eq!(c, d);
        assert_eq!(
            c,
            if i == 0 || i == 3 {
                PolicyCost::default()
            } else {
                expected
            }
        );
        assert_eq!(decision.info.value, Some(estimate.value));
        if i == 1 {
            // The actor plays the mode, but the teacher has full support.
            assert_eq!(decision.action, 0);
            assert!(estimate.probability > 0. && estimate.probability < 0.5);
        }
    }

    // On a terminal step with unit clipped ratio the regularized
    // return is the observed reward less the current price, once.
    let tr = Transition {
        observation: obs,
        action: 1,
        info: 1e-5,
        next: Step::terminal(forced, 11.),
    };
    let targets = reanalyze_vtrace(&[tr], &mut actor, TraceConfig::default(), |&p| p).unwrap();
    assert!((targets[0].target - expected.apply(11.).unwrap()).abs() < 1e-12);
}

#[test]
fn score_and_nested_teachers_keep_the_same_root_price_for_play_and_replay() {
    let online = scores();
    let critic = QTable::new(4.).unwrap();
    let obs = Obs::new(0, [0, 1]);
    for update in [
        PriorUpdate::new(0.8),
        PriorUpdate::reverse_kl(1.2).with_max_kl(0.05),
    ] {
        let mut selector = ValuePolicy::new(&online, update.with_value(PriorValue::Soft));
        let double = selector.with_critic(&critic);
        let (decision, cost) = selector.act_with_cost(&obs, &mut Rng::new(35)).unwrap();
        assert!(!cost.is_zero());
        check_actor(selector, cost, decision.info.value.unwrap());
        check_actor(double, cost, cost.apply(4.).unwrap());
        check_actor(Nested::new(double, 35), cost, cost.apply(4.).unwrap());
    }
}

struct Teacher {
    calls: usize,
    costs: Vec<PolicyCost>,
}

impl LeafEvaluator<i32, usize> for Teacher {
    type Error = ();

    fn evaluate_leaves(
        &mut self,
        batch: &mut [Leaf<'_, i32, usize>],
    ) -> Result<(), ScoreError<()>> {
        self.calls += 1;
        for leaf in batch {
            leaf.priors.fill(1.);
            leaf.value = Some(3.75);
        }
        Ok(())
    }

    fn evaluate_leaf_costs(
        &mut self,
        batch: &mut [Leaf<'_, i32, usize>],
    ) -> Result<Vec<PolicyCost>, ScoreError<()>> {
        self.evaluate_leaves(batch)?;
        Ok(self.costs.clone())
    }
}

#[test]
fn one_prediction_per_batch_and_no_draw_before_cost_validation() {
    let price = PolicyCost::from_units(0, PriorValue::Soft, 0.25, false).unwrap();
    let wrong = PolicyCost::from_units(1, PriorValue::Soft, 0.25, false).unwrap();
    let transfer = PolicyCost::from_units(0, PriorValue::Transfer, 0.25, false).unwrap();
    let mut actor = LeafProposal::new(Teacher {
        calls: 0,
        costs: vec![price, price],
    });
    let obs = Obs::new(0, [0, 1]);
    assert!(actor.act_batch_with_costs(&mut []).unwrap().is_empty());
    assert_eq!(actor.policy.calls, 0);
    let mut inputs = BatchInput::for_reanalysis([(35, &obs), (42, &obs)]);
    for (costs, row) in [
        (vec![price], 1),
        (vec![price; 3], 2),
        (vec![price, wrong], 1),
        (vec![transfer, price], 0),
    ] {
        actor.policy.costs = costs;
        assert!(matches!(
            actor.act_batch_with_costs(&mut inputs),
            Err(ScoreError::Misaligned { row: i }) if i == row
        ));
        for (input, seed) in inputs.iter_mut().zip([35, 42]) {
            assert!(*input.parts().1 == Rng::new(seed));
        }
    }
    assert_eq!(actor.policy.calls, 4);
    actor.policy.costs = vec![price; 2];
    let rows = actor.act_batch_with_costs(&mut inputs).unwrap();
    assert_eq!(actor.policy.calls, 5);
    assert!(
        rows.into_rows()
            .all(|(d, c)| c == price && d.info.value == Some(3.75))
    );

    let table = scores();
    let mut free = LeafProposal::new(ValuePolicy::new(&table, Rule::GREEDY));
    let rows = free.act_batch_with_costs(&mut inputs).unwrap();
    assert!(rows.into_parts().1.is_empty());
}
