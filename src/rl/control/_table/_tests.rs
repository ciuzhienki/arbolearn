use super::*;
use crate::root::{PriorUpdate, PriorValue};

#[test]
fn score_storage_survives_narrow_and_wide_rows_without_caching_values() {
    let mut scratch = Vec::new();
    for n in [1, 16, 131, 16, 17, 64, 65, 65, 1] {
        let actions: Vec<_> = (0..n).rev().collect();
        scratch.fill(f64::NAN);
        let storage = scratch.as_ptr();
        let capacity = scratch.capacity();
        with_values_in(
            &actions,
            |&a| f64::from(a),
            &mut scratch,
            |scores| {
                assert!(scores.iter().copied().eq((0..n).rev().map(f64::from)));
            },
        );
        if n <= 16 || n as usize <= capacity {
            assert_eq!(scratch.as_ptr(), storage);
            assert_eq!(scratch.capacity(), capacity);
        } else {
            assert!(scratch.capacity() >= n as usize);
        }
    }
}

// Weighted readouts must leave this callback untouched, including on wide rows.
struct RuleWithPrior(BranchRule);

impl DecisionRule<Discrete<usize, i32>, i32> for RuleWithPrior {
    fn branch_rule(&self) -> BranchRule {
        self.0
    }
    fn prior(&self, _: &Discrete<usize, i32>, &action: &i32) -> f64 {
        assert!(matches!(self.0, BranchRule::Prior(_)));
        f64::from(1 + action % 3)
    }
}

#[test]
fn table_batches_match_independent_sweeps_including_costs_and_random_streams() {
    let mut table = QTable::default();
    let mut rows = Vec::new();
    for n in [1, 16, 17, 65, 129, 64, 65, 1] {
        let state = rows.len();
        for action in 0..n {
            table
                .set(state, action, f64::from((state as i32 + action) % 7))
                .unwrap();
        }
        rows.push(Discrete::new(state, (0..n).rev().collect::<Vec<_>>()));
    }
    for branch in [
        Rule::Argmax.into(),
        Rule::EpsilonGreedy(0.4).into(),
        Rule::Boltzmann(0.8).into(),
        PriorUpdate::new(0.5).with_value(PriorValue::Soft).into(),
    ] {
        let rule = RuleWithPrior(branch);
        let mut actor = table.policy(&rule);
        let mut lanes = BatchInput::for_reanalysis(rows.iter().map(|o| (o.state as u64, o)));
        let draws = actor.act_batch_with_costs(&mut lanes).unwrap();
        let queries: Vec<_> = rows
            .iter()
            .map(|o| ActionQuery {
                observation: o,
                action: (o.state % 2 == 1).then(|| &o.actions[0]),
                seed: o.state as u64,
            })
            .collect();
        let reads = actor.evaluate_action_costs(&queries).unwrap();
        for ((lane, q), (draw, read)) in lanes
            .iter_mut()
            .zip(queries)
            .zip(draws.into_rows().zip(reads.into_rows()))
        {
            let obs = q.observation;
            let scores = table.values(obs);
            let mut rng = Rng::new(q.seed);
            assert_eq!(
                draw,
                obs.choose_with_cost(&scores, &rule, &mut rng).unwrap()
            );
            assert_eq!(*lane.parts().1, rng);
            assert_eq!(
                read,
                obs.estimate_and_cost(&scores, q.action, &rule).unwrap()
            );
            assert_eq!(
                table.targets_with(obs, &rule).unwrap().value,
                Some(read.0.value)
            );
        }
    }
}

#[test]
fn invalid_row_stops_before_its_draw_and_before_the_next_lane() {
    let wide = Discrete::new((), (0..70).collect::<Vec<_>>());
    let bad = Discrete::new((), [0, 0]);
    let table = QTable::default();
    let mut actor = table.policy(Rule::Visits);
    let mut lanes = BatchInput::for_reanalysis([(5, &wide), (6, &bad), (7, &wide)]);
    let mut first = Rng::new(5);
    actor.act(&wide, &mut first).unwrap();
    assert_eq!(
        actor.act_batch_with_costs(&mut lanes),
        Err(Error::DuplicateAction)
    );
    assert_eq!(*lanes[0].parts().1, first);
    assert_eq!(*lanes[1].parts().1, Rng::new(6));
    assert_eq!(*lanes[2].parts().1, Rng::new(7));
}
