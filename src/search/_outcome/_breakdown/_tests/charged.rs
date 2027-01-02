//! A one-step tree has no deeper choices to revalue.

use super::*;
use crate::rl::{
    ActionEvaluator, ActionQuery, Discrete, Policy,
    planning::{GameModel, Planner},
};
use crate::rng::Rng;
use crate::root::{PriorUpdate, PriorValue, Rule, TreeReadout};

#[test]
fn stored_and_revalued_returns_agree_at_depth_one() {
    for update in [
        PriorUpdate::new(1.),
        PriorUpdate::reverse_kl(4.).with_max_kl(0.02),
    ] {
        let update = update.with_value(PriorValue::Transfer);
        let obs = Discrete::new(Line::<false>(1), [0, 1]);
        let queries = [Some(&0), Some(&1), None].map(|action| ActionQuery {
            seed: 342,
            observation: &obs,
            action,
        });
        let mut policy = Planner::new(Uniform, 12).with_rule(update);
        policy.spec.noise = Noise::Zero;
        let out = policy.act(&obs, &mut Rng::new(342)).unwrap();
        let record = policy
            .evaluate_action_costs(&queries)
            .unwrap()
            .into_rows()
            .collect::<Vec<_>>();
        let (first, price) = record[0];
        assert!(!price.is_zero() && price.is_transfer());
        assert_eq!(first.q, ZeroSum(2.));
        assert_eq!(record[1].0.q, ZeroSum(1.));
        assert_eq!(Some(first.value), out.info.value);
        assert_eq!(first.probability + record[1].0.probability, 1.);
        assert!(
            record
                .iter()
                .all(|(v, c)| v.value == first.value && *c == price)
        );
        let raw = first.probability * 2. + record[1].0.probability;
        assert_eq!(price.apply(ZeroSum(raw)).unwrap(), first.value);
        let mut recalculated = policy.with_tree_policy(TreeReadout::prior(Rule::Visits, update));
        assert_eq!(recalculated.act(&obs, &mut Rng::new(342)).unwrap(), out);
        assert!(
            recalculated
                .evaluate_action_costs(&queries)
                .unwrap()
                .into_rows()
                .eq(record.iter().copied())
        );
        let mut model = recalculated.inner.map_evaluator(GameModel::new);
        assert!(
            model
                .recurrent()
                .evaluate_action_costs(&queries)
                .unwrap()
                .into_rows()
                .eq(record)
        );
    }
}
