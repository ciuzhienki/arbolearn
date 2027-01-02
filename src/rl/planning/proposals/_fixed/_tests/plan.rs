use super::*;
use crate::rl::returns::{ReturnFit, ReturnPlan};
use crate::sampled::Pooling;
use std::num::NonZeroUsize;

fn mixture() -> ReturnPlan {
    ReturnPlan::fit_for_test(&[(1, 0.5), (2, 0.5)])
}

#[test]
fn cached_sampled_and_fixed_menus_match_the_same_mixture() {
    let plan = mixture();
    let controls = Generator::new(|_: &i32, _| 0_u8, |s| 4. * f64::from(*s));
    let step = |s: &i32, _: &u8| {
        let next = s + 1;
        Ok::<_, ()>(if *s < 0 {
            Step::terminal(0, 5.)
        } else {
            Step::new(next, f64::from(next))
        })
    };
    let roots = [(13, &0), (14, &-1), (15, &1)];
    for fixed in [0.5, 1.] {
        for budget in [1, 2, 4, 8] {
            let mut model = Candidates::new(slots(1), step, controls);
            model.gamma = 0.5;
            model.lambda = fixed;
            let mut planner = Planner::new(model, budget).with_batch_limit(2);
            planner.config.search_single_action = true;
            planner.spec.noise = Noise::Zero;
            let mut actor = planner.proposed().with_return_plan(&plan);
            let expected = reanalyze(&mut actor, roots).unwrap();
            // 1 + 0.5*4 on the first visit. Later visits retain half
            // of 1 + 0.5*(2 + 0.5*8) if the fixed decay is one.
            let weight = fixed * 0.5 * f64::from(budget - 1) / f64::from(budget);
            assert_eq!(expected[0].info.value, Some(3. + weight));
            assert_eq!(expected[1].info.value, Some(5.));
            assert_eq!(expected[2].info.value, Some(6. + 0.5 * weight));
            let queries = roots.map(|(seed, observation)| ActionQuery {
                seed,
                observation,
                action: Some(&0),
            });
            let scores = actor.evaluate_actions(&queries).unwrap();
            for limit in [1, 2, 32] {
                let mut tree =
                    SampledPlanner::new(|s, a, _: &mut Rng| step(s, a), controls, budget)
                        .with_batch_limit(limit);
                tree.config.actions = Widening::ONE;
                tree.config.outcomes = Widening::ONE;
                tree.config.max_depth = 8;
                tree.gamma = 0.5;
                tree.lambda = fixed;
                let mut sampled = tree.with_return_plan(&plan);
                assert_eq!(reanalyze(&mut sampled, roots).unwrap(), expected);
                assert_eq!(sampled.evaluate_actions(&queries).unwrap(), scores);
                let mut pooled = tree
                    .halving(1)
                    .unwrap()
                    .with_return_plan(&plan)
                    .pooled_by(Pooling::Merge, |a| a);
                assert_eq!(reanalyze(&mut pooled, roots).unwrap(), expected);
                assert_eq!(pooled.evaluate_actions(&queries).unwrap(), scores);
            }
        }
    }
}

#[test]
fn the_last_active_horizon_avoids_unused_dynamics_and_proposals() {
    use std::cell::Cell;

    let first = ReturnFit::<f64>::new(NonZeroUsize::new(12).unwrap()).freeze();
    for (plan, horizon, depth, value) in [
        (first, None, 1, 3.),
        (mixture(), None, 2, 3.4375),
        (mixture(), NonZeroU32::new(6), 2, 3.4375),
        (mixture(), NonZeroU32::new(1), 1, 3.),
    ] {
        let predicted = Cell::new(0);
        let controls = Generator::new(
            |&s: &u32, _| {
                assert!(s < depth, "the cutoff has no decision menu");
                0_u8
            },
            |s| {
                predicted.set(predicted.get() + 1);
                4. * f64::from(*s)
            },
        );
        let edges = Cell::new(0);
        let step = |s: &u32, _: &u8| {
            edges.set(edges.get() + 1);
            let next = s + 1;
            Ok::<_, ()>(Step::new(next, f64::from(next)))
        };
        let mut model = Candidates::new(slots(1), step, controls);
        model.gamma = 0.5;
        let mut planner = Planner::new(model, 8);
        planner.config.search_single_action = true;
        let mut actor = planner.proposed().with_return_plan(&plan);
        if let Some(horizon) = horizon {
            actor = actor.with_horizon(horizon);
        }
        assert_eq!(
            actor.act(&0, &mut Rng::new(7)).unwrap().info.value,
            Some(value)
        );
        assert_eq!(edges.get(), depth);
        assert_eq!(predicted.get(), depth + 1);
    }
}
