//! The same readout can be applied without retaining a depth-one tree.

use super::*;
use crate::rl::planning::{InferenceCounts, Measured, Play, Target};
use crate::root::{PriorUpdate, PriorValue, Rule};
use crate::search::{Interior, RootPolicy};

#[test]
fn model_priors_follow_the_observation_and_keep_zero_mass_queries() {
    let a = Discrete::new((), [2, 1, 3]);
    let b = Discrete::new((), [1, 2]);
    let mut model = Measured::new(Vector);
    let read = OneStep::new(&mut model)
        .with_batch_limit(2)
        .evaluate(&[&a, &b], PriorUpdate::new(0.))
        .unwrap();
    assert_eq!(
        model.counts(),
        InferenceCounts {
            initial_batches: 1,
            initial_rows: 2,
            recurrent_batches: 3,
            recurrent_rows: 5,
        }
    );
    let targets = read[0].targets();
    let lo = f64::from(1.0f32 / 11.);
    let hi = f64::from(10.0f32 / 11.);
    assert!((targets.policy[0].1 - lo / (lo + hi)).abs() < 1e-15);
    assert_eq!(targets.policy[1], (1, 0.));
    assert_eq!(read[1].targets().policy, [(1, 0.), (2, 1.)]);
    assert_eq!(
        read[0]
            .slots()
            .map(|(b, _)| (b.action, b.visits))
            .collect::<Vec<_>>(),
        [(2, 1), (1, 1), (3, 1)]
    );
    let off = read[0].estimate(Some(1)).unwrap();
    assert_eq!(off.probability, 0.);
    assert_eq!(off.q, GeneralSum([1., -0.5]));
}

#[test]
fn full_coverage_agrees_with_the_charged_tree_and_rule_only_sweeps() {
    let obs = Discrete::new((), [3, 2, 1]);
    let mut planner = Planner::new(Vector, 3);
    planner.spec.noise = Noise::Zero;
    planner.spec.root = RootPolicy::Interior;
    planner.config.interior = Interior::Uct { c: 0. };
    planner.play = Play::Mode;
    for charge in [PriorValue::Soft, PriorValue::Transfer] {
        let p = PriorUpdate::new(2.).with_value(charge);
        let row = planner.one_step().evaluate(&[&obs], p).unwrap().remove(0);
        assert!(!row.cost().is_zero());
        planner.target = Target::Prior(p);
        let deep = planner.recurrent().act(&obs, &mut Rng::new(17)).unwrap();
        assert_eq!(row.targets(), deep.info);
    }
    let reversed = Discrete::new((), [1, 2, 3]);
    let scores = planner.one_step().values(&[&reversed]).unwrap().remove(0);
    for rule in [
        Rule::Visits,
        Rule::Boltzmann(0.25),
        Rule::Argmax,
        Rule::Elite(2),
    ] {
        let row = planner
            .one_step()
            .evaluate(&[&reversed], rule)
            .unwrap()
            .remove(0);
        assert_eq!(row.targets(), scores.targets_with(rule).unwrap());
    }
}

#[test]
fn an_invalid_late_width_never_requests_initial_predictions() {
    let a = Discrete::new((), [1, 2]);
    let b = Discrete::new((), [3]);
    let mut model = Measured::new(Vector);
    let result = OneStep::new(&mut model)
        .with_batch_limit(1)
        .evaluate(&[&a, &b], Rule::Elite(2));
    assert_eq!(result, Err(PlanError::InvalidPolicy));
    assert_eq!(
        OneStep::new(&mut model).evaluate::<(), u8>(&[], PriorUpdate::new(-1.)),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(
        OneStep::new(&mut model).evaluate(&[&Discrete::new((), [1, 1])], PriorUpdate::new(1.)),
        Err(PlanError::Search(Error::InvalidActions))
    );
    assert_eq!(
        model.counts(),
        InferenceCounts {
            initial_batches: 1,
            initial_rows: 1,
            ..InferenceCounts::default()
        }
    );
}

#[test]
fn mask_restores_uniform_support_after_rounding_to_stored_priors() {
    let legal = [1, 2, 3];
    let visible = Active {
        actions: &[3, 2],
        exclude: &[],
    };
    assert_eq!(
        visible.prior(&legal, &[0., -1., 0.]).unwrap(),
        [f64::from(1.0_f32 / 3.); 2]
    );
    for priors in [[5., 0., -1.], [f32::MAX, 0., f32::from_bits(1)]] {
        assert_eq!(visible.prior(&legal, &priors).unwrap(), [1., 1.]);
    }
    let only_zero = Active {
        actions: &legal,
        exclude: &[2],
    };
    assert_eq!(only_zero.prior(&legal, &[0., 1., 0.]).unwrap(), [1., 1.]);
}

#[test]
fn planner_exclusions_apply_before_stepping_and_reading_the_root() {
    use crate::rl::{ActionEvaluator, ActionQuery};
    use std::{cell::RefCell, num::NonZeroU32};

    let calls = RefCell::new(Vec::new());
    let model = ActionValues::new(|_: &(), action: u8| {
        calls.borrow_mut().push(action);
        f64::from(action)
    });
    let mut planner = Planner::new(model, 2).with_rule(Rule::Argmax);
    planner.spec.root = RootPolicy::Interior;
    planner.spec.noise = Noise::Zero;
    planner.config.interior = Interior::Uct { c: 0. };
    planner.spec.exclude = vec![3];
    planner.play = Play::Mode;
    let obs = Discrete::new((), [1, 3, 2]);
    let mut rng = Rng::new(7);
    let mut sweep = planner.one_step().with_batch_limit(1);
    let choice = sweep.act(&obs, &mut rng).unwrap();
    assert_eq!(choice.action, 2);
    assert_eq!(choice.info.values, [(1, 1.), (2, 2.)]);
    assert_eq!(calls.take(), [1, 2]);
    assert_eq!(rng, Rng::new(7));
    let query = ActionQuery {
        seed: 7,
        observation: &obs,
        action: Some(&3),
    };
    assert_eq!(sweep.evaluate_actions(&[query]), Err(PlanError::NoAction));
    assert_eq!(calls.take(), [1, 2]);
    let tree = planner
        .recurrent()
        .with_horizon(NonZeroU32::MIN)
        .act(&obs, &mut rng)
        .unwrap();
    assert_eq!(tree.action, choice.action);
    assert!(calls.take().iter().all(|&a| a != 3));

    // The standalone scorer can still inspect the original menu.
    let mut all: OneStep<'_, _> = OneStep::new(&mut planner.evaluator);
    assert_eq!(all.act(&obs, &mut rng).unwrap().action, 3);
    assert_eq!(calls.take(), [1, 3, 2]);
}

#[test]
fn a_sweep_conditions_the_same_initial_priors_and_validates_the_entire_observation() {
    let mut planner = Planner::new(Measured::new(Vector), 2);
    planner.config.interior = Interior::Uct { c: 0. };
    planner.spec.root = RootPolicy::Interior;
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Mode;
    planner.spec.exclude = vec![1];
    let obs = Discrete::new((), [3, 1, 2]);
    let masked = Discrete::new((), [1]);
    let mut sweep = planner.one_step();
    assert_eq!(sweep.values(&[&obs, &masked]), Err(PlanError::NoAction));
    assert_eq!(
        sweep.evaluate(&[&obs], Rule::Elite(3)),
        Err(PlanError::InvalidPolicy)
    );
    assert_eq!(planner.evaluator.counts(), InferenceCounts::default());
    let bad = Discrete::new((), [1, 3, 1]);
    assert_eq!(
        planner.one_step().values(&[&bad]),
        Err(PlanError::Search(Error::InvalidActions))
    );
    let p = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    planner.target = Target::Prior(p);
    let row = planner.one_step().evaluate(&[&obs], p).unwrap().remove(0);
    let tree = planner.recurrent().act(&obs, &mut Rng::new(17)).unwrap();
    assert_eq!(row.targets().policy.len(), 2);
    assert_eq!(row.targets().value, tree.info.value);
    for pair in row.targets().policy {
        assert_ne!(pair.0, 1);
        assert!(tree.info.policy.contains(&pair));
    }
}

#[test]
fn non_static_actions_never_send_an_excluded_winner_to_the_environment() {
    use crate::rl::{RunError, Runner, Simulator, step_batch};
    use std::cell::Cell;

    let tokens = ["aa", "forbidden", "bb"].map(String::from);
    let [first, blocked, last] = tokens.each_ref().map(String::as_str);
    let obs = Discrete::new((), [first, blocked, last]);
    let issued = Cell::new(0);
    let make = |seed| {
        let env = Simulator::new(
            |_| Ok::<_, ()>(obs.clone()),
            |s, a: &&str, _| {
                assert_eq!(*a, first);
                issued.set(issued.get() + 1);
                Ok(Step::terminal(s.clone(), 0.))
            },
        );
        Runner::new(env, seed)
    };
    let mut lanes = [make(1), make(2)];
    let mut planner = Planner::new(ActionValues::new(|_: &(), a: &str| a.len() as f64), 2);
    planner.spec.exclude = vec![blocked];
    let mut p = planner.one_step();
    let row = lanes[0].step(&mut p).unwrap();
    assert_eq!(row.action, first);
    assert_eq!(row.info.values, [(first, 2.), (last, 2.)]);
    let mut rows = Vec::new();
    step_batch(&mut lanes, &mut p, &mut rows).unwrap();
    assert_eq!(rows.len(), 2);
    assert!(rows.iter().all(|r| r.action == first));
    assert_eq!(issued.get(), 3);

    planner.spec.exclude.extend([first, last]);
    let mut all_masked = planner.one_step();
    assert!(matches!(
        lanes[0].step(&mut all_masked),
        Err(RunError::Policy(PlanError::NoAction))
    ));
    assert!(step_batch(&mut lanes, &mut all_masked, &mut rows).is_err());
    assert!(rows.is_empty());
    assert_eq!(issued.get(), 3);
    let mut raw: OneStep<'_, _> = OneStep::new(&mut planner.evaluator);
    assert_eq!(raw.act(&obs, &mut Rng::new(2)).unwrap().action, blocked);
}
