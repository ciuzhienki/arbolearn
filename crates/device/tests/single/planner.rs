//! Single-precision planners normalize raw policies and share the host policy contracts.

use super::{payoff, state, takeaway};
use arbolearn::rl::control::ActionProbability;
use arbolearn::rl::planning::{Play, Target};
use arbolearn::rl::{ActionEvaluator, ActionQuery, Discrete, Policy, reanalyze};
use arbolearn::rng::Rng;
use arbolearn::root::{Rule as TargetRule, TrainingTargets};
use arbolearn::utility::{ActionEstimate, ZeroSum};
use arbolearn_device::{Config, Error, Root};

#[test]
fn f32_planner_normalizes_improved_for_play_and_targets() {
    let model = state(vec![payoff(1., 1.), payoff(1., 1.), payoff(1., 1.)]);
    let single = arbolearn_device::Table::new(&[model])
        .unwrap()
        .to_f32()
        .unwrap();
    let cfg = Config {
        budget: 0,
        ..Default::default()
    };
    let raw = single.search(&[Root::new(0)], cfg).unwrap();
    let raw_sum: f64 = raw[0].improved.iter().sum();
    assert!((raw_sum - 1.).abs() > 1e-8);

    let obs = Discrete::new(0, [0, 1, 2]);
    let mut policy = single.planner(cfg);
    policy.play = Play::Improved;
    let mut rng = Rng::new(7);
    let choice = policy.act(&obs, &mut rng).unwrap();
    let sum: f64 = choice.info.improved.iter().sum();
    assert!((sum - 1.).abs() < 1e-14);
    assert_eq!(
        policy.action_probability(&obs, &choice, &choice.action),
        Some(choice.info.improved[choice.action])
    );
    let targets: TrainingTargets<usize, f64> = choice.info.try_into().unwrap();
    assert!((targets.policy_mass().unwrap() - 1.).abs() < 1e-14);
}

#[test]
fn f32_planner_recomputes_weighted_targets_and_evaluates_actions() {
    let single = takeaway(false).to_f32().unwrap().with_compensated_backups();
    let cfg = Config {
        budget: 32,
        ..Default::default()
    };
    let obs = Discrete::new(10, [0, 1]);
    let base = reanalyze(&mut single.planner(cfg), [(19, &obs)]).unwrap();
    let mut weighted = single
        .planner_parallel(cfg, 2)
        .with_target(Target::Weighted(TargetRule::EpsilonGreedy(0.5)));
    let changed = reanalyze(&mut weighted, [(19, &obs)]).unwrap();
    let (a, b) = (&base[0].info, &changed[0].info);
    assert_eq!(a.action, b.action);
    assert_eq!(a.visits, b.visits);
    assert_eq!(a.value, b.value);
    assert_eq!(a.qvalues, b.qvalues);
    let (best, other) = if b.qvalues[0][0] >= b.qvalues[1][0] {
        (0, 1)
    } else {
        (1, 0)
    };
    assert!((b.improved[best] - 0.75).abs() < 1e-14);
    assert!((b.improved[other] - 0.25).abs() < 1e-14);
    let expected = 0.75 * b.qvalues[best][0] + 0.25 * b.qvalues[other][0];
    assert!((b.policy_value[0] - expected).abs() < 1e-12);

    let queries = [ActionQuery {
        seed: 19,
        observation: &obs,
        action: Some(&other),
    }];
    let joint: Vec<ActionEstimate<ZeroSum>> = weighted.evaluate_actions(&queries).unwrap();
    assert!((joint[0].probability - 0.25).abs() < 1e-14);
    assert!((joint[0].value.0 - expected).abs() < 1e-12);
    assert!((joint[0].q.0 - b.qvalues[other][0]).abs() < 1e-12);
    let scalar = weighted.for_player(0).evaluate_actions(&queries).unwrap();
    assert!((scalar[0].q - b.qvalues[other][0]).abs() < 1e-12);
}

#[test]
fn f32_planner_respects_masks_determinism_and_error_rng_invariance() {
    let single = takeaway(false).to_f32().unwrap();
    let cfg = Config {
        budget: 16,
        gumbel_scale: 0.5,
        seed: 5,
        ..Default::default()
    };
    let masked = Discrete::new(10, [1]);
    let mut one = single.planner(cfg);
    let mut par = single.planner_parallel(cfg, 3);
    one.play = Play::Improved;
    par.play = Play::Improved;
    let mut r1 = Rng::new(42);
    let mut r2 = r1.clone();
    let c1 = one.act(&masked, &mut r1).unwrap();
    let c2 = par.act(&masked, &mut r2).unwrap();
    assert_eq!(c1, c2);
    assert_eq!(r1, r2);
    assert_eq!(c1.action, 1);
    assert_eq!(c1.info.visits[0], 0);
    assert_eq!(c1.info.improved, [0., 1.]);

    let saved = r1.clone();
    for bad in [
        Discrete::new(10, []),
        Discrete::new(10, [0, 0]),
        Discrete::new(10, [2]),
        Discrete::new(0, [0]),
    ] {
        assert_eq!(one.act(&bad, &mut r1), Err(Error::Root { row: 0 }));
    }
    assert_eq!(
        single.planner_parallel(cfg, 0).act(&masked, &mut r1),
        Err(Error::Config)
    );
    assert_eq!(r1, saved);
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_f32_planner_matches_cpu_for_direct_and_bounded_batches() {
    let single = takeaway(false).to_f32().unwrap().with_compensated_backups();
    let gpu = single.cuda(0);
    let cfg = Config {
        budget: 31,
        ..Default::default()
    };
    let obs = [Discrete::new(10, [0, 1]), Discrete::new(12, [0, 1])];
    let roots = || obs.iter().enumerate().map(|(i, o)| (11 + i as u64, o));
    let cpu = reanalyze(&mut single.planner(cfg), roots()).unwrap();
    let direct = reanalyze(&mut gpu.planner(cfg), roots()).unwrap();
    let bounded = reanalyze(&mut gpu.planner_bounded(cfg, 1), roots()).unwrap();
    for (want, got) in cpu.iter().zip(&direct).chain(cpu.iter().zip(&bounded)) {
        assert_eq!(got.action, want.action);
        assert_eq!(got.info.visits, want.info.visits);
        let sum: f64 = got.info.improved.iter().sum();
        assert!((sum - 1.).abs() < 1e-14);
        for (a, b) in got
            .info
            .qvalues
            .iter()
            .flatten()
            .zip(want.info.qvalues.iter().flatten())
        {
            assert!((a - b).abs() < 1e-6);
        }
    }
}
