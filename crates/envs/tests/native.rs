//! Public task and time-limit contracts.

use arbolearn::rl::{Decision, Discrete, End, Env};
use arbolearn::rng::Rng;
use arbolearn_envs::{
    CartPole, CliffWalking, Error, Frame, FrozenLake, IDS, Pendulum, Space, Task, Value, make,
};
use std::convert::Infallible;

#[test]
fn catalog_declares_every_observation_and_rejects_bad_commands() {
    for id in IDS {
        let mut env = make(id).unwrap();
        let spec = env.spec();
        assert_eq!(spec.id, *id);
        assert!(spec.valid());
        let mut rng = Rng::new(37);
        let mut obs = env.reset(&mut rng).unwrap();
        let invalid = match spec.action {
            Space::Discrete(n) => Value::Index(n),
            Space::Box(ref b) => Value::Vector(vec![f32::NAN; b.len()]),
        };
        let previous = rng.clone();
        assert_eq!(env.step(&invalid, &mut rng), Err(Error::InvalidAction));
        assert_eq!(previous, rng);
        for _ in 0..500 {
            assert!(obs.valid(&spec, false));
            let action = match spec.action {
                Space::Discrete(n) => Value::Index(rng.index(n).unwrap()),
                Space::Box(ref b) => Value::Vector(
                    b.iter()
                        .map(|&[lo, hi]| lo + (hi - lo) * rng.open01() as f32)
                        .collect(),
                ),
            };
            assert!(spec.action.contains(&action));
            let row = env.step(&action, &mut rng).unwrap();
            assert!(row.reward.is_finite());
            assert_eq!(row.end == End::Terminated, row.continuation() == 0.0);
            assert!(row.observation.valid(&spec, row.end == End::Terminated));
            obs = if row.end.done() {
                assert_eq!(env.step(&action, &mut rng), Err(Error::NeedsReset));
                env.reset(&mut rng).unwrap()
            } else {
                row.observation
            };
        }
    }
    assert!(matches!(make("Missing-v9"), Err(Error::UnknownTask)));
}

#[test]
fn runtime_choice_preserves_typed_rollouts() {
    type Cart = Discrete<[f32; 4], usize>;
    let mut native = CartPole::default().runner(346);
    let mut runtime = make("CartPole-v1")
        .unwrap()
        .typed::<Cart, usize>()
        .unwrap()
        .runner(346);
    let mut policy =
        |_: &Cart, rng: &mut Rng| Ok::<_, Infallible>(Decision::new(rng.index(2).unwrap()));
    for _ in 0..10_000 {
        assert_eq!(
            native.step(&mut policy).unwrap(),
            runtime.step(&mut policy).unwrap()
        );
    }
    let mut continuous = make("Pendulum-v1")
        .unwrap()
        .typed::<[f32; 3], [f32; 1]>()
        .unwrap()
        .runner(99);
    let mut coast = |_: &[f32; 3], _: &mut Rng| Ok::<_, Infallible>(Decision::new([0.0]));
    for i in 1..=401 {
        let step = continuous.step(&mut coast).unwrap().next;
        assert_eq!(
            step.end,
            if i % 200 == 0 {
                End::Truncated
            } else {
                End::Continuing
            }
        );
        assert_eq!(step.continuation(), 1.0);
    }
    assert!(
        make("CartPole-v1")
            .unwrap()
            .typed::<[f32; 4], usize>()
            .is_err()
    );
    assert!(
        make("CartPole-v1")
            .unwrap()
            .typed::<Discrete<[f32; 3], usize>, usize>()
            .is_err()
    );
    assert!(
        make("Pendulum-v1")
            .unwrap()
            .typed::<Vec<f32>, usize>()
            .is_err()
    );
    assert!(
        make("Pendulum-v1")
            .unwrap()
            .typed::<Vec<f32>, [f32; 1]>()
            .is_ok()
    );
    let mut env = make("CliffWalking-v1")
        .unwrap()
        .typed::<Discrete<usize, usize>, usize>()
        .unwrap()
        .into_inner();
    assert_eq!(env.reset(&mut Rng::new(1)).unwrap().state, Value::Index(36));
}

#[test]
fn lake_slips_follow_declared_probabilities_and_holes_are_terminal() {
    let mut rng = Rng::new(73);
    let mut env = FrozenLake::new(&["FFF", "FSH", "FGF"], 0.6, 20).unwrap();
    let mut counts = [0u32; 9];
    for _ in 0..12_000 {
        assert_eq!(env.reset(&mut rng).unwrap().state, 4);
        let step = env.step(&2, &mut rng).unwrap();
        counts[step.observation.state] += 1;
        assert_eq!(step.end.done(), matches!(step.observation.state, 5 | 7));
        assert_eq!(step.reward, f64::from(step.observation.state == 7));
    }
    for (got, want) in counts.into_iter().zip([0, 2400, 0, 0, 0, 7200, 0, 2400, 0]) {
        assert!((got as i32 - want).abs() < 180);
    }
    let mut dry = FrozenLake::dry();
    dry.reset(&mut rng).unwrap();
    let old = rng.clone();
    for (a, s) in [
        (0, 0),
        (3, 0),
        (1, 4),
        (1, 8),
        (2, 9),
        (2, 10),
        (1, 14),
        (2, 15),
    ] {
        let step = dry.step(&a, &mut rng).unwrap();
        assert_eq!(step.observation.state, s);
        assert_eq!(step.reward, f64::from(s == 15));
    }
    assert_eq!(rng, old);
}

#[test]
fn cliff_resets_position_without_ending_the_trial() {
    let mut rng = Rng::new(13);
    let mut cliff = CliffWalking::default();
    assert_eq!(cliff.reset(&mut rng).unwrap().state, 36);
    let fall = cliff.step(&1, &mut rng).unwrap();
    assert_eq!(fall.end, End::Continuing);
    assert_eq!(fall.reward, -100.0);
    assert_eq!(fall.observation.state, 36);
    for a in [0].into_iter().chain([1; 11]) {
        assert_eq!(cliff.step(&a, &mut rng).unwrap().end, End::Continuing);
    }
    let finish = cliff.step(&2, &mut rng).unwrap();
    assert_eq!(finish.reward, -1.0);
    assert_eq!(finish.end, End::Terminated);
    let mut slip = CliffWalking::slippery();
    slip.reset(&mut rng).unwrap();
    assert!(matches!(
        slip.step(&1, &mut rng).unwrap().observation.state,
        24 | 36
    ));
}

#[test]
fn malformed_maps_bounds_and_masks_are_rejected() {
    for rows in [
        &[][..],
        &[""],
        &["S"],
        &["SG", "S"],
        &["GH"],
        &["SSG"],
        &["SG?"],
    ] {
        assert_eq!(
            FrozenLake::new(rows, 0.2, 10).unwrap_err(),
            Error::InvalidMap
        );
    }
    for p in [f64::NAN, 1.01, -0.1] {
        assert_eq!(
            FrozenLake::new(&["SG"], p, 0).unwrap_err(),
            Error::InvalidProbability
        );
    }
    for space in [
        Space::Discrete(0),
        Space::Box(vec![]),
        Space::Box(vec![[1.0, 0.0]]),
        Space::Box(vec![[f32::NAN, 0.0]]),
    ] {
        assert!(!space.valid());
    }
    let spec = CartPole::default().spec();
    for actions in [vec![], vec![0, 0], vec![3]] {
        let f = Frame {
            state: Value::Vector(vec![0.0; 4]),
            actions,
        };
        assert!(!f.valid(&spec, false));
    }
    assert!(!Pendulum::default().spec().action.contains_vector(&[2.1]));
    assert!(!spec.observation.contains_vector(&[0.0, f32::NAN, 0.0, 0.0]));
    assert!(!spec.observation.contains_vector(&[0.0]));
    assert!(!spec.action.contains_vector(&[0.0, 0.0]));
    assert!(!spec.observation.contains_index(0));
}

#[test]
fn exact_models_reproduce_scheduled_slips_resets_and_rewards() {
    use arbolearn::rl::{evaluate, mdp::Mdp};
    fn check<
        T: Env<Observation = Discrete<usize, usize>, Action = usize, Reward = f64, Error = Error>,
    >(
        mut direct: T,
        mut model: Mdp,
    ) {
        let mut a = Rng::new(7);
        let mut b = a.clone();
        let mut choices = Rng::new(442);
        for _ in 0..50 {
            assert_eq!(direct.reset(&mut a).unwrap(), model.reset(&mut b).unwrap());
            for _ in 0..250 {
                let action = choices.index(4).unwrap();
                let step = direct.step(&action, &mut a).unwrap();
                assert_eq!(step, model.step(&action, &mut b).unwrap());
                assert_eq!(a, b);
                if step.end.done() {
                    break;
                }
            }
        }
    }
    for env in [
        FrozenLake::dry(),
        FrozenLake::default(),
        FrozenLake::large(),
        FrozenLake::new(&["SFF", "FHG"], 0.0, 12).unwrap(),
    ] {
        check(env.clone(), env.model().unwrap());
    }
    for env in [CliffWalking::default(), CliffWalking::slippery()] {
        check(env.clone(), env.model().unwrap());
    }
    let env = CliffWalking::default();
    let mut optimal = env
        .model()
        .unwrap()
        .value_iteration(1.0, 1e-10, 100)
        .unwrap();
    assert_eq!(optimal.residual, 0.0);
    assert_eq!(optimal.values[36], -13.0);
    let score = evaluate(env, &mut optimal, 11, 100, 50).unwrap();
    assert_eq!(score.mean_reward(), -13.0);
    let ice = FrozenLake::default().model().unwrap();
    let policy = ice.value_iteration(0.99, 1e-11, 10000).unwrap();
    assert!(policy.residual <= 1e-11);
    assert!((policy.values[0] - 0.5420259).abs() < 1e-6);
}

#[test]
fn cart_pole_simulation_leaves_the_live_state_untouched() {
    let mut cart = CartPole::default();
    let mut rng = Rng::new(497);
    for push in [0, 1] {
        cart.reset(&mut rng).unwrap();
        loop {
            let before = cart.state().unwrap();
            assert_eq!(CartPole::simulate(before, 2), Err(Error::InvalidAction));
            let predicted = CartPole::simulate(before, push).unwrap();
            assert_eq!(cart.state(), Some(before));
            let real = cart.step(&push, &mut rng).unwrap();
            assert_eq!(
                real.observation.state,
                predicted.observation.map(|x| x as f32)
            );
            assert_eq!(
                (real.end, real.reward, real.discount),
                (predicted.end, predicted.reward, predicted.discount)
            );
            if real.end.done() {
                assert_eq!(cart.state(), None);
                break;
            }
            assert_eq!(cart.state(), Some(predicted.observation));
        }
    }
}
