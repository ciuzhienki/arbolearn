use super::*;
use arbolearn::rl::End;

#[test]
fn cart_symmetry_and_reward_on_termination() {
    let mut rng = Rng::new(1);
    let mut a = CartPole(Some([0.0; 4]));
    let mut b = a.clone();
    let obs = a.step(&1, &mut rng).unwrap().observation;
    let [x, v, angle, w] = a.state().unwrap();
    assert_eq!([x, angle], [0.0; 2]);
    assert!((v - 0.1951219512195122).abs() < 1e-12);
    assert!((w + 0.2926829268292683).abs() < 1e-12);
    assert_eq!(
        b.step(&0, &mut rng).unwrap().observation.state,
        obs.state.map(|v| -v)
    );
    let mut env = CartPole(Some([2.399, 0.1, 0.0, 0.0]));
    let end = env.step(&1, &mut rng).unwrap();
    assert_eq!(end.end, End::Terminated);
    assert_eq!(end.reward, 1.0);
    assert!(end.observation.actions.is_empty());
    assert_eq!(env.step(&0, &mut rng), Err(Error::NeedsReset));
}

#[test]
fn continuous_predictions_use_real_dynamics_without_changing_the_runner() {
    let mut rng = Rng::new(407);
    let mut car = MountainCarContinuous::default();
    let mut pendulum = Pendulum::default();
    for _ in 0..8 {
        let mut x = car.reset(&mut rng).unwrap();
        let mut obs = pendulum.reset(&mut rng).unwrap();
        for _ in 0..200 {
            let action = [(rng.open01() * 2. - 1.) as f32];
            let next = MountainCarContinuous::simulate(x, action).unwrap();
            assert_eq!(car.state(), Some(x));
            assert_eq!(car.step(&action, &mut rng), Ok(next));
            x = if next.end.done() {
                car.reset(&mut rng).unwrap()
            } else {
                next.observation
            };
            let [a] = action;
            let torque = [a * 2.];
            let state = pendulum.state().unwrap();
            let exact = Pendulum::simulate(state, torque).unwrap();
            let approximate = Pendulum::predict(obs, torque).unwrap();
            assert_eq!(pendulum.state(), Some(state));
            let real = pendulum.step(&torque, &mut rng).unwrap();
            assert_eq!(real, exact.map_observation(Pendulum::observe));
            assert!((approximate.reward - real.reward).abs() < 1e-6);
            assert!(
                real.observation
                    .iter()
                    .zip(approximate.observation)
                    .all(|(a, b)| (a - b).abs() < 1e-6)
            );
            obs = real.observation;
        }
    }
    for obs in [[0.; 3], [1., 0., 9.], [f32::NAN; 3]] {
        assert_eq!(Pendulum::predict(obs, [1.]), Err(Error::InvalidState));
    }
    assert_eq!(
        Pendulum::simulate([0., 0.], [3.]),
        Err(Error::InvalidAction)
    );
    assert_eq!(
        MountainCarContinuous::simulate([0., f32::NAN], [0.]),
        Err(Error::InvalidState)
    );
    assert_eq!(
        MountainCarContinuous::simulate([0.; 2], [-1.01]),
        Err(Error::InvalidAction)
    );
    let win = MountainCarContinuous::simulate([0.44, 0.04], [1.]).unwrap();
    assert_eq!((win.end, win.reward), (End::Terminated, 99.9));
}

#[test]
fn reset_to_preserves_precision_and_rejects_invalid_starts_atomically() {
    let mut task = CartPole::default();
    let state = [2.4, 0.03, 0.01, 0.];
    let view = task.reset_to(state).unwrap();
    assert_eq!(view.state, state.map(|x| x as f32));
    for bad in [
        [2.40001, 0., 0., 0.],
        [0., 0., -0.21, 0.],
        [0., f64::NAN, 0., 0.],
        [0., 0., 0., f64::MAX],
    ] {
        assert!(matches!(task.reset_to(bad), Err(Error::InvalidState)));
        assert_eq!(task.state(), Some(state));
    }
    let outcome = task.step(&1, &mut Rng::new(0)).unwrap();
    assert_eq!(outcome.end, End::Terminated);
    assert!(task.state().is_none());
    assert!(task.reset_to([0., 0., 12_f64.to_radians(), 0.]).is_ok());
}
