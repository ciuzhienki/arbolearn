//! Emit deterministic action sequences and the resulting observations for the Gymnasium oracle.
//! Each opening record carries the physical state before the first action.

use arbolearn::rl::{End, Env, Step};
use arbolearn::rng::Rng;
use arbolearn_envs::{
    Acrobot, CartPole, CliffWalking, FrozenLake, MountainCar, MountainCarContinuous, Pendulum, Task,
};
use std::fmt::Debug;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn start<T: Task>(env: &T, physical: impl Debug) {
    let spec = env.spec();
    let limit = spec.max_steps.map_or(0, |n| n.get());
    println!(r#"["reset", "{}", {physical:?}, {limit}]"#, spec.id);
}

fn row(
    physical: impl Debug,
    action: impl Debug,
    step: Step<impl Debug>,
    count: usize,
    limit: usize,
) -> bool {
    let end = if step.end == End::Terminated {
        "terminal"
    } else if count == limit {
        "limit"
    } else {
        "more"
    };
    println!(
        r#"[{physical:?}, {action:?}, {:?}, {:?}, "{end}"]"#,
        step.observation, step.reward
    );
    end != "more"
}

fn continuous(seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let mut pendulum = Pendulum::default();
    pendulum.reset(&mut rng)?;
    start(&pendulum, pendulum.state().ok_or("pendulum")?);
    for i in 1..=Pendulum::LIMIT {
        let action = [(4.0 * rng.open01() - 2.0) as f32];
        row(
            pendulum.state().ok_or("state")?,
            action,
            pendulum.step(&action, &mut rng)?,
            i,
            Pendulum::LIMIT,
        );
    }
    let mut car = MountainCarContinuous::default();
    car.reset(&mut rng)?;
    start(&car, car.state().ok_or("car")?);
    for i in 1..=MountainCarContinuous::LIMIT {
        let [_, v] = car.state().ok_or("car")?;
        let action = [if v >= 0.0 { 1.0 } else { -1.0 }];
        if row(
            car.state().ok_or("state")?,
            action,
            car.step(&action, &mut rng)?,
            i,
            MountainCarContinuous::LIMIT,
        ) {
            break;
        }
    }
    Ok(())
}

fn discrete(seed: u64) -> Result<()> {
    let mut rng = Rng::new(seed);
    let mut pole = CartPole::default();
    pole.reset(&mut rng)?;
    start(&pole, pole.state().ok_or("cart")?);
    for i in 1..=CartPole::LIMIT {
        let [_, _, a, w] = pole.state().ok_or("cart")?;
        let action = usize::from(seed.is_multiple_of(2) && a + 0.15 * w > 0.0);
        if row(
            pole.state().ok_or("state")?,
            action,
            pole.step(&action, &mut rng)?.map_observation(|x| x.state),
            i,
            CartPole::LIMIT,
        ) {
            break;
        }
    }
    let mut car = MountainCar::default();
    car.reset(&mut rng)?;
    start(&car, car.state().ok_or("car")?);
    for i in 1..=MountainCar::LIMIT {
        let [_, v] = car.state().ok_or("car")?;
        let action = if seed.is_multiple_of(2) {
            usize::from(v >= 0.0) * 2
        } else {
            1
        };
        if row(
            car.state().ok_or("state")?,
            action,
            car.step(&action, &mut rng)?.map_observation(|x| x.state),
            i,
            MountainCar::LIMIT,
        ) {
            break;
        }
    }
    let mut robot = Acrobot::default();
    robot.reset(&mut rng)?;
    start(&robot, robot.state().ok_or("robot")?);
    for i in 1..=120 {
        let action = rng.index(3).ok_or("empty")?;
        if row(
            robot.state().ok_or("state")?,
            action,
            robot.step(&action, &mut rng)?.map_observation(|x| x.state),
            i,
            Acrobot::LIMIT,
        ) {
            break;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    for seed in 1..=8 {
        discrete(seed)?;
        continuous(seed)?;
    }
    let mut rng = Rng::new(42);
    let mut cliff = CliffWalking::default();
    let state = cliff.reset(&mut rng)?;
    start(&cliff, state.state);
    for action in [1, 3, 2, 0].into_iter().chain([1; 11]).chain([2]) {
        row(
            0,
            action,
            cliff.step(&action, &mut rng)?.map_observation(|x| x.state),
            1,
            0,
        );
    }
    for actions in [&[1, 2][..], &[0, 3, 1, 1, 2, 2, 1, 2][..]] {
        let mut lake = FrozenLake::dry();
        let state = lake.reset(&mut rng)?;
        start(&lake, state.state);
        for &action in actions {
            row(
                0,
                action,
                lake.step(&action, &mut rng)?.map_observation(|x| x.state),
                1,
                100,
            );
        }
    }
    Ok(())
}
