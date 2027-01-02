//! Optional tests of the actual Gymnasium bridge, including a task outside the native catalog.

#![cfg(test)]

use arbolearn::rl::{Decision, Discrete, End, Env};
use arbolearn::rng::Rng;
use arbolearn_envs::{IDS, Space, Task, Value, remote::Remote};
use std::process::Command;
use std::time::Duration;

fn start(id: &str) -> Remote {
    Remote::spawn(
        Command::new("python3")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/python/gym_worker.py"))
            .arg(id),
        Duration::from_secs(15),
    )
    .unwrap()
}

#[test]
#[ignore = "requires Gymnasium"]
fn standard_ids_return_valid_observations_and_time_limits() {
    for id in IDS {
        let mut env = start(id);
        let spec = env.spec();
        let reference = arbolearn_envs::make(id).unwrap().spec();
        assert_eq!(spec.id, reference.id);
        assert_eq!(spec.max_steps, reference.max_steps);
        assert_eq!(spec.action, reference.action);
        let mut rng = Rng::new(66);
        for _ in 0..3 {
            let mut obs = env.reset(&mut rng).unwrap();
            for _ in 0..200 {
                let action = match &spec.action {
                    Space::Discrete(_) => Value::Index(obs.actions[0]),
                    Space::Box(bounds) => Value::Vector(vec![0.0; bounds.len()]),
                };
                let step = env.step(&action, &mut rng).unwrap();
                assert!(step.observation.valid(&spec, step.end == End::Terminated));
                if step.end.done() {
                    break;
                }
                obs = step.observation;
            }
        }
        println!("{id} checked");
    }
}

#[test]
#[ignore = "requires Gymnasium"]
fn continuous_typed_session_replays_a_seed_and_keeps_the_last_frame() {
    let mut task = start("Pendulum-v1").typed::<[f32; 3], [f32; 1]>().unwrap();
    let a = task.reset(&mut Rng::new(711)).unwrap();
    let b = task.reset(&mut Rng::new(711)).unwrap();
    assert_eq!(a, b);
    let mut runner = task.runner(526);
    let mut control = |_: &[f32; 3], _: &mut Rng| Ok::<_, ()>(Decision::new([0.4]));
    for i in 1..=200 {
        let step = runner.step(&mut control).unwrap().next;
        assert_eq!(
            step.end,
            if i == 200 {
                End::Truncated
            } else {
                End::Continuing
            }
        );
        assert_eq!(step.continuation(), 1.0);
    }
}

#[test]
#[ignore = "requires Gymnasium"]
fn taxi_preserves_a_changing_action_mask() {
    let mut task = start("Taxi-v3")
        .typed::<Discrete<usize, usize>, usize>()
        .unwrap();
    let mut rng = Rng::new(19);
    let mut obs = task.reset(&mut rng).unwrap();
    assert_eq!(task.spec().action, Space::Discrete(6));
    assert!(!obs.actions.is_empty() && obs.actions.len() < 6);
    let forbidden = (0..6).find(|a| !obs.actions.contains(a)).unwrap();
    assert!(task.step(&forbidden, &mut rng).is_err());
    let initial = obs.actions.clone();
    let mut changed = false;
    for _ in 0..100 {
        let action = obs.actions[rng.index(obs.actions.len()).unwrap()];
        let step = task.step(&action, &mut rng).unwrap();
        obs = step.observation;
        changed |= obs.actions != initial;
        if step.end.done() {
            break;
        }
    }
    assert!(changed);
}
