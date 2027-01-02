//! A new root must not inherit rounding error from the order of prior observations.
#![cfg(feature = "rl")]

use arbolearn::rl::{
    Discrete, Step, Transition,
    mdp::{Empirical, FitError},
    options::{Input, Options, Sequences, Stop},
};
use arbolearn::root::{Branch, Rule};
use std::{
    convert::Infallible,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type View = Discrete<usize, usize>;

fn world() -> Empirical {
    let mut data = Empirical::new(3, 3).unwrap();
    for (state, actions, action, next) in [
        (0, vec![0, 1], 0, Step::new(View::new(1, [2]), 0.25)),
        (1, vec![2], 2, Step::terminal(View::new(2, []), 0.)),
    ] {
        data.observe(&Transition {
            observation: View::new(state, actions),
            action,
            next,
            info: (),
        })
        .unwrap();
    }
    data
}

#[test]
fn replaying_interrupted_prefixes_preserves_the_next_plan() {
    let gamma = 0.97;
    let m = 2_f64.powi(54);
    let flag = Arc::new(AtomicBool::new(false));
    let mut program = Sequences::default();
    program.insert(1, [0; 4]).unwrap();
    let mut options = Options::new(program, gamma, NonZeroUsize::new(4).unwrap())
        .unwrap()
        .with_interrupt(flag.clone());
    let rows = [(1, m), (2, 1.), (3, -m)].map(|(elapsed, reward)| {
        flag.store(false, Ordering::Relaxed);
        let start = View::new(0, [0]);
        let observation = options.menu(start.clone()).unwrap();
        let mut ticks = 0;
        let result = options
            .run(Input::new(start, 1, 0), |_, _| {
                ticks += 1;
                let view = if ticks == elapsed {
                    flag.store(true, Ordering::Relaxed);
                    View::new(1, [2])
                } else {
                    View::new(0, [0])
                };
                Ok::<_, Infallible>(Step::new(view, if ticks == 1 { reward } else { 0. }))
            })
            .unwrap();
        assert_eq!(result.info.stop, Stop::Interrupted);
        assert_eq!(result.info.duration.get(), elapsed);
        Transition {
            observation,
            action: 1,
            next: result.next,
            info: result.info,
        }
    });
    assert_eq!(options.work().environment_steps, 6);
    let mean = |values: &[f64]| Branch::from_returns((), values).unwrap().value;
    let reward = mean(&rows.each_ref().map(|row| row.next.reward));
    let discount = mean(&rows.each_ref().map(|row| row.next.continuation()));
    assert_eq!(reward, 1. / 3.);
    for order in [
        [0, 1, 2],
        [0, 2, 1],
        [1, 0, 2],
        [1, 2, 0],
        [2, 0, 1],
        [2, 1, 0],
    ] {
        let mut data = world();
        for &i in &order {
            data.observe(&rows[i]).unwrap();
            let _ = data.snapshot(0).unwrap();
        }
        let model = data.snapshot(0).unwrap();
        let plan = model.lookahead(gamma, 2, Rule::GREEDY, None).unwrap();
        assert_eq!(plan.source.at(0).unwrap().greedy(), Some(1), "{order:?}");
        let [edge] = model.outcomes(0, 1).unwrap() else {
            panic!()
        };
        assert_eq!(
            (edge.reward, edge.discount),
            (reward, discount),
            "{order:?}"
        );
    }
}

#[test]
fn snapshot_clone_and_failed_observation_do_not_change_the_totals() {
    let mut data = world();
    let sample = |reward, discount| Transition {
        observation: View::new(0, [1, 0]),
        action: 1,
        next: Step {
            discount,
            ..Step::new(View::new(1, [2]), reward)
        },
        info: (),
    };
    let large = f64::MAX;
    let tiny = f64::from_bits(1);
    for x in [large, large] {
        data.observe(&sample(x, tiny)).unwrap();
    }
    let initial = data.snapshot(0).unwrap();
    data.observe(&sample(1., 0.)).unwrap();
    let frozen = data.clone();
    assert_eq!(data.observe(&sample(-large, 1.1)), Err(FitError::Discount));
    assert_eq!(data.observe(&sample(f64::NAN, 0.)), Err(FitError::Reward));
    assert_eq!(data.visits(0, 1), 3);
    for x in [-large, -large] {
        data.observe(&sample(x, 0.)).unwrap();
    }
    let snapshot = data.snapshot(0).unwrap();
    let row = snapshot.outcomes(0, 1).unwrap()[0];
    assert_eq!(row.reward, 0.2);
    assert_eq!(row.discount, 0.);
    assert_eq!(initial.outcomes(0, 1).unwrap()[0].reward, large);
    assert_eq!(frozen.visits(0, 1), 3);
    let old = frozen.snapshot(0).unwrap().outcomes(0, 1).unwrap()[0];
    assert_eq!(
        old.reward,
        Branch::from_returns((), &[large, large, 1.]).unwrap().value
    );
    assert_eq!(old.discount, tiny);
}
