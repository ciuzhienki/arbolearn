use super::*;
use crate::rl::{
    options::{self, Options, Sequences, Stop},
    planning::{OneStep, Planner},
    reanalyze,
};
use crate::search::Noise;
use std::{
    cell::{Cell, RefCell},
    convert::Infallible,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type View = Discrete<usize, usize>;
type Request<'a> = Input<&'a usize, usize>;

fn simulate(&state: &usize, action: usize) -> Result<Step<View>, &'static str> {
    let reward = action as f64;
    let next = state + 1;
    if action == 0 || next == 4 {
        return Ok(Step::terminal(Discrete::new(next, []), reward));
    }
    if action > 3 {
        return Err("illegal action");
    }
    Ok(Step {
        observation: Discrete::new(next, [0, 1, 2, 3]),
        reward,
        discount: if action == 2 { 0. } else { 0.5 },
        end: if action == 1 {
            End::Truncated
        } else {
            End::Continuing
        },
    })
}

#[test]
fn depth_one_and_recurrent_orders_match_scalar_dynamics_at_every_width() {
    let roots = [
        Discrete::new(0, [0, 1, 2, 3]),
        Discrete::new(1, [1, 3]),
        Discrete::new(2, [0, 3]),
    ];
    let starts = || roots.iter().enumerate().map(|(i, obs)| (i as u64, obs));
    let scalar: Deterministic<_, _, _> = Deterministic::new(0.5, simulate, |_| 8.).unwrap();
    let mut reference = Planner::new(scalar, 16);
    reference.spec.noise = Noise::Zero;
    let scores = reference.one_step().values(&roots.each_ref()).unwrap();
    assert_eq!(
        scores.first().unwrap().values,
        [(0, 0.), (1, 3.), (2, 2.), (3, 5.)]
    );
    let decisions = reanalyze(&mut reference.recurrent(), starts()).unwrap();
    for limit in [1, 3, 32] {
        let calls = RefCell::new(Vec::new());
        let model = Deterministic::batched(
            0.5,
            |batch: &[Request<'_>]| {
                calls.borrow_mut().push(batch.len());
                batch.iter().map(|q| simulate(q.parent, q.action)).collect()
            },
            |_| 8.,
        )
        .unwrap();
        let mut planner = Planner::new(model, 16).with_batch_limit(limit);
        planner.spec.noise = Noise::Zero;
        assert_eq!(
            planner.one_step().values(&roots.each_ref()).unwrap(),
            scores
        );
        assert_eq!(calls.borrow().len(), 8_usize.div_ceil(limit));
        assert_eq!(calls.borrow().iter().sum::<usize>(), 8);
        calls.borrow_mut().clear();
        assert_eq!(
            reanalyze(&mut planner.recurrent(), starts()).unwrap(),
            decisions
        );
        assert!(!calls.borrow().is_empty());
        assert!(calls.borrow().iter().all(|&n| (1..=limit).contains(&n)));
        if limit > 1 {
            assert!(calls.borrow().iter().any(|&n| n > 1));
        }
    }
}

#[test]
fn malformed_replies_never_enter_estimation_and_a_new_root_clears_the_cause() {
    let count = Cell::new(0);
    let estimated = Cell::new(0);
    let mut model = Deterministic::batched(
        0.5,
        |_: &[Request<'_>]| {
            if count.get() == 0 {
                return Err("offline");
            }
            Ok(vec![simulate(&0, 3)?; count.get()])
        },
        |obs| {
            if obs.state > 0 {
                estimated.set(estimated.get() + 1);
            }
            8.
        },
    )
    .unwrap();
    let root = Discrete::new(0, [1, 3]);
    for size in [0, 1, 3] {
        count.set(size);
        let expected = if size == 0 {
            PlanError::Model
        } else {
            PlanError::Search(Error::EvaluationCount)
        };
        assert_eq!(OneStep::new(&mut model).values(&[&root]), Err(expected));
        assert_eq!(
            model.last_error().copied(),
            (size == 0).then_some("offline")
        );
        assert_eq!(estimated.get(), 0);
    }
    count.set(2);
    assert_eq!(OneStep::new(&mut model).values(&[&root]).unwrap().len(), 1);
    assert_eq!(estimated.get(), 2);
}

#[test]
fn a_zero_discount_does_not_hide_a_malformed_terminal_row() {
    let invalid = |_: &[Request<'_>]| {
        Ok::<_, ()>(vec![Step {
            discount: 1.25,
            ..Step::terminal(Discrete::new(1, []), 0.)
        }])
    };
    assert!(matches!(
        Deterministic::batched(f64::NAN, invalid, |_| 0.),
        Err(PlanError::Search(Error::InvalidDiscount))
    ));
    let mut model = Deterministic::batched(0., invalid, |obs| {
        assert_eq!(obs.state, 0);
        0.
    })
    .unwrap();
    assert_eq!(
        OneStep::new(&mut model).values(&[&Discrete::new(0, [1])]),
        Err(PlanError::Search(Error::InvalidDiscount))
    );
}

#[test]
fn cancellation_is_atomic_and_interrupted_search_backs_up_the_observed_prefix() {
    let signal = Arc::new(AtomicBool::new(true));
    let mut plans = Sequences::default();
    plans.insert(2, [0, 0, 0]).unwrap();
    let mut actor = Options::new(plans, 0.5, NonZeroUsize::new(3).unwrap())
        .unwrap()
        .with_interrupt(signal.clone());
    let widths = RefCell::new(Vec::new());
    let mut model = Deterministic::batched(
        0.5,
        |batch: &[Request<'_>]| {
            let inputs = batch
                .iter()
                .map(|q| options::Input::new(Discrete::new(*q.parent, [0]), q.action, 7));
            let outcomes = actor.run_batch(inputs, |requests, out| {
                widths.borrow_mut().push(requests.len());
                for item in requests {
                    let next = item.observation.state + 1;
                    if next == 2 {
                        signal.store(true, Ordering::Relaxed);
                    }
                    out.push(if next == 4 {
                        Step::terminal(Discrete::new(next, []), 1.)
                    } else {
                        Step {
                            discount: 0.5,
                            ..Step::new(Discrete::new(next, [0]), 1.)
                        }
                    });
                }
                Ok::<_, Infallible>(())
            })?;
            let stops = outcomes
                .iter()
                .map(|row| (row.info.stop, row.info.duration.get()));
            assert!(stops.eq([
                (Stop::Primitive, 1),
                (Stop::Interrupted, 2),
                (Stop::Boundary, 1)
            ]));
            outcomes
                .into_iter()
                .map(|row| {
                    let mut next = row.next;
                    next.observation =
                        actor.menu(next.observation).map_err(options::Error::Menu)?;
                    Ok(next)
                })
                .collect::<Result<Vec<_>, options::Error<Infallible, Infallible>>>()
        },
        |obs| {
            assert_ne!(obs.state, 4);
            8.
        },
    )
    .unwrap();
    let roots = [Discrete::new(0, [0, 2]), Discrete::new(3, [2])];
    let evaluate = |model: &mut _| OneStep::new(model).values(&roots.each_ref());
    assert_eq!(evaluate(&mut model), Err(PlanError::Model));
    assert_eq!(model.last_error(), Some(&options::Error::Cancelled));
    assert!(widths.borrow().is_empty());
    signal.store(false, Ordering::Relaxed);
    let scores = evaluate(&mut model).unwrap();
    assert!(model.last_error().is_none());
    assert_eq!(*widths.borrow(), [3, 1]);
    // Effective discount 1/4 per primitive. The option took two steps.
    assert_eq!(scores.first().unwrap().values, [(0, 3.), (2, 1.75)]);
    assert_eq!(scores.last().unwrap().values, [(2, 1.)]);
}
