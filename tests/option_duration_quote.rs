//! Reserve controller and dynamics work separately while preserving stop semantics.
#![cfg(feature = "rl")]

use arbolearn::rl::{
    Discrete, End, Step,
    options::{Call, Combined, Command, Controller, Error, Input, Options, Sequences, Stop, Work},
};
use std::{
    convert::Infallible,
    num::NonZeroUsize,
    sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    },
};

type View = Discrete<usize, usize>;
fn n(steps: usize) -> NonZeroUsize {
    NonZeroUsize::new(steps).unwrap()
}
fn at(s: usize) -> View {
    View::new(s, [0, 1])
}
fn request(id: usize) -> Input<usize> {
    Input::new(at(0), id, 3)
}
fn fixed() -> Combined<Sequences, Sequences> {
    let mut a = Sequences::default();
    a.insert(2, [0]).unwrap();
    a.insert(3, [2, 1]).unwrap();
    a.insert(4, [3, 3]).unwrap();
    let mut b = Sequences::default();
    b.insert(5, [1, 0, 1]).unwrap();
    Combined::new(a, b).unwrap()
}

#[test]
fn quotes_include_the_final_query_only_before_an_external_ceiling() {
    for (id, length) in [(0, 1), (2, 1), (3, 2), (4, 4), (5, 3)] {
        for remaining in 1..=6 {
            for limit in 1..=6 {
                let mut options = Options::new(fixed(), 0.5, n(5)).unwrap();
                let input = request(id)
                    .with_remaining(n(remaining))
                    .with_limit(n(limit));
                let bound = options.work_bound(std::slice::from_ref(&input)).unwrap();
                let cap = 5.min(remaining).min(limit);
                let steps = length.min(cap);
                let queries = if id == 0 { 0 } else { (length + 1).min(cap) };
                assert_eq!(
                    bound,
                    Work {
                        decisions: 1,
                        environment_steps: steps as u64,
                        dynamics_batches: steps as u64,
                        controller_queries: queries as u64,
                        controller_batches: queries as u64,
                    }
                );
                assert_eq!(options.work(), Work::default());
                let reply = options
                    .run(input, |s, a| {
                        Ok::<_, Infallible>(Step::new(at(s.state + 1), *a as f64))
                    })
                    .unwrap();
                assert_eq!(options.work(), bound);
                assert_eq!(reply.info.duration, n(steps));
                let expected = if steps == remaining {
                    Stop::Boundary
                } else if id == 0 {
                    Stop::Primitive
                } else if steps == cap {
                    Stop::Limit
                } else {
                    Stop::Finished
                };
                assert_eq!(reply.info.stop, expected);
                assert_eq!(
                    reply.next.end,
                    if steps == remaining {
                        End::Truncated
                    } else {
                        End::Continuing
                    }
                );
            }
        }
    }
}

#[test]
fn invalid_programs_decline_the_quote_without_dispatch() {
    let actor = fixed();
    let (left, _) = actor.clone().into_controllers();
    let single = Options::new(left, 1., n(32)).unwrap();
    let pair = Options::new(actor, 1., n(32)).unwrap();
    for bad in [
        request(99),
        Input::new(View::new(0, [1]), 4, 3),
        Input::new(View::new(0, []), 4, 3),
    ] {
        assert_eq!(single.work_bound(std::slice::from_ref(&bad)), None);
        assert_eq!(pair.work_bound(&[request(0), bad]), None);
    }
    assert_eq!(pair.work(), Work::default());
}

#[test]
fn an_interrupt_or_lost_continuation_can_cost_less_than_the_bound() {
    let flag = Arc::new(AtomicBool::new(true));
    let mut options = Options::new(fixed(), 0.5, n(64))
        .unwrap()
        .with_interrupt(flag.clone());
    let quote = options.work_bound(&[request(4)]).unwrap();
    assert_eq!((quote.environment_steps, quote.controller_queries), (4, 5));
    assert_eq!(
        options.run(request(4), |_, _| Err::<Step<View>, _>("must not run")),
        Err(Error::Cancelled)
    );
    assert_eq!(options.work(), Work::default());
    flag.store(false, Ordering::Relaxed);
    let result = options
        .run(request(4), |_, _| {
            flag.store(true, Ordering::Relaxed);
            Ok::<_, Infallible>(Step::new(at(1), 1.))
        })
        .unwrap();
    assert_eq!(result.info.stop, Stop::Interrupted);
    assert_eq!(options.work().controller_queries, 1);
    assert_eq!(options.work().environment_steps, 1);
    flag.store(false, Ordering::Relaxed);
    let result = options
        .run(request(4), |_, _| {
            Ok::<_, Infallible>(Step::new(View::new(1, [0]), 1.))
        })
        .unwrap();
    assert_eq!(result.info.stop, Stop::Finished);
    assert_eq!(result.info.duration, n(1));
    assert_eq!(options.work().controller_queries, 3);
    assert_eq!(options.work().environment_steps, 2);
}

struct Early;
impl Controller<usize> for Early {
    type Error = Infallible;
    fn offer(&self, _: &View, out: &mut Vec<usize>) {
        out.push(2);
    }
    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Self::Error> {
        out.extend(calls.iter().map(|_| Command::Finish));
        Ok(())
    }
}

#[test]
fn a_default_controller_can_fail_before_its_first_primitive() {
    let mut options = Options::new(Early, 1., n(8)).unwrap();
    let quote = options.work_bound(&[request(2)]).unwrap();
    assert_eq!((quote.environment_steps, quote.controller_queries), (8, 8));
    assert_eq!(
        options.run(request(2), |_, _| Err::<Step<View>, _>("must not run")),
        Err(Error::Empty { lane: 0 })
    );
    assert_eq!(options.work().environment_steps, 0);
    assert_eq!(options.work().controller_queries, 1);
}

#[cfg(target_pointer_width = "64")]
#[test]
fn full_width_lengths_avoid_materialization_and_query_overflow() {
    let mut seq = Sequences::default();
    seq.insert(2, [0]).unwrap();
    for id in 3..=65 {
        seq.insert(id, [id - 1, id - 1]).unwrap();
    }
    seq.insert(66, 2..=65).unwrap(); // usize::MAX
    seq.insert(67, 3..=65).unwrap(); // usize::MAX - 1
    let options = Options::new(seq, 1., NonZeroUsize::MAX).unwrap();
    for id in [66, 67] {
        let quote = options.work_bound(&[request(id)]).unwrap();
        assert_eq!(quote.controller_queries, u64::MAX);
        assert_eq!(quote.environment_steps, u64::MAX - u64::from(id == 67));
    }
    assert!(options.work_bound(&[request(67), request(0)]).is_some());
    // Environment rows still fit, but the second program adds two queries.
    assert_eq!(options.work_bound(&[request(67), request(2)]), None);
    assert_eq!(options.work_bound(&[request(66), request(0)]), None);
}
