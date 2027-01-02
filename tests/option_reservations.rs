//! Verify duration bounds against batch execution and settle each reservation at actual cost.
#![cfg(feature = "rl")]

use arbolearn::{
    rl::{
        Discrete, End, Env, Step,
        options::{Combined, Demonstration, Input, Options, Sequences, Skills, Stop, Work},
    },
    rng::Rng,
    root::Reservation,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{
    convert::Infallible,
    num::{NonZeroU64, NonZeroUsize},
};

const GAMMA: f64 = 0.97;
const LENGTHS: [u64; 6] = [1, 2, 3, 5, 2, 4];
type View = Discrete<usize, usize>;
type Fixed = Combined<Sequences, Sequences>;

fn n(steps: usize) -> NonZeroUsize {
    NonZeroUsize::new(steps).unwrap()
}

fn programs() -> Fixed {
    let mut left = Sequences::default();
    left.insert(4, [0]).unwrap();
    left.insert(5, [0, 1]).unwrap();
    left.insert(6, [5, 2]).unwrap();
    left.insert(7, [6, 5]).unwrap();
    let mut right = Sequences::default();
    right.insert(8, [0, 2]).unwrap();
    right.insert(9, [8, 8]).unwrap();
    Combined::new(left, right).unwrap()
}

fn price(w: Work) -> u64 {
    w.decisions + w.environment_steps + w.controller_queries
}

// A fixed option can request one final Finish after exhausting the program.
// An invocation or episode ceiling suppresses that final query.
fn envelope(h: u64, lengths: [u64; 6]) -> Work {
    let mut w = Work {
        decisions: 10,
        environment_steps: 4,
        dynamics_batches: 1,
        ..Work::default()
    };
    for len in lengths {
        w.environment_steps += h.min(len);
        w.dynamics_batches = w.dynamics_batches.max(h.min(len));
        w.controller_queries += h.min(len + 1);
        w.controller_batches = w.controller_batches.max(h.min(len + 1));
    }
    w
}

fn within(used: Work, bound: Work) {
    assert_eq!(used.decisions, bound.decisions);
    assert!(used.environment_steps <= bound.environment_steps);
    assert!(used.controller_queries <= bound.controller_queries);
    assert!(used.dynamics_batches <= bound.dynamics_batches);
    assert!(used.controller_batches <= bound.controller_batches);
}

fn feasible(credits: u64, bound: Work, actual: Work) -> bool {
    let mut remaining = credits;
    let quote = NonZeroU64::new(price(bound)).unwrap();
    let Some(job) = Reservation::charge(&mut remaining, quote) else {
        assert!(credits < quote.get());
        assert_eq!(remaining, credits);
        return false;
    };
    assert_eq!(job.cost(), quote);
    let used = NonZeroU64::new(price(actual)).unwrap();
    assert_eq!(job.settle(used), Some(quote.get() - used.get()));
    assert_eq!(credits - remaining, used.get());
    true
}

fn case<E>(name: &str, task: E, first: u64, starts: u64)
where
    E: Env<Observation = View, Action = usize, Reward = f64> + Clone,
    E::Error: std::fmt::Debug,
{
    for seed in first..first + starts {
        let mut env = task.clone();
        let mut rng = Rng::new(seed);
        let start = env.reset(&mut rng).unwrap();
        for h in [1, 2, 3, 4, 5, 6, 8, 16, 64] {
            let mut exec = Options::new(programs(), GAMMA, n(64)).unwrap();
            let menu = exec.menu(start.clone()).unwrap();
            assert!(menu.actions.iter().copied().eq(0..10));
            let inputs = menu
                .actions
                .into_iter()
                .map(|a| Input::new(start.clone(), a, seed).with_remaining(n(h)))
                .collect::<Vec<_>>();
            let old = envelope(h as u64, [h as u64; 6]);
            let bound = envelope(h as u64, LENGTHS);
            assert_eq!(exec.work_bound(&inputs), Some(bound));
            assert_eq!(exec.work(), Work::default());
            let mut lanes = vec![(env.clone(), rng.clone()); 10];
            let mut commands = vec![Vec::new(); 10];
            let rows = exec
                .run_batch(inputs, |calls, out| {
                    for q in calls {
                        commands[q.lane].push(*q.action);
                        let (e, random) = &mut lanes[q.lane];
                        out.push(e.step(q.action, random)?);
                    }
                    Ok::<_, E::Error>(())
                })
                .unwrap();
            assert!(commands[4..].iter().all(|path| path.first() == Some(&0)));
            let actual = exec.work();
            within(actual, bound);
            within(bound, old);
            let mut recovered = 0;
            for budget in 0..=price(old) {
                let prior = feasible(budget, old, actual);
                let fixed = feasible(budget, bound, actual);
                assert!(!prior || fixed);
                recovered += u64::from(!prior && fixed);
            }
            assert_eq!(recovered, price(old) - price(bound));
            let physical = |a: usize, b: usize| {
                rows[a].next == rows[b].next && rows[a].info.duration == rows[b].info.duration
            };
            let differ = (4..10).filter(|&a| !physical(a, 0)).count();
            let metadata = (4..10).filter(|&a| rows[a] != rows[0]).count();
            let divergent = usize::from(!physical(5, 8));
            if h == 1 {
                assert_eq!((differ, metadata, divergent), (0, 0, 0));
            }
            println!(
                "{name},{seed},{h},{},{},{},{},{},{},{},{differ},{metadata},{divergent},{recovered}",
                price(old),
                price(bound),
                price(actual),
                actual.environment_steps,
                actual.controller_queries,
                actual.dynamics_batches,
                actual.controller_batches
            );
        }
    }
}

fn panel(first: u64, n: u64) {
    println!(
        "\ntask,seed,h,old,static,actual,steps,queries,dynamics_batches,controller_batches,physical,metadata,pair,admitted"
    );
    case("dry-standard", FrozenLake::dry(), first, n);
    case("slippery-standard", FrozenLake::default(), first, n);
    case("slippery-large", FrozenLake::large(), first, n);
    case("dry-cliff", CliffWalking::default(), first, n);
    case("slippery-cliff", CliffWalking::slippery(), first, n);
}

#[test]
#[ignore = "independent smoke"]
fn smoke() {
    panel(71_309_000, 1)
}
#[test]
#[ignore = "first panel"]
fn first() {
    panel(71_301_000, 32)
}
#[test]
#[ignore = "second panel"]
fn second() {
    panel(71_302_000, 32)
}

fn at(s: usize) -> View {
    View::new(s, [0, 1, 2, 3])
}

#[test]
fn identical_first_steps_do_not_prove_equal_commitments() {
    for good in [1, 2] {
        let mut exec = Options::new(programs(), 0.5, n(64)).unwrap();
        let mut run = |id| {
            exec.run(Input::new(at(0), id, 1), |state, a| {
                if state.state == 0 {
                    assert_eq!(*a, 0);
                    Ok::<_, Infallible>(Step::new(at(1), 0.))
                } else {
                    Ok(Step::terminal(at(2), if *a == good { 1. } else { -1. }))
                }
            })
            .unwrap()
        };
        let (x, y) = (run(5), run(8));
        assert_eq!(x.info.duration, y.info.duration);
        assert_eq!(x.next.reward, if good == 1 { 0.5 } else { -0.5 });
        assert_eq!(x.next.reward, -y.next.reward);
    }
}

#[test]
fn deadlines_can_equalize_transitions_but_do_not_remove_control_cost() {
    for hard in [true, false] {
        let run = |id| {
            let mut exec = Options::new(programs(), 0.5, n(64)).unwrap();
            let input = Input::new(at(0), id, 1);
            let input = if hard {
                input.with_remaining(n(1))
            } else {
                input.with_limit(n(1))
            };
            let result = exec
                .run(input, |_, a| {
                    assert_eq!(*a, 0);
                    Ok::<_, Infallible>(Step::new(at(1), 2.))
                })
                .unwrap();
            (result, exec.work())
        };
        let (a, primitive) = run(0);
        let (b, option) = run(5);
        assert_eq!(a.next, b.next);
        assert_eq!(
            a.next.end,
            if hard {
                End::Truncated
            } else {
                End::Continuing
            }
        );
        assert_eq!(
            a.info.stop,
            if hard {
                Stop::Boundary
            } else {
                Stop::Primitive
            }
        );
        assert_eq!(b.info.stop, if hard { Stop::Boundary } else { Stop::Limit });
        assert_eq!(
            (primitive.controller_queries, option.controller_queries),
            (0, 1)
        );
    }
}

#[test]
fn two_learned_commands_can_loop_for_the_whole_horizon() {
    let demo = Demonstration {
        steps: vec![(0, 0), (1, 1)],
        end: 2,
        gain: 1.,
    };
    let library = Skills::discover(&[demo.clone(), demo], [10]).unwrap();
    assert_eq!(library.entries()[0].policy.len(), 2);
    let actor = Combined::new(programs(), &library).unwrap();
    let mut exec = Options::new(actor, 0.97, n(64)).unwrap();
    let input = Input::new(at(0), 10, 0);
    let bound = exec.work_bound(std::slice::from_ref(&input)).unwrap();
    let edge = exec
        .run(input, |s, a| {
            assert_eq!(*a, 0);
            Ok::<_, Infallible>(Step::new(s.clone(), 1.))
        })
        .unwrap();
    assert_eq!(edge.info.stop, Stop::Limit);
    assert_eq!(edge.info.duration, n(64));
    assert_eq!(exec.work(), bound);
}
