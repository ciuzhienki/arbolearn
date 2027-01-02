//! The learner can observe the same backup through edges of different duration.
//! Record the actual outcome while the environment still owns it.

#![cfg(feature = "rl")]

use arbolearn::{
    rl::{
        BatchError, BatchInput, BatchPolicy, Decision, Discrete, End, Env, PoolError, Replay,
        RunError, Runner, RunnerPool, Step, WorkerError, collect_batch_with,
        options::{Error, Info, OptionEnv, Options, Sequences, Stop},
        returns::lambda_returns,
    },
    rng::Rng,
};
use std::{convert::Infallible, num::NonZeroUsize, rc::Rc};

type View = Discrete<usize, usize>;
type Game = OptionEnv<Task, Sequences>;
type Label = Rc<(usize, bool)>;

#[derive(Clone)]
struct Task {
    elapsed: usize,
    terminal: bool,
    fail: bool,
}

fn start() -> View {
    Discrete::new(0, [0])
}

impl Env for Task {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> Result<View, Self::Error> {
        self.elapsed = 0;
        Ok(start())
    }

    fn step(&mut self, &action: &usize, _: &mut Rng) -> Result<Step<View>, Self::Error> {
        self.elapsed += 1;
        // With gamma = 1/2, (2, d=1/2) and [(2, d=1), (0, d=1)]
        // reach the same observation with identical reward and discount.
        Ok(match (self.elapsed, action) {
            (1, 0) => Step {
                discount: 0.5,
                ..Step::new(start(), 2.)
            },
            (2 | 4, 0) => Step::new(Discrete::new(1, [1]), 2.),
            (3, 1) if self.fail => return Err("lost connection"),
            (3, 1) => Step::new(start(), 0.),
            (5, 1) if self.terminal => Step::terminal(start(), 4.),
            (5, 1) => Step {
                discount: 0.5,
                ..Step::new(start(), 4.)
            },
            _ => return Err("unexpected action"),
        })
    }
}

fn count(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

fn runner(terminal: bool, fail: bool) -> Runner<Game> {
    let mut seq = Sequences::default();
    seq.insert(2, [0, 1]).unwrap();
    let task = Task {
        elapsed: 0,
        terminal,
        fail,
    };
    let env = Options::new(seq, 0.5, count(3))
        .unwrap()
        .environment(task, 14)
        .with_primitive_limit(count(5));
    Runner::new(env, 27)
}

struct Actor;

impl BatchPolicy<View> for Actor {
    type Action = usize;
    type Info = Label;
    type Error = Infallible;

    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<usize, Label>>, Self::Error> {
        Ok(inputs
            .iter()
            .map(|input| Decision {
                action: 2,
                info: Rc::new((input.lane(), input.first())),
            })
            .collect())
    }
}

fn capture(env: &Game) -> Info {
    *env.last().unwrap()
}

fn combine(label: Label, env: &Game) -> (Label, Info) {
    (label, capture(env))
}

#[test]
fn equal_steps_keep_distinct_durations_through_collection_reset_and_replay() {
    let mut local = [runner(false, false), runner(true, false)];
    let mut scalar = local.clone();
    let mut pool = RunnerPool::with_capture(local.clone(), capture).unwrap();
    let (mut direct, mut parallel) = (Vec::new(), Vec::new());
    for horizon in [7, 0, 5] {
        collect_batch_with(&mut local, &mut Actor, horizon, &mut direct, combine).unwrap();
        pool.collect_with(&mut Actor, horizon, &mut parallel, |label, outcome| {
            (label, outcome)
        })
        .unwrap();
        assert_eq!(direct, parallel);
        for (lane, (runner, rows)) in scalar.iter_mut().zip(&parallel).enumerate() {
            assert_eq!(rows.len(), horizon);
            for row in rows {
                let first = runner.current().is_none();
                let step = runner
                    .step(&mut |_: &View, _: &mut Rng| Ok::<_, Infallible>(Decision::new(2)))
                    .unwrap();
                assert_eq!(row.next, step.next);
                assert_eq!(*row.info.0, (lane, first));
                assert_eq!(row.info.1, capture(runner.env()));
            }
            if horizon != 7 {
                continue;
            }
            assert_eq!(rows[0].next, rows[1].next);
            assert_eq!(rows[0].info.1.duration.get(), 1);
            assert_eq!(rows[1].info.1.duration.get(), 2);
            assert_eq!(rows[2].info.1.stop, Stop::Boundary);
            assert_eq!(rows[2].info.1.reward_sum, 6.);
            assert_eq!(rows[2].next.reward, 4.);

            let mut replay = Replay::new(count(7));
            replay.extend(rows.iter().cloned());
            let episode = replay.sequence(0, 0, count(7)).unwrap();
            let path = episode.steps().cloned().collect::<Vec<_>>();
            assert_eq!(path.len(), 3);
            assert_eq!(
                path.iter().map(|r| r.info.1.duration.get()).sum::<usize>(),
                5
            );
            let returns = lambda_returns(&path, 0.5, 1., |_| 8.).unwrap();
            if lane == 0 {
                assert_eq!(path[2].next.end, End::Truncated);
                assert_eq!(returns, [2.8125, 3.25, 5.]);
            } else {
                assert_eq!(path[2].next.end, End::Terminated);
                assert_eq!(returns, [2.75, 3., 4.]);
            }
        }
    }
}

#[test]
fn a_failed_prefix_has_no_metadata_and_replacement_preserves_capture() {
    let mut local = [
        runner(false, false),
        runner(false, true),
        runner(true, false),
    ];
    let mut pool = RunnerPool::with_capture(local.clone(), capture).unwrap();
    let (mut direct, mut parallel) = (Vec::new(), Vec::new());
    let failure = RunError::Step(Error::Dynamics("lost connection"));
    let error = collect_batch_with(&mut local, &mut Actor, 5, &mut direct, combine).unwrap_err();
    assert_eq!(
        error,
        BatchError::Lane {
            index: 1,
            error: failure
        }
    );
    // The sequential collector stops at the failed lane. Parallel workers
    // may already have committed later lanes in that round.
    assert_eq!(direct.iter().map(Vec::len).collect::<Vec<_>>(), [2, 1, 1]);
    let mut order = Vec::new();
    let error = pool
        .collect_with(&mut Actor, 5, &mut parallel, |label, info| {
            order.push(label.0);
            (label, info)
        })
        .unwrap_err();
    assert_eq!(
        error,
        PoolError::Workers(vec![(1, WorkerError::Environment(failure))])
    );
    assert_eq!(order, [0, 1, 2, 0, 2]);
    assert_eq!(parallel[0], direct[0]);
    assert_eq!(parallel[1], direct[1]);
    assert_eq!(parallel[2][1].info.1.duration.get(), 2);

    pool.replace(1, runner(false, false)).unwrap();
    pool.collect_with(&mut Actor, 1, &mut parallel, |label, info| (label, info))
        .unwrap();
    let labels = parallel
        .iter()
        .map(|rows| {
            let (label, info) = &rows[0].info;
            (**label, info.duration.get(), info.stop)
        })
        .collect::<Vec<_>>();
    assert_eq!(
        labels,
        [
            ((0, false), 2, Stop::Boundary),
            ((1, true), 1, Stop::Finished),
            ((2, false), 2, Stop::Boundary),
        ]
    );
}
