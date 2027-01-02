//! Keep the physical path fixed when comparing external decision budgets.
#![cfg(feature = "rl")]
use arbolearn::{
    rl::{
        Decision, Discrete, Env, EpisodeStart, PerLane, Runner, Step, collect_batch_with,
        options::{Call, Command, Controller, OptionEnv, Options, Stop},
    },
    rng::Rng,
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

fn limit(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

#[derive(Clone, Default)]
struct Task {
    steps: usize,
    signal: Option<Arc<AtomicBool>>,
}

impl Env for Task {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = Infallible;
    fn reset(&mut self, rng: &mut Rng) -> Result<View, Infallible> {
        rng.next_u64();
        self.steps = 0;
        Ok(View::new(0, [0]))
    }
    fn step(&mut self, action: &usize, rng: &mut Rng) -> Result<Step<View>, Infallible> {
        assert_eq!(*action, 0);
        self.steps += 1;
        if self.steps == 3
            && let Some(flag) = &self.signal
        {
            flag.store(true, Ordering::Relaxed);
        }
        for _ in 0..self.steps % 3 {
            rng.next_u64();
        }
        let reward = (rng.next_u64() % 1000 + 1) as f64;
        let obs = View::new(self.steps, [0]);
        Ok(if self.steps == 6 {
            Step::terminal(obs, reward)
        } else {
            Step {
                discount: [0., 0.5, 1.][self.steps % 3],
                ..Step::new(obs, reward)
            }
        })
    }
}

#[derive(Clone)]
struct Program(Command<usize>);
impl Controller<usize> for Program {
    type Error = Infallible;
    fn offer(&self, _: &View, out: &mut Vec<usize>) {
        out.push(2);
    }
    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> Result<(), Infallible> {
        out.extend(calls.iter().map(|c| {
            if c.elapsed == 2 {
                self.0
            } else {
                Command::Act(0)
            }
        }));
        Ok(())
    }
}

fn make(
    stop: Command<usize>,
    cap: usize,
    horizon: usize,
    external: bool,
) -> OptionEnv<Task, Program> {
    let mut task = Task::default();
    let mut options = Options::new(Program(stop), 0.5, limit(cap)).unwrap();
    if external {
        let flag = Arc::new(AtomicBool::new(false));
        options = options.with_interrupt(flag.clone());
        task.signal = Some(flag);
    }
    options
        .environment(task, 43)
        .with_primitive_limit(limit(horizon))
}

fn actor(use_macro: bool) -> impl FnMut(&View, &mut Rng) -> Result<Decision<usize>, Infallible> {
    move |obs, rng| {
        for _ in 0..if use_macro { 3 } else { 1 } {
            rng.next_u64();
        }
        Ok(Decision::new(if obs.state == 1 && use_macro {
            2
        } else {
            0
        }))
    }
}

#[test]
fn overlapping_n_step_labels_and_adjacent_decisions_use_different_successors() {
    use arbolearn::rl::{
        ActionEstimate, ActionQuery, EnvExt, Replay, Simulator, Transition,
        returns::{NStep, bootstrap_returns, lambda_returns},
    };

    // Adjacency follows execution. Observations need no equality test.
    #[derive(Clone, Copy)]
    struct State(usize);

    let gamma = 0.5;
    let rows = [
        Step::new(State(1), 1.),
        Step::new(State(2), 2.),
        Step::terminal(State(3), 8.),
    ]
    .map(|next| Transition {
        observation: State(next.observation.0 - 1),
        action: (),
        info: (),
        next,
    });
    let full = |path: &[Transition<State, ()>]| {
        lambda_returns(path, gamma, 1., |_| panic!("terminal")).unwrap()
    };
    assert_eq!(full(&rows), [4., 6., 8.]);

    // Holding one action gives two adjacent decisions, 0 -> 2 and 2 -> 3.
    let task = Simulator::new(
        |_| Ok::<_, Infallible>(State(0)),
        |&State(i), _: &(), _| Ok(rows[i].next),
    );
    let mut runner = Runner::new(task.repeat(limit(2), gamma).unwrap(), 0);
    let mut act = |_: &State, _: &mut Rng| Ok::<_, Infallible>(Decision::new(()));
    let repeated = [
        runner.step(&mut act).unwrap(),
        runner.step(&mut act).unwrap(),
    ];
    assert_eq!(full(&repeated), [4., 8.]);

    let mut queue = NStep::new(limit(2), gamma).unwrap();
    let mut replay = Replay::new(limit(rows.len()));
    for row in rows {
        queue.push_into(row, &mut replay).unwrap();
    }
    let mut critic = |queries: &[ActionQuery<'_, State, ()>]| {
        assert_eq!(queries.len(), 1);
        assert_eq!(queries[0].observation.0, 2);
        assert!(queries[0].action.is_none());
        Ok::<_, Infallible>(vec![ActionEstimate::bootstrap(8.)])
    };
    let steps = replay.iter().map(|row| &row.next);
    let labels = bootstrap_returns(steps, &mut critic, gamma, 0, None).unwrap();
    assert_eq!(labels, full(&rows));

    // Counterexample. A reset-aware window cannot detect an overlap.
    let window = replay.sequence(0, 0, limit(3)).unwrap();
    let overlap = window.steps().copied().collect::<Vec<_>>();
    assert_eq!(overlap[0].next.observation.0, 2);
    assert_eq!(overlap[1].observation.0, 1);
    assert_eq!(full(&overlap), [3.5, 6.]);
}

#[test]
fn matching_physical_horizons_preserve_rng_score_and_boundary() {
    let seed = 751;
    let start = EpisodeStart::sequence(seed).next().unwrap();
    for (stop, cap, external) in [
        (Command::Act(0), 2, false),
        (Command::Finish, 5, false),
        (Command::Interrupt, 5, false),
        (Command::Act(0), 5, false),
        (Command::Act(0), 5, true),
    ] {
        for horizon in 2..=7 {
            for decisions in 1..=7 {
                let env = || make(stop, cap, horizon, external);
                let left = start.evaluate(env(), &mut actor(true), decisions).unwrap();
                if !external {
                    // The known external shared flag is not an independent clone.
                    let right = start.evaluate(env(), &mut actor(false), decisions).unwrap();
                    let pair = start
                        .paired(env(), &mut actor(true), &mut actor(false), decisions)
                        .unwrap();
                    assert_eq!(pair.episodes, [left, right]);
                    assert_eq!(pair.common_steps, 1);
                }
                let mut runner = [Runner::new(env(), seed).with_time_limit(limit(decisions))];
                let mut lanes = Vec::new();
                collect_batch_with(
                    &mut runner,
                    &mut PerLane::new(|_| actor(true)),
                    left.steps,
                    &mut lanes,
                    |(), env| *env.last().unwrap(),
                )
                .unwrap();
                let rows = &lanes[0];
                let physical = rows.iter().map(|r| r.info.duration.get()).sum::<usize>();
                assert_eq!(physical, runner[0].env().elapsed());
                assert_eq!(
                    left.reward,
                    rows.iter().map(|r| r.info.reward_sum).sum::<f64>()
                );
                assert_eq!(left.end, rows.last().unwrap().next.end);
                let atomic = start
                    .evaluate(Task::default(), &mut actor(false), physical)
                    .unwrap();
                assert_eq!((atomic.reward, atomic.end), (left.reward, left.end));
                if external && horizon > 3 && decisions >= 2 {
                    assert_eq!(rows[1].info.stop, Stop::Interrupted);
                }
            }
        }
    }
}
