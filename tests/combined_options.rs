//! Compare an outer tree, a complete sweep, and the actual primitive task.
//! The inner planner and the outer planners share the task's enumerated model.
//! Real runners collect a separate replay row for each primitive time limit.

#![cfg(all(feature = "rl", feature = "search"))]

use arbolearn::{
    model::{self, ModelSearch},
    rl::{
        Discrete, End, Env, Step, Transition,
        mdp::Mdp,
        options::{
            Call, Combined, Demonstration, Info, Input, Options, Outcome, PolicyOption, Sequences,
            Skills, Stop,
        },
        planning::{Deterministic, Measured, Model, OneStep, Planner, Play},
    },
    rng::Rng,
    root::{PriorUpdate, PriorValue, Rule},
    search::{Noise, Spec},
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{
    collections::BTreeMap,
    num::{NonZeroU32, NonZeroUsize},
};

type View = Discrete<usize, usize>;
// Keep remaining primitive time in the search handle.
type State = (usize, usize);
type Root = Discrete<State, usize>;

const GAMMA: f64 = 0.5;
const FIXED: usize = 4;
const DETOUR: usize = 5;
const LEARNED: usize = 6;
const PLANNED: usize = 7;

// Change only the continuation objective. Powers of two let all three reduction orders agree exactly on these short paths.
fn weighted(mut row: Step<View>, action: usize) -> Step<View> {
    row.discount *= [0.5, 1., 0.25, 0.125][action];
    row
}

fn estimate(obs: &View) -> f64 {
    assert!(!obs.actions.is_empty());
    8. + obs.state as f64 / 64.
}

fn bootstrap((state, remaining): State) -> f64 {
    if remaining == 0 {
        7.
    } else {
        1. + state as f64 / 64.
    }
}

struct Grid<E> {
    env: E,
    task: Mdp,
}

impl<E> Grid<E>
where
    E: Env<Observation = View, Action = usize, Reward = f64> + Clone,
    E::Error: std::fmt::Debug,
{
    fn reset(&self) -> (E, View) {
        let mut env = self.env.clone();
        let start = env.reset(&mut Rng::new(11)).unwrap();
        (env, start)
    }

    fn step(env: &mut E, action: usize) -> Step<View> {
        weighted(env.step(&action, &mut Rng::new(17)).unwrap(), action)
    }

    // Two successful real episodes reach the same goal. The extra departure into a wall leaves the start unchanged, so it teaches no new goal.
    fn skill(&self, route: &[usize], wall: usize) -> Skills<usize> {
        let paths = [None, Some(wall)].map(|first| {
            let (mut env, mut observation) = self.reset();
            let mut trace = Vec::new();
            for action in first.into_iter().chain(route.iter().copied()) {
                let next = Self::step(&mut env, action);
                trace.push(Transition {
                    observation,
                    action,
                    next: next.clone(),
                    info: (),
                });
                observation = next.observation;
            }
            assert!(observation.actions.is_empty());
            Demonstration::from_rows(&trace, GAMMA, -(route.len() as f64), 0.).unwrap()
        });
        let skills = Skills::discover(&paths, [LEARNED]).unwrap();
        assert_eq!(skills.entries().len(), 1);
        skills
    }

    // Independent oracle for the inner depth-one search. Try each action directly on its own copy of the real task before committing one move.
    fn policy_path(&self) -> Vec<usize> {
        let (mut env, mut view) = self.reset();
        let mut path = Vec::new();
        while path.len() < 3 {
            let mut best = None;
            for &a in &view.actions {
                let next = Self::step(&mut env.clone(), a);
                let value = if next.end.done() {
                    0.
                } else {
                    estimate(&next.observation)
                };
                let q = next.reward + GAMMA * next.discount * value;
                if best.is_none_or(|(_, top)| q > top) {
                    best = Some((a, q));
                }
            }
            let action = best.unwrap().0;
            path.push(action);
            let next = Self::step(&mut env, action);
            if next.end.done() {
                break;
            }
            view = next.observation;
        }
        path
    }

    // Fit no model here. Execute primitive commands in the real grid and back up the observed path without any macro-action or search helper.
    fn oracle(&self, id: usize, horizon: usize, path: &[usize]) -> (Outcome<View>, f64) {
        let (mut env, mut observation) = self.reset();
        let mut rows = Vec::new();
        let mut end = End::Continuing;
        for &action in path.iter().take(horizon) {
            let step = Self::step(&mut env, action);
            rows.push((step.reward, step.discount));
            observation = step.observation;
            if step.end.done() {
                end = step.end;
                break;
            }
            if rows.len() == horizon {
                end = End::Truncated;
            }
        }
        let left = horizon - rows.len();
        let reverse = |leaf| rows.iter().rev().fold(leaf, |v, (r, d)| r + GAMMA * d * v);
        let q = reverse(if end == End::Terminated {
            0.
        } else {
            bootstrap((observation.state, left))
        });
        let reward = reverse(0.);
        let discount =
            rows.iter().map(|(_, d)| d).product::<f64>() * GAMMA.powi(rows.len() as i32 - 1);
        let info = Info {
            duration: NonZeroUsize::new(rows.len()).unwrap(),
            reward_sum: rows.iter().map(|(r, _)| r).sum(),
            stop: if end.done() {
                Stop::Boundary
            } else if id < FIXED {
                Stop::Primitive
            } else {
                Stop::Finished
            },
        };
        (
            Outcome {
                next: Step {
                    observation,
                    end,
                    reward,
                    discount,
                },
                info,
            },
            q,
        )
    }

    // One frozen library drives both live runners and the planner. Charge submitted rows only, since runners issue separate dynamics batches.
    fn replay(&self, skills: &Skills<usize>, route: &[usize]) {
        use arbolearn::rl::{Replay, Runner, collect_batch_with, control::QTable};
        use arbolearn::sampled::WorkRoot;
        use std::num::NonZeroU64;

        let n = route.len();
        let limits = [n - 1, n + 2].map(|x| NonZeroUsize::new(x).unwrap());
        let actor = Options::new(skills, GAMMA, limits[1]).unwrap();
        let (_, start) = self.reset();
        let inputs = limits.map(|h| Input::new(start.clone(), LEARNED, 0).with_remaining(h));
        let price = |w: arbolearn::rl::options::Work| {
            w.decisions + w.environment_steps + w.controller_queries
        };
        let quote = price(actor.work_bound(&inputs).unwrap());
        let mut pool = WorkRoot::new([LEARNED], quote);
        let job = pool.allocate(|_| NonZeroU64::new(quote)).unwrap();
        let mut runners = limits.map(|h| {
            let task = actor
                .clone()
                .environment(self.env.clone(), 13)
                .with_primitive_limit(h);
            Runner::new(task, 11)
        });
        let mut behavior = QTable::default();
        behavior.set(start.state, LEARNED, 1.).unwrap();
        let mut rows = Vec::new();
        collect_batch_with(
            &mut runners,
            &mut behavior.policy(Rule::GREEDY),
            1,
            &mut rows,
            |_, task| *task.last().unwrap(),
        )
        .unwrap();
        let mut replay = Replay::new(NonZeroUsize::new(2).unwrap());
        replay.extend(rows.into_iter().flatten());
        assert_eq!(replay.len(), 2);

        for ((row, cap), lane) in replay.iter().zip(limits).zip(&runners) {
            let span = cap.get().min(n);
            assert_eq!(row.action, LEARNED);
            assert_eq!(row.info.duration.get(), span);
            assert_eq!(
                row.next.end,
                if span < n {
                    End::Truncated
                } else {
                    End::Terminated
                }
            );
            let spent = lane.env().options.work();
            assert_eq!(spent.environment_steps, span as u64);
            // The table uses its initial estimate at truncation and ignores it at a terminal.
            let mut learner = QTable::new(8.).unwrap();
            let update = learner.q_learning(row, 1., GAMMA).unwrap();
            let (mut env, _) = self.reset();
            let direct: Vec<_> = route
                .iter()
                .take(span)
                .map(|a| env.step(a, &mut Rng::new(17)).unwrap())
                .collect();
            let expected = direct
                .iter()
                .rev()
                .fold(8., |v, r| r.backup(GAMMA).apply(v));
            assert_eq!(update.target, expected);
            assert_eq!(learner.value(&start.state, &LEARNED), expected);
        }
        let used = runners
            .iter()
            .map(|lane| price(lane.env().options.work()))
            .sum();
        job.settle(NonZeroU64::new(used).unwrap(), 0.).unwrap();
        // Two unused commands and their two corresponding dynamics calls.
        assert_eq!(pool.remaining(), 4);
        assert_eq!(actor.work(), Default::default());
    }

    fn check(&self, route: &[usize], detour: &[usize], wall: usize) {
        let planned = self.policy_path();
        let mut fixed = route.to_vec();
        fixed.push(wall); // The terminal must suppress this final command.
        let mut sequences = Sequences::default();
        sequences.insert(FIXED, fixed.iter().copied()).unwrap();
        sequences.insert(DETOUR, detour.iter().copied()).unwrap();
        let mut inner = Planner::new(
            Measured::new(
                Deterministic::new(
                    GAMMA,
                    |&s: &usize, a| {
                        self.task
                            .sample(s, a, &mut Rng::new(23))
                            .map(|t| weighted(t, a))
                    },
                    estimate,
                )
                .unwrap(),
            ),
            16,
        )
        .with_rule(Rule::Argmax);
        inner.play = Play::Mode;
        inner.spec.noise = Noise::Zero;
        let actor = PolicyOption {
            id: PLANNED,
            policy: inner.recurrent().with_horizon(NonZeroU32::MIN),
            initiate: |obs: &View| obs.state == self.task.start(),
            terminate: |call: &Call<'_, usize>| call.elapsed == 3,
        };
        let library = self.skill(route, wall);
        let skills = Combined::new(&library, sequences).unwrap();
        self.replay(&library, route);
        let controllers = Combined::new(actor, skills).unwrap();
        let mut options =
            Options::new(controllers, GAMMA, NonZeroUsize::new(fixed.len()).unwrap()).unwrap();
        let (_, start) = self.reset();
        let menu = options.menu(start.clone()).unwrap().actions;
        assert_eq!(menu, [0, 1, 2, 3, PLANNED, LEARNED, FIXED, DETOUR]);
        let n = route.len();
        let roots = [1, 3, 4, n - 1, n, n + 2].map(|h| Root::new((start.state, h), menu.clone()));
        let mut table = BTreeMap::new();
        let mut simulated = 0;
        let mut queries = 0;
        let mut planned_steps = 0;
        for obs in &roots {
            for &action in &obs.actions {
                let script = match action {
                    FIXED => fixed.as_slice(),
                    DETOUR => detour,
                    LEARNED => route,
                    PLANNED => &planned,
                    _ => std::slice::from_ref(&action),
                };
                let (result, q) = self.oracle(action, obs.state.1, script);
                let duration = result.info.duration.get();
                simulated += duration;
                if action >= FIXED {
                    queries += duration + usize::from(result.info.stop == Stop::Finished);
                }
                if action == PLANNED {
                    planned_steps += duration;
                }
                table.insert((obs.state.1, action), (result, q));
            }
        }
        assert_eq!(table[&(n - 1, FIXED)].0.next.end, End::Truncated);
        assert_eq!(table[&(n, FIXED)].0.next.end, End::Terminated);
        assert_eq!(table[&(n + 2, FIXED)].0.info.duration.get(), n);
        let counts = {
            let model = Deterministic::batched(
                GAMMA,
                |requests: &[model::Input<&State, usize>]| {
                    let inputs = requests.iter().map(|q| {
                        assert_eq!(q.parent.0, start.state);
                        Input::new(start.clone(), q.action, 19)
                            .with_remaining(NonZeroUsize::new(q.parent.1).unwrap())
                    });
                    let outcomes = options
                        .run_batch(inputs, |rows, out| {
                            for row in rows {
                                let t = self.task.sample(
                                    row.observation.state,
                                    *row.action,
                                    &mut Rng::new(29),
                                )?;
                                out.push(weighted(t, *row.action));
                            }
                            Ok::<_, arbolearn::rl::mdp::Error>(())
                        })
                        .unwrap();
                    Ok::<_, ()>(
                        outcomes
                            .into_iter()
                            .zip(requests)
                            .map(|(result, q)| {
                                let h = q.parent.1;
                                assert_eq!(result, table[&(h, q.action)].0);
                                let left = h - result.info.duration.get();
                                result.next.map_observation(|obs| {
                                    let obs = options.menu(obs).unwrap();
                                    Root::new((obs.state, left), obs.actions)
                                })
                            })
                            .collect(),
                    )
                },
                |obs: &Root| {
                    assert!(!obs.actions.is_empty());
                    bootstrap(obs.state)
                },
            )
            .unwrap();
            let mut measured = Measured::new(model);
            let sweep = OneStep::new(&mut measured)
                .values(&roots.each_ref())
                .unwrap();
            let mut initial = Vec::new();
            measured.initial(&roots.each_ref(), &mut initial);
            let mut trees = initial
                .iter()
                .map(|p| {
                    let mut tree =
                        ModelSearch::new_with_horizon(p, Default::default(), NonZeroU32::MIN)
                            .unwrap();
                    let mut spec = Spec::halving(64);
                    spec.noise = Noise::Zero;
                    tree.begin(spec).unwrap();
                    tree
                })
                .collect::<Vec<_>>();
            model::lockstep_bounded(&mut trees, &mut measured, 1, 3, || false).unwrap();
            for ((tree, row), obs) in trees.iter().zip(sweep).zip(&roots) {
                let result = tree.outcome();
                let mut z = 0.;
                for &(action, q) in &row.values {
                    let expected = table[&(obs.state.1, action)].1;
                    assert_eq!(q, expected);
                    assert_eq!(
                        result.root_node().edge(action).unwrap().value(),
                        Some(expected)
                    );
                    z += expected.exp();
                }
                // The root pays KL(pi || uniform) once, independently of the number of primitive steps taken on its selected edge.
                let soft = PriorUpdate::new(1.).with_value(PriorValue::Soft);
                let (target, cost) = result.targets_with_cost(soft).unwrap();
                let ordinary: f64 = target
                    .policy
                    .iter()
                    .map(|&(a, p)| p * table[&(obs.state.1, a)].1)
                    .sum();
                let value = (z / menu.len() as f64).ln();
                assert!((target.value.unwrap() - value).abs() < 1e-12);
                assert!((row.targets_with(soft).unwrap().value.unwrap() - value).abs() < 1e-12);
                assert!((cost.apply(ordinary).unwrap() - value).abs() < 1e-12);
                assert!(ordinary > value);
            }
            measured.counts()
        };
        // Both outer methods expand each candidate once. Repeated visits to a depth-one leaf pay no extra model or primitive charges.
        assert_eq!(counts.initial_rows, 2 * roots.len());
        assert_eq!(counts.recurrent_rows, 2 * table.len());
        let work = options.work();
        assert_eq!(work.decisions, counts.recurrent_rows as u64);
        assert_eq!(work.environment_steps, 2 * simulated as u64);
        assert_eq!(work.controller_queries, 2 * queries as u64);
        assert!(work.dynamics_batches < work.environment_steps);
        let nested = inner.evaluator.counts();
        assert_eq!(nested.initial_rows, 2 * planned_steps);
        assert_eq!(nested.recurrent_rows, 4 * nested.initial_rows);
        assert!(nested.initial_batches < nested.initial_rows);
    }
}

#[test]
fn lake_holes_stop_an_option_but_a_deadline_keeps_the_bootstrap() {
    let env = FrozenLake::dry();
    let task = env.model().unwrap();
    Grid { env, task }.check(&[1, 1, 2, 2, 1, 2], &[2, 1, 0], 0);
}

#[test]
fn falling_off_the_cliff_charges_the_penalty_and_keeps_the_option_running() {
    let env = CliffWalking::default();
    let task = env.model().unwrap();
    let mut route = vec![0];
    route.extend([1; 11]);
    route.push(2);
    Grid { env, task }.check(&route, &[0, 1, 2, 0], 3);
}
