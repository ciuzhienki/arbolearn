//! Learn one table from real option outcomes. Use that same table for outer decisions and as a batched intra-option policy.

use arbolearn::rl::{
    Discrete, End, Step, Transition,
    mdp::Empirical,
    options::{Call, Input, Options, PolicyOption, Request, Sequences},
    planning::{Deterministic, FiniteModel, OneStep},
    reanalyze,
};
use arbolearn_device::{Config, Planner, Table};
use std::convert::Infallible;
use std::num::NonZeroUsize;

type Obs = Discrete<usize, usize>;

fn primitive(state: usize) -> Obs {
    Discrete::new(state, [0, 1])
}

fn dynamics(rows: &[Request<'_, usize>], out: &mut Vec<Step<Obs>>) -> Result<(), Infallible> {
    for row in rows {
        let next = row.observation.state + 1;
        let reward = f64::from(*row.action == 0);
        out.push(if next == 4 {
            Step::terminal(Discrete::new(4, []), reward)
        } else {
            Step {
                discount: 0.5,
                ..Step::new(primitive(next), reward)
            }
        });
    }
    Ok(())
}

fn train() -> Table {
    let mut programs = Sequences::default();
    programs.insert(2, [0, 0]).unwrap();
    programs.insert(3, [2, 0]).unwrap();
    let mut options = Options::new(programs, 0.5, NonZeroUsize::new(4).unwrap()).unwrap();
    let inputs: Vec<_> = (0..4)
        .flat_map(|s| (0..4).map(move |a| Input::new(primitive(s), a, 0)))
        .collect();
    let results = options.run_batch(inputs.clone(), dynamics).unwrap();
    let mut world = Empirical::new(5, 4).unwrap();
    for (input, result) in inputs.into_iter().zip(results) {
        world
            .observe(&Transition {
                observation: options.menu(input.observation).unwrap(),
                action: input.action,
                next: result.next.map_observation(|s| options.menu(s).unwrap()),
                info: result.info,
            })
            .unwrap();
    }
    let mdp = world.snapshot(0).unwrap();
    // Effective continuation per primitive is 0.5 * 0.5.
    assert_eq!(
        mdp.action_value(0, 3, 0.5, &[8.; 5]).unwrap(),
        1.3125 + 0.015625 * 8.
    );
    assert_eq!(mdp.action_value(2, 3, 0.5, &[8.; 5]).unwrap(), 1.25);
    let model = FiniteModel::new(&mdp, 0.5, None).unwrap();
    Table::from_finite(&model).unwrap()
}

fn exercise(mut planner: Planner<'_>) {
    let roots = [0, 1, 2, 3, 0].map(|state| Discrete::new(state, [0, 1, 2, 3]));
    let decisions = reanalyze(&mut planner, roots.iter().map(|obs| (23, obs))).unwrap();
    for (decision, root) in decisions.iter().zip(&roots) {
        let expected = match root.state {
            0 | 1 => [1., 0., 1.25, 1.3125],
            2 => [1., 0., 1.25, 1.25],
            _ => [1., 0., 1., 1.],
        };
        assert!(decision.info.qvalues.iter().flatten().copied().eq(expected));
        if root.state < 2 {
            assert_eq!(decision.action, 3);
        }
    }

    // The inner search sees only primitive root actions. Its legal set is a strict subset of the resident table's menu.
    let actor = PolicyOption {
        id: 4,
        policy: planner,
        initiate: |_: &Obs| true,
        terminate: |call: &Call<'_, usize>| call.elapsed >= 2,
    };
    let mut nested = Options::new(actor, 0.5, NonZeroUsize::new(4).unwrap()).unwrap();
    let starts = [(0, 4), (3, 1), (1, 2), (2, 3), (0, 1)];
    let batch = starts
        .map(|(s, n)| Input::new(primitive(s), 4, 5).with_remaining(NonZeroUsize::new(n).unwrap()));
    let rows = nested.run_batch(batch, dynamics).unwrap();
    let expected = [
        (2, End::Continuing, 0.0625),
        (1, End::Terminated, 0.),
        (2, End::Truncated, 0.0625),
        (2, End::Terminated, 0.),
        (1, End::Truncated, 0.25),
    ];
    assert_eq!(rows.len(), expected.len());
    for (row, (steps, end, discount)) in rows.iter().zip(expected) {
        assert_eq!(row.info.duration.get(), steps);
        assert_eq!(row.info.reward_sum, steps as f64);
        assert_eq!(row.next.reward, if steps == 1 { 1. } else { 1.25 });
        assert_eq!(row.next.end, end);
        assert_eq!(row.next.backup(0.5).discount, discount);
    }
    assert_eq!(nested.work().dynamics_batches, 2);
    assert_eq!(nested.work().environment_steps, 8);

    // Outer search expands the option alongside both primitive actions. Keep the primitive horizon in the state so the same position at a different deadline produces a distinct deterministic transition.
    type State = (usize, usize);
    let roots = starts.map(|state| Discrete::new(state, [0, 1, 4]));
    let before = nested.work();
    let mut widths = Vec::new();
    let mut batches = 0;
    let scores = {
        let mut outer = Deterministic::batched(
            0.5,
            |requests: &[arbolearn::model::Input<&State, usize>]| {
                batches += 1;
                let inputs = requests.iter().map(|q| {
                    let (s, n) = *q.parent;
                    Input::new(primitive(s), q.action, 5)
                        .with_remaining(NonZeroUsize::new(n).unwrap())
                });
                nested
                    .run_batch(inputs, |rows, out| {
                        widths.push(rows.len());
                        dynamics(rows, out)
                    })
                    .map(|outcomes| {
                        outcomes
                            .into_iter()
                            .zip(requests)
                            .map(|(outcome, q)| {
                                let left = q.parent.1 - outcome.info.duration.get();
                                outcome.next.map_observation(|s| {
                                    let menu = nested.menu(s).unwrap();
                                    Discrete::new((menu.state, left), menu.actions)
                                })
                            })
                            .collect()
                    })
            },
            |obs| {
                assert_ne!(obs.state.0, 4);
                if obs.state.1 == 0 { 8. } else { 0.5 }
            },
        )
        .unwrap();
        OneStep::new(&mut outer).values(&roots.each_ref()).unwrap()
    };
    assert_eq!(batches, 1);
    assert_eq!(widths, [15, 3]);
    assert_eq!(
        nested.work().environment_steps - before.environment_steps,
        18
    );
    // The effective continuation is 1/4 per primitive. A cutoff uses 8 once, ordinary states use 1/2 and natural terminals use no estimate.
    let expected = [
        [1.125, 0.125, 1.28125],
        [1., 0., 1.],
        [1.125, 0.125, 1.75],
        [1.125, 0.125, 1.25],
        [3., 2., 3.],
    ];
    assert_eq!(scores.len(), expected.len());
    for (row, [a, b, option]) in scores.into_iter().zip(expected) {
        assert_eq!(row.values, [(0, a), (1, b), (4, option)]);
    }
}

#[test]
fn learned_option_edges_and_inner_policy_share_the_device_table() {
    let table = train();
    let config = Config {
        budget: 32,
        gumbel_scale: 0.,
        max_depth: Some(1),
        ..Config::default()
    };
    exercise(table.planner(config));
    #[cfg(feature = "cuda")]
    exercise(table.cuda(0).planner(config));
}

// At each turn only one primitive is legal. An option can include the other player's forced response. The horizon and the actor both belong to the key.
#[test]
fn forced_replies_keep_player_coordinates_and_cutoff_values_in_search_and_replay() {
    use arbolearn::{
        root::{Rule, TreeRule},
        utility::{Utility, ZeroSum},
    };
    use arbolearn_device::{BatchedModel, DecisionSteps, Prediction, Root, VectorTargets};
    let starts = [
        (0, 3),
        (1, 2),
        (2, 2),
        (0, 2),
        (2, 1),
        (3, 2),
        (1, 1),
        (3, 1),
    ];
    let value = |s: usize| {
        if s.is_multiple_of(2) {
            ZeroSum(8.)
        } else {
            ZeroSum(-4.)
        }
    };
    let pair = |x: ZeroSum| [x.of(0), x.of(1)];
    let input = |(s, left), action| {
        Input::new(Discrete::new(s, [0]), action, 0)
            .with_remaining(NonZeroUsize::new(left).unwrap())
    };
    let step = |s: usize| {
        let (reward, discount) = [(1., 1.), (-2., 0.5), (4., 1.), (-3., 1.)][s];
        Step {
            observation: Discrete::new(s + 1, [0]),
            end: if s == 3 {
                End::Terminated
            } else {
                End::Continuing
            },
            reward: ZeroSum(reward),
            discount,
        }
    };
    let mut programs = Sequences::default();
    programs.insert(1, [0, 0]).unwrap();
    let mut options = Options::new(programs, 0.5, NonZeroUsize::new(3).unwrap()).unwrap();
    let initial = starts.map(|state| Prediction {
        state,
        player: state.0 % 2,
        chance: false,
        value: pair(value(state.0)).into(),
        priors: vec![Some(1.); 2],
    });
    let table = BatchedModel::new(initial.into())
        .unwrap()
        .materialize(
            16,
            NonZeroUsize::new(16).unwrap(),
            |&key| key,
            |requests, out| {
                let inputs = requests.iter().map(|q| input(*q.state, q.action));
                let batch = options
                    .run_batch(inputs, |rows, out| {
                        out.extend(rows.iter().map(|r| step(r.observation.state)));
                        Ok::<_, Infallible>(())
                    })
                    .unwrap();
                for (request, result) in requests.iter().zip(batch) {
                    let next = result.next;
                    let s = next.observation.state;
                    let left = request.state.1 - result.info.duration.get();
                    let edge = next.backup(0.5);
                    // A cutoff keeps its value once but cannot be expanded.
                    out.push_slices(
                        (s, left),
                        s % 2,
                        false,
                        &pair(value(s)),
                        [(!next.end.done()).then_some(1.); 2],
                        &pair(edge.reward),
                        edge.discount,
                    );
                }
                Ok::<_, Infallible>(())
            },
        )
        .unwrap();
    let work = options.work();
    assert_eq!((work.decisions, work.environment_steps), (16, 20));
    assert_eq!((work.controller_queries, work.dynamics_batches), (13, 2));

    // Four lanes in time order. The second group starts with a continuation from lane zero. Every other lane has reset.
    let rows = starts.map(|key| {
        let result = options
            .run(input(key, 1), |obs, _| Ok::<_, Infallible>(step(obs.state)))
            .unwrap();
        Transition {
            observation: key.0,
            action: 1,
            next: result.next.map_observation(|s| s.state),
            info: result.info,
        }
    });
    let replay = DecisionSteps::from_transitions(
        &rows,
        4,
        |i, r| (i, r.action, 0.5),
        |_, &s| Some(value(s)),
    )
    .unwrap();
    let config = Config {
        budget: 2,
        max_depth: Some(1),
        gumbel_scale: 0.,
        ..Config::default()
    };
    let roots = (0..starts.len()).map(Root::new).collect::<Vec<_>>();
    // One visit per action. At (1, 2) player one prefers -1.5 to zero in player zero's coordinates. The first and fourth options both give reward zero and effective discount 1/8. Only the fourth hits a cutoff.
    let expected = |first| {
        [first, -1.5, 2.5, 1., 2., -3., 0., -3.]
            .into_iter()
            .flat_map(|x| [x, -x])
            .collect::<Vec<_>>()
    };
    let mut forest = table.search_forest(&roots, config, 2).unwrap();
    let labels = forest.targets(Rule::Visits, Rule::GREEDY).unwrap();
    assert_eq!(labels.value, expected(1.));
    let decisions = forest.decisions(Rule::Visits, Rule::Visits).unwrap();
    let returns = replay.returns(&decisions, 0.5, 1., 2).unwrap();
    assert_eq!(returns, expected(0.25));

    // Only the first option reaches a live decision. Its estimate of 8 mixes with 2 once. The third root excludes the option locally. Player one can still use it at (1, 2), mixing -4 with -1.5 in player zero's units.
    let forced = [(0, 0), (3, 0), (0, 1)].map(|(state, slot)| Root {
        exclude: vec![slot],
        ..Root::new(state)
    });
    let deep = Config {
        budget: 3, // One expansion and a visit to each reply.
        max_depth: Some(2),
        search_single_action: true,
        rule: arbolearn_device::Rule::Uct { c: 1. },
        ..config
    };
    let mut tree = table.search_forest(&forced, deep, 2).unwrap();
    let half = TreeRule::from(Rule::GREEDY).with_trace_decay(0.5);
    let mixed = tree.targets(half, Rule::Visits).unwrap();
    assert_eq!(mixed.value, [0.625, -0.625, 1., -1., -0.375, 0.375]);

    // Use the same initial estimates in replay. The search baseline at (2, 1) already equals its return, which would hide a decay error.
    let frozen = VectorTargets {
        actions: 2,
        players: 2,
        policy: decisions.labels().policy.as_slice(),
        value: &table.values()[..returns.len()],
    };
    let trace = frozen.vtrace(replay.as_steps(), 2).unwrap();
    assert_eq!(trace.run(0.5, 0.5).unwrap(), expected(0.625));

    // Both actions follow the same forced path. At depth one they stop for estimates at different turns. Replace only live values with the exact returns and keep cutoff values unchanged.
    assert_eq!(forest.columns().qvalues[..4], [-1., 1., 1., -1.]);
    let mut values = table.values().to_vec();
    values[..returns.len()].copy_from_slice(&returns);
    let updated = table.with_values(&values).unwrap();
    let corrected = updated.search_columns(&roots, config, 2).unwrap();
    for (q, target) in corrected
        .qvalues
        .as_chunks::<4>()
        .0
        .iter()
        .zip(returns.as_chunks::<2>().0.iter())
    {
        assert_eq!(&q[..2], target);
        assert_eq!(&q[2..], target);
    }
    #[cfg(feature = "cuda")]
    {
        let resident = table.cuda(0);
        let mut tree = resident.search_forest(&forced, deep).unwrap();
        assert_eq!(tree.targets(half, Rule::Visits).unwrap(), mixed);
        assert_eq!(trace.into_cuda(0).run(0.5, 0.5).unwrap(), expected(0.625));
        let mut gpu = resident.search_forest(&roots, config).unwrap();
        assert_eq!(gpu.targets(Rule::Visits, Rule::GREEDY).unwrap(), labels);
        let policy = gpu.decisions(Rule::Visits, Rule::Visits).unwrap();
        let mut trace = policy.vtrace(replay.as_steps()).unwrap();
        assert_eq!(trace.run(0.5, 1.).unwrap(), returns);
        let corrected_gpu = updated.cuda(0).search_columns(&roots, config).unwrap();
        assert_eq!(corrected_gpu.qvalues, corrected.qvalues);
    }
}
