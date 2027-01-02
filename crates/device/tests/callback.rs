//! A finite table and the callback engine must be interchangeable when given the same predictions.

use arbolearn_device::{
    BatchedModel, CallbackError, Config, Edge, Error, Expansion, Prediction, Root, RootPolicy,
    Rule, State, Table, Transition, TransitionBatch,
};

#[path = "callback/leaves.rs"]
mod leaves;
#[path = "callback/limit.rs"]
mod limit;
#[path = "callback/logits.rs"]
mod logits;
#[path = "callback/materialize.rs"]
mod materialize;
#[path = "callback/repeated.rs"]
mod repeated;
#[path = "callback/scheduler.rs"]
mod scheduler;
#[path = "callback/single.rs"]
mod single;
#[path = "callback/span.rs"]
mod span;

#[derive(Debug)]
struct Handle(usize);

fn states() -> Vec<State> {
    let edge = |child, prior, amount| {
        Some(Edge {
            child,
            prior,
            reward: vec![amount, 1. - amount],
            discount: 0.75,
        })
    };
    vec![
        State {
            player: 0,
            chance: false,
            value: vec![0.1, 0.2],
            actions: vec![edge(1, 2., 1.), edge(2, 4., 0.), edge(3, 1., -1.)],
        },
        State {
            player: 0,
            chance: true,
            value: vec![0.25, 0.5],
            actions: vec![edge(2, 1., 2.), None, edge(3, 3., -2.)],
        },
        State {
            player: 1,
            chance: false,
            value: vec![0.3, 0.7],
            actions: vec![None, edge(0, 0., -0.5), edge(3, 0., 3.)],
        },
        State {
            player: 0,
            chance: false,
            value: vec![-1., 2.],
            actions: vec![None; 3],
        },
    ]
}

fn prediction(rows: &[State], i: usize) -> Prediction<Handle> {
    let s = &rows[i];
    Prediction {
        state: Handle(i),
        player: s.player,
        chance: s.chance,
        value: s.value.clone(),
        priors: s
            .actions
            .iter()
            .map(|slot| slot.as_ref().map(|x| x.prior))
            .collect(),
    }
}

fn expand(rows: &[State], query: &Expansion<'_, Handle>) -> Transition<Handle> {
    let edge = rows[query.state.0].actions[query.action].as_ref().unwrap();
    Transition {
        child: prediction(rows, edge.child),
        reward: edge.reward.clone(),
        discount: edge.discount,
    }
}

#[test]
fn mixed_roots_and_recurrent_calls_use_the_same_tree_on_every_visit() {
    let rows = states();
    let table = Table::new(&rows).unwrap();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect()).unwrap();
    assert_eq!(model.states()[2].0, 2);
    let mut roots = (0..37).map(|i| Root::new(i % 4)).collect::<Vec<_>>();
    for (i, r) in roots.iter_mut().enumerate() {
        r.budget = Some(if i % 2 == 0 { i as u32 * 2 } else { 3 });
        r.seed = Some(i as u64 * 31 + 4);
    }
    roots[4].exclude.push(0);
    roots[6].exclude.push(1);
    for depth in [None, Some(1), Some(3)] {
        for (rule, root) in [
            (Rule::Tracking, None),
            (Rule::Uct { c: 2. }, Some(RootPolicy::Interior)),
            (
                Rule::Puct { c: 1.25, fpu: 0.2 },
                Some(RootPolicy::Halving { candidates: 3 }),
            ),
        ] {
            let config = Config {
                max_depth: depth,
                trace_decay: 0.715,
                rule,
                root,
                search_single_action: true,
                gumbel_scale: if root == Some(RootPolicy::Interior) {
                    0.
                } else {
                    0.35
                },
                ..Config::default()
            };
            let check = |queries: &[Expansion<'_, Handle>],
                         answers: &mut TransitionBatch<Handle>| {
                assert!(!queries.is_empty());
                assert!(answers.is_empty());
                assert!(queries.windows(2).all(|pair| pair[0].row < pair[1].row));
                for q in queries {
                    assert!(q.visit < roots[q.row].budget.unwrap());
                    assert_ne!(q.state.0, 3);
                    if depth == Some(1) {
                        assert_eq!(q.state.0, roots[q.row].state);
                    }
                    answers.push(expand(&rows, q));
                }
                Ok::<_, ()>(())
            };
            assert_eq!(
                model.search(&roots, config, check).unwrap(),
                table.search(&roots, config).unwrap()
            );
            let expected = table.search_columns(&roots, config, 3).unwrap();
            assert_eq!(
                model.search_columns(&roots, config, check).unwrap(),
                expected
            );
            let mut seen = std::collections::HashSet::new();
            let keyed = model
                .search_columns_cached(
                    &roots,
                    config,
                    |h| h.0,
                    |queries, out| {
                        for q in queries {
                            assert!(seen.insert((q.state.0, q.action)));
                        }
                        check(queries, out)
                    },
                )
                .unwrap();
            assert_eq!(keyed, expected);
            assert!(!seen.is_empty());
            assert!(seen.len() <= 7);
            assert_eq!(
                model.search_cached(&roots, config, |h| h.0, check).unwrap(),
                table.search(&roots, config).unwrap()
            );
        }
    }
}

#[test]
fn validate_each_reply_and_keep_the_initial_predictions_after_a_failure() {
    let rows = states();
    let model = BatchedModel::new(vec![prediction(&rows, 0)]).unwrap();
    let roots = [Root::new(0)];
    let config = Config {
        budget: 1,
        ..Default::default()
    };
    assert_eq!(
        model.search(&roots, config, |_, _| Err("retry")),
        Err(CallbackError::Model("retry"))
    );
    assert_eq!(
        model.search(&roots, config, |_, _| Ok::<_, ()>(())),
        Err(CallbackError::Count {
            expected: 1,
            received: 0
        })
    );
    for bad in 0..10 {
        let result = model.search(&roots, config, |requests, out| {
            let mut response = expand(&rows, &requests[0]);
            match bad {
                0 => response.reward.clear(),
                1 => response.discount = 1.5,
                2 => response.child.priors.clear(),
                3 => response.child.value.clear(),
                4 => response.child.value[1] = f64::NAN,
                5 => response.child.player = 2,
                6 => response.child.priors[0] = Some(-1.),
                7 => response.child.priors[0] = Some(f64::INFINITY),
                8 => response.reward[1] = f64::INFINITY,
                _ => response.child.chance = true,
            }
            out.push(response);
            Ok::<_, ()>(())
        });
        assert_eq!(
            result,
            Err(CallbackError::Search(Error::Transition { row: 0 }))
        );
    }
    let expected = Table::new(&rows).unwrap().search(&roots, config).unwrap();
    let result = model
        .with_chance()
        .search(&roots, config, |q, out| {
            out.extend(q.iter().map(|x| expand(&rows, x)));
            Ok::<_, ()>(())
        })
        .unwrap();
    assert_eq!(result, expected);
}

#[test]
fn no_dummy_calls_and_each_terminal_child_is_evaluated_once() {
    let rows = states();
    let model = BatchedModel::new(vec![prediction(&rows, 0), prediction(&rows, 3)]).unwrap();
    let mut calls = vec![];
    let results = model
        .search(
            &[Root::new(1), Root::new(0)],
            Config {
                budget: 500,
                ..Default::default()
            },
            |batch, out| {
                assert_eq!(batch.len(), 1);
                assert_eq!(batch[0].row, 1);
                calls.push(batch[0].action);
                out.push(Transition {
                    child: prediction(&rows, 3),
                    reward: vec![0.; 2],
                    discount: 0.,
                });
                Ok::<_, ()>(())
            },
        )
        .unwrap();
    calls.sort_unstable();
    assert_eq!(calls, [0, 1, 2]);
    assert_eq!(results[1].visits.iter().sum::<u32>(), 500);
    assert!(
        model
            .search(
                &[Root::new(0)],
                Config {
                    budget: 0,
                    ..Default::default()
                },
                |_, _| Err(())
            )
            .is_ok()
    );
}

#[test]
fn failures_and_successes_do_not_leak_predictions_to_another_call() {
    let rows = states();
    let model = BatchedModel::new(vec![prediction(&rows, 0)])
        .unwrap()
        .with_chance();
    let roots = vec![Root::new(0); 64];
    let config = Config {
        budget: 128,
        ..Config::default()
    };
    let key = |h: &Handle| h.0;
    assert_eq!(
        model.search_cached(&roots, config, key, |_, _| Ok::<_, ()>(())),
        Err(CallbackError::Count {
            expected: 1,
            received: 0
        })
    );
    let mut calls = 0;
    for factor in [1., -1.] {
        let previous = calls;
        let actual = model
            .search_cached(&roots, config, key, |batch, out| {
                calls += batch.len();
                for q in batch {
                    let mut t = expand(&rows, q);
                    for r in &mut t.reward {
                        *r *= factor;
                    }
                    out.push(t);
                }
                Ok::<_, ()>(())
            })
            .unwrap();
        let mut reference = rows.clone();
        for s in &mut reference {
            for e in s.actions.iter_mut().flatten() {
                for r in &mut e.reward {
                    *r *= factor;
                }
            }
        }
        assert_eq!(
            actual,
            Table::new(&reference)
                .unwrap()
                .search(&roots, config)
                .unwrap()
        );
        assert!((1..=7).contains(&(calls - previous)));
    }
}

#[test]
fn the_same_actor_and_replay_interface_works_for_opaque_states() {
    use arbolearn::{
        rl::{
            Discrete, Policy, Step, Transition as Recorded,
            planning::Play,
            returns::{TraceConfig, reanalyze_vtrace},
        },
        rng::Rng,
        root::Rule as Weight,
    };
    let rows = states();
    let model = BatchedModel::new((0..4).map(|s| prediction(&rows, s)).collect()).unwrap();
    let table = Table::new(&rows).unwrap();
    let first = Discrete::new(0, [2, 0]);
    let other = Discrete::new(2, [1, 2]);
    let stream = [
        Recorded {
            observation: first.clone(),
            action: 0,
            info: 0.4,
            next: Step::new(other.clone(), 1.),
        },
        Recorded {
            observation: other.clone(),
            action: 1,
            info: 0.8,
            next: Step::new(first.clone(), -1.),
        },
        Recorded {
            observation: first.clone(),
            action: 2,
            info: 0.6,
            next: Step::terminal(Discrete::new(3, []), 4.),
        },
    ];
    let predict = |queries: &[Expansion<'_, Handle>], out: &mut TransitionBatch<Handle>| {
        out.extend(queries.iter().map(|q| expand(&rows, q)));
        Ok::<_, &'static str>(())
    };
    let cfg = Config {
        budget: 64,
        gumbel_scale: 0.35,
        trace_decay: 0.75,
        ..Config::default()
    };
    let trace = TraceConfig {
        gamma: 0.85,
        lambda: 0.55,
        seed: 71,
        ..Default::default()
    };
    for mut src in [
        model.planner(cfg, predict),
        model.planner_cached(cfg, |h| h.0, predict),
    ] {
        let rule = Weight::Boltzmann(0.4);
        src = src.with_rule(rule);
        let mut expected = table.planner(cfg).with_rule(rule);
        let mut stream1 = Rng::new(1);
        let mut stream2 = stream1.clone();
        for play in [Play::Recommended, Play::Improved, Play::Mode] {
            expected.play = play;
            src.play = play;
            for obs in [&first, &other] {
                let got = src.act(obs, &mut stream1).unwrap();
                assert_eq!(got, expected.act(obs, &mut stream2).unwrap());
                assert_eq!(stream1.next_u64(), stream2.next_u64());
            }
        }
        for player in 0..2 {
            let actual =
                reanalyze_vtrace(&stream, &mut src.for_player(player), trace, |&mu| mu).unwrap();
            let reference =
                reanalyze_vtrace(&stream, &mut expected.for_player(player), trace, |&mu| mu)
                    .unwrap();
            assert_eq!(actual, reference);
        }
    }
    let mut failure = model.planner(cfg, |_, _| Err("model offline"));
    let mut stream = Rng::new(55);
    assert_eq!(
        failure.act(&first, &mut stream),
        Err(CallbackError::Model("model offline"))
    );
    assert_eq!(
        failure.act(&Discrete::new(2, [0]), &mut stream),
        Err(CallbackError::Search(Error::Root { row: 0 }))
    );
    assert_eq!(stream.next_u64(), Rng::new(55).next_u64());
}

#[test]
fn column_width_errors_report_the_first_affected_search_row() {
    let rows = states();
    let model = BatchedModel::new((0..4).map(|i| prediction(&rows, i)).collect()).unwrap();
    let roots = [3, 0, 0, 2, 1].map(Root::new);
    let cfg = Config {
        budget: 2,
        ..Config::default()
    };
    let predict = |requests: &[Expansion<'_, Handle>], replies: &mut TransitionBatch<Handle>| {
        for q in requests {
            let t = expand(&rows, q);
            let child = t.child;
            let reward = if q.row == 3 { &[][..] } else { &t.reward };
            replies.push_slices(
                child.state,
                child.player,
                child.chance,
                &child.value,
                child.priors,
                reward,
                t.discount,
            );
        }
        Ok::<_, ()>(())
    };
    let invalid = Err(CallbackError::Search(Error::Transition { row: 3 }));
    assert_eq!(model.search(&roots, cfg, predict), invalid);
    assert_eq!(model.search_cached(&roots, cfg, |s| s.0, predict), invalid);
}

#[test]
fn exchanging_buffers_between_incompatible_models_is_checked() {
    let rows = states();
    let outer = BatchedModel::new(vec![prediction(&rows, 0)]).unwrap();
    let mut start = prediction(&rows, 0);
    start.value.truncate(1);
    start.priors.truncate(2);
    let inner = BatchedModel::new(vec![start]).unwrap();
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 1,
        ..Config::default()
    };
    let error = outer.search(&roots, cfg, |_, buffer| {
        let result = inner.search(&roots, cfg, |_, temp| {
            temp.push_slices(Handle(3), 0, false, &[1.], [None; 2], &[0.], 0.);
            std::mem::swap(buffer, temp);
            Ok::<_, ()>(())
        });
        assert_eq!(result, Err(CallbackError::Search(Error::Dimensions)));
        Ok::<_, ()>(())
    });
    assert_eq!(error, Err(CallbackError::Search(Error::Dimensions)));
}
