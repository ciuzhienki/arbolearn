//! A packed acyclic table can use the same proofs as a game engine.
use arbolearn::{
    driver::{self, Evaluator},
    game::{Game, GeneralSum, ZeroSum},
    rng::Rng,
    search::{Config, Noise, RootPolicy, Search, Spec, StopReason},
};
use arbolearn_device::{Edge, Error, State, Table, TableEvaluator};

fn edge(child: usize, prior: f64, reward: f64, discount: f64) -> Option<Edge> {
    Some(Edge {
        child,
        prior,
        reward: vec![reward, -reward],
        discount,
    })
}

fn row(value: f64, actions: [Option<Edge>; 2]) -> State {
    State {
        chance: false,
        player: 0,
        value: vec![value, -value],
        actions: actions.to_vec(),
    }
}

fn terminal(value: f64) -> State {
    row(value, [None, None])
}

#[test]
fn a_shared_afterstate_keeps_different_incoming_rewards() {
    let table = Table::new(&[
        terminal(2.),
        row(0., [edge(3, 1., 1., 0.5), edge(3, 3., 0., 1.)]),
        terminal(-2.),
        State {
            chance: true,
            ..row(-0.75, [edge(0, 3., 0., 1.), edge(2, 1., 0., 1.)])
        },
    ])
    .unwrap();
    let game = table.game::<ZeroSum>(1).unwrap();
    assert_eq!(game.key(), Some(1));
    assert_eq!(game.with_sharing(false).key(), None);
    assert!(game.with_proofs(false).utility_range().is_none());
    assert_eq!(game.utility_range(), Some((ZeroSum(-2.), ZeroSum(2.))));
    assert_eq!(game.at(4).unwrap_err(), Error::Model { state: 4 });
    let mut eval = vec![];
    TableEvaluator.evaluate(&[&game], &mut eval);
    assert_eq!(eval[0].actions, [0, 1]);
    assert_eq!(eval[0].priors, [0.25, 0.75]);
    let mut path = game;
    assert_eq!(path.reward(0), (ZeroSum(1.), 0.5));
    path.play(0);
    let mut chance = Vec::new();
    assert_eq!(path.state(), 3);
    assert!(path.chance_outcomes(&mut chance));
    assert_eq!(chance, [(0, 0.75), (1, 0.25)]);
    path.play(1);
    assert_eq!(path.outcome(), Some(ZeroSum(-2.)));
    for afterstates in [false, true] {
        let mut search = Search::new(
            game,
            Config {
                afterstates,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                noise: Noise::Zero,
                ..Spec::halving(64)
            })
            .unwrap();
        driver::single(&mut search, &mut TableEvaluator, 1, || false).unwrap();
        let out = search.outcome();
        assert_eq!(out.stop_reason(), Some(StopReason::Solved));
        assert_eq!(out.played_action(), Some(0));
        assert_eq!(out.node_count(), 4);
        assert_eq!(out.action_bounds(0, 0), Some((1.5, 1.5)));
        assert_eq!(out.action_bounds(1, 0), Some((1., 1.)));
    }
}

#[test]
fn reject_cycles_lost_support_and_incompatible_utility_coordinates() {
    // The zero-prior self loop remains legal in a decision. Dropping it
    // from validation would let a different allocation loop indefinitely.
    let t = Table::new(&[
        row(0., [edge(0, 0., 1., 0.5), edge(1, 1., 0., 1.)]),
        terminal(0.),
    ])
    .unwrap();
    assert_eq!(t.game::<ZeroSum>(0).unwrap_err(), Error::Model { state: 0 });
    assert!(
        t.search_forest(
            &[arbolearn_device::Root::new(0)],
            arbolearn_device::Config::default(),
            1
        )
        .is_ok()
    );
    let t = Table::new(&[
        row(0., [edge(1, 1e-140, 0., 1.), edge(1, 1., 1., 1.)]),
        terminal(0.),
    ])
    .unwrap();
    assert_eq!(t.game::<ZeroSum>(0).unwrap_err(), Error::Model { state: 0 });
    let mut root = row(0., [edge(1, 0., 1., 0.5), None]);
    root.actions[0].as_mut().unwrap().reward[1] = 2.;
    let t = Table::new(&[root, terminal(0.)]).unwrap();
    assert_eq!(t.game::<ZeroSum>(1).unwrap_err(), Error::Model { state: 0 });
    assert_eq!(t.game::<f64>(0).unwrap_err(), Error::Dimensions);
    let game = t.game::<GeneralSum<2>>(0).unwrap();
    assert_eq!(
        game.utility_range(),
        Some((GeneralSum([0., 0.]), GeneralSum([1., 2.])))
    );
    let t = Table::new(&[
        row(0., [edge(1, 1., f64::MAX, 1.), None]),
        terminal(f64::MAX),
    ])
    .unwrap();
    assert_eq!(t.game::<ZeroSum>(0).unwrap_err(), Error::Model { state: 0 });
}

#[test]
fn nonrecursive_validation_handles_deep_reward_chains() {
    let n = 16_384;
    let mut rows = vec![terminal(1.)];
    rows.extend((0..n).map(|i| row(0., [None, edge(i, 1., 1., 1.)])));
    let t = Table::new(&rows).unwrap().to_f32().unwrap();
    let game = t.game::<ZeroSum>(n).unwrap();
    let mut actions = vec![];
    game.legal_actions(&mut actions);
    assert_eq!(actions, [1]);
    assert_eq!(
        game.utility_range(),
        Some((ZeroSum(1.), ZeroSum(n as f64 + 1.)))
    );
}

#[test]
fn shared_decisions_agree_with_backward_induction() {
    let mut solved = 0;
    for seed in 0..96 {
        let mut rng = Rng::new(seed);
        let mut rows = vec![terminal(1.), terminal(-2.), terminal(0.)];
        let mut values: Vec<f64> = vec![1., -2., 0.];
        let mut root_payoffs = [0.; 2];
        let n = 15;
        for i in 3..=n {
            let mut actions = [None, None];
            let player = rng.index(2).unwrap();
            let chance = i != n && rng.index(4) == Some(0);
            let mut payoff = [0.; 2];
            for a in 0..2 {
                let child = rng.index(i).unwrap();
                let reward = rng.index(7).unwrap() as f64 - 3.;
                let d = [0., 0.5, 1.][rng.index(3).unwrap()];
                actions[a] = edge(child, 1. + 2. * a as f64, reward, d);
                payoff[a] = reward + d * values[child];
            }
            let [a, b] = payoff;
            let target = if chance {
                0.25 * a + 0.75 * b
            } else if player == 0 {
                a.max(b)
            } else {
                a.min(b)
            };
            let prediction = rng.index(5).unwrap() as f64 - 2.;
            rows.push(State {
                player,
                chance,
                ..row(prediction, actions)
            });
            values.push(target);
            root_payoffs = payoff;
        }
        let table = Table::new(&rows).unwrap();
        let g = table.game::<ZeroSum>(n).unwrap();
        let (lo, hi) = g.utility_range().unwrap();
        assert!(values.iter().all(|v| lo.0 <= *v && *v <= hi.0));
        for root in [RootPolicy::Interior, RootPolicy::Halving { candidates: 2 }] {
            let mut search = Search::new(
                g,
                Config {
                    afterstates: seed % 2 == 0,
                    ..Config::default()
                },
            );
            search
                .begin(Spec {
                    root,
                    noise: Noise::Zero,
                    ..Spec::halving(128)
                })
                .unwrap();
            driver::single(
                &mut search,
                &mut TableEvaluator,
                1 + seed as u32 % 3,
                || false,
            )
            .unwrap();
            let out = search.outcome();
            let (a, b) = out.bounds_for(0).unwrap();
            assert!(
                a <= values[n] && values[n] <= b,
                "{seed} {root:?} {a} {} {b}",
                values[n]
            );
            assert!(out.node_count() <= rows.len());
            if out.stop_reason() == Some(StopReason::Solved) {
                assert_eq!(
                    root_payoffs[out.played_action().unwrap()],
                    values[n],
                    "{seed} {root:?}"
                );
                solved += 1;
            }
        }
    }
    assert!(solved >= 160, "certified {solved} of 192 decisions");
}

fn verify_order(states: &[State]) -> (Option<StopReason>, usize, (f64, f64)) {
    let table = Table::new(states).unwrap();
    let game = table.game::<ZeroSum>(0).unwrap();
    let mut search = Search::new(game, Config::default());
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(32)
        })
        .unwrap();
    driver::single(&mut search, &mut TableEvaluator, 1, || false).unwrap();
    let out = search.outcome();
    (
        out.stop_reason(),
        out.played_action().unwrap(),
        out.action_bounds(0, 0).unwrap(),
    )
}

#[test]
fn proof_preserves_a_small_residual_through_a_discount() {
    let gamma = 1_f64.next_down();
    let child = 1_f64.next_up();
    let rival = f64::EPSILON * 0.25;
    assert_eq!(gamma * child - 1., 0.);
    let best = gamma.mul_add(child, -1.);
    assert!(best > rival);
    let (stop, choice, (lo, hi)) = verify_order(&[
        row(0., [edge(1, 1., -1., gamma), edge(2, 1., 0., 1.)]),
        terminal(child),
        terminal(rival),
    ]);
    assert!(lo <= best && best <= hi, "{lo}..{hi} excludes {best}");
    assert_eq!((stop, choice), (Some(StopReason::Solved), 0));
}

#[test]
fn proof_does_not_discard_a_payoff_across_cancelling_rewards() {
    let m = (1_u64 << 54) as f64;
    let (stop, choice, (lo, hi)) = verify_order(&[
        row(0., [edge(1, 1., -m, 1.), edge(3, 1., 0., 1.)]),
        row(0., [edge(2, 1., m, 1.), None]),
        terminal(1.),
        terminal(0.5),
    ]);
    assert!(lo <= 1. && hi >= 1., "{lo}..{hi} excludes 1");
    if stop == Some(StopReason::Solved) {
        assert_eq!(choice, 0);
    }
}

#[test]
fn a_rounded_chance_mean_can_certify_an_action_without_claiming_an_exact_value() {
    // With the stored weights (0.25,0.75), the losing move has
    // exact value 1 - 2^-54. It rounds to 1 in binary64.
    let table = Table::new(&[
        row(0., [edge(1, 1., 0., 1.), edge(3, 1., 0., 1.)]),
        State {
            chance: true,
            ..row(0., [edge(2, 1., 0., 1.), edge(3, 3., 0., 1.)])
        },
        terminal(1. - f64::EPSILON),
        terminal(1.),
    ])
    .unwrap();
    for afterstates in [false, true] {
        let game = table.game::<ZeroSum>(0).unwrap();
        let mut search = Search::new(
            game,
            Config {
                afterstates,
                ..Config::default()
            },
        );
        let spec = Spec {
            noise: Noise::Zero,
            ..Spec::halving(64)
        };
        search.begin(spec.clone()).unwrap();
        driver::single(&mut search, &mut TableEvaluator, 1, || false).unwrap();
        assert_eq!(search.outcome().played_action(), Some(1));
        assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));

        // Reuse the branch even if the first search found the maximum
        // before observing both outcomes.
        search.advance(0).unwrap();
        search.begin(spec).unwrap();
        driver::single(&mut search, &mut TableEvaluator, 1, || false).unwrap();
        let out = search.outcome();
        assert_ne!(out.stop_reason(), Some(StopReason::Solved));
        assert_eq!(out.proof(), None);
        assert_eq!(out.bounds(), Some((1_f64.next_down(), 1.)));
        assert_eq!(out.bounds_for(1), Some((-1., -1_f64.next_down())));
    }
}

#[test]
fn a_chance_backup_preserves_residuals_from_different_reward_scales() {
    let big = (1_u64 << 54) as f64;
    let table = Table::new(&[
        State {
            chance: true,
            player: 0,
            value: vec![0.],
            actions: [(big, 2.), (1., 1.), (-big, 2.), (1., 3.)]
                .into_iter()
                .map(|(r, p)| {
                    Some(Edge {
                        child: 1,
                        prior: p,
                        reward: vec![r],
                        discount: 1.,
                    })
                })
                .collect(),
        },
        State {
            chance: false,
            player: 0,
            value: vec![0.],
            actions: vec![None; 4],
        },
    ])
    .unwrap();
    let mut search = Search::new(table.game::<f64>(0).unwrap(), Config::default());
    search.begin(Spec::halving(64)).unwrap();
    driver::single(&mut search, &mut TableEvaluator, 1, || false).unwrap();
    assert_eq!(search.outcome().stop_reason(), Some(StopReason::Solved));
    assert_eq!(search.outcome().bounds(), Some((0.5, 0.5)));
    assert_eq!(search.outcome().value(), 0.5);
}
