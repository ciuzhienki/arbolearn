//! The same return transformation in a host evaluator and a device tree.

use arbolearn::model::{ModelSearch, single};
use arbolearn::rl::{
    Discrete,
    mdp::{Branch, Mdp},
    planning::{FiniteModel, LambdaModel, Model},
};
use arbolearn::search::{Noise, Spec};
use arbolearn_device::{Config, Edge, Error, Root, State, Table};

#[test]
fn trace_decay_skips_chance_and_matches_a_frozen_model() {
    let model = Mdp::new(
        0,
        vec![
            vec![
                vec![Branch::new(0.25, 1, 0.5), Branch::new(0.75, 2, 1.)],
                vec![Branch::new(1., 2, 1.25)],
            ],
            vec![vec![Branch::new(1., 3, 9.)], vec![Branch::new(1., 0, 2.)]],
            vec![vec![Branch::new(1., 1, -3.)], vec![Branch::new(1., 3, -1.)]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let finite = FiniteModel::new(&model, 0.75, Some(&[0.5, 4., -0.5, 123.])).unwrap();
    let table = Table::from_finite(&finite).unwrap();
    #[cfg(feature = "cuda")]
    let device = table.cuda(0);
    for lambda in [0., 0.25, 0.5, 1.] {
        let mut evaluator = LambdaModel::new(finite.clone(), lambda).unwrap();
        let mut roots = Vec::new();
        evaluator.initial(&[&Discrete::new(0, [0, 1])], &mut roots);
        for budget in [2, 4, 8, 32] {
            let mut tree = ModelSearch::new(&roots[0], Default::default()).unwrap();
            let mut spec = Spec::halving(budget);
            spec.noise = Noise::Zero;
            tree.begin(spec).unwrap();
            single(&mut tree, &mut evaluator, 1, || false).unwrap();
            let target = tree.outcome();
            let cfg = Config {
                budget,
                trace_decay: lambda,
                ..Default::default()
            };
            let check = |got: &arbolearn_device::Outcome| {
                assert_eq!(got.action, target.played_action());
                assert!((got.value[0] - target.value()).abs() < 1e-10);
                for (a, p) in target.improved_policy() {
                    let edge = target.root_node().edge(a).unwrap();
                    assert_eq!(u64::from(got.visits[a]), edge.visits);
                    assert!((got.improved[a] - p).abs() < 1e-10);
                    assert!((got.qvalues[a][0] - edge.value().unwrap()).abs() < 1e-10);
                }
            };
            check(&table.search(&[Root::new(0)], cfg).unwrap()[0]);
            #[cfg(feature = "cuda")]
            check(&device.search(&[Root::new(0)], cfg).unwrap()[0]);
        }
    }
    for trace_decay in [-1., 1.1, f64::NAN, f64::INFINITY] {
        let cfg = Config {
            trace_decay,
            ..Default::default()
        };
        assert_eq!(table.search(&[Root::new(0)], cfg), Err(Error::Config));
    }
}

#[test]
fn trace_returns_keep_both_players_and_include_terminal_payoffs_once() {
    let step = |child, reward| {
        Some(Edge {
            child,
            prior: 1.,
            reward,
            discount: 0.5,
        })
    };
    let table = Table::new(&[
        State {
            player: 1,
            chance: false,
            value: vec![0., 0.],
            actions: vec![step(1, vec![0., -1.])],
        },
        State {
            player: 0,
            chance: false,
            value: vec![2., 4.],
            actions: vec![step(2, vec![2., -1.])],
        },
        State {
            player: 0,
            chance: false,
            value: vec![8., 6.],
            actions: vec![None],
        },
    ])
    .unwrap();
    // The first visit backs up (1, 1). Later visits mix the estimate (2, 4) with the final action value (6, 2) at the second state.
    for trace_decay in [0., 0.25, 0.5, 1.] {
        let cfg = Config {
            budget: 4,
            search_single_action: true,
            trace_decay,
            ..Default::default()
        };
        let expected = vec![1. + 1.5 * trace_decay, 1. - 0.75 * trace_decay];
        let got = table.search(&[Root::new(0)], cfg).unwrap();
        assert_eq!(got[0].qvalues[0], expected);
        #[cfg(feature = "cuda")]
        assert_eq!(
            table.cuda(0).search(&[Root::new(0)], cfg).unwrap()[0].qvalues[0],
            expected
        );
    }
}

#[test]
fn trace_decay_keeps_small_discounts_and_respects_each_roots_budget() {
    use arbolearn::rl::returns::Lambda;
    use arbolearn::utility::Backup;

    let mut roots = [0, 0, 1, 2].map(Root::new);
    roots[0].budget = Some(1);
    roots[1].budget = Some(u32::MAX);
    let config = Config {
        budget: 2,
        search_single_action: true,
        trace_decay: 0.5,
        ..Config::default()
    };
    let decay = Lambda::new(config.trace_decay).unwrap();
    for (single, discount, peak) in [
        (false, f64::from_bits(1), f64::MAX),
        (true, f64::from(f32::from_bits(1)), f64::from(f32::MAX)),
    ] {
        let state = |v: f64, child: Option<usize>| State {
            player: 0,
            chance: false,
            value: vec![v, -v],
            actions: vec![child.map(|child| Edge {
                child,
                prior: 1.,
                reward: vec![0.; 2],
                discount,
            })],
        };
        let table =
            Table::new(&[state(0., Some(1)), state(peak, Some(2)), state(peak, None)]).unwrap();
        // The continuation d * lambda rounds to zero at tree precision.
        // The known reward d * ((1 - lambda) * V) is still normal.
        let edge = Backup {
            reward: 0.,
            discount,
        };
        let full = edge.apply(peak);
        let residual = decay.edge(edge, peak).reward;
        assert_eq!(residual, full / 2.);
        assert!(residual > 0.);
        let check = |search: &dyn Fn(&[Root]) -> Vec<arbolearn_device::Outcome>| {
            let rows = search(&roots);
            assert_eq!(rows.len(), roots.len());
            assert_eq!(search(&roots[..1]), rows[..1]);
            // The one-visit root keeps the full bootstrap. A terminal payoff enters each visit exactly once, even when the search revisits the same leaf.
            for ((row, q), n) in rows
                .iter()
                .zip([full, residual, full, 0.])
                .zip([1, 2, 2, 0])
            {
                assert_eq!(row.visits, [n]);
                assert_eq!(row.qvalues[0], [q, -q]);
            }
        };
        if single {
            let table = table.to_f32().unwrap();
            check(&|batch| table.search(batch, config).unwrap());
            #[cfg(feature = "cuda")]
            check(&|batch| table.cuda(0).search(batch, config).unwrap());
        } else {
            check(&|batch| table.search(batch, config).unwrap());
            #[cfg(feature = "cuda")]
            check(&|batch| table.cuda(0).search(batch, config).unwrap());
        }
    }
}
