//! Compare the partitioned tree with a dense replay of the same visits.

use super::*;
use crate::{Forest, plan::Plan};
use arbolearn::root::TreeRule;
use std::num::NonZeroU32;

fn run(table: &Table, plan: Plan) -> Forest {
    // Dirty scratch catches reuse of a parent cursor or a stale child.
    let mut tree = vec![u32::MAX; plan.tree];
    let mut data = vec![f64::NAN; plan.data];
    let mut out = vec![0; plan.result];
    let mut scores = vec![0.; plan.scores];
    for row in 0..plan.params[0] as usize {
        solve(
            row,
            &plan.params,
            &plan.reals,
            &table.index,
            &table.data,
            &table.weights,
            &table.values,
            &mut tree,
            &mut data,
            &mut out,
            &mut scores,
        );
    }
    plan.finish(&out, &scores, tree, data).unwrap()
}

fn compare(table: &Table, roots: &[Root], cfg: Config, parents: usize) {
    let packed = Plan::new(table, roots, cfg).unwrap();
    assert_eq!(packed.parents(), roots.len() * parents);
    let mut dense = Plan::new(table, roots, cfg).unwrap();
    let missing = (dense.nodes - dense.parents()) * table.actions;
    dense.params[plan::PARENTS] = dense.nodes as u32;
    dense.tree = dense.nodes * (6 + table.actions);
    dense.data += missing;
    let mut a = run(table, packed);
    let mut b = run(table, dense);
    assert!(a.tree_bytes() < b.tree_bytes());
    assert_eq!(a.columns(), b.columns());
    for rule in [
        TreeRule::default(),
        TreeRule::empirical(NonZeroU32::MIN),
        TreeRule::empirical(NonZeroU32::new(2).unwrap()),
        TreeRule::empirical(NonZeroU32::MAX),
        arbolearn::root::Rule::GREEDY.into(),
    ] {
        for player in 0..table.players {
            assert_eq!(
                a.revalue(player, rule).unwrap(),
                b.revalue(player, rule).unwrap()
            );
        }
    }
}

#[test]
fn wide_horizon_keeps_incoming_edges_and_only_five_parent_rows() {
    let table = model(65, false, true);
    let cfg = Config {
        budget: 800,
        max_depth: Some(2),
        root: Some(RootPolicy::Halving { candidates: 4 }),
        reconsider: true,
        trace_decay: 0.875,
        ..Config::default()
    };
    let roots = [Root::new(0), Root::new(2)];
    let packed = Plan::new(&table, &roots, cfg).unwrap();
    assert_eq!(packed.nodes, 265 * 2);
    assert_eq!(packed.parents(), 5 * 2);
    assert_eq!(packed.tree, 2 * (265 * 6 + 5 * 65 + 1));
    compare(&table, &roots, cfg, 5);
}

#[test]
fn horizon_parents_preserve_chance_masking_and_every_replay_depth() {
    for stochastic in [false, true] {
        let table = model(4, stochastic, true);
        let mut roots = [Root::new(0), Root::new(1), Root::new(2)];
        roots[0].exclude.push(1);
        let cfg = Config {
            budget: 120,
            max_depth: Some(3),
            root: Some(RootPolicy::Interior),
            gumbel_scale: 0.,
            ..Config::default()
        };
        compare(&table, &roots, cfg, 1 + 4 + 16);
    }
}

#[test]
fn unequal_budgets_can_fill_horizon_slots_before_all_parents_exist() {
    let table = model(65, true, true);
    let mut roots = [Root::new(0), Root::new(1), Root::new(2)];
    let cfg = Config {
        budget: 300,
        max_depth: Some(2),
        root: Some(RootPolicy::Halving { candidates: 4 }),
        trace_decay: 0.6,
        ..Config::default()
    };
    for n in [1, 2, 3, 10, 20, 40, 180, 262, 264] {
        roots[1].budget = Some(n);
        roots[2].budget = Some(n + 7);
        compare(&table, &roots, cfg, 5);
    }
}

#[test]
fn wide_states_justify_padding_even_in_a_binary_tree() {
    let mut table = model(2, false, true);
    let roots = [Root::new(0)];
    let cfg = Config {
        budget: 200,
        max_depth: Some(7),
        root: Some(RootPolicy::Interior),
        gumbel_scale: 0.,
        ..Config::default()
    };
    let dense = Plan::new(&table, &roots, cfg).unwrap();
    assert_eq!((dense.nodes, dense.parents()), (201, 201));
    table.state_bytes = 128 * size_of::<f64>();
    let split = Plan::new(&table, &roots, cfg).unwrap();
    assert_eq!((split.nodes, split.parents()), (255, 127));
    let bytes =
        |p: &Plan, scratch| p.tree * 4 + p.data * 8 + (p.parents() + scratch) * table.state_bytes;
    assert!(bytes(&split, 1) < bytes(&dense, 0));
    let mut a = run(&table, dense);
    let mut b = run(&table, split);
    assert_eq!(a.columns(), b.columns());
    for player in 0..table.players {
        assert_eq!(
            a.revalue(player, TreeRule::default()).unwrap(),
            b.revalue(player, TreeRule::default()).unwrap()
        );
    }
    compare(&table, &roots, cfg, 127);
}
