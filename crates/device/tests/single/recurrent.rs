//! Compare on-demand and tabulated trees in the same arithmetic.

use super::{Config, Error, Root, Rule, positions, takeaway};
use arbolearn_device::{Dynamics, Prediction, Recurrent, Request, Transform};
#[cfg(feature = "cuda")]
use cubecl::prelude::*;

struct Take;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Take {
    #[allow(clippy::indexing_slicing)]
    fn step(
        request: Request,
        parameters: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let left = parent[0] - (request.action + 1) as f64;
        let next = 1.0_f64 - parent[1];
        child[0] = left;
        child[1] = next;
        if left == 0.0 {
            value[0] = 2.0 * next - 1.0;
            value[1] = -value[0];
        } else {
            priors[0] = 1.0;
            if left > 1.0 {
                priors[1] = 1.0;
            }
        }
        let mut actor = next as usize;
        if left == 3.0 && parameters[0] != 0.0 {
            actor = 2;
        }
        // Invalid leaves for conversion tests. Keep the root inputs finite.
        if parent[0] == 7.0 {
            reward[0] = parameters[1];
            value[1] = parameters[2];
            priors[0] = parameters[3];
        }
        (actor, 1.0)
    }
}

fn driver(chance: bool, params: [f64; 3]) -> Recurrent<Take> {
    let initial = positions(chance)
        .into_iter()
        .enumerate()
        .map(|(i, s)| Prediction {
            state: vec![(i / 2) as f64, s.player as f64],
            player: s.player,
            chance: s.chance,
            priors: s.actions.into_iter().map(|e| e.map(|x| x.prior)).collect(),
            value: s.value,
        })
        .collect::<Vec<_>>();
    let args = vec![f64::from(chance), params[0], params[1], params[2]];
    Recurrent::new(&initial, args).unwrap()
}

fn roots() -> Vec<Root> {
    (0..71)
        .map(|i| {
            let mut r = Root::new(i % 32);
            r.budget = Some((i * 13 % 42) as u32);
            r.seed = (i % 3 == 0).then_some(i as u64);
            if i % 5 == 0 {
                r.exclude.push(1);
            }
            r
        })
        .collect()
}

#[test]
fn compiled_trees_agree_with_explicit_edges_through_all_six_columns() {
    let roots = roots();
    for chance in [false, true] {
        for compensated in [false, true] {
            let mut table = takeaway(chance).to_f32().unwrap();
            let mut model = driver(chance, [0., 0., 1.]).into_f32().unwrap();
            if compensated {
                table = table.with_compensated_backups();
                model = model.with_compensated_backups();
            }
            for transform in [Transform::Standardized, Transform::Gumbel] {
                for max_depth in [None, Some(1), Some(3)] {
                    for rule in [
                        Rule::Tracking,
                        Rule::Uct { c: 1.5 },
                        Rule::Puct { c: 1.1, fpu: 0.5 },
                    ] {
                        let cfg = Config {
                            max_depth,
                            rule,
                            transform,
                            gumbel_scale: 0.4,
                            search_single_action: true,
                            trace_decay: 0.72,
                            ..Default::default()
                        };
                        let reference = table.search_columns(&roots, cfg, 1).unwrap();
                        let actual = model.search_columns(&roots, cfg, 4).unwrap();
                        assert_eq!(
                            actual, reference,
                            "chance {chance} compensated {compensated} {cfg:?}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn forest_uses_shorter_planes_and_the_same_report() {
    let roots = (0..71).map(|i| Root::new(4 + i % 28)).collect::<Vec<_>>();
    let wide = driver(false, [0., 0., 1.]);
    let single = driver(false, [0., 0., 1.]).into_f32().unwrap();
    let cfg = Config::default();
    let base = wide.search_forest(&roots, cfg, 3).unwrap();
    let mut forest = single.search_forest(&roots, cfg, 3).unwrap();
    assert!(forest.tree_bytes() < base.tree_bytes());
    let mut reference = takeaway(false)
        .to_f32()
        .unwrap()
        .search_forest(&roots, cfg, 3)
        .unwrap();
    assert_eq!(reference.tree_bytes(), forest.tree_bytes());
    assert_eq!(forest.columns(), reference.columns());
    assert_eq!(
        single.search_actions(&roots, cfg, 1).unwrap(),
        forest.columns().action
    );
    let rule = arbolearn::root::Rule::GREEDY;
    assert_eq!(
        forest.revalue(0, rule).unwrap(),
        reference.revalue(0, rule).unwrap()
    );
}

#[test]
fn conversion_failure_preserves_the_first_original_row_even_at_depth_one() {
    let huge = f64::from(f32::MAX) * 2.;
    let mut roots = vec![Root::new(10); 85];
    roots[67] = Root::new(14);
    roots[71] = Root::new(14);
    for params in [[huge, 0., 1.], [0., -huge, 1.], [0., 0., 1e-60]] {
        let wide = driver(false, params);
        let narrow = driver(false, params).into_f32().unwrap();
        for depth in [1, 2] {
            let cfg = Config {
                budget: 3,
                max_depth: Some(depth),
                ..Default::default()
            };
            wide.search(&roots, cfg).unwrap();
            let error = Error::Transition { row: 67 };
            for workers in [1, 4] {
                assert_eq!(
                    narrow.search_actions(&roots, cfg, workers),
                    Err(error.clone())
                );
            }
            #[cfg(feature = "cuda")]
            assert_eq!(
                narrow.cuda(0).search_actions_bounded(&roots, cfg, 19),
                Err(error)
            );
        }
    }
}

#[cfg(feature = "cuda")]
#[test]
fn resident_precision_preserves_bounded_actions_forests_and_root_snapshots() {
    let roots = roots();
    let wide = driver(true, [0., 0., 1.]).into_cuda(0);
    let single = wide.to_f32().unwrap();
    let reference = takeaway(true).to_f32().unwrap().into_cuda(0);
    for max_depth in [None, Some(1), Some(2)] {
        let cfg = Config {
            max_depth,
            budget: 64,
            search_single_action: true,
            trace_decay: 0.65,
            ..Default::default()
        };
        let expected = reference.search_columns(&roots, cfg).unwrap();
        assert_eq!(single.search_columns(&roots, cfg).unwrap(), expected);
        assert_eq!(
            single.search_columns_bounded(&roots, cfg, 13).unwrap(),
            expected
        );
        assert_eq!(
            single.search_actions_bounded(&roots, cfg, 17).unwrap(),
            expected.action
        );
        let report = single
            .search_forest(&roots, cfg)
            .unwrap()
            .columns()
            .unwrap();
        assert_eq!(report, expected);
        let mut old = wide.prepare(&roots, cfg).unwrap();
        let mut new = single.prepare(&roots, cfg).unwrap();
        assert!(new.tree_bytes() < old.tree_bytes());
        let saved = wide.workspace_bytes(&roots, cfg, usize::MAX).unwrap()
            - single.workspace_bytes(&roots, cfg, usize::MAX).unwrap();
        let table = takeaway(true).into_cuda(0);
        assert_eq!(
            saved,
            table.workspace_bytes(&roots, cfg, usize::MAX).unwrap()
                - reference.workspace_bytes(&roots, cfg, usize::MAX).unwrap()
        );
        let first = old.run_columns().unwrap();
        assert_eq!(new.run_columns().unwrap(), expected);
        assert_eq!(old.run_columns().unwrap(), first);
    }
    let cfg = Config::default();
    let single = single.with_compensated_backups();
    let direct = driver(true, [0., 0., 1.])
        .into_f32()
        .unwrap()
        .with_compensated_backups()
        .into_cuda(0);
    let expected = reference
        .with_compensated_backups()
        .search_columns(&roots, cfg)
        .unwrap();
    assert_eq!(single.search_columns(&roots, cfg).unwrap(), expected);
    assert_eq!(direct.search_columns(&roots, cfg).unwrap(), expected);
    let live = [Root::new(25), Root::new(17), Root::new(14)];
    let mut batch = single.prepare(&live, cfg).unwrap();
    let mut snapshot = single.search_roots_bounded(&live, cfg, 2, 0).unwrap();
    let rule = arbolearn::root::Rule::Visits;
    assert_eq!(
        batch.run_roots(0).unwrap().run(rule).unwrap(),
        snapshot.run(rule).unwrap()
    );
    let decisions = batch.run_decisions().unwrap();
    assert_eq!(decisions.shape(), (live.len(), 2, 2));
}
