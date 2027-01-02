//! Exercise the device scheduling loop on both CPU precisions.

#![allow(clippy::unwrap_used)]
use super::*;
use crate::{
    Config, Error, Outcome, Prediction, Root, Table,
    plan::{Plan, Precision},
    table::Draft,
};

struct Toy;

#[cfg_attr(feature = "cuda", cube)]
impl Dynamics for Toy {
    fn step(
        req: Request,
        _weights: &[f64],
        parent: &[f64],
        child: &mut [f64],
        reward: &mut [f64],
        value: &mut [f64],
        priors: &mut [f64],
    ) -> (usize, f64) {
        let steps = parent[0] - 1.;
        child[0] = steps;
        child[1] = parent[1] + req.action as f64;
        let x = ((req.row % 7) as f64 + (req.visit % 4) as f64 + child[1]) / 16.;
        reward[0] = x;
        reward[1] = x - 1.;
        value[0] = 1.;
        value[1] = -1.;
        let mut player = 1usize;
        if steps > 0. {
            priors[0] = 1.;
            priors[1] = 2.;
            priors[2] = 0.;
            if steps == 2. {
                player = 2;
            }
        }
        (player, 0.5)
    }
}

fn compare(config: Config, fault: Option<usize>) -> Result<(), Error> {
    let roots: Vec<_> = [0, 1, 3, 6, 12, 19, 23]
        .into_iter()
        .enumerate()
        .map(|(i, n)| Root {
            budget: Some(n),
            state: i % 3,
            ..Root::new(0)
        })
        .collect();
    let inputs: Vec<_> = [1., 4., 3.]
        .into_iter()
        .map(|x| Prediction {
            state: vec![x, 0.],
            value: vec![-1., 1.],
            chance: false,
            player: 0,
            priors: vec![Some(2.), Some(1.), Some(0.)],
        })
        .collect();
    let mut table = Draft::<Real>::new(Table::predictions(&inputs)?)?.finish()?;
    table.stochastic = true;
    let initial: Vec<_> = inputs
        .iter()
        .flat_map(|x| x.state.iter().copied())
        .collect();
    let plan = Plan::new(&table, &roots, config)?;
    let reals = <Real as Precision>::parameters(plan.reals.clone());
    let n = roots.len();
    let mut tree = vec![0; plan.tree];
    let mut data = vec![0.; plan.data];
    let mut out = vec![0; plan.result];
    let mut scores = vec![0.; plan.scores];
    let mut latent = vec![0.; 2 * plan.parents()];
    let mut children = vec![0.; 2 * n];
    let mut reward = vec![0.; 2 * n];
    let mut value = vec![0.; 2 * n];
    let mut prior = vec![0.; 3 * n];
    for row in 0..n {
        rollout::<Toy, f64, network::Latent>(
            row,
            row,
            0,
            &plan.params,
            &reals,
            &table.index,
            &table.weights,
            &table.values,
            &[],
            &initial,
            &mut tree,
            &mut data,
            &mut out,
            &mut scores,
            &mut latent,
            &mut children,
            &mut reward,
            &mut value,
            &mut prior,
        );
    }
    let expected: Vec<Outcome> = plan.decode(&out, &scores)?;
    let mut pending = vec![u32::MAX; 3 * n];
    let mut parents = vec![f64::NAN; 2 * n];
    let mut actions = vec![0; n];
    let mut visits = vec![0; n];
    let mut actor = vec![0; n];
    let mut discount = vec![0.; n];
    let mut calls = vec![0; n];
    // Leave the previous tree in place, as in a reused workspace.
    for r in 0..=plan.rounds {
        for row in 0..n {
            advance(
                row,
                r as u32,
                plan.rounds as u32,
                &plan.params,
                &reals,
                &table.index,
                &table.weights,
                &table.values,
                &initial,
                &mut tree,
                &mut data,
                &mut out,
                &mut scores,
                &mut latent,
                &mut pending,
                &mut parents,
                &mut actions,
                &mut visits,
                &mut children,
                &mut reward,
                &mut value,
                &mut prior,
                &mut actor,
                &mut discount,
            );
        }
        if r == plan.rounds {
            break;
        }
        for row in 0..n {
            let action = actions[row] as usize;
            let parent = &parents[2 * row..2 * row + 2];
            assert_eq!(actor[row], u32::MAX);
            assert_eq!(&prior[3 * row..3 * row + 3], &[-1.; 3]);
            if action == 3 {
                assert_eq!(parent, &[0., 0.]);
                children[2 * row] = f64::NAN;
                continue;
            }
            calls[row] += 1;
            if fault == Some(row) {
                continue;
            }
            let request = Request {
                row,
                action,
                visit: visits[row],
                rollout_seed: config.rollout_seed,
            };
            let (who, factor) = Toy::step(
                request,
                &[],
                parent,
                &mut children[2 * row..2 * row + 2],
                &mut reward[2 * row..2 * row + 2],
                &mut value[2 * row..2 * row + 2],
                &mut prior[3 * row..3 * row + 3],
            );
            actor[row] = who as u32;
            discount[row] = factor;
        }
    }
    let actual: Vec<Outcome> = plan.decode(&out, &scores)?;
    assert_eq!(actual, expected);
    for (row, num) in calls.into_iter().enumerate() {
        assert_eq!(num, out[row + 2 * n]);
    }
    Ok(())
}

#[test]
fn fixed_rounds_match_inline_dynamics_through_chance_repeats_and_mixed_budgets() {
    for max_depth in [Some(1), Some(2), None] {
        let config = Config {
            max_depth,
            trace_decay: 0.8,
            gumbel_scale: 0.15,
            ..Config::default()
        };
        compare(config, None).unwrap();
        assert_eq!(compare(config, Some(2)), Err(Error::Transition { row: 2 }));
        compare(
            Config {
                budget: 0,
                ..config
            },
            None,
        )
        .unwrap();
    }
}
