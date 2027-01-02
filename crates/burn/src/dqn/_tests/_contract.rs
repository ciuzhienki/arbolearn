//! One set of action values, from the exact dynamics through DQN.
//! Keep the calculations in the test independent of each backend.

use super::*;
use arbolearn::rl::{
    mdp::Mdp,
    planning::{FiniteModel, OneStep},
};
use arbolearn_device::{Config, Root, RootPolicy, RootReadout, Table};
use arbolearn_envs::{CliffWalking, FrozenLake};

#[derive(Module, Debug)]
struct Head {
    #[module(skip)]
    start: usize,
    #[module(skip)]
    width: usize,
}

impl Network for Head {
    fn inputs(&self) -> usize {
        2 * self.width
    }
    fn outputs(&self) -> usize {
        self.width
    }
    fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        input.narrow(1, self.start, self.width)
    }
}

fn check_depth_one(mdp: &Mdp, observations: &[Discrete<usize, usize>]) -> Vec<Vec<f64>> {
    let gamma = 0.875;
    let leaf: Vec<_> = (0..mdp.states())
        .map(|s| ((17 * s + 4) % 19) as f64 / 8.)
        .collect();
    let exact = mdp
        .lookahead(gamma, 1, RootRule::GREEDY, Some(&leaf))
        .unwrap();
    let mut model = FiniteModel::new(mdp, gamma, Some(&leaf)).unwrap();
    let table = Table::from_finite(&model).unwrap();
    let obs = observations.iter().collect::<Vec<_>>();
    let depth = OneStep::new(&mut model)
        .with_batch_limit(7)
        .values(&obs)
        .unwrap();
    let roots = observations
        .iter()
        .map(|o| Root::new(o.state))
        .collect::<Vec<_>>();
    let config = Config {
        budget: mdp.actions() as u32,
        max_depth: Some(1),
        root: Some(RootPolicy::Interior),
        rule: arbolearn_device::Rule::Uct { c: 1. },
        ..Config::default()
    };
    let outcomes = table.search(&roots, config).unwrap();
    #[cfg(feature = "resident")]
    let gpu = table.cuda(0).search(&roots, config).unwrap();
    let mut scores = Vec::new();
    for (i, state) in observations.iter().enumerate() {
        let reference = exact.source.at(state.state).unwrap();
        let mut row = vec![0.; mdp.actions()];
        for (j, &(a, value)) in reference.values.iter().enumerate() {
            assert_eq!(
                value,
                mdp.action_value(state.state, a, gamma, &leaf).unwrap()
            );
            assert_eq!(depth[i].values[j].0, a);
            assert!((depth[i].values[j].1 - value).abs() < 1e-12);
            assert_eq!(outcomes[i].visits[a], 1);
            assert!((outcomes[i].qvalues[a][0] - value).abs() < 1e-12);
            #[cfg(feature = "resident")]
            {
                assert_eq!(gpu[i].visits[a], 1);
                assert!((gpu[i].qvalues[a][0] - value).abs() < 1e-12);
            }
            // DQN reads f32 scores. Use precisely those numbers on every side.
            row[a] = f64::from(value as f32);
        }
        scores.push(row);
    }
    scores
}

fn check_roots(mdp: Mdp) {
    let observations = (0..mdp.states())
        .filter_map(|s| {
            mdp.legal(s)
                .filter(|a| !a.is_empty())
                .map(|a| Discrete::new(s, a.to_vec()))
        })
        .collect::<Vec<_>>();
    let w = mdp.actions();
    let scores = check_depth_one(&mdp, &observations);
    // A second, frozen set of estimates has a different continuation.
    let other = mdp.lookahead(0.5, 3, RootRule::GREEDY, None).unwrap();
    let mut selector = Vec::new();
    let mut critic = Vec::new();
    let mut mask = Vec::new();
    let mut rows = Vec::new();
    for (i, state) in observations.iter().enumerate() {
        let mut y = vec![0.; w];
        for (a, v) in other.source.at(state.state).unwrap().values {
            y[a] = f64::from(v as f32);
        }
        // Reverse and truncate legal lists to distinguish first maximum,
        // shared ties and padded network order.
        let mut actions = state.actions.clone();
        actions.rotate_left(i % w);
        actions.reverse();
        let legal = 2 + i % (w - 1);
        for (rank, &a) in actions.iter().enumerate() {
            selector.push(scores[i][a]);
            critic.push(y[a]);
            mask.push(rank < legal);
        }
        actions.truncate(legal);
        let x = scores[i]
            .iter()
            .chain(&y)
            .map(|&q| q as f32)
            .collect::<Vec<_>>();
        rows.push(Row {
            observation: Discrete::new(x.clone(), [0]),
            action: 0,
            info: (),
            next: Step {
                observation: Discrete::new(x, actions),
                reward: 0.,
                discount: 1.,
                end: End::Truncated,
            },
        });
    }
    let batch = rows.iter().collect::<Vec<_>>();
    for mode in [Rule::Dqn, Rule::Double] {
        let q = if mode == Rule::Dqn {
            &critic
        } else {
            &selector
        };
        let config = DqnConfig {
            gamma: 1.,
            rule: mode,
            ..Default::default()
        };
        let mut learner = Dqn::new(Head { start: 0, width: w }, &device(), config).unwrap();
        learner.target = Head { start: w, width: w };
        #[cfg(feature = "resident")]
        let mut gpu = arbolearn_device::cuda::CudaRootBatch::from_owned_pair(
            w,
            q.clone(),
            critic.clone(),
            None,
            Some(&mask),
            0,
        )
        .unwrap();
        for rule in [
            RootRule::Argmax,
            RootRule::GREEDY,
            RootRule::Elite(1),
            RootRule::Elite(2),
            RootRule::Visits,
            RootRule::EpsilonGreedy(0.25),
            RootRule::Boltzmann(0.75),
        ] {
            let labels = learner.targets_with_rule(&batch, rule).unwrap();
            let mut dense = RootReadout::new(w, q, rule).with_critic(&critic);
            dense.eligible = Some(&mask);
            let host = dense.targets().unwrap();
            let only = dense.values().unwrap();
            #[cfg(feature = "resident")]
            let device = gpu.run(rule).unwrap();
            for (i, row) in rows.iter().enumerate() {
                let k = row.next.observation.actions.len();
                let start = w * i;
                let live = start..start + k;
                let mut policy = vec![0.; w];
                let (v, _) = arbolearn::root::BranchRule::from(rule)
                    .write_values(
                        0,
                        &q[live.clone()],
                        Some(&critic[live]),
                        None,
                        &mut policy[..k],
                    )
                    .unwrap();
                assert!((host.value[i] - v).abs() < 1e-12);
                assert!((only[i] - v).abs() < 1e-12);
                assert!(
                    (f64::from(labels[i]) - v).abs() < 2e-5 * v.abs().max(1.),
                    "{mode:?} {rule:?} row {i}: {} vs {v}",
                    labels[i]
                );
                #[cfg(feature = "resident")]
                assert!((device.value[i] - v).abs() < 1e-11);
                for (j, &p) in policy.iter().enumerate() {
                    assert!((host.policy[start + j] - p).abs() < 1e-12);
                    #[cfg(feature = "resident")]
                    assert!((device.policy[start + j] - p).abs() < 1e-12);
                }
            }
        }
    }
}

#[test]
fn full_expansion_matches_search_and_both_q_learners_on_dry_and_slippery_grids() {
    for mdp in [
        FrozenLake::dry().model(),
        FrozenLake::default().model(),
        CliffWalking::default().model(),
        CliffWalking::slippery().model(),
    ] {
        check_roots(mdp.unwrap());
    }
}
