use super::*;
use crate::rl::{planning::Planner, returns::ReturnPlan};
use crate::root::TreeRule;
use crate::search::NodeKind;
use crate::utility::Backup;
use std::num::NonZeroU32;

fn fit() -> ReturnPlan {
    ReturnPlan::fit_for_test(&[(1, 0.25), (2, 0.25), (4, 0.5)])
}

fn near(x: f64, y: f64) {
    assert!((x - y).abs() < 1e-12, "{x} != {y}");
}

#[test]
fn every_search_prefix_matches_the_direct_mixture() {
    let plan = fit();
    let start = Discrete::new(0_u32, [0_u8]);
    for horizon in 1..=6 {
        let step = |i: &u32, _| Ok::<_, ()>(Step::new(Discrete::new(i + 1, [0_u8]), -1.));
        let model = Deterministic::new(0.75, step, |o| 4. * f64::from(o.state)).unwrap();
        let mut planner = Planner::new(model, 8);
        planner.config.search_single_action = true;
        planner.spec.noise = Noise::Zero;
        let mut search = planner
            .recurrent()
            .with_return_plan(&plan)
            .with_horizon(NonZeroU32::new(horizon).unwrap());
        let values = search
            .inspect([(7, &start)], |_, out| {
                out.revalue(TreeRule::default()).unwrap()[0].value
            })
            .unwrap();
        let path = (1..=horizon).map(|i| {
            (
                Backup {
                    reward: -1.,
                    discount: 0.75,
                },
                4. * f64::from(i),
            )
        });
        near(values[0], plan.edges(path).unwrap().target());
    }
}

#[test]
fn mixed_batches_use_the_owning_roots_decision_count() {
    let plan = fit();
    let mdp = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(0.5, 1, 1.), Branch::new(0.5, 2, 1.)]],
            vec![vec![Branch::new(1., 3, 2.)]],
            vec![vec![Branch::new(1., 3, 2.)]],
            vec![vec![Branch::new(1., 4, 11.)]],
            vec![vec![]],
        ],
    )
    .unwrap();
    let model = FiniteModel::new(&mdp, 0.5, Some(&[0., 4., 4., 8., 0.])).unwrap();
    let roots = [0, 1, 3].map(|s| Discrete::new(s, [0_usize]));
    for packet in [1, 4] {
        for limit in [1, 2, 64] {
            let mut planner = Planner::new(&model, 32).with_batch_limit(limit);
            planner.config.search_single_action = true;
            planner.spec.noise = Noise::Zero;
            planner.packet = packet;
            let inspect = |capped: bool,
                           obs: &Discrete<usize, usize>,
                           out: model::ModelOutcome<'_, usize, f64>| {
                let edge = out.root_node().edge(0).unwrap();
                let first = edge.backup().unwrap();
                match obs.state {
                    0 => {
                        let chance = edge.child.unwrap();
                        assert_eq!(chance.kind(), NodeKind::Chance);
                        assert_eq!((first.reward, first.discount), (0., 1.));
                        for outcome in chance.edges() {
                            let b = outcome.backup().unwrap();
                            near(b.reward, 1.5);
                            near(b.discount, 0.375);
                            let next = outcome.child.unwrap().edge(0).unwrap();
                            let second = next.backup().unwrap();
                            near(second.reward, 2. + 4. / 3.);
                            near(second.discount, 1. / 3.);
                            // State 3 arrives after two decisions and a chance outcome.
                            let child = next.child.unwrap();
                            assert_eq!(child.bootstrapped(), capped);
                            if capped {
                                assert_eq!(child.value(), Some(8.));
                            }
                        }
                    }
                    1 => {
                        // The very same 1 -> 3 edge now follows the root.
                        near(first.reward, 3.);
                        near(first.discount, 0.375);
                        assert_eq!(edge.child.unwrap().kind(), NodeKind::Decision(0));
                    }
                    _ => {
                        assert_eq!(obs.state, 3);
                        assert_eq!(edge.child.unwrap().kind(), NodeKind::Terminal);
                        assert!(!edge.child.unwrap().bootstrapped());
                        assert_eq!(first.reward, 11.);
                    }
                }
            };
            for capped in [false, true] {
                let mut search = planner.recurrent().with_return_plan(&plan);
                if capped {
                    search = search.with_decision_horizon(NonZeroU32::new(2).unwrap());
                }
                for _ in 0..2 {
                    search
                        .inspect(roots.iter().map(|obs| (13, obs)), |obs, out| {
                            inspect(capped, obs, out);
                        })
                        .unwrap();
                }
            }
        }
    }
}

#[test]
fn a_decision_cutoff_can_follow_multiple_afterstates_and_a_hard_limit_still_wins() {
    use crate::model::{Evaluator, Input, Prediction, Transition};
    use crate::rl::planning::Model;
    use std::num::NonZeroUsize;

    #[derive(Default)]
    struct Chain {
        rows: usize,
        released: Vec<usize>,
    }

    fn decision(handle: usize) -> Prediction<usize, u8, f64> {
        Prediction::Decision {
            handle,
            value: handle as f64,
            player: 0,
            actions: vec![0],
            priors: vec![1.],
        }
    }

    impl Model<(), u8> for Chain {
        type Handle = usize;
        type Utility = f64;
        fn initial(
            &mut self,
            states: &[&Discrete<(), u8>],
            out: &mut Vec<Prediction<usize, u8, f64>>,
        ) {
            out.extend(states.iter().map(|_| decision(0)));
        }
        fn release(&mut self, handle: usize) {
            self.released.push(handle);
        }
    }

    impl Evaluator<usize, u8, f64> for Chain {
        fn evaluate(
            &mut self,
            batch: &[&Input<usize, u8>],
            out: &mut Vec<Transition<usize, u8, f64>>,
        ) {
            for input in batch {
                self.rows += 1;
                let next = input.parent + 1;
                let child = if next.is_multiple_of(3) {
                    decision(next)
                } else {
                    Prediction::Chance {
                        handle: next,
                        value: next as f64,
                        outcomes: vec![(0, 1.)],
                    }
                };
                out.push(Transition {
                    reward: 0.,
                    discount: 1.,
                    child,
                });
            }
        }
    }

    let first = crate::rl::returns::ReturnFit::<f64>::new(NonZeroUsize::MIN).freeze();
    let start = Discrete::new((), [0_u8]);
    for (moves, transitions, count, root_q) in
        [(1, 12, 3, 3.), (2, 12, 6, 3.), (1, 2, 2, 2.), (2, 4, 4, 3.)]
    {
        for reversed in [true, false] {
            let mut planner = Planner::new(Chain::default(), 16);
            planner.config.search_single_action = true;
            planner.spec.noise = Noise::Zero;
            let tree = planner.recurrent().with_return_plan(&first);
            let moves = NonZeroU32::new(moves).unwrap();
            let transitions = NonZeroU32::new(transitions).unwrap();
            let mut tree = if reversed {
                tree.with_horizon(transitions).with_decision_horizon(moves)
            } else {
                tree.with_decision_horizon(moves).with_horizon(transitions)
            };
            let rows = tree
                .inspect([(0, &start)], |_, out| {
                    let mut child = out.root_node();
                    for _ in 0..count {
                        child = child.edge(0).unwrap().child.unwrap();
                    }
                    assert!(child.bootstrapped());
                    assert_eq!(child.value(), Some(count as f64));
                    out.revalue(TreeRule::default()).unwrap()[0].value
                })
                .unwrap();
            near(rows[0], root_q);
            assert_eq!(planner.evaluator.rows, count);
            planner.evaluator.released.sort_unstable();
            assert_eq!(planner.evaluator.released, (0..=count).collect::<Vec<_>>());
        }
    }
}

#[test]
fn a_decision_cutoff_changes_packet_capacity_even_with_zero_residuals() {
    // The common outcome enters a forced loop. The two terminal rewards
    // cancel in the afterstate prediction, so every live prediction is zero.
    let mdp = Mdp::new(
        0,
        vec![
            vec![
                vec![
                    Branch::new(95. / 128., 1, 0.),
                    Branch::new(32. / 128., 2, -1. / 32.),
                    Branch::new(1. / 128., 2, 1.),
                ],
                vec![Branch::new(1., 2, -1. / 256.)],
            ],
            vec![vec![Branch::new(1., 1, 0.)], vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap();
    let model = FiniteModel::new(&mdp, 1., None).unwrap();
    assert!(model.nodes().iter().all(|n| n.value == 0.));
    let start = Discrete::new(0_usize, [0_usize, 1]);
    let plan = ReturnPlan::fit_for_test(&[(1, 1.)]);
    let run = |packet, capped| {
        let mut planner = Planner::new(&model, 128);
        planner.packet = packet;
        planner.spec.noise = Noise::Zero;
        let mut search = planner.recurrent().with_return_plan(&plan);
        if capped {
            search = search.with_decision_horizon(NonZeroU32::MIN);
        }
        search
            .inspect([(0, &start)], |_, out| {
                let a = out.root_node().edge(0).unwrap();
                let b = out.root_node().edge(1).unwrap();
                assert_eq!((a.visits, b.visits), (64, 64));
                assert_eq!(b.value(), Some(-1. / 256.));
                assert_eq!(out.standardized_scale(1), 1e8);
                let chance = a.child.unwrap();
                let counts = [0, 1, 2].map(|i| chance.edge(i).unwrap().visits);
                (counts, a.value().unwrap(), out.played_action().unwrap())
            })
            .unwrap()[0]
    };
    // A new request in the loop can take only one visit per packet.
    // A cached bootstrap accepts the whole allocation. This changes the
    // packet sizes at the chance node and can leave the rare outcome unseen.
    let serial = run(1, false);
    assert_eq!(serial, ([47, 15, 1], 0., 0));
    assert_eq!(run(1, true), serial);
    assert_eq!(run(4, false), serial);
    let (counts, value, action) = run(4, true);
    assert_eq!((counts, action), ([47, 16, 0], 1));
    near(value, -63. / (64. * 127.));
}
