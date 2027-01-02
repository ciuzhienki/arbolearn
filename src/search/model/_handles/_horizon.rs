use super::*;

#[test]
fn fixed_horizon_validates_the_last_prediction_and_retires_its_handle() {
    for unvisited in [false, true] {
        let mut tree =
            ModelSearch::new_with_horizon(&decision(0), Config::default(), NonZeroU32::MIN)
                .unwrap();
        let mut requests = Vec::new();
        if unvisited {
            // The pending root has no path edges after advancing.
            tree.advance(1).unwrap();
        }
        tree.begin(Spec::halving(32)).unwrap();
        tree.step(1, &mut requests);
        let token = requests[0].token;
        let action = requests[0].state.action;
        let mut edge = Transition {
            reward: ZeroSum(1.),
            discount: 0.5,
            child: Prediction::Chance {
                handle: 7,
                value: ZeroSum(4.),
                outcomes: vec![(0, -1.)],
            },
        };
        assert_eq!(tree.resolve(token, &edge), Err(Error::InvalidProbability));
        assert!(tree.take_released().is_empty());
        edge.child = Prediction::Chance {
            handle: 7,
            value: ZeroSum(4.),
            outcomes: vec![(0, 1.)],
        };
        assert_eq!(edge.child.handle(), Some(&7));
        tree.resolve(token, &edge).unwrap();
        if !unvisited {
            assert_eq!(
                tree.outcome().root_node().edge(action).unwrap().value(),
                Some(ZeroSum(3.))
            );
            assert_eq!(tree.take_released(), [7]);
            tree.advance(action).unwrap();
            assert_eq!(tree.take_released(), [0]);
        } else {
            assert_eq!(tree.take_released(), [0, 7]);
        }
        assert_eq!(tree.root_handle(), None);
        assert_eq!(tree.outcome().value(), ZeroSum(4.));
        assert!(tree.into_handles().is_empty());
    }
}

#[test]
fn a_live_cutoff_supplies_one_noise_sample_even_on_reset() {
    for packet in [1, 8] {
        for live in [true, false] {
            let root = Prediction::Decision {
                handle: 0,
                player: 0,
                value: 0.,
                actions: vec![0, 1],
                priors: vec![99., 1.],
            };
            let mut tree =
                ModelSearch::new_with_horizon(&root, Config::default(), NonZeroU32::MIN).unwrap();
            let mut spec = Spec::halving(8);
            spec.noise = Noise::Zero;
            for reset in [false, true] {
                spec.statistics = Statistics::Reset;
                tree.begin(spec.clone()).unwrap();
                let mut requests = Vec::new();
                let mut seen = 0;
                loop {
                    requests.clear();
                    let step = tree.step(packet, &mut requests);
                    if let Status::Finished(_) = step.status {
                        assert!(requests.is_empty());
                        break;
                    }
                    assert!(step.placed > 0 || !requests.is_empty());
                    for request in &requests {
                        let a = request.state.action;
                        let value = 1. + f64::from(a) * 0.01;
                        let child = if live {
                            Prediction::Decision {
                                handle: a + 1,
                                player: 0,
                                value,
                                actions: vec![0, 1],
                                priors: vec![1., 1.],
                            }
                        } else {
                            Prediction::Terminal(value)
                        };
                        tree.resolve(
                            request.token,
                            &Transition {
                                reward: 0.,
                                discount: 1.,
                                child,
                            },
                        )
                        .unwrap();
                        seen += 1;
                    }
                }
                assert_eq!(seen, if reset { 0 } else { 2 });
                let result = tree.outcome();
                assert_eq!(result.played_action(), Some(if live { 0 } else { 1 }));
                let leaf = result.root_node().edge(0).unwrap().child.unwrap();
                assert_eq!(result.root_node().edge(0).unwrap().visits, 4);
                assert_eq!(result.root_node().edge(1).unwrap().visits, 4);
                assert_eq!(leaf.bootstrapped(), live);
                assert_eq!(leaf.evaluation(), live.then_some(1.));
                let p = result.improved_policy()[0].1;
                let sigma = ((1. + 1.01_f64.powi(2)) / 4.).sqrt();
                let scale = if live { 2. / sigma } else { 2e8 };
                assert!((result.standardized_scale(4) - scale).abs() < 1e-12);
                assert_eq!(result.standardized_scale(0), 0.);
                let expected = if live {
                    99. / (99. + (0.02 / sigma).exp())
                } else {
                    0.
                };
                assert!((p - expected).abs() < 1e-7, "{p} vs {expected}");
            }
        }
    }
}
