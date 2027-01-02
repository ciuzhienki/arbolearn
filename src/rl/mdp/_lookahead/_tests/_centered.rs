//! On-demand sampling with a frozen continuation.
use super::*;

#[test]
fn sampled_centering_preserves_successors_and_corrects_only_simulated_rewards() {
    let model = cycle();
    let leaf = [4., -2., f64::NAN];
    for gamma in [0., 0.5, 1.] {
        let layer = model
            .lookahead(gamma, 1, Rule::GREEDY, Some(&leaf))
            .unwrap()
            .source;
        for (state, action) in [(0, 0), (0, 2), (1, 1)] {
            let target = model
                .action_value(state, action, gamma, layer.continuation())
                .unwrap();
            for seed in 0..64 {
                let mut raw = Rng::new(seed);
                let mut draws = raw.clone();
                let before = model.sample(state, action, &mut raw).unwrap();
                let after = layer.sample_centered(state, action, &mut draws).unwrap();
                assert_eq!(draws, raw);
                assert_eq!(before.observation, after.observation);
                assert_eq!(before.end, after.end);
                assert_eq!(before.discount, after.discount);
                let estimate = layer.continuation()[after.observation.state];
                let edge = after.backup(gamma);
                assert!((edge.apply(estimate) - target).abs() < 1e-14);
                assert!((edge.apply(estimate + 1.) - (target + edge.discount)).abs() < 1e-14);
            }
        }
    }
}

#[test]
fn sampled_centering_rolls_back_overflow_and_preserves_deterministic_rewards() {
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(0.125, 0, 0.), Branch::new(0.875, 1, 0.)]],
            vec![vec![Branch::new(1., 1, 1.)]],
        ],
    )
    .unwrap();
    let layer = model
        .lookahead(1., 1, Rule::GREEDY, Some(&[-f64::MAX, f64::MAX]))
        .unwrap()
        .source;
    let mut hits = 0;
    for seed in 0..128 {
        let mut draws = Rng::new(seed);
        let frozen = draws.clone();
        assert_eq!(layer.sample_centered(1, 0, &mut draws).unwrap().reward, 1.);
        assert_eq!(layer.sample_centered(1, 1, &mut draws), Err(Error::Action));
        assert_eq!(draws, frozen);
        if model
            .sample(0, 0, &mut draws.clone())
            .unwrap()
            .observation
            .state
            == 0
        {
            assert_eq!(
                layer.sample_centered(0, 0, &mut draws),
                Err(Error::NonFinite)
            );
            assert_eq!(draws, frozen);
            hits += 1;
        }
    }
    assert!(hits > 0);
}
