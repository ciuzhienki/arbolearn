//! Keep explicit prior updates separate from the allocator's readout.
use super::*;

fn solve(
    priors: Vec<f32>,
    exclude: Vec<u8>,
    root: RootPolicy,
    budget: u32,
    transform: Transform,
) -> ModelSearch<u32, u8, Score> {
    let node = Prediction::Decision {
        handle: 1,
        player: 0,
        value: score(0.),
        actions: (0..priors.len() as u8).collect(),
        priors,
    };
    let mut tree = ModelSearch::new(
        &node,
        Config {
            interior: Interior::Uct { c: 0. },
            transform,
            ..Config::default()
        },
    )
    .unwrap();
    tree.begin(Spec {
        root,
        exclude,
        noise: Noise::Zero,
        ..Spec::halving(budget)
    })
    .unwrap();
    let mut requests = Vec::new();
    loop {
        let report = tree.step(1, &mut requests);
        for r in requests.drain(..) {
            let q = if r.state.action == 0 { -1. } else { 1. };
            tree.resolve(
                r.token,
                &Transition {
                    reward: score(q),
                    discount: 0.,
                    child: Prediction::Terminal(score(0.)),
                },
            )
            .unwrap();
        }
        if matches!(report.status, Status::Finished(_)) {
            return tree;
        }
    }
}

#[test]
fn uct_teaches_a_winning_action_even_if_its_network_prior_is_zero() {
    let tree = solve(
        vec![1., 0.],
        vec![],
        RootPolicy::Interior,
        64,
        Transform::default(),
    );
    let out = tree.outcome();
    assert_eq!(out.played_action(), Some(1));
    assert_eq!(
        out.visit_counts().map(|(_, n, _)| n).collect::<Vec<_>>(),
        [1, 63]
    );
    let targets = out.training_targets();
    assert!(targets.policy[1].1 > 0.5, "{targets:?}");
    assert!(targets.value.unwrap().of(0) > 0.);
    assert_eq!(targets.value, out.policy_value());
    let explicit = out.targets_with(crate::root::PriorUpdate::new(1.)).unwrap();
    assert_eq!(explicit.policy, [(0, 1.), (1, 0.)]);
    assert_eq!(explicit.value, Some(score(-1.)));
}

#[test]
fn uct_completion_and_policy_share_the_legal_uniform_reference() {
    for priors in [vec![1., 0., 0., 0.], vec![8., 1., 0., 0.]] {
        // The standardized transform has only terminal predictions
        // and can round every lower probability to zero. Use a bounded
        // scale to distinguish a low probability from missing support.
        let tree = solve(priors, vec![3], RootPolicy::Interior, 2, Transform::Gumbel);
        let out = tree.outcome();
        let missing = out.action_estimate(2).unwrap();
        assert_eq!(missing.q, score(0.));
        assert!(missing.probability > 0.);
        assert_eq!(out.action_estimate(3).unwrap().probability, 0.);
        assert!(out.action_estimates().unwrap().iter().all(|&(a, _)| a != 3));
        let targets = out.training_targets();
        assert_eq!(targets.value, out.policy_value());
        assert_eq!(targets.policy, out.improved_policy());
        let p = |a| targets.policy.iter().find(|(k, _)| *k == a).unwrap().1;
        assert!(p(1) > p(2) && p(2) > p(0));
        assert!((missing.value.of(0) - (p(1) - p(0))).abs() < 1e-12);
    }
}

#[test]
fn a_halving_root_still_uses_its_priors_with_uct_in_the_interior() {
    let tree = solve(
        vec![1., 0.],
        vec![],
        RootPolicy::Halving { candidates: 2 },
        8,
        Transform::default(),
    );
    assert_eq!(tree.outcome().improved_policy(), [(0, 1.), (1, 0.)]);
}
