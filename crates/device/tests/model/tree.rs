//! Read the same search policy through different model interfaces.

use super::*;
use arbolearn::{rl::control::ActionProbability, root::TreePolicy};

#[test]
fn actor_uses_the_same_policy_for_live_play_queries_and_replay() {
    let cfg = Config {
        budget: 2,
        gumbel_scale: 0.5,
        ..Config::default()
    };
    let mut direct = ModelPlanner::new(TwoPlayers, NonZeroUsize::new(4).unwrap(), cfg)
        .with_workers(NonZeroUsize::new(2).unwrap())
        .with_target(Target::Recommended);
    direct.play = Play::Mode;
    let mut policy = direct.with_tree_policy(TreePolicy::PREDICTED);
    let obs = Discrete::new((), [1, 0]);
    let mut rng = Rng::new(19);
    let mut expected = rng.clone();
    expected.next_u64();
    let step = policy.act(&obs, &mut rng).unwrap();
    assert_eq!(expected, rng);
    assert_eq!(step.action, 1);
    assert_eq!(step.info.policy, [(0, 0.), (1, 1.)]);
    let value = GeneralSum([1., 5.]);
    assert_eq!(step.info.value, Some(value));
    assert_eq!(policy.action_probability(&obs, &step, &0), Some(0.));

    let queries = [Some(&0), Some(&1), None].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 19,
    });
    let scores = policy.evaluate_actions(&queries).unwrap();
    assert_eq!(
        scores[0],
        ActionEstimate {
            probability: 0.,
            value,
            q: GeneralSum([5., 2.]),
        }
    );
    assert_eq!(
        scores[1],
        ActionEstimate {
            value,
            q: value,
            probability: 1.
        }
    );
    assert_eq!(scores[2], ActionEstimate::bootstrap(value));
    assert!(policy.evaluate_actions(&[]).unwrap().is_empty());

    policy.inner.config.budget = 1;
    policy.inner.play = Play::Improved;
    let partial = policy.act(&obs, &mut rng).unwrap();
    assert_eq!(partial.info.policy.len(), 1);
    let missing = policy.evaluate_actions(&queries).unwrap_err();
    assert!(matches!(
        missing,
        CallbackError::Search(Error::Root { row: 0 | 1 })
    ));
    policy.policy.root = Rule::Elite(2);
    let frozen = rng.clone();
    assert!(policy.act(&obs, &mut rng).is_err());
    assert_eq!(rng, frozen);
}

#[test]
fn observed_masks_and_seeds_survive_compilation_through_chance_states() {
    let env = FrozenLake::default();
    let mdp = env.model().unwrap();
    let estimates: Vec<_> = (0..mdp.states()).map(|s| s as f64 / 32.).collect();
    let model = FiniteModel::new(&mdp, 0.97, Some(&estimates)).unwrap();
    let table = Table::from_finite(&model).unwrap();
    let width = NonZeroUsize::new(model.width()).unwrap();
    let cfg = Config {
        budget: 39,
        gumbel_scale: 0.7,
        trace_decay: 0.625,
        max_depth: Some(6),
        search_single_action: true,
        ..Config::default()
    };
    let observation = Discrete::new(0, [3, 0, 1]);
    let queries = [None, Some(&0), Some(&3)].map(|action| ActionQuery {
        observation: &observation,
        action,
        seed: 17,
    });
    for rules in [
        TreePolicy::PREDICTED,
        TreePolicy::new(Rule::GREEDY, Rule::Visits),
    ] {
        let mut live = ModelPlanner::new(Measured::new(model.clone()), width, cfg)
            .with_workers(NonZeroUsize::new(2).unwrap())
            .with_tree_policy(rules);
        let mut compiled = table.tree_planner::<f64>(cfg, rules, 2);
        live.inner.play = Play::Improved;
        compiled.inner.play = Play::Improved;
        let scores = live.evaluate_actions(&queries).unwrap();
        assert_eq!(scores, compiled.evaluate_actions(&queries).unwrap());
        let mut rng = Rng::new(17);
        let mut other = rng.clone();
        let actual = live.act(&observation, &mut rng).unwrap();
        let expected = compiled.act(&observation, &mut other).unwrap();
        assert_eq!(actual, expected);
        assert_eq!(rng, other);
        assert_eq!(actual.info.value, Some(scores[0].value));
        assert!(actual.info.policy.iter().all(|&(i, _)| i != 2));
        for (&a, score) in [&0, &3].into_iter().zip(&scores[1..]) {
            let probability = live.action_probability(&observation, &actual, &a).unwrap();
            assert!((probability - score.probability).abs() < 1e-14);
        }
        let lanes = || RunnerPool::new((13..55).map(|i| env.clone().runner(i))).unwrap();
        let mut a = Vec::new();
        let mut b = Vec::new();
        lanes().collect(&mut live, 5, &mut a).unwrap();
        lanes().collect(&mut compiled, 5, &mut b).unwrap();
        assert_eq!(a, b);
        let counts = live.inner.model.counts();
        assert!(counts.initial_batches < counts.initial_rows);

        let mut bad = table.tree_planner::<Payoff>(cfg, rules, 1);
        let frozen = rng.clone();
        assert_eq!(bad.act(&observation, &mut rng), Err(Error::Dimensions));
        assert_eq!(rng, frozen);
        let compact = table.to_f32().unwrap();
        let mut narrow = compact.tree_planner::<f64>(cfg, rules, 1);
        let answer = narrow.evaluate_actions(&queries).unwrap();
        assert!(
            answer
                .iter()
                .all(|s| s.value.is_finite() && s.q.is_finite())
        );
        #[cfg(feature = "cuda")]
        {
            let gpu = table.cuda(0);
            let mut resident = gpu.tree_planner::<f64>(cfg, rules);
            resident.inner.play = Play::Improved;
            let step = resident.act(&observation, &mut Rng::new(17)).unwrap();
            assert_eq!(actual.action, step.action);
            for (a, b) in scores
                .iter()
                .zip(resident.evaluate_actions(&queries).unwrap())
            {
                assert!((a.value - b.value).abs() < 1e-12);
                assert!((a.q - b.q).abs() < 1e-12);
                assert!((a.probability - b.probability).abs() < 1e-12);
            }
        }
    }
}

#[test]
fn live_prior_readout_preserves_player_coordinates_and_validates_before_inference() {
    use arbolearn::root::{Branch, PriorUpdate, TreeReadout, prior_targets};

    let cfg = Config {
        budget: 2,
        gumbel_scale: 1.5,
        ..Config::default()
    };
    let mut model = ModelPlanner::new(
        Measured::new(TwoPlayers),
        NonZeroUsize::new(4).unwrap(),
        cfg,
    );
    model.play = Play::Improved;
    let mut policy = model.with_tree_policy(TreeReadout::prior(
        Rule::Visits,
        PriorUpdate::new(1.).with_max_kl(f64::NAN),
    ));
    let obs = Discrete::new((), [1, 0]);
    let mut rng = Rng::new(81);
    let queries = [Some(&1), Some(&0), None].map(|action| ActionQuery {
        observation: &obs,
        action,
        seed: 81,
    });
    assert!(policy.act(&obs, &mut rng).is_err());
    assert!(policy.evaluate_actions(&queries).is_err());
    assert_eq!(rng, Rng::new(81));
    assert_eq!(policy.inner.model.counts().initial_rows, 0);
    let update = PriorUpdate::new(3.).with_max_kl(0.08);
    let mut policy = policy.with_prior(update);
    let expected = prior_targets(
        1,
        [
            Branch::new(0, GeneralSum([5., 2.])),
            Branch::new(1, GeneralSum([1., 5.])),
        ],
        &[1., 1.],
        update,
    )
    .unwrap();
    let step = policy.act(&obs, &mut rng).unwrap();
    assert_eq!(step.info, expected);
    let scores = policy.evaluate_actions(&queries).unwrap();
    for (i, a) in [1, 0].into_iter().enumerate() {
        assert_eq!(
            Some(scores[i].probability),
            expected.probability_of(arbolearn::root::Selection::Sample, |&slot| slot == a)
        );
        assert_eq!(scores[i].value, expected.value.unwrap());
    }
    assert_eq!(
        scores[2],
        ActionEstimate::bootstrap(expected.value.unwrap())
    );
}
