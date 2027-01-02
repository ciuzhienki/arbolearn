use super::*;
mod distill;
#[cfg(feature = "search")]
mod leaves;
use crate::{_network::read, default_device};
use arbolearn::rl::{
    ActionQuery, Discrete, End, Policy, PolicyEvaluator, Step, Transition,
    returns::{TraceConfig, bootstrap_returns, reanalyze_vtrace},
};
use burn::module::{Module, Param};
use burn::tensor::Tensor;

#[derive(Module, Debug)]
struct Scores {
    weights: Param<Tensor<2>>,
}

impl Network for Scores {
    fn inputs(&self) -> usize {
        1
    }
    fn outputs(&self) -> usize {
        4
    }
    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        x.matmul(self.weights.val())
    }
}

fn model(device: &Device) -> Scores {
    Scores {
        weights: Param::from_tensor(Tensor::from_data([[1000.0, 0.0, 3.0f32.ln(), 1.0]], device)),
    }
}

fn learner() -> CategoricalPpo<Scores> {
    let d = default_device();
    CategoricalPpo::new(
        model(&d),
        &d,
        PpoConfig {
            gamma: 0.5,
            epochs: 1,
            normalize: false,
            learning_rate: 0.05,
            ..Default::default()
        },
    )
    .unwrap()
}

fn view() -> Discrete<[f32; 1], usize> {
    Discrete::new([1.0], [2, 1])
}

fn sample(actor: &mut Categorical<Scores>) -> CategoricalRow<[f32; 1]> {
    let observation = view();
    let decision = actor.act(&observation, &mut Rng::new(17)).unwrap();
    Transition {
        observation,
        action: decision.action,
        info: decision.info,
        next: Step {
            observation: Discrete::new([4.0], []),
            reward: 0.0,
            end: End::Truncated,
            discount: 1.0,
        },
    }
}

#[test]
fn sampling_respects_each_mask_and_the_checked_action_order() {
    let agent = learner();
    let mut policy = agent.policy();
    let obs = view();
    let mut reversed = obs.clone();
    reversed.actions.reverse();
    let only = Discrete::new([1.0], [1]);
    let estimates = policy.predict(&[&obs, &reversed, &only]).unwrap();
    // Use the logits actually produced by this shape of matrix multiply. The stored ln(3) can round during multiplication on an accelerator.
    let input = Tensor::from_data([[1.0f32]; 3], &default_device());
    let logits = read(agent.model().valid().forward(input)).unwrap();
    let expected_two = 1.0 / (1.0 + f64::from(logits[1] - logits[2]).exp());
    assert!(
        (estimates[0].probabilities[0] - expected_two).abs() < 1e-12,
        "{logits:?} vs {estimates:?}"
    );
    // A single-row check with equal logits has an exact reference on either device.
    assert_eq!(
        policy.predict(&[&Discrete::new([0.0], [2, 1])]).unwrap()[0].probabilities,
        [0.5, 0.5]
    );
    assert_eq!(estimates[0].probabilities[0], estimates[1].probabilities[1]);
    assert_eq!(estimates[2].probabilities, [1.0]);
    let mut rng = Rng::new(16);
    let saved = rng.clone();
    assert_eq!(agent.greedy().act(&obs, &mut rng).unwrap().action, 2);
    assert_eq!(rng, saved);
    let mut count = 0;
    for _ in 0..5000 {
        let draw = policy.choose(&obs, estimates[0].clone(), &mut rng).unwrap();
        assert_eq!(draw.info.value(), 1.0);
        let expected = match draw.action {
            1 => 1.0 - expected_two,
            2 => {
                count += 1;
                expected_two
            }
            _ => panic!("illegal action"),
        };
        assert!((f64::from(draw.info.log_probability()).exp() - expected).abs() < 1e-6);
    }
    assert!((3550..3950).contains(&count));
    for mask in [vec![], vec![1, 1], vec![3]] {
        assert!(policy.act(&Discrete::new([1.0], mask), &mut rng).is_err());
    }
}

#[test]
fn a_masked_logit_does_not_affect_the_ppo_ratio_or_its_gradient() {
    let mut agent = learner();
    let item = sample(&mut agent.policy());
    let action = item.action;
    let before = read(agent.model().weights.val()).unwrap();
    let lanes = vec![vec![item]];
    let mut rng = Rng::new(5);
    let update = agent.update(&lanes, &mut rng).unwrap();
    // Target = 0.5 * 4, advantage = 1, initial ratio = 1.
    assert!((update.mean_loss + 0.5).abs() < 1e-5);
    let after = read(agent.model().weights.val()).unwrap();
    assert_eq!(after[0], 1000.0);
    assert!(after[action] > before[action]);
    assert!(after[3 - action] < before[3 - action]);
    assert!(after[3] > 1.0);
    assert_eq!(agent.update(&lanes, &mut rng), Err(Error::StaleRollout));
}

#[test]
fn fitted_categorical_rollouts_match_gae_on_paths_of_at_most_two_steps() {
    let collect = |agent: &CategoricalPpo<Scores>| {
        let cut = sample(&mut agent.policy());
        let mut prefix = cut.clone();
        prefix.next = Step::new(view(), 0.);
        let mut terminal = cut.clone();
        terminal.next = Step::terminal(Discrete::new([f32::NAN], []), 4.);
        let mut open = cut.clone();
        open.next = Step::new(Discrete::new([-2.], []), 1.);
        [vec![prefix, cut, terminal], vec![], vec![open]]
    };
    for lambda in [0., 0.5, 1.] {
        let plan = super::_tests::paired_plan(0.5 + 1.5 * lambda);
        let (mut fixed, mut fitted) = (learner(), learner());
        for agent in [&mut fixed, &mut fitted] {
            agent.config.normalize = true;
            agent.config.epochs = 2;
            agent.config.batch_size = 3;
        }
        fixed.config.lambda = lambda;
        let (mut rng, mut peer) = (Rng::new(11), Rng::new(11));
        let expected = fixed
            .update_with_rate(&collect(&fixed), &mut peer, 0.02)
            .unwrap();
        let lanes = collect(&fitted);
        let report = fitted
            .update_with_plan(&lanes, &mut rng, &plan, 0.02)
            .unwrap();
        assert_eq!((report.samples, report.steps), (4, 4));
        assert!(
            (report.mean_loss - expected.mean_loss).abs() < 1e-5,
            "{lambda} {report:?} vs {expected:?}"
        );
        let before = read(fixed.model().weights.val()).unwrap();
        let after = read(fitted.model().weights.val()).unwrap();
        for (a, b) in before.into_iter().zip(after) {
            assert!((a - b).abs() < 1e-5, "{lambda} {a} vs {b}");
        }
        // A state-return plan cannot legitimize old action probabilities.
        assert_eq!(
            fitted.update_with_plan(&lanes, &mut rng, &plan, 0.02),
            Err(Error::StaleRollout)
        );
        assert_eq!(rng, peer);
    }
}

#[test]
fn tampered_masks_and_foreign_data_are_rejected_before_learning() {
    let mut agent = learner();
    let row = sample(&mut agent.policy());
    let mut shuffled = row.clone();
    shuffled.observation.actions.reverse();
    let mut altered = row.clone();
    altered.action = 3 - row.action;
    let mut rng = Rng::new(6);
    let saved = rng.clone();
    for (rejected, error) in [
        (shuffled, Error::ActionMismatch),
        (altered, Error::ActionMismatch),
        (sample(&mut learner().policy()), Error::StaleRollout),
        (sample(&mut agent.greedy()), Error::StaleRollout),
    ] {
        assert_eq!(
            agent.update(&[vec![row.clone(), rejected]], &mut rng),
            Err(error)
        );
        assert_eq!(rng, saved);
    }
    let mut prefix = row.clone();
    prefix.next = Step::new(Discrete::new([1.0], [2]), 0.0);
    assert_eq!(
        agent.update(&[vec![], vec![prefix, row.clone()]], &mut rng),
        Err(Error::Discontinuous { lane: 1, row: 0 })
    );
    assert_eq!(rng, saved);
    agent.update(&[vec![row]], &mut rng).unwrap();
}

#[test]
fn continuous_and_discrete_models_require_distinct_records_for_the_same_width() {
    let mut a = learner();
    let mut rng = Rng::new(100);
    a.update(&[vec![sample(&mut a.policy())]], &mut rng)
        .unwrap();
    let snapshot =
        crate::Checkpoint::from_bytes(a.checkpoint().unwrap().to_bytes().unwrap()).unwrap();
    let d = default_device();
    let mut gaussian = Ppo::<_, 3>::new(model(&d), &d, a.config()).unwrap();
    assert!(gaussian.restore(&snapshot).is_err());
    assert!(a.restore(&gaussian.checkpoint().unwrap()).is_err());
    let mut b = CategoricalPpo::new(
        model(&d),
        &d,
        PpoConfig {
            deviation: f32::NAN,
            ..a.config()
        },
    )
    .unwrap();
    assert_eq!(a.config(), b.config());
    let stale = sample(&mut b.policy());
    b.restore(&snapshot).unwrap();
    assert_eq!(b.update(&[vec![stale]], &mut rng), Err(Error::StaleRollout));
    for agent in [&mut a, &mut b] {
        agent
            .update(&[vec![sample(&mut agent.policy())]], &mut rng)
            .unwrap();
    }
    assert_eq!(
        read(a.model().weights.val()).unwrap(),
        read(b.model().weights.val()).unwrap()
    );
}

#[cfg(feature = "search")]
#[test]
fn categorical_proposals_use_legal_order_in_both_modes() {
    use arbolearn::rl::planning::SampledPlanner;
    let mut agent = learner();
    let s = view();
    let step = |s: &Discrete<[f32; 1], usize>, &a: &usize, _: &mut Rng| {
        Ok::<_, ()>(Step::terminal(s.clone(), f64::from(a == 1)))
    };
    let mut rng = Rng::new(71);
    let mut planner = SampledPlanner::sweep(step, agent.policy(), 128);
    let row = planner.act(&s, &mut rng).unwrap();
    assert_eq!(row.action, 1);
    assert!(
        row.info
            .policy
            .iter()
            .all(|&(a, p)| s.actions.contains(&a) && (a == 1 || p == 0.))
    );
    assert!(row.info.policy.iter().filter(|x| x.1 > 0.).count() > 1);
    agent.distill([(&s, &row.info)], &mut rng).unwrap();
    let mut deterministic = SampledPlanner::sweep(step, agent.greedy(), 8);
    let row = deterministic.act(&s, &mut rng).unwrap();
    assert!(row.info.policy.iter().all(|&(a, p)| a == 2 && p == 0.125));
}

#[test]
fn vtrace_reads_a_live_critic_without_requiring_legal_actions_at_a_cut() {
    let mut agent = learner();
    let behavior = sample(&mut agent.policy());
    let deterministic = sample(&mut agent.greedy());
    let i = usize::from(behavior.action == 1);
    let first = agent.policy().predict(&[&view()]).unwrap().remove(0);
    assert_eq!(behavior.info.probability(), first.probabilities[i]);
    assert_eq!(
        (deterministic.action, deterministic.info.probability()),
        (2, 1.)
    );
    assert!(
        (f64::from(deterministic.info.log_probability()).exp() - first.probabilities[0]).abs()
            < 1e-6
    );
    let cfg = TraceConfig {
        gamma: 0.5,
        ..Default::default()
    };
    let batch = [behavior.clone(), deterministic.clone()];
    let p = agent
        .policy()
        .predict(&[&view(), &view()])
        .unwrap()
        .remove(0)
        .probabilities;
    let result = reanalyze_vtrace(
        &batch,
        &mut agent.policy(),
        cfg,
        CategoricalDraw::probability,
    )
    .unwrap();
    // Both rewards are zero and V = 1. At the cut gamma * V(final) = 2, so G = 1 + rho.
    let ratios = [(p[i] / behavior.info.probability()).min(1.), p[0]];
    for (adv, rho) in result.iter().zip(ratios) {
        assert!((adv.target - (1. + rho)).abs() < 1e-6);
        assert!((adv.advantage - rho).abs() < 1e-6);
    }
    assert_eq!(
        bootstrap_returns([&deterministic.next], &mut agent.greedy(), 0.5, 17, None).unwrap(),
        [2.]
    );
    // Refresh with a new snapshot. It may teach this transition even though PPO cannot update twice on it.
    agent
        .update(&[vec![behavior.clone()]], &mut Rng::new(5))
        .unwrap();
    let now = agent.policy().predict(&[&view()]).unwrap().remove(0);
    let v = f64::from(now.value);
    assert!(v > 1.);
    let rho = (now.probabilities[i] / behavior.info.probability()).min(1.);
    let updated = reanalyze_vtrace(
        std::slice::from_ref(&behavior),
        &mut agent.policy(),
        cfg,
        CategoricalDraw::probability,
    )
    .unwrap();
    assert!((updated[0].target - v * (1. + rho)).abs() < 1e-4);
    assert_eq!(
        agent.update(&[vec![behavior]], &mut Rng::new(5)),
        Err(Error::StaleRollout)
    );
}

#[test]
fn deterministic_mismatch_keeps_the_current_baseline_and_skips_the_invalid_cut() {
    let mut teacher = learner().greedy();
    let rows = [
        Transition {
            observation: view(),
            action: 2,
            info: 0.75,
            next: Step::new(view(), 2.),
        },
        Transition {
            observation: view(),
            action: 1,
            info: 0.25,
            next: Step::new(Discrete::new([f32::NAN], []), 4.),
        },
    ];
    let cfg = TraceConfig {
        gamma: 0.5,
        ..Default::default()
    };
    let result = reanalyze_vtrace(&rows, &mut teacher, cfg, |&p| p).unwrap();
    assert_eq!((result[0].target, result[0].advantage), (2.5, 1.5));
    assert_eq!((result[1].target, result[1].advantage), (1., 0.));
    let bad = ActionQuery {
        observation: &view(),
        action: Some(&0),
        seed: 0,
    };
    assert_eq!(teacher.evaluate_policy(&[bad]), Err(Error::ActionMismatch));
}

#[test]
fn equal_logits_use_legal_order_for_greedy_replay_and_split_stochastic_mass() {
    let agent = learner();
    let row = |legal, action| Transition {
        observation: Discrete::new([0_f32], legal),
        action,
        info: 1.,
        next: Step::terminal(Discrete::new([0_f32], []), 4.),
    };
    let rows = [
        row([2, 1], 2),
        row([2, 1], 1),
        row([1, 2], 1),
        row([1, 2], 2),
    ];
    for (mut teacher, expected) in [
        (agent.greedy(), [4., 0., 4., 0.]),
        (agent.policy(), [2.; 4]),
    ] {
        let result = reanalyze_vtrace(&rows, &mut teacher, TraceConfig::default(), |&p| p).unwrap();
        for (entry, target) in result.iter().zip(expected) {
            assert_eq!((entry.target, entry.advantage), (target, target));
        }
    }
}

#[test]
fn evaluator_keeps_mixed_action_lists_separate_in_one_batch() {
    let agent = learner();
    let both = Discrete::new([0_f32], [2, 1]);
    let only = Discrete::new([0_f32], [1]);
    let end = Discrete::new([4_f32], []);
    let queries =
        [(&both, Some(&2)), (&end, None), (&only, Some(&1))].map(|(observation, action)| {
            ActionQuery {
                observation,
                action,
                seed: 0,
            }
        });
    for (mut policy, expected) in [(agent.policy(), 0.5), (agent.greedy(), 1.)] {
        let got = policy.evaluate_policy(&queries).unwrap();
        assert_eq!(got[0].probability, expected);
        assert_eq!(got[1].value, 4.);
        assert_eq!(got[2].probability, 1.);
    }
}
