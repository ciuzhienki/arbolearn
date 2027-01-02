use super::*;
use arbolearn::rl::{
    ActionEvaluator, ActionQuery,
    control::{ActionPrior, ValuePolicy},
};
use arbolearn::root::{PriorUpdate, PriorValue};

fn learner(rule: Rule) -> Dqn<Scores> {
    let d = device();
    let config = DqnConfig {
        gamma: 0.5,
        rule,
        ..DqnConfig::default()
    };
    let mut agent = Dqn::new(Scores::new(&d, [900., 0., 1.]), &d, config).unwrap();
    agent.target = Scores::new(&d, [600., 7., 1.]);
    agent
}

fn weights(obs: &Discrete<Vec<f32>, usize>, a: &usize) -> f64 {
    assert!(!obs.state.is_empty());
    match *a {
        0 => 0.,
        1 => 3.,
        _ => 1.,
    }
}

#[test]
fn use_regularized_leaf_labels_on_live_rows_in_both_dqn_variants() {
    let live = row();
    let mut other = row();
    other.next.observation = Discrete::new(vec![-1.], [1, 0, 2]);
    let mut terminal = row();
    terminal.next = Step::terminal(Discrete::new(vec![], []), 7.);
    let mut cutoff = row();
    cutoff.next.observation.actions.clear();
    cutoff.next.discount = 0.;
    let rows = [&terminal, &live, &cutoff, &other, &terminal];
    for mode in [Rule::Dqn, Rule::Double] {
        let agent = learner(mode);
        for update in [
            PriorUpdate::new(0.),
            PriorUpdate::new(0.25),
            PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft),
            PriorUpdate::new(25.).with_max_kl(0.),
            PriorUpdate::reverse_kl(0.25),
            PriorUpdate::reverse_kl(2.).with_value(PriorValue::Soft),
            PriorUpdate::reverse_kl(25.)
                .with_max_kl(0.03)
                .with_value(PriorValue::Soft),
            PriorUpdate::new(f64::MAX)
                .with_max_kl(0.03)
                .with_value(PriorValue::Soft),
        ] {
            let rule = ActionPrior::new(update, weights);
            let obs = [&live.next.observation, &other.next.observation];
            let labels = match mode {
                Rule::Dqn => ValuePolicy::new(agent.target_policy(rule), rule)
                    .targets(&obs)
                    .unwrap(),
                Rule::Double => agent.double_policy(rule).targets(&obs).unwrap(),
            };
            let got = agent.targets_with_rule(&rows, rule).unwrap();
            let v = |i: usize| 1. + 0.25 * (labels[i].value.unwrap() as f32);
            assert_eq!(got.len(), rows.len());
            assert_eq!([got[0], got[2], got[4]], [7., 1., 7.]);
            for (i, x) in [got[1], got[3]].into_iter().enumerate() {
                let tol = 4. * f32::EPSILON * v(i).abs().max(1.);
                assert!((x - v(i)).abs() <= tol, "{mode:?} {update:?} {got:?}");
            }
            assert_eq!(labels[1].policy[1], (0, 0.));
        }
    }
}

#[test]
fn scalar_and_batched_collection_preserve_the_same_prior_cost_as_replay() {
    type View = Discrete<Vec<f32>, usize>;
    struct Charges<P>(P);
    impl<P: BatchPolicy<View, Action = usize, Info = Behavior, Error = Error>> BatchPolicy<View>
        for Charges<P>
    {
        type Action = usize;
        type Info = arbolearn::root::PolicyCost;
        type Error = Error;

        fn act_batch(
            &mut self,
            batch: &mut [BatchInput<View>],
        ) -> Result<Vec<Decision<usize, Self::Info>>, Error> {
            Ok(self
                .0
                .act_batch_with_costs(batch)?
                .into_rows()
                .map(|(decision, info)| Decision {
                    action: decision.action,
                    info,
                })
                .collect())
        }
    }

    let agent = learner(Rule::Double);
    let a = row().next.observation;
    let b = Discrete::new(vec![1.], [2]);
    for update in [PriorUpdate::new(3_f64.ln()), PriorUpdate::reverse_kl(2.)] {
        let rule = ActionPrior::new(update.with_value(PriorValue::Soft), weights);
        let roots = [(12, &a), (36, &b), (47, &a)];
        let mut policy = agent.policy(rule);
        let mut priced = Charges(agent.policy(rule));
        let batch = arbolearn::rl::reanalyze(&mut priced, roots).unwrap();
        assert_eq!(batch.len(), roots.len());
        for ((seed, observation), chosen) in roots.into_iter().zip(batch) {
            let (single, cost) = policy
                .act_with_cost(observation, &mut Rng::new(seed))
                .unwrap();
            let query = ActionQuery {
                observation,
                action: Some(&single.action),
                seed,
            };
            let (_, expected) = policy
                .evaluate_action_costs(&[query])
                .unwrap()
                .into_rows()
                .next()
                .unwrap();
            assert_eq!(expected.is_zero(), observation.actions.len() == 1);
            assert_eq!(cost, expected);
            assert_eq!(chosen.info, expected);
            assert_eq!(chosen.action, single.action);
        }
    }
}

#[test]
fn independent_cost_and_critic_match_collection_reanalysis_and_update() {
    let mut agent = learner(Rule::Double);
    let data = row();
    let obs = &data.next.observation;
    let update = PriorUpdate::new(3_f64.ln()).with_value(PriorValue::Soft);
    let rule = ActionPrior::new(update, weights);
    let mut policy = agent.policy(rule);
    let decision = policy.act(obs, &mut Rng::new(12)).unwrap();
    assert!((decision.info.probability - 0.5).abs() < 1e-14);
    let query = ActionQuery {
        observation: obs,
        action: Some(&1),
        seed: 0,
    };
    let single = policy.evaluate_actions(&[query]).unwrap()[0];
    let double = agent
        .double_policy(rule)
        .evaluate_actions(&[query])
        .unwrap()[0];
    let soft = 1.5_f64.ln() / 3_f64.ln();
    assert!((single.value - soft).abs() < 1e-14);
    assert!((double.value - (4. - (0.5 - soft))).abs() < 1e-14);
    assert_eq!(double.q, 7.);
    let trace = arbolearn::rl::returns::reanalyze_vtrace(
        std::slice::from_ref(&data),
        &mut policy,
        Default::default(),
        |_| 0.5,
    )
    .unwrap();
    let charge = 0.5 - soft;
    assert!((trace[0].target - (1. - charge + 0.5 * soft)).abs() < 1e-13);
    let expected = 1. + 0.25 * (double.value as f32);
    assert_eq!(agent.targets_with_rule(&[&data], rule).unwrap(), [expected]);
    let before = agent.updates();
    let mut regression = learner(Rule::Double);
    let direct = regression
        .update_returns(&[&data], &[f64::from(expected)])
        .unwrap();
    let via_rule = agent.update_with_rule(&[&data], rule).unwrap();
    assert_eq!(via_rule, direct);
    assert_eq!(agent.updates(), before + 1);
}

#[test]
fn invalid_references_never_commit_an_update_or_read_an_absorbing_observation() {
    let mut agent = learner(Rule::Double);
    let live = row();
    let mut dead = row();
    dead.next = Step::terminal(Discrete::new(vec![], []), -3.);
    for p in [-1., 0., f64::NAN, f64::INFINITY] {
        let invalid = ActionPrior::new(
            PriorUpdate::new(1.),
            move |o: &Discrete<Vec<f32>, usize>, _: &usize| {
                assert!(!o.actions.is_empty());
                p
            },
        );
        assert_eq!(agent.targets_with_rule(&[&dead], invalid).unwrap(), [-3.]);
        assert!(agent.update_with_rule(&[&dead, &live], invalid).is_err());
    }
    for update in [
        PriorUpdate::new(1.).with_value(PriorValue::Transfer),
        PriorUpdate::new(-1.),
    ] {
        assert_eq!(
            agent.update_with_rule(&[&live], update),
            Err(Error::Control(DataError::InvalidRule))
        );
    }
    assert_eq!(agent.updates(), 0);
}

// Include non-contiguous, shuffled legal lists and a zero-weight slot that beats all supported scores. The scalar MCTS root is the oracle.
fn check_projection(width: usize, update: PriorUpdate, tiny: bool) {
    use super::super::_prior::Priors;
    use burn::tensor::TensorData;
    let d = device();
    let mut rng = Rng::new(811);
    let n = 19;
    let mut target = vec![f32::NAN; n * width];
    let mut online = target.clone();
    let mut mask = vec![true; n * width];
    let mut want = Vec::new();
    let mut priors = Priors::new(update, n, width).unwrap();
    for i in 0..n {
        let mut ids = (0..width).collect::<Vec<_>>();
        rng.shuffle(&mut ids);
        ids.truncate(3 + rng.index(width - 2).unwrap());
        let mut selector = Vec::new();
        let mut critic = Vec::new();
        let mut weights = Vec::new();
        let mut full = vec![0.; width];
        for (j, &a) in ids.iter().enumerate() {
            let slot = i * width + a;
            online[slot] = match (i, j) {
                (_, 0) => f32::MAX,
                (1, 1) => f32::MAX,
                (1, _) => -f32::MAX,
                (2, _) => f32::from_bits(1_f32.to_bits() + j as u32),
                (3, 1) => 45.,
                (3, _) => 0.,
                _ => (rng.open01() * 8. - 4.) as f32,
            };
            target[slot] = (rng.open01() * 10. - 5.) as f32;
            mask[slot] = false;
            selector.push(f64::from(online[slot]));
            critic.push(f64::from(target[slot]));
            full[a] = match j {
                0 => 0.,
                1 if tiny => 1e-95,
                1 => 1e-10,
                _ => rng.open01(),
            };
            weights.push(full[a]);
        }
        let obs = Discrete::new(full, ids);
        let rule = ActionPrior::new(update, |o: &Discrete<Vec<f64>, usize>, a: &usize| {
            o.state[*a]
        });
        priors.push(&obs, &rule).unwrap();
        let mut pi = vec![0.; weights.len()];
        want.push(
            update
                .write_targets_with(&selector, &critic, &weights, &mut pi)
                .unwrap() as f32,
        );
    }
    let got = read(
        priors
            .upload(&d)
            .unwrap()
            .expected(
                Tensor::from_data(TensorData::new(mask, [n, width]), &d),
                matrix(target, width, &d),
                || {
                    assert!(update.inverse_temperature > 0. && update.max_kl != Some(0.));
                    Ok(Some(matrix(online, width, &d)))
                },
            )
            .unwrap(),
    )
    .unwrap();
    assert_eq!(got.len(), n);
    for (i, (g, w)) in got.into_iter().zip(want).enumerate() {
        assert!(
            (g - w).abs() <= 1.2e-5 * w.abs().max(1.),
            "{width} {i} {update:?} {g} vs {w}"
        );
    }
}

#[test]
fn arbitrary_widths_costs_and_limits_match_independent_scalar_critics() {
    for width in [3, 17, 65] {
        let soft = |beta| PriorUpdate::new(beta).with_value(PriorValue::Soft);
        for update in [
            soft(0.),
            soft(0.125),
            soft(1.),
            soft(4096.),
            PriorUpdate::new(2.),
            soft(1e-12),
            soft(8.).with_max_kl(0.01),
            soft(f64::MAX).with_max_kl(0.),
        ] {
            check_projection(width, update, false);
        }
        check_projection(width, soft(163.), true);
    }
}

#[test]
fn nonfinite_legal_outputs_with_zero_prior_still_fail() {
    let update = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    for update in [update, update.with_max_kl(0.02)] {
        for bad_selector in [true, false] {
            let mut agent = learner(Rule::Double);
            let d = device();
            let broken = Scores::new(&d, [f32::NAN, 0., 1.]);
            if bad_selector {
                agent.online = broken;
            } else {
                agent.target = broken;
            }
            let rule = ActionPrior::new(update, weights);
            let mut live = row();
            assert!(agent.targets_with_rule(&[&live], rule).is_ok());
            live.next.observation.actions.push(0);
            assert!(agent.targets_with_rule(&[&live], rule).is_err());
            assert!(agent.update_with_rule(&[&live], rule).is_err());
            assert_eq!(agent.updates(), 0);
        }
    }
}

#[test]
fn retained_prior_reads_only_live_rows_once_and_never_retains_the_borrow() -> Result<(), Error> {
    let mut kept = learner(Rule::Double);
    let mut fresh = learner(Rule::Double);
    let update = PriorUpdate::reverse_kl(0.5);
    let mut terminal = row();
    terminal.next = Step::terminal(Discrete::new(Vec::new(), []), -1.);
    let calls = std::cell::Cell::new(0);
    let prepared = {
        let live = row();
        let rule = ActionPrior::new(update, |s: &Discrete<Vec<f32>, usize>, a: &usize| {
            calls.set(calls.get() + 1);
            weights(s, a)
        });
        kept.prepare_with_rule(&[&terminal, &live, &live], rule)?
    };
    assert_eq!(calls.get(), 4);
    for _ in 0..3 {
        let live = row();
        let step = fresh.update_with_rule(
            &[&terminal, &live, &live],
            ActionPrior::new(update, weights),
        )?;
        assert_eq!(kept.update_prepared(&prepared)?, step);
    }
    assert_eq!(calls.get(), 4);
    Ok(())
}

#[test]
fn retained_prior_tracks_scalar_bootstraps_across_one_step_sync_overrides() -> Result<(), Error> {
    use arbolearn::rl::returns::bootstrap_returns;
    use std::num::NonZeroUsize;

    let cut = row();
    let mut live = row();
    live.action = 1;
    live.next = Step::new(Discrete::new(vec![-1.], [1, 0, 2]), -0.5);
    let mut terminal = row();
    terminal.next = Step::terminal(Discrete::new(vec![f32::NAN], []), -2.);
    terminal.next.discount = 1.;
    let mut zero = row();
    zero.next.discount = 0.;
    zero.next.observation = Discrete::new(vec![], []);
    let rows = [&terminal, &live, &zero, &cut, &live];
    let importance = [1., 0., 0.25, 2., 0.5];

    for mode in [Rule::Dqn, Rule::Double] {
        // Exercise both the tensor tilt and the scalar projection.
        for update in [PriorUpdate::new(0.5), PriorUpdate::reverse_kl(0.5)] {
            let rule = ActionPrior::new(update.with_value(PriorValue::Soft), weights);
            let mut replay = learner(mode);
            replay.config.sync_every = 2;
            let config = replay.config();
            let retained = replay.prepare_with_rule(&rows, rule)?;
            let mut regression = learner(mode);
            for (rate, override_sync, synced) in [
                (0.01, Some(true), true),
                (0.02, Some(false), false),
                (0.005, None, false),
                (0.025, None, true),
            ] {
                if replay.updates() == 2 {
                    // A failed forced copy must leave both heads and Adam at step two, where the online and target weights differ.
                    let frozen = read(replay.target().weights.val())?;
                    assert_ne!(frozen, read(replay.model().weights.val())?);
                    let mut huge = row();
                    huge.observation.state = vec![1e20];
                    assert_eq!(
                        replay
                            .at_rate(rate)
                            .with_target_sync(true)
                            .returns(&[&huge], &[0.]),
                        Err(Error::NonFiniteLoss)
                    );
                    assert_eq!(replay.updates(), 2);
                    assert_eq!(read(replay.target().weights.val())?, frozen);
                }
                let steps = rows.iter().map(|r| &r.next);
                let limit = NonZeroUsize::new(2);
                let scalar = match mode {
                    Rule::Dqn => bootstrap_returns(
                        steps,
                        &mut regression.target_policy(rule),
                        config.gamma,
                        7,
                        limit,
                    )
                    .unwrap(),
                    Rule::Double => bootstrap_returns(
                        steps,
                        &mut regression.double_policy(rule),
                        config.gamma,
                        7,
                        limit,
                    )
                    .unwrap(),
                };
                // Compare with the independent f64 sweep first. Identical rounded labels then allow exact loss and weight checks.
                let labels: Vec<_> = replay
                    .targets_with_rule(&rows, rule)?
                    .into_iter()
                    .map(f64::from)
                    .collect();
                assert_eq!(scalar.len(), labels.len());
                for (&actual, expected) in labels.iter().zip(scalar) {
                    assert!(
                        (actual - expected).abs() < 2e-6,
                        "{mode:?} {update:?} {actual} vs {expected}"
                    );
                }
                regression.config.sync_every = if synced { 1 } else { u64::MAX };
                regression.config.learning_rate = rate;
                let expected = regression.update_weighted_returns(&rows, &labels, &importance)?;
                let mut step = replay.at_rate(rate);
                if let Some(copy) = override_sync {
                    step = step.with_target_sync(copy);
                }
                let actual = step.weighted_prepared(&retained, &importance)?;
                assert_eq!(actual, expected);
                assert_eq!(replay.config(), config);
                for (a, b) in [
                    (replay.model(), regression.model()),
                    (replay.target(), regression.target()),
                ] {
                    assert_eq!(read(a.weights.val())?, read(b.weights.val())?);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn equal_payoffs_keep_their_exact_expectation_before_the_kl_charge() -> Result<(), Error> {
    let mut agent = learner(Rule::Double);
    agent.online = Scores::new(&device(), [1.; 3]);
    agent.target = Scores::new(&device(), [100., 7., 7.]);
    let mut live = row();
    live.next.observation.actions.push(0);
    live.next.reward = -1.75;
    // Slot zero is legal but has no mass. The other slots split the mass 1 to 2.
    let prior = |_: &Discrete<Vec<f32>, usize>, a: &usize| *a as f64;
    let soft = PriorUpdate::new(1.).with_value(PriorValue::Soft);
    for update in [PriorUpdate::new(0.), PriorUpdate::new(1.), soft] {
        let rule = ActionPrior::new(update, prior);
        assert_eq!(agent.targets_with_rule(&[&live], rule)?, [0.]);
    }
    // Only the expected payoff belongs to the support interval.
    agent.online = Scores::new(&device(), [1., 0., 1.]);
    let rule = ActionPrior::new(soft, prior);
    let labels = agent.targets_with_rule(&[&live], rule)?;
    assert!(matches!(labels.as_slice(), [value] if *value < 0.));
    Ok(())
}
