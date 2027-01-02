use super::*;
use crate::rl::{
    ActionQuery, BatchInput, BatchPolicy, Policy, PolicyEvaluator, Step,
    control::{ActionProbability, Collector, EpsilonGreedy, QTable, ValuePolicy},
    planning::{
        Candidates, Deterministic, Enumerated, Leaf, OneStep, Planner, Play, SampledPlanner, Scored,
    },
};
use crate::root::{Branch, Rule};
use crate::search::Noise;
use std::num::{NonZeroU16, NonZeroU32};

mod priced;

type Obs = Discrete<i32, usize>;

fn step(s: &i32, a: usize) -> Result<Step<Obs>, ()> {
    Ok(Step::new(Obs::new(*s + a as i32, [2, 0, 1]), a as f64 - 1.))
}

fn scores() -> QTable<i32, usize> {
    let mut table = QTable::default();
    for s in 0..3 {
        for a in 0..3 {
            table.set(s, a, (s - 1) as f64 * (a as f64 - 0.5)).unwrap();
        }
    }
    table
}

#[test]
fn the_same_root_rule_guides_live_and_enumerated_models() {
    let mut table = scores();
    table.set(1, 2, 5.).unwrap();
    let obs = Obs::new(0, [1, 0]);
    for rule in [
        Rule::GREEDY,
        Rule::Visits,
        Rule::EpsilonGreedy(0.125),
        Rule::Elite(2),
        Rule::Boltzmann(0.6),
    ] {
        let policy = ValuePolicy::new(&table, rule);
        let dynamics = Deterministic::new(0.5, step, |_| -90.).unwrap();
        let mut reranked = Scored::new(dynamics, policy, ScoreUse::Both);
        let mut enumerated = Enumerated::new(step, LeafProposal::new(policy));
        enumerated.gamma = 0.5;
        let a = OneStep::new(&mut reranked).values(&[&obs]).unwrap();
        let b = OneStep::new(&mut enumerated).values(&[&obs]).unwrap();
        assert_eq!(a, b);
        for (action, q) in a[0].values.iter().copied() {
            let next = step(&0, action).unwrap();
            let v = table.expected_value(&next.observation, rule).unwrap();
            assert_eq!(q, next.backup(0.5).apply(v));
        }
    }
}

#[test]
fn sample_slots_from_a_table_and_recover_their_one_step_labels() {
    let q = scores();
    let state = Obs::new(0, [1, 2, 0]);
    let proposal = LeafProposal::new(ValuePolicy::new(&q, Rule::EpsilonGreedy(0.75)));
    let mut fixed = Candidates::new(
        NonZeroU16::new(8).unwrap(),
        |s: &Obs, a: &usize| step(&s.state, *a),
        proposal.clone(),
    );
    fixed.gamma = 0.5;
    let mut live = Planner::new(fixed, 8);
    live.spec.noise = Noise::Zero;
    live.play = Play::Improved;
    let mut sweep = SampledPlanner::sweep(
        |s: &Obs, a: &usize, _: &mut Rng| step(&s.state, *a),
        proposal,
        8,
    );
    sweep.gamma = 0.5;
    for seed in 0..16 {
        for rule in [
            Rule::Visits,
            Rule::GREEDY,
            Rule::Boltzmann(0.5),
            Rule::Elite(5),
        ] {
            let mut rng = Rng::new(seed);
            let mut other = rng.clone();
            sweep.target = rule.into();
            let result = sweep.act(&state, &mut rng).unwrap();
            let expected = live
                .proposed()
                .with_horizon(NonZeroU32::MIN)
                .with_rule(rule)
                .act(&state, &mut other)
                .unwrap();
            assert_eq!(result.info, expected.info);
            assert_eq!(result.info.policy.len(), 8);
            assert_eq!(
                result.info,
                rule.targets(
                    0,
                    result.info.policy.iter().map(|&(a, _)| {
                        let next = step(&0, a).unwrap();
                        let v = q
                            .expected_value(&next.observation, Rule::EpsilonGreedy(0.75))
                            .unwrap();
                        Branch::new(a, next.backup(0.5).apply(v))
                    })
                )
                .unwrap()
            );
        }
    }
}

#[test]
fn extreme_priors_preserve_relative_mass_and_invalid_masks_skip_inference() {
    let score = |batch: &mut [Leaf<'_, i32, usize>]| {
        assert_eq!(batch.len(), 2);
        for (leaf, scale) in batch.iter_mut().zip([1e-250, f64::MAX]) {
            leaf.priors.copy_from_slice(&[0.5 * scale, scale]);
            leaf.value = Some(3.);
        }
        Ok::<_, ()>(())
    };
    let mut p = LeafProposal::new(score);
    let root = Obs::new(0, [2, 0]);
    let mut out = vec![];
    p.predict(&[], &mut out).unwrap();
    assert_eq!(
        p.predict(&[&root, &Obs::new(0, [1, 1])], &mut out),
        Err(ScoreError::Invalid { row: 1 })
    );
    assert!(out.is_empty());
    p.predict(&[&root, &root], &mut out).unwrap();
    for leaf in out {
        assert_eq!(
            leaf,
            Prediction {
                policy: vec![0.5, 1.],
                value: 3.
            }
        );
    }
    let mut rng = Rng::new(77);
    let before = rng.clone();
    assert_eq!(
        p.draw(&root, &vec![1.], 0, &mut rng),
        Err(ScoreError::Misaligned { row: 0 })
    );
    assert_eq!(
        p.draw(&root, &vec![0., 0.], 0, &mut rng),
        Err(ScoreError::Invalid { row: 0 })
    );
    assert!(rng == before);
}

#[test]
fn play_the_prior_without_changing_the_teacher_or_proposal_draws() {
    let score = |batch: &mut [Leaf<'_, i32, usize>]| {
        for leaf in batch {
            leaf.priors.copy_from_slice(&[f64::MAX, f64::MAX, 0.]);
            leaf.value = Some(7.);
        }
        Ok::<_, ()>(())
    };
    let root = Obs::new(0, [2, 0, 1]);
    let mut mode = LeafProposal::new(score).with_selection(Selection::Mode);
    let mut rng = Rng::new(21);
    let before = rng.clone();
    let chosen = mode.act(&root, &mut rng).unwrap();
    assert!(rng == before);
    assert_eq!(chosen.action, 2);
    assert_eq!(chosen.info.policy, [(2, 0.5), (0, 0.5), (1, 0.)]);
    assert_eq!(chosen.info.value, Some(7.));
    assert_eq!(mode.action_probability(&root, &chosen, &0), Some(0.));
    let query = |action| ActionQuery {
        observation: &root,
        action,
        seed: 3,
    };
    let estimates = mode
        .evaluate_policy(&[query(Some(&0)), query(Some(&1)), query(None)])
        .unwrap();
    assert_eq!(
        estimates.iter().map(|x| x.probability).collect::<Vec<_>>(),
        [0.5, 0., 0.]
    );
    assert!(estimates.iter().all(|x| x.value == 7.));
    assert_eq!(
        mode.evaluate_policy(&[query(None), query(Some(&7))]),
        Err(ScoreError::Misaligned { row: 1 })
    );
    let mut sampled = mode.clone().with_selection(Selection::Sample);
    let mut actor =
        Collector::new(mode.clone()).with_exploration(EpsilonGreedy::new(0.75).unwrap());
    let mut draws = [false; 3];
    let mut replacements = [false; 3];
    for seed in 0..64 {
        let mut stream = Rng::new(seed);
        let mut proposal_rng = stream.clone();
        let mut proposals = Vec::new();
        mode.predict(&[&root], &mut proposals).unwrap();
        let proposal = mode
            .draw(&root, &proposals[0].policy, 0, &mut proposal_rng)
            .unwrap();
        let play = sampled.act(&root, &mut stream).unwrap();
        assert_eq!(play.action, proposal);
        assert!(stream == proposal_rng);
        draws[play.action] = true;
        assert_eq!(
            sampled.action_probability(&root, &play, &play.action),
            Some(0.5)
        );
        let actual = actor.act(&root, &mut stream).unwrap();
        assert_eq!(actual.info.targets, chosen.info);
        assert_eq!(
            actual.info.probability,
            if actual.action == 2 { 0.5 } else { 0.25 }
        );
        replacements[actual.action] = true;
    }
    assert_eq!(draws, [true, false, true]);
    assert_eq!(replacements, [true, true, true]);
}

#[test]
fn sampled_play_checks_all_leaf_widths_before_any_draw() {
    use crate::rl::control::ValueError;

    let table = scores();
    // The first row has a real tie and a representable exploration share.
    // On the second row the same positive epsilon rounds to zero per action.
    let narrow = Obs::new(1, [0, 1]);
    let wide = Obs::new(2, [0, 1, 2, 3]);
    let mut direct = ValuePolicy::new(&table, Rule::EpsilonGreedy(f64::from_bits(2)));
    let mut leaf = LeafProposal::new(direct);
    let mut rng = Rng::new(7);
    let invalid = ValueError::Target(crate::root::Error::InvalidRule);
    assert_eq!(direct.act(&wide, &mut rng), Err(invalid));
    assert_eq!(
        leaf.act(&wide, &mut rng),
        Err(ScoreError::Evaluation(invalid))
    );
    assert_eq!(rng, Rng::new(7));

    let mut inputs = BatchInput::for_reanalysis([(7, &narrow), (9, &wide)]);
    assert_eq!(
        leaf.act_batch(&mut inputs),
        Err(ScoreError::Evaluation(invalid))
    );
    assert_eq!(*inputs[0].parts().1, Rng::new(7));
    assert_eq!(*inputs[1].parts().1, Rng::new(9));
    assert_eq!(
        leaf.act(&narrow, &mut rng),
        direct
            .act(&narrow, &mut Rng::new(7))
            .map_err(ScoreError::Evaluation)
    );
}

#[test]
fn proposal_draws_check_the_selector_even_when_the_actor_plays_the_mode() {
    use crate::rl::control::{DoubleError, ValueError};

    let table = scores();
    let selector = ValuePolicy::new(&table, Rule::EpsilonGreedy(f64::from_bits(1)));
    let mut leaf = LeafProposal::new(selector.with_critic(&table)).with_selection(Selection::Mode);
    let obs = Obs::new(2, [0, 1]);
    let mut rng = Rng::new(13);
    let decision = leaf.act(&obs, &mut rng).unwrap();
    assert_eq!(decision.action, 1);
    assert_eq!(leaf.targets(&[&obs]).unwrap(), [decision.info]);
    let query = ActionQuery {
        observation: &obs,
        action: Some(&0),
        seed: 13,
    };
    assert_eq!(leaf.evaluate_policy(&[query]).unwrap()[0].probability, 0.);

    let invalid = ScoreError::Evaluation(DoubleError::Selector(ValueError::Target(
        crate::root::Error::InvalidRule,
    )));
    let mut out = Vec::new();
    assert_eq!(leaf.predict_root(&[&obs], &mut out), Err(invalid));
    assert!(out.is_empty());
    leaf.predict(&[&obs], &mut out).unwrap();
    assert_eq!(leaf.draw(&obs, &out[0].policy, 0, &mut rng), Err(invalid));
    assert_eq!(rng, Rng::new(13));
}

#[test]
fn zero_visit_batch_checks_all_predictions_before_drawing() {
    let a = Obs::new(0, [2, 0, 1]);
    let b = Obs::new(1, [1, 2]);
    let c = Obs::new(2, [0, 1, 2]);
    let mut seen = Vec::new();
    let mut prior = LeafProposal::new(|batch: &mut [Leaf<'_, i32, usize>]| {
        seen.push(batch.len());
        for leaf in batch {
            leaf.priors.fill(1.);
            leaf.value = Some(f64::from(leaf.observation.state));
            if leaf.observation.state == 2 {
                leaf.priors.fill(0.);
            }
        }
        Ok::<_, ()>(())
    });
    assert!(prior.act_batch(&mut []).unwrap().is_empty());
    assert_eq!(
        prior.targets(&[&a, &Obs::new(1, [0, 0])]),
        Err(ScoreError::Invalid { row: 1 })
    );
    let mut invalid = BatchInput::for_reanalysis([(2, &a), (4, &c)]);
    assert_eq!(
        prior.act_batch(&mut invalid),
        Err(ScoreError::Invalid { row: 1 })
    );
    assert!(*invalid[0].parts().1 == Rng::new(2));
    let mut inputs = BatchInput::for_reanalysis([(2, &a), (4, &b)]);
    let rows = prior.act_batch(&mut inputs).unwrap();
    assert_eq!(
        rows,
        [
            prior.act(&a, &mut Rng::new(2)).unwrap(),
            prior.act(&b, &mut Rng::new(4)).unwrap()
        ]
    );
    assert_eq!(seen, [2, 2, 1, 1]);
}
