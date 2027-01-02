//! Compare a root fit with the direct population update and with explicit teaching targets.

use super::*;
use crate::sampled::{Move, Outcome};

const RULES: [Rule; 6] = [
    Rule::Visits,
    Rule::Argmax,
    Rule::GREEDY,
    Rule::EpsilonGreedy(0.3),
    Rule::Boltzmann(0.5),
    Rule::Elite(2),
];

fn all_rules() -> impl Iterator<Item = root::BranchRule> {
    use crate::root::{PriorUpdate, PriorValue};
    RULES.into_iter().map(root::BranchRule::from).chain([
        PriorUpdate::new(0.).into(),
        PriorUpdate::new(1.).with_max_kl(0.02).into(),
        PriorUpdate::reverse_kl(1.).into(),
        PriorUpdate::reverse_kl(10.)
            .with_max_kl(0.02)
            .with_value(PriorValue::Soft)
            .into(),
    ])
}

fn root<A>(slots: impl IntoIterator<Item = (A, f64, u32)>) -> Outcome<A> {
    let mut policy: Vec<_> = slots
        .into_iter()
        .map(|(action, mean, visits)| Move {
            action,
            visits,
            mean,
            probability: 0.,
        })
        .collect();
    let total: u32 = policy.iter().map(|m| m.visits).sum();
    for slot in &mut policy {
        slot.probability = f64::from(slot.visits) / f64::from(total.max(1));
    }
    Outcome {
        edges: policy.len(),
        policy,
        information_sets: 1,
    }
}

fn model() -> CrossEntropy {
    CrossEntropy::new([0.5, -1.], 1.5, CONFIG, 23).unwrap()
}

fn assert_close(a: &[f64], b: &[f64]) {
    assert_eq!(a.len(), b.len());
    assert!(
        a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-11),
        "{a:?} vs {b:?}"
    );
}

#[test]
fn a_root_with_one_visit_per_slot_matches_the_direct_update() {
    let base = model();
    for levels in [1, 2, 5, CONFIG.population] {
        let scores: Vec<_> = (0..CONFIG.population)
            .map(|i| (i * 7 % levels) as f64)
            .collect();
        for rule in all_rules().chain([Rule::Elite(CONFIG.population).into()]) {
            let mut direct = base.clone();
            let mut outcome = None;
            direct
                .step_batch_with_rule(rule, |xs, _| {
                    outcome = Some(root(
                        xs.iter().zip(&scores).map(|(x, &q)| (x.clone(), q, 1)),
                    ));
                    Ok::<_, ()>(scores.clone())
                })
                .unwrap();
            let mut fitted = base.clone();
            assert_eq!(
                fitted.fit_outcome(&outcome.unwrap(), rule),
                Ok(levels > 1),
                "{rule:?}"
            );
            assert_close(fitted.center(), direct.center());
            assert_close(fitted.deviation(), direct.deviation());
            assert_eq!(fitted.state().stream, base.state().stream);
        }
    }
}

#[test]
fn repeated_slots_keep_their_own_returns_and_visit_counts() {
    let outcome = root([
        ([1., 0.], 2., 1),
        ([1., 0.], 4., 1),
        ([5., 0.], 0., 2),
        ([-3., 2.], 2., 4),
    ]);
    for rule in all_rules() {
        let (mut fitted, mut taught) = (model(), model());
        assert_eq!(fitted.fit_outcome(&outcome, rule), Ok(true));
        taught
            .distill(&outcome.targets_with(rule).unwrap())
            .unwrap();
        assert_eq!(fitted, taught, "{rule:?}");
    }
    for (rule, center) in [
        (Rule::Visits, [0., 1.]),
        (Rule::GREEDY, [1., 0.]),
        // The second slot takes half of the mass. The tied first and last slots share the rest.
        (Rule::Elite(2), [0., 0.5]),
    ] {
        let mut fitted = model();
        assert_eq!(fitted.fit_outcome(&outcome, rule), Ok(true));
        assert_close(fitted.center(), &center);
    }
}

#[test]
fn equal_returns_skip_the_fit_while_distillation_still_applies_it() {
    let base = model();
    for outcome in [
        root([([1., 0.], 3., 1), ([1., 0.], 3., 6), ([5., 2.], 3., 2)]),
        root([([4., 4.], -1., 9), ([2., 0.], -1., 1)]),
        root([([1., 1.], 0., 1), ([3., 1.], -0., 1)]),
    ] {
        for rule in all_rules() {
            let mut fitted = base.clone();
            assert_eq!(fitted.fit_outcome(&outcome, rule), Ok(false));
            assert_eq!(fitted, base);
            fitted
                .distill(&outcome.targets_with(rule).unwrap())
                .unwrap();
            assert_ne!(fitted, base);
        }
    }
    let mut fitted = base.clone();
    let single = root([([4., 4.], 7., 12)]);
    assert_eq!(fitted.fit_outcome(&single, Rule::Visits), Ok(false));
    assert_eq!(fitted, base);
}

#[test]
fn invalid_roots_are_rejected_atomically_even_when_returns_tie() {
    let base = model();
    let check = |outcome: &Outcome<Vec<f64>>, rule, error| {
        let mut fitted = base.clone();
        assert_eq!(fitted.fit_outcome(outcome, rule), Err(error));
        assert_eq!(fitted, base);
    };
    for last in [1., 2.] {
        let with = |x: Vec<f64>, visits| root([(vec![1., 2.], 1., 3), (x, last, visits)]);
        for rule in RULES {
            check(&with(vec![0.], 1), rule, Error::Width);
            check(&with(vec![0., f64::NAN], 1), rule, Error::NonFinite);
            check(&with(vec![f64::INFINITY, 0.], 1), rule, Error::NonFinite);
            check(&with(vec![0., 0.], 0), rule, Error::InvalidPolicy);
        }
        for rule in [
            Rule::Elite(0),
            Rule::Elite(3),
            Rule::Boltzmann(0.),
            Rule::Boltzmann(f64::INFINITY),
            Rule::EpsilonGreedy(1.5),
            Rule::EpsilonGreedy(f64::NAN),
        ] {
            check(&with(vec![0., 0.], 1), rule, Error::InvalidPolicy);
        }
    }
    for rule in RULES {
        check(&root([]), rule, Error::InvalidPolicy);
        for q in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let outcome = root([(vec![1., 2.], q, 1), (vec![0., 0.], q, 1)]);
            check(&outcome, rule, Error::NonFinite);
        }
    }
}

#[test]
fn unsupported_charges_or_invalid_kl_never_advance_a_population() {
    use crate::root::{PriorUpdate, PriorValue};
    let mut search = model();
    let saved = search.clone();
    for invalid in [
        PriorUpdate::reverse_kl(1.).with_value(PriorValue::Transfer),
        PriorUpdate::new(1.).with_max_kl(-1.),
        PriorUpdate::reverse_kl(f64::NAN),
    ] {
        assert_eq!(
            search.step_with_rule::<()>(invalid, |_, _| panic!("invalid rule reached evaluator")),
            Err(Error::InvalidPolicy)
        );
        assert_eq!(search, saved);
    }
}

#[test]
fn equally_good_survivors_remain_informative_after_an_elimination() {
    use crate::sampled::{Tree, TreeConfig, Widening};
    use crate::utility::Backup;
    let config = TreeConfig {
        actions: Widening::Fixed(std::num::NonZeroU32::new(4).unwrap()),
        outcomes: Widening::Always,
        simulations: 8,
        ..TreeConfig::default()
    };
    for all_equal in [true, false] {
        let mut tree = Tree::new_halving((), config, 193, 2).unwrap();
        while let Some(r) = tree
            .try_request::<crate::sampled::Error>(|_, i, _| Ok([i as f64, 1.]))
            .unwrap()
        {
            let reward = f64::from(all_equal || r.action[0] >= 2.);
            tree.resolve(
                Backup {
                    reward,
                    discount: 0.,
                },
                0.,
                None,
            )
            .unwrap();
        }
        let result = tree.finalists().unwrap();
        assert_eq!(result.slots().len(), 2);
        let mut fitted = model();
        assert_eq!(
            fitted.fit_finalists(&result, Rule::Elite(3)),
            Err(Error::InvalidPolicy)
        );
        assert_eq!(fitted, model());
        assert_eq!(
            fitted.fit_finalists(&result, Rule::Elite(2)),
            Ok(!all_equal)
        );
        if all_equal {
            assert_eq!(fitted, model());
        } else {
            assert_eq!(result.slots(), [2, 3]);
            assert_close(fitted.center(), &[2.5, 1.]);
        }
    }
}
