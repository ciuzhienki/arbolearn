use super::*;
use crate::root::{ChanceBackup, Rule};
type Pair = GeneralSum<2>;

fn decision(handle: u32, value: Pair) -> Prediction<u32, u8, Pair> {
    Prediction::Decision {
        handle,
        player: 0,
        value,
        actions: vec![0],
        priors: vec![1.],
    }
}

struct Partial {
    afterstate: Pair,
    initial: Pair,
    later: Pair,
    second_actor: bool,
}

impl Default for Partial {
    fn default() -> Self {
        // Initial branches [3,1] and [-1,3] with probabilities 7/8 and 1/8.
        Self {
            afterstate: GeneralSum([2.5, 1.25]),
            initial: GeneralSum([4., -2.]),
            later: GeneralSum([8., 2.]),
            second_actor: false,
        }
    }
}

impl Evaluator<u32, u8, Pair> for Partial {
    fn evaluate(&mut self, batch: &[&Input<u32, u8>], out: &mut Vec<Transition<u32, u8, Pair>>) {
        for input in batch {
            let (child, reward, discount) = match (input.parent, input.action) {
                (0, 0) => (
                    Prediction::Chance {
                        handle: 1,
                        value: self.afterstate,
                        outcomes: vec![(1, 1.), (2, 0.), (0, 7.)],
                    },
                    GeneralSum([2., -1.]),
                    0.5,
                ),
                (1, 0) if self.second_actor => (
                    Prediction::Decision {
                        handle: 2,
                        player: 1,
                        value: self.initial,
                        actions: vec![0, 1],
                        priors: vec![1., 1.],
                    },
                    GeneralSum([1., 2.]),
                    0.5,
                ),
                (1, 0) => (decision(2, self.initial), GeneralSum([1., 2.]), 0.5),
                (1, 1) => (
                    Prediction::Terminal(GeneralSum([-4., 6.])),
                    GeneralSum([1., 0.]),
                    0.5,
                ),
                (2, 0 | 1) => (Prediction::Terminal(self.later), Pair::zero(), 1.),
                _ => panic!("unexpected edge"),
            };
            out.push(Transition {
                child,
                reward,
                discount,
            });
        }
    }
}

fn tree(budget: u32, mut model: Partial) -> ModelSearch<u32, u8, Pair> {
    let mut tree = ModelSearch::new(
        &decision(0, Pair::zero()),
        Config {
            search_single_action: true,
            ..Config::default()
        },
    )
    .unwrap();
    tree.begin(deterministic(budget)).unwrap();
    single(&mut tree, &mut model, 1, || false).unwrap();
    tree
}

#[test]
fn predictions_replace_only_the_visited_outcomes_at_their_original_mass() {
    for (budget, ordinary, completed) in [
        (1, [3.25, -0.375], [3.25, -0.375]),
        (2, [3.5, -0.5], [3.25, -0.375]),
        (3, [4.5, 0.5], [4.125, 0.5]),
        (32, [4.125, 0.5], [4.125, 0.5]),
    ] {
        let search = tree(budget, Partial::default());
        let out = search.outcome();
        let before = out.training_targets();
        let old = out.revalue(Rule::Visits).unwrap();
        assert_eq!(out.revalue(crate::root::PriorUpdate::new(0.)).unwrap(), old);
        let predicted = out
            .revalue(Rule::Visits.with_chance(ChanceBackup::Predicted))
            .unwrap();
        assert_eq!(
            old,
            out.revalue(Rule::Visits.with_chance(ChanceBackup::Observed))
                .unwrap()
        );
        let both = out
            .revalue_many([
                Rule::Visits.into(),
                Rule::Visits.with_chance(ChanceBackup::Predicted),
            ])
            .unwrap();
        assert_eq!(both.len(), old.len());
        assert_eq!(both[0].values, [old[0].value, predicted[0].value]);
        assert_eq!(old[0].value, GeneralSum(ordinary), "budget {budget}");
        assert_eq!(predicted[0].value, GeneralSum(completed), "budget {budget}");
        assert_eq!(predicted[0].visits, old[0].visits);
        assert_eq!(out.training_targets(), before);
    }
}

#[test]
fn a_wrong_prediction_drops_out_when_every_positive_outcome_is_visited() {
    for budget in [2, 32] {
        let search = tree(
            budget,
            Partial {
                afterstate: GeneralSum([-4., -4.]),
                ..Partial::default()
            },
        );
        let out = search.outcome();
        let predicted = out
            .revalue(Rule::GREEDY.with_chance(ChanceBackup::Predicted))
            .unwrap();
        let old = out.revalue(Rule::GREEDY).unwrap();
        if budget == 2 {
            assert_eq!(predicted[0].value, GeneralSum([0., -3.]));
            assert_ne!(old, predicted);
        } else {
            assert_eq!(old, predicted);
        }
    }
}

#[test]
fn keeping_an_estimate_is_one_decision_for_all_players() {
    use crate::root::TreeRule;
    let rule = TreeRule {
        decision: Rule::GREEDY.into(),
        keep_prediction: true,
        ..Default::default()
    };
    for budget in [3, 32] {
        let search = tree(
            budget,
            Partial {
                second_actor: true,
                initial: GeneralSum([0., 10.]),
                later: GeneralSum([8., -2.]),
                ..Partial::default()
            },
        );
        let out = search.outcome();
        let kept = out.revalue(rule).unwrap();
        assert_eq!(out.revalue(rule.with_prior_coverage()).unwrap(), kept);
        let ordinary = out.revalue(Rule::GREEDY).unwrap();
        if budget == 3 {
            // Player one prefers the prediction. Player zero must accept the same vector.
            assert_eq!(ordinary[0].value, GeneralSum([4.5, -0.5]));
            assert_eq!(kept[0].value, GeneralSum([2.5, 2.5]));
        } else {
            assert_eq!(kept, ordinary);
        }
    }
}

#[test]
fn tree_trace_interpolates_only_at_decisions_even_through_chance() {
    use crate::root::TreePolicy;
    let base = TreePolicy::new(
        Rule::Visits.with_chance(ChanceBackup::Predicted),
        Rule::Visits,
    );
    for budget in [3, 32] {
        let tree = tree(budget, Partial::default());
        let out = tree.outcome();
        let raw = out.training_targets();
        // The only interior decision improves both coordinates by 4.
        // Back up half twice, and multiply by its chance mass 7/8 once.
        for w in [0., 0.25, 1., 0.5, 0.] {
            let policy = base.with_trace_decay(w);
            let v = GeneralSum([3.25 + 0.875 * w, -0.375 + 0.875 * w]);
            assert_eq!(out.revalue(policy.interior).unwrap()[0].value, v);
            assert_eq!(out.tree_targets(policy).unwrap().value, Some(v));
            let est = out.tree_estimate(policy, Some(0)).unwrap();
            assert_eq!((est.probability, est.value, est.q), (1., v, v));
            assert_eq!(out.training_targets(), raw);
        }
    }
    let short = tree(1, Partial::default());
    for weight in [-0.1, 1.01, f64::NAN, f64::INFINITY] {
        assert_eq!(
            short.outcome().tree_targets(base.with_trace_decay(weight)),
            Err(crate::root::Error::InvalidRule)
        );
    }
}

#[test]
fn prior_weights_retain_nonuniform_slot_order_after_exclusion() {
    type Triple = GeneralSum<3>;
    struct Payoffs;
    impl Evaluator<u32, u8, Triple> for Payoffs {
        fn evaluate(
            &mut self,
            inputs: &[&Input<u32, u8>],
            out: &mut Vec<Transition<u32, u8, Triple>>,
        ) {
            for i in inputs {
                let value = match i.action {
                    5 => [4., 5., 2.],
                    3 => [0., 1., 0.],
                    _ => panic!("excluded move"),
                };
                out.push(Transition {
                    child: Prediction::Terminal(GeneralSum(value)),
                    reward: Triple::zero(),
                    discount: 1.,
                });
            }
        }
    }
    let root = Prediction::Decision {
        handle: 7u32,
        player: 2,
        value: Triple::zero(),
        actions: vec![5u8, 1, 3],
        priors: vec![1., 3., 4.],
    };
    let mut tree = ModelSearch::new(&root, Config::default()).unwrap();
    tree.begin(Spec {
        exclude: vec![1],
        ..deterministic(12)
    })
    .unwrap();
    single(&mut tree, &mut Payoffs, 1, || false).unwrap();
    let out = tree.outcome();
    let mut priors = vec![123.; 17];
    let actions = out.revalue_with_priors(Rule::Visits, &mut priors).unwrap();
    assert_eq!(actions.len(), 2);
    assert_eq!(priors.len(), 2);
    for (arm, prior) in actions.iter().zip(&priors) {
        assert_eq!(*prior, if arm.action == 5 { 0.125 } else { 0.5 });
    }
    let readout = crate::root::TreeReadout::prior(Rule::Visits, 2.0_f64.ln());
    let labels = out.tree_targets(readout).unwrap();
    // Player 2's odds are 1:4 before the update and 1:1 after it.
    assert_eq!(
        labels.policy,
        actions.iter().map(|a| (a.action, 0.5)).collect::<Vec<_>>()
    );
    assert_eq!(labels.value, Some(GeneralSum([2., 3., 1.])));
    for arm in &actions {
        let e = out.tree_estimate(readout, Some(arm.action)).unwrap();
        assert_eq!(e.probability, 0.5);
        assert_eq!(e.q, arm.value);
        assert_eq!(Some(e.value), labels.value);
    }
    assert!(
        out.revalue_with_priors(Rule::Boltzmann(0.), &mut priors)
            .is_err()
    );
    assert!(priors.is_empty());
}

#[test]
fn each_actor_updates_its_own_prior_without_changing_another_players_coordinates() {
    use crate::root::{PriorUpdate, TreeReadout, TreeRule};
    struct Choice;
    impl Evaluator<u32, u8, Pair> for Choice {
        fn evaluate(
            &mut self,
            inputs: &[&Input<u32, u8>],
            out: &mut Vec<Transition<u32, u8, Pair>>,
        ) {
            for input in inputs {
                let child = match (input.parent, input.action) {
                    (0, 0) => Prediction::Decision {
                        handle: 1,
                        player: 1,
                        value: GeneralSum([1., 0.]),
                        actions: vec![0, 1],
                        priors: vec![3., 1.],
                    },
                    (1, 0) => Prediction::Terminal(GeneralSum([4., 0.])),
                    (1, 1) => Prediction::Terminal(GeneralSum([0., 2.])),
                    _ => panic!("unexpected edge"),
                };
                out.push(Transition {
                    child,
                    reward: Pair::zero(),
                    discount: 1.,
                });
            }
        }
    }
    let mut search = ModelSearch::new(
        &decision(0, Pair::zero()),
        Config {
            search_single_action: true,
            ..Config::default()
        },
    )
    .unwrap();
    search.begin(deterministic(128)).unwrap();
    single(&mut search, &mut Choice, 1, || false).unwrap();
    let outcome = search.outcome();
    let before = outcome.training_targets();
    // The second actor's advantage of two exactly offsets prior odds 3:1.
    let half = PriorUpdate::new(3_f64.ln() * 0.5);
    let capped = PriorUpdate::new(30.).with_max_kl(0.5 * (4_f64 / 3.).ln());
    for update in [half, capped] {
        let policy = TreeReadout::regularized(update);
        let v = outcome.tree_targets(policy).unwrap().value.unwrap();
        assert!((v.0[0] - 2.).abs() < 1e-9);
        assert!((v.0[1] - 1.).abs() < 1e-9);
        let e = outcome.tree_estimate(policy, Some(0)).unwrap();
        assert_eq!((e.probability, e.q, e.value), (1., v, v));
    }
    // The KL bill belongs to the second decision, before mixing
    // with its prediction. The forced root pays nothing.
    let kl = 0.5 * (4_f64 / 3.).ln();
    for update in [half, capped] {
        for objective in [
            crate::root::PriorValue::Soft,
            crate::root::PriorValue::Transfer,
        ] {
            let soft = update.with_value(objective);
            let rule = TreeRule::from(soft).with_trace_decay(0.25);
            let e = outcome
                .tree_estimate(TreeReadout::prior(rule, soft), Some(0))
                .unwrap();
            let cost = kl / update.inverse_temperature;
            let credit = if objective == crate::root::PriorValue::Transfer {
                cost
            } else {
                0.
            };
            assert_eq!(e.value, e.q);
            assert_eq!(e.probability, 1.);
            assert!((e.value.0[0] - (1.25 + 0.25 * credit)).abs() < 1e-9);
            assert!((e.value.0[1] - 0.25 * (1. - cost)).abs() < 1e-9);
        }
    }
    let unchanged = half.with_max_kl(0.);
    let e = outcome.revalue(unchanged).unwrap();
    assert_eq!(e[0].value, GeneralSum([3., 0.5]));
    let blended = TreeRule::from(unchanged).with_trace_decay(0.5);
    assert_eq!(
        outcome.revalue(blended).unwrap()[0].value,
        GeneralSum([2., 0.25])
    );
    assert!(outcome.revalue(half.with_max_kl(f64::NAN)).is_err());
    assert_eq!(outcome.training_targets(), before);
}

#[test]
fn a_partial_decision_uses_the_unconditioned_prior_even_for_a_tiny_missing_action() {
    use crate::root::{PriorUpdate, TreeProfile, TreeRule};
    struct Offers(f64, [f32; 2]);
    impl Evaluator<u32, u8, Pair> for Offers {
        fn evaluate(
            &mut self,
            batch: &[&Input<u32, u8>],
            out: &mut Vec<Transition<u32, u8, Pair>>,
        ) {
            for input in batch {
                let child = if input.parent == 0 {
                    Prediction::Decision {
                        handle: 1,
                        player: 1,
                        value: GeneralSum([self.0, -self.0]),
                        actions: vec![0, 1],
                        priors: self.1.to_vec(),
                    }
                } else {
                    assert_eq!(input.action, 0);
                    Prediction::Terminal(Pair::zero())
                };
                out.push(Transition {
                    child,
                    reward: Pair::zero(),
                    discount: 1.,
                });
            }
        }
    }
    let rule = TreeRule::from(Rule::Visits);
    let deep = rule.with_prior_coverage();
    let tilted = TreeRule::from(PriorUpdate::new(2.)).with_prior_coverage();
    let huge = 2f64.powi(100);
    for (prediction, priors, expected) in [
        (huge, [1., 2f32.powi(-100)], 1.),
        (4., [3., 1.], 1.),
        (4., [1., 1.], 2.),
        (4., [1., 0.], 0.),
    ] {
        let mut search = ModelSearch::new(
            &decision(0, Pair::zero()),
            Config {
                search_single_action: true,
                ..Config::default()
            },
        )
        .unwrap();
        search.begin(deterministic(2)).unwrap();
        single(&mut search, &mut Offers(prediction, priors), 1, || false).unwrap();
        let out = search.outcome();
        let original = out.training_targets();
        assert_eq!(out.revalue(rule).unwrap()[0].value, Pair::zero());
        let v = GeneralSum([expected, -expected]);
        let profiles = [
            TreeProfile::new(deep, rule),
            TreeProfile::new(rule, deep),
            TreeProfile::new(rule, tilted),
        ];
        assert_eq!(
            out.revalue_profiles(profiles).unwrap()[0].values,
            [Pair::zero(), v, v]
        );
        assert_eq!(out.revalue(deep).unwrap()[0].value, v);
        assert_eq!(out.training_targets(), original);
    }
}

#[test]
fn conditional_means_keep_small_residuals_before_blending_the_afterstate() {
    struct Lottery;
    impl Evaluator<u32, u8, Pair> for Lottery {
        fn evaluate(
            &mut self,
            batch: &[&Input<u32, u8>],
            out: &mut Vec<Transition<u32, u8, Pair>>,
        ) {
            for input in batch {
                let child = if input.parent == 0 {
                    Prediction::Chance {
                        handle: 1,
                        value: Pair::zero(),
                        outcomes: (0..4).map(|i| (i, 1.)).collect(),
                    }
                } else {
                    let x = [1e18, 3., -1e18, -2.][usize::from(input.action)];
                    Prediction::Terminal(GeneralSum([x, -x]))
                };
                out.push(Transition {
                    child,
                    reward: Pair::zero(),
                    discount: 1.,
                });
            }
        }
    }
    let mut tree = ModelSearch::new(
        &decision(0, Pair::zero()),
        Config {
            search_single_action: true,
            ..Config::default()
        },
    )
    .unwrap();
    tree.begin(deterministic(5)).unwrap();
    single(&mut tree, &mut Lottery, 1, || false).unwrap();
    let out = tree.outcome();
    let expected = crate::root::evaluate_policy(&[0.25; 4], &[1e18, 3., -1e18, -2.]).unwrap();
    assert_eq!(
        out.root_node().edges().next().unwrap().value(),
        Some(GeneralSum([0.2, -0.2]))
    );
    for chance in [ChanceBackup::Predicted, ChanceBackup::Observed] {
        let rule = Rule::Visits.with_chance(chance);
        assert_eq!(
            out.revalue(rule).unwrap()[0].value,
            GeneralSum([expected, -expected])
        );
    }
}

#[path = "_chance/horizon.rs"]
mod horizon;
