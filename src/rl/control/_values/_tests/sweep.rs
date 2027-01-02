//! Replay selects and prices one slot of the same policy as a full sweep.

use super::*;
use crate::root::{BranchRule, PriorUpdate, PriorValue};

struct RuleWithPrior(BranchRule);

impl DecisionRule<usize, usize> for RuleWithPrior {
    fn branch_rule(&self) -> BranchRule {
        self.0
    }

    fn prior(&self, width: &usize, action: &usize) -> f64 {
        assert!(matches!(self.0, BranchRule::Prior(_)));
        (width - action) as f64
    }
}

#[test]
fn replay_reads_single_and_double_labels_with_one_reusable_buffer() {
    for branch in [
        Rule::Argmax.into(),
        Rule::GREEDY.into(),
        Rule::EpsilonGreedy(0.25).into(),
        Rule::Visits.into(),
        Rule::Elite(2).into(),
        Rule::Boltzmann(0.75).into(),
        BranchRule::from(PriorUpdate::new(0.5).with_value(PriorValue::Soft)),
        PriorUpdate::reverse_kl(1.)
            .with_value(PriorValue::Transfer)
            .into(),
    ] {
        let rule = RuleWithPrior(branch);
        let mut scratch = Vec::new();
        for width in [2, 64, 129, 3, 65, 128] {
            let scores = |critic| Scores {
                player: 1,
                values: (1..=width)
                    .rev()
                    .map(|a| {
                        let x = a as f64;
                        let q = if critic {
                            GeneralSum([x + 1., -x])
                        } else {
                            GeneralSum([-x, (a % 3) as f64])
                        };
                        (a, q)
                    })
                    .collect(),
            };
            let select = scores(false);
            let other = scores(true);
            for critic in [&select, &other] {
                let mut policy = vec![f64::NAN; width];
                let mut weights = Vec::new();
                let (value, cost) = select
                    .sweep_with_cost(&width, &rule, critic, &mut weights, &mut policy)
                    .unwrap();
                if width <= 64 {
                    assert_eq!(weights.capacity(), 0);
                }
                for slot in [None, Some(0), Some(width - 1)] {
                    let query = ActionQuery {
                        observation: &width,
                        action: slot.map(|i| &select.values[i].0),
                        seed: 0,
                    };
                    let expected =
                        slot.map_or(ActionEstimate::bootstrap(value), |i| ActionEstimate {
                            value,
                            q: critic.values[i].1,
                            probability: Selection::Sample
                                .probability(policy.iter().copied(), i)
                                .unwrap(),
                        });
                    let capacity = scratch.capacity();
                    scratch.fill(f64::NAN);
                    let actual = select
                        .read_query::<_, ()>(critic, &query, &rule, &mut scratch)
                        .map_err(ReadError::single)
                        .unwrap();
                    assert_eq!(actual, (expected, cost));
                    if branch == BranchRule::Weighted(Rule::Argmax) || width <= 64 || capacity != 0
                    {
                        assert_eq!(scratch.capacity(), capacity);
                    }
                }
            }
        }
    }
}

#[test]
fn priced_replay_reports_the_failing_stage_before_reading_an_action() {
    let score = |_: &[&()]| {
        Ok::<_, ()>(vec![Scores {
            player: 0,
            values: vec![(0, 1.), (0, 2.)],
        }])
    };
    let query = ActionQuery {
        observation: &(),
        action: Some(&0),
        seed: 0,
    };
    for bad in [true, false] {
        let prior = ActionPrior::new(
            PriorUpdate::new(1.),
            move |_: &(), _: &i32| {
                if bad { -1. } else { 1. }
            },
        );
        let mut single = ValuePolicy::new(score, prior);
        let mut double = single.with_critic(score);
        let error = ValueError::Target(root::Error::InvalidRule);
        let repeated = ValueError::RepeatedAction;
        assert_eq!(
            single.evaluate_actions(&[query]),
            Err(if bad { error } else { repeated })
        );
        assert_eq!(
            double.evaluate_actions(&[query]),
            Err(if bad {
                DoubleError::Selector(error)
            } else {
                DoubleError::Critic(repeated)
            })
        );
    }
}

// Equal action identities may retain different metadata. Labels move the
// critic's actions, while the selector supplies priors for its own rows.
#[test]
fn paired_rows_preserve_action_ownership_and_validate_before_querying_priors() {
    use std::cell::Cell;

    #[derive(Debug, Clone, Eq)]
    struct Action(u8, &'static str);

    impl PartialEq for Action {
        fn eq(&self, other: &Self) -> bool {
            self.0 == other.0
        }
    }

    let (selections, evaluations, priors) = (Cell::new(0), Cell::new(0), Cell::new(0));
    let scores = |name, calls: &Cell<usize>, batch: &[&bool]| {
        calls.set(calls.get() + 1);
        Ok::<_, ()>(
            batch
                .iter()
                .map(|&&malformed| {
                    let last = if malformed && name == "critic" { 2 } else { 1 };
                    Scores {
                        player: 0,
                        values: vec![(Action(0, name), 4.), (Action(last, name), 4.)],
                    }
                })
                .collect::<Vec<_>>(),
        )
    };
    let rule = ActionPrior::new(PriorUpdate::new(1.), |_: &bool, action: &Action| {
        assert_eq!(action.1, "selector");
        priors.set(priors.get() + 1);
        if action.0 == 0 { 1. } else { 3. }
    });
    let mut pair = ValuePolicy::new(|rows: &[&bool]| scores("selector", &selections, rows), rule)
        .with_critic(|rows: &[&bool]| scores("critic", &evaluations, rows));
    let calls = || (selections.get(), evaluations.get(), priors.get());

    assert!(pair.targets(&[]).unwrap().is_empty());
    assert_eq!(calls(), (0, 0, 0));
    assert_eq!(
        pair.targets(&[&false, &true]),
        Err(DoubleError::Misaligned { row: 1 })
    );
    assert_eq!(calls(), (1, 1, 0));
    let labels = pair.targets(&[&false, &false]).unwrap();
    assert_eq!(calls(), (2, 2, 4));
    for label in &labels {
        assert_eq!(label.policy.len(), 2);
        assert!(label.policy.iter().all(|(key, _)| key.1 == "critic"));
        assert_eq!(label.policy[1].1, 0.75);
    }
    let single = pair.selector.targets(&[&false]).unwrap();
    assert_eq!(calls(), (3, 2, 6));
    assert_eq!(single[0], labels[0]);
    assert!(single[0].policy.iter().all(|(key, _)| key.1 == "selector"));
}
