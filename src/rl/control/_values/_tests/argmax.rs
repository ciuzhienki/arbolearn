//! Deterministic action selection, full labels and independent critic reads.

use super::*;

type Payoff = GeneralSum<2>;
type Row = Scores<usize, Payoff>;

fn repeat(row: &Row) -> impl Scorer<(), Action = usize, Utility = Payoff, Error = ()> + '_ {
    move |obs: &[&()]| Ok::<_, ()>(vec![row.clone(); obs.len()])
}

#[test]
fn compact_labels_and_double_reads_match_a_masked_argmax() {
    for width in [4, 8, 16, 33, 65] {
        // Reverse the label order. A tie is decided by the original
        // legal slot, even if the critic prefers the other action.
        let legal: Vec<_> = (0..width).map(|i| i % 3 != 0).collect();
        let mut scores = vec![-f64::MAX; width];
        let mut payoffs = vec![f64::MAX; width];
        for (i, &on) in legal.iter().enumerate() {
            if !on {
                scores[i] = f64::NAN;
                payoffs[i] = f64::INFINITY;
            }
        }
        scores[1] = -0.;
        scores[2] = 0.;
        payoffs[1] = -0.;
        let (winner, payoff) = root::masked_argmax(&scores, Some(&payoffs), Some(&legal)).unwrap();
        assert_eq!(winner, 1);
        let compact = |xs: &[f64]| Row {
            player: 1,
            values: xs
                .iter()
                .enumerate()
                .filter(|&(i, _)| legal[i])
                .map(|(i, &x)| (width - i, GeneralSum([i as f64, x])))
                .collect(),
        };
        let selector = compact(&scores);
        let critic = compact(&payoffs);
        assert_eq!(selector.greedy(), Some(width - winner));
        let mut double =
            ValuePolicy::new(repeat(&selector), Rule::Argmax).with_critic(repeat(&critic));
        let target = double.targets(&[&()]).unwrap().remove(0);
        let value = GeneralSum([winner as f64, payoff]);
        assert_eq!(target.value, Some(value));
        assert_eq!(target.value.unwrap().0[1].to_bits(), (-0f64).to_bits());
        let queries: Vec<_> = critic
            .values
            .iter()
            .map(|(a, _)| Some(a))
            .chain([None])
            .map(|action| ActionQuery {
                observation: &(),
                action,
                seed: 0,
            })
            .collect();
        let batch = double.evaluate_action_costs(&queries).unwrap();
        assert_eq!(batch.len(), queries.len());
        for (i, (estimate, cost)) in batch.into_rows().enumerate() {
            assert!(cost.is_zero());
            assert_eq!(estimate.value.0[1].to_bits(), payoff.to_bits());
            if let Some(&(action, q)) = critic.values.get(i) {
                let probability = f64::from(action == width - winner);
                assert_eq!(target.policy[i], (action, probability));
                assert_eq!(
                    estimate,
                    ActionEstimate {
                        value,
                        q,
                        probability
                    }
                );
            } else {
                assert_eq!(estimate, ActionEstimate::bootstrap(value));
            }
        }
    }
}

fn read(
    selector: &Row,
    critic: &Row,
    action: usize,
) -> Result<Vec<ActionEstimate<Payoff>>, DoubleError<(), ()>> {
    ValuePolicy::new(repeat(selector), Rule::Argmax)
        .with_critic(repeat(critic))
        .evaluate_actions(&[ActionQuery {
            observation: &(),
            action: Some(&action),
            seed: 0,
        }])
}

#[test]
fn losing_coordinates_and_action_identity_are_checked_before_readout() {
    let valid = Row {
        player: 1,
        values: vec![(2, GeneralSum([0., 2.])), (1, GeneralSum([2., 0.]))],
    };
    assert_eq!(
        read(&valid, &valid, 3),
        Err(DoubleError::Critic(ValueError::MissingAction))
    );
    let mut repeated = valid.clone();
    repeated.values[1].0 = 2;
    assert_eq!(
        read(&repeated, &repeated, 2),
        Err(DoubleError::Critic(ValueError::RepeatedAction))
    );
    for x in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let mut bad = valid.clone();
        bad.values[1].1 = GeneralSum([x, 0.]);
        assert_eq!(bad.greedy(), None);
        let mut policy = [3., 4.];
        assert_eq!(
            Rule::Argmax.write_sweep(1, &bad.values, &mut policy),
            Err(root::Error::NonFinite)
        );
        assert_eq!(policy, [3., 4.]);
        let error = ValueError::Target(root::Error::NonFinite);
        assert_eq!(read(&bad, &valid, 3), Err(DoubleError::Selector(error)));
        assert_eq!(read(&valid, &bad, 3), Err(DoubleError::Critic(error)));
        assert_eq!(read(&bad, &bad, 3), Err(DoubleError::Critic(error)));
        bad.values.swap(0, 1);
        assert_eq!(
            read(&valid, &bad, 2),
            Err(DoubleError::Misaligned { row: 0 })
        );
    }
}
