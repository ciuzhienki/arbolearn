//! Synthetic witnesses exercise the split before looking at either new panel.

use super::super::super::verify;
use super::*;

fn exact(delta: f64) -> Estimate {
    Estimate {
        delta,
        rows_cap: 0,
        live_cap: 0,
        outcomes_cap: 0,
    }
}

#[test]
fn the_cost_matched_mean_can_pass_opposing_signs_and_exact_ties() {
    for (a, b, mean, split) in [
        (2., -1., true, false),
        (1., 0., true, false),
        (1., -1., false, false),
        (0., 0., false, false),
        (-1., -1., false, false),
        (1., f64::MIN_POSITIVE, true, true),
    ] {
        for values in [[a, b], [b, a]] {
            let decision = Decision::compare(values.map(exact));
            assert_eq!((decision.mean, decision.split), (mean, split));
            assert_eq!(decision.extra.map(|x| x.map(|e| e.delta)), Some(values));
        }
    }
}

#[test]
fn the_halves_preserve_the_empirical_law_including_rare_and_masked_branches() -> Result<()> {
    let original = [
        Branch::new(1. / 16., 0, -1.),
        Branch {
            discount: 0.5,
            ..Branch::new(7. / 16., 1, 1.)
        },
        Branch::new(0.5, 1, 0.),
    ];
    let model = Mdp::new(
        1,
        vec![vec![vec![], vec![]], vec![vec![], original.to_vec()]],
    )?;
    let pair = halves(&model, 37)?;
    let replay = halves(&model, 37)?;
    for (half, copy) in pair.iter().zip(replay) {
        assert_eq!(half.start(), 1);
        assert_eq!(half.legal(0), model.legal(0));
        assert_eq!(half.legal(1), model.legal(1));
        assert_eq!(half.outcomes(1, 1), copy.outcomes(1, 1));
    }
    for edge in original {
        let mut count = 0.;
        for half in &pair {
            for branch in half.outcomes(1, 1).ok_or("missing legal row")? {
                assert_eq!((branch.probability * 8.).fract(), 0.);
                if branch.reward == edge.reward {
                    assert_eq!((branch.next, branch.discount), (edge.next, edge.discount));
                    count += branch.probability * 8.;
                }
            }
        }
        assert_eq!(count, edge.probability * 16.);
    }
    Ok(())
}

#[test]
fn refuse_an_inexact_or_incomplete_transition_count() {
    let mut rng = Rng::new(13);
    let edge = |p| Branch::new(p, 0, 0.);
    for row in [vec![edge(0.3), edge(0.7)], vec![edge(0.5)], vec![]] {
        assert!(partition(&row, &mut rng).is_err());
    }
    assert!(run(Task::Contracts, 0, 1.).is_err());
}

fn immediate(rewards: &[(f64, f64)]) -> Result<Mdp> {
    let edges = rewards.iter().map(|&(p, r)| Branch::new(p, 1, r)).collect();
    Ok(Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 0.)], edges],
            vec![vec![], vec![]],
        ],
    )?)
}

#[test]
fn only_a_positive_held_proposal_on_all_zero_pairs_triggers_two_halves() -> Result<()> {
    let old = vec![Some(0), None];
    let new = vec![Some(1), None];
    let policies = [&old, &new];
    // A split of this synthetic model would fail on non-integral counts.
    let rejected = immediate(&[(0.3, -1.), (0.7, 0.)])?;
    for reward in [0., 1., -1.] {
        let actual = immediate(&[(1., reward)])?;
        let evidence = verify(&actual, policies, 19, false)?;
        let (switched, held, decision) = review(&evidence, policies, &rejected, 19)?;
        assert_eq!(held.is_some(), reward == 0.);
        assert_eq!(switched, reward > 0.);
        assert_eq!((decision.mean, decision.split), (switched, switched));
        assert!(decision.extra.is_none());
        let same = [&old, &old];
        let skipped = verify(&actual, same, 19, false)?;
        let (switched, held, decision) = review(&skipped, same, &rejected, 19)?;
        assert!(!switched && held.is_none() && decision.extra.is_none());
    }
    Ok(())
}

#[test]
fn both_halves_can_favor_a_harmful_change() -> Result<()> {
    let old = vec![Some(0), None];
    let new = vec![Some(1), None];
    let policies = [&old, &new];
    // A possible sample from this task has 128 real ties and sixteen +1 verifier rewards.
    let observed = immediate(&[(1., 0.)])?;
    let evidence = verify(&observed, policies, 42, false)?;
    let optimistic = immediate(&[(1., 1.)])?;
    let (switched, held, decision) = review(&evidence, policies, &optimistic, 42)?;
    assert!(switched && decision.split && decision.mean);
    assert_eq!(held.map(|e| e.delta), Some(1.));
    let extra = decision.extra.ok_or("missing split scores")?;
    assert_eq!(extra.map(|e| e.delta), [1.; 2]);
    let truth = immediate(&[(0.01, 1.), (0.01, -2.), (0.98, 0.)])?;
    assert!((estimate(&truth, policies)?.delta + 0.01).abs() < 1e-15);
    Ok(())
}
