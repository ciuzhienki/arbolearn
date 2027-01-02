use super::*;
use crate::rl::{_evaluation::report, End};
use crate::utility::ZeroSum;

fn scores(rewards: &[f64]) -> Report {
    let episodes = rewards
        .iter()
        .map(|&reward| Episode {
            reward,
            steps: 1,
            end: End::Terminated,
        })
        .collect();
    report(episodes, 10, 8)
}

#[test]
fn computes_uncertainty_from_differences_in_seed_order() {
    let before = scores(&[123.0, 800.0, -95.0, 4.0]);
    let after = scores(&[121.0, 800.0, -92.0, 7.0]);
    let change = after.paired_rewards(&before).unwrap();
    assert_eq!((change.higher, change.equal, change.lower), (2, 1, 1));
    assert!((change.mean_delta - 1.0).abs() < 1e-14);
    // Sum of squared deviations is 18. Divide by both n-1 and n.
    assert!((change.standard_error.unwrap() - 1.5_f64.sqrt()).abs() < 1e-14);
    let reversed = before.paired_rewards(&after).unwrap();
    assert_eq!(reversed.mean_delta, -change.mean_delta);
    assert_eq!(reversed.standard_error, change.standard_error);
}

#[test]
fn can_compare_player_utility_or_length_and_a_single_trial_has_no_standard_error() {
    let single = |reward, steps| {
        report(
            vec![Episode {
                reward: ZeroSum(reward),
                steps,
                end: End::Terminated,
            }],
            5,
            17,
        )
    };
    let (a, b) = (single(-2.0, 3), single(4.0, 7));
    let second = a.paired_by(&b, |ep| ep.reward.of(1)).unwrap();
    assert_eq!(second.mean_delta, 6.0);
    assert_eq!(second.standard_error, None);
    let length = a.paired_by(&b, |ep| ep.steps as f64).unwrap();
    assert_eq!(length.mean_delta, -4.0);
    assert_eq!(length.lower, 1);
}

#[test]
fn rejects_incompatible_evaluation_protocols_before_scoring() {
    let base = scores(&[1.0]);
    let mut other = scores(&[1.0, 2.0]);
    other.seed += 1;
    other.max_steps += 2;
    assert_eq!(base.paired_by(&other, |_| panic!()), Err(PairError::Seed));
    other.seed = base.seed;
    assert_eq!(base.paired_rewards(&other), Err(PairError::TimeLimit));
    other.max_steps = base.max_steps;
    assert_eq!(base.paired_rewards(&other), Err(PairError::EpisodeCount));
    assert_eq!(
        base.paired_by(&base, |_| f64::NAN),
        Err(PairError::NonFinite)
    );
    for error in [
        PairError::Seed,
        PairError::TimeLimit,
        PairError::EpisodeCount,
        PairError::NonFinite,
    ] {
        assert!(!error.to_string().is_empty());
    }
}

#[test]
fn extreme_finite_changes_do_not_require_squaring_the_scores() {
    let after = scores(&[f64::MAX, -f64::MAX]);
    let before = scores(&[0.0, 0.0]);
    let change = after.paired_rewards(&before).unwrap();
    assert_eq!(change.mean_delta, 0.0);
    assert_eq!(change.standard_error, Some(f64::MAX));
    let opposite = scores(&[-f64::MAX, f64::MAX]);
    assert_eq!(after.paired_rewards(&opposite), Err(PairError::NonFinite));
}

#[test]
fn report_and_pair_use_the_same_return_reduction() {
    let mut xs = vec![0.; 48];
    xs.push(49.);
    for input in [xs, vec![f64::MAX, 1., f64::MAX, -f64::MAX, -f64::MAX]] {
        let base = scores(&vec![0.; input.len()]);
        let report = scores(&input);
        let counts = std::cell::Cell::new(0);
        let change = report
            .paired_by(&base, |e| {
                counts.set(counts.get() + 1);
                e.reward
            })
            .unwrap();
        assert_eq!(counts.get(), input.len() * 2);
        let branch = crate::root::Branch::from_returns((), &input).unwrap();
        assert_eq!(change.mean_delta, branch.value);
        assert_eq!(report.mean_reward(), branch.value);
        assert!(change.standard_error.unwrap().is_finite());
    }
}
