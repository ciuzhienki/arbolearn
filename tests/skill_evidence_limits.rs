//! The compact and uncompressed paths must elect exactly the same skill.
#![cfg(feature = "rl")]

use arbolearn::rl::options::{Demonstration, Skills};
use std::collections::BTreeSet;

fn trial(start: usize, end: usize, gain: f64) -> Demonstration<usize> {
    Demonstration {
        steps: vec![(start, 0), (start + 1, 1)],
        end,
        gain,
    }
}

fn winner(paths: &[Demonstration<usize>]) -> Option<usize> {
    let skills = Skills::discover(paths, [2]).unwrap();
    let skill = skills.entries().first()?;
    assert_eq!(skill.goals.len(), 1);
    skill.goals.first().copied()
}

#[test]
fn repeated_gains_cancel_across_histories_before_the_only_rounding() {
    let mut paths = vec![trial(0, 2, f64::MAX); 32];
    let runner_up = trial(10, 12, 1. / 66.);
    paths.extend([runner_up.clone(), runner_up]);
    assert_eq!(winner(&paths), Some(2));
    paths.push(trial(0, 2, 1.));
    paths.extend(vec![trial(20, 2, -f64::MAX); 32]);
    // Neither partial sum fits in a double. The true mean of 1/65 exceeds the other skill's 1/66. One more loss retires the winner.
    for _ in 0..2 {
        assert_eq!(winner(&paths), Some(2));
        paths.push(trial(20, 2, -1.));
        assert_eq!(winner(&paths), Some(12));
        paths.pop().unwrap();
        paths.reverse();
    }
}

#[test]
fn repeated_losses_stay_in_the_vote_without_teaching_a_new_route() {
    let mut paths = vec![trial(0, 2, 1.); 31];
    paths.extend(vec![trial(10, 2, -1.); 30]);
    let skills = Skills::discover(&paths, [2]).unwrap();
    let skill = skills.entries().first().unwrap();
    assert_eq!(skill.starts, BTreeSet::from([0]));
    assert_eq!(skill.policy.keys().copied().collect::<Vec<_>>(), [0, 1]);
    // A miss on the exact improving history counts against the goal once.
    paths.push(trial(0, 99, -0.75));
    assert_eq!(winner(&paths), Some(2));
    paths.push(trial(0, 98, -0.25));
    assert_eq!(winner(&paths), None);
    paths.reverse();
    assert_eq!(winner(&paths), None);
}
