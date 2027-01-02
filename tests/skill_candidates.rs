//! Competing ways to split a path share a single validation budget.
#![cfg(feature = "rl")]

use arbolearn::rl::options::{Demonstration, Invalid, Skills};
use std::collections::BTreeSet;

fn path(states: &[usize]) -> Demonstration<usize> {
    Demonstration {
        steps: states.iter().map(|&s| (s, 0)).collect(),
        end: 4,
        gain: 1.,
    }
}

#[test]
fn paired_cases_split_once_and_the_original_wins_a_tie() -> Result<(), Invalid> {
    let paths = [path(&[0, 1, 2, 1, 3]), path(&[0, 1, 3])];
    let original = Skills::discover(&paths, [4])?;
    assert_eq!(original.entries()[0].starts, BTreeSet::from([1]));
    for score in [0., 1., 2.] {
        let mut batches = Vec::new();
        let selected =
            Skills::discover_validated(&paths, &[4], &[1, 2, 3, 4, 5], |library, cases, gains| {
                batches.push(cases.to_vec());
                if library == &original {
                    gains.copy_from_slice(&[f64::MAX, 3., -f64::MAX]);
                } else {
                    assert!(library.entries()[0].starts.contains(&0));
                    gains.fill(score);
                }
                Ok::<_, Invalid>(())
            })?;
        assert_eq!(batches, [vec![1, 2, 3], vec![4, 5]]);
        assert_eq!(selected == original, score <= 1.);
        assert_eq!(selected.entries()[0].starts.contains(&0), score > 1.);
    }
    Ok(())
}

#[test]
fn real_command_switches_survive_the_round_trip() -> Result<(), Invalid> {
    // The same visible key has a different command after collecting a hidden key.
    let mut trip = path(&[8, 0, 1, 2, 1, 3]);
    trip.steps[2].1 = 1;
    let paths = [trip.clone(), trip];
    let original = Skills::discover(&paths, [4, 5])?;
    assert_eq!(original.entries().len(), 2);
    let mut calls = 0;
    let winner = Skills::discover_validated(&paths, &[4, 5], &[9; 7], |library, cases, gains| {
        calls += 1;
        assert_eq!(library, &original);
        assert_eq!(cases.len(), 7);
        gains.fill(1.);
        Ok::<_, Invalid>(())
    })?;
    assert_eq!(calls, 1);
    assert_eq!(winner, original);
    Ok(())
}

#[test]
fn only_route_can_fill_a_slot_and_missing_evidence_retires_it() -> Result<(), Invalid> {
    let paths = [path(&[0, 1, 2, 1]), path(&[0, 1])];
    assert!(Skills::discover(&paths, [4])?.entries().is_empty());
    for cases in [&[][..], &[0.][..], &[-1., 2.][..]] {
        let mut calls = 0;
        let mut winner = Skills::discover_validated(&paths, &[4], cases, |library, batch, out| {
            calls += 1;
            assert!(library.entries()[0].starts.contains(&0));
            assert_eq!(cases, batch);
            out.copy_from_slice(batch);
            Ok::<_, Invalid>(())
        })?;
        assert_eq!(calls, usize::from(!cases.is_empty()));
        assert_eq!(winner.entries().len(), usize::from(cases.len() == 2));
        assert_eq!(winner.compose(4, &4, &4), Err(Invalid::Collision));
    }
    Ok(())
}

#[test]
fn losing_library_still_reserves_its_used_ids() -> Result<(), Invalid> {
    let paths = [path(&[8, 0, 1, 2, 1, 3]), path(&[8, 0, 1, 3])];
    let mut winner =
        Skills::discover_validated(&paths, &[4, 5], &[2, 1], |library, cases, out| {
            assert_eq!(cases, &[library.entries().len()]);
            out.fill(3. - library.entries().len() as f64);
            Ok::<_, Invalid>(())
        })?;
    assert_eq!(winner.entries().len(), 1);
    assert_eq!(winner.compose(5, &4, &4), Err(Invalid::Collision));

    let mut failed = path(&[3]);
    failed.gain = -10.;
    let [a, b] = paths;
    let paths = [a, b, failed];
    let kept = Skills::discover_validated(&paths, &[4, 5], &[7, 8], |_, cases, out| {
        assert_eq!(cases, &[7, 8]);
        out.fill(1.);
        Ok::<_, Invalid>(())
    })?;
    assert_eq!(kept, Skills::discover(&paths, [4, 5])?);
    assert_eq!(kept.entries().len(), 1);
    Ok(())
}

#[test]
fn last_candidate_cannot_hide_a_fitting_or_evaluation_error() {
    let paths = [path(&[0, 1, 2, 1, 3]), path(&[0, 1, 3])];
    let fit = |slots: &[usize], gain: Result<f64, Invalid>| {
        Skills::discover_validated(&paths, slots, &[0, 1], |_, batch, out| {
            if batch == [0] {
                out.fill(1.);
            } else {
                out.fill(gain?);
            }
            Ok::<_, Invalid>(())
        })
    };
    assert_eq!(fit(&[0], Ok(1.)), Err(Invalid::Collision));
    assert_eq!(fit(&[4], Err(Invalid::Path)), Err(Invalid::Path));
    assert!(matches!(
        fit(&[4], Ok(f64::INFINITY)),
        Err(Invalid::Return(_))
    ));
    assert!(matches!(
        Skills::discover_validated(&paths, &[4], &[0], |_, _, _| { Ok::<_, Invalid>(()) }),
        Err(Invalid::Return(_))
    ));
}

#[test]
fn custom_root_evaluation_sees_stable_slots_and_reserves_losing_ids() -> Result<(), Invalid> {
    let paths = [path(&[8, 0, 1, 2, 1, 3]), path(&[8, 0, 1, 3])];
    let mut menu = Skills::discovery_menu(&paths, &[4, 5])?;
    assert_eq!(menu.each_ref().map(|s| s.entries().len()), [0, 2, 1]);
    let original = Skills::discover(&paths, [4, 5])?;
    assert_eq!(menu[1], original);
    for (winner, candidate) in menu.iter_mut().enumerate() {
        let result = Skills::discover_validated(&paths, &[4, 5], &[(), ()], |fit, _, out| {
            let slot = if fit == &original { 1 } else { 2 };
            // The callback still sees only this fit's own IDs.
            if slot == 2 {
                assert_ne!(fit, &*candidate);
                assert_eq!(fit.entries().len(), 1);
            }
            out.fill(if slot == winner { 1. } else { 0. });
            Ok::<_, Invalid>(())
        })?;
        assert_eq!(&result, candidate);
        for used in [0, 4, 5] {
            assert_eq!(candidate.compose(used, &4, &4), Err(Invalid::Collision));
        }
    }
    Ok(())
}

#[test]
fn empty_proposals_never_shift_a_root_slot() -> Result<(), Invalid> {
    let cases = [
        ([path(&[0, 1, 2, 1]), path(&[0, 1])], [0, 0, 1]),
        ([path(&[0, 1]), path(&[0, 1])], [0, 1, 0]),
        ([path(&[0]), path(&[0])], [0, 0, 0]),
    ];
    for (paths, expected) in cases {
        let menu = Skills::discovery_menu(&paths, &[4])?;
        assert_eq!(menu.each_ref().map(|s| s.entries().len()), expected);
    }
    let route_only = [path(&[0, 1, 2, 1]), path(&[0, 1])];
    assert_eq!(
        Skills::discovery_menu(&route_only, &[0]),
        Err(Invalid::Collision)
    );
    Ok(())
}
