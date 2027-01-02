#![cfg(feature = "tuning")]
use arbolearn_validation::{
    PairedGate, Stop,
    tuning::{Error, Tuner, Updates},
};
use std::{convert::Infallible, num::NonZeroUsize};

fn tuner(seed: u64) -> Result<Tuner, Box<dyn std::error::Error>> {
    Ok(Tuner::new(
        PairedGate::new(0.0..=1.0, 0.05)?,
        41,
        NonZeroUsize::try_from(128_usize)?,
        seed,
    ))
}

#[test]
fn screening_pairs_frozen_candidates_before_independent_confirmation() {
    let mut study = tuner(27).unwrap();
    let mut previous = Vec::new();
    for _ in 0..2 {
        let mut fit = Vec::new();
        let mut starts = Vec::new();
        let actions = [0.25, 0.5, 1., 0.125];
        let trial = study
            .run(
                &0.,
                &actions,
                |&before, &after, seed| {
                    assert_eq!(before, 0.);
                    fit.push(seed);
                    Ok::<_, Infallible>(after)
                },
                |&score, start| {
                    starts.push((score, start.clone()));
                    Ok(score)
                },
            )
            .unwrap();
        assert_eq!(fit.len(), actions.len());
        assert!(fit.windows(2).all(|w| w.first() == w.last()));
        assert_eq!(trial.winner, 2);
        assert_eq!(trial.promoted, Some(1.));
        assert_eq!(trial.confirmation.stop, Stop::Promote);
        let (screening, confirmation) = starts.split_at(41);
        assert_eq!(confirmation.len(), trial.confirmation.pairs * 2);
        assert_eq!(
            trial
                .screening
                .root()
                .policy
                .iter()
                .map(|m| m.visits)
                .sum::<u32>(),
            41
        );
        for [(old, a), (new, b)] in confirmation.as_chunks::<2>().0 {
            assert_eq!((*old, *new), (0., 1.));
            assert_eq!(a, b);
            assert!(screening.iter().all(|(_, x)| x != a));
        }
        for action in actions {
            let first = screening.iter().find(|(v, _)| *v == action).unwrap();
            assert_eq!(first.1, screening.first().unwrap().1);
        }
        assert!(starts.iter().all(|(_, x)| !previous.contains(x)));
        previous.extend(starts.into_iter().map(|(_, start)| start));
    }
}

#[test]
fn a_screening_winner_can_fail_confirmation_without_mutating_the_baseline() {
    let mut study = tuner(0).unwrap();
    let mut calls = 0;
    let before = vec![1_u32];
    let choice = study
        .run(
            &before,
            &[1, 2, 3],
            |old, &slot, _| {
                let mut clone = old.clone();
                clone.push(slot);
                Ok::<_, Infallible>(clone)
            },
            |model, _| {
                calls += 1;
                let outsider = model.len() == 2;
                Ok(f64::from(outsider == (calls <= 41)))
            },
        )
        .unwrap();
    assert_eq!(calls, 41 + 2 * choice.confirmation.pairs);
    assert_eq!(choice.confirmation.stop, Stop::Decline);
    assert_eq!(choice.promoted, None);
    assert_eq!(before, [1]);
}

#[test]
fn failures_spend_a_round_but_unaffordable_requests_do_not() {
    let mut study = tuner(7).unwrap();
    let failure = study.run(&0, &[0; 42], |_, _, _| Err("unexpected fit"), |_, _| Ok(0.));
    assert!(matches!(failure, Err(Error::Schedule(_))));
    let mut fresh = tuner(7).unwrap();
    let mut expected = None;
    let success = fresh
        .run(
            &0,
            &[1],
            |_, &x, seed| {
                expected = Some(seed);
                Ok::<_, Infallible>(x)
            },
            |&x, _| Ok(f64::from(x)),
        )
        .unwrap();
    let failure = study.run(
        &0,
        &[1],
        |_, _, seed| {
            assert_eq!(Some(seed), expected);
            Err("rejected")
        },
        |_, _| Ok(0.),
    );
    assert!(matches!(failure, Err(Error::Training { index: 0, .. })));
    let second = study
        .run(
            &0,
            &[1],
            |_, &x, seed| {
                assert_ne!(Some(seed), expected);
                Ok::<_, Infallible>(x)
            },
            |&x, _| Ok(f64::from(x)),
        )
        .unwrap();
    assert!(second.confirmation.log_threshold > success.confirmation.log_threshold);
    for score in [f64::NAN, -1., f64::INFINITY, 2.] {
        let fail = study.run(
            &0,
            &[0],
            |_, &x, _| Ok::<_, Infallible>(x),
            |_, _| Ok(score),
        );
        assert!(matches!(
            fail,
            Err(Error::Screening(arbolearn_validation::Error::OutOfRange {
                index: 0,
                episode: 0
            }))
        ));
    }
}

#[test]
fn local_moves_cover_all_controls_and_never_overdraw_limits() {
    for cap in [1, 3, 7, 16, 33, usize::MAX].map(|n| NonZeroUsize::new(n).unwrap()) {
        for draws in [1, 7, 8, 63, 101, usize::MAX].map(|n| NonZeroUsize::new(n).unwrap()) {
            assert_eq!(Updates::start(f64::NAN, draws, cap), None);
            for rate in [f64::from_bits(1), 0.1, f64::MAX] {
                let center = Updates::start(rate, draws, cap).unwrap();
                let actions = center.candidates(draws, cap);
                assert_eq!(actions.first(), Some(&center));
                for (i, a) in actions.iter().enumerate() {
                    assert!(a.rate > 0. && a.rate.is_finite());
                    assert!(
                        a.batch_size <= cap
                            && a.batch_size
                                .get()
                                .checked_mul(a.steps.get())
                                .is_some_and(|p| p <= draws.get())
                    );
                    if a.batch_size != center.batch_size {
                        assert_eq!(
                            a.steps.get() * a.batch_size.get(),
                            center.steps.get() * center.batch_size.get()
                        );
                    }
                    assert!(!actions.iter().take(i).any(|other| other == a));
                }
                assert!(actions.iter().any(|a| a.reanalyze));
                assert!(actions.iter().any(|a| !a.refresh));
                for a in center.candidates(NonZeroUsize::MIN, cap) {
                    assert_eq!((a.batch_size.get(), a.steps.get()), (1, 1));
                }
            }
        }
    }
}

#[test]
fn switching_batches_never_silently_drops_a_draw() {
    let n = NonZeroUsize::new(3).unwrap();
    let action = Updates::start(0.01, n, n).unwrap();
    assert_eq!(action.steps, n);
    for choice in action.candidates(n, n) {
        assert_eq!(choice.batch_size.get(), 1);
    }
}

#[test]
fn explicit_rows_pair_the_screen_and_reserve_fresh_confirmation_blocks() {
    let mut study = tuner(7).unwrap();
    let held: Vec<_> = (100..356).collect();
    let mut rest = held.as_slice();
    let mut calls = Vec::new();
    let trial = study
        .run_on(
            &0,
            &[1, 2, 3],
            &[0, 1, 2, 3, 4],
            &mut rest,
            |_, &slot, _| Ok::<_, Infallible>(slot),
            |&slot, &row| {
                calls.push((slot, row));
                Ok(f64::from(slot == 3))
            },
        )
        .unwrap();
    assert_eq!(trial.promoted, Some(3));
    let (screen, confirm) = calls.split_at(41);
    for candidate in 1..=3 {
        let observed = screen
            .iter()
            .filter_map(|&(slot, row)| (slot == candidate).then_some(row));
        assert!(observed.clone().next().is_some());
        assert!(observed.enumerate().all(|(i, row)| row == i as i32 % 5));
    }
    assert_eq!(confirm.len(), 2 * trial.confirmation.pairs);
    for (i, pair) in confirm.as_chunks::<2>().0.iter().enumerate() {
        let row = 100 + i as i32;
        assert_eq!(*pair, [(0, row), (3, row)]);
    }
    assert_eq!(rest, held.split_at(128).1);

    let second = study
        .run_on(
            &0,
            &[1],
            &[0],
            &mut rest,
            |_, &slot, _| Ok::<_, Infallible>(slot),
            |&slot, &row| {
                assert!(row == 0 || row >= 228);
                Ok(f64::from((slot == 1) == (row == 0)))
            },
        )
        .unwrap();
    assert_eq!(second.confirmation.stop, Stop::Decline);
    assert_eq!(second.promoted, None);
    assert!(rest.is_empty());
}

#[test]
fn failed_row_trials_retire_their_confirmation_data_unless_preflight_fails() {
    let mut study = tuner(7).unwrap();
    let rows: Vec<_> = (1..=384).collect();
    let mut rest = rows.as_slice();
    let mut run = |actions: &[i32], screen: &[i32], remaining: &mut &[i32]| {
        study.run_on(
            &0,
            actions,
            screen,
            remaining,
            |_, &candidate, _| {
                if candidate == 0 {
                    Err("fit")
                } else {
                    Ok(candidate)
                }
            },
            |_, &row| {
                if row < 0 {
                    Err("screen")
                } else if row > 0 {
                    Err("confirmation")
                } else {
                    Ok(1.)
                }
            },
        )
    };
    assert!(matches!(run(&[0], &[], &mut rest), Err(Error::Schedule(_))));
    assert!(matches!(run(&[], &[0], &mut rest), Err(Error::Schedule(_))));
    assert_eq!(rest.len(), 384);
    assert!(matches!(
        run(&[0], &[0], &mut rest),
        Err(Error::Training { .. })
    ));
    assert_eq!(rest.len(), 256);
    assert!(matches!(
        run(&[1], &[-1], &mut rest),
        Err(Error::Screening(_))
    ));
    assert_eq!(rest.len(), 128);
    assert!(matches!(
        run(&[1], &[0], &mut rest),
        Err(Error::Confirmation(_))
    ));
    assert!(rest.is_empty());
    assert!(matches!(
        run(&[1], &[0], &mut rest),
        Err(Error::Schedule(_))
    ));
}
