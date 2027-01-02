use arbolearn_validation::{Error, PairedGate, Stop};
use std::{collections::HashSet, num::NonZeroUsize};

type TestResult = Result<(), Box<dyn std::error::Error>>;

#[test]
fn later_challenges_reuse_and_extend_the_incumbents_prefix() -> TestResult {
    let gate = PairedGate::new(-1.0..=1., 0.05)?;
    let mut prefix = Vec::new();
    let mut seen = HashSet::new();
    let mut next = [0; 4];
    let result = gate.race(
        0..4usize,
        71,
        NonZeroUsize::new(128).unwrap(),
        |&k, start| {
            let i = next[k];
            next[k] += 1;
            assert!(seen.insert((k, i)));
            if i == prefix.len() {
                prefix.push(start.clone());
            }
            assert_eq!(start, &prefix[i]);
            Ok::<_, ()>([-1., 1., -1., 1.][k])
        },
    )?;
    assert_eq!(result.choice, 1);
    assert_eq!(result.episodes, next);
    let path: Vec<_> = result
        .contests
        .iter()
        .map(|c| (c.incumbent, c.stop))
        .collect();
    assert_eq!(
        path,
        [
            (0, Stop::Promote),
            (1, Stop::Decline),
            (1, Stop::InsufficientBudget)
        ]
    );
    assert!(next[0] < next[1] && next[1] == next[3] && next[3] < 128);
    assert_eq!(next[2], next[0]);
    Ok(())
}

#[test]
fn sampling_stops_at_a_crossing_even_when_later_observations_would_reverse_it() -> TestResult {
    let mut pair = 0;
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    let run = gate.race([0, 1], 1, NonZeroUsize::new(128).unwrap(), |&k, _| {
        let first = pair < 12;
        pair += k;
        Ok::<_, ()>(f64::from((k == 1) == first))
    })?;
    assert_eq!(run.choice, 1);
    assert_eq!(pair, run.contests[0].pairs);
    assert!(pair <= 12);
    Ok(())
}

#[test]
fn a_known_insufficient_budget_needs_no_evaluations() -> TestResult {
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    let no_trials = |_: &usize, _: &arbolearn::rl::EpisodeStart| Err("unexpected trial");
    assert_eq!(
        gate.race(0..0, 1, NonZeroUsize::MIN, no_trials),
        Err(Error::Empty)
    );
    for n in [1, 3] {
        let result = gate.race(0..n, 1, NonZeroUsize::MIN, no_trials)?;
        assert_eq!(result.index, 0);
        assert_eq!(result.episodes, vec![0; n]);
        assert!(
            result
                .contests
                .iter()
                .all(|c| c.pairs == 0 && c.stop == Stop::InsufficientBudget)
        );
    }
    let gate = gate.with_margin(0.99)?;
    assert_eq!(
        gate.race(0..2, 1, NonZeroUsize::new(100).unwrap(), no_trials)?
            .choice,
        0
    );
    Ok(())
}

#[test]
fn a_last_pair_promotion_survives_roundoff_in_the_budget_forecast() -> TestResult {
    const N: usize = 19_968;
    let gate = PairedGate::new(0.0..=1., 0.05)?.with_margin(0.999_456_551_233_053_9)?;
    let run = |rows: &[()]| gate.race_on([0., 1.], rows, |&score, _| Ok::<_, ()>(score));

    // With one fewer pair even perfect gains fall short. At N the sequential
    // sum clears the threshold by less than 1e-12. Multiplying the remaining
    // gains in one step used to prune this path midway through the race.
    let short = run(&[(); N - 1])?;
    assert_eq!(short.episodes, [0, 0]);
    let full = run(&[(); N])?;
    assert_eq!(full.episodes, [N, N]);
    assert_eq!(full.index, 1);
    Ok(())
}

#[test]
fn a_failed_call_or_invalid_score_aborts_without_returning_a_partial_choice() -> TestResult {
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    let n = NonZeroUsize::new(128).unwrap();
    for x in [-1., 2., f64::NAN, f64::INFINITY] {
        let result = gate.race([0., 1., x], 4, n, |&value, _| Ok::<_, ()>(value));
        assert_eq!(
            result,
            Err(Error::OutOfRange {
                index: 2,
                episode: 0
            })
        );
    }
    let result = gate.race([0, 1], 4, n, |_, _| Err("failure"));
    assert_eq!(
        result,
        Err(Error::Evaluation {
            index: 0,
            error: "failure"
        })
    );
    Ok(())
}

#[test]
fn exhaustive_fair_coin_prefixes_respect_the_false_promotion_budget() -> TestResult {
    let gate = PairedGate::new(0.0..=1., 0.1)?;
    let horizon = 12;
    let mut adopted = 0;
    let total = 1_usize << horizon;
    for path in 0..total {
        let mut i = 0;
        let winner = gate.race(
            0..2usize,
            3,
            NonZeroUsize::new(horizon).unwrap(),
            |&k, _| {
                let bit = (path >> i) & 1;
                i += k;
                Ok::<_, ()>(f64::from(k == bit))
            },
        )?;
        adopted += winner.index;
    }
    assert!(adopted > 0 && 10 * adopted <= total);
    Ok(())
}

#[test]
fn a_tie_at_the_last_possible_pair_keeps_the_incumbent() -> TestResult {
    // One maximal gain could cross this threshold. An observed tie does not.
    let result = PairedGate::new(0.0..=1., 0.9)?
        .race([8, 32], 17, NonZeroUsize::MIN, |_, _| Ok::<_, ()>(0.5))?;
    assert_eq!(result.choice, 8);
    assert_eq!(result.episodes, [1, 1]);
    assert_eq!(result.contests[0].stop, Stop::Exhausted);
    assert_eq!(result.contests[0].log_evidence, 0.);
    Ok(())
}

#[test]
fn score_rows_share_the_stream_test_and_all_budget_ceilings() -> TestResult {
    let gate = PairedGate::new(-1.0..=1., 0.05)?;
    let rows: Vec<_> = (0..128)
        .map(|i| [-1., 0., -1., if i % 4 == 0 { 0. } else { 1. }])
        .collect();
    let mut touched = HashSet::new();
    let on_rows = gate.race_on(0..4, &rows, |&k, row| {
        assert!(touched.insert((k, std::ptr::from_ref(row))));
        Ok::<_, ()>(row[k])
    })?;
    let mut next = [0; 4];
    let replay = gate.race(0..4, 11, NonZeroUsize::new(rows.len()).unwrap(), |&k, _| {
        let i = next[k];
        next[k] += 1;
        Ok::<_, ()>(rows[i][k])
    })?;
    assert_eq!(on_rows, replay);
    assert_eq!(on_rows.incumbents().collect::<Vec<_>>(), [0, 1, 1, 3]);
    assert_eq!(on_rows.index, 3);
    assert_eq!(on_rows.episodes, next);
    Ok(())
}

#[test]
fn row_calibration_validates_observed_scores_and_needs_a_split() -> TestResult {
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    assert_eq!(
        gate.race_on([1, 2], &[] as &[f64], |_, _| Ok::<_, ()>(0.)),
        Err(Error::Empty)
    );
    let rows = vec![f64::NAN; 64];
    assert_eq!(
        gate.race_on([1, 2], &rows, |_, &x| Ok::<_, ()>(x)),
        Err(Error::OutOfRange {
            index: 0,
            episode: 0
        })
    );
    let choice = gate.race_on([41], &rows, |_, _| Err("unexpected evaluation"))?;
    assert_eq!(choice.choice, 41);
    assert_eq!(choice.incumbents().collect::<Vec<_>>(), [0]);
    Ok(())
}

#[test]
fn the_last_winner_extends_a_cached_prefix_and_reports_every_pair() -> TestResult {
    let gate = PairedGate::new(0.0..=1., 0.05)?;
    let rows = (0..128_usize).collect::<Vec<_>>();
    let mut counts = [0_usize; 3];
    let run = gate.race_on(0..3_usize, &rows, |&slot, &row| {
        let count = counts.get_mut(slot).ok_or(())?;
        assert_eq!(*count, row);
        *count += 1;
        Ok::<_, ()>(match slot {
            0 => 0.,
            1 => 0.75,
            _ => 1.,
        })
    })?;
    let [initial, middle, last] = counts;
    assert_eq!(run.episodes, counts);
    assert_eq!(run.choice, 2);
    assert!(initial > 0 && middle > initial);
    assert_eq!(middle, last);
    assert!(run.contests.iter().map(|c| c.pairs).eq([initial, last]));
    let pairs = run.contests.iter().map(|c| c.pairs).sum::<usize>();
    assert_eq!(run.episodes.iter().sum::<usize>(), 2 * pairs - initial);
    Ok(())
}
