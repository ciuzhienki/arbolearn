//! One level of search, with either a single estimator or a separate critic.

use super::super::support::Support;
use super::*;
use arbolearn::rl::control::{Scores, ValuePolicy};

#[test]
fn owned_pair_reports_the_first_bad_row_before_any_transfer() {
    let width = 8;
    let mut scores = [1.; 24];
    scores[8] = 2.;
    scores[16] = f64::NAN;
    let mut payoffs = [3.; 24];
    // A legal loser must still be checked, even if the next selector is bad.
    payoffs[9] = f64::INFINITY;
    let mut masked = [true; 24];
    masked[0] = false;
    let mut frozen = masked;
    frozen[..8].fill(false);
    for (mask, critic, expected) in [
        (None, &payoffs[..], Error::Numerical { row: 1 }),
        (Some(&masked[..]), &payoffs, Error::Numerical { row: 1 }),
        (Some(&frozen[..]), &payoffs, Error::Root { row: 0 }),
        (None, &payoffs[..23], Error::Dimensions),
    ] {
        let readout = RootReadout {
            eligible: mask,
            ..RootReadout::new(width, &scores, Rule::Argmax).with_critic(critic)
        };
        let expected = Some(expected);
        assert_eq!(readout.values().err(), expected);
        assert_eq!(readout.targets().err(), expected);
        let mut packed = scores;
        let mut other = critic.to_vec();
        assert_eq!(
            Support::pack(width, &mut packed, Some(&mut other), None, mask).err(),
            expected
        );
        #[cfg(feature = "cuda")]
        assert_eq!(
            crate::cuda::CudaRootBatch::from_owned_pair(
                width,
                scores.to_vec(),
                critic.to_vec(),
                None,
                mask,
                0,
            )
            .err(),
            expected
        );
    }
    // Disabling the two bad slots must erase both columns at precisely those
    // positions. The legal winner and its signed payoff must survive packing.
    masked[9] = false;
    masked[16] = false;
    payoffs[8] = -0.;
    let support =
        Support::pack(width, &mut scores, Some(&mut payoffs), None, Some(&masked)).unwrap();
    assert_eq!((support.rows, support.min_eligible), (3, 7));
    for i in [0, 9, 16] {
        assert_eq!(
            (scores[i], payoffs[i]),
            (f64::NEG_INFINITY, f64::NEG_INFINITY)
        );
    }
    assert_eq!(scores[8], 2.);
    assert_eq!(payoffs[8].to_bits(), (-0.0f64).to_bits());
}

// The control API has no padding. Keep original action IDs while compacting
// legal slots, then scatter its labels back into the dense device layout.
fn labels(rows: RootReadout<'_>) -> TargetColumns {
    let width = rows.actions;
    let legal = rows.eligible.unwrap();
    let compact = |q: &[f64]| {
        q.chunks_exact(width)
            .zip(legal.chunks_exact(width))
            .map(|(values, mask)| Scores {
                player: 0,
                values: values
                    .iter()
                    .zip(mask)
                    .enumerate()
                    .filter_map(|(i, (&x, &on))| on.then_some((i, x)))
                    .collect(),
            })
            .collect::<Vec<_>>()
    };
    let obs = vec![&(); rows.scores.len() / width];
    let mut selector = ValuePolicy::new(|_: &[&()]| Ok::<_, ()>(compact(rows.scores)), rows.rule);
    let targets = match rows.critic {
        Some(y) => selector
            .with_critic(|_: &[&()]| Ok::<_, ()>(compact(y)))
            .targets(&obs)
            .unwrap(),
        None => selector.targets(&obs).unwrap(),
    };
    let mut policy = vec![0.; rows.scores.len()];
    let mut value = Vec::new();
    for (target, dst) in targets.into_iter().zip(policy.chunks_exact_mut(width)) {
        value.push(target.value.unwrap());
        for (slot, p) in target.policy {
            dst[slot] = p;
        }
    }
    TargetColumns {
        actions: width,
        policy,
        value,
    }
}

fn compare(
    mut evaluate: impl FnMut(RootReadout<'_>) -> Result<(TargetColumns, Vec<f64>), Error>,
) -> Result<(), Error> {
    let high = f64::MAX;
    let tiny = f64::from_bits(1);
    let cases = [
        [(-0., -0.), (0., 6.)],
        [(-high, -0.), (-high, 0.)],
        [(high, -high), (high, high)],
        [(0., high), (tiny, -0.)],
        [(tiny, -tiny), (-tiny, high)],
    ];
    for width in [3, 8, 9, 16, 31, 32, 33, 64, 65, 131] {
        let slots = width * cases.len();
        let mut scores = vec![f64::NAN; slots];
        let mut payoffs = vec![f64::INFINITY; slots];
        let mut mask = vec![false; slots];
        let mut counts = vec![u32::MAX; slots];
        // At widths 33 and 65 the last action has a lower lane number.
        for (row, pair) in cases.into_iter().enumerate() {
            for (slot, (x, y)) in [1, width - 1].into_iter().zip(pair) {
                let i = row * width + slot;
                scores[i] = x;
                payoffs[i] = y;
                mask[i] = true;
                counts[i] = 0;
            }
        }
        for critic in [None, Some(payoffs.as_slice())] {
            for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
                let rows = RootReadout {
                    eligible: Some(&mask),
                    visits: Some(&counts),
                    critic,
                    ..RootReadout::new(width, &scores, rule)
                };
                let want = labels(rows);
                let (full, values) = evaluate(rows)?;
                assert_eq!(full.policy, want.policy, "{width} {rule:?}");
                for output in [full.value, values] {
                    // Exactly one or two winners, all shares representable.
                    assert_eq!(output.len(), want.value.len());
                    for (i, (&x, y)) in output.iter().zip(&want.value).enumerate() {
                        assert_eq!(x.to_bits(), y.to_bits(), "{width} {rule:?} row {i}");
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn host_matches_single_and_double_control_policies() -> Result<(), Error> {
    compare(|rows| Ok((rows.targets()?, rows.values()?)))
}

#[test]
fn sparse_argmax_keeps_ties_padding_and_unqueried_root_errors() -> Result<(), Error> {
    let (width, rows) = (65, 513);
    let mut scores = vec![-1.; width * rows];
    let mut values = vec![1.; scores.len()];
    let mut legal = vec![true; scores.len()];
    for row in 0..rows {
        let base = row * width;
        let first = base + 1 + row % 2;
        legal[base] = false;
        scores[base] = f64::NAN;
        scores[first] = -0.;
        scores[base + width - 1] = 0.;
        values[base] = f64::INFINITY;
        values[first] = -0.;
        values[base + width - 1] = f64::MAX;
    }
    let ids = [512, 0, 257, 512, 257, 0, 512];
    let actions = [64, 1, 1, 0, 2, usize::MAX, 1];
    let readout = RootReadout {
        workers: 2,
        eligible: Some(&legal),
        ..RootReadout::new(width, &scores, Rule::Argmax)
    };
    for critic in [None, Some(values.as_slice())] {
        let roots = RootReadout { critic, ..readout };
        let repeated = roots.select(ids.len(), Some(&ids), |i| actions[i])?;
        let sequential = roots.select(rows, None, |_| 1)?;
        assert!(matches!(repeated.policy(), Probabilities::Gather(..)));
        assert!(matches!(sequential.policy(), Probabilities::Sequential(_)));
        for (i, p) in [0., 1., 0., 0., 1., 0., 1.].into_iter().enumerate() {
            let slot = ids[i] as usize * width + actions[i].min(width);
            assert_eq!(repeated.probability(i, slot)?, p);
        }
        assert_eq!(repeated.policy().legal(3, 512 * width, Some(&legal)), None);
        assert_eq!(
            repeated.policy().legal(0, 513 * width - 1, Some(&legal)),
            Some(0.)
        );
        for row in 0..rows {
            assert_eq!(repeated.value[row].to_bits(), (-0.0f64).to_bits());
            assert_eq!(sequential.value[row].to_bits(), (-0.0f64).to_bits());
            assert_eq!(
                sequential.probability(row, row * width + 1)?,
                f64::from(row % 2 == 0)
            );
        }
    }
    // Neither row is queried. Both workers must still validate every loser.
    for row in [41, 403] {
        values[row * width + 3] = f64::NAN;
    }
    assert_eq!(
        readout
            .with_critic(&values)
            .select(ids.len(), Some(&ids), |i| actions[i])
            .err(),
        Some(Error::Numerical { row: 41 })
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
fn cuda_matches_single_and_double_control_policies() -> Result<(), Error> {
    use crate::cuda::CudaRootBatch;
    compare(|rows| {
        let mut roots = match rows.critic {
            Some(y) => CudaRootBatch::from_owned_pair(
                rows.actions,
                rows.scores.to_vec(),
                y.to_vec(),
                rows.visits.map(<[u32]>::to_vec),
                rows.eligible,
                0,
            )?,
            None => CudaRootBatch::from_scores(
                rows.actions,
                rows.scores,
                rows.visits,
                rows.eligible,
                0,
            )?,
        };
        Ok((roots.run(rows.rule)?, roots.values(rows.rule)?))
    })
}
