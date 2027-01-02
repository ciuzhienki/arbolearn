//! Maximum selection and expectation under a separate payoff table.
//! The internal scans assume that all columns have matching lengths.

use super::{_mean::normalized, Error};
#[cfg(target_arch = "x86_64")]
mod avx;
pub(super) use arbolearn_numerics::rank;

/// Choose the first eligible maximum in slot order. Return its index and the payoff from the critic, or from the scores when the critic is absent. This is [`super::Rule::Argmax`] without a policy buffer.
///
/// # Errors
///
/// Requires matching lengths, at least one eligible slot, and finite scores and payoffs at every eligible slot, including losing actions.
pub fn masked_argmax(
    scores: &[f64],
    critic: Option<&[f64]>,
    legal: Option<&[bool]>,
) -> Result<(usize, f64), Error> {
    let n = scores.len();
    if critic.is_some_and(|q| q.len() != n) || legal.is_some_and(|m| m.len() != n) {
        return Err(Error::Dimensions);
    }
    super::_scores::selected(scores, critic, legal)
}

/// Choose the best legal branch from a stream of `(rank, score, payoff)`
/// triples. The highest score wins, then the smallest rank. If both tie, the first entry wins. Returns the winning rank and its payoff.
///
/// Use the original legal order as the rank when storage is permuted or branches arrive in another order. Scores and payoffs may come from different models. Each branch is consumed once without a scratch row.
///
/// # Errors
///
/// Requires a nonempty stream with finite scores and payoffs, including losing branches. Filter out illegal branches before calling.
///
/// ```
/// let roots = [(2, 1.0, 9.0), (0, 1.0, 3.0), (1, 0.0, 12.0)];
/// assert_eq!(arbolearn::root::ranked_argmax(roots), Ok((0, 3.0)));
/// ```
#[inline]
pub fn ranked_argmax<R: Ord>(
    branches: impl IntoIterator<Item = (R, f64, f64)>,
) -> Result<(R, f64), Error> {
    use std::cmp::Reverse;
    let entries = branches.into_iter().map(|(rank, score, payoff)| {
        if score.is_finite() && payoff.is_finite() {
            Ok((payoff, (score, Reverse(rank))))
        } else {
            Err(Error::NonFinite)
        }
    });
    let (payoff, (_, Reverse(rank))) = super::try_first_max(entries)?.ok_or(Error::NoDecision)?;
    Ok((rank, payoff))
}

pub(super) fn shared_width(width: usize, masked: bool) -> bool {
    #[cfg(not(target_arch = "x86_64"))]
    let _ = masked;
    #[cfg(target_arch = "x86_64")]
    if masked && avx::supported(width) {
        return true;
    }
    matches!(width, 8 | 16)
}

pub(super) fn first(scores: &[f64], critic: &[f64], legal: &[bool]) -> Result<(usize, f64), Error> {
    #[cfg(target_arch = "x86_64")]
    if scores.len() >= 33 && std::is_x86_feature_detected!("avx2") {
        return super::masked_argmax_by(scores, critic, legal, |&x, &y, &on| (x, y, on));
    }
    let slot = if let Some(mask) = winner_mask(scores, critic, Some(legal)) {
        mask?.trailing_zeros() as usize
    } else {
        scan::<false>(scores, critic, Some(legal))?.0
    };
    Ok((slot, *critic.get(slot).ok_or(Error::Dimensions)?))
}

pub(super) fn shared(
    scores: &[f64],
    critic: &[f64],
    legal: Option<&[bool]>,
    policy: Option<&mut [f64]>,
) -> Result<f64, Error> {
    #[cfg(target_arch = "x86_64")]
    if let Some(flags) = legal
        && avx::supported(scores.len())
    {
        return avx::shared(scores, critic, flags, policy);
    }
    if let Some(packed) = winner_mask(scores, critic, legal) {
        return read_words(&[packed?], critic, policy);
    }
    let (first, count) = scan::<true>(scores, critic, legal)?;
    if count == 1 {
        return single(first, critic, policy);
    }
    // Keep the original slot order, including for the fallback used when the products overflow or are too small to represent individually.
    let high = *scores.get(first).ok_or(Error::Dimensions)?;
    let weight = 1. / count as f64;
    let tied = |(i, x): (usize, &f64)| *x == high && legal.is_none_or(|m| m.get(i) == Some(&true));
    let winners = scores.iter().enumerate().map(tied);
    if let Some(p) = policy {
        for (w, keep) in p.iter_mut().zip(winners.clone()) {
            *w = if keep { weight } else { 0. };
        }
    }
    Ok(normalized(
        winners
            .zip(critic)
            .filter_map(|(keep, &v)| keep.then_some((weight, v))),
        1.,
        critic.len(),
    ))
}

#[inline]
fn single(slot: usize, critic: &[f64], policy: Option<&mut [f64]>) -> Result<f64, Error> {
    if let Some(p) = policy {
        p.fill(0.);
        *p.get_mut(slot).ok_or(Error::Dimensions)? = 1.;
    }
    critic.get(slot).copied().ok_or(Error::Dimensions)
}

// Both the scalar and SIMD scans set bits only for eligible winning slots. Visit them in slot order, keeping the full row width for the same cancellation check as a dense policy or a retained root.
#[inline]
#[allow(clippy::indexing_slicing)]
fn read_words(words: &[u64], critic: &[f64], policy: Option<&mut [f64]>) -> Result<f64, Error> {
    let mut hits = words.iter().enumerate().filter(|(_, word)| **word != 0);
    let (block, &first) = hits.next().ok_or(Error::NoDecision)?;
    if first.is_power_of_two() && hits.next().is_none() {
        return single(block * 64 + first.trailing_zeros() as usize, critic, policy);
    }
    let count: u32 = words.iter().map(|x| x.count_ones()).sum();
    let weight = 1. / f64::from(count);
    let winners = words.iter().enumerate().flat_map(|(block, &word)| {
        let mut mask = word;
        std::iter::from_fn(move || {
            if mask == 0 {
                return None;
            }
            let slot = block * 64 + mask.trailing_zeros() as usize;
            mask &= mask - 1;
            Some(slot)
        })
    });
    if let Some(out) = policy {
        out.fill(0.);
        for slot in winners.clone() {
            out[slot] = weight;
        }
    }
    Ok(normalized(
        winners.map(|slot| (weight, critic[slot])),
        1.,
        critic.len(),
    ))
}

// A word can represent all winning slots for short rows. Apply the mask once, including the padding at the end of the fixed-size scratch array.
// The validated maximum is finite, so no padding bit can become a winner.
#[inline]
fn winner_mask(
    scores: &[f64],
    critic: &[f64],
    legal: Option<&[bool]>,
) -> Option<Result<u64, Error>> {
    #[inline(always)]
    fn pick<const N: usize>(
        scores: &[f64],
        critic: &[f64],
        legal: Option<&[bool]>,
    ) -> Result<u64, Error> {
        let flags = legal.unwrap_or(&[true; N]);
        let mut q = [f64::NEG_INFINITY; N];
        let mut valid = true;
        for (((dst, &x), &y), &on) in q.iter_mut().zip(scores).zip(critic).zip(flags) {
            valid &= !on | (x.is_finite() & y.is_finite());
            *dst = std::hint::select_unpredictable(on, x, f64::NEG_INFINITY);
        }
        if !valid {
            return Err(Error::NonFinite);
        }
        let top = super::best(&q);
        if top == f64::NEG_INFINITY {
            return Err(Error::NoDecision);
        }
        let mut winners = 0;
        for (i, &x) in q.iter().enumerate() {
            winners |= u64::from(x == top) << i;
        }
        Ok(winners)
    }

    Some(match scores.len() {
        ..=4 => pick::<4>(scores, critic, legal),
        5..=8 => pick::<8>(scores, critic, legal),
        9..=16 => pick::<16>(scores, critic, legal),
        17..=32 => pick::<32>(scores, critic, legal),
        33..=64 => pick::<64>(scores, critic, legal),
        _ => return None,
    })
}

// Compare original indices when reducing equal maxima. A lower lane can win in a later block. Disabled slots and signed zero follow scalar order.
#[allow(clippy::indexing_slicing)]
fn scan<const SHARE: bool>(
    scores: &[f64],
    critic: &[f64],
    legal: Option<&[bool]>,
) -> Result<(usize, usize), Error> {
    const N: usize = 8;
    let (xs, tail) = scores.as_chunks::<N>();
    let (ys, last) = critic.as_chunks::<N>();
    let (mut flags, rest) = legal.map_or((None, None), |m| {
        let (rows, rest) = m.as_chunks::<N>();
        (Some(rows.iter()), Some(rest))
    });
    let mut peak = [f64::NEG_INFINITY; N];
    let mut indices = [usize::MAX; N];
    let mut valid = [true; N];
    let mut counts = [0usize; N];
    for (b, (row, payoffs)) in xs.iter().zip(ys).enumerate() {
        let mask = flags
            .as_mut()
            .and_then(Iterator::next)
            .unwrap_or(&[true; N]);
        for lane in 0..N {
            let on = mask[lane];
            let x = row[lane];
            valid[lane] &= !on | (x.is_finite() & payoffs[lane].is_finite());
            let better = on & (x > peak[lane]);
            if SHARE {
                let equal = on & (x == peak[lane]);
                counts[lane] = if better {
                    1
                } else {
                    counts[lane] + usize::from(equal)
                };
            }
            if better {
                peak[lane] = x;
                indices[lane] = b;
            }
        }
    }
    if !valid.into_iter().all(|x| x) {
        return Err(Error::NonFinite);
    }
    let mut top = super::best(&peak);
    let mut first = usize::MAX;
    let mut count = 0;
    for lane in 0..N {
        if peak[lane] == top && indices[lane] != usize::MAX {
            first = first.min(indices[lane] * N + lane);
            count += counts[lane];
        }
    }
    for (j, (&x, &y)) in tail.iter().zip(last).enumerate() {
        if rest.is_none_or(|r| r.get(j) == Some(&true)) {
            if !x.is_finite() || !y.is_finite() {
                return Err(Error::NonFinite);
            }
            if x > top {
                top = x;
                first = xs.len() * N + j;
                count = 1;
            } else if SHARE && x == top {
                count += 1;
            }
        }
    }
    if first == usize::MAX {
        Err(Error::NoDecision)
    } else {
        Ok((first, count))
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing)]
mod tests {
    use super::*;
    use crate::root::{Rule, policy_mean};

    #[test]
    fn equal_winners_keep_original_order_and_normalize_like_dense_rules() {
        for n in (1..=20).chain([31, 32, 33, 63, 64, 65, 127, 128, 129, 256, 539, 1024, 1025]) {
            for shift in 0..17 {
                let mask: Vec<_> = (0..n).map(|i| (i + shift) % 7 != 4).collect();
                let q: Vec<_> = (0..n)
                    .map(|i| match (i + shift) % 17 {
                        0 | 8 => 0.,
                        2 => -0.,
                        _ => -1. - (i % 3) as f64,
                    })
                    .collect();
                for legal in [None, Some(mask.as_slice())] {
                    let active = |i| legal.is_none_or(|m| m.get(i) == Some(&true));
                    let payoffs: Vec<_> = (0..n)
                        .map(|i| match (active(i), i % 9) {
                            (false, _) => f64::NAN,
                            (_, 0) => f64::MAX,
                            (_, 1) => -f64::MAX,
                            (_, 2) => f64::from_bits(1),
                            _ => i as f64,
                        })
                        .collect();
                    for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
                        // Independent ordinary policy normalization and mixing.
                        let mut expected: Vec<_> = q
                            .iter()
                            .enumerate()
                            .map(|(i, &x)| if active(i) { x } else { f64::NEG_INFINITY })
                            .collect();
                        let reference = rule
                            .normalize(&mut expected, (0..n).filter(|&i| active(i)).count())
                            .map(|()| {
                                policy_mean(expected.iter().copied().zip(payoffs.iter().copied()))
                            });
                        let mut out = vec![f64::NAN; n];
                        let value = rule.write_targets_with(&q, &payoffs, None, legal, &mut out);
                        assert_eq!(value.map(f64::to_bits), reference.map(f64::to_bits));
                        assert_eq!(value, rule.expected_masked(&q, Some(&payoffs), None, legal));
                        if value.is_ok() {
                            assert_eq!(out, expected);
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_width_scratch_counts_each_winner_once_and_never_selects_padding() {
        for n in 2..=64 {
            let mut q = vec![1.; n];
            let mut y = vec![0.; n];
            let mut flags = vec![true; n];
            for i in 0..n {
                flags[i] = i % 3 != 0;
                if !flags[i] {
                    q[i] = f64::NAN;
                }
                y[i] = i as f64;
            }
            let expected = (0..n).filter(|&i| flags[i]).fold(0u64, |m, i| m | (1 << i));
            assert_eq!(winner_mask(&q, &y, Some(&flags)), Some(Ok(expected)));
            q[n - 1] = 3.;
            flags[n - 1] = true;
            assert_eq!(winner_mask(&q, &y, Some(&flags)), Some(Ok(1 << (n - 1))));
            y[n - 1] = f64::INFINITY;
            assert_eq!(
                winner_mask(&q, &y, Some(&flags)),
                Some(Err(Error::NonFinite))
            );
        }
    }

    #[test]
    fn every_lane_checks_enabled_nonfinite_scores_and_preserves_extremes() {
        use crate::root::masked_maximum_by;
        let read = |&x: &f64, &m: &u8| (x, m != 0);
        for len in [7, 8, 9, 15, 16, 17, 127] {
            let mut scores = vec![-f64::MAX; len];
            let mut mask = vec![1; len];
            for i in 0..len {
                for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
                    scores[i] = invalid;
                    assert_eq!(
                        masked_maximum_by(&scores, &mask, read),
                        Err(Error::NonFinite)
                    );
                    mask[i] = 0;
                    assert_eq!(masked_maximum_by(&scores, &mask, read), Ok(-f64::MAX));
                    mask[i] = 128;
                }
                scores[i] = -f64::MAX;
            }
        }
    }

    #[test]
    fn mixed_formats_keep_the_same_legal_maximum_and_validate_even_losers() {
        let mut scores = [f32::NEG_INFINITY; 17];
        let mut mask = [0u8; 17];
        let read = |&x: &f32, &m: &u8| (f64::from(x), m != 0);
        use crate::root::masked_maximum_by;
        assert_eq!(
            masked_maximum_by(&scores, &mask[1..], read),
            Err(Error::Dimensions)
        );
        assert_eq!(
            masked_maximum_by(&scores, &mask, read),
            Err(Error::NoDecision)
        );
        for i in [1, 8, 16] {
            scores[i] = if i == 1 { -0. } else { 0. };
            mask[i] = 223;
        }
        assert!(
            masked_maximum_by(&scores, &mask, read)
                .unwrap()
                .is_sign_negative()
        );
        mask[15] = 1;
        assert_eq!(
            masked_maximum_by(&scores, &mask, read),
            Err(Error::NonFinite)
        );
        scores[15] = 4.;
        assert_eq!(masked_maximum_by(&scores, &mask, read), Ok(4.));
    }

    #[test]
    fn losers_need_finite_critic_and_score_even_at_a_block_boundary() {
        let mut q = [-2.; 18];
        q[0] = 7.;
        for i in [1, 7, 8, 15, 16, 17] {
            let mut bad = q;
            bad[i] = f64::NEG_INFINITY;
            let mut mask = [true; 18];
            mask[i] = false;
            for rule in [Rule::Argmax, Rule::GREEDY, Rule::Elite(1)] {
                for (x, y) in [(&q, &bad), (&bad, &q)] {
                    assert_eq!(rule.expected_with(x, y), Err(Error::NonFinite));
                    assert_eq!(rule.expected_masked(x, Some(y), None, Some(&mask)), Ok(7.));
                }
            }
        }
    }
}

#[test]
fn first_maximum_reports_the_original_slot_and_critic() {
    let x = [f64::NAN, -0., 0., -2.];
    let m = [false, true, true, true];
    let y = [f64::INFINITY, 3., 7., -2.];
    assert_eq!(masked_argmax(&x, Some(&y), Some(&m)), Ok((1, 3.)));
    assert_eq!(masked_argmax(&x, Some(&y), None), Err(Error::NonFinite));
    assert_eq!(
        masked_argmax(&x, Some(&[]), Some(&m)),
        Err(Error::Dimensions)
    );
    assert_eq!(masked_argmax(&x, None, Some(&[])), Err(Error::Dimensions));
    assert_eq!(masked_argmax(&[], None, None), Err(Error::NoDecision));
}

#[test]
fn streamed_argmax_is_a_single_pass_over_legal_ranks() {
    let branches = [(11, -0.0, 8.), (7, -3., 22.), (1, 0., -0.), (1, 0., 1.)];
    let (rank, value) = ranked_argmax(branches).unwrap();
    assert_eq!(rank, 1);
    assert_eq!(value.to_bits(), (-0.0f64).to_bits());
    assert_eq!(ranked_argmax::<usize>([]), Err(Error::NoDecision));
    for bad in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
        for entry in [(0, -2., bad), (0, bad, 3.)] {
            assert_eq!(
                ranked_argmax(branches.into_iter().chain([entry])),
                Err(Error::NonFinite)
            );
        }
    }
}
