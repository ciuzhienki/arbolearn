//! Collect sets of tied actions in words after the common masked maximum.
//! This avoids carrying a count and a first index through each comparison.

use crate::root::{_masked::paired_peak, Error};
use std::arch::x86_64::*;

const WORDS: usize = 16;

#[inline]
pub(super) fn supported(width: usize) -> bool {
    (33..=64 * WORDS).contains(&width)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("popcnt")
}

// Keep the short loop independent of the relatively large exceptional
// summation path. Most blocks of eight have no candidate for a maximum.
#[target_feature(enable = "avx2")]
fn gather(scores: &[f64], legal: &[bool], peak: f64, words: &mut [u64; WORDS]) {
    let top = _mm256_set1_pd(peak);
    let (blocks, tail) = scores.as_chunks::<8>();
    let (flags, last) = legal.as_chunks::<8>();
    for (i, (row, mask)) in blocks.iter().zip(flags).enumerate() {
        // SAFETY: Each array has eight scores, and neither load needs alignment.
        let (a, b) = unsafe {
            (
                _mm256_loadu_pd(row.as_ptr()),
                _mm256_loadu_pd(row.as_ptr().add(4)),
            )
        };
        let a = _mm256_cmp_pd::<_CMP_EQ_OQ>(a, top);
        let b = _mm256_cmp_pd::<_CMP_EQ_OQ>(b, top);
        if _mm256_testz_pd(_mm256_or_pd(a, b), _mm256_set1_pd(-0.)) == 0 {
            let hits = _mm256_movemask_pd(a) | (_mm256_movemask_pd(b) << 4);
            // Each byte contributes its low bit to a distinct bit of the top byte.
            let enabled =
                u64::from_le_bytes(mask.map(u8::from)).wrapping_mul(0x0102_0408_1020_4080) >> 56;
            if let Some(word) = words.get_mut(i / 8) {
                *word |= (enabled & hits as u64) << (8 * (i % 8));
            }
        }
    }
    if let Some(word) = words.get_mut(blocks.len() / 8) {
        for (j, (&x, &on)) in tail.iter().zip(last).enumerate() {
            *word |= u64::from(on & (x == peak)) << (8 * (blocks.len() % 8) + j);
        }
    }
}

pub(super) fn shared(
    scores: &[f64],
    critic: &[f64],
    legal: &[bool],
    policy: Option<&mut [f64]>,
) -> Result<f64, Error> {
    debug_assert!(supported(scores.len()));
    let peak = paired_peak(scores, critic, legal, |&x, &y, &on| (x, y, on))?;
    let mut words = [0; WORDS];
    // SAFETY: The caller checks AVX2 for the fast path.
    unsafe { gather(scores, legal, peak, &mut words) };
    let active = words
        .get(..scores.len().div_ceil(64))
        .ok_or(Error::Dimensions)?;
    super::read_words(active, critic, policy)
}

#[test]
fn every_mask_and_invalid_payoff_in_unaligned_words() {
    use super::super::{Rule, policy_mean};
    if !supported(71) {
        return;
    }
    let scores = [2.; 71];
    let mut policy = [0.; 71];
    let mut values = [f64::NAN; 71];
    let mut flags = [false; 71];
    for pattern in 1..=255 {
        for i in 0..71 {
            flags[i] = (pattern >> (i % 8)) & 1 == 1;
            values[i] = if flags[i] { i as f64 } else { f64::NAN };
        }
        let n = flags.iter().filter(|&&x| x).count();
        let expected = policy_mean(
            values
                .iter()
                .zip(flags)
                .filter_map(|(&q, on)| on.then_some((1. / n as f64, q))),
        );
        let got = Rule::GREEDY
            .write_targets_with(&scores, &values, None, Some(&flags), &mut policy)
            .unwrap();
        assert_eq!(got, expected);
        for (p, on) in policy.iter().zip(flags) {
            assert_eq!(*p, if on { 1. / n as f64 } else { 0. });
        }
    }
    for i in 0..71 {
        let mut invalid = values;
        invalid[i] = f64::INFINITY;
        let mut loser = scores;
        loser[i] = -1.;
        assert_eq!(
            Rule::GREEDY.expected_masked(&loser, Some(&invalid), None, Some(&flags)),
            Err(Error::NonFinite)
        );
    }
}
