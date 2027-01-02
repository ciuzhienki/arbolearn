//! A double-precision exponential using AVX2 or NEON for wide CPU action rows.
//! All validation failures and extreme arguments fall back to the shared scalar rule.

use crate::kernel::rank::exact_inverse;
#[cfg(target_arch = "x86_64")]
mod avx;

fn supported() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        std::is_x86_feature_detected!("avx2")
    }
    #[cfg(target_arch = "aarch64")]
    {
        cfg!(target_feature = "neon")
    }
}

pub(super) fn try_row(
    q: &[f64],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    t: f64,
    out: &mut [f64],
) -> Option<f64> {
    if q.len() < 8 || !(t > 0. && t.is_finite()) || !supported() {
        return None;
    }
    #[cfg(target_arch = "x86_64")]
    // SAFETY: Runtime detection covers the only enabled extension. All memory accesses use safe slices.
    unsafe {
        accelerated(q, critic, mask, t, out)
    }
    #[cfg(target_arch = "aarch64")]
    wide(q, critic, mask, t, out)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn accelerated(
    q: &[f64],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    t: f64,
    out: &mut [f64],
) -> Option<f64> {
    wide(q, critic, mask, t, out)
}

#[inline(always)]
pub(super) fn wide(
    q: &[f64],
    critic: Option<&[f64]>,
    mask: Option<&[bool]>,
    t: f64,
    out: &mut [f64],
) -> Option<f64> {
    let (blocks, tail) = out.as_chunks_mut::<8>();
    let (low, peak) = bounds(q, mask, blocks, tail)?;
    // Keep the exponent normal. A masked score never reaches the range reduction.
    if !peak.is_finite() || (low - peak) / t < -700. {
        return None;
    }
    if low == peak && critic.is_none() {
        // Vector extrema can choose either signed zero. Preserve the sign
        // of the first supported action just like the common reduction.
        let mut supported = out.iter().copied().filter(|&x| x == peak);
        let first = supported.next()?;
        let n = 1 + supported.count();
        let probability = 1. / n as f64;
        for x in out {
            *x = if *x == peak { probability } else { 0. };
        }
        return Some(first);
    }
    // Even a well-conditioned softmax can round every weighted return to zero.
    // The common scalar reduction rescales just these exceptional rows.
    if crate::kernel::rank::tiny(peak.abs().max(low.abs())) {
        return None;
    }
    let mut sums = [0.; 8];
    #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
    // SAFETY: This block is compiled only when NEON is enabled.
    unsafe {
        match exact_inverse(t) {
            Some(inv) => neon::accumulate::<true>(blocks, peak, &mut sums, inv),
            None => neon::accumulate::<false>(blocks, peak, &mut sums, t),
        }
    }
    #[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
    {
        #[cfg(target_arch = "x86_64")]
        let fused = avx::accumulate(blocks, peak, &mut sums, t);
        #[cfg(not(target_arch = "x86_64"))]
        let fused = false;
        if !fused {
            if let Some(inverse) = exact_inverse(t) {
                accumulate(blocks, peak, &mut sums, |d| d * inverse);
            } else {
                accumulate(blocks, peak, &mut sums, |d| d / t);
            }
        }
    }
    let mut total = sums.iter().sum::<f64>();
    for x in tail {
        *x = if *x == f64::NEG_INFINITY {
            0.
        } else {
            exp((*x - peak) / t)
        };
        total += *x;
    }
    let scale = total.recip();
    // Read each probability once for both normalization and the expected return.
    let mut parts = [0.; 8];
    let mut magnitude = [0.; 8];
    let (ps, p_tail) = out.as_chunks_mut::<8>();
    let (qs, q_tail) = critic.unwrap_or(q).as_chunks::<8>();
    #[cfg(target_arch = "x86_64")]
    let accelerated = std::is_x86_feature_detected!("avx2");
    #[cfg(not(target_arch = "x86_64"))]
    let accelerated = false;
    #[cfg(target_arch = "x86_64")]
    if accelerated {
        // SAFETY: AVX2 is available and both inputs use complete blocks.
        unsafe { avx::normalize(qs, ps, scale, &mut parts, &mut magnitude) }
    }
    if !accelerated {
        for (p, q) in ps.iter_mut().zip(qs) {
            for (((w, &x), part), total) in p.iter_mut().zip(q).zip(&mut parts).zip(&mut magnitude)
            {
                // Before normalization only masked slots have zero weight.
                let x = std::hint::select_unpredictable(*w != 0., x, 0.);
                *w *= scale;
                let term = *w * x;
                *part += term;
                *total += term.abs();
            }
        }
    }
    let mut value = parts.iter().sum::<f64>();
    let mut norm = magnitude.iter().sum::<f64>();
    for (w, &x) in p_tail.iter_mut().zip(q_tail) {
        let x = if *w != 0. { x } else { 0. };
        *w *= scale;
        let term = *w * x;
        value += term;
        norm += term.abs();
    }
    // Overflow and nonfinite critic values at live slots use the scalar path.
    if !value.is_finite() {
        return None;
    }
    if let Some(critic) = critic {
        let mut live = out.iter().zip(critic).filter(|(w, _)| **w > 0.);
        let (_, &first) = live.next()?;
        if live.all(|(_, &x)| x == first) {
            return Some(first);
        }
    }
    // Different lane orders can reverse the sign of a nearly cancelled dot.
    // Retry with the common rule, including its exact product reduction.
    if value.abs() <= norm * ((q.len() as f64 + 32.) * f64::EPSILON)
        || crate::kernel::rank::tiny(value.abs())
        || crate::kernel::rank::extreme(norm)
    {
        return None;
    }
    Some(value)
}

#[inline(always)]
pub(super) fn bounds(
    q: &[f64],
    mask: Option<&[bool]>,
    blocks: &mut [[f64; 8]],
    tail: &mut [f64],
) -> Option<(f64, f64)> {
    let (source, rest) = q.as_chunks::<8>();
    let (mut low, mut peak) = if let Some(flags) = mask {
        let (eligible, last) = flags.as_chunks::<8>();
        let limits = extrema(source, Some(eligible), blocks)?;
        for ((dst, &x), &live) in tail.iter_mut().zip(rest).zip(last) {
            if live && !x.is_finite() {
                return None;
            }
            *dst = if live { x } else { f64::NEG_INFINITY };
        }
        limits
    } else {
        if !rest.iter().all(|v| v.is_finite()) {
            return None;
        }
        tail.copy_from_slice(rest);
        extrema(source, None, blocks)?
    };
    for &x in tail.iter() {
        if x != f64::NEG_INFINITY {
            low = low.min(x);
            peak = peak.max(x);
        }
    }
    Some((low, peak))
}

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
mod neon;
#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use neon::extrema;

// Validate, apply padding and find both extrema in a single pass.
// Every indexed lane belongs to an eight-element array and ranges over 0..8.
#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[allow(clippy::indexing_slicing)]
#[inline(always)]
fn extrema(
    source: &[[f64; 8]],
    mask: Option<&[[bool; 8]]>,
    blocks: &mut [[f64; 8]],
) -> Option<(f64, f64)> {
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        // SAFETY: The scan uses only AVX2 and full chunks of the input.
        return unsafe { avx::extrema(source, mask, blocks) };
    }
    let mut peak = [f64::NEG_INFINITY; 8];
    let mut low = [f64::INFINITY; 8];
    let mut valid = [true; 8];
    if let Some(eligible) = mask {
        for ((dst, src), live) in blocks.iter_mut().zip(source).zip(eligible) {
            for j in 0..8 {
                let x = src[j];
                valid[j] &= !live[j] | x.is_finite();
                let p = if live[j] { x } else { f64::NEG_INFINITY };
                let l = if live[j] { x } else { f64::INFINITY };
                dst[j] = p;
                if p > peak[j] {
                    peak[j] = p;
                }
                if l < low[j] {
                    low[j] = l;
                }
            }
        }
    } else {
        for (dst, src) in blocks.iter_mut().zip(source) {
            for j in 0..8 {
                let x = src[j];
                valid[j] &= x.is_finite();
                dst[j] = x;
                if x > peak[j] {
                    peak[j] = x;
                }
                if x < low[j] {
                    low[j] = x;
                }
            }
        }
    }
    if !valid.into_iter().all(|v| v) {
        return None;
    }
    Some((
        low.into_iter().fold(f64::INFINITY, f64::min),
        peak.into_iter().fold(f64::NEG_INFINITY, f64::max),
    ))
}

#[cfg(not(all(target_arch = "aarch64", target_feature = "neon")))]
#[inline(always)]
fn accumulate(blocks: &mut [[f64; 8]], peak: f64, sums: &mut [f64; 8], scale: impl Fn(f64) -> f64) {
    for block in blocks {
        for (x, sum) in block.iter_mut().zip(&mut *sums) {
            let live = *x != f64::NEG_INFINITY;
            let arg = if live { scale(*x - peak) } else { 0. };
            *x = if live { exp(arg) } else { 0. };
            *sum += *x;
        }
    }
}

// For x in [-700, 0], write x = k ln(2) + r with |r| <= ln(2)/2 up to rounding. The high part of ln(2) has enough trailing zeros for k*high to be exact. The degree-13 Taylor remainder is bounded by exp(0.347) * 0.347^14 / 14! < 7e-18. Floating-point rounding dominates it.
#[inline(always)]
fn exp(x: f64) -> f64 {
    // Adding the bias rounds to a nearby integer. Its low bits encode k modulo 4096, giving the exponent of 2^k after adding the exponent bias.
    const BIAS: f64 = 6_755_399_441_055_744.;
    let biased = x * std::f64::consts::LOG2_E + BIAS;
    let k = biased - BIAS;
    let scale = f64::from_bits((biased.to_bits() << 52).wrapping_add(1f64.to_bits()));
    let r = (x - k * 0.693_147_180_369_123_8) - k * 1.908_214_929_270_587_7e-10;
    let a = r * r;
    // Split even and odd powers to shorten the dependency chain.
    let even = 1. / 3_628_800. + a * (1. / 479_001_600.);
    let even = 1. / 720. + a * (1. / 40_320. + a * even);
    let even = 0.5 + a * (1. / 24. + a * even);
    let odd = 1. / 39_916_800. + a * (1. / 6_227_020_800.);
    let odd = 1. / 5_040. + a * (1. / 362_880. + a * odd);
    let odd = 1. / 6. + a * (1. / 120. + a * odd);
    scale * (1. + (r + a * (even + r * odd)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::TargetColumns;
    use arbolearn::{rng::Rng, root::Rule};

    #[test]
    fn only_exact_normal_inverses_replace_division() {
        let mut rng = Rng::new(9275);
        for exponent in 1..=2045u64 {
            let t = f64::from_bits(exponent << 52);
            let inverse = exact_inverse(t).unwrap();
            assert_eq!(exact_inverse(t.next_down()), None);
            assert_eq!(exact_inverse(t.next_up()), None);
            for d in [
                -rng.open01(),
                -t,
                -f64::MIN_POSITIVE,
                -f64::from_bits(1),
                -0.,
            ] {
                assert_eq!((d * inverse).to_bits(), (d / t).to_bits());
            }
        }
        for t in [
            f64::from_bits(1 << 51),
            f64::from_bits(2046 << 52),
            f64::MAX,
        ] {
            assert_eq!(exact_inverse(t), None);
        }
    }

    #[test]
    fn the_reduced_exponential_tracks_the_system_function_near_each_boundary() {
        let check = |x: f64| {
            let expected = x.exp();
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            {
                let actual = neon::sample(x);
                assert!(
                    actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                    "NEON x={x} expected={expected} actual={actual}"
                );
            }
            #[cfg(target_arch = "x86_64")]
            {
                let mut sums = [0.; 8];
                if avx::accumulate(&mut [[x; 8]], 0., &mut sums, 1.) {
                    for actual in sums {
                        assert!(
                            actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                            "AVX x={x} expected={expected} actual={actual}"
                        );
                    }
                }
            }
            let actual = exp(x);
            assert!(
                actual.to_bits().abs_diff(expected.to_bits()) <= 2,
                "x={x} expected={expected} actual={actual}"
            );
        };
        for i in 0..=70_000 {
            check(-(i as f64) / 100.);
        }
        for i in 0..1010 {
            let x = -(i as f64 + 0.5) * std::f64::consts::LN_2;
            for v in [x.next_down(), x, x.next_up()] {
                if v >= -700. {
                    check(v)
                }
            }
        }
    }

    #[test]
    fn wide_scores_ties_masks_tails_and_extreme_temperatures_match_scalar_rows() {
        let mut rng = Rng::new(76211);
        for n in [
            1, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32, 33, 41, 64, 65, 73, 127, 256, 513, 4097,
        ] {
            let mut q = (0..n)
                .map(|_| (rng.open01() * 20.).round() - 10.)
                .collect::<Vec<_>>();
            let flags = (0..n)
                .map(|i| i + 1 == n || rng.open01() > 0.38)
                .collect::<Vec<_>>();
            for mask in [None, Some(flags.as_slice())] {
                for t in [0.01, 0.1, 0.25, 1., 3., 1e300, f64::MIN_POSITIVE] {
                    let rule = Rule::Boltzmann(t);
                    let mut expected = vec![0.; n];
                    let value = rule.write_targets(&q, None, mask, &mut expected).unwrap();
                    let actual = TargetColumns::from_scores(n, &q, None, mask, rule).unwrap();
                    for (&x, &y) in expected.iter().zip(&actual.policy) {
                        if x == 0. {
                            assert_eq!(y, 0.)
                        } else {
                            assert!((x - y).abs() <= 1e-12 * x, "n={n} t={t} {x} vs {y}")
                        }
                    }
                    assert!((value - actual.value[0]).abs() < 1e-11);
                    assert_eq!(
                        TargetColumns::values(n, &q, None, mask, rule, 4).unwrap(),
                        actual.value
                    );
                }
            }
            q.fill(f64::MAX);
            let rule = Rule::Boltzmann(0.25);
            let result = TargetColumns::from_scores(n, &q, None, None, rule).unwrap();
            assert!(result.value[0].is_finite());
            q[0] = -f64::MAX;
            let mut out = vec![0.; n];
            if n >= 8 {
                assert!(try_row(&q, None, None, 1., &mut out).is_none());
            }
            q[0] = f64::NAN;
            assert!(TargetColumns::from_scores(n, &q, None, None, rule).is_err());
        }
    }

    #[test]
    fn padding_can_fill_whole_blocks_or_the_tail() {
        if !supported() {
            return;
        }
        for n in [8, 9, 15, 16, 19, 31, 64, 65] {
            let mut out = vec![0.; n];
            let mut q = vec![f64::NAN; n];
            let mut mask = vec![false; n];
            for i in 0..n {
                mask[i] = true;
                q[i] = i as f64;
                assert_eq!(try_row(&q, None, Some(&mask), 0.25, &mut out), Some(q[i]));
                assert_eq!(out[i], 1.);
                assert_eq!(out.iter().sum::<f64>(), 1.);
                for invalid in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                    q[i] = invalid;
                    assert!(try_row(&q, None, Some(&mask), 0.25, &mut out).is_none());
                    assert!(try_row(&q, None, None, 0.25, &mut out).is_none());
                }
                mask[i] = false;
            }
            // Every score except the invalid lane is now a genuine finite entry.
            q.fill(2.);
            for i in 0..n {
                for invalid in [f64::NEG_INFINITY, f64::INFINITY, f64::NAN] {
                    q[i] = invalid;
                    assert!(try_row(&q, None, None, 1., &mut out).is_none());
                }
                q[i] = 2.;
            }
        }
    }

    #[test]
    fn ties_preserve_the_first_supported_zero_across_block_boundaries() {
        for first in [0., -0_f64] {
            for index in [0, 1, 7, 8, 13, 16, 18] {
                let mut scores = [-first; 19];
                scores[index] = first;
                let flags = std::array::from_fn::<_, 19, _>(|i| i >= index);
                let rule = Rule::Boltzmann(0.25);
                let value = rule
                    .expected_masked(&scores, None, None, Some(&flags))
                    .unwrap();
                let targets =
                    TargetColumns::from_scores(19, &scores, None, Some(&flags), rule).unwrap();
                assert_eq!(targets.value[0].to_bits(), value.to_bits());
                assert_eq!(value.to_bits(), first.to_bits());
            }
        }
    }

    #[test]
    fn only_regular_rows_can_use_the_specialization() {
        let mut p = [0.; 64];
        let mut mask = [false; 64];
        let mut q = [0.; 64];
        for t in [0., -1., f64::NAN, f64::INFINITY] {
            assert_eq!(try_row(&q, None, None, t, &mut p), None);
        }
        assert!(try_row(&q, None, Some(&mask), 1., &mut p).is_none());
        mask[32] = true;
        if supported() {
            assert_eq!(try_row(&q, None, Some(&mask), 1., &mut p), Some(0.));
            assert_eq!(p[32], 1.);
        }
        q[0] = f64::NAN;
        if supported() {
            assert_eq!(try_row(&q, None, Some(&mask), 1., &mut p), Some(0.));
        }
        let row =
            TargetColumns::from_scores(64, &q, None, Some(&mask), Rule::Boltzmann(1.)).unwrap();
        assert_eq!(row.value, [0.]);
        assert_eq!(row.policy[32], 1.);
    }
}
