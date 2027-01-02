//! Scalar operations shared by tree revaluation, CUDA, and the x86 vector scan. The checked reference is `Continuation` in the core.
//!
//! CUDA repairs extreme intermediate results immediately. The CPU first runs with `repair = false` and retries the whole scan through the reference if any output is non-finite.

#[cfg(feature = "cuda")]
use cubecl::prelude::*;

// In generated code CubeCL expands its FMA intrinsic. The host runs this function, including in CUDA builds.
#[inline(always)]
fn fma(a: f64, b: f64, c: f64) -> f64 {
    a.mul_add(b, c)
}

#[cfg_attr(feature = "cuda", derive(CubeType))]
#[cfg_attr(feature = "cuda", expand(derive(Clone, Copy)))]
#[derive(Clone, Copy)]
pub(crate) struct Pair {
    pub(crate) high: f64,
    pub(crate) low: f64,
}

#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn exact(high: f64) -> Pair {
    Pair { high, low: 0. }
}

// Match Backup::td_error for both a centered advantage and the low
// word of a bootstrap. If the difference overflows, cancel the larger
// term first or the bootstrap can erase the smaller one.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn td_error(r: f64, value: f64, d: f64, child: f64) -> f64 {
    if d == 0. {
        r - value
    } else {
        let swap = r.abs() < value.abs();
        let large = if swap { -value } else { r };
        let small = if swap { r } else { -value };
        let high = large + small;
        if high.abs() > f64::MAX {
            fma(d, child, large) + small
        } else {
            let low = small - (high - large);
            fma(d, child, high) + low
        }
    }
}

// A closed trace with a live discount still bootstraps.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn bootstrap(r: f64, d: f64, v: f64) -> Pair {
    let high = fma(d, v, r);
    let low = td_error(r, high, d, v);
    Pair { high, low }
}

#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
fn sum(a: f64, b: f64) -> Pair {
    let high = a + b;
    let v = high - a;
    let low = (a - (high - v)) + (b - v);
    Pair { high, low }
}

#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn plus(a: Pair, b: Pair, repair: bool) -> Pair {
    let top = sum(a.high, b.high);
    let value = sum(top.high, top.low + (a.low + b.low));
    let mut high = value.high;
    let mut low = value.low;
    if repair && top.high.abs() > f64::MAX {
        // As in Continuation::recover, give the low words a chance to bring the rounded sum back into range.
        let halves = sum(0.5 * a.high, 0.5 * b.high);
        let half = sum(halves.high, halves.low + (0.5 * a.low + 0.5 * b.low));
        high = 2. * half.high;
        low = 2. * half.low;
    }
    Pair { high, low }
}

#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn scale(x: Pair, w: f64) -> Pair {
    let mut high = x.high;
    let mut low = x.low;
    if w == 0. {
        high = 0.;
        low = 0.;
    } else if w != 1. {
        // A bare multiply can be contracted again inside the following
        // TwoSum, counting its residual twice. Negative zero preserves
        // both signs of zero and requests a rounded product on CUDA.
        high = fma(x.high, w, -0.0_f64);
        low = fma(x.low, w, fma(x.high, w, -high));
    }
    Pair { high, low }
}

// Match Continuation::prepend. With no pending correction, rounding the product first can turn a strict action preference into a tie.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn prepend(r: f64, d: f64, child: Pair, repair: bool) -> Pair {
    let mut high = r;
    let mut low = 0.;
    if d != 0. {
        if child.low == 0. {
            let leaf = bootstrap(r, d, child.high);
            high = leaf.high;
            low = leaf.low;
        } else {
            let result = plus(exact(r), scale(child, d), repair);
            high = result.high;
            low = result.low;
        }
    }
    Pair { high, low }
}

// Also used by the one-word tree and V-trace paths when b - a overflows.
// Keep the complement and both products until after cancellation.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(crate) fn weighted(x: Pair, v: f64, w: f64) -> Pair {
    let keep = 1. - w;
    let start = scale(exact(v), keep);
    let corrected = Pair {
        high: start.high,
        low: fma(v, (1. - keep) - w, start.low),
    };
    plus(corrected, scale(x, w), true)
}

// The same interpolation and overflow fallback as Continuation::mix.
#[cfg(any(target_arch = "x86_64", feature = "cuda"))]
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
fn mix(x: Pair, v: f64, w: f64, repair: bool) -> Pair {
    let mut high = x.high;
    let mut low = x.low;
    if w == 0. {
        high = v;
        low = 0.;
    } else if w != 1. {
        let diff = plus(x, exact(-v), repair);
        let base = Pair {
            high: if w <= 0.5 { v } else { x.high },
            low: if w <= 0.5 { 0. } else { x.low },
        };
        let k = if w <= 0.5 { w } else { w - 1. };
        let regular = plus(base, scale(diff, k), repair);
        if !repair || regular.high.abs() <= f64::MAX {
            high = regular.high;
            low = regular.low;
        } else {
            let retry = weighted(x, v, w);
            if retry.high.abs() <= f64::MAX {
                high = retry.high;
                low = retry.low;
            } else {
                high = fma(x.high, w, v * (1. - w));
                low = 0.;
            }
        }
    }
    Pair { high, low }
}

// When V == Q the shared origin can be much larger than the interpolated difference.
#[cfg(any(target_arch = "x86_64", feature = "cuda"))]
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn interpolate(later: Pair, r: f64, d: f64, v: f64, c: f64, repair: bool) -> Pair {
    prepend(r, d, mix(later, v, c, repair), repair)
}

// When the prediction is shared (v == q), v - c*q is bounded by |v|.
// CUDA layouts that guarantee this can omit the wide fallback entirely.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn intercept_terms(
    r: f64,
    d: f64,
    v: f64,
    q: f64,
    c: f64,
    repair: bool,
) -> (Pair, Pair) {
    let correction = plus(exact(v), scale(exact(q), -c), repair);
    (correction, prepend(r, d, correction, repair))
}

// The ordinary scan needs only the high word when the prediction
// correction cancels the reward. The compensated scan keeps both.
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn intercept(r: f64, d: f64, v: f64, q: f64, c: f64, repair: bool) -> Pair {
    let (correction, ordinary) = intercept_terms(r, d, v, q, c, repair);
    let mut high = ordinary.high;
    let mut low = ordinary.low;
    let fits = correction.high.abs() <= f64::MAX;
    if repair && !fits {
        // Same scale choice as Continuation::wide_intercept. Retain
        // the low word through cancellation with the incoming reward.
        let half = plus(exact(0.5 * v), scale(exact(0.5 * q), -c), false);
        if d <= 0.5 {
            let small = prepend(r, 2. * d, half, true);
            high = small.high;
            low = small.low;
        } else {
            let large = prepend(0.5 * r, d, half, true);
            high = 2. * large.high;
            low = 2. * large.low;
        }
    }
    Pair { high, low }
}

// A vector with no cancellation never needs to spill its lanes.
#[cfg(any(
    target_arch = "x86_64",
    all(target_arch = "aarch64", target_feature = "neon")
))]
#[inline(always)]
#[allow(clippy::indexing_slicing)]
pub(super) fn refine_lanes<const N: usize>(
    mask: u32,
    mut start: [f64; N],
    [r, d, v, q, c]: [[f64; N]; 5],
) -> [f64; N] {
    for j in 0..N {
        if mask & (1 << j) != 0 {
            start[j] = intercept(r[j], d[j], v[j], q[j], c[j], false).high;
        }
    }
    start
}

#[cfg(any(target_arch = "x86_64", feature = "cuda"))]
#[inline(always)]
#[cfg_attr(feature = "cuda", cube)]
pub(super) fn correct(later: Pair, r: f64, d: f64, v: f64, q: f64, c: f64, repair: bool) -> Pair {
    let reward = intercept(r, d, v, q, c, repair);
    let result = plus(reward, scale(scale(later, c), d), repair);
    let mut high = result.high;
    let mut low = result.low;
    let fits = reward.high.abs() <= f64::MAX;
    if repair && !fits && c > 0. {
        // As in Continuation::branch, the tail may cancel an oversized reward.
        let delta = plus(scale(later, 0.25), exact(-q * 0.25), true);
        let child = plus(exact(0.25 * v), scale(delta, c), true);
        let retry = scale(prepend(0.25 * r, d, child, true), 4.);
        high = retry.high;
        low = retry.low;
    }
    Pair { high, low }
}
