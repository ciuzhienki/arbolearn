//! Two independent lanes of the state or advantage backup. This path
//! mirrors `scan`, including the order of the additions. Any
//! invalid input or non-finite result still replays the checked path.

use std::arch::aarch64::*;

// The same edge as columns::advance. Keep the successor until its
// prediction can cancel, including for compressed V == Q inputs.
#[inline]
#[target_feature(enable = "neon")]
fn advance(
    r: float64x2_t,
    d: float64x2_t,
    v: float64x2_t,
    q: float64x2_t,
    w: float64x2_t,
    later: float64x2_t,
) -> float64x2_t {
    let zero = vdupq_n_f64(0.);
    let same = vceqq_f64(v, q);
    let shared = vmulq_f64(vsubq_f64(vdupq_n_f64(1.), w), v);
    let other = vfmsq_f64(v, w, q);
    let correction = vbslq_f64(vorrq_u64(same, vceqq_f64(w, zero)), shared, other);
    let delta = vsubq_f64(later, q);
    let near = vcaleq_f64(
        delta,
        vmulq_n_f64(q, crate::returns::columns::NEAR_PREDICTION),
    );
    let start = vfmaq_f64(r, d, vbslq_f64(near, v, correction));
    let cancelled = vcltq_f64(vabsq_f64(start), vabsq_f64(r));
    let repair = vbicq_u64(cancelled, vorrq_u64(near, vceqq_f64(w, zero)));
    let mask = (vgetq_lane_u64::<0>(repair) & 1) | (vgetq_lane_u64::<1>(repair) & 2);
    let start = if mask != 0 {
        let lanes = |x| [vgetq_lane_f64::<0>(x), vgetq_lane_f64::<1>(x)];
        let [a, b] = crate::returns::pair::refine_lanes(
            mask as u32,
            lanes(start),
            [r, d, v, q, w].map(lanes),
        );
        vsetq_lane_f64::<1>(b, vdupq_n_f64(a))
    } else {
        start
    };
    vfmaq_f64(start, vmulq_f64(d, w), vbslq_f64(near, delta, later))
}

#[target_feature(enable = "neon")]
#[inline]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
pub(in crate::returns) fn row<
    N,
    F,
    const CUT: bool,
    const CENTERED: bool,
    const OFF: bool,
    const ORDERED: bool,
>(
    [r, d, v, next, pi, mu, baseline]: [&[N]; 7],
    cuts: &[F],
    bootstrap: Option<&[N]>,
    number: &impl Fn(&N) -> f64,
    flag: &impl Fn(&F) -> bool,
    gamma: f64,
    decay: f64,
    dst: &mut [f64],
    later: &[f64],
) -> bool {
    let b = dst.len();
    let [r, d, v, next, pi, mu, baseline] = [r, d, v, next, pi, mu, baseline].map(|xs| &xs[..b]);
    let cuts = if CUT { &cuts[..b] } else { &[] };
    let bootstrap = bootstrap.map(|xs| &xs[..b]);
    let later = &later[..b];
    let zero = vdupq_n_f64(0.);
    let one = vdupq_n_f64(1.);
    let limit = vdupq_n_f64(f64::MAX);
    let rate = vdupq_n_f64(decay);
    let mut valid = vdupq_n_u64(u64::MAX);
    for (k, [left, right]) in dst.as_chunks_mut::<2>().0.iter_mut().enumerate() {
        let j = k * 2;
        let pair = |xs: &[N]| vsetq_lane_f64::<1>(number(&xs[j + 1]), vdupq_n_f64(number(&xs[j])));
        let discount = pair(d);
        let value = pair(v);
        let reward = pair(r);
        // Nonnegative binary64 bit patterns have the same order as
        // their values. Adding +0 canonicalizes -0 for the comparison.
        let unit = |x| {
            vcleq_u64(
                vreinterpretq_u64_f64(vaddq_f64(x, zero)),
                vreinterpretq_u64_f64(one),
            )
        };
        let finite = |x| vcleq_f64(vabsq_f64(x), limit);
        let rho = if OFF {
            let p = pair(pi);
            let mu = pair(mu);
            // The behavior interval excludes zero, including -0.
            let behavior = vcleq_u64(
                vsubq_u64(vreinterpretq_u64_f64(mu), vdupq_n_u64(1)),
                vdupq_n_u64(1_f64.to_bits() - 1),
            );
            valid = vandq_u64(valid, vandq_u64(behavior, unit(p)));
            vdivq_f64(vminq_f64(p, mu), mu)
        } else {
            one
        };
        valid = vandq_u64(valid, unit(discount));
        if !CENTERED {
            // Invalid rewards already make the checked result nonfinite.
            // A unit action ratio can discard a bad baseline, so check it.
            valid = vandq_u64(valid, finite(value));
        }
        let effective = vmulq_f64(rho, discount);
        let factor = vmulq_f64(vdupq_n_f64(gamma), effective);
        let mut child = pair(next);
        let w = if CUT {
            let cut = |i: usize| 0u64.wrapping_sub(u64::from(flag(&cuts[i])));
            let mask = vsetq_lane_u64::<1>(cut(j + 1), vdupq_n_u64(cut(j)));
            if ORDERED {
                // Dense histories can read the next state directly.
                // Reuse the cut mask for the pre-reset observation.
                // For a last step the caller already supplied that row.
                let final_value = bootstrap.map_or_else(|| vdupq_n_f64(f64::NAN), pair);
                child = vbslq_f64(mask, final_value, child);
            }
            vbslq_f64(mask, zero, rate)
        } else {
            rate
        };
        let g = vsetq_lane_f64::<1>(later[j + 1], vdupq_n_f64(later[j]));
        if CENTERED {
            // Match Backup::td_error. Recheck an overflowing difference
            // or subnormal coefficient through the scalar path.
            let closed = vceqq_f64(factor, zero);
            // After subtracting one, zero wraps to u64::MAX. Only
            // a positive subnormal needs the scalar edge calculation.
            let regular = vcgeq_u64(
                vsubq_u64(vreinterpretq_u64_f64(factor), vdupq_n_u64(1)),
                vdupq_n_u64(f64::MIN_POSITIVE.to_bits() - 1),
            );
            // An invalid reward, baseline or live child makes the TD
            // error non-finite. Even a zero coefficient propagates it
            // to the first row through IEEE multiplication. All callers
            // check that row and replay the scalar rules on failure.
            valid = vandq_u64(valid, regular);
            let d = vmulq_f64(vdupq_n_f64(gamma), discount);
            let (high, error) = centered(reward, value, d, child);
            let delta = vbslq_f64(closed, high, error);
            let result = vfmaq_f64(vmulq_f64(rho, delta), vmulq_f64(factor, w), g);
            *left = vgetq_lane_f64::<0>(result);
            *right = vgetq_lane_f64::<1>(result);
            continue;
        }
        // Interpolate from the closer endpoint, just as in accepted().
        let near = vcgtq_f64(rho, vdupq_n_f64(0.5));
        let start = vbslq_f64(near, reward, value);
        let end = vbslq_f64(near, value, reward);
        let weight = vbslq_f64(near, vsubq_f64(one, rho), rho);
        let estimate = vfmaq_f64(start, weight, vsubq_f64(end, start));
        let weighted = vbslq_f64(vceqq_f64(rho, one), reward, estimate);
        let q = if std::ptr::eq(next, baseline) {
            child
        } else {
            pair(baseline)
        };
        let result = advance(weighted, factor, child, q, w, g);
        let result = vbslq_f64(vceqq_f64(effective, zero), weighted, result);
        valid = vandq_u64(valid, finite(result));
        *left = vgetq_lane_f64::<0>(result);
        *right = vgetq_lane_f64::<1>(result);
    }
    vgetq_lane_u64::<0>(valid) & vgetq_lane_u64::<1>(valid) != 0
}

#[target_feature(enable = "neon")]
#[inline]
fn centered(
    reward: float64x2_t,
    value: float64x2_t,
    discount: float64x2_t,
    child: float64x2_t,
) -> (float64x2_t, float64x2_t) {
    let high = vsubq_f64(reward, value);
    let part = vsubq_f64(high, reward);
    let low = vsubq_f64(
        vsubq_f64(reward, vsubq_f64(high, part)),
        vaddq_f64(value, part),
    );
    (high, vaddq_f64(vfmaq_f64(high, discount, child), low))
}

// Time moves backwards while the inner loop reads forwards, which can
// defeat a streaming hardware prefetcher when the planes exceed cache.
#[inline(always)]
#[allow(clippy::indexing_slicing)]
pub(super) fn look_ahead<N, const OFF: bool>(
    planes: [&[N]; 6],
    start: usize,
    width: usize,
    lanes: usize,
) {
    let [r, d, v, next, p, mu] = planes;
    let load = |column: &[N]| prefetch(&column[start..start + width]);
    load(r);
    load(d);
    load(v);
    // An uninterrupted path shares its two prediction columns.
    if v.as_ptr().wrapping_add(lanes) != next.as_ptr() {
        load(next);
    }
    if OFF {
        load(p);
        load(mu);
    }
}

#[inline(always)]
fn prefetch<N>(row: &[N]) {
    debug_assert_eq!(size_of::<N>(), 8);
    for cell in row.iter().step_by(8) {
        // SAFETY: The address is within the borrowed row. PRFM gives a
        // cache hint only, with no writes, stack use or change to flags.
        unsafe {
            std::arch::asm!("prfm pldl1keep, [{addr}]", addr=in(reg) cell, options(nostack,readonly,preserves_flags));
        }
    }
}

// For eight parallel episodes, a complete step fits in four registers.
// Carry these values across rows without loading the previous output.
#[allow(clippy::indexing_slicing)]
pub(super) fn eight<'a, N, F, const CUT: bool, const CENTERED: bool, const OFF: bool>(
    planes: [&[N]; 6],
    cuts: &[F],
    rows: impl Iterator<Item = (usize, &'a mut [f64])>,
    number: &impl Fn(&N) -> f64,
    flag: &impl Fn(&F) -> bool,
    gamma: f64,
    lambda: f64,
) -> bool {
    if !OFF
        && !lambda.is_sign_negative()
        && let Some(d) = fixed_discount::<_, CUT>(planes[1], gamma, number)
    {
        // SAFETY: This module is only compiled for AArch64 with NEON.
        return unsafe {
            fixed::<_, _, CUT, CENTERED>(planes, cuts, rows, number, flag, d, lambda)
        };
    }
    const B: usize = 8;
    let mut g = [0.; B];
    let mut valid = true;
    for (i, dst) in rows {
        let [r, d, v, next, pi, mu] = planes.map(|p| &p[i..i + B]);
        let (baseline, decay) = if i + B == planes[0].len() {
            (v, 0.)
        } else {
            (&planes[2][i + B..i + 2 * B], lambda)
        };
        let flags = if CUT { &cuts[i..i + B] } else { &[] };
        let mut current = [0.; B];
        // SAFETY: This module is only compiled for AArch64 with NEON.
        valid &= unsafe {
            row::<_, _, CUT, CENTERED, OFF, false>(
                [r, d, v, next, pi, mu, baseline],
                flags,
                None,
                number,
                flag,
                gamma,
                decay,
                &mut current,
                &g,
            )
        };
        dst.copy_from_slice(&current);
        g = current;
    }
    valid && (!CENTERED || g.iter().all(|x| x.is_finite()))
}

// On-policy paths often have a single positive task discount with
// zeros at episode boundaries. Check the discount separately to remove
// it from the recurrence. Preserve signed zeros in the ordinary scan.
pub(super) fn fixed_discount<N, const CUT: bool>(
    discounts: &[N],
    gamma: f64,
    number: &impl Fn(&N) -> f64,
) -> Option<f64> {
    let x = discounts.iter().take(64).map(number).find(|x| *x > 0.)?;
    let d = gamma * x;
    if !(x <= 1. && d.is_normal()) {
        return None;
    }
    let matches = |y: &N| {
        let v = number(y);
        (v == x) | (CUT && v.to_bits() == 0)
    };
    let (head, rest) = discounts.split_at(discounts.len().min(64));
    if !head.iter().all(matches) {
        return None;
    }
    rest.iter()
        .fold(true, |same, y| same & matches(y))
        .then_some(d)
}

#[target_feature(enable = "neon")]
#[allow(clippy::indexing_slicing)]
fn fixed<'a, N, F, const CUT: bool, const CENTERED: bool>(
    [rewards, discounts, values, next, _, _]: [&[N]; 6],
    cuts: &[F],
    rows: impl Iterator<Item = (usize, &'a mut [f64])>,
    number: &impl Fn(&N) -> f64,
    flag: &impl Fn(&F) -> bool,
    discount: f64,
    lambda: f64,
) -> bool {
    let d = vdupq_n_f64(discount);
    let rate = vdupq_n_f64(lambda);
    let zero = vdupq_n_f64(0.);
    let none = vdupq_n_u64(0);
    let mut valid = vdupq_n_u64(u64::MAX);
    let mut later = [zero; 4];
    let mut baseline = [zero; 4];
    for (i, dst) in rows {
        let last = i + 8 == rewards.len();
        let weight = if last { zero } else { rate };
        let [r, v, c, ds] = [rewards, values, next, discounts].map(|s| &s[i..i + 8]);
        let flags = if CUT { &cuts[i..i + 8] } else { &[] };
        let dst = &mut dst[..8];
        for (k, g) in later.iter_mut().enumerate() {
            let j = k * 2;
            let pair = |s: &[N]| vsetq_lane_f64::<1>(number(&s[j + 1]), vdupq_n_f64(number(&s[j])));
            let (reward, value, child) = (pair(r), pair(v), pair(c));
            let (closed, stop) = if CUT {
                let closed = vceqq_f64(pair(ds), zero);
                let cut = |k: usize| 0_u64.wrapping_sub(u64::from(flag(&flags[k])));
                let mask = vsetq_lane_u64::<1>(cut(j + 1), vdupq_n_u64(cut(j)));
                (closed, vorrq_u64(closed, mask))
            } else {
                (none, none)
            };
            let w = vbslq_f64(stop, zero, weight);
            *g = if CENTERED {
                let (high, error) = centered(reward, value, d, child);
                vfmaq_f64(vbslq_f64(closed, high, error), vmulq_f64(d, w), *g)
            } else {
                // Carry the next decision's prediction in registers.
                // A reset uses its own bootstrap, even when the two
                // adjacent observation rows disagree.
                let base = baseline[k];
                baseline[k] = value;
                let updated = advance(reward, d, child, base, w, *g);
                let result = vbslq_f64(closed, reward, updated);
                let finite = |x| vcleq_f64(vabsq_f64(x), vdupq_n_f64(f64::MAX));
                valid = vandq_u64(valid, vandq_u64(finite(value), finite(result)));
                result
            };
            dst[j] = vgetq_lane_f64::<0>(*g);
            dst[j + 1] = vgetq_lane_f64::<1>(*g);
        }
    }
    if !CENTERED {
        return vgetq_lane_u64::<0>(valid) & vgetq_lane_u64::<1>(valid) != 0;
    }
    // As in row(), a bad prediction or overflowing sum also corrupts
    // the first row. Retry the scalar checks on the original inputs.
    later
        .iter()
        .all(|&x| vgetq_lane_f64::<0>(x).is_finite() && vgetq_lane_f64::<1>(x).is_finite())
}

// On wide paths keep the preceding output in its final storage. The
// task discount is already checked. Only episode boundaries still need
// a read from this column. Retain independent validity masks so checks
// from nearby lanes can run at the same time.
#[target_feature(enable = "neon")]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
pub(super) fn state<'a, N, F, const CUT: bool>(
    planes: [&[N]; 6],
    cuts: &[F],
    rows: impl Iterator<Item = (usize, &'a mut [f64])>,
    mut later: &'a [f64],
    number: &impl Fn(&N) -> f64,
    flag: &impl Fn(&F) -> bool,
    discount: f64,
    lambda: f64,
) -> bool {
    let [rewards, discounts, values, next, _, _] = planes;
    let b = later.len();
    let stride = 256usize.div_ceil(b) * b;
    let n = rewards.len();
    let d = vdupq_n_f64(discount);
    let rate = vdupq_n_f64(lambda);
    let zero = vdupq_n_f64(0.);
    let none = vdupq_n_u64(0);
    let finite = |x| vcleq_f64(vabsq_f64(x), vdupq_n_f64(f64::MAX));
    let mut valid = [vdupq_n_u64(u64::MAX); 4];
    for (i, dst) in rows {
        if n >= 65536
            && size_of::<N>() == 8
            && let Some(a) = i.checked_sub(stride)
        {
            prefetch(&rewards[a..a + b]);
            if CUT {
                prefetch(&discounts[a..a + b]);
            }
            prefetch(&values[a..a + b]);
            if values.as_ptr().wrapping_add(b) != next.as_ptr() {
                prefetch(&next[a..a + b]);
            }
        }
        let last = i + b == n;
        let weight = if last { zero } else { rate };
        let [r, v, c, ds] = [rewards, values, next, discounts].map(|p| &p[i..i + b]);
        let baseline = if last { v } else { &values[i + b..i + 2 * b] };
        let flags = if CUT { &cuts[i..i + b] } else { &[] };
        let g = &later[..b];
        for (group, out) in dst[..b].as_chunks_mut::<8>().0.iter_mut().enumerate() {
            for (k, slot) in out.as_chunks_mut::<2>().0.iter_mut().enumerate() {
                let j = group * 8 + k * 2;
                let pair =
                    |s: &[N]| vsetq_lane_f64::<1>(number(&s[j + 1]), vdupq_n_f64(number(&s[j])));
                let reward = pair(r);
                let value = pair(v);
                let child = pair(c);
                let (closed, stop) = if CUT {
                    let closed = vceqq_f64(pair(ds), zero);
                    let cut = |k: usize| 0u64.wrapping_sub(u64::from(flag(&flags[k])));
                    let mask = vsetq_lane_u64::<1>(cut(j + 1), vdupq_n_u64(cut(j)));
                    (closed, vorrq_u64(closed, mask))
                } else {
                    (none, none)
                };
                let future = vsetq_lane_f64::<1>(g[j + 1], vdupq_n_f64(g[j]));
                let q = if std::ptr::eq(c, baseline) {
                    child
                } else {
                    pair(baseline)
                };
                let w = vbslq_f64(stop, zero, weight);
                let updated = advance(reward, d, child, q, w, future);
                let result = vbslq_f64(closed, reward, updated);
                valid[k] = vandq_u64(valid[k], vandq_u64(finite(value), finite(result)));
                *slot = [vgetq_lane_f64::<0>(result), vgetq_lane_f64::<1>(result)];
            }
        }
        later = dst;
    }
    valid
        .into_iter()
        .all(|mask| vgetq_lane_u64::<0>(mask) & vgetq_lane_u64::<1>(mask) != 0)
}
