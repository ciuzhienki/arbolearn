//! Four gathered state backups. The child already is the next
//! baseline on every uncut edge. Reuse the contiguous path's
//! compensated residual, validation and interpolation.

use super::{Table, VTraceSteps};
use crate::returns::{
    avx2::{advance, clipped, finite, load, mixture, reset, store, unit},
    vtrace::centered::error,
};
use std::arch::x86_64::*;

mod pair;
pub(in crate::returns::decisions::direct) use pair::paired;

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing)]
pub(super) fn row<const CENTERED: bool, const ORDERED: bool, const RECORDED: bool>(
    [rewards, discounts, values, next, policy, behavior, _]: [&[f64]; 7],
    cuts: Option<&[bool]>,
    bootstrap: Option<&[f64]>,
    gamma: f64,
    decay: f64,
    out: &mut [f64],
    later: &[f64],
) -> bool {
    scan::<CENTERED, ORDERED, RECORDED>(
        [rewards, discounts, behavior, later],
        cuts,
        bootstrap,
        gamma,
        decay,
        out,
        |i| {
            let get = |xs: &[f64]| load(&xs.as_chunks::<4>().0[i], &|x| *x);
            Some((get(values), get(next), get(policy)))
        },
    )
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
pub(super) fn dense<const CENTERED: bool, const RECORDED: bool>(
    table: &Table<'_>,
    path: VTraceSteps<'_>,
    policy: &[f64],
    gamma: f64,
    decay: f64,
    last: bool,
    start: usize,
    out: &mut [f64],
    later: &[f64],
    scratch: &mut [[f64; super::BLOCK]; 3],
) -> bool {
    // A separate gather overlaps more cache misses across wide rows.
    // For small working sets, consume the slots immediately.
    if out.len() >= 96 && policy.len() >= 131072 {
        return staged::<CENTERED, RECORDED>(
            table, path, policy, gamma, decay, last, start, out, later, scratch,
        );
    }
    let current = &mut scratch[0];
    let end = start + out.len();
    let values = table.values;
    let bootstrap = path.bootstrap.map(|b| &b[start..end]);
    let slots = table.slots.map(|xs| xs[start..end].as_chunks::<4>().0);
    let actions = path.actions[start..end].as_chunks::<4>().0;
    let Some(roots) = path.roots else {
        return false;
    };
    let roots = roots[start..end].as_chunks::<4>().0;
    let current = current.as_chunks_mut::<4>().0;
    let mut zeros = _mm256_setzero_pd();
    let ok = scan::<CENTERED, true, RECORDED>(
        [
            &path.rewards[start..],
            &path.discounts[start..],
            &path.behavior[start..],
            later,
        ],
        path.cuts.map(|x| &x[start..]),
        bootstrap,
        gamma,
        decay,
        out,
        |i| {
            let ids = roots[i].map(|id| id as usize);
            let offsets = if RECORDED {
                slots?[i].map(|k| k as usize)
            } else {
                let a = actions[i].map(|a| a as usize);
                if a.into_iter().any(|x| x >= table.width)
                    || ids.into_iter().any(|id| id >= table.rows)
                {
                    return None;
                }
                std::array::from_fn(|j| ids[j] * table.width + a[j])
            };
            let pi = load(&offsets, &|&k| policy[k]);
            zeros = _mm256_or_pd(zeros, _mm256_cmp_pd::<_CMP_EQ_OQ>(pi, _mm256_setzero_pd()));
            let child = if last {
                bootstrap.map_or_else(
                    || _mm256_set1_pd(f64::NAN),
                    |xs| load(&xs.as_chunks::<4>().0[i], &|x| *x),
                )
            } else {
                load(&current[i], &|x| *x)
            };
            let value = load(&ids, &|&id| values[id]);
            store(&mut current[i], value);
            Some((value, child, pi))
        },
    );
    if ok
        && _mm256_movemask_pd(zeros) != 0
        && let Some(mask) = table.eligible
    {
        return roots
            .as_flattened()
            .iter()
            .zip(actions.as_flattened())
            .all(|(&id, &a)| mask[id as usize * table.width + a as usize]);
    }
    ok
}

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
fn staged<const CENTERED: bool, const RECORDED: bool>(
    table: &Table<'_>,
    path: VTraceSteps<'_>,
    policy: &[f64],
    gamma: f64,
    decay: f64,
    last: bool,
    start: usize,
    out: &mut [f64],
    later: &[f64],
    [current, following, probs]: &mut [[f64; super::BLOCK]; 3],
) -> bool {
    let end = start + out.len();
    let values = table.values;
    let bootstrap = path.bootstrap.map(|b| &b[start..end]);
    let Some(roots) = path.roots else {
        return false;
    };
    let roots = &roots[start..end];
    let actions = &path.actions[start..end];
    let n = roots.len();
    let mut zeros = false;
    if RECORDED {
        let Some(slots) = table.slots else {
            return false;
        };
        for (pi, &offset) in probs.iter_mut().zip(&slots[start..end]) {
            *pi = policy[offset as usize];
            zeros |= *pi == 0.;
        }
    } else {
        for ((pi, &id), &action) in probs.iter_mut().zip(roots).zip(actions) {
            let (id, a) = (id as usize, action as usize);
            if id >= table.rows || a >= table.width {
                return false;
            }
            *pi = policy[id * table.width + a];
            zeros |= *pi == 0.;
        }
    }
    if zeros
        && let Some(mask) = table.eligible
        && roots
            .iter()
            .zip(actions)
            .any(|(&id, &a)| !mask[id as usize * table.width + a as usize])
    {
        return false;
    }
    // Gather the baselines separately from the recurrent update. The
    // previous strip already contains the successor in lane order.
    if !last {
        following[..n].copy_from_slice(&current[..n]);
    }
    for (value, &id) in current.iter_mut().zip(roots) {
        *value = values[id as usize];
    }
    let current = current.as_chunks::<4>().0;
    let following = following.as_chunks::<4>().0;
    let probs = probs.as_chunks::<4>().0;
    scan::<CENTERED, true, RECORDED>(
        [
            &path.rewards[start..],
            &path.discounts[start..],
            &path.behavior[start..],
            later,
        ],
        path.cuts.map(|x| &x[start..]),
        bootstrap,
        gamma,
        decay,
        out,
        |i| {
            let pi = load(&probs[i], &|x| *x);
            let child = if last {
                bootstrap.map_or_else(
                    || _mm256_set1_pd(f64::NAN),
                    |xs| load(&xs.as_chunks::<4>().0[i], &|x| *x),
                )
            } else {
                load(&following[i], &|x| *x)
            };
            Some((load(&current[i], &|x| *x), child, pi))
        },
    )
}

#[inline]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing)]
fn scan<const CENTERED: bool, const MERGE: bool, const RECORDED: bool>(
    [rewards, discounts, behavior, later]: [&[f64]; 4],
    cuts: Option<&[bool]>,
    bootstrap: Option<&[f64]>,
    gamma: f64,
    decay: f64,
    out: &mut [f64],
    mut gather: impl FnMut(usize) -> Option<(__m256d, __m256d, __m256d)>,
) -> bool {
    let one = _mm256_set1_pd(1.);
    let gamma = _mm256_set1_pd(gamma);
    let decay = _mm256_set1_pd(decay);
    let mut good = _mm256_cmp_pd::<_CMP_EQ_OQ>(one, one);
    for (i, result) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let get = |xs: &[f64]| load(&xs.as_chunks::<4>().0[i], &|x| *x);
        let discount = get(discounts);
        let reward = get(rewards);
        let Some((value, mut child, policy)) = gather(i) else {
            return false;
        };
        // Only a recording with checked input columns carries offsets.
        // Policy and bootstrap values may change at every lookup.
        let mu = get(behavior);
        let rho = if RECORDED {
            good = _mm256_and_pd(good, unit(policy));
            _mm256_div_pd(_mm256_min_pd(policy, mu), mu)
        } else {
            good = _mm256_and_pd(good, _mm256_and_pd(unit(discount), finite(reward)));
            clipped(policy, mu, &mut good)
        };
        let scaled = _mm256_mul_pd(rho, discount);
        let factor = _mm256_mul_pd(gamma, scaled);
        let weight = if let Some(cuts) = cuts {
            let stop = reset(&cuts.as_chunks::<4>().0[i], &|b| *b);
            if MERGE {
                // Explicit final observations override the reset
                // baseline. Missing observations must fail on live cuts.
                let end = bootstrap.map_or_else(|| _mm256_set1_pd(f64::NAN), get);
                child = _mm256_blendv_pd(child, end, stop);
            }
            _mm256_andnot_pd(stop, decay)
        } else {
            decay
        };
        let updated = apply::<CENTERED>(
            [reward, value, child, get(later)],
            [gamma, discount, rho, scaled, factor, weight],
            &mut good,
        );
        store(result, updated);
    }
    _mm256_movemask_pd(good) == 15
}

// The correction is identical whether lanes represent four independent
// decisions or two pairs of player coordinates.
#[inline]
#[target_feature(enable = "avx2,fma")]
fn apply<const CENTERED: bool>(
    [reward, value, child, tail]: [__m256d; 4],
    [gamma, discount, rho, scaled, factor, weight]: [__m256d; 6],
    good: &mut __m256d,
) -> __m256d {
    let zero = _mm256_setzero_pd();
    let updated = if CENTERED {
        let td = error(
            reward,
            value,
            child,
            factor,
            _mm256_mul_pd(gamma, discount),
            good,
        );
        _mm256_fmadd_pd(_mm256_mul_pd(factor, weight), tail, _mm256_mul_pd(rho, td))
    } else {
        let live = _mm256_cmp_pd::<_CMP_NEQ_OQ>(scaled, zero);
        let child = _mm256_and_pd(live, child);
        *good = _mm256_and_pd(*good, finite(child));
        advance(
            mixture(reward, value, rho),
            factor,
            child,
            child,
            weight,
            tail,
        )
    };
    *good = _mm256_and_pd(*good, finite(updated));
    updated
}
