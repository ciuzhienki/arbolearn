//! Two-player returns share the same probability, discount and cut.
//! Gather once per decision. Keep consecutive payoffs together so the
//! next time step already has both child values in lane order.

use super::*;

#[target_feature(enable = "avx2,fma")]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
pub(in crate::returns::decisions::direct) fn paired<const CENTERED: bool, const RECORDED: bool>(
    table: &Table<'_>,
    path: VTraceSteps<'_>,
    policy: &[f64],
    gamma: f64,
    lambda: f64,
    start: usize,
    dst: &mut [f64],
    later: &[f64],
    scratch: &mut [f64],
) -> bool {
    let last = start + path.lanes >= path.actions.len();
    let end = start + dst.len() / 2;
    let gamma = _mm256_set1_pd(gamma);
    let decay = _mm256_set1_pd(if last { 0. } else { lambda });
    let mut good = _mm256_castsi256_pd(_mm256_set1_epi64x(-1));
    let mut zeros = _mm256_setzero_pd();
    let values = table.values.as_chunks::<2>().0;
    let current = scratch.as_chunks_mut::<4>().0;
    let output = dst.as_chunks_mut::<4>().0;
    let bootstrap = path
        .bootstrap
        .map(|b| b[2 * start..2 * end].as_chunks::<4>().0);
    let ids = path.roots.map(|x| x[start..end].as_chunks::<4>().0);
    let slots = table.slots.map(|x| x[start..end].as_chunks::<4>().0);
    let acts = path.actions[start..end].as_chunks::<4>().0;
    for (i, a) in acts.iter().enumerate() {
        let root = ids.map_or_else(
            || std::array::from_fn(|j| start + 4 * i + j),
            |ids| ids[i].map(|id| id as usize),
        );
        let idx = if RECORDED {
            let Some(slots) = slots else {
                return false;
            };
            slots[i].map(|j| j as usize)
        } else {
            if root.iter().any(|&r| r >= table.rows)
                || a.iter().any(|&slot| slot as usize >= table.width)
            {
                return false;
            }
            std::array::from_fn(|j| root[j] * table.width + a[j] as usize)
        };
        let policy = load(&idx, &|&j| policy[j]);
        zeros = _mm256_or_pd(
            zeros,
            _mm256_cmp_pd::<_CMP_EQ_OQ>(policy, _mm256_setzero_pd()),
        );
        let read = |xs: &[f64]| load(&xs[start..end].as_chunks::<4>().0[i], &|x| *x);
        let mu = read(path.behavior);
        let discount = read(path.discounts);
        let rho = if RECORDED {
            good = _mm256_and_pd(good, unit(policy));
            _mm256_div_pd(_mm256_min_pd(policy, mu), mu)
        } else {
            good = _mm256_and_pd(good, unit(discount));
            clipped(policy, mu, &mut good)
        };
        let scaled = _mm256_mul_pd(rho, discount);
        let factor = _mm256_mul_pd(gamma, scaled);
        let stop = if last {
            _mm256_castsi256_pd(_mm256_set1_epi64x(-1))
        } else if let Some(cuts) = path.cuts {
            reset(&cuts[start..end].as_chunks::<4>().0[i], &|b| *b)
        } else {
            _mm256_setzero_pd()
        };
        let weight = _mm256_andnot_pd(stop, decay);
        for half in 0..2 {
            let j = 2 * i + half;
            let expand = |x| {
                if half == 0 {
                    _mm256_permute4x64_pd::<0x50>(x)
                } else {
                    _mm256_permute4x64_pd::<0xfa>(x)
                }
            };
            let get = |xs: &[f64]| load(&xs.as_chunks::<4>().0[j], &|x| *x);
            let reward = get(&path.rewards[2 * start..2 * end]);
            if !RECORDED {
                good = _mm256_and_pd(good, finite(reward));
            }
            let child = load(&current[j], &|x| *x);
            let child = if last || path.cuts.is_some() {
                let final_value =
                    bootstrap.map_or_else(|| _mm256_set1_pd(f64::NAN), |xs| load(&xs[j], &|x| *x));
                _mm256_blendv_pd(child, final_value, expand(stop))
            } else {
                child
            };
            let [a, b] = values[root[half * 2]];
            let [c, d] = values[root[half * 2 + 1]];
            let value = _mm256_setr_pd(a, b, c, d);
            store(&mut current[j], value);
            let updated = apply::<CENTERED>(
                [reward, value, child, get(later)],
                [
                    gamma,
                    expand(discount),
                    expand(rho),
                    expand(scaled),
                    expand(factor),
                    expand(weight),
                ],
                &mut good,
            );
            store(&mut output[j], updated);
        }
    }
    if _mm256_movemask_pd(good) != 15 {
        return false;
    }
    if _mm256_movemask_pd(zeros) != 0
        && let Some(mask) = table.eligible
    {
        return (start..end).all(|i| {
            let id = path.roots.map_or(i, |ids| ids[i] as usize);
            mask[id * table.width + path.actions[i] as usize]
        });
    }
    true
}
