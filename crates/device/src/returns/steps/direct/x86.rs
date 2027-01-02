//! Combine the recorded action and continuation with a single checked
//! reverse pass. Only live, uncut edges look up a critic and a policy.

use super::Actions;
use crate::returns::avx2::{advance, clipped, finite, load, store, unit};
use std::arch::x86_64::*;

const BLOCK: usize = 128;

impl Actions<'_> {
    // As in the scalar loop, layout bounds were checked before splitting.
    // An invalid lookup or overflow retries the ordered diagnostic pass.
    #[target_feature(enable = "avx2,fma")]
    #[allow(clippy::indexing_slicing)]
    pub(super) fn vector<const RECORDED: bool>(
        &self,
        mut start: usize,
        dst: &mut [f64],
        tail: &[f64],
    ) -> bool {
        let path = self.steps;
        let mut v = [0.; BLOCK];
        let mut q = [0.; BLOCK];
        let mut target = [0.; BLOCK];
        let mut behavior = [1.; BLOCK];
        let one = _mm256_set1_pd(1.);
        let gamma = _mm256_set1_pd(self.gamma);
        let rate = _mm256_set1_pd(self.lambda);
        let mut good = _mm256_cmp_pd::<_CMP_EQ_OQ>(one, one);
        for (out, later) in dst.chunks_mut(BLOCK).zip(tail.chunks(BLOCK)) {
            let end = start + out.len();
            let discounts = &path.discounts[start..end];
            let rewards = &path.rewards[start..end];
            if RECORDED {
                let Some(slots) = self.slots else {
                    return false;
                };
                let super::Probabilities::Dense(policy) = self.policy else {
                    return false;
                };
                let mut check = false;
                for (j, &slot) in slots[start..end].iter().enumerate() {
                    let i = start + j;
                    let id = path.successors.map_or(i, |ids| ids[i] as usize);
                    if slot == u32::MAX {
                        v[j] = if discounts[j] == 0. {
                            0.
                        } else {
                            self.values[id]
                        };
                        target[j] = 0.;
                        q[j] = 0.;
                        behavior[j] = 1.;
                    } else {
                        let k = slot as usize;
                        let p = policy[k];
                        check |= p == 0.;
                        target[j] = p;
                        q[j] = self.scores[k];
                        v[j] = self.values[id];
                        if let Some(mu) = path.behavior {
                            behavior[j] = mu[i];
                        }
                    }
                }
                if check
                    && let Some(mask) = self.eligible
                    && slots[start..end]
                        .iter()
                        .any(|&k| k != u32::MAX && !mask[k as usize])
                {
                    return false;
                }
            } else {
                for (j, &action) in path.next_actions[start..end].iter().enumerate() {
                    let i = start + j;
                    if discounts[j] == 0. {
                        v[j] = 0.;
                    } else {
                        let id = path.successors.map_or(i, |ids| ids[i] as usize);
                        let Some(&value) = self.values.get(id) else {
                            return false;
                        };
                        v[j] = value;
                        if action != -1 {
                            if action as usize >= self.width {
                                return false;
                            }
                            let slot = id * self.width + action as usize;
                            let Some(pi) = self.policy.legal(i, slot, self.eligible) else {
                                return false;
                            };
                            target[j] = pi;
                            q[j] = self.scores[slot];
                            if let Some(mu) = path.behavior {
                                behavior[j] = mu[i];
                            }
                            continue;
                        }
                    }
                    target[j] = 0.;
                    q[j] = 0.;
                    behavior[j] = 1.;
                }
            }
            for (j, result) in out.as_chunks_mut::<4>().0.iter_mut().enumerate() {
                let get = |xs: &[f64]| load(&xs.as_chunks::<4>().0[j], &|x| *x);
                let r = get(rewards);
                let d = get(discounts);
                if !RECORDED {
                    good = _mm256_and_pd(good, _mm256_and_pd(unit(d), finite(r)));
                }
                let pi = get(&target);
                let probability = if path.behavior.is_some() {
                    let mu = get(&behavior);
                    if RECORDED {
                        good = _mm256_and_pd(good, unit(pi));
                        _mm256_div_pd(_mm256_min_pd(pi, mu), mu)
                    } else {
                        clipped(pi, mu, &mut good)
                    }
                } else {
                    pi
                };
                let weight = _mm256_mul_pd(rate, probability);
                let factor = _mm256_mul_pd(gamma, d);
                let value = get(&v);
                let score = get(&q);
                let updated = advance(r, factor, value, score, weight, get(later));
                good = _mm256_and_pd(good, finite(updated));
                store(result, updated);
            }
            start = end;
        }
        _mm256_movemask_pd(good) == 15
    }
}
