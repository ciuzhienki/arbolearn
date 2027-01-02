//! Gather a short strip of single-player decisions into the same
//! vector backup used by contiguous V-trace trajectories.

use super::{Probabilities, Table, VTraceSteps};
#[cfg(target_arch = "aarch64")]
use crate::returns::vtrace::neon;

#[cfg(target_arch = "x86_64")]
mod x86;
#[cfg(target_arch = "x86_64")]
pub(super) use x86::paired;
#[cfg(target_arch = "x86_64")]
pub(super) const BLOCK: usize = 128;
#[cfg(target_arch = "aarch64")]
pub(super) const BLOCK: usize = 64;

#[inline]
pub(super) fn supported(width: usize) -> bool {
    #[cfg(target_arch = "x86_64")]
    return width >= 8
        && width.is_multiple_of(4)
        && std::is_x86_feature_detected!("avx2")
        && std::is_x86_feature_detected!("fma");
    #[cfg(target_arch = "aarch64")]
    return width.is_multiple_of(2);
}

impl Table<'_> {
    // The caller checked the step layout. Only the indirect indices
    // change during the gather. Check them before reading a prediction.
    #[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
    #[inline(never)]
    pub(super) fn strip<const CENTERED: bool, const ORDERED: bool>(
        &self,
        path: VTraceSteps<'_>,
        gamma: f64,
        lambda: f64,
        mut start: usize,
        dst: &mut [f64],
        tail: &[f64],
        scratch: &mut [[f64; BLOCK]; 3],
    ) -> bool {
        let root = |i: usize| path.roots.map_or(i, |ids| ids[i] as usize);
        let last = start + path.lanes >= path.actions.len();
        // A single block stays in the same scratch row across time.
        // The successor is the current value from the previous iteration.
        let reuse = dst.len() <= BLOCK;
        let rate = if last { 0. } else { lambda };
        #[cfg(target_arch = "x86_64")]
        if !ORDERED
            && reuse
            && path.bootstrap_roots.is_none()
            && let Probabilities::Dense(policy) = self.policy
        {
            // SAFETY: supported() checked AVX2 and FMA. One short
            // strip reuses the next step's baselines in lane order.
            return unsafe {
                if self.slots.is_some() {
                    x86::dense::<CENTERED, true>(
                        self, path, policy, gamma, rate, last, start, dst, tail, scratch,
                    )
                } else {
                    x86::dense::<CENTERED, false>(
                        self, path, policy, gamma, rate, last, start, dst, tail, scratch,
                    )
                }
            };
        }
        let [current, next, target] = scratch;
        for (out, later) in dst.chunks_mut(BLOCK).zip(tail.chunks(BLOCK)) {
            let width = out.len();
            let end = start + width;
            let recorded = self.slots.is_some() && (ORDERED || reuse);
            if recorded {
                let Some(slots) = self.slots else {
                    return false;
                };
                let Probabilities::Dense(policy) = self.policy else {
                    return false;
                };
                let offsets = &slots[start..end];
                // Keep irregular reads independent. Only a zero policy
                // entry can hide an unavailable decision.
                let mut zeros = false;
                for (dst, &slot) in target.iter_mut().zip(offsets) {
                    *dst = policy[slot as usize];
                    zeros |= *dst == 0.;
                }
                if zeros
                    && let Some(mask) = self.eligible
                    && offsets.iter().any(|&slot| !mask[slot as usize])
                {
                    return false;
                }
            }
            let (values, children) = if ORDERED {
                // Time-major decisions share the prediction column.
                // Gather only action probabilities. At a truncation the
                // final observation replaces the following reset value.
                if !recorded {
                    for (j, &action) in path.actions[start..end].iter().enumerate() {
                        if action as usize >= self.width {
                            return false;
                        }
                        let i = start + j;
                        let slot = i * self.width + action as usize;
                        let Some(pi) = self.policy.legal(i, slot, self.eligible) else {
                            return false;
                        };
                        target[j] = pi;
                    }
                }
                let child = if last {
                    if let Some(xs) = path.bootstrap {
                        &xs[start..end]
                    } else {
                        next[..width].fill(f64::NAN);
                        &next[..width]
                    }
                } else {
                    &self.values[start + path.lanes..end + path.lanes]
                };
                (&self.values[start..end], child)
            } else if recorded {
                if last {
                    if let Some(xs) = path.bootstrap {
                        next[..width].copy_from_slice(&xs[start..end]);
                    } else {
                        next[..width].fill(f64::NAN);
                    }
                } else {
                    continuation(path, start, &current[..width], next);
                }
                for (j, v) in current[..width].iter_mut().enumerate() {
                    *v = self.values[root(start + j)];
                }
                (&current[..width], &next[..width])
            } else if reuse && !last && path.bootstrap_roots.is_none() {
                // Gather only the current roots. All successors are
                // already in the previous strip, apart from explicit
                // final observations. Merge them as contiguous vectors.
                let end = start + width;
                continuation(path, start, &current[..width], next);
                for (j, &a) in path.actions[start..end].iter().enumerate() {
                    let i = start + j;
                    let id = root(i);
                    if id >= self.rows || a as usize >= self.width {
                        return false;
                    }
                    let Some(pi) =
                        self.policy
                            .legal(i, id * self.width + a as usize, self.eligible)
                    else {
                        return false;
                    };
                    target[j] = pi;
                    current[j] = self.values[id];
                }
                (&current[..width], &next[..width])
            } else {
                for j in 0..width {
                    let i = start + j;
                    let id = root(i);
                    let slot = path.actions[i] as usize;
                    if id >= self.rows || slot >= self.width {
                        return false;
                    }
                    let Some(pi) = self.policy.legal(i, id * self.width + slot, self.eligible)
                    else {
                        return false;
                    };
                    target[j] = pi;
                    next[j] = if !last && !path.cuts.is_some_and(|x| x[i]) {
                        if reuse {
                            current[j]
                        } else {
                            self.values[root(i + path.lanes)]
                        }
                    } else if let Some(ids) = path.bootstrap_roots {
                        self.values
                            .get(ids[i] as usize)
                            .copied()
                            .unwrap_or(f64::NAN)
                    } else {
                        path.bootstrap.map_or(f64::NAN, |x| x[i])
                    };
                    current[j] = self.values[id];
                }
                (&current[..width], &next[..width])
            };
            let columns = [
                &path.rewards[start..],
                &path.discounts[start..],
                values,
                children,
                &target[..],
                &path.behavior[start..],
                children,
            ];
            #[cfg(target_arch = "x86_64")]
            let run = if recorded {
                x86::row::<CENTERED, ORDERED, true>
            } else {
                x86::row::<CENTERED, ORDERED, false>
            };
            #[cfg(target_arch = "x86_64")]
            // SAFETY: The caller checked AVX2 and FMA with `supported`.
            // All chunks contain a multiple of four lanes.
            let valid = unsafe {
                run(
                    columns,
                    path.cuts.map(|cuts| &cuts[start..]),
                    path.bootstrap.map(|xs| &xs[start..]),
                    gamma,
                    rate,
                    out,
                    later,
                )
            };
            #[cfg(target_arch = "aarch64")]
            // SAFETY: Only compiled on AArch64 with NEON enabled. The
            // strip length and all of its chunks are even.
            let valid = unsafe {
                if let Some(cuts) = path.cuts {
                    neon::row::<_, _, true, CENTERED, true, ORDERED>(
                        columns,
                        &cuts[start..],
                        if ORDERED {
                            path.bootstrap.map(|xs| &xs[start..])
                        } else {
                            None
                        },
                        &|x| *x,
                        &|x| *x,
                        gamma,
                        rate,
                        out,
                        later,
                    )
                } else {
                    neon::row::<_, bool, false, CENTERED, true, false>(
                        columns,
                        &[],
                        None,
                        &|x| *x,
                        &|x| *x,
                        gamma,
                        rate,
                        out,
                        later,
                    )
                }
            };
            if !valid {
                return false;
            }
            start += width;
        }
        true
    }
}

// A cut uses the final observation before a reset. If no prediction
// was supplied, NaN triggers the slow check only for a live discount.
#[inline(always)]
#[allow(clippy::indexing_slicing)]
fn continuation(path: VTraceSteps<'_>, start: usize, following: &[f64], next: &mut [f64; BLOCK]) {
    let width = following.len();
    let Some(cuts) = path.cuts else {
        next[..width].copy_from_slice(following);
        return;
    };
    let end = start + width;
    let cuts = &cuts[start..end];
    let out = &mut next[..width];
    let bootstrap = path.bootstrap.map(|xs| &xs[start..end]);
    for j in 0..width {
        let final_value = bootstrap.map_or(f64::NAN, |xs| xs[j]);
        out[j] = std::hint::select_unpredictable(cuts[j], final_value, following[j]);
    }
}
