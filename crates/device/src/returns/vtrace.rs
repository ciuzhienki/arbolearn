//! Encode a state correction as a tree path. The next baseline can differ from the next decision's estimate.

use super::{TraceBatch, columns::all_finite, dimensions, host_stride, validate};
use crate::Error;

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
pub(super) mod centered;
#[cfg(any(feature = "cuda", test))]
mod compact;
mod freeze;
mod narrow;
mod parallel;
mod path;
mod write;
use parallel::Strip;

#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
pub(super) mod neon;
use arbolearn::{rl::returns::VTrace, utility::Backup};

/// State baselines and transitions for clipped V-trace or ordinary lambda returns. All arrays have shape `[steps, lanes]` and refer to the **current** action. Thresholds for the importance weights are one.
///
/// Supply both sets of probabilities to correct for the behavior policy. Omit both for an on-policy batch. The latter gives the value targets of generalized advantage estimation. For the corresponding advantages use [`Self::advantages`]. This keeps small rewards visible even when subtracting the baseline from a rounded target would erase them.
///
/// ```
/// use arbolearn_device::VTraceColumns;
/// let paths = VTraceColumns {
///     lanes:1, rewards:&[1., 8.], discounts:&[1., 0.],
///     values:&[3., 2.], next_values:&[2., 0.],
///     target:Some(&[0.5, 0.25]), behavior:Some(&[0.5, 0.5]), cuts:None,
/// };
/// // The last decision receives half of 8 and half of its baseline 2.
/// assert_eq!(paths.prepare()?.run(0.5, 1.)?,[3.5,5.]);
/// assert_eq!(paths.advantages(0.5, 1.)?,[0.5,3.]);
/// assert_eq!(paths.advantage_edges(0.5)?.run(1., 1.)?,[0.5,3.]);
/// # Ok::<(),arbolearn_device::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct VTraceColumns<'a, Number = f64, Flag = bool> {
    pub lanes: usize,
    pub rewards: &'a [Number],
    /// Task discounts before gamma. A zero closes the transition and ignores its next value.
    pub discounts: &'a [Number],
    /// The baseline at the current decision.
    pub values: &'a [Number],
    /// Baseline after each action, before any reset. Usually the following row's `values` within a lane.
    pub next_values: &'a [Number],
    /// Target probability of the recorded action, including the last action.
    pub target: Option<&'a [Number]>,
    /// Probability at collection time.
    pub behavior: Option<&'a [Number]>,
    /// Stop the correction here and bootstrap, for example at a time limit. The final step always cuts.
    pub cuts: Option<&'a [Flag]>,
}

impl VTraceColumns<'_> {
    /// Prepare once for repeated CPU or CUDA scans. The returned values are state targets. For a single chronological trajectory see [`arbolearn::rl::returns::vtrace`].
    ///
    /// # Errors
    ///
    /// Requires one nonempty rectangle per supplied array, finite rewards and baselines, and valid discounts and action probabilities. A closed transition still needs a current baseline and valid probabilities. Reports the first bad row in time-major order.
    pub fn prepare(self) -> Result<TraceBatch, Error> {
        self.prepare_with(|x| *x, |x| *x)
    }

    /// Validate and run a single CPU pass directly on the supplied planes. Does not allocate intermediate paths for ordinary finite inputs.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::prepare`] followed by [`TraceBatch::run`].
    pub fn run(self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        self.run_with(gamma, lambda, |x| *x, |x| *x)
    }

    /// Accumulate the centered edge rewards directly. Without probabilities this computes generalized advantage estimates. With both sets it returns the clipped V-trace corrections. A cut still uses the final prediction in `next_values`.
    ///
    /// # Errors
    ///
    /// Checks all live predictions, probabilities, and discounts. The residuals and outputs must fit in `f64`.
    pub fn advantages(self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        self.advantages_with(gamma, lambda, |x| *x, |x| *x)
    }

    /// Freeze [`VTrace::advantage_edge`] for repeated CPU or CUDA scans. Gamma has already been applied. Pass `1.` for gamma and the desired lambda to [`TraceBatch::run`].
    ///
    /// # Errors
    ///
    /// Checks shape, live inputs, gamma and residuals as in [`Self::advantages`].
    pub fn advantage_edges(self, gamma: f64) -> Result<TraceBatch, Error> {
        self.advantage_edges_with(gamma, |x| *x, |x| *x)
    }
}

impl<N, F> VTraceColumns<'_, N, F> {
    /// Like [`VTraceColumns::prepare`] with decoders for other storage formats, including single precision and byte masks. Keep the inputs fixed during the call.
    ///
    /// # Errors
    ///
    /// Checks shape and decoded values just like [`VTraceColumns::prepare`].
    pub fn prepare_with(
        &self,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<TraceBatch, Error> {
        self.frozen(None, number, flag)
    }

    /// Like [`VTraceColumns::run`] without having to convert a whole array before the scan. The decoders must return the same values throughout the call.
    ///
    /// # Errors
    ///
    /// Checks the decoded inputs, gamma, decay and outputs just like [`VTraceColumns::run`].
    pub fn run_with(
        &self,
        gamma: f64,
        lambda: f64,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<Vec<f64>, Error> {
        self.compute::<false>(gamma, lambda, number, flag)
    }

    /// Like [`VTraceColumns::advantage_edges`] with decoders for other storage formats.
    ///
    /// # Errors
    ///
    /// Same checks as [`VTraceColumns::advantage_edges`] on the decoded inputs.
    pub fn advantage_edges_with(
        &self,
        gamma: f64,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<TraceBatch, Error> {
        self.frozen(Some(gamma), number, flag)
    }

    /// Like [`VTraceColumns::advantages`] with decoders for other storage formats. Keep the inputs fixed during the call.
    ///
    /// # Errors
    ///
    /// Same checks as [`VTraceColumns::advantages`] on the decoded inputs.
    pub fn advantages_with(
        &self,
        gamma: f64,
        lambda: f64,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<Vec<f64>, Error> {
        self.compute::<true>(gamma, lambda, number, flag)
    }

    fn evaluate<const CENTERED: bool, const FREEZE: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        let n = self.rewards.len();
        if !FREEZE && self.lanes <= 3 {
            return self.short::<CENTERED>(gamma, lambda, out, &number, &flag);
        }
        // For stored edges the whole rectangle is independent. The second
        // plane receives discounts instead of a continuation from time t+1.
        let width = if FREEZE { n } else { self.lanes };
        let stride = if FREEZE { out.len() / 2 } else { n };
        let (dst, later) = out.split_at_mut(stride);
        let dst = dst.split_at_mut(n).0;
        // Most scans need only a small zero row for the final
        // continuation. Never seed it with a previous output.
        let mut small = [0.; 128];
        let mut large;
        let later = if FREEZE {
            later.split_at_mut(width).0
        } else if let Some(row) = small.get_mut(..width) {
            row
        } else {
            large = vec![0.; width];
            &mut large[..]
        };
        let rows = dst
            .chunks_exact_mut(width)
            .enumerate()
            .rev()
            .map(|(t, row)| (t * width, row));
        self.dispatch::<CENTERED, FREEZE>(gamma, lambda, Strip { later, rows }, number, flag)
    }

    fn dispatch<'a, const CENTERED: bool, const FREEZE: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if super::avx2::has_fma() {
            // SAFETY: Both enabled features are checked at runtime. The scan uses safe slice access.
            return unsafe { self.wide::<CENTERED, FREEZE>(gamma, lambda, out, number, flag) };
        }
        self.sweep::<CENTERED, FREEZE>(gamma, lambda, out, number, flag)
    }

    fn check_lengths(&self) -> Result<(), Error> {
        let n = self.rewards.len();
        dimensions(n, self.lanes)?;
        if self.discounts.len() != n
            || self.values.len() != n
            || self.next_values.len() != n
            || self.cuts.is_some_and(|cuts| cuts.len() != n)
        {
            return Err(Error::Dimensions);
        }
        match (self.target, self.behavior) {
            (None, None) => Ok(()),
            (Some(p), Some(mu)) if p.len() == n && mu.len() == n => Ok(()),
            _ => Err(Error::Dimensions),
        }
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn wide<'a, const CENTERED: bool, const FREEZE: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        // Use scalar FMA for short rows. A frozen snapshot has no time
        // dependency and vectorizes over a single contiguous strip.
        if !FREEZE && out.later.len() >= 4 {
            return self.four::<CENTERED, false>(gamma, lambda, out, &number, &flag);
        }
        self.sweep::<CENTERED, FREEZE>(gamma, lambda, out, number, flag)
    }

    #[inline(always)]
    fn sweep<'a, const CENTERED: bool, const FREEZE: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        match (self.target.is_some(), self.cuts.is_some()) {
            (true, true) => {
                self.scan::<CENTERED, FREEZE, true, true>(gamma, lambda, out, number, flag)
            }
            (true, false) => {
                self.scan::<CENTERED, FREEZE, true, false>(gamma, lambda, out, number, flag)
            }
            (false, true) => {
                self.scan::<CENTERED, FREEZE, false, true>(gamma, lambda, out, number, flag)
            }
            (false, false) => {
                self.scan::<CENTERED, FREEZE, false, false>(gamma, lambda, out, number, flag)
            }
        }
    }

    // Fuse VTrace::edge with its continuation. Decode complete time slices before the inner loop so the lanes have no data dependencies.
    // Use non-short-circuiting comparisons for SIMD validation. Keep
    // NEON variants separate so each loop gets its own inlining budget.
    #[allow(clippy::indexing_slicing, clippy::manual_range_contains)]
    #[cfg_attr(target_arch = "aarch64", inline(never))]
    #[cfg_attr(not(target_arch = "aarch64"), inline(always))]
    fn scan<'a, const CENTERED: bool, const FREEZE: bool, const OFF: bool, const CUT: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: Strip<'a, impl Iterator<Item = (usize, &'a mut [f64])>>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> bool {
        use std::hint::select_unpredictable as choose;
        let n = self.rewards.len();
        let stride = if FREEZE { n } else { self.lanes };
        let Strip { mut later, rows } = out;
        let b = later.len();
        let mut valid = true;
        let planes = [
            self.rewards,
            self.discounts,
            self.values,
            self.next_values,
            self.target.unwrap_or(self.values),
            self.behavior.unwrap_or(self.values),
        ];
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if !FREEZE && b == 8 && self.lanes == b {
            return neon::eight::<_, _, CUT, CENTERED, OFF>(
                planes,
                self.cuts.unwrap_or_default(),
                rows,
                &number,
                &flag,
                gamma,
                lambda,
            );
        }
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        if !FREEZE
            && !CENTERED
            && !OFF
            && b >= 16
            && b.is_multiple_of(8)
            && b == self.lanes
            && !lambda.is_sign_negative()
            && let Some(discount) = neon::fixed_discount::<_, CUT>(planes[1], gamma, &number)
        {
            // SAFETY: This branch is compiled only with NEON enabled.
            return unsafe {
                neon::state::<_, _, CUT>(
                    planes,
                    self.cuts.unwrap_or_default(),
                    rows,
                    later,
                    &number,
                    &flag,
                    discount,
                    lambda,
                )
            };
        }
        for (i, dst) in rows {
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if !FREEZE && n >= 65536 && size_of::<N>() == 8 {
                let length = stride.saturating_mul(256usize.div_ceil(b));
                if let Some(start) = i.checked_sub(length) {
                    neon::look_ahead::<_, OFF>(planes, start, b, self.lanes);
                }
            }
            let [r, d, v, next, pi, mu] = planes.map(|x| &x[i..i + b]);
            let (baseline, decay) = if i + stride >= n {
                (v, if FREEZE { 1. } else { 0. })
            } else {
                (&self.values[i + stride..i + stride + b], lambda)
            };
            let cuts = if CUT {
                &self.cuts.unwrap_or_default()[i..i + b]
            } else {
                &[]
            };
            let g = &mut later[..b];
            #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
            if !FREEZE && b.is_multiple_of(2) {
                // SAFETY: This call is compiled only with NEON enabled.
                valid &= unsafe {
                    neon::row::<_, _, CUT, CENTERED, OFF, false>(
                        [r, d, v, next, pi, mu, baseline],
                        cuts,
                        None,
                        &number,
                        &flag,
                        gamma,
                        decay,
                        dst,
                        g,
                    )
                };
                later = dst;
                continue;
            }
            for (j, cell) in dst[..b].iter_mut().enumerate() {
                let (reward, discount, value, child) = (
                    number(&r[j]),
                    number(&d[j]),
                    number(&v[j]),
                    number(&next[j]),
                );
                valid &=
                    reward.is_finite() & (discount >= 0.) & (discount <= 1.) & value.is_finite();
                let rho = if OFF {
                    let (p, mu) = (number(&pi[j]), number(&mu[j]));
                    valid &= (p >= 0.) & (p <= 1.) & (mu > 0.) & (mu <= 1.);
                    // Clip before division, even for subnormal mu. Interpolate from the closer endpoint as in VTrace::edge.
                    choose(p >= mu, mu, p) / mu
                } else {
                    1.
                };
                let effective = rho * discount;
                let factor = gamma * effective;
                let cut = CUT && flag(&cuts[j]);
                let w = choose(cut, 0., decay);
                if CENTERED {
                    let sampled = Backup {
                        reward,
                        discount: choose(factor == 0., 0., gamma * discount),
                    };
                    // A subnormal coefficient needs the same rounding order as the stored edge.
                    valid &= (factor == 0.) | (child.is_finite() & (factor >= f64::MIN_POSITIVE));
                    let delta = sampled.td_error(value, child);
                    if FREEZE {
                        *cell = rho * delta;
                        g[j] = factor * w;
                    } else {
                        *cell = (factor * w).mul_add(g[j], rho * delta);
                    }
                    continue;
                }
                let weighted = if OFF {
                    mixture(reward, value, rho)
                } else {
                    reward
                };
                if FREEZE {
                    *cell = weighted;
                    g[j] = factor;
                    valid &= weighted.is_finite();
                    continue;
                }
                let next = super::columns::advance::<false, false>(
                    weighted,
                    factor,
                    child,
                    number(&baseline[j]),
                    w,
                    g[j],
                );
                // A closed edge does not observe a successor. Keep checking
                // open edges at gamma zero, just as when preparing a batch.
                *cell = choose(effective == 0., weighted, next);
                valid &= cell.is_finite();
            }
            later = dst;
        }
        // Every centered backup multiplies the next advantage even
        // when the weight is zero. IEEE arithmetic carries any infinity
        // or NaN to the first row, including across cuts. Absolute
        // targets may discard a successor, so check them as we write.
        if CENTERED && !FREEZE {
            valid &= all_finite(later);
        }
        valid
    }
}

// A unit ratio selects the reward even when the unused difference
// from the baseline would overflow.
#[inline(always)]
fn mixture(reward: f64, value: f64, rho: f64) -> f64 {
    std::hint::select_unpredictable(rho == 1., reward, accepted(reward, value, rho))
}

// Match Lambda::mix on ordinary finite differences. Both fast scans retry the checked branch when a difference overflows.
#[inline(always)]
pub(super) fn accepted(reward: f64, value: f64, rho: f64) -> f64 {
    use std::hint::select_unpredictable as choose;
    let near = rho > 0.5;
    let start = choose(near, reward, value);
    let end = choose(near, value, reward);
    let weight = choose(near, 1. - rho, rho);
    weight.mul_add(end - start, start)
}
