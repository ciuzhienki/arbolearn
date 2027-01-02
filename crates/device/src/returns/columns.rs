//! A borrowed view for a single CPU pass or a reusable frozen batch.

mod narrow;
mod pack;
#[cfg(any(feature = "cuda", test))]
mod transport;

use super::{TraceBatch, checked, dimensions, validate};
use crate::Error;
use arbolearn::{
    rl::returns::{Lambda, Trace},
    utility::{Backup, Continuation},
};

// When `|G - Q| <= sqrt(f64::EPSILON) * |Q|`, subtract the prediction `Q` from the sampled return `G` before scaling. The difference is exact in this range. Rounding `V - c * Q` first can lose all of `V`.
// Far from `Q`, use the usual affine edge to preserve the opposite cancellation when `V` and `Q` agree. Keep the AVX and CUDA paths in sync.
pub(super) const NEAR_PREDICTION: f64 = 1. / 67_108_864.;

// Share the step between dense columns, fixed-width lanes, and lookups in a live search snapshot. Compute the affine coefficient independently of the previous return to shorten the dependency chain.
// The retry pass also handles masked inputs and overflowing partial sums.
#[inline(always)]
pub(super) fn advance<const SHARED: bool, const CUT: bool>(
    r: f64,
    d: f64,
    v: f64,
    q: f64,
    weight: f64,
    later: f64,
) -> f64 {
    if CUT && d == 0. {
        return r;
    }
    let keep = d * weight;
    let change = later - q;
    let near = change.abs() <= (NEAR_PREDICTION * q).abs();
    let start = if CUT {
        // The product of a positive discount and a positive weight can round to zero. An exact prediction still has to cancel against the sampled return before scaling.
        if weight == 0. {
            return d.mul_add(v, r);
        }
        if near {
            d.mul_add(v, r)
        } else {
            Backup {
                reward: r,
                discount: d,
            }
            .then_target(v, q, weight)
            .reward
        }
    } else {
        let correction = if SHARED {
            (1. - weight) * v
        } else {
            Backup::from_target(v, q, weight).reward
        };
        let rounded = d.mul_add(std::hint::select_unpredictable(near, v, correction), r);
        // Match Backup::then_target. Re-centering at Q already avoids
        // the rounded correction when the prediction is accurate.
        if !near && weight != 0. && rounded.abs() < r.abs() {
            super::pair::intercept(r, d, v, q, weight, false).high
        } else {
            rounded
        }
    };
    let tail = std::hint::select_unpredictable(near, change, later);
    if CUT && !start.is_finite() && later.is_finite() {
        return recover(r, d, v, q, weight, later);
    }
    keep.mul_add(tail, start)
}

/// Time-major numerical predictions for Tree Backup or Retrace. See [`TraceBatch::from_columns`] for alignment, boundaries, and shapes. All inputs are checked before use, including when only one discount is requested.
#[derive(Clone, Copy, Debug)]
pub struct TraceColumns<'a, Number = f64> {
    pub lanes: usize,
    /// Rewards, task discounts before gamma, and next observation values contain `steps * lanes` entries each.
    pub rewards: &'a [Number],
    pub discounts: &'a [Number],
    pub values: &'a [Number],
    /// Action values and probabilities describe the next recorded action. Each has `(steps - 1) * lanes` entries.
    pub q: &'a [Number],
    pub target: &'a [Number],
    /// Supply the behavior probability for Retrace, or leave it out for Tree Backup.
    pub behavior: Option<&'a [Number]>,
}

impl TraceColumns<'_> {
    /// Check the inputs and run a single CPU pass. Regular finite inputs need no intermediate copy.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::prepare`] followed by [`TraceBatch::run`].
    pub fn run(self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        self.run_with(gamma, lambda, |x| *x)
    }

    /// Run [`Self::run`] into an existing time-major output. Each reward has one output. Previous contents are ignored.
    ///
    /// # Errors
    ///
    /// Same checks as [`Self::run`] plus the output length. Discard the contents on failure.
    pub fn write_into(self, gamma: f64, lambda: f64, out: &mut [f64]) -> Result<(), Error> {
        self.write_into_with(gamma, lambda, out, |x| *x)
    }

    /// Freeze the inputs for several CPU passes or one GPU upload.
    ///
    /// # Errors
    ///
    /// Rejects invalid dimensions and invalid inputs on live branches, reporting the first offending flat row.
    pub fn prepare(self) -> Result<TraceBatch, Error> {
        self.prepare_with(|x| *x)
    }

    pub(super) fn write_validated(
        self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        reversed: bool,
    ) -> Result<(), Error> {
        self.write_checked(gamma, lambda, out, |x| *x, reversed)
    }
}

impl<N> TraceColumns<'_, N> {
    /// Compute directly from borrowed numeric storage. Keep the inputs and decoded values fixed during the scan, including validation and retries.
    ///
    /// # Errors
    ///
    /// Same checks as [`TraceColumns::run`] on the decoded numbers.
    pub fn run_with(
        self,
        gamma: f64,
        lambda: f64,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<Vec<f64>, Error> {
        if self.regular(number)? {
            self.run_checked(gamma, lambda, number)
        } else {
            self.masked(number)?.run(gamma, lambda)
        }
    }

    /// Like [`TraceColumns::write_into`] with a stable numeric decoder.
    ///
    /// # Errors
    ///
    /// Same as [`TraceColumns::write_into`] with the decoded inputs.
    pub fn write_into_with(
        self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<(), Error> {
        if out.len() != self.rewards.len() {
            return Err(Error::Dimensions);
        }
        if self.regular(number)? {
            validate(gamma, lambda)?;
            self.write_checked(gamma, lambda, out, number, false)
        } else {
            self.masked(number)?.write_into(gamma, lambda, out)
        }
    }

    /// Freeze numeric columns from other layouts such as `f32` and borrowed cells. The returned batch owns its data. Read each input consistently until this method returns.
    ///
    /// # Errors
    ///
    /// Same checks as [`TraceColumns::prepare`] on the decoded numbers.
    pub fn prepare_with(self, number: impl Fn(&N) -> f64 + Copy) -> Result<TraceBatch, Error> {
        let lanes = self.lanes;
        let len = self.rewards.len();
        let stride = super::host_stride(len);
        let (data, stride) = self.pack(number, stride, |n| vec![0.; n], |data| Ok(data))?;
        Ok(TraceBatch::from_planes(lanes, len, stride, data))
    }

    fn shape(&self) -> Result<(), Error> {
        let n = self.rewards.len();
        dimensions(n, self.lanes)?;
        let m = n - self.lanes;
        if self.discounts.len() != n
            || self.values.len() != n
            || self.q.len() != m
            || self.target.len() != m
            || self.behavior.is_some_and(|b| b.len() != m)
        {
            return Err(Error::Dimensions);
        }
        Ok(())
    }

    // Let the compiler check several entries at a time. An exceptional entry may be on a closed branch. The row-wise fallback knows which fields matter and preserves the index of the first real error.
    fn regular(&self, number: impl Fn(&N) -> f64 + Copy) -> Result<bool, Error> {
        self.shape()?;
        let all = |data: &[N], test: fn(f64) -> bool| {
            data.iter().map(number).fold(true, |ok, x| ok & test(x))
        };
        Ok(all(self.rewards, f64::is_finite)
            && all(self.discounts, unit)
            && all(self.values, f64::is_finite)
            && all(self.q, f64::is_finite)
            && all(self.target, unit)
            && self.behavior.is_none_or(|b| all(b, probability)))
    }

    fn masked(self, number: impl Fn(&N) -> f64 + Copy) -> Result<TraceBatch, Error> {
        let Self {
            lanes,
            rewards,
            discounts,
            values,
            q,
            target,
            behavior,
        } = self;
        let n = rewards.len();
        let m = n - lanes;
        TraceBatch::prepare(n, lanes, |i, one| {
            let get = |x: &[N]| x.get(i).map(number).ok_or(Error::Dimensions);
            let (r, d) = (get(rewards)?, get(discounts)?);
            let error = Error::Transition { row: i };
            if !r.is_finite() || !(0.0..=1.0).contains(&d) {
                return Err(error);
            }
            if d == 0. {
                return Ok([r, d, 0., 0., 0.]);
            }
            let v = get(values)?;
            if i >= m {
                if !v.is_finite() {
                    return Err(error);
                }
                return Ok([r, d, v, 0., 0.]);
            }
            let trace = if let Some(mu) = behavior {
                Trace::retrace(v, get(q)?, get(target)?, get(mu)?)
            } else {
                Trace::tree_backup(v, get(q)?, get(target)?)
            };
            let (v, q, c) = trace.terms(one).map_err(|_| error)?;
            Ok([r, d, v, q, c])
        })
    }

    fn run_checked(
        self,
        gamma: f64,
        lambda: f64,
        number: impl Fn(&N) -> f64 + Copy,
    ) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        if gamma == 0. {
            return Ok(self.rewards.iter().map(number).collect());
        }
        let mut out = vec![0.; self.rewards.len()];
        self.write_checked(gamma, lambda, &mut out, number, false)?;
        Ok(out)
    }

    fn write_checked(
        self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
        reversed: bool,
    ) -> Result<(), Error> {
        if gamma == 0. {
            for (slot, x) in out.iter_mut().zip(self.rewards) {
                *slot = number(x);
            }
            return Ok(());
        }
        #[cfg(target_arch = "x86_64")]
        let wide = super::avx2::has_fma();
        #[cfg(target_arch = "x86_64")]
        if wide {
            // SAFETY: Runtime detection covers both AVX2 and FMA.
            unsafe { self.wide(gamma, lambda, out, number, reversed) }
        } else {
            self.regular_sweep(gamma, lambda, out, number, reversed);
        }
        #[cfg(not(target_arch = "x86_64"))]
        self.regular_sweep(gamma, lambda, out, number, reversed);
        // The ordinary sweep always multiplies the next return, even by zero. Every non-finite result reaches the first entry in its lane. Only the recovery sweep observes explicit cuts and therefore needs to check the whole output for the first error.
        if !all_finite(out.split_at(self.lanes).0) {
            self.sweep::<true, false>(gamma, lambda, out, number, reversed);
            checked(out)?;
        }
        Ok(())
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,fma")]
    fn wide(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
        reversed: bool,
    ) {
        self.regular_sweep(gamma, lambda, out, number, reversed);
    }

    // A shared successor and baseline permit direct interpolation for every live edge.
    #[inline(always)]
    fn regular_sweep(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
        reversed: bool,
    ) {
        if !reversed {
            match self.lanes {
                1 => return self.narrow::<1>(gamma, lambda, out, number),
                2 => return self.narrow::<2>(gamma, lambda, out, number),
                3 => return self.narrow::<3>(gamma, lambda, out, number),
                4 => return self.narrow::<4>(gamma, lambda, out, number),
                8 => return self.narrow::<8>(gamma, lambda, out, number),
                _ => {}
            }
        }
        if self.values.as_ptr() == self.q.as_ptr() && self.behavior.is_none() {
            self.sweep::<false, true>(gamma, lambda, out, number, reversed);
        } else {
            self.sweep::<false, false>(gamma, lambda, out, number, reversed);
        }
    }

    // All lengths were checked or supplied by TraceBatch. Split whole rows before evaluating their independent coordinates.
    #[allow(clippy::indexing_slicing)]
    #[inline(always)]
    fn sweep<const CUT: bool, const SHARED: bool>(
        &self,
        gamma: f64,
        lambda: f64,
        out: &mut [f64],
        number: impl Fn(&N) -> f64 + Copy,
        reversed: bool,
    ) {
        let b = self.lanes;
        // Reverse before numbering so the iterator need not recompute the
        // remaining row count at each step. Output always stays in time order.
        let mut steps = out.chunks_exact_mut(b).rev();
        let Some(mut next) = steps.next() else {
            return;
        };
        let last = steps.len();
        for (j, cell) in next.iter_mut().enumerate() {
            let i = if reversed { j } else { last * b + j };
            let d = gamma * number(&self.discounts[i]);
            *cell = d.mul_add(number(&self.values[i]), number(&self.rewards[i]));
        }
        for (step, dst) in steps.enumerate() {
            let t = if reversed { step + 1 } else { last - 1 - step };
            let i = t * b;
            // Keep each slice's common length visible to the optimizer.
            let r = &self.rewards[i..i + b];
            let d = &self.discounts[i..i + b];
            let v = &self.values[i..i + b];
            let q = &self.q[i..i + b];
            let pi = &self.target[i..i + b];
            let later = &next[..b];
            let mu = self.behavior.map(|x| &x[i..i + b]);
            for (j, cell) in dst[..b].iter_mut().enumerate() {
                let r = number(&r[j]);
                let v = number(&v[j]);
                let q = number(&q[j]);
                let pi = number(&pi[j]);
                let factor = gamma * number(&d[j]);
                let weight = lambda
                    * if SHARED {
                        pi
                    } else {
                        mu.map_or(pi, |p| clipped(pi, number(&p[j])))
                    };
                *cell = advance::<SHARED, CUT>(r, factor, v, q, weight, later[j]);
            }
            next = dst;
        }
    }
}

#[inline]
#[allow(clippy::manual_range_contains)] // Both comparisons feed the SIMD reduction.
pub(super) fn unit(x: f64) -> bool {
    (0. <= x) & (x <= 1.)
}

#[inline]
pub(super) fn probability(x: f64) -> bool {
    (0. < x) & (x <= 1.)
}

// Capture and check each entry together. A bitwise reduction lets the compiler process multiple lanes without a branch per element.
#[inline]
pub(super) fn copy_checked<N>(
    dest: &mut [f64],
    values: &[N],
    number: impl Fn(&N) -> f64,
    valid: impl Fn(f64) -> bool,
) -> bool {
    let mut good = true;
    for (slot, value) in dest.iter_mut().zip(values) {
        let x = number(value);
        *slot = x;
        good &= valid(x);
    }
    good
}

#[cold]
fn recover(reward: f64, discount: f64, v: f64, q: f64, weight: f64, later: f64) -> f64 {
    let step = Backup { reward, discount };
    Lambda::new(weight)
        .and_then(|decay| {
            Trace::tree_backup(v, q, 1.).backup(step, decay, Continuation::new(later))
        })
        .map_or(f64::NAN, Continuation::value)
}

// A small difference can become the entire return after cancellation. Never use a tolerance.
#[inline]
pub(super) fn same_prediction(value: f64, q: f64, weight: f64) -> bool {
    (weight == 0.) | (value.to_bits() == q.to_bits())
}

#[inline]
pub(super) fn clipped(target: f64, behavior: f64) -> f64 {
    if target >= behavior {
        1.
    } else {
        target / behavior
    }
}

pub(super) fn all(values: &[f64], valid: impl Fn(f64) -> bool) -> bool {
    values.iter().fold(true, |ok, &v| ok & valid(v))
}

#[inline]
pub(super) fn all_finite(values: &[f64]) -> bool {
    #[cfg(target_arch = "x86_64")]
    if values.len() >= 256 {
        use super::{avx2, avx512};
        if avx512::available() {
            // SAFETY: AVX-512F and DQ were detected. The function handles its incomplete final group separately.
            return unsafe { avx512::all_finite(values) };
        }
        if std::is_x86_feature_detected!("avx2") {
            // SAFETY: AVX2 was detected. No input alignment required.
            return unsafe { avx2::all_finite(values) };
        }
    }
    all(values, f64::is_finite)
}

#[cfg(test)]
mod validation;
