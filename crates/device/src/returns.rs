//! Contiguous time-major batches of scalar trajectories. Lanes are independent. Each step reads the return of its successor.

use crate::Error;
use arbolearn::rl::{
    End, Transition,
    returns::{Lambda, Trace},
};

use std::mem::MaybeUninit;

// Reuse the geometry of replay lookups. Each snapshot supplies
// fresh probabilities, baselines, scores and eligibility.
#[derive(Clone, Debug)]
struct Slots {
    rows: usize,
    width: usize,
    offsets: Vec<u32>,
}

impl Slots {
    fn for_batch(
        &self,
        batch: &DecisionBatch<impl AsRef<[f64]>>,
        players: usize,
    ) -> Option<&[u32]> {
        (batch.shape() == (self.rows, self.width, players)).then_some(&self.offsets)
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2;
#[cfg(target_arch = "x86_64")]
mod avx512;
mod columns;
mod compensated;
mod decisions;
mod edges;
mod order;
pub(crate) mod pair;
mod steps;
mod sweep;
mod uniform;
mod vtrace;
pub use columns::TraceColumns;
pub use decisions::{DecisionBatch, DecisionSteps, SharedColumn, VTraceSteps};
pub use steps::{ActionSteps, TraceSteps};
pub use vtrace::VTraceColumns;

/// A frozen batch of aligned Tree Backup, Retrace or V-trace inputs. For state targets see [`VTraceColumns`] or [`VTraceSteps`]. Consecutive observations from the same lane are `lanes` rows apart, as when appending successive calls to `step_batch`. Input and output order are both `[time, lane]`. Estimates belong to the target policy. The behavior policy can vary between decisions.
///
/// The preparation pass resolves the next recorded action, resets at episode boundaries, and validates the inputs. Reuse the batch with different discounts and lambda weights. For a single trajectory or a single pass use [`arbolearn::rl::returns::off_policy_returns`].
pub struct TraceBatch {
    pub(crate) lanes: usize,
    pub(crate) len: usize,
    // Distance between adjacent time-major columns in host memory.
    stride: usize,
    // Large host state snapshots can store the final time slice first.
    reversed: bool,
    // A GPU upload or a compensated pass never needs the CPU scan plan.
    uniform: std::sync::OnceLock<Option<uniform::Uniform>>,
    // Rewards, discounts, then optional successor values, action estimates, and weights.
    // A state lookup shares the successor prediction and the next baseline. It omits the duplicate estimates.
    pub(crate) data: Vec<f64>,
}

impl TraceBatch {
    /// Use the estimate from the following row in the same lane. At a time limit or the end of a window, `bootstrap` receives the current flat row index and its final observation. Terminal and zero discount rows call neither function.
    ///
    /// # Errors
    ///
    /// Expects a nonempty rectangle and valid inputs for any gamma and lambda. [`Error::Transition`] reports the flat input index that supplied the invalid quantity.
    pub fn new<O, A, I>(
        rows: &[Transition<O, A, f64, I>],
        lanes: usize,
        mut estimate: impl FnMut(&Transition<O, A, f64, I>) -> Trace,
        mut bootstrap: impl FnMut(usize, &O) -> f64,
    ) -> Result<Self, Error> {
        Self::prepare(rows.len(), lanes, |i, one| {
            let step = &rows.get(i).ok_or(Error::Dimensions)?.next;
            if !step.reward.is_finite() || !(0.0..=1.0).contains(&step.discount) {
                return Err(Error::Transition { row: i });
            }
            let d = step.continuation();
            let (v, q, c) = if d == 0. {
                (0., 0., 0.)
            } else if step.end == End::Continuing
                && let Some(next) = rows.get(i + lanes)
            {
                estimate(next)
                    .terms(one)
                    .map_err(|_| Error::Transition { row: i + lanes })?
            } else {
                let v = bootstrap(i, &step.observation);
                if !v.is_finite() {
                    return Err(Error::Transition { row: i });
                }
                (v, 0., 0.)
            };
            Ok([step.reward, d, v, q, c])
        })
    }

    /// Accept frozen numerical inputs directly, with the same time offsets as RLax. Rewards, discounts before gamma, and next state values have shape `[steps, lanes]`. The remaining arrays refer to the recorded action at the following step and have shape `[steps - 1, lanes]`. All slices are flat in time-major order.
    ///
    /// Supply behavior probabilities for Retrace. Omit them for Tree Backup. At a terminal set discount to zero. At an internal time limit supply the final value and set target to zero and behavior to one to cut the trace. The last step in each lane always bootstraps without another action.
    ///
    /// # Errors
    ///
    /// Rejects inconsistent sizes and invalid inputs on live branches. Row indices refer to the entering transition.
    pub fn from_columns(
        lanes: usize,
        rewards: &[f64],
        discounts: &[f64],
        values: &[f64],
        q: &[f64],
        target: &[f64],
        behavior: Option<&[f64]>,
    ) -> Result<Self, Error> {
        TraceColumns {
            lanes,
            rewards,
            discounts,
            values,
            q,
            target,
            behavior,
        }
        .prepare()
    }

    fn prepare(
        n: usize,
        lanes: usize,
        mut read: impl FnMut(usize, Lambda) -> Result<[f64; 5], Error>,
    ) -> Result<Self, Error> {
        dimensions(n, lanes)?;
        let one = Lambda::new(1.).map_err(|_| Error::Config)?;
        let stride = host_stride(n);
        let mut data = vec![0.; 5 * stride];
        let columns = planes(&mut data, stride).map(|x| x.split_at_mut(n).0);
        fill(columns, 0, n, |i| read(i, one))?;
        Ok(Self::from_planes(lanes, n, stride, data))
    }

    // Resolve a set of independent root references in parallel. The scan still follows time order inside each lane.
    fn gather<const UPLOAD: bool, const P: usize>(
        n: usize,
        lanes: usize,
        workers: usize,
        read: impl Fn(usize) -> Result<[f64; P], Error> + Sync,
    ) -> Result<Self, Error> {
        Self::gather_groups::<UPLOAD, P, 1>(n, lanes, workers, |i| {
            read(i).map(|row| row.map(|x| [x]))
        })
    }

    // Emit all W payoff coordinates of one decision at once. Each output plane still has the same contiguous time-major scalar representation.
    fn gather_groups<const UPLOAD: bool, const P: usize, const W: usize>(
        n: usize,
        lanes: usize,
        workers: usize,
        read: impl Fn(usize) -> Result<[[f64; W]; P], Error> + Sync,
    ) -> Result<Self, Error> {
        let len = n.checked_mul(W).ok_or(Error::Dimensions)?;
        let lanes = lanes.checked_mul(W).ok_or(Error::Dimensions)?;
        dimensions(len, lanes)?;
        assert!(matches!(P, 2 | 4 | 5));
        // A lookup on the device can detect an earlier unavailable action. Mark invalid host rows with an impossible task discount and safe dummy indices. The lookup reduces both kinds of failure in time order before exposing a batch.
        let read = |i| match read(i) {
            Err(Error::Transition { .. }) if UPLOAD => {
                Ok(std::array::from_fn(|i| [if i == 1 { -1. } else { 0. }; W]))
            }
            row => row,
        };
        let workers = crate::workers::Workers::new(workers);
        let data = if workers.limit == 1 {
            let mut data = vec![[0.; W]; P * n];
            fill(planes(&mut data, n), 0, n, read)?;
            data
        } else {
            // Each worker first touches its own output pages. Avoid clearing the entire buffer on the calling thread.
            let mut data = Box::<[[f64; W]]>::new_uninit_slice(P * n);
            let size = n.div_ceil(workers.limit);
            let mut status = vec![Err(Error::Dimensions); n.div_ceil(size)];
            let mut chunks = planes(&mut data, n).map(|x| x.chunks_mut(size));
            let jobs = status.iter_mut().enumerate().map(|(i, result)| {
                let slices = chunks.each_mut().map(|it| it.next().unwrap_or_default());
                (i * size, slices, result)
            });
            workers.each(jobs, |(start, slices, result)| {
                *result = fill(slices, start, size.min(n - start), |j| {
                    read(j).map(|row| row.map(MaybeUninit::new))
                })
            });
            for result in status {
                result?;
            }
            // SAFETY: dimensions checked P*n*W. Chunks partition all P equal planes. fill checks every chunk length, including short tails. Each status starts as an error and becomes Ok only after fill writes every cell in its chunk. All workers have joined. A panic or a failed read cannot reach this point.
            unsafe { data.assume_init() }.into_vec()
        };
        Ok(Self::dense(lanes, len, data.into_flattened()))
    }

    fn dense(lanes: usize, len: usize, data: Vec<f64>) -> Self {
        Self::from_planes(lanes, len, len, data)
    }

    // Keep the device representation dense. In particular, can_split and
    // the kernels infer the plane count from the exact payload length.
    pub(crate) fn into_dense(mut self) -> Vec<f64> {
        if self.reversed {
            self.flip_time();
        }
        if self.stride != self.len {
            let count = self.data.len() / self.stride;
            for i in 1..count {
                let start = i * self.stride;
                self.data.copy_within(start..start + self.len, i * self.len);
            }
            self.data.truncate(count * self.len);
        }
        self.data
    }

    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn copy_dense(&self) -> Vec<f64> {
        if self.stride == self.len && !self.reversed {
            return self.data.clone();
        }
        let mut result = Vec::with_capacity(self.input_bytes() / size_of::<f64>());
        for plane in self.data.chunks_exact(self.stride) {
            let rows = plane.split_at(self.len).0;
            if self.reversed {
                for row in rows.rchunks_exact(self.lanes) {
                    result.extend_from_slice(row);
                }
            } else {
                result.extend_from_slice(rows);
            }
        }
        result
    }

    /// Number of steps and number of independent lanes.
    pub fn shape(&self) -> (usize, usize) {
        (self.len / self.lanes, self.lanes)
    }

    /// Number of bytes in the frozen numeric columns, excluding column and allocator padding, outputs, and workspace. Each time and lane stores two numbers for ordinary edges, four for shared successor predictions, or five for independent action estimates.
    #[must_use]
    pub fn input_bytes(&self) -> usize {
        (self.data.len() / self.stride) * self.len * size_of::<f64>()
    }

    /// Run a reverse scan, processing all lanes of a step together.
    ///
    /// # Errors
    ///
    /// Rejects gamma or lambda outside `[0, 1]` or any non-finite result.
    pub fn run(&self, gamma: f64, lambda: f64) -> Result<Vec<f64>, Error> {
        validate(gamma, lambda)?;
        let mut out = vec![0.; self.len];
        self.scan(gamma, lambda, &mut out)?;
        Ok(out)
    }

    /// Run the same scan as [`Self::run`] using caller-owned storage. This needs no temporary trajectory. The buffer must have one entry for each time and lane in time-major order.
    ///
    /// # Errors
    ///
    /// Checks the output length as well as the parameters and returns. Discard the output after a numerical error.
    pub fn write_into(&self, gamma: f64, lambda: f64, output: &mut [f64]) -> Result<(), Error> {
        if output.len() != self.len {
            return Err(Error::Dimensions);
        }
        validate(gamma, lambda)?;
        self.scan(gamma, lambda, output)
    }

    fn scan(&self, gamma: f64, lambda: f64, output: &mut [f64]) -> Result<(), Error> {
        if gamma == 0. || (lambda == 0. && self.only_edges()) {
            self.copy_rewards(output);
            return Ok(());
        }
        if let Some(kind) = self.uniform.get_or_init(|| uniform::Uniform::detect(self))
            && kind.try_write(self, gamma, lambda, output)
        {
            return Ok(());
        }
        if self.only_edges() {
            return self.write_edges(gamma, lambda, output);
        }
        self.columns()
            .write_validated(gamma, lambda, output, self.reversed)
    }

    // Return full-length planes, including the zero weight on the last row. An ordinary edge has only a reward and a discount.
    fn planes(&self) -> [&[f64]; 5] {
        let mut columns = self
            .data
            .chunks_exact(self.stride)
            .map(|x| x.split_at(self.len).0);
        let [r, d, v, q, c] = std::array::from_fn(|_| columns.next().unwrap_or_default());
        if c.is_empty() {
            [r, d, v, v, q]
        } else {
            [r, d, v, q, c]
        }
    }

    fn columns(&self) -> TraceColumns<'_> {
        // Reversed snapshots include the last (closed) row at index
        // zero. The checked sweep skips it before reading action terms.
        let m = if self.reversed {
            self.len
        } else {
            self.len - self.lanes
        };
        let [rewards, discounts, values, q, target] = self.planes();
        TraceColumns {
            lanes: self.lanes,
            rewards,
            discounts,
            values,
            q: q.split_at(m).0,
            target: target.split_at(m).0,
            behavior: None,
        }
    }
}

fn planes<T, const P: usize>(data: &mut [T], n: usize) -> [&mut [T]; P] {
    let mut it = data.chunks_exact_mut(n);
    std::array::from_fn(|_| it.next().unwrap_or_default())
}

// All planes have the same checked length. Each read produces a full row.
#[allow(clippy::indexing_slicing)]
fn fill<T, const P: usize>(
    mut planes: [&mut [T]; P],
    offset: usize,
    len: usize,
    mut read: impl FnMut(usize) -> Result<[T; P], Error>,
) -> Result<(), Error> {
    if planes.iter().any(|x| x.len() != len) {
        return Err(Error::Dimensions);
    }
    for i in 0..len {
        for (plane, value) in planes.iter_mut().zip(read(offset + i)?) {
            plane[i] = value;
        }
    }
    Ok(())
}

fn gather_workers(workers: usize, slots: usize, steps: usize) -> usize {
    // Looking up arbitrary actions in a large score and policy table often costs two cache misses. Amortize the cost of scheduling small tables or starting new threads.
    let chunk = if cfg!(feature = "pool") && slots >= 65536 {
        1024
    } else {
        32768
    };
    workers.min((steps / chunk).max(1))
}

// On AArch64, power-of-two distances between five concurrent streams
// can create severe cache conflicts in a reverse scan. Offset adjacent
// columns for large aligned windows only. Keep compact transfers and all
// other shapes unchanged. Reserve the same overflow headroom as dimensions.
fn host_stride(n: usize) -> usize {
    if cfg!(target_arch = "aarch64")
        && n >= 32768
        && n.is_multiple_of(4096)
        && n <= isize::MAX as usize / size_of::<[f64; 5]>() - 384
    {
        n + 384
    } else {
        n
    }
}

fn dimensions(n: usize, lanes: usize) -> Result<(), Error> {
    if lanes == 0
        || n == 0
        || !n.is_multiple_of(lanes)
        || n > u32::MAX as usize / 5
        || n > isize::MAX as usize / size_of::<[f64; 5]>()
    {
        return Err(Error::Dimensions);
    }
    Ok(())
}

pub(crate) fn validate(gamma: f64, lambda: f64) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&gamma) || !(0.0..=1.0).contains(&lambda) {
        return Err(Error::Config);
    }
    Ok(())
}

pub(crate) fn checked(out: &[f64]) -> Result<(), Error> {
    // Check finite results in parallel lanes before locating a rare error in time order.
    if !columns::all_finite(out)
        && let Some(row) = out.iter().position(|x| !x.is_finite())
    {
        return Err(Error::Numerical { row });
    }
    Ok(())
}

#[cfg(feature = "cuda")]
pub(crate) mod kernels;

#[cfg(test)]
mod layout_tests {
    use super::*;

    #[test]
    fn padding_never_reaches_a_scan_or_an_upload() {
        // Force both strides even on targets where the column allocator
        // always chooses a compact layout.
        let n = 60;
        let lanes = 4;
        let rewards: Vec<_> = (0..n).map(|i| i as f64 / 17.).collect();
        let predictions = rewards.iter().copied().rev().collect::<Vec<_>>();
        let target = vec![0.7; n - lanes];
        let discounts = vec![0.95; n];
        for shared in [false, true] {
            let q = if shared { &rewards } else { &predictions };
            let inputs = TraceColumns {
                lanes,
                rewards: &rewards,
                discounts: &discounts,
                values: &rewards,
                q: q.split_at(n - lanes).0,
                target: &target,
                behavior: None,
            };
            let dense = inputs.prepare().unwrap();
            let count = if shared { 4 } else { 5 };
            assert_eq!(dense.input_bytes(), count * n * size_of::<f64>());
            for stride in [n, n + 3, n + 384] {
                let (mut data, stride) = inputs
                    .pack(|x| *x, stride, |m| vec![0.; m], |data| Ok(data))
                    .unwrap();
                for column in data.chunks_exact_mut(stride) {
                    column.split_at_mut(n).1.fill(f64::NAN);
                }
                let batch = TraceBatch::from_planes(lanes, n, stride, data);
                assert_eq!(batch.input_bytes(), dense.input_bytes());
                assert_eq!(
                    batch.run(0.98, 0.85).unwrap(),
                    dense.run(0.98, 0.85).unwrap()
                );
                assert_eq!(
                    batch.run_compensated(0.98, 0.85).unwrap(),
                    dense.run_compensated(0.98, 0.85).unwrap()
                );
                assert_eq!(batch.copy_dense(), dense.data);
                assert_eq!(batch.into_dense(), dense.data);
            }
        }
    }
}
