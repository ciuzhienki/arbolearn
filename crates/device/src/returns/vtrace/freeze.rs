//! Pack ordinary state corrections with the same clipped interpolation as the direct scan.

use super::{Backup, Error, TraceBatch, VTrace, VTraceColumns, all_finite, host_stride, validate};
use std::hint::select_unpredictable as choose;

impl<N, F> VTraceColumns<'_, N, F> {
    // All required lengths and the optional pairs have been checked before packing.
    #[allow(clippy::indexing_slicing)]
    pub(super) fn pack(
        &self,
        centered: Option<f64>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<TraceBatch, Error> {
        let target = self.target.unwrap_or_default();
        let behavior = self.behavior.unwrap_or_default();
        let row = |i: usize| {
            let value = number(&self.values[i]);
            let current = if self.target.is_some() {
                VTrace {
                    value,
                    target: number(&target[i]),
                    behavior: number(&behavior[i]),
                }
            } else {
                VTrace::on_policy(value)
            };
            let step = Backup {
                reward: number(&self.rewards[i]),
                discount: number(&self.discounts[i]),
            };
            let continues = i + self.lanes < self.rewards.len()
                && !self.cuts.is_some_and(|cuts| flag(&cuts[i]));
            (current, step, continues)
        };
        if let Some(gamma) = centered {
            return TraceBatch::pack_edges(self.rewards.len(), self.lanes, |i| {
                let (current, step, continues) = row(i);
                let mut edge = current
                    .advantage_edge(step, gamma, number(&self.next_values[i]))
                    .map_err(|_| Error::Transition { row: i })?;
                if !continues {
                    edge.discount = 0.;
                }
                Ok(edge)
            });
        }
        TraceBatch::prepare(self.rewards.len(), self.lanes, |i, _| {
            let error = || Error::Transition { row: i };
            let (current, step, continues) = row(i);
            let edge = current.edge(step).map_err(|_| error())?;
            if edge.discount == 0. {
                return Ok([edge.reward, 0., 0., 0., 0.]);
            }
            let next = number(&self.next_values[i]);
            if !next.is_finite() {
                return Err(error());
            }
            // The scan adds `gamma * d' * (V_next + lambda * (G - V_following))`.
            // A boundary keeps `V_next` and discards the correction from the reset episode.
            let (q, c) = if continues {
                (number(&self.values[i + self.lanes]), 1.)
            } else {
                (0., 0.)
            };
            Ok([edge.reward, edge.discount, next, q, c])
        })
    }

    pub(super) fn frozen(
        &self,
        centered: Option<f64>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> Result<TraceBatch, Error> {
        let n = self.rewards.len();
        let stride = host_stride(n);
        if let Some(data) = self.store(
            centered,
            stride,
            &number,
            &flag,
            |n| vec![0.; n],
            |v| Ok(v.as_mut_slice()),
        )? {
            let batch = TraceBatch::from_planes(self.lanes, n, stride, data);
            return Ok(batch.for_state_scans());
        }
        // Locate the first invalid transition and handle extreme interpolation.
        self.pack(centered, number, flag)
    }

    #[cfg(any(feature = "cuda", test))]
    pub(crate) fn dense_with<B: From<Vec<f64>>>(
        &self,
        centered: Option<f64>,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<B, Error> {
        if let Some(data) = self.store(
            centered,
            self.rewards.len(),
            &number,
            &flag,
            reserve,
            writable,
        )? {
            return Ok(data);
        }
        let batch = self.pack(centered, number, flag)?;
        Ok(batch.into_dense().into())
    }

    // Both CPU and CUDA freeze the same edge planes. Only the host
    // layout may pad each plane to avoid cache conflicts.
    fn store<B>(
        &self,
        centered: Option<f64>,
        stride: usize,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<Option<B>, Error> {
        self.check_lengths()?;
        let n = self.rewards.len();
        if stride < n || stride > isize::MAX as usize / size_of::<[f64; 5]>() {
            return Err(Error::Dimensions);
        }
        if let Some(gamma) = centered {
            validate(gamma, 1.)?;
            let mut storage = reserve(2 * stride);
            let data = writable(&mut storage)?;
            if data.len() != 2 * stride {
                return Err(Error::Dimensions);
            }
            if self.centered(gamma, data, &number, &flag) {
                data.split_at_mut(stride + n - self.lanes).1.fill(0.);
                return Ok(Some(storage));
            }
            return Ok(None);
        }
        self.freeze(stride, number, flag, reserve, writable)
    }

    fn centered(
        &self,
        gamma: f64,
        data: &mut [f64],
        number: &impl Fn(&N) -> f64,
        flag: &impl Fn(&F) -> bool,
    ) -> bool {
        #[cfg(target_arch = "x86_64")]
        if self.rewards.len() >= 64 && crate::returns::avx512::available() {
            // SAFETY: AVX-512F and DQ were detected. All planes were
            // length-checked and the residuals use disjoint output slices.
            return unsafe {
                self.freeze_eight(gamma, data, self.rewards.len() >= 262144, number, flag)
            };
        }
        self.evaluate::<true, true>(gamma, 1., data, number, flag)
            && all_finite(data.split_at(self.rewards.len()).0)
    }

    // Requires checked lengths. Only an identity of pointers can
    // prove sharing before the complete live-edge check.
    #[allow(clippy::indexing_slicing)]
    pub(super) fn sharing(
        &self,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
    ) -> (bool, bool) {
        let m = self.rewards.len() - self.lanes;
        let same = self.values.as_ptr().wrapping_add(self.lanes) == self.next_values.as_ptr();
        // A short prefix often rules out shared baselines immediately.
        // Allocate the fifth plane up front only in that case. Always
        // check later open edges before choosing the compact layout.
        let independent = !same
            && (0..m.min(8)).any(|i| {
                number(&self.next_values[i]).to_bits()
                    != number(&self.values[i + self.lanes]).to_bits()
                    && !self.cuts.is_some_and(|cuts| flag(&cuts[i]))
                    && number(&self.discounts[i]) != 0.
                    && !self.target.is_some_and(|p| number(&p[i]) == 0.)
            });
        (same, independent)
    }

    // All columns have the same checked length. A boundary keeps the bootstrap and skips the correction from the reset episode.
    #[allow(clippy::indexing_slicing)]
    fn freeze<B>(
        &self,
        stride: usize,
        number: impl Fn(&N) -> f64,
        flag: impl Fn(&F) -> bool,
        reserve: impl Fn(usize) -> B,
        writable: impl Fn(&mut B) -> Result<&mut [f64], Error>,
    ) -> Result<Option<B>, Error> {
        let n = self.rewards.len();
        let m = n - self.lanes;
        let (same, independent) = self.sharing(&number, &flag);
        let capacity = (4 + usize::from(independent)) * stride;
        let mut storage = reserve(capacity);
        let data = writable(&mut storage)?;
        if data.len() != capacity {
            return Err(Error::Dimensions);
        }
        let (edges, rest) = data.split_at_mut(2 * stride);
        if !self.evaluate::<false, true>(1., 1., edges, &number, &flag) {
            return Ok(None);
        }
        let discounts = &edges[stride..stride + n];
        let (values, rest) = rest.split_at_mut(stride);
        let trace = &mut rest[usize::from(independent) * stride..];
        let mut valid = true;
        let check = !(same | independent);
        let mut shared = !independent;
        // Fuse the sharing check with the copy of the next values. Cuts
        // preserve their own bootstrap and need no estimate from the reset.
        for i in 0..m {
            let live = discounts[i] != 0.;
            let value = choose(live, number(&self.next_values[i]), 0.);
            values[i] = value;
            valid &= value.is_finite();
            let open = live & !self.cuts.is_some_and(|cuts| flag(&cuts[i]));
            trace[i] = f64::from(open);
            if check {
                let baseline = number(&self.values[i + self.lanes]);
                shared &= !open | (baseline.to_bits() == value.to_bits());
            }
        }
        // A reused buffer may still contain a weight from an older batch.
        trace[m..].fill(0.);
        // The last step always bootstraps without a correction.
        for i in m..n {
            let value = choose(discounts[i] != 0., number(&self.next_values[i]), 0.);
            values[i] = value;
            valid &= value.is_finite();
        }
        if !valid {
            return Ok(None);
        }
        if !shared {
            // Only an independent successor needs a fifth plane. Save the
            // trace in its final location before writing that estimate.
            if !independent {
                let mut full = reserve(5 * stride);
                let dest = writable(&mut full)?;
                if dest.len() != 5 * stride {
                    return Err(Error::Dimensions);
                }
                dest[..3 * stride].copy_from_slice(&data[..3 * stride]);
                dest[4 * stride..].copy_from_slice(&data[3 * stride..]);
                storage = full;
            }
            let data = writable(&mut storage)?;
            let (head, trace) = data
                .split_at_mut_checked(4 * stride)
                .ok_or(Error::Dimensions)?;
            let q = &mut head[3 * stride..];
            q[m..].fill(0.);
            for ((dest, &c), v) in q
                .iter_mut()
                .zip(trace.iter())
                .zip(&self.values[self.lanes..])
            {
                *dest = choose(c == 0., 0., number(v));
            }
        }
        Ok(Some(storage))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_recycled_plane_cannot_leave_any_old_edges() -> Result<(), Error> {
        const N: usize = 39;
        const B: usize = 3;
        let path = (0..N + B).map(|i| i as f64 / 7.).collect::<Vec<_>>();
        let (v, _) = path.split_at(N);
        let (_, next) = path.split_at(B);
        let mut cuts = [false; N];
        cuts[2] = true;
        for change in [None, Some(0), Some(N - B - 1)] {
            let mut values = next.to_vec();
            if let Some(i) = change {
                *values.get_mut(i).ok_or(Error::Dimensions)? -= 1.;
            }
            // This edge needs its own bootstrap, even when all open edges agree.
            *values.get_mut(2).ok_or(Error::Dimensions)? = 17.;
            let columns = VTraceColumns {
                lanes: B,
                rewards: &[0.1; N],
                discounts: &[0.99; N],
                values: v,
                next_values: &values,
                target: Some(&[0.5; N]),
                behavior: Some(&[0.9; N]),
                cuts: Some(&cuts),
            };
            for centered in [None, Some(0.97)] {
                let encoded = columns.dense_with(
                    centered,
                    |x| *x,
                    |x| *x,
                    |n| vec![f64::NAN; n],
                    |v| Ok(v.as_mut_slice()),
                )?;
                let planes = if centered.is_some() {
                    2
                } else if change.is_none() {
                    4
                } else {
                    5
                };
                assert_eq!(encoded.len(), planes * N);
                assert!(encoded.iter().all(|x| x.is_finite()));
                let trace = encoded.last_chunk::<B>().ok_or(Error::Dimensions)?;
                assert_eq!(*trace, [0.; B]);
                let expected = columns.pack(centered, |x| *x, |x| *x)?;
                let gamma = if centered.is_some() { 1. } else { 0.97 };
                let batch = TraceBatch::dense(B, N, encoded);
                assert_eq!(expected.run(gamma, 0.85)?, batch.run(gamma, 0.85)?);
            }
        }
        Ok(())
    }
}
