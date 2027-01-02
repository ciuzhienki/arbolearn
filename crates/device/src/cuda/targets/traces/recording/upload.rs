//! Assemble the two contiguous upload buffers before passing them to the device.

use super::{CudaDecisionBatch, CudaVTraceSteps, Error, Snapshot, VTraceSteps};
use crate::cuda::returns::cuts_in_quarters;
use crate::cuda::targets::staging::{Column, RootStaging};

/// Host input to a CUDA lookup. Pass ordinary [`VTraceSteps`] directly. For foreign buffers use [`CudaDecisionBatch::pack_steps`] to convert and release the original data before the upload.
pub struct VTraceUpload<'a>(Source<'a>);

enum Source<'a> {
    Borrowed(VTraceSteps<'a>),
    Owned(Packed),
}

struct Packed {
    shape: (usize, usize, usize),
    lanes: usize,
    n: usize,
    indexed: bool,
    split: bool,
    data: Column<f64>,
    keys: Column<u32>,
}

impl<'a> From<VTraceSteps<'a>> for VTraceUpload<'a> {
    fn from(steps: VTraceSteps<'a>) -> Self {
        Self(Source::Borrowed(steps))
    }
}

impl CudaDecisionBatch {
    /// CUDA ordinal of this snapshot.
    #[must_use]
    pub fn device(&self) -> usize {
        usize::from(self.client.service_id().device.index_id)
    }

    /// Pack a fresh recording into reusable transfer storage. Previously
    /// submitted data remains intact until the device releases it.
    ///
    /// # Errors
    ///
    /// As for [`Self::pack_steps`]. A pool on another device uses ordinary
    /// storage so that the two devices never share a pinned mapping.
    pub fn pack_steps_in<N, I, F>(
        &self,
        staging: &RootStaging,
        steps: VTraceSteps<'_, N, I, F>,
        number: impl Fn(&N) -> f64,
        index: impl Fn(&I) -> u32,
        flag: impl Fn(&F) -> bool,
    ) -> Result<VTraceUpload<'static>, Error> {
        let pool = (staging.device() == self.device()).then_some(staging);
        let packed = Packed::new(self.shape(), steps, number, index, flag, pool)?;
        Ok(VTraceUpload(Source::Owned(packed)))
    }

    /// Pack numbers, indices and cut flags directly into the final host buffers. Only cuts and the last row need bootstrap values. The returned upload is independent of this snapshot and the input columns. Pass it to [`Self::record`], [`Self::vtrace`], [`Self::advantages`], [`Self::read_returns`] or [`Self::read_advantages`] on a snapshot with the same shape.
    ///
    /// # Errors
    ///
    /// Checks column lengths and lane count as for [`Self::record`]. The device validates individual decisions during lookup.
    pub fn pack_steps<N, I, F>(
        &self,
        steps: VTraceSteps<'_, N, I, F>,
        number: impl Fn(&N) -> f64,
        index: impl Fn(&I) -> u32,
        flag: impl Fn(&F) -> bool,
    ) -> Result<VTraceUpload<'static>, Error> {
        let packed = Packed::new(self.shape(), steps, number, index, flag, None)?;
        Ok(VTraceUpload(Source::Owned(packed)))
    }
}

// Split once per column, so the inner loop can read foreign scalars directly.
fn write<'a, T, U>(
    target: &'a mut [T],
    source: &[U],
    read: impl Fn(&U) -> T,
) -> Result<&'a mut [T], Error> {
    let (part, rest) = target
        .split_at_mut_checked(source.len())
        .ok_or(Error::Dimensions)?;
    for (slot, input) in part.iter_mut().zip(source) {
        *slot = read(input);
    }
    Ok(rest)
}

// Encode an explicit (root, action) as one policy slot. Validate both
// components before combining them so an out-of-range action can never
// alias the next root. The device reports bad entries at lookup time.
fn slots<I>(
    dest: &mut [u32],
    roots: &[I],
    actions: &[I],
    shape: (usize, usize, usize),
    index: impl Fn(&I) -> u32,
) -> Result<(), Error> {
    let rows = u32::try_from(shape.0).map_err(|_| Error::Dimensions)?;
    let width = u32::try_from(shape.1).map_err(|_| Error::Dimensions)?;
    if rows.checked_mul(width).is_none() || roots.len() != dest.len() || actions.len() != dest.len()
    {
        return Err(Error::Dimensions);
    }
    for ((slot, r), a) in dest.iter_mut().zip(roots).zip(actions) {
        let root = index(r);
        let action = index(a);
        let flat = root.wrapping_mul(width).wrapping_add(action);
        *slot = std::hint::select_unpredictable((root < rows) & (action < width), flat, u32::MAX);
    }
    Ok(())
}

// Zero continues the lane. Positive tags point into the packed bootstrap
// rows or the current root table, both one-based. A missing or out-of-range
// root is rejected only if that edge later has positive effective discount.
fn mark_ends<N, I, F>(
    tags: &mut [u32],
    steps: &VTraceSteps<'_, N, I, F>,
    index: impl Fn(&I) -> u32,
    flag: impl Fn(&F) -> bool,
) -> Result<usize, Error> {
    if tags.is_empty() {
        return Ok(steps.lanes);
    }
    let last = tags.len() - steps.lanes;
    let mut ends = 0;
    for (i, tag) in tags.iter_mut().enumerate() {
        let cut = i >= last || steps.cuts.and_then(|cuts| cuts.get(i)).is_some_and(&flag);
        *tag = if cut {
            ends += 1;
            if let Some(ids) = steps.bootstrap_roots {
                index(ids.get(i).ok_or(Error::Dimensions)?).saturating_add(1)
            } else if steps.bootstrap.is_some() {
                // check_layout bounds the whole recording below u32::MAX.
                ends as u32
            } else {
                u32::MAX
            }
        } else {
            0
        };
    }
    Ok(ends)
}

impl Packed {
    fn new<N, I, F>(
        shape: (usize, usize, usize),
        steps: VTraceSteps<'_, N, I, F>,
        number: impl Fn(&N) -> f64,
        index: impl Fn(&I) -> u32,
        flag: impl Fn(&F) -> bool,
        staging: Option<&RootStaging>,
    ) -> Result<Self, Error> {
        steps.check_layout(shape.0, shape.2)?;
        let n = steps.rewards.len();
        let count = steps.actions.len();
        let indexed = steps.roots.is_some();
        let tagged = steps.cuts.is_some() || steps.bootstrap_roots.is_some();
        let mut keys = Column::reserve(count * (1 + usize::from(tagged)), staging);
        let (dest, tags) = keys
            .writable()?
            .split_at_mut_checked(count)
            .ok_or(Error::Dimensions)?;
        if let Some(roots) = steps.roots {
            slots(dest, roots, steps.actions, shape, &index)?;
        } else {
            write(dest, steps.actions, &index)?;
        }
        let ends = mark_ends(tags, &steps, index, flag)?;

        // No policy-dependent filtering here. A later snapshot can put
        // positive probability on a recorded action with zero mass today.
        let tags = keys.values()?.get(count..).ok_or(Error::Dimensions)?;
        let tail = if steps.bootstrap.is_some() {
            ends * shape.2
        } else {
            0
        };
        let len = n + 2 * count + tail;
        let mut data = if steps.cuts.is_some() && tail > 0 {
            Column::variable(len, staging)
        } else {
            Column::reserve(len, staging)
        };
        let mut dest = data.writable()?;
        for column in [steps.rewards, steps.discounts, steps.behavior] {
            dest = write(dest, column, &number)?;
        }
        if let Some(values) = steps.bootstrap {
            if tags.is_empty() || ends == count {
                // Without explicit cuts only the last observation of each
                // lane is read. All-cut trajectories are already contiguous.
                let last = values.get(n - tail..).ok_or(Error::Dimensions)?;
                write(dest, last, &number)?;
            } else {
                for (&tag, row) in tags.iter().zip(values.chunks_exact(shape.2)) {
                    if tag != 0 {
                        dest = write(dest, row, &number)?;
                    }
                }
                debug_assert!(dest.is_empty());
            }
        }
        let numbers = data.values()?;
        let split = cuts_in_quarters(steps.lanes, count, shape.2, |i| {
            numbers.get(n + i) == Some(&0.) || tags.get(i).is_some_and(|&t| t != 0)
        });
        Ok(Self {
            shape,
            lanes: steps.lanes,
            n,
            indexed,
            split,
            data,
            keys,
        })
    }
}

impl VTraceUpload<'_> {
    pub(in crate::cuda::targets::traces) fn send(
        self,
        labels: &Snapshot<'_>,
    ) -> Result<CudaVTraceSteps, Error> {
        let shape = labels.shape();
        let packed = match self.0 {
            Source::Borrowed(steps) => Packed::new(shape, steps, |&v| v, |&i| i, |&b| b, None)?,
            Source::Owned(p) if p.shape == shape => p,
            Source::Owned(_) => return Err(Error::Dimensions),
        };
        let client = labels.client;
        let device = usize::from(client.service_id().device.index_id);
        let staged = packed.data.staging().is_some() || packed.keys.staging().is_some();
        let data = packed.data.send(client, device);
        let keys = packed.keys.send(client, device);
        if staged {
            // Retire the previous upload. Without a flush the runtime can
            // hold many short recordings, starving the pool between reads.
            // Ownership of the current buffers stays with the runtime.
            crate::cuda::fence::flush(client)?;
        }
        Ok(CudaVTraceSteps {
            client: client.clone(),
            shape,
            lanes: packed.lanes,
            n: packed.n,
            indexed: packed.indexed,
            split: packed.split,
            data,
            keys,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_bad_index_cannot_wrap_into_another_decision() {
        let mut keys = [0; 7];
        let m = u32::MAX;
        let roots = [1, 0, 1, 2, m, 0, m / 3 + 1];
        let actions = [2, 3, m, 0, 3, 1, 0];
        assert_eq!(
            slots(&mut keys, &roots, &actions, (2, 3, 1), |&v| v),
            Ok(())
        );
        assert_eq!(keys, [5, m, m, m, m, 1, m]);
        assert_eq!(
            slots(&mut keys, &roots, &actions, (m as usize, 3, 1), |&v| v),
            Err(Error::Dimensions)
        );
    }
}
