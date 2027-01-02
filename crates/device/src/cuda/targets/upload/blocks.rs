//! Overlap transfers of earlier rows with validation of later ones.
//! All writes use disjoint ranges on the caller's CUDA stream. The
//! resulting batch uses the same kernels as a one-shot upload.

use super::*;
use crate::cuda::{Client, HostColumn};
use arbolearn::root::Rule;
use std::ops::Range;

#[cfg(target_arch = "x86_64")]
mod lanes;
#[cfg(test)]
mod profile;
mod raw;
pub use raw::{CudaRootTargets, RootSlices};

impl<Q, N, M> RootSlices<'_, Q, N, M> {
    /// Number of whole rows per transfer, targeting the given number of
    /// doubles in the largest input column. Always allow at least one row.
    /// The value-only path can reduce wide rows to their sufficient
    /// statistics before uploading them. This is a scheduling hint. As with
    /// [`Self::submit`], the caller is responsible for bounding total storage.
    #[must_use]
    pub fn rows_per_block(&self, rule: Rule, doubles: usize) -> usize {
        #[cfg(target_arch = "x86_64")]
        if lanes::Stream::new(self, rule, 1).is_some() {
            return (doubles / lanes::FIELDS).max(1);
        }
        #[cfg(not(target_arch = "x86_64"))]
        let _ = rule;
        (doubles / self.actions.max(1)).max(1)
    }
}

struct Destination {
    scores: Buffer,
    critic: Option<Buffer>,
    counts: Option<Buffer>,
    support: Support,
}

impl Destination {
    fn new(client: &Client, rows: usize, slots: usize, first: &RootUpload) -> Self {
        Self {
            scores: Buffer::allocate::<f64>(client, slots),
            critic: first
                .critic
                .as_ref()
                .map(|_| Buffer::allocate::<f64>(client, slots)),
            counts: first
                .visits
                .as_ref()
                .map(|_| Buffer::allocate::<u32>(client, slots)),
            support: Support {
                rows,
                min_eligible: first.actions,
                missing_visits: None,
            },
        }
    }

    fn write(
        &mut self,
        client: &Client,
        device: usize,
        start: usize,
        batch: RootUpload,
    ) -> Result<(), Error> {
        let offset = start * batch.actions;
        self.support.min_eligible = self.support.min_eligible.min(batch.support.min_eligible);
        if self.support.missing_visits.is_none() {
            self.support.missing_visits = batch.support.missing_visits.map(|i| start + i);
        }
        batch.scores.write(client, device, &self.scores, offset)?;
        if let (Some(q), Some(dst)) = (batch.critic, &self.critic) {
            q.write(client, device, dst, offset)?;
        }
        if let (Some(n), Some(dst)) = (batch.visits, &self.counts) {
            n.write(client, device, dst, offset)?;
        }
        Ok(())
    }

    fn finish(self, client: Client, actions: usize) -> CudaRootBatch {
        let counts = self
            .counts
            .unwrap_or_else(|| Buffer::owned::<u32>(&client, Vec::new()));
        let (values, selector) = match self.critic {
            Some(q) => (q, Some(self.scores)),
            None => (self.scores, None),
        };
        let mut batch = CudaRootBatch::resident(client, actions, self.support, values, counts);
        batch.selector = selector;
        batch.flush_upload = true;
        batch
    }
}

impl CudaRootBatch {
    /// Capture a large table in row order while completed blocks upload.
    /// `capture` receives a range of **rows**, returns a snapshot of just
    /// those rows, and reports errors with block-local row numbers.
    /// Each snapshot must use the same width and optional columns.
    /// The returned batch owns one contiguous matrix per column.
    ///
    /// # Errors
    ///
    /// Rejects zero limits, invalid sizes, an inconsistent snapshot,
    /// or a failed capture. The caller sees global row numbers and
    /// never receives a partially written batch. Requires a CUDA device.
    pub fn from_blocks(
        actions: usize,
        rows: usize,
        limit: usize,
        device: usize,
        mut capture: impl FnMut(Range<usize>) -> Result<RootUpload, Error>,
    ) -> Result<Self, Error> {
        let slots = check_table(actions, rows, limit)?;
        let mut read = validated(actions, &mut capture);
        let first = read(0..limit.min(rows))?;
        if rows <= limit {
            return Ok(first.upload(device));
        }
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let mut output = Destination::new(&client, rows, slots, &first);
        output.write(&client, device, 0, first)?;
        for start in (limit..rows).step_by(limit) {
            // Submit the previous writes before touching the next rows.
            // This flushes the command queue without synchronizing the GPU.
            crate::cuda::fence::flush(&client)?;
            let block = read(start..start.saturating_add(limit).min(rows))?;
            output.write(&client, device, start, block)?;
        }
        Ok(output.finish(client, actions))
    }
}

fn check_table(actions: usize, rows: usize, limit: usize) -> Result<usize, Error> {
    if limit == 0 {
        return Err(Error::Config);
    }
    let slots = actions.checked_mul(rows).ok_or(Error::Dimensions)?;
    crate::targets::shape(actions, slots, None, None)?;
    dimensions(rows, slots)?;
    Ok(slots)
}

fn validated(
    actions: usize,
    mut capture: impl FnMut(Range<usize>) -> Result<RootUpload, Error>,
) -> impl FnMut(Range<usize>) -> Result<RootUpload, Error> {
    let mut columns = None;
    move |range| {
        let block = capture(range.clone()).map_err(|error| match error {
            Error::Root { row } | Error::Transition { row } | Error::Numerical { row }
                if row >= range.len() =>
            {
                Error::Dimensions
            }
            _ => crate::plan::at_offset(error, range.start),
        })?;
        let layout = (block.visits.is_some(), block.critic.is_some());
        if block.actions != actions
            || block.support.rows != range.len()
            || *columns.get_or_insert(layout) != layout
        {
            return Err(Error::Dimensions);
        }
        Ok(block)
    }
}

// The kernels use different status formats. In particular zero means
// success for raw input but a missing decision for a fixed policy.
enum Validation {
    Input,
    Policy(usize),
}

/// Expected scores from a single rule or a fixed policy on a CUDA stream.
/// Holds only the value column and any pending validation words.
pub struct CudaRootValues {
    client: Client,
    output: Buffer,
    status: Option<(Buffer, Validation)>,
}

impl CudaRootValues {
    pub(in crate::cuda::targets) fn critic(
        client: Client,
        output: Buffer,
        status: Buffer,
        actions: usize,
    ) -> Self {
        Self {
            client,
            output,
            status: Some((status, Validation::Policy(actions))),
        }
    }

    pub(super) fn maximum(
        block: RootUpload,
        device: usize,
        order: Option<Column<u32>>,
    ) -> Result<Self, Error> {
        let mut batch = block.upload(device);
        let order = order.map(|slots| slots.send(&batch.client, device));
        batch.maximum(order.as_ref(), false)?;
        Ok(Self {
            client: batch.client,
            output: batch.value,
            status: None,
        })
    }

    /// Validate, upload and reduce successive blocks of a table in row order.
    /// Each call to `capture` receives a range of rows, as for
    /// [`CudaRootBatch::from_blocks`]. The next capture can overlap the previous reduction.
    /// Call [`Self::read`] after releasing locks on the original inputs.
    ///
    /// # Errors
    ///
    /// Requires a CUDA device, positive dimensions and block limit, a valid rule
    /// and consistent optional columns across snapshots. Errors include the
    /// global row where applicable. No partial result is exposed.
    pub fn from_blocks(
        actions: usize,
        rows: usize,
        limit: usize,
        device: usize,
        rule: Rule,
        capture: impl FnMut(Range<usize>) -> Result<RootUpload, Error>,
    ) -> Result<Self, Error> {
        check_table(actions, rows, limit)?;
        rule.validate(actions).map_err(|_| Error::Config)?;
        let mut read = validated(actions, capture);
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        let output = Buffer::allocate::<f64>(&client, rows);
        for start in (0..rows).step_by(limit) {
            let end = start.saturating_add(limit).min(rows);
            let block = read(start..end)?;
            let requested = super::super::checked_rule(
                rule,
                block.support.min_eligible,
                block.support.missing_visits,
                block.visits.is_some(),
            )
            .map_err(|e| crate::plan::at_offset(e, start))?;
            let slice = output.section::<f64>(start, end - start)?;
            let mut batch = block.send_to(client.clone(), device, slice);
            // Multi-block calls already flush between blocks. A single
            // staged transfer still needs to retire the previous upload
            // before reducing or the pool keeps allocating new buffers.
            batch.flush_upload &= rows <= limit;
            batch.submit(requested, false)?;
            if end < rows {
                crate::cuda::fence::flush(&client)?;
            }
        }
        Ok(Self {
            client,
            output,
            status: None,
        })
    }

    /// Transfer the complete column in one read.
    ///
    /// # Errors
    ///
    /// Reports device failures and invalid inputs or non-finite results
    /// with their global row. [`RootSlices::submit`] validates on the device
    /// so input errors can be reported here as well as at submission.
    pub fn read(self) -> Result<HostColumn, Error> {
        self.download(None).map(|(v, _)| v)
    }

    fn download(self, policy: Option<Buffer>) -> Result<(HostColumn, Option<HostColumn>), Error> {
        let mut handles = vec![self.output.handle];
        let validation = self.status.map(|(status, format)| {
            handles.push(status.handle);
            format
        });
        let policy_len = policy.map(|p| {
            handles.push(p.handle);
            p.len
        });
        let mut columns = super::super::fence::read(&self.client, handles)?.into_iter();
        let output = columns.next();
        if let Some(format) = validation {
            let status = columns.next().ok_or(Error::Dimensions)?;
            match format {
                Validation::Policy(width) => {
                    let words = bytemuck::try_cast_slice(&status).map_err(|_| Error::Dimensions)?;
                    super::super::search::support(words, self.output.len, width)?;
                }
                Validation::Input => raw::check(&status, self.output.len)?,
            }
        }
        let value = super::super::checked_values(output, self.output.len)?;
        let policy = policy_len
            .map(|len| HostColumn::new(columns.next().ok_or(Error::Dimensions)?, len))
            .transpose()?;
        Ok((value, policy))
    }
}

#[cfg(test)]
#[allow(clippy::indexing_slicing, clippy::unwrap_used)]
mod tests {
    use super::*;

    #[test]
    fn blocks_assemble_both_scores_and_counts_in_original_order() {
        let pool = RootStaging::with_capacity(0, 8192, 9);
        let width = 11;
        let rows = 35;
        let q: Vec<_> = (0..rows * width).map(|i| (i % 7) as f64).collect();
        let v: Vec<_> = (0..q.len()).map(|i| 1. - i as f64).collect();
        let counts: Vec<_> = (0..q.len()).map(|i| (i % 5) as u32).collect();
        let mask: Vec<_> = (0..q.len()).map(|i| i % 4 != 1).collect();
        let mut one = CudaRootBatch::from_owned_pair(
            width,
            q.clone(),
            v.clone(),
            Some(counts.clone()),
            Some(&mask),
            0,
        )
        .unwrap();
        for limit in [1, 3, 8, 34, 35, usize::MAX] {
            let mut seen = vec![];
            let mut got = CudaRootBatch::from_blocks(width, rows, limit, 0, |r| {
                let slots = r.start * width..r.end * width;
                seen.extend(r);
                pool.masked_pair(
                    width,
                    &q[slots.clone()],
                    &v[slots.clone()],
                    &mask[slots.clone()],
                    |&x| x,
                    |&m| m,
                )?
                .with_visits_from(&counts[slots], |&n| n)
            })
            .unwrap();
            assert!(seen.into_iter().eq(0..rows));
            for rule in [
                Rule::Boltzmann(0.5),
                Rule::EpsilonGreedy(1.),
                Rule::Elite(3),
                Rule::Visits,
                Rule::GREEDY,
                Rule::Argmax,
            ] {
                assert_eq!(got.run(rule), one.run(rule));
                let expected = one.values(rule).unwrap();
                assert_eq!(got.values(rule).unwrap(), expected);
                let aggregate = CudaRootValues::from_blocks(width, rows, limit, 0, rule, |r| {
                    let slots = r.start * width..r.end * width;
                    pool.masked_pair(
                        width,
                        &q[slots.clone()],
                        &v[slots.clone()],
                        &mask[slots.clone()],
                        |&x| x,
                        |&m| m,
                    )?
                    .with_visits_from(&counts[slots], |&n| n)
                })
                .unwrap()
                .read()
                .unwrap();
                assert_eq!(aggregate.as_slice(), expected);
                let raw = RootSlices {
                    actions: width,
                    scores: &q,
                    critic: Some(&v),
                    visits: Some(&counts),
                    mask: Some(&mask),
                }
                .submit(&pool, limit, rule, |&x| x, |&n| n, |&on| u8::from(on))
                .unwrap()
                .read()
                .unwrap();
                assert_eq!(raw.as_slice(), expected);
            }
        }
    }

    #[test]
    fn blocks_keep_global_error_rows_and_never_expose_incomplete_columns() {
        let pool = RootStaging::new(0, 64);
        let block = |ns| pool.masked(2, &[0., 1.], &[true, false], ns, |&x| x, |&m| m);
        for (limit, expected) in [(0, Error::Config), (2, Error::Dimensions)] {
            assert_eq!(
                CudaRootBatch::from_blocks(2, 3, limit, 0, |_| block(None)).err(),
                Some(expected)
            );
        }
        assert_eq!(
            CudaRootBatch::from_blocks(2, 3, 1, 0, |r| block((r.start == 2).then(|| vec![0, 1])))
                .err(),
            Some(Error::Dimensions)
        );
        for (local, expected) in [
            (Error::Root { row: 0 }, Error::Root { row: 2 }),
            (Error::Numerical { row: 0 }, Error::Numerical { row: 2 }),
            (Error::Root { row: usize::MAX }, Error::Dimensions),
        ] {
            assert_eq!(
                CudaRootBatch::from_blocks(2, 4, 1, 0, |r| {
                    if r.start == 2 {
                        Err(local.clone())
                    } else {
                        block(None)
                    }
                })
                .err(),
                Some(expected)
            );
        }
        let mut rows = CudaRootBatch::from_blocks(2, 4, 1, 0, |r| {
            block(Some(vec![u32::from(r.start == 0), 1]))
        })
        .unwrap();
        assert_eq!(rows.run(Rule::Visits), Err(Error::Root { row: 1 }));
        assert_eq!(rows.values(Rule::Elite(2)), Err(Error::Config));
        assert_eq!(rows.values(Rule::GREEDY).unwrap(), vec![0.; 4]);
        assert_eq!(
            CudaRootValues::from_blocks(2, 4, 1, 0, Rule::Visits, |r| {
                block(Some(vec![u32::from(r.start < 3), 1]))
            })
            .err(),
            Some(Error::Root { row: 3 })
        );
        assert_eq!(
            CudaRootValues::from_blocks(2, 4, 1, 0, Rule::Argmax, |r| {
                block((r.start == 2).then(|| vec![1, 1]))
            })
            .err(),
            Some(Error::Dimensions)
        );
        assert_eq!(
            CudaRootValues::from_blocks(2, 4, 1, 0, Rule::Argmax, |r| {
                if r.start == 3 {
                    Err(Error::Numerical { row: 0 })
                } else {
                    block(None)
                }
            })
            .err(),
            Some(Error::Numerical { row: 3 })
        );
        let out = CudaRootValues::from_blocks(2, 4, 1, 0, Rule::GREEDY, |_| block(None)).unwrap();
        assert_eq!(out.read().unwrap().as_slice(), [0.; 4]);
    }
}
