//! Bound the reusable pinned upload storage across Python threads and devices.
use super::input::Source;
use arbolearn::root::Rule;
use arbolearn_device::{
    Error,
    cuda::{CudaRootBatch, CudaRootValues, HostColumn, RootSlices, RootStaging, RootUpload},
};
use pyo3::{
    Python,
    buffer::{PyBuffer, ReadOnlyCell},
};
use std::{ops::Range, sync::Mutex};

static CACHE: Mutex<Option<RootStaging>> = Mutex::new(None);

pub(crate) fn release() -> usize {
    let old = CACHE.lock().ok().and_then(|mut cache| cache.take());
    old.map_or(0, |cache| cache.idle_bytes())
}

const MIB: usize = 1024 * 1024;

pub(crate) fn cache_for(device: usize, enable: bool) -> RootStaging {
    if enable && let Ok(mut cache) = CACHE.lock() {
        if cache.as_ref().is_some_and(|s| s.device() != device) {
            *cache = None;
        }
        cache
            .get_or_insert_with(|| RootStaging::with_capacity(device, 64 * MIB, 24))
            .clone()
    } else {
        RootStaging::new(device, 0)
    }
}

// Reuse small tables too. Keep the pool bounded across all widths,
// and grow the transfer block for the largest input matrices.
const CACHE_BYTES: usize = MIB / 8;
const SPLIT_BYTES: usize = 2 * MIB;

// A single-use request knows the rule before the upload. For any
// cacheable table, send the columns in one block and validate them
// as the rule is applied. Small snapshots can use the direct path.
pub(super) fn stream(buffer: &PyBuffer<f64>) -> bool {
    buffer.item_count() >= CACHE_BYTES / size_of::<f64>()
}

impl Source<'_> {
    // A snapshot checks all scores before selecting a rule. A single use
    // already knows its rule, so an earlier row with insufficient support
    // takes priority. Only a failed upload needs a second look at the prefix.
    pub(super) fn first_error(&self, request: Option<Rule>, cause: Error) -> Error {
        let (Error::Numerical { row } | Error::Root { row }) = cause else {
            return cause;
        };
        match request {
            Some(Rule::Visits) => {
                let Some(counts) = self.counts else {
                    return cause;
                };
                for (index, ns) in counts.chunks_exact(self.actions).take(row).enumerate() {
                    let flags = self.flags.and_then(|f| f.get(index * self.actions..));
                    let supported = ns.iter().enumerate().any(|(i, n)| {
                        n.get() != 0 && flags.is_none_or(|f| f.get(i).is_some_and(|x| x.get() != 0))
                    });
                    if !supported {
                        return Error::Root { row: index };
                    }
                }
            }
            Some(Rule::Elite(k)) if k > 1 => {
                if let Some(flags) = self.flags
                    && flags
                        .chunks_exact(self.actions)
                        .take(row)
                        .any(|m| m.iter().filter(|x| x.get() != 0).take(k).count() < k)
                {
                    return Error::Config;
                }
            }
            _ => {}
        }
        cause
    }

    fn layout(&self, device: usize) -> Result<(usize, usize, RootStaging), Error> {
        let rows = self.scores.len() / self.actions;
        let size = std::mem::size_of_val(self.scores);
        let pool = cache_for(device, size >= CACHE_BYTES);
        let limit = if size >= SPLIT_BYTES {
            let bytes = if size >= 8 * MIB { 2 * MIB } else { MIB };
            (bytes / size_of::<f64>() / self.actions).max(1)
        } else {
            rows
        };
        Ok((rows, limit, pool))
    }

    fn maximum<M>(
        &self,
        pool: &RootStaging,
        flags: &[M],
        enabled: impl Fn(&M) -> bool,
    ) -> Result<CudaRootValues, Error> {
        let read = |q: &ReadOnlyCell<f64>| q.get();
        match self.pair {
            Some((critic, _)) => {
                pool.masked_argmax(self.actions, self.scores, critic, flags, read, enabled)
            }
            None => pool.masked_maxima(self.actions, self.scores, flags, read, enabled),
        }
    }

    fn slices(&self) -> RootSlices<'_, ReadOnlyCell<f64>, ReadOnlyCell<u32>, ReadOnlyCell<u8>> {
        RootSlices {
            actions: self.actions,
            scores: self.scores,
            critic: self.pair.map(|(q, _)| q),
            visits: self.counts,
            mask: self.flags,
        }
    }

    pub(super) fn targets(
        &self,
        py: Python<'_>,
        device: usize,
        rule: Rule,
    ) -> Result<arbolearn_device::TargetColumns<HostColumn>, Error> {
        let (_, limit, pool) = self.layout(device)?;
        let stream = self.slices().submit_targets(
            &pool,
            limit,
            rule,
            ReadOnlyCell::get,
            ReadOnlyCell::get,
            ReadOnlyCell::get,
        )?;
        py.detach(move || stream.read())
    }

    pub(super) fn values(
        &self,
        py: Python<'_>,
        device: usize,
        rule: Rule,
    ) -> Result<HostColumn, Error> {
        let (rows, limit, pool) = self.layout(device)?;
        let max_only = rule == Rule::Argmax
            || (self.pair.is_none() && matches!(rule, Rule::EpsilonGreedy(0.) | Rule::Elite(1)));
        let stream = if self.actions >= 64 && max_only {
            if let Some(flags) = self.flags {
                self.maximum(&pool, flags, |m| m.get() != 0)?
            } else {
                self.maximum(&pool, self.scores, |_| true)?
            }
        } else {
            // Use a single submission for small tables. For larger ones,
            // balance the number of launches with bounded staging space.
            let limit = limit.max(rows.div_ceil(6).min(limit.saturating_mul(4)));
            let slices = self.slices();
            let limit = slices.rows_per_block(rule, limit.saturating_mul(self.actions));
            slices.submit(
                &pool,
                limit,
                rule,
                ReadOnlyCell::get,
                ReadOnlyCell::get,
                ReadOnlyCell::get,
            )?
        };
        py.detach(move || stream.read())
    }

    pub(super) fn upload(&self, py: Python<'_>, device: usize) -> Result<CudaRootBatch, Error> {
        let (rows, limit, pool) = self.layout(device)?;
        if rows > limit {
            // Keep Python attached until the last block has been copied.
            // The CUDA stream only sees validated, owned buffers.
            return CudaRootBatch::from_blocks(self.actions, rows, limit, device, |r| {
                self.capture(&pool, r.start * self.actions..r.end * self.actions)
            });
        }
        let upload = self.capture(&pool, 0..self.scores.len())?;
        Ok(py.detach(move || upload.upload(device)))
    }

    fn capture(&self, pool: &RootStaging, slots: Range<usize>) -> Result<RootUpload, Error> {
        let scores = self.scores.get(slots.clone()).ok_or(Error::Dimensions)?;
        let pair = self
            .pair
            .map(|(q, keep)| {
                q.get(slots.clone())
                    .map(|s| (s, keep))
                    .ok_or(Error::Dimensions)
            })
            .transpose()?;
        let mut upload = if let Some(mask) = self.flags {
            let flags = mask.get(slots.clone()).ok_or(Error::Dimensions)?;
            capture(pool, self.actions, scores, pair, flags, |m| m.get() != 0)?
        } else {
            // The reader ignores the mask when all slots are eligible.
            capture(pool, self.actions, scores, pair, scores, |_| true)?
        };
        if let Some(ns) = self.counts {
            upload =
                upload.with_visits_from(ns.get(slots).ok_or(Error::Dimensions)?, |n| n.get())?;
        }
        Ok(upload)
    }
}

fn capture<M>(
    staging: &RootStaging,
    actions: usize,
    scores: &[ReadOnlyCell<f64>],
    pair: Option<(&[ReadOnlyCell<f64>], bool)>,
    mask: &[M],
    read_mask: impl Fn(&M) -> bool,
) -> Result<RootUpload, Error> {
    let read_score = |q: &ReadOnlyCell<f64>| q.get();
    match pair {
        Some((q, true)) => staging.masked_pair(actions, scores, q, mask, read_score, read_mask),
        Some((q, false)) => staging.masked_critic(actions, scores, q, mask, read_score, read_mask),
        None => staging.masked(actions, scores, mask, None, read_score, read_mask),
    }
}
