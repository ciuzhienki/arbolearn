//! Read large inputs on their owner thread, reduce independent blocks on
//! CPU workers, and preserve the original order for both results and errors.

use super::{Error, RootReadout, Rule, TargetColumns};
use crate::{plan::at_offset, workers::Workers};
use std::{collections::VecDeque, ops::Range, sync::mpsc, thread};

/// Contiguous rows supplied to [`RootStream`]. Each optional column is
/// either empty throughout or has one element per score throughout.
#[derive(Default)]
pub struct RootBlock {
    /// Action scores in row-major order.
    pub scores: Vec<f64>,
    /// Payoffs if distinct from the action scores.
    pub critic: Vec<f64>,
    /// Completed visit counts. Absent counts mean one visit per action.
    pub visits: Vec<u32>,
    /// Eligibility per slot. Every slot is eligible by default.
    pub eligible: Vec<bool>,
}

impl RootBlock {
    fn clear(&mut self) {
        self.scores.clear();
        self.critic.clear();
        self.visits.clear();
        self.eligible.clear();
    }

    fn layout(&self) -> [bool; 3] {
        [
            self.critic.is_empty(),
            self.visits.is_empty(),
            self.eligible.is_empty(),
        ]
    }

    fn read<T: Read>(
        &self,
        stream: RootStream,
        policy: Option<&mut [f64]>,
    ) -> Result<Vec<T>, Error> {
        let view = RootReadout {
            actions: stream.actions,
            scores: &self.scores,
            critic: (!self.critic.is_empty()).then_some(self.critic.as_slice()),
            visits: (!self.visits.is_empty()).then_some(self.visits.as_slice()),
            eligible: (!self.eligible.is_empty()).then_some(self.eligible.as_slice()),
            rule: stream.rule,
            workers: 1,
        };
        T::read(view, policy)
    }
}

// Keep slot indices and values in their native representations. All
// reads share the same queue, buffer recycling and error ordering.
trait Read: Send + Sized {
    fn read(view: RootReadout<'_>, policy: Option<&mut [f64]>) -> Result<Vec<Self>, Error>;
}

impl Read for usize {
    fn read(view: RootReadout<'_>, _: Option<&mut [f64]>) -> Result<Vec<Self>, Error> {
        view.rows()?;
        let mut critic = view.critic.map(|v| v.chunks_exact(view.actions));
        let mut mask = view.eligible.map(|v| v.chunks_exact(view.actions));
        view.scores
            .chunks_exact(view.actions)
            .enumerate()
            .map(|(row, x)| {
                arbolearn::root::masked_argmax(
                    x,
                    critic.as_mut().and_then(Iterator::next),
                    mask.as_mut().and_then(Iterator::next),
                )
                .map(|(slot, _)| slot)
                .map_err(|e| super::row_error(row, e))
            })
            .collect()
    }
}

impl Read for f64 {
    fn read(view: RootReadout<'_>, policy: Option<&mut [f64]>) -> Result<Vec<Self>, Error> {
        match policy {
            Some(p) => view.write_policy(p),
            None => view.values(),
        }
    }
}

/// Stream contiguous blocks into the same root readout as [`RootReadout`].
/// The callback runs in order on the caller. It can borrow a single-threaded
/// data source. Workers receive only the owned vectors. The value-only path
/// never materializes either a full input table or a full policy.
///
/// ```
/// use arbolearn::root::Rule;
/// use arbolearn_device::{RootStream, Error};
/// let stream = RootStream {
///     actions: 2, rows: 5, block_rows: 2, workers: 3, rule: Rule::Argmax,
/// };
/// let values = stream.values(|rows, block| {
///     for row in rows {
///         block.scores.extend([1., 3.]);
///         block.critic.extend([-1., row as f64]);
///     }
///     Ok(())
/// })?;
/// assert_eq!(values, [0., 1., 2., 3., 4.]);
/// # Ok::<(), Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct RootStream {
    pub actions: usize,
    pub rows: usize,
    /// Maximum rows requested per callback.
    pub block_rows: usize,
    /// Includes the caller. Set one for a serial reader.
    pub workers: usize,
    pub rule: Rule,
}

type Capture<'a> = dyn FnMut(Range<usize>, &mut RootBlock) -> Result<(), Error> + 'a;

struct Reply<T> {
    block: RootBlock,
    values: Result<Vec<T>, Error>,
}

struct Job<'a, T> {
    stream: RootStream,
    block: RootBlock,
    policy: Option<&'a mut [f64]>,
    complete: mpsc::Sender<Reply<T>>,
}

impl<T: Read> Job<'_, T> {
    fn run(self) {
        let values = self.block.read(self.stream, self.policy);
        // An earlier error can close the receiving side.
        drop(self.complete.send(Reply {
            block: self.block,
            values,
        }));
    }
}

impl RootStream {
    /// Return values in source order. The callback receives a half-open
    /// range of global row numbers and cleared vectors with reusable capacity.
    ///
    /// # Errors
    ///
    /// Requires positive dimensions, block size and worker count. Shapes and
    /// eligibility follow [`RootReadout::values`]. Report errors within each
    /// block using local indices. The stream restores the global row.
    pub fn values(
        self,
        mut capture: impl FnMut(Range<usize>, &mut RootBlock) -> Result<(), Error>,
    ) -> Result<Vec<f64>, Error> {
        self.process(false, &mut capture).map(|(_, values)| values)
    }

    /// Return the first maximizing slot per row in source order.
    /// This allows a caller to look up the selected payoffs from a
    /// separate table without copying it into each block. Supply the
    /// critic here as well if all its eligible entries need validation.
    ///
    /// # Errors
    ///
    /// As [`Self::values`]. Requires [`Rule::Argmax`], since other rules
    /// can assign nonzero mass to several actions.
    pub fn argmax_slots(
        self,
        mut capture: impl FnMut(Range<usize>, &mut RootBlock) -> Result<(), Error>,
    ) -> Result<Vec<usize>, Error> {
        if self.rule != Rule::Argmax {
            return Err(Error::Config);
        }
        self.process(false, &mut capture).map(|(_, slots)| slots)
    }

    /// As [`Self::values`], also returning all action probabilities.
    ///
    /// # Errors
    ///
    /// Same conditions as [`Self::values`]. No partial table is returned.
    pub fn targets(
        self,
        mut capture: impl FnMut(Range<usize>, &mut RootBlock) -> Result<(), Error>,
    ) -> Result<TargetColumns, Error> {
        let (policy, value) = self.process(true, &mut capture)?;
        Ok(TargetColumns {
            actions: self.actions,
            policy,
            value,
        })
    }

    fn process<T: Read>(
        self,
        full: bool,
        capture: &mut Capture<'_>,
    ) -> Result<(Vec<f64>, Vec<T>), Error> {
        if self.workers == 0 {
            return Err(Error::Config);
        }
        if self.actions == 0 || self.rows == 0 || self.block_rows == 0 {
            return Err(Error::Dimensions);
        }
        let slots = self
            .rows
            .checked_mul(self.actions)
            .ok_or(Error::Dimensions)?;
        if slots > isize::MAX as usize / size_of::<f64>() {
            return Err(Error::Dimensions);
        }
        self.rule
            .validate(self.actions)
            .map_err(|_| Error::Config)?;
        let mut policy = if full { vec![0.; slots] } else { Vec::new() };
        let blocks = self.rows.div_ceil(self.block_rows);
        let workers = Workers::new(self.workers.min(blocks));
        let value = if workers.limit == 1 {
            self.drive(&mut policy, capture, 0, Job::run)?
        } else {
            self.parallel(&workers, &mut policy, capture)?
        };
        Ok((policy, value))
    }

    fn parallel<T: Read>(
        self,
        workers: &Workers,
        policy: &mut [f64],
        capture: &mut Capture<'_>,
    ) -> Result<Vec<T>, Error> {
        let n = workers.limit - 1;
        #[cfg(feature = "pool")]
        if let Some(pool) = &workers.pool {
            // Submit work instead of parking pool threads on a receive.
            // A callback can safely do a nested read on the same pool.
            return pool.in_place_scope(|s| {
                self.drive(policy, capture, n, |job| {
                    s.spawn(move |_| job.run());
                })
            });
        }
        thread::scope(|scope| {
            let mut channels = Vec::with_capacity(n);
            for _ in 0..n {
                let (send, receive) = mpsc::channel::<Job<'_, T>>();
                if thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        for job in receive {
                            job.run();
                        }
                    })
                    .is_err()
                {
                    break;
                }
                channels.push(send);
            }
            let mut workers = channels.iter().cycle();
            self.drive(policy, capture, channels.len(), |job| {
                if let Some(worker) = workers.next() {
                    if let Err(failed) = worker.send(job) {
                        failed.0.run();
                    }
                } else {
                    job.run();
                }
            })
        })
    }

    fn drive<'a, T: Read>(
        self,
        policy: &'a mut [f64],
        capture: &mut Capture<'_>,
        active: usize,
        mut submit: impl FnMut(Job<'a, T>),
    ) -> Result<Vec<T>, Error> {
        let width = self.block_rows.min(self.rows);
        let mut outputs = policy.chunks_mut(width * self.actions);
        let mut values = Vec::with_capacity(self.rows);
        let mut pending = VecDeque::with_capacity(active);
        let mut layout = None;
        let finish =
            |values: &mut Vec<T>, rx: mpsc::Receiver<Reply<T>>| -> Result<RootBlock, Error> {
                let reply = rx
                    .recv()
                    .map_err(|_| Error::Device("CPU root worker disconnected".into()))?;
                let result = reply.values.map_err(|e| at_offset(e, values.len()))?;
                values.extend(result);
                Ok(reply.block)
            };
        // The caller can acquire the next block while all workers are busy,
        // including when just one background worker was requested.
        let mut block = RootBlock::default();
        for first in (0..self.rows).step_by(width) {
            let end = (first + width).min(self.rows);
            block.clear();
            let status = capture(first..end, &mut block).and_then(|_| {
                let shape = block.layout();
                if block.scores.len() != (end - first) * self.actions
                    || layout.replace(shape).is_some_and(|s| s != shape)
                {
                    return Err(Error::Dimensions);
                }
                Ok(())
            });
            if let Err(e) = status {
                for rx in pending {
                    finish(&mut values, rx)?;
                }
                return Err(at_offset(e, first));
            }
            if active == 0 {
                let result = block
                    .read(self, outputs.next())
                    .map_err(|e| at_offset(e, first))?;
                values.extend(result);
                continue;
            }
            let next = if pending.len() == active {
                finish(&mut values, pending.pop_front().ok_or(Error::Dimensions)?)?
            } else {
                RootBlock::default()
            };
            let (complete, rx) = mpsc::channel();
            pending.push_back(rx);
            submit(Job {
                stream: self,
                block,
                policy: outputs.next(),
                complete,
            });
            block = next;
        }
        for rx in pending {
            finish(&mut values, rx)?;
        }
        Ok(values)
    }
}

#[cfg(test)]
mod tests;
