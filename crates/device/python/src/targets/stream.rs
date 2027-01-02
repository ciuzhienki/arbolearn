//! Overlap snapshotting Python-owned rows with their CPU reductions.
//! Only owned Rust vectors cross threads. No worker calls Python, even on
//! failure. Consume results in row order so scheduling cannot affect errors.

use super::{Error, Rule, input::Source};
use arbolearn_device::{RootBlock, RootStream, TargetColumns, VisitRow};
use pyo3::buffer::ReadOnlyCell;
use std::{hint::select_unpredictable, ops::Range};

const SLOTS: usize = 32 * 1024;
// On one core, reuse a pair of input tiles while they are in cache.
const SERIAL_SLOTS: usize = 8 * 1024;

pub(super) fn direct_maximum(
    workers: usize,
    actions: usize,
    slots: usize,
    rule: Rule,
    paired: bool,
) -> bool {
    let neon = cfg!(all(target_arch = "aarch64", target_feature = "neon"));
    if paired {
        // Only argmax evaluates the first winner. A tied greedy policy
        // must still average the payoffs over every winning action.
        // On wider batches a pipeline of owned blocks uses the extra
        // workers well enough to pay for copying both tables.
        let small = workers <= 4 && slots <= 8 * SLOTS;
        return neon && (workers == 1 || small) && rule == Rule::Argmax && actions >= 32;
    }
    // Fixed NEON rows are faster through the owned batch, even
    // including the snapshot of the scores and eligibility.
    workers == 1
        && !(neon && matches!(actions, 8 | 16))
        && matches!(
            rule,
            Rule::Argmax | Rule::EpsilonGreedy(0.) | Rule::Elite(1)
        )
}

pub(super) fn worthwhile(
    workers: usize,
    actions: usize,
    slots: usize,
    paired: bool,
    full: bool,
    rule: Rule,
) -> bool {
    let peak = matches!(
        rule,
        Rule::Argmax | Rule::EpsilonGreedy(0.) | Rule::Elite(1)
    );
    if workers == 1 {
        // Keep only the current tile of both score columns in cache.
        // This also limits one-shot softmax scratch on wide x86 rows.
        let wide = cfg!(target_arch = "x86_64")
            && actions >= 33
            && matches!(rule, Rule::Boltzmann(_) | Rule::EpsilonGreedy(_));
        return (wide || (paired && peak)) && slots >= 4 * SERIAL_SLOTS && actions <= SERIAL_SLOTS;
    }
    if !paired {
        return !full && peak && workers >= 3 && slots >= 8 * SLOTS && actions <= SLOTS;
    }
    let blocks = if rule == Rule::Visits { 8 } else { 16 };
    workers >= 3 && slots >= blocks * SLOTS && actions <= SLOTS
}

fn copy<T: pyo3::buffer::Element>(dst: &mut Vec<T>, src: &[ReadOnlyCell<T>]) {
    dst.extend(src.iter().map(ReadOnlyCell::get));
}

pub(super) fn copy_payoffs(
    output: &mut Vec<f64>,
    scores: &[ReadOnlyCell<f64>],
    payoffs: &[ReadOnlyCell<f64>],
) -> Result<(), Error> {
    if scores.len() != payoffs.len() {
        return Err(Error::Dimensions);
    }
    // Retain non-finite selectors in the payoff slot. The consumer
    // applies the original mask before checking either score. Reading
    // eligibility here as well would only add another pass over it.
    output.extend(scores.iter().zip(payoffs).map(|(s, c)| {
        let x = s.get();
        select_unpredictable(x.is_finite(), c.get(), x)
    }));
    Ok(())
}

fn fill(block: &mut RootBlock, src: &Source<'_>, range: Range<usize>) -> Result<(), Error> {
    let scores = src.scores.get(range.clone()).ok_or(Error::Dimensions)?;
    if let Some(mask) = src.flags {
        let m = mask.get(range.clone()).ok_or(Error::Dimensions)?;
        block.eligible.extend(m.iter().map(|x| x.get() != 0));
    }
    if let Some((critic, false)) = src.pair {
        // With visit weights or uniform exploration the selector affects
        // only validity. Preserve invalid slots in the payoff column.
        // Masking and the row error still belong to RootReadout.
        let payoffs = critic.get(range.clone()).ok_or(Error::Dimensions)?;
        copy_payoffs(&mut block.scores, scores, payoffs)?;
    } else {
        copy(&mut block.scores, scores);
        if let Some((critic, _)) = src.pair {
            copy(
                &mut block.critic,
                critic.get(range.clone()).ok_or(Error::Dimensions)?,
            );
        }
    }
    if let Some(visits) = src.counts {
        copy(
            &mut block.visits,
            visits.get(range.clone()).ok_or(Error::Dimensions)?,
        );
    }
    Ok(())
}

fn row_error(row: usize, error: arbolearn::root::Error) -> Error {
    match error {
        arbolearn::root::Error::NonFinite => Error::Numerical { row },
        arbolearn::root::Error::Dimensions => Error::Dimensions,
        _ => Error::Root { row },
    }
}

impl Source<'_> {
    // The interpreter stays attached throughout. Increasing the row count
    // requires no extra storage other than the requested outputs.
    pub(super) fn visits(
        &self,
        counts: &[ReadOnlyCell<u32>],
        full: bool,
    ) -> Result<TargetColumns, Error> {
        if self.actions == 8 {
            self.read_visits(counts, full, 8)
        } else {
            self.read_visits(counts, full, self.actions)
        }
    }

    // At eight slots the reduction reads one complete block. Keep the
    // width known across decoding and the conditional scalar retry.
    #[inline(always)]
    fn read_visits(
        &self,
        counts: &[ReadOnlyCell<u32>],
        full: bool,
        n: usize,
    ) -> Result<TargetColumns, Error> {
        let mut critics = self.pair.map(|(q, _)| q.chunks_exact(n));
        let mut masks = self.flags.map(|m| m.chunks_exact(n));
        let mut policy = if full {
            vec![0.; self.scores.len()]
        } else {
            Vec::new()
        };
        let mut output = policy.chunks_exact_mut(n);
        let mut value = Vec::with_capacity(self.scores.len() / n);
        for (row, (scores, visits)) in self
            .scores
            .chunks_exact(n)
            .zip(counts.chunks_exact(n))
            .enumerate()
        {
            let view = VisitRow {
                scores,
                visits,
                critic: critics.as_mut().and_then(Iterator::next),
                eligible: masks.as_mut().and_then(Iterator::next),
            };
            let v = view
                .read_by(
                    ReadOnlyCell::get,
                    ReadOnlyCell::get,
                    ReadOnlyCell::get,
                    output.next(),
                )
                .map_err(|e| row_error(row, e))?;
            value.push(v);
        }
        Ok(TargetColumns {
            actions: n,
            policy,
            value,
        })
    }

    // Read the cells on the caller, keeping Python attached.
    // No snapshot of a writable Python buffer crosses to a worker.
    pub(super) fn maxima(&self, mask: &[ReadOnlyCell<u8>]) -> Result<Vec<f64>, Error> {
        if let Some((payoffs, _)) = self.pair {
            return self
                .scores
                .chunks_exact(self.actions)
                .zip(payoffs.chunks_exact(self.actions))
                .zip(mask.chunks_exact(self.actions))
                .enumerate()
                .map(|(row, ((scores, critic), flags))| {
                    arbolearn::root::masked_argmax_by(scores, critic, flags, |x, y, m| {
                        (x.get(), y.get(), m.get() != 0)
                    })
                    .map(|(_, value)| value)
                    .map_err(|e| row_error(row, e))
                })
                .collect();
        }
        self.scores
            .chunks_exact(self.actions)
            .zip(mask.chunks_exact(self.actions))
            .enumerate()
            .map(|(row, (scores, flags))| {
                arbolearn::root::masked_maximum_by(scores, flags, |x, m| (x.get(), m.get() != 0))
                    .map_err(|e| row_error(row, e))
            })
            .collect()
    }

    pub(super) fn cpu_targets(
        &self,
        rule: Rule,
        workers: usize,
        full: bool,
    ) -> Result<TargetColumns, Error> {
        let actions = self.actions;
        let slots = if workers == 1 {
            SERIAL_SLOTS
        } else if rule == Rule::Visits && self.scores.len() >= 16 * SLOTS {
            // Keep enough blocks in flight while reducing handoffs.
            // Each slot needs a score, one count and at most one mask byte.
            3 * SLOTS / 2
        } else {
            SLOTS
        };
        let stream = RootStream {
            actions,
            rows: self.scores.len() / actions,
            block_rows: (slots / actions).max(1),
            workers,
            rule,
        };
        // Re-reading a payoff per row is expensive for short menus.
        // Keep those on the fused short-row reducer.
        let min_width = if workers == 1 { 128 } else { 64 };
        if rule == Rule::Argmax
            && actions >= min_width
            && !full
            && let Some((payoffs, _)) = self.pair
        {
            // Validate every live payoff, but copy only the selectors.
            // The owner reads one payoff per row after the workers finish.
            // Keep nonfinite payoffs in the selector so that masking,
            // ties and first-error ordering stay in the core root rule.
            let slots = stream.argmax_slots(|range, block| {
                let range = range.start * actions..range.end * actions;
                let xs = self.scores.get(range.clone()).ok_or(Error::Dimensions)?;
                let ys = payoffs.get(range.clone()).ok_or(Error::Dimensions)?;
                copy_payoffs(&mut block.scores, ys, xs)?;
                if let Some(ms) = self.flags {
                    let m = ms.get(range).ok_or(Error::Dimensions)?;
                    block.eligible.extend(m.iter().map(|x| x.get() != 0));
                }
                Ok(())
            })?;
            let value = slots
                .into_iter()
                .zip(payoffs.chunks_exact(actions))
                .map(|(slot, row)| {
                    row.get(slot)
                        .map(ReadOnlyCell::get)
                        .ok_or(Error::Dimensions)
                })
                .collect::<Result<_, _>>()?;
            return Ok(TargetColumns {
                actions,
                value,
                policy: Vec::new(),
            });
        }
        let capture = |range: Range<usize>, block: &mut RootBlock| {
            fill(block, self, range.start * actions..range.end * actions)
        };
        if full {
            stream.targets(capture)
        } else {
            let value = stream.values(capture)?;
            Ok(TargetColumns {
                actions,
                policy: Vec::new(),
                value,
            })
        }
    }
}
