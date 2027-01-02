//! Choose the next segment using only available input features.

use super::{CpuRun, DecisionPlan, Index, PERIOD, Result, cache, ns, save};
use serde::Serialize;
use std::{collections::HashMap, time::Instant};

#[derive(Debug, Default, Serialize)]
pub(super) struct Work {
    guards: usize,
    comparisons: usize,
    skips: usize,
    attempts: usize,
    probes: usize,
    misses: usize,
    last: usize,
    discarded: usize,
    tables: usize,
    indexed: usize,
    refreshes: usize,
    hidden: usize,
    heads: usize,
    payload: usize,
    restored: usize,
    lookup_ns: u64,
    restore_ns: u64,
}

struct Segment {
    index: Option<Index>,
    kept: usize,
    finish: usize,
}

fn direct(finish: usize) -> Segment {
    Segment {
        index: None,
        kept: 0,
        finish,
    }
}

fn repeated(batch: &[f32], width: usize, work: &mut Work) -> bool {
    work.guards += 1;
    let (first, others) = batch.split_at(width);
    others.chunks_exact(width).any(|other| {
        work.comparisons += 1;
        first
            .iter()
            .zip(other)
            .all(|(a, b)| a.to_bits() == b.to_bits())
    })
}

fn select(plan: &DecisionPlan<'_>, start: usize, arm: &str, work: &mut Work) -> Segment {
    let replay = plan.replay;
    let width = replay.inputs;
    let span = if arm == "short" { 8 } else { 32 };
    let end = (start / span * span + span).min(replay.batches.len());
    let first = &replay.batches[start].actions.current;
    if arm == "guard" && !repeated(first, width, work) {
        work.skips += 1;
        return direct(start + 1);
    }
    work.attempts += 1;
    let mut inputs = Vec::new();
    let mut rows = Vec::new();
    // The unchanged projection kernel addresses starts by global update number.
    let mut starts = vec![0; start];
    let mut ids = HashMap::<Vec<u32>, usize>::new();
    let mut key = Vec::with_capacity(width);
    let mut finish = end;
    let mut kept = end;
    'updates: for (t, batch) in replay.batches.iter().enumerate().take(end).skip(start) {
        let current = &batch.actions.current;
        let next = batch.successors.as_ref().map_or(&[][..], |s| &s.roots.next);
        let count = (current.len() + next.len()) / width;
        let valid = rows.len();
        let marked = inputs.len();
        starts.push(valid);
        let features = current.chunks_exact(width).chain(next.chunks_exact(width));
        for (i, x) in features.enumerate() {
            work.probes += 1;
            key.clear();
            key.extend(x.iter().map(|v| v.to_bits()));
            let id = if let Some(&id) = ids.get(&key) {
                id
            } else {
                let id = ids.len();
                if id == plan.rows {
                    work.misses += 1;
                    work.last += usize::from(t + 1 == end && i + 1 == count);
                    if matches!(arm, "short" | "block") {
                        work.discarded += rows.len() + 1;
                        return direct(end);
                    }
                    // Roll back every partial row and feature before projecting the prefix.
                    work.discarded += i + 1;
                    if t == start {
                        return direct(t + 1);
                    }
                    rows.truncate(valid);
                    inputs.truncate(marked);
                    finish = t + 1;
                    kept = t;
                    break 'updates;
                }
                inputs.extend_from_slice(x);
                ids.insert(key.clone(), id);
                id
            };
            rows.push(id);
        }
    }
    if kept == end {
        starts.push(rows.len());
    }
    let count = inputs.len() / width;
    let index = Index {
        inputs,
        rows,
        starts,
        count,
    };
    Segment {
        index: Some(index),
        kept,
        finish,
    }
}

fn check_restart(run: CpuRun<'_>) -> Result<CpuRun<'_>> {
    let before = save(&run, Vec::new())?;
    let checkpoint = run.checkpoint();
    drop(run);
    let restored = checkpoint.resume()?;
    if save(&restored, Vec::new())? != before {
        return Err("restart changed training state".into());
    }
    Ok(restored)
}

pub(super) fn train<'a>(
    mut run: CpuRun<'a>,
    arm: &str,
    cuts: &[usize],
    trace: &mut Vec<u8>,
) -> Result<(CpuRun<'a>, Work)> {
    let plan = run.state.plan;
    let total = plan.replay.batches.len();
    let mut work = Work::default();
    while run.completed() < total {
        let start = Instant::now();
        let segment = match arm {
            "cursor" | "repeat" => direct(total),
            "short" | "block" | "prefix" | "guard" => select(plan, run.completed(), arm, &mut work),
            _ => return Err("unknown method".into()),
        };
        let until = segment
            .finish
            .min(cuts.get(work.restored).copied().unwrap_or(total));
        if until <= run.completed() {
            return Err("invalid checkpoint position".into());
        }
        let mut projection = segment.index.as_ref().map(|table| table.attach(&run));
        let active = segment.kept.min(until).saturating_sub(run.completed());
        if let Some(index) = &segment.index {
            work.tables += 1;
            work.indexed += active;
            work.payload = work.payload.max(index.size(run.state.shape).1);
        }
        work.lookup_ns += ns(start);
        while run.completed() < until {
            let loss = if run.completed() < segment.kept {
                cache::step(&mut run, &mut projection)?
            } else {
                let batch = &plan.replay.batches[run.completed()];
                let live = batch
                    .successors
                    .as_ref()
                    .map_or(0, |s| s.roots.next.len() / plan.replay.inputs);
                work.hidden += batch.base.len() + 2 * live;
                work.heads += batch.base.len() + 8 * live;
                run.advance()?
            }
            .ok_or("incomplete fit")?;
            if !loss.huber.is_finite() || loss.huber.to_bits() != loss.objective.to_bits() {
                return Err("invalid Huber loss".into());
            }
            trace.extend_from_slice(&loss.huber.to_le_bytes());
            trace.extend_from_slice(&loss.objective.to_le_bytes());
            if run.completed().is_multiple_of(PERIOD) {
                run.sync();
            }
        }
        if let Some(table) = &segment.index {
            let refreshes = projection.as_ref().ok_or("missing scratch")?.refreshes;
            let projected = (active + refreshes) * table.count;
            work.hidden += projected;
            work.heads += 4 * projected;
            work.refreshes += refreshes;
        }
        drop(projection);
        drop(segment);
        if cuts.get(work.restored) == Some(&run.completed()) {
            let begin = Instant::now();
            run = check_restart(run)?;
            work.restore_ns += ns(begin);
            work.restored += 1;
        }
    }
    if cuts.len() != work.restored || trace.len() != total * 8 {
        return Err("checkpoint or loss count".into());
    }
    Ok((run, work))
}

#[test]
fn late_overflow_keeps_complete_rows_and_gradients() -> Result<()> {
    use super::{Case, DecisionLoss, Task, initial, packed, subset};

    let data = Case {
        task: Task::Lake,
        seed: 51861,
        steps: 36,
    }
    .data()?;
    let rows = data.rows()?;
    let replay = packed(&data, &subset(&data, &rows, 22)?, "late")?;
    let plan = replay.decisions()?;
    let model = initial(&data, 0)?;
    let mut plain = plan.start(&model, DecisionLoss::Huber)?;
    let mut candidate = plan.start(&model, DecisionLoss::Huber)?;
    let mut work = Work::default();
    let selected = select(&plan, 0, "guard", &mut work);
    assert_eq!((selected.kept, selected.finish, work.last), (31, 32, 1));
    let index = selected.index.ok_or("missing prefix")?;
    assert_eq!(index.count, 11);
    let mut cache = Some(index.attach(&candidate));
    let bits = |x: &[f32]| x.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    for t in 0..32 {
        let fresh = plain.advance()?.ok_or("missing baseline step")?;
        let actual = if t < 31 {
            cache::step(&mut candidate, &mut cache)?
        } else {
            candidate.advance()?
        };
        assert_eq!(
            fresh.huber.to_bits(),
            actual.ok_or("missing step")?.huber.to_bits()
        );
        assert_eq!(bits(&plain.grad), bits(&candidate.grad));
        assert_eq!(bits(&plain.work.targets), bits(&candidate.work.targets));
        assert_eq!(
            bits(&plain.work.activations),
            bits(&candidate.work.activations)
        );
        assert_eq!(save(&plain, vec![])?.state, save(&candidate, vec![])?.state);
        if t == 9 || t == 27 {
            plain.sync();
            candidate.sync();
        }
    }
    assert_eq!(cache.ok_or("missing cache")?.refreshes, 3);
    Ok(())
}

#[test]
fn guard_compares_signed_zero_bits() {
    let mut work = Work::default();
    assert!(!repeated(&[1., 0., 1., -0.], 2, &mut work));
    assert!(repeated(&[1., 0., 1., -0., 1., 0.], 2, &mut work));
    assert_eq!(work.comparisons, 3);
}

#[test]
fn repeated_first_row_can_overflow_on_a_successor() -> Result<()> {
    use super::{Case, Task, packed, subset};
    let data = Case {
        task: Task::Lake,
        seed: 74019,
        steps: 12,
    }
    .data()?;
    let rows = data.rows()?;
    let mut replay = packed(&data, &subset(&data, &rows, 22)?, "late")?;
    let batch = &mut replay.batches[0];
    let first = batch.actions.current[..16].to_vec();
    for (i, x) in batch
        .actions
        .current
        .as_chunks_mut::<16>()
        .0
        .iter_mut()
        .enumerate()
    {
        if x.as_slice() != first {
            x[15] = (512 + i) as f32 / 1024.;
        }
    }
    let next = &mut batch.successors.as_mut().ok_or("no successors")?.roots.next;
    for (i, x) in next.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        x[15] = (768 + i) as f32 / 1024.;
    }
    let plan = replay.decisions()?;
    let mut w = Work::default();
    let result = select(&plan, 0, "guard", &mut w);
    assert!(result.index.is_none());
    assert_eq!(
        (result.finish, w.skips, w.misses, w.discarded),
        (1, 0, 1, 24)
    );
    Ok(())
}
