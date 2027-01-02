//! Inspect the first few batches before allocating a projection table.

use super::{
    BLOCK, CUTS, CpuRun, Index, MlpSchedule, PERIOD, Result, SIZES, SPANS, STEPS, cache, ns, save,
};
use serde::Serialize;
use std::{collections::HashMap, time::Instant};

const LIMIT: usize = 13;
type Key = [u32; LIMIT];

#[derive(Default, Serialize)]
pub(super) struct Work {
    decisions: Vec<usize>,
    checks: usize,
    lookups: usize,
    tables: usize,
    indexed: usize,
    refreshes: usize,
    hidden: usize,
    heads: usize,
    payload: usize,
    restored: usize,
    probe_ns: u64,
    lookup_ns: u64,
    restore_ns: u64,
    blocks_ns: [u64; STEPS / BLOCK],
}

fn features(replay: &MlpSchedule, t: usize) -> impl Iterator<Item = &[f32; LIMIT]> {
    let b = &replay.batches[t];
    let next = b.successors.as_ref().map_or(&[][..], |s| &s.roots.next);
    b.actions
        .current
        .as_chunks::<LIMIT>()
        .0
        .iter()
        .chain(next.as_chunks::<LIMIT>().0)
}

fn choose(
    replay: &MlpSchedule,
    start: usize,
    arm: &str,
    selection: &[usize; 4],
    work: &mut Work,
) -> Result<usize> {
    let n = replay.batches[start].base.len();
    let steps = match arm {
        "cursor" | "repeat" => return Ok(0),
        "short" => return Ok(8),
        "medium" => return Ok(16),
        "full" => return Ok(BLOCK),
        "static" => {
            let i = SIZES
                .iter()
                .position(|&size| size == n)
                .ok_or("unregistered width")?;
            let span = selection[i];
            if !SPANS.contains(&span) {
                return Err("unknown fixed span".into());
            }
            return Ok(span);
        }
        "one" => 1,
        "pair" | "resume" | "union" => 2,
        "scan" => BLOCK,
        _ => return Err("unknown arm".into()),
    };
    // No probe can exceed the known feature limit on this workload.
    if n >= LIMIT {
        return Ok(BLOCK);
    }
    let mut last = HashMap::<Key, usize>::with_capacity(LIMIT);
    let mut largest = 0;
    for t in start..start + steps {
        let mut unique = 0;
        for x in features(replay, t) {
            unique += usize::from(last.insert(x.map(f32::to_bits), t) != Some(t));
            work.checks += 1;
        }
        largest = largest.max(unique);
    }
    Ok(if largest > n || (arm == "union" && last.len() > n) {
        0
    } else if last.len() > n || (arm == "one" && largest == n) {
        8
    } else {
        BLOCK
    })
}

fn table(replay: &MlpSchedule, begin: usize, end: usize, work: &mut Work) -> Result<Index> {
    let mut ids = HashMap::<Key, usize>::with_capacity(LIMIT);
    let mut inputs = Vec::with_capacity(LIMIT * LIMIT);
    let mut starts = Vec::with_capacity(end - begin + 1);
    let mut rows = Vec::with_capacity(2 * replay.batches[begin].base.len() * (end - begin));
    for t in begin..end {
        starts.push(rows.len());
        for row in features(replay, t) {
            work.lookups += 1;
            let next = ids.len();
            let id = *ids.entry(row.map(f32::to_bits)).or_insert_with(|| {
                inputs.extend_from_slice(row);
                next
            });
            if id >= LIMIT {
                return Err("feature capacity".into());
            }
            rows.push(id);
        }
    }
    starts.push(rows.len());
    Ok(Index {
        begin,
        inputs,
        rows,
        starts,
        count: ids.len(),
    })
}

fn restart(run: CpuRun<'_>) -> Result<CpuRun<'_>> {
    let before = save(&run, vec![])?;
    let checkpoint = run.checkpoint();
    drop(run);
    let next = checkpoint.resume()?;
    if before != save(&next, vec![])? {
        return Err("recovery changed training state".into());
    }
    Ok(next)
}

pub(super) fn train<'a>(
    mut run: CpuRun<'a>,
    arm: &str,
    selection: &[usize; 4],
    trace: &mut Vec<u8>,
) -> Result<(CpuRun<'a>, Work)> {
    let replay = run.state.plan.replay;
    if replay.inputs != LIMIT || replay.outputs != 5 || replay.batches.len() != STEPS {
        return Err("wrong inventory dimensions".into());
    }
    let cuts = if arm == "resume" { &CUTS[..] } else { &[] };
    let mut work = Work::default();
    while run.completed() < STEPS {
        let clock = Instant::now();
        let block = run.completed() / BLOCK;
        let span = choose(replay, block * BLOCK, arm, selection, &mut work)?;
        work.decisions.push(span);
        work.probe_ns += ns(clock);
        let next_cut = cuts.get(work.restored).copied().unwrap_or(STEPS);
        let stop = next_cut.min((block + 1) * BLOCK);
        while run.completed() < stop {
            let first = run.completed();
            let build = Instant::now();
            let (end, index) = if let Some(group) = first.checked_div(span) {
                let end = (group + 1) * span;
                (end.min(stop), Some(table(replay, first, end, &mut work)?))
            } else {
                (stop, None)
            };
            let mut projection = index.as_ref().map(|i| i.attach(&run));
            work.lookup_ns += ns(build);
            while run.completed() < end {
                let loss = cache::step(&mut run, &mut projection)?.ok_or("incomplete fit")?;
                if !loss.huber.is_finite() || loss.huber.to_bits() != loss.objective.to_bits() {
                    return Err("unexpected Huber loss".into());
                }
                trace.extend_from_slice(&loss.huber.to_le_bytes());
                trace.extend_from_slice(&loss.objective.to_le_bytes());
                if run.completed().is_multiple_of(PERIOD) {
                    run.sync();
                }
            }
            if let Some(i) = &index {
                let refresh = projection.as_ref().ok_or("missing projection")?.refreshes;
                let count = (end - first + refresh) * i.count;
                work.tables += 1;
                work.indexed += end - first;
                work.refreshes += refresh;
                work.hidden += count;
                work.heads += count * replay.outputs;
                work.payload = work.payload.max(i.size(run.state.shape).1);
            } else {
                for batch in &replay.batches[first..end] {
                    let n = batch.base.len();
                    let slots = batch
                        .successors
                        .as_ref()
                        .ok_or("missing successors")?
                        .roots
                        .slots
                        .len();
                    work.hidden += 3 * n;
                    work.heads += n + 2 * slots;
                }
            }
        }
        if next_cut < STEPS && next_cut == run.completed() {
            let before = Instant::now();
            run = restart(run)?;
            work.restore_ns += ns(before);
            work.restored += 1;
        }
        work.blocks_ns[block] += ns(clock);
    }
    if trace.len() != STEPS * 8 || work.restored != cuts.len() {
        return Err("loss or restart count".into());
    }
    Ok((run, work))
}

#[test]
fn distinguish_a_new_row_from_a_shift_in_support() -> Result<()> {
    use super::{Case, Task, packed, stream};
    let data = Case {
        task: Task::Inventory,
        seed: 714523,
        steps: 12,
    }
    .data()?;
    let mut replay = packed(&data, &stream(&data, "four")?)?;
    let select = |plan: &MlpSchedule, arm| choose(plan, 0, arm, &[0; 4], &mut Work::default());
    for (i, batch) in replay.batches.iter_mut().take(2).enumerate() {
        let next = &mut batch.successors.as_mut().ok_or("missing links")?.roots.next;
        for items in [&mut batch.actions.current, next] {
            for (j, x) in items.as_chunks_mut::<LIMIT>().0.iter_mut().enumerate() {
                x.fill(0.);
                x[0] = (j + i) as f32;
            }
        }
    }
    assert_eq!(select(&replay, "one")?, 8);
    assert_eq!(select(&replay, "pair")?, 8);
    assert_eq!(select(&replay, "union")?, 0);
    let first = replay.batches[0].actions.current.clone();
    replay.batches[1].actions.current.clone_from(&first);
    replay.batches[1]
        .successors
        .as_mut()
        .ok_or("missing links")?
        .roots
        .next = first;
    assert_eq!(select(&replay, "pair")?, 32);
    replay.batches[1].actions.current[LIMIT - 1] = -0.;
    assert_eq!(select(&replay, "pair")?, 0);
    assert_eq!(select(&replay, "one")?, 8);
    Ok(())
}
