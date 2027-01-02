//! Keep optimizer batches intact while changing the readout for one live successor.
//! Include the existing task definitions and run loop from the margins study.

use arbolearn::{
    rl::{Discrete, Step, Transition},
    root::Rule,
};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp,
    dqn::{Row, Update},
};
use problem::{Problem, Task};
use serde::Serialize;
use state::State;
use std::{
    fmt::Write,
    hash::{DefaultHasher, Hash, Hasher},
    time::Instant,
};

#[allow(dead_code)]
#[path = "../../../../../burn/bench/q_control/problem.rs"]
mod problem;
mod state;
include!(env!("REPAIR_REPLAY"));

type Agent = Dqn<Mlp>;
type Batch<'a> = [&'a Row<&'a [f32], ()>; BATCH];
const CUT: usize = 31;
const REPEAT: usize = 1;
const DETACHED: usize = 2;
const GUARD: usize = 3;

fn mask(batch: Batch<'_>) -> u8 {
    let mut bits = 0;
    for (i, row) in batch.iter().enumerate() {
        if row.next.continuation() != 0. {
            bits |= 1 << i;
        }
    }
    bits
}

fn targets(agent: &Agent, rows: Batch<'_>, append: Option<usize>) -> Result<[f32; BATCH]> {
    let values = if let Some(slot) = append {
        let mut extended = rows.to_vec();
        extended.push(rows[slot]);
        let y = agent.targets(&extended)?;
        assert_eq!(y.len(), BATCH + 1);
        assert_eq!(y[slot].to_bits(), y[BATCH].to_bits());
        y
    } else {
        agent.targets(&rows)?
    };
    assert!(values.iter().all(|x| x.is_finite()));
    Ok(values[..BATCH].try_into()?)
}

fn advance(
    agent: &mut Agent,
    arm: usize,
    rows: Batch<'_>,
) -> Result<(Update, Option<[f32; BATCH]>)> {
    let live = if arm == GUARD { mask(rows) } else { 0 };
    if arm != DETACHED && live.count_ones() != 1 {
        return Ok((agent.update(&rows)?, None));
    }
    let extra = (arm == GUARD).then(|| live.trailing_zeros() as usize);
    let y = targets(agent, rows, extra)?;
    let update = agent.update_returns(&rows, &y.map(f64::from))?;
    Ok((update, Some(y)))
}

fn report(step: usize, update: Update) -> u32 {
    assert_eq!(update.step, step as u64);
    assert_eq!(update.synced, step.is_multiple_of(7));
    assert!(update.loss.is_finite());
    update.loss.to_bits()
}

fn words(values: &[u32]) -> String {
    let mut text = String::new();
    for value in values {
        write!(text, "{value:08x}").unwrap();
    }
    text
}

fn actions(agent: &Agent, states: &[View<'_>]) -> Result<String> {
    let rows = states.iter().collect::<Vec<_>>();
    let scores = agent.policy(Rule::Argmax).values(&rows)?;
    assert_eq!(scores.len(), rows.len());
    let mut choices = String::new();
    for (row, values) in rows.iter().zip(scores) {
        assert_eq!(row.actions.len(), values.len());
        let mut best = 0;
        for i in 1..values.len() {
            if values[i] > values[best] {
                best = i;
            }
        }
        assert!(row.actions[best] < 10);
        choices.push(char::from(b'0' + row.actions[best] as u8));
    }
    Ok(choices)
}

struct Trace {
    cut: State,
    end: State,
    losses: Vec<u32>,
    labels: Vec<(usize, [u32; BATCH])>,
    decisions: String,
}
impl Trace {
    fn matches(&self, other: &Self) -> bool {
        self.losses == other.losses
            && self.cut == other.cut
            && self.end == other.end
            && self.decisions == other.decisions
    }
}

impl Run {
    fn branch(
        &self,
        mut agent: Agent,
        arm: usize,
        batches: &[Batch<'_>],
        states: &[View<'_>],
        out: &mut String,
    ) -> Result<Trace> {
        let mut pause = None;
        let mut fit = 0;
        let mut syncs = 0u64;
        let mut losses = Vec::new();
        let mut labels = Vec::new();
        for (i, &batch) in batches.iter().enumerate() {
            let now = Instant::now();
            let (update, y) = advance(&mut agent, arm, batch)?;
            fit += now.elapsed().as_nanos();
            losses.push(report(i + 1, update));
            syncs |= u64::from(update.synced) << i;
            if let Some(record) = y {
                labels.push((i + 1, record.map(f32::to_bits)));
            }
            if i + 1 == CUT {
                pause = Some(State::capture(&agent)?);
            }
        }
        let (cut, payload) = pause.unwrap();
        let (end, _) = State::capture(&agent)?;
        let decisions = actions(&agent, states)?;
        writeln!(
            out,
            "R {arm} {fit} {} {syncs:016x} {decisions}",
            payload.len()
        )?;
        writeln!(out, "L {}", words(&losses))?;
        for (step, y) in &labels {
            writeln!(out, "Y {step} {}", words(y))?;
        }
        cut.emit("cut", out)?;
        end.emit("end", out)?;
        if arm != REPEAT {
            let now = Instant::now();
            let weights = agent.model().export()?;
            let model = Mlp::new(
                weights.inputs,
                weights.hidden,
                weights.outputs,
                &self.device,
                self.seed.wrapping_add(1),
            )?;
            let mut fresh = Dqn::new(model, &self.device, agent.config())?;
            fresh.restore(&State::saved(payload)?)?;
            let reset = now.elapsed().as_nanos();
            assert_eq!(fresh.updates(), CUT as u64);
            let before = State::capture(&fresh)?.0;
            assert!(before == cut);
            let mut tail = Vec::new();
            let now = Instant::now();
            for (i, &batch) in batches.iter().enumerate().skip(CUT) {
                let (update, _) = advance(&mut fresh, arm, batch)?;
                tail.push(report(i + 1, update));
            }
            let replay = now.elapsed().as_nanos();
            assert_eq!(tail, losses[CUT..]);
            let after = State::capture(&fresh)?.0;
            assert!(after == end);
            assert_eq!(actions(&fresh, states)?, decisions);
            writeln!(out, "J {reset} {replay} {}", words(&tail))?;
            before.emit("restored", out)?;
            after.emit("resumed", out)?;
        }
        Ok(Trace {
            cut,
            end,
            losses,
            labels,
            decisions,
        })
    }

    fn train(
        &self,
        agent: Agent,
        states: &[View<'_>],
        rows: &[Row<&[f32], ()>],
        out: &mut String,
    ) -> Result<()> {
        let (chunks, rest) = rows.as_chunks::<BATCH>();
        assert!(rest.is_empty() && chunks.len() == STEPS);
        let batches: Vec<_> = chunks.iter().map(|r| r.each_ref()).collect();
        let mut masks = String::new();
        for &batch in &batches {
            write!(masks, "{:x}", mask(batch))?;
        }
        let init = stamp(&agent.model().export()?.data);
        writeln!(out, "D {:016x} {init:016x} {masks}", replay(rows))?;
        let mut traces = Vec::new();
        for i in 0..4 {
            let arm = (self.offset + i) % 4;
            let run = self.branch(agent.clone(), arm, &batches, states, out)?;
            traces.push((arm, run));
        }
        traces.sort_by_key(|(arm, _)| *arm);
        let native = &traces[0].1;
        assert!(native.matches(&traces[REPEAT].1));
        assert!(native.matches(&traces[DETACHED].1));
        if traces[GUARD].1.labels.is_empty() {
            assert!(native.matches(&traces[GUARD].1));
        }
        witness(agent, &batches, &traces[DETACHED].1, out)
    }
}

// A terminal addition changes the number of host labels but preserves the live successor count.
fn witness(
    mut agent: Agent,
    batches: &[Batch<'_>],
    reference: &Trace,
    out: &mut String,
) -> Result<()> {
    let now = Instant::now();
    for (i, &batch) in batches.iter().enumerate() {
        let live = mask(batch);
        if live.count_ones() == 1 {
            let slot = live.trailing_zeros() as usize;
            let regular = targets(&agent, batch, None)?.map(f32::to_bits);
            let dummy = targets(&agent, batch, Some(slot ^ 1))?.map(f32::to_bits);
            let paired = targets(&agent, batch, Some(slot))?.map(f32::to_bits);
            assert_eq!(i + 1, reference.labels[i].0);
            assert_eq!(regular, reference.labels[i].1);
            for j in 0..BATCH {
                if j != slot {
                    assert_eq!(regular[j], dummy[j]);
                    assert_eq!(regular[j], paired[j]);
                }
            }
            writeln!(
                out,
                "W {} {} {} {}",
                i + 1,
                words(&regular),
                words(&dummy),
                words(&paired)
            )?;
        }
        assert_eq!(report(i + 1, agent.update(&batch)?), reference.losses[i]);
    }
    let cost = now.elapsed().as_nanos();
    assert!(State::capture(&agent)?.0 == reference.end);
    writeln!(out, "V {cost}")?;
    Ok(())
}
