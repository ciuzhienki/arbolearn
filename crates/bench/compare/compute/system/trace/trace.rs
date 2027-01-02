//! Inspect the failed Inventory trajectory without altering the measured training code.

use super::*;
use std::io::{BufWriter, Stdout, stdout};

const SEED: u64 = 126_228_760;

pub(super) struct Monitor<'a> {
    pub(super) cuts: &'a [usize],
    pad: bool,
    writer: BufWriter<Stdout>,
    bytes: Vec<u8>,
    layout: Vec<u8>,
    projected: Option<Value>,
}

impl Monitor<'_> {
    pub(super) fn prepare(&mut self, first: usize, mut index: Option<Index>) -> Option<Index> {
        if self.pad && first == CUTS[0] {
            let table = index
                .as_mut()
                .expect("missing projection after the first cut");
            assert_eq!(table.count, 1);
            assert_eq!(table.inputs.len(), 13);
            assert!(table.rows.iter().all(|&r| r == 0));
            table.inputs.extend_from_within(..);
            table.count = 2;
        }
        if let Some(table) = &index {
            let output = &mut self.layout;
            for &v in &[first, table.count, table.rows.len(), table.starts.len()] {
                output.extend_from_slice(&v.to_le_bytes());
            }
            for &x in &table.inputs {
                output.extend_from_slice(&x.to_le_bytes());
            }
            for &i in table.rows.iter().chain(&table.starts) {
                output.extend_from_slice(&i.to_le_bytes());
            }
        }
        index
    }

    // The target projection needed by update 32 can come from an earlier refresh.
    pub(super) fn refreshed(&mut self, table: &Index, position: usize, hidden: &[f32]) {
        if position <= 31 && table.begin + table.starts.len() > 32 {
            assert_eq!(hidden.len(), table.count * 127);
            assert_eq!(table.inputs.len(), table.count * 13);
            let from = table.starts[31 - table.begin] + 4;
            let id = table.rows[from];
            assert!(table.rows[from..from + 4].iter().all(|&r| r == id));
            let values = &hidden[id * 127..(id + 1) * 127];
            assert!(values.iter().all(|v| v.is_finite()));
            self.projected = Some(json!({
                "refresh":position + 1, "index":id,
                "activation":values.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
            }));
        }
    }

    pub(super) fn step(
        &mut self,
        run: &CpuRun<'_>,
        table: Option<&Index>,
        loss: f32,
    ) -> Result<()> {
        let adam = &run.state.online;
        let n = run.state.plan.replay.batches[run.completed() - 1]
            .base
            .len();
        let width = table.map_or(0, |i| i.count);
        let data = &mut self.bytes;
        data.clear();
        for word in [run.completed(), adam.updates, n, width] {
            data.extend_from_slice(&u32::try_from(word)?.to_le_bytes());
        }
        data.extend_from_slice(&loss.to_le_bytes());
        for values in [
            &run.work.activations[..n * 127],
            &run.predictions[..n],
            run.work.targets.as_slice(),
            &run.slopes[..n],
            &run.grad,
            &adam.first,
            &adam.second,
            &adam.weights,
            &run.state.target,
        ] {
            for &value in values {
                assert!(value.is_finite());
                data.extend_from_slice(&value.to_le_bytes());
            }
        }
        assert_eq!(data.len(), 20 + 4 * (130 * n + 5 * 2418));
        self.writer.write_all(data)?;
        Ok(())
    }
}

fn endpoint(data: &Problem, result: &Evidence) -> Result<Value> {
    Ok(json!({
        "state": digest(&result.state)?,
        "losses": digest(&result.losses)?,
        "greedy": [actions(data, &result.models.0)?, actions(data, &result.models.1)?],
    }))
}

#[test]
#[ignore = "one retrospective replay of the stopped Inventory case"]
fn diagnose() -> Result<()> {
    let data = Case {
        task: Task::Inventory,
        steps: 12,
        seed: SEED,
    }
    .data()?;
    let rows = stream(&data, "mix")?;
    let model = initial(&data, 0)?;
    let replay = packed(&data, &rows)?;
    let selected = &replay.batches[31];
    let links = selected.successors.as_ref().ok_or("missing successors")?;
    assert_eq!(selected.base.len(), 4);
    assert_eq!(links.roots.next.len(), 4 * 13);
    assert_eq!(links.roots.discounts.len(), 4);
    assert!(links.roots.discounts.iter().all(|&d| d > 0.));
    let plan = replay.decisions()?;
    let mut anchors = Vec::new();
    for arm in ["cursor", "pair", "resume"] {
        let (_, result) = timed(&data, &rows, &model, arm, &[0; 4])?;
        anchors.push(endpoint(&data, &result)?);
    }
    let header = json!({
        "seed": SEED, "anchors": anchors, "replay": checkpoint::replay_digest(&replay)?
    });
    writeln!(stdout(), "\nTRACE1\n{header}")?;
    // Modes zero through seven correspond to subsets of the three cuts.
    for id in 0..10 {
        let mask = if id == 9 { 7 } else { id };
        let cuts = CUTS
            .into_iter()
            .enumerate()
            .filter_map(|(i, t)| (mask & (1 << i) != 0).then_some(t))
            .collect::<Vec<_>>();
        let arm = match id {
            8 => "cursor",
            0 => "pair",
            _ => "resume",
        };
        let mut monitor = Monitor {
            cuts: &cuts,
            pad: id == 9,
            writer: BufWriter::with_capacity(128 * 1024, stdout()),
            bytes: Vec::with_capacity(60_000),
            layout: Vec::new(),
            projected: None,
        };
        let run = plan.start(&model, DecisionLoss::Huber)?;
        let initial = digest(&save(&run, vec![])?.state)?;
        let mut losses = Vec::with_capacity(8 * STEPS);
        let (run, work) = index::observed(run, arm, &[0; 4], &mut losses, &mut monitor)?;
        let result = save(&run, losses)?;
        let footer = json!({
            "id": id, "cuts": cuts, "restarts": work.restored, "initial": initial,
            "endpoint": endpoint(&data, &result)?,
            "projected":monitor.projected, "layout":digest(&monitor.layout)?
        });
        writeln!(monitor.writer, "{footer}")?;
        monitor.writer.flush()?;
    }
    writeln!(stdout(), "END1")?;
    Ok(())
}
