//! Train on one action per live state and measure each prefix separately.

use super::*;
use selector::N;
use support::Evidence;

mod selector;
mod support;

// Reuse the scheduling, online averaging and projection checks from the full-coverage study.
include!("models.rs");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    replay: u64,
    initial: u64,
    anchors: [[usize; 2]; 2],
}

#[derive(Default, serde::Serialize)]
struct Prefix {
    setup_ns: u64,
    train_ns: u64,
    table_ns: u64,
    exports_ns: u64,
    reads_ns: u64,
}

fn one(task: Task, replay: u64, initial: u64, anchors: [usize; 2]) -> Result<Value> {
    let start = Instant::now();
    let input = Source::new(task, END, replay, initial)?;
    let plan = input.schedule.decisions()?;
    let mut run = plan.start(&input.model, DecisionLoss::Huber)?;
    let data = &input.data;
    let mut observations = data.evidence();
    let mut sets = BUDGETS.map(Models::new);
    let mut outputs = Vec::new();
    let mut meters = Vec::new();
    let mut reads = Vec::new();
    let setup_ns = ns(start);
    let tick = Instant::now();
    let mut evidence = Evidence::new(&data.legal)?;
    let mut prefix = Prefix {
        setup_ns,
        table_ns: ns(tick),
        ..Prefix::default()
    };

    for step in 1..=END {
        let tick = Instant::now();
        run.advance()?.ok_or("incomplete fit")?;
        if step.is_multiple_of(28) {
            run.sync();
        }
        prefix.train_ns += ns(tick);

        let tick = Instant::now();
        for _ in 0..data.spec.batch {
            evidence.add(observations.next().ok_or("short replay")?)?;
        }
        prefix.table_ns += ns(tick);

        if sets.iter().any(|window| window.reads(step)) {
            let tick = Instant::now();
            let model = run.models()?.0;
            let elapsed = ns(tick);
            prefix.exports_ns += elapsed;
            for window in &mut sets {
                if window.reads(step) {
                    window.push(&model.data, elapsed)?;
                }
            }
            // This extra read is charged to the matched checkpoint comparison.
            let tick = Instant::now();
            let q = input.probe(&mut run)?;
            prefix.reads_ns += ns(tick);
            let bits: Vec<_> = q.iter().flatten().map(|&v| (v as f32).to_bits()).collect();
            reads.push((step, bits));
        }

        let Some((set, anchor)) = sets.iter().zip(anchors).find(|(w, _)| w.horizon == step) else {
            continue;
        };
        let tick = Instant::now();
        evidence.check(step)?;
        prefix.table_ns += ns(tick);
        let (scores, predictions, forward_ns) = set.predict(&input, &plan)?;
        let tick = Instant::now();
        let policies = evidence.policies(&data.legal, &scores)?;
        let mask_ns = ns(tick);
        let tick = Instant::now();
        let chosen = evidence.decide(&policies, anchor)?;
        let score_ns = ns(tick);
        let mut plans = Vec::new();
        let mut plan_ns = Vec::new();
        for minimum in [1, 2, 4, 8] {
            let tick = Instant::now();
            let supported = evidence.supported(&data.legal, minimum)?;
            plans.push(evidence.table.plan(&supported)?);
            plan_ns.push(ns(tick));
        }
        let counts: Vec<_> = evidence.table.cells().map(|folds| &folds[0]).collect();
        outputs.push(json!({
            "end":step,"cells":counts,"predictions":predictions,
            "scores":chosen.values,"pooled":chosen.pooled,"repeated":chosen.repeated,
            "allowed":chosen.allowed,"plans":plans,
        }));
        let average_bytes = set
            .stream
            .iter()
            .map(Average::resident_bytes)
            .sum::<usize>();
        meters.push(json!({
            "prefix":prefix,"updates_ns":set.update_ns,"solo_exports_ns":set.export_ns,
            "forward_ns":forward_ns,"mask_ns":mask_ns,"score_ns":score_ns,"plan_ns":plan_ns,
            "table_bytes":evidence.table.bytes(),"count_bytes":evidence.count_bytes(),
            "average_bytes":average_bytes,
        }));
    }
    if observations.next().is_some() || reads.len() != 15 {
        return Err("unexpected replay or read schedule".into());
    }
    Ok(json!({"info":input.info(),"windows":outputs,"reads":reads,"meters":meters}))
}

#[test]
#[ignore = "train both real CPU trajectories"]
fn record() -> Result<()> {
    let input: Input = serde_json::from_reader(std::io::stdin().lock())?;
    println!();
    for (task, shift, anchors) in [
        (Task::Lake, 0, input.anchors[0]),
        (Task::Inventory, 10_000_000_000_000_000, input.anchors[1]),
    ] {
        let data = one(task, input.replay + shift, input.initial + shift, anchors)?;
        println!("support,{data}");
    }
    Ok(())
}
