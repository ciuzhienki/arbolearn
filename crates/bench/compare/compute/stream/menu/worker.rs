// Included after the shared online accumulator definitions.
use std::io::Write;

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    replay: u64,
    initial: u64,
    late: bool,
}

struct Branch {
    info: Value,
    model: Value,
    proof: Vec<u8>,
    measured: Vec<Value>,
    plans: Vec<Value>,
    planner_cost: Vec<Value>,
}

fn planning(data: &Problem) -> Result<(Vec<Value>, Vec<Value>)> {
    let start = Instant::now();
    let mut table = Evidence::new(&data.legal)?;
    let mut table_ns = ns(start);
    let mut costs = Vec::new();
    let mut decisions = Vec::new();
    let mut samples = data.evidence();
    for step in 1..=END {
        let tick = Instant::now();
        for _ in 0..data.spec.batch {
            table.add(samples.next().ok_or("short history")?)?;
        }
        table_ns += ns(tick);
        if BUDGETS.contains(&step) {
            let tick = Instant::now();
            table.check(step)?;
            table_ns += ns(tick);
            let mut plans = Vec::new();
            let mut times = Vec::new();
            for floor in [1, 2, 4, 8] {
                let tick = Instant::now();
                let menus = table.supported(&data.legal, floor)?;
                plans.push(table.table.plan(&menus)?);
                times.push(ns(tick));
            }
            decisions.push(json!(plans));
            costs.push(json!({
                "table_ns":table_ns, "table_bytes":table.table.bytes(), "plan_ns":times,
                "count_bytes":table.count_bytes(),
            }));
        }
    }
    if samples.next().is_some() {
        return Err("unexpected sample".into());
    }
    Ok((decisions, costs))
}

fn train(task: Task, replay: u64, initial: u64, late: bool, prefix: bool) -> Result<Branch> {
    let start = Instant::now();
    let input = Source::variant(task, END, replay, initial, prefix, late)?;
    let plan = input.schedule.decisions()?;
    let mut run = plan.start(&input.model, DecisionLoss::Huber)?;
    let (proof, proof_ns) = input.data.take_trace();
    if proof.len() != END * input.data.spec.batch * 12 {
        return Err("missing training input".into());
    }
    let mut sets = BUDGETS.map(Models::new);
    let mut windows = Vec::new();
    let mut measured = Vec::new();
    let mut reads = Vec::new();
    let setup_ns = ns(start);
    let mut train_ns = 0;
    let mut reads_ns = 0;
    let mut solo_reads = [0_u64; 2];
    let mut exports_ns = 0;
    let mut total = 0.;
    for step in 1..=END {
        let tick = Instant::now();
        let loss = run.advance()?.ok_or("incomplete fit")?.huber;
        if step.is_multiple_of(28) {
            run.sync();
        }
        train_ns += ns(tick);
        total += f64::from(loss);
        if sets.iter().any(|w| w.reads(step)) {
            let tick = Instant::now();
            let model = run.models()?.0;
            let elapsed = ns(tick);
            exports_ns += elapsed;
            for window in &mut sets {
                if window.reads(step) {
                    window.push(&model.data, elapsed)?;
                }
            }
            let tick = Instant::now();
            let forecasts = input.probe(&mut run)?;
            let elapsed = ns(tick);
            reads_ns += elapsed;
            for (window, clock) in sets.iter().zip(&mut solo_reads) {
                if window.reads(step) {
                    *clock += elapsed;
                }
            }
            let bits: Vec<_> = forecasts
                .iter()
                .flatten()
                .map(|&v| (v as f32).to_bits())
                .collect();
            reads.push((step, bits));
        }
        if let Some((set, &solo_reads_ns)) = sets
            .iter()
            .zip(&solo_reads)
            .find(|(w, _)| w.horizon == step)
        {
            let (_, predictions, forward_ns) = set.predict(&input, &plan)?;
            let average_bytes = set
                .stream
                .iter()
                .map(Average::resident_bytes)
                .sum::<usize>();
            windows.push(json!({
                "end":step, "predictions":predictions, "huber_sum":total, "last":loss.to_bits(),
            }));
            measured.push(json!({
                "setup_both_ns":setup_ns, "proof_both_ns":proof_ns, "sampling_both_ns":input.sampling_ns,
                "train_ns":train_ns, "exports_union_ns":exports_ns, "reads_union_ns":reads_ns,
                "solo_exports_ns":set.export_ns, "solo_reads_ns":solo_reads_ns, "updates_ns":set.update_ns,
                "forward_ns":forward_ns, "average_bytes":average_bytes,
            }));
        }
    }
    let (plans, planner_cost) = if prefix {
        (vec![], vec![])
    } else {
        planning(&input.data)?
    };
    Ok(Branch {
        info: input.info(),
        model: json!({"reads":reads,"windows":windows}),
        proof,
        measured,
        plans,
        planner_cost,
    })
}

// Transfer both actual menus and the common row. The collector keeps only the digest.
fn witness(full: &[u8], prefix: &[u8]) -> Result<Vec<u8>> {
    if full.len() != prefix.len() || !full.len().is_multiple_of(12) {
        return Err("schedule lengths differ".into());
    }
    let mut result = Vec::with_capacity(full.len() / 12 * 13);
    for (a, b) in full
        .as_chunks::<12>()
        .0
        .iter()
        .zip(prefix.as_chunks::<12>().0)
    {
        let mut copy = *a;
        copy[3] = b[3];
        if copy != *b || b[3] & a[3] != b[3] || (a[3] == 0) != (b[3] == 0) {
            return Err("different sample or illegal menu".into());
        }
        result.extend(*a);
        result.push(b[3]);
    }
    Ok(result)
}

#[test]
#[ignore = "paired CPU training"]
fn record() -> Result<()> {
    let request: Input = serde_json::from_reader(std::io::stdin().lock())?;
    for (task, shift) in [(Task::Lake, 0), (Task::Inventory, 10_000_000_000_000_000)] {
        let first = request.replay.is_multiple_of(2);
        let fit = |prefix| {
            train(
                task,
                request.replay + shift,
                request.initial + shift,
                request.late,
                prefix,
            )
        };
        let (all, prefix) = if first {
            (fit(false)?, fit(true)?)
        } else {
            let other = fit(true)?;
            (fit(false)?, other)
        };
        if all.info != prefix.info {
            return Err("different menus or initialization".into());
        }
        let bytes = witness(&all.proof, &prefix.proof)?;
        let row = json!({
            "info":all.info,"late":request.late,"all_first":first,
            "arms":[all.model,prefix.model], "plans":all.plans,
            "timing":[all.measured,prefix.measured,all.planner_cost],
        });
        let mut output = std::io::stdout().lock();
        writeln!(output, "\nmenu,{row}")?;
        output.write_all(&bytes)?;
        writeln!(output)?;
    }
    Ok(())
}

#[test]
fn equal_rows_with_a_strict_subset() -> Result<()> {
    let mut a = [0; 12];
    a[3] = 7;
    let mut b = a;
    b[3] = 2;
    assert_eq!(witness(&a, &b)?.len(), 13);
    b[3] = 8;
    assert!(witness(&a, &b).is_err());
    b[3] = 0;
    assert!(witness(&a, &b).is_err());
    b[3] = 7;
    b[4] = 1;
    assert!(witness(&a, &b).is_err());
    Ok(())
}

#[test]
fn late_tickets_change_on_the_correct_step() {
    for ticket in 0..128 {
        for step in [1, 384, 385, 768, 769, 1152, 1153, 1536] {
            assert_eq!(Problem::explore(false, step - 1, ticket), ticket == 0);
            let open = matches!(step, 385 | 768 | 1153 | 1536);
            assert_eq!(
                Problem::explore(true, step - 1, ticket),
                open && ticket <= 1
            );
        }
    }
}

#[test]
fn late_starts_with_one_action_for_every_live_successor() -> Result<()> {
    for prefix in [true, false] {
        let data = Source::variant(Task::Lake, 2, 101, 102, prefix, true)?;
        let (bytes, _) = data.data.take_trace();
        assert_eq!(bytes.len(), 2 * 11 * 12);
        let masks: Vec<_> = bytes
            .as_chunks::<12>()
            .0
            .iter()
            .map(|row| row[3].count_ones())
            .filter(|n| *n > 0)
            .collect();
        assert!(!masks.is_empty());
        assert!(masks.iter().all(|&n| n == if prefix { 1 } else { 4 }));
    }
    Ok(())
}

#[test]
#[ignore = "time one resident model call and one table lookup"]
fn latency() -> Result<()> {
    use std::hint::black_box;

    for task in [Task::Lake, Task::Inventory] {
        let data = Source::variant(task, 2, 107, 108, false, false)?;
        let plan = data.schedule.decisions()?;
        let mut run = plan.start(&data.model, DecisionLoss::Huber)?;
        let mut rows = Vec::new();
        let mut counts = Vec::new();
        let mut table = Vec::new();
        for (s, menu) in data.data.legal.iter().enumerate() {
            if let Some(&first) = menu.first() {
                let features = data.data.features.get(s).ok_or("missing state")?;
                rows.push((s, features, menu));
                table.push(first);
            } else {
                table.push(0);
            }
            counts.push(vec![1_u32; menu.len()]);
        }
        let mut block = |lookup: bool, n: usize| -> Result<u64> {
            let start = Instant::now();
            for (s, features, menu) in rows.iter().cycle().take(n) {
                let key = black_box(*s);
                let action = if lookup {
                    *table.get(key).ok_or("missing table row")?
                } else {
                    let values = run.predict(black_box(features))?;
                    let row = black_box(counts.get(key).ok_or("missing counts")?);
                    let mut best = None;
                    for &a in *menu {
                        let q = *values.get(a).ok_or("invalid projection")?;
                        if *row.get(a).ok_or("missing count")? > 0
                            && best.is_none_or(|(_, v)| q > v)
                        {
                            best = Some((a, q));
                        }
                    }
                    best.ok_or("empty mask")?.0
                };
                black_box(action);
            }
            Ok(ns(start))
        };
        block(false, 512)?;
        block(true, 512)?;
        let mut network = Vec::new();
        let mut lookup = Vec::new();
        for i in 0..16 {
            if i % 2 == 0 {
                network.push(block(false, 4096)?);
                lookup.push(block(true, 4096)?);
            } else {
                lookup.push(block(true, 4096)?);
                network.push(block(false, 4096)?);
            }
        }
        println!(
            "\nlatency,{}",
            json!({"task":task,"network":network,"lookup":lookup})
        );
    }
    Ok(())
}
