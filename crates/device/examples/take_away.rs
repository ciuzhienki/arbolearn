//! Compare a table with recurrent rules. Set ARBOLEARN_DEVICE_WEIGHTS to a trained JSON file or '-' for stdin. Without it, use uniform priors.
//! Optional arguments are batch size, visit budget, timed repetitions, and CPU workers.
//! Set ARBOLEARN_DEVICE_TIMINGS for machine-readable warm times on stderr.
//! Use `--explain` alone to read the same searches at several budgets.
#[path = "take_away/explain.rs"]
mod explain;
#[path = "take_away/model.rs"]
mod model;
use arbolearn_device::{
    Config, Dynamics, Edge, Prediction, Recurrent, Request, Root, State, Table,
};
use model::TakeAway;
use std::time::Instant;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn device_setting(name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(format!("ARBOLEARN_DEVICE_{name}"))
        .or_else(|| std::env::var_os(format!("MCTS_DEVICE_{name}")))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|s| s == "--explain") {
        if args.len() != 1 {
            return Err("expected --explain alone".into());
        }
        let (table, inputs) = model::models(&model::weights()?)?;
        return explain::run(&table, &inputs);
    }
    let batch = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(256);
    let budget = args.next().map(|s| s.parse()).transpose()?.unwrap_or(128);
    let repeat = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(7);
    let workers = args
        .next()
        .map(|s| s.parse::<usize>())
        .transpose()?
        .unwrap_or(1);
    if repeat.is_multiple_of(2) || batch == 0 || workers == 0 || args.next().is_some() {
        return Err(
            "expected a nonempty batch, budget, positive odd repeats and positive workers".into(),
        );
    }
    if cfg!(feature = "cuda") && workers != 1 {
        return Err("CPU worker selection requires a CPU binary".into());
    }
    if device_setting("TIMINGS").is_some() {
        let backend = if cfg!(feature = "cuda") {
            "cuda:0"
        } else {
            "cpu"
        };
        eprintln!("backend={backend} workers={workers}");
    }
    let weights = model::weights()?;
    let learned = !weights.is_empty();
    let (table, inputs) = model::models(&weights)?;
    let roots = (0..batch)
        .map(|i| Root::new(2 * (8 + i % 8)))
        .collect::<Vec<_>>();
    let model = Recurrent::<TakeAway>::new(&inputs, weights)?;
    let config = Config {
        budget,
        ..Default::default()
    };
    #[cfg(feature = "cuda")]
    let (left, right) = {
        let table = table.cuda(0);
        let model = model.cuda(0);
        let mut plan = table.prepare(&roots, config)?;
        let mut dynamics = model.prepare(&roots, config)?;
        eprintln!(
            "Tree storage in bytes, table {}, recurrent {}",
            plan.tree_bytes(),
            dynamics.tree_bytes()
        );
        let left = measure("table", batch, budget, repeat, || plan.run())?;
        let right = measure("recurrent", batch, budget, repeat, || dynamics.run())?;
        if device_setting("BATCHED").is_some() {
            let batched = model.batched();
            let mut separated = batched.prepare(&roots, config)?;
            eprintln!("Inference rounds {}", separated.rounds());
            let outputs = measure("batched", batch, budget, repeat, || {
                separated.run(|request| model.predict_batch(request))
            })?;
            if outputs != right {
                return Err("batching the same dynamics changed its results".into());
            }
        }
        if device_setting("JSON").is_some() {
            let table_fresh = measure("table with upload", batch, budget, repeat, || {
                table.search(&roots, config)
            })?;
            let model_fresh = measure("recurrent with upload", batch, budget, repeat, || {
                model.search(&roots, config)
            })?;
            if left != table_fresh || right != model_fresh {
                return Err("rebuilding a plan changed its results".into());
            }
        }
        (left, right)
    };
    #[cfg(not(feature = "cuda"))]
    let (left, right) = (
        measure("table", batch, budget, repeat, || {
            table.search_parallel(&roots, config, workers)
        })?,
        measure("recurrent", batch, budget, repeat, || {
            model.search_parallel(&roots, config, workers)
        })?,
    );
    for (i, (x, y)) in left.iter().zip(&right).enumerate() {
        let tolerance = if learned { 2e-6 } else { 0.0 };
        if x.action != y.action
            || x.visits != y.visits
            || !scores(x)
                .zip(scores(y))
                .all(|(a, b)| (a - b).abs() <= tolerance)
        {
            return Err(
                format!("table and recurrent results differ at row {i}: {x:?} vs {y:?}").into(),
            );
        }
    }
    let mut wins = 0;
    let mut solved = 0;
    for (i, result) in right.iter().take(8).enumerate() {
        let rem = (8 + i) % 3;
        if rem != 0 {
            wins += 1;
            solved += usize::from(result.action == Some(rem - 1));
        }
    }
    eprintln!("Winning moves found {solved}/{wins}");
    if device_setting("JSON").is_some() {
        for o in right {
            println!(
                "{}",
                serde_json::json!({"action":o.action,"visits":o.visits,"value":o.value,
            "improved":o.improved,"policy_value":o.policy_value,"qvalues":o.qvalues})
            );
        }
    }
    Ok(())
}

fn scores(o: &arbolearn_device::Outcome) -> impl Iterator<Item = &f64> {
    o.value
        .iter()
        .chain(&o.improved)
        .chain(&o.policy_value)
        .chain(o.qvalues.iter().flatten())
}

fn measure<E: std::error::Error + 'static>(
    name: &str,
    batch: usize,
    budget: u32,
    repeat: usize,
    mut run: impl FnMut() -> std::result::Result<Vec<arbolearn_device::Outcome>, E>,
) -> Result<Vec<arbolearn_device::Outcome>> {
    let first_call = Instant::now();
    let result = run()?;
    eprintln!(
        "{name} first call {:.3} ms",
        first_call.elapsed().as_secs_f64() * 1000.0
    );
    let mut times = Vec::new();
    for _ in 0..repeat {
        let start = Instant::now();
        let measured = run()?;
        times.push(start.elapsed());
        if measured != result {
            return Err(format!("{name} changed between runs").into());
        }
    }
    times.sort();
    let median = times.get(repeat / 2).ok_or("empty timing")?.as_secs_f64();
    let tail = times
        .iter()
        .rev()
        .nth(repeat / 20)
        .ok_or("empty timing")?
        .as_secs_f64();
    if device_setting("TIMINGS").is_some() {
        let timing = serde_json::json!({
            "name": name, "batch": batch, "budget": budget,
            "times_ns": times.iter().map(std::time::Duration::as_nanos).collect::<Vec<_>>(),
        });
        eprintln!("timing={timing}");
    }
    if result.len() != batch
        || result
            .iter()
            .any(|o| o.visits.iter().sum::<u32>() != budget)
    {
        return Err("incomplete search".into());
    }
    let first = result.first().ok_or("empty result")?;
    let take = first.action.ok_or("missing action")? + 1;
    let rate = batch as f64 * f64::from(budget) / median;
    eprintln!(
        "{name}, {batch} trees, {budget} visits each, take {take} from 8 with visits {:?}, median {:.3} ms, p95 {:.3} ms, {rate:.0} visits/s",
        first.visits,
        1000.0 * median,
        1000.0 * tail
    );
    Ok(result)
}
