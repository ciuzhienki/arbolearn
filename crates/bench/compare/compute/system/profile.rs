//! Time the complete group, including conversion and freeing every prepared plan.

use super::{
    Actor, Case, Index, Job, Problem, Result, TASKS,
    checkpoint::{Outcome, verify},
    collect, initial, ns, schedule,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{fs, io::Write, time::Instant};

fn timed(data: &Problem, jobs: &[Job<'_>], kind: &str) -> Result<(Value, Vec<Outcome>)> {
    let mut fits = Vec::with_capacity(jobs.len());
    let mut saved = 0;
    let mut refreshes = Vec::new();
    let start = Instant::now();
    let (prepared, dimensions) = {
        let replay = schedule(data)?;
        let plan = replay.decisions()?;
        let index = (kind == "cache").then(|| Index::new(&plan)).flatten();
        let prepared = ns(start);
        let dimensions = index
            .as_ref()
            .map_or((0, 0), |table| table.size(jobs[0].shape()));
        for job in jobs {
            let mut actor = Actor::new(job, &plan)?;
            let trace = actor.advance_to(job, index.as_ref(), data.spec.steps)?;
            refreshes.push(actor.refreshes);
            let before = Instant::now();
            let state = actor.save(job)?;
            saved += ns(before);
            fits.push(Outcome {
                trace,
                state,
                models: actor.export()?,
            });
        }
        (prepared, dimensions)
    };
    let elapsed = ns(start);
    Ok((
        json!({"path":kind,"models":fits.len(),"preparation":prepared,"elapsed":elapsed,
        "catalog":dimensions.0,"payload":dimensions.1,"fallback":kind=="cache" && dimensions.0==0,"save":saved,"refreshes":refreshes}),
        fits,
    ))
}

fn profile(case: Case, trial: usize, warm: bool) -> Result<Value> {
    let now = Instant::now();
    let data = case.data()?;
    let make_data = ns(now);
    let now = Instant::now();
    let huber = initial(&data, 0)?;
    let first = ns(now);
    let now = Instant::now();
    let ranking = initial(&data, 1)?;
    let second = ns(now);
    let now = Instant::now();
    let jobs = [Job::new(&data, &huber, 0)?, Job::new(&data, &ranking, 1)?];
    let identity = ns(now);
    let mut rows = Vec::new();
    let mut expected = Vec::new();
    let mut paths = ["cursor", "cache", "repeat"];
    if trial % 2 == 1 {
        paths.swap(0, 1);
    }
    for count in 1..=2 {
        for path in paths {
            let (row, fits) = timed(&data, &jobs[..count], path)?;
            if !fits.starts_with(&expected) {
                let earlier = expected
                    .iter()
                    .zip(&jobs)
                    .map(|(fit, job)| fit.record(job))
                    .collect::<Result<Vec<_>>>()?;
                let actual = fits
                    .iter()
                    .zip(&jobs)
                    .map(|(fit, job)| fit.record(job))
                    .collect::<Result<Vec<_>>>()?;
                fs::write(
                    "mismatch.json",
                    serde_json::to_vec(
                        &json!({"case":case,"trial":trial,"earlier":earlier,"actual":actual,"timings":rows,"last":row}),
                    )?,
                )?;
                return Err("fit changed".into());
            }
            expected = fits;
            rows.push(row);
        }
    }
    let check = Instant::now();
    let replay = schedule(&data)?;
    let plan = replay.decisions()?;
    let index = Index::new(&plan).ok_or("unexpected cache fallback")?;
    let mut successors = 0;
    let mut legal = 0;
    for batch in &replay.batches {
        if let Some(links) = &batch.successors {
            successors += links.roots.next.len() / replay.inputs;
            legal += links.roots.slots.len();
        }
    }
    let mut states = Vec::new();
    let mut recovery = Vec::new();
    for (job, outcome) in jobs.iter().zip(&expected) {
        states.push(outcome.record(job)?);
        recovery.push(verify(job, &plan, &index, outcome, !warm && trial == 0)?);
    }
    let verify = ns(check);
    Ok(
        json!({"kind":"fit","case":case,"trial":trial,"successors":successors,"legal":legal,"data_ns":make_data,
        "weights_ns":[first, second],"identity_ns":identity,"verify_ns":verify,
        "timings":rows,"fits":states,"recovery":recovery}),
    )
}

#[derive(Deserialize)]
struct Panel {
    warmup: u64,
    seeds: Vec<u64>,
}

#[test]
#[ignore = "run a whole CPU panel in a new working directory"]
fn panel() -> Result<()> {
    let panel: Panel = serde_json::from_slice(&fs::read("panel.json")?)?;
    let mut file = fs::File::create_new("rows.jsonl")?;
    for (i, seed) in std::iter::once(panel.warmup).chain(panel.seeds).enumerate() {
        let warm = i == 0;
        let trial = i.saturating_sub(1);
        let mut record = |value: Value| -> Result<()> {
            if !warm {
                serde_json::to_writer(&mut file, &value)?;
                writeln!(file)?;
            }
            Ok(())
        };
        for task in TASKS {
            for steps in [384, 768] {
                record(profile(Case { task, steps, seed }, trial, warm)?)?;
            }
        }
        for search in [false, true] {
            record(collect::profile(seed, trial, search)?)?;
        }
    }
    file.sync_all()?;
    Ok(())
}
