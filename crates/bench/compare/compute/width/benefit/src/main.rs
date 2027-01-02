//! Score whole schedules against the same fitted roots and mean prior.

mod allocation;
#[path = "../../src/policy.rs"]
mod policy;
#[path = "../../src/search.rs"]
mod search;
#[path = "../../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::Prediction,
    rl::{Discrete, planning::Model},
    rng::Rng,
};
use policy::Method;
use std::{
    collections::BTreeMap,
    env, fs,
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

const POOL: usize = 8;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Coefficients = BTreeMap<(String, u32), Vec<f64>>;

fn models(text: &str) -> Result<Coefficients> {
    let mut models = BTreeMap::new();
    for line in text.lines().skip(1) {
        let mut row = line.split('\t');
        let task = row.next().ok_or("missing task")?;
        let budget = row.next().ok_or("missing budget")?.parse()?;
        let weights = row
            .map(str::parse)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        if models.insert((task.to_string(), budget), weights).is_some() {
            return Err("duplicate model".into());
        }
    }
    Ok(models)
}

fn plan(task: &str) -> Result<Vec<(u32, Method)>> {
    let grid = Method::grid(32);
    let mut plans = Vec::new();
    for line in include_str!("../anchors.tsv").lines().skip(1) {
        let fields = line.split('\t').collect::<Vec<_>>();
        let &[domain, raw, anchor, tuned, ..] = fields.as_slice() else {
            return Err("invalid anchor".into());
        };
        if domain != task {
            continue;
        }
        let budget: u32 = raw.parse()?;
        let method = |name| {
            grid.iter()
                .find(|m| m.to_string() == name)
                .copied()
                .ok_or("unknown method")
        };
        for level in [budget / 2, budget, 2 * budget] {
            plans.push((level, method(anchor)?));
        }
        for arm in [
            method(tuned)?,
            method("mean-track-16-0")?,
            Method::Adaptive,
            Method::Progressive,
            Method::Uncertain,
            Method::Stop,
        ] {
            plans.push((budget, arm));
        }
    }
    let mut unique = Vec::new();
    for item in plans {
        if !unique.contains(&item) {
            unique.push(item);
        }
    }
    if unique.is_empty() {
        return Err("missing anchor".into());
    }
    Ok(unique)
}

fn zero(input: &tasks::Input) -> Result<(usize, usize, usize)> {
    let observation = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
    let mut predictions = Vec::new();
    input
        .blended
        .as_ref()
        .initial(&[&observation], &mut predictions);
    let Some(Prediction::Decision {
        actions, priors, ..
    }) = predictions.pop()
    else {
        return Err("invalid root".into());
    };
    let best = priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let tied = actions
        .into_iter()
        .zip(priors)
        .filter_map(|(a, p)| (p == best).then_some(a))
        .collect::<Vec<_>>();
    let index = Rng::new(input.seed)
        .index(tied.len())
        .ok_or("empty prior")?;
    Ok((
        *tied.get(index).ok_or("invalid tie")?,
        *tied.first().ok_or("empty prior")?,
        tied.len(),
    ))
}

fn collect(
    out: &mut impl Write,
    task: &str,
    index: usize,
    seed: u64,
    models: &Coefficients,
) -> Result<()> {
    let mut pool = tasks::Pool::draw(task, seed)?;
    let domain = if task == "lake8" { "lake" } else { task };
    for input in &mut pool.inputs {
        input.model.clone_from(&input.blended);
    }
    writeln!(
        out,
        "P\t{task}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for (input, truth) in pool.inputs.iter().zip(&pool.labels) {
        write!(out, "R\t{}\t{}", input.state, input.seed)?;
        for row in [&input.q, &input.r, truth] {
            for (i, value) in row.iter().enumerate() {
                write!(out, "{}{value}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        writeln!(out)?;
    }
    if !models.is_empty() {
        let margin = match domain {
            "cliff" => 0.05,
            "lake" => 0.0002,
            "contracts" => 0.005,
            "stock" => 0.0005,
            _ => return Err("unknown domain".into()),
        };
        for budget in [32, 128] {
            let fits = models
                .get(&(domain.to_owned(), budget))
                .ok_or("missing coefficients")?;
            allocation::report(out, &pool.inputs, budget, fits, margin)?;
        }
    }
    let mut arms = plan(domain)?;
    Rng::new(!seed).shuffle(&mut arms);
    for input in &pool.inputs {
        let start = Instant::now();
        let (action, first, tied) = zero(input)?;
        let ns = start.elapsed().as_nanos();
        writeln!(out, "Z\t{ns}\t{action}\t{first}\t{tied}")?;
    }
    for (budget, method) in arms {
        for input in &pool.inputs {
            search::measure(out, std::slice::from_ref(input), method, budget)?;
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let fits = if let Some(path) = env::args_os().nth(1) {
        models(&fs::read_to_string(path)?)?
    } else {
        BTreeMap::new()
    };
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split('\t').collect::<Vec<_>>();
        let &[task, index, seed] = fields.as_slice() else {
            return Err("invalid job".into());
        };
        collect(&mut out, task, index.parse()?, seed.parse()?, &fits)?;
        out.flush()?;
    }
    Ok(())
}
