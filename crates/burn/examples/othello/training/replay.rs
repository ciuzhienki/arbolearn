//! Evaluate a training record in Rust. Optionally compare a second fit in the same parameter layout, on the same roots and under the same planner.

use super::*;
use serde::de::IgnoredAny;

// The reader selects which arrays to decode. Inference and distillation skip the dense feature rows and unrelated parameter sets as the parser passes them. Only the schedule and small metadata remain in the map.
#[derive(serde::Deserialize)]
struct Archive<Rows = IgnoredAny, Parameters = IgnoredAny> {
    width: usize,
    blocks: usize,
    holdout: usize,
    positions: Vec<History>,
    value_positions: Option<Vec<History>>,
    #[serde(rename = "final")]
    trained: Vec<f32>,
    features: Option<Rows>,
    value_features: Option<Rows>,
    weights: Option<Parameters>,
    first: Option<Parameters>,
    losses: Option<Parameters>,
    #[serde(flatten)]
    metadata: Value,
}

#[cfg(all(feature = "cuda-fast", feature = "resident"))]
#[path = "resident.rs"]
mod resident;
#[cfg(all(feature = "cuda-fast", feature = "resident"))]
pub(in super::super) use resident::resident_search;
#[path = "refit.rs"]
mod refit;
#[cfg(feature = "profile-rolling")]
pub(in super::super) use refit::student_training;
pub(in super::super) use refit::{audit_gradient, refit};
#[path = "quality.rs"]
mod quality;
pub(in super::super) use quality::compare as paired_quality;
#[path = "students.rs"]
mod students;
pub(in super::super) use students::distill;

struct Record {
    config: ResidualConfig,
    weights: Vec<f32>,
    training: Vec<Case>,
    auxiliary: Option<ValueRoots>,
    test: Vec<Case>,
}

impl Record {
    fn load(file: &str) -> Result<Self> {
        let mut row: Archive = serde_json::from_reader(input(file)?)?;
        Self::take(&mut row)
    }

    fn take<F, P>(row: &mut Archive<F, P>) -> Result<Self> {
        let mut cases = corpus(std::mem::take(&mut row.positions))?;
        let split = cases
            .len()
            .checked_sub(row.holdout)
            .ok_or("invalid holdout")?;
        if row.holdout == 0 || split < BATCH {
            return Err("need test cases and at least one training batch".into());
        }
        let test = cases.split_off(split);
        diagnosis::check_split(&cases, &test)?;
        let source = row.metadata.get("source").and_then(Value::as_str);
        if source != Some("tree") && (source == Some("separate")) != row.value_positions.is_some() {
            return Err("inconsistent separate value positions".into());
        }
        let auxiliary = row
            .value_positions
            .take()
            .map(|rows| ValueRoots::new(rows, &cases, &test))
            .transpose()?;
        Ok(Self {
            auxiliary,
            config: config(row.width, row.blocks),
            weights: std::mem::take(&mut row.trained),
            training: cases,
            test,
        })
    }

    fn independent(&self, cases: &[Case]) -> Result<()> {
        if cases.is_empty() {
            return Err("expected independent test positions".into());
        }
        diagnosis::distinct(cases)?;
        if let Some(aux) = &self.auxiliary {
            aux.check_split(cases)?;
        }
        diagnosis::check_split(&self.training, cases)?;
        diagnosis::check_split(&self.test, cases)?;
        Ok(())
    }

    fn learner(&self, weights: &[f32]) -> Result<Agent> {
        let device = default_device();
        let model = ResidualNet::from_weights(self.config, weights, &device)?;
        Ok(PolicyValue::for_mover(model, Planes, &device, RATE)?)
    }

    fn predict(&self, weights: &[f32]) -> Result<Vec<(u32, Vec<Move>)>> {
        let learner = self.learner(weights)?;
        let model = decisions::frozen(&learner)?;
        decisions::replay(&model, &self.test, &[8, 32, 128])
    }
}

fn schedule(row: &Value, record: &Record) -> Result<Schedule> {
    let field = |name| row.get(name).ok_or_else(|| format!("missing {name}"));
    if field("rate")?.as_f64() != Some(RATE) || field("epsilon")?.as_f64() != Some(1e-5) {
        return Err("expected the recorded Adam convention".into());
    }
    let source = field("source")?.as_str().ok_or("missing value source")?;
    let source = match (source, row.get("value_order")) {
        ("children", Some(Value::String(order)))
            if matches!(order.as_str(), "rounds" | "stratified" | "siblings") =>
        {
            order.as_str()
        }
        ("children" | "roots", None) if record.auxiliary.is_none() => source,
        ("tree", None) => "tree",
        ("separate", None) if record.auxiliary.is_some() => "roots",
        _ => return Err("invalid recorded value order".into()),
    };
    let steps = field("policy_batches")?
        .as_array()
        .ok_or("missing batches")?
        .len();
    // Dividing by the full training set recovers the epoch count because a dropped remainder is always shorter than that set.
    let epochs = steps
        .checked_mul(BATCH)
        .ok_or("too many steps")?
        .div_ceil(record.training.len());
    let shuffle_seed = row
        .get("shuffle_seed")
        .map(|value| value.as_u64().ok_or("invalid training shuffle seed"))
        .transpose()?;
    let mut result =
        Schedule::shuffled(&record.training, &record.test, epochs, source, shuffle_seed)?;
    result.set_views(match row.get("augmentation") {
        None => None,
        Some(Value::String(name)) => Some(name),
        _ => return Err("unknown training augmentation".into()),
    })?;
    if let Some(extra) = &record.auxiliary {
        result.use_value_roots(extra.clone())?;
    }
    let matches = |key, expected: &[[usize; BATCH]]| -> Result<bool> {
        let actual = field(key)?.as_array().ok_or("expected batch rows")?;
        Ok(actual.len() == expected.len()
            && actual.iter().zip(expected).all(|(row, indices)| {
                row.as_array().is_some_and(|values| {
                    values
                        .iter()
                        .map(Value::as_u64)
                        .eq(indices.iter().map(|&i| Some(i as u64)))
                })
            }))
    };
    if !matches("policy_batches", &result.policy)? || !matches("value_batches", &result.value)? {
        return Err("training schedule does not match the recorded seed and split".into());
    }
    Ok(result)
}

fn report(test: &[Case], name: &str, budget: u32, actions: &[Move], base: &[Move]) -> Result<()> {
    let regrets = decisions::regrets(test, actions)?;
    let reference = decisions::regrets(test, base)?;
    let count = regrets.len();
    let agree = actions.iter().zip(base).filter(|(a, b)| a == b).count();
    let optimal = regrets.iter().filter(|&&gap| gap == 0).count();
    let mean = regrets.iter().map(|&gap| f64::from(gap)).sum::<f64>() / count as f64;
    let better = regrets
        .iter()
        .zip(&reference)
        .filter(|(a, b)| a < b)
        .count();
    let worse = regrets
        .iter()
        .zip(&reference)
        .filter(|(a, b)| a > b)
        .count();
    println!(
        "fit={name} budget={budget} optimal={optimal}/{count} regret={mean:.6} agreement={agree} better={better} worse={worse}"
    );
    Ok(())
}

pub(in super::super) fn trace(args: &[String]) -> Result<()> {
    let [file, batch, budget, packet, rows] = args else {
        return Err("usage: --trace-training RECORD BATCH BUDGET PACKET ROWS".into());
    };
    let record = Record::load(file)?;
    let trace = decisions::trace(
        &record.learner(&record.weights)?,
        &record.test,
        batch.parse()?,
        budget.parse()?,
        packet.parse()?,
        rows.parse()?,
    )?;
    write_json(&trace)
}

pub(in super::super) fn audit(file: &str) -> Result<()> {
    let record = Record::load(file)?;
    decisions::audit_training(&record.learner(&record.weights)?, &record.test)
}

#[derive(Debug, Default, PartialEq)]
struct Files<'a> {
    calibration: Option<&'a str>,
    test: Option<&'a str>,
}

fn splits(mut args: &[String]) -> Result<(Files<'_>, &[String])> {
    let mut files = Files::default();
    while let [flag, rest @ ..] = args {
        let slot = match flag.as_str() {
            "--calibrate" => &mut files.calibration,
            "--positions" => &mut files.test,
            _ => break,
        };
        let [path, tail @ ..] = rest else {
            return Err(format!("missing path after {flag}").into());
        };
        if path.starts_with("--") || slot.replace(path).is_some() {
            return Err(format!("expected one path for {flag}").into());
        }
        args = tail;
    }
    Ok((files, args))
}

// Keep the original positional weight file. The explicit plural flag
// allows a sweep to reuse split checks and a single device context.
fn checkpoints(options: &[String]) -> Result<(&[String], &[String])> {
    let Some((first, tail)) = options.split_first() else {
        return Ok((&[], options));
    };
    if first == "--checkpoints" {
        let count = tail.iter().take_while(|s| !s.starts_with("--")).count();
        if count == 0 {
            return Err("--checkpoints needs at least one weights file".into());
        }
        Ok(tail.split_at(count))
    } else {
        Ok(options.split_at(usize::from(!first.starts_with("--"))))
    }
}

pub(in super::super) fn sweep(args: &[String]) -> Result<()> {
    let [file, options @ ..] = args else {
        return Err("usage: --sweep-training RECORD [WEIGHTS | --checkpoints WEIGHTS ...] [--calibrate PATH] [--positions PATH] [--views N | --root-views N] [--root-power BETA | --fit-heads | --fit-context | --guard-draws [RMSE_RATIO] | --fit-board [RMSE_RATIO] | --fit-moves [RMSE_RATIO] | --fit-win-loss [RMSE_RATIO | --draw-rms LIMIT] | --fit-replies [RMSE_RATIO | --draw-rms LIMIT]] [--interior-prior SCALE] [--sharing LIST | --split-loss | --value-errors | --readouts [--value-errors] | --attribute [--value-errors] | --cross-heads | [--cross-fit K] --fit-readout [--value-errors]] [--budgets LIST | --row-budgets LIST] [--depths LIST] [--batches LIST] [--repeat N]".into());
    };
    let (models, options) = checkpoints(options)?;
    let mut record = Record::load(file)?;
    let (files, options) = splits(options)?;
    let (views, options) = Views::parse(options)?;
    let (views, heads, options) = match options {
        [flag, beta, rest @ ..] if flag == "--root-power" => (views.power(beta)?, None, rest),
        _ => {
            let (heads, rest) = calibration::Settings::parse(options)?;
            (views, heads, rest)
        }
    };
    let (folds, options) = calibration::CrossFit::parse(options, heads)?;
    let errors_only = matches!(options,[s] if s=="--value-errors");
    let split_loss = matches!(options, [s] if s == "--split-loss");
    if split_loss && files.calibration.is_some() {
        return Err("--split-loss evaluates checkpoints before calibration".into());
    }
    // Only value measurements admit panels drawn before filtering based on
    // the solution. Keep the search benchmark restricted to real choices.
    let read = |path: &str, all: bool| -> Result<Vec<Case>> {
        let rows = serde_json::from_reader(input(path)?)?;
        let cases = if all {
            value_panel(rows)?
        } else {
            corpus(rows)?
        };
        record.independent(&cases)?;
        Ok(cases)
    };
    let calibration = files
        .calibration
        .map(|path| read(path, heads.is_some()))
        .transpose()?;
    let adjust = if let Some(fit) = heads {
        let rows = calibration
            .as_deref()
            .ok_or("fitting heads needs separate --calibrate positions")?;
        Some((rows, fit))
    } else {
        None
    };
    if let Some(path) = files.test {
        let test = read(path, errors_only)?;
        if let Some(cases) = &calibration {
            diagnosis::check_split(cases, &test)?;
        }
        record.test = test;
    }
    views.report();
    if let [flag, rest @ ..] = options
        && flag == "--cross-heads"
    {
        let [a, b] = models else {
            return Err("--cross-heads requires --checkpoints FIRST SECOND".into());
        };
        if calibration.is_some() && adjust.is_none() {
            return Err("--cross-heads needs a head fit for --calibrate".into());
        }
        let load =
            |path: &str| record.learner(&serde_json::from_reader::<_, Vec<f32>>(input(path)?)?);
        return decisions::cross_heads([load(a)?, load(b)?], &record.test, views, adjust, rest);
    }
    let evaluate = |weights: &[f32]| {
        let agent = record.learner(weights)?;
        if split_loss {
            return errors::compare_roots(
                &decisions::frozen(&agent)?,
                views,
                &record.training,
                &record.test,
            );
        }
        let heads;
        let (views, cross) = if let Some((rows, fit)) = adjust {
            let net = decisions::frozen(&agent)?;
            let cross = folds
                .map(|k| calibration::CrossFit::fit(&net, rows, views, fit, k))
                .transpose()?;
            // All independent evaluation trees use the full calibration set.
            heads = calibration::Heads::fit(&net, rows, views, fit)?;
            (views.calibrated(&heads), cross)
        } else {
            (views, None)
        };
        // With calibrated heads, pass labels to search only on an explicit
        // request to fit a ranking. Ordinary readouts stay a fixed control.
        let labels = if adjust.is_none() || options.first().is_some_and(|s| s == "--fit-readout") {
            calibration.as_deref().map(|rows| calibration::Labels {
                rows,
                folds: cross.as_ref(),
            })
        } else {
            None
        };
        if errors_only {
            if labels.is_some() {
                return Err("value error report uses only the evaluation positions".into());
            }
            return errors::report(&decisions::frozen(&agent)?, &record.test, views);
        }
        decisions::sweep(&agent, &record.test, options, labels, views)
    };
    if models.is_empty() {
        return evaluate(&record.weights);
    }
    for (i, model) in models.iter().enumerate() {
        let weights: Vec<f32> = serde_json::from_reader(input(model)?)?;
        if models.len() > 1 {
            println!("checkpoint={}/{}", i + 1, models.len());
        }
        evaluate(&weights)?;
    }
    Ok(())
}

pub(in super::super) fn run(args: &[String]) -> Result<()> {
    let (file, other) = match args {
        [record] => (record, None),
        [record, weights] => (record, Some(weights)),
        _ => return Err("usage: --replay-training RECORD [WEIGHTS]".into()),
    };
    let record = Record::load(file)?;
    let fitted = record.predict(&record.weights)?;
    for (budget, actions) in &fitted {
        report(&record.test, "record", *budget, actions, actions)?;
    }
    if let Some(file) = other {
        let weights: Vec<f32> = serde_json::from_reader(input(file)?)?;
        let imported = record.predict(&weights)?;
        if !fitted.iter().map(|p| p.0).eq(imported.iter().map(|p| p.0)) {
            return Err("budgets differ".into());
        }
        for ((budget, actions), (_, base)) in imported.iter().zip(&fitted) {
            report(&record.test, "import", *budget, actions, base)?;
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "replay_tests.rs"]
mod tests;
