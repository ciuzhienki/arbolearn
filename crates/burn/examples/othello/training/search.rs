//! Fit once, search the held-out positions, and optionally fit students without building a JSON training record.

use super::*;
use std::{borrow::Cow, num::NonZeroU32};

const USAGE: &str = "--fit-search cpu|gpu PATH HOLDOUT WIDTH BLOCKS EPOCHS roots|children|tree|rounds|stratified|siblings [--d4 | --d4-cycle | --d4-balanced | --d4-alternate] [--value-roots PATH] [--init-seed N] [--shuffle-seed N] [--distill] [--views N | --root-views N] [--batches LIST] [--budgets LIST | --row-budgets LIST] [--deep-budget N] [--depths LIST] [--repeat N]";

fn fit_once(
    config: ResidualConfig,
    schedule: &Schedule,
    training: &[Case],
    init_seed: u64,
) -> Result<Agent> {
    let device = default_device();
    let initial = ResidualNet::new(config, &device, init_seed)?;
    let template = PolicyValue::for_mover(initial.clone(), Planes, &device, RATE)?;
    let mut train = schedule.trainer(&template, Cow::Borrowed(training))?;
    let teacher = train(initial)?;
    sync(&device)?;
    Ok(teacher)
}

pub(in super::super) fn train_search(args: &[String]) -> Result<()> {
    let [
        device,
        file,
        holdout,
        width,
        blocks,
        epochs,
        source,
        options @ ..,
    ] = args
    else {
        return Err(USAGE.into());
    };
    let platform = if cfg!(feature = "cpu") { "cpu" } else { "gpu" };
    if device != platform {
        return Err(format!("requested {device}, this build searches on {platform}").into());
    }
    let holdout = holdout.parse::<usize>()?;
    let config = config(width.parse()?, blocks.parse()?);
    config.parameters()?;
    let epochs = epochs.parse()?;
    let (controls, options) = options::prefix(options, false)?;
    let (distill, options) = match options {
        [flag, rest @ ..] if flag == "--distill" => (true, rest),
        other => (false, other),
    };
    let (views, options) = Views::parse(options)?;
    let grid = decisions::Grid::parse(options, holdout, views)?;
    views.report();
    let mut cases = corpus(serde_json::from_reader(input(file)?)?)?;
    let n = cases.len().checked_sub(holdout).ok_or("invalid holdout")?;
    let test = cases.split_off(n);
    let schedule = controls.schedule(&cases, &test, epochs, source)?;
    let source = schedule.source();
    let augment = match controls.augment {
        None => "false",
        Some("d4") => "true",
        Some(name) => name,
    };
    let start = Instant::now();
    let teacher = fit_once(config, &schedule, &cases, controls.init_seed)?;
    println!(
        "device={platform} width={width} blocks={blocks} epochs={epochs} train={n} holdout={holdout} value_source={source} d4={augment} steps={} fit_ms={:.4}",
        schedule.policy.len(),
        start.elapsed().as_secs_f64() * 1000.,
    );
    if distill {
        if views.count() > 1 {
            println!("student_views=1 sweep_views={}", views.count());
        }
        for &depth in &grid.depths {
            for &budget in &grid.budgets {
                schedule.students(&teacher, &cases, &test, budget, NonZeroU32::new(depth))?;
            }
        }
    }
    // The search only needs the test set. In particular, release the child labels and all mini-batch indices.
    drop(schedule);
    drop(cases);
    grid.run(&teacher, &test)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_workloads_fail_before_loading_data_or_training() {
        let device = if cfg!(feature = "cpu") { "cpu" } else { "gpu" };
        assert!(train_search(&[]).is_err());
        for flag in [
            "--deep-budget 0",
            "--repeat 0",
            "--depths -1",
            "--batches 3",
            "--budgets 0",
            "--distill --unknown 6",
        ] {
            let args = format!("{device} missing-file 4 4 0 1 children {flag}");
            let args = args
                .split_whitespace()
                .map(String::from)
                .collect::<Vec<_>>();
            let error = train_search(&args).unwrap_err();
            assert!(error.downcast_ref::<std::io::Error>().is_none());
        }
    }

    #[test]
    fn a_single_fit_matches_the_recorded_training_path() -> Result<()> {
        let cases = dataset(34, 2718)?;
        let config = config(4, 0);
        let device = default_device();
        let weights = ResidualNet::new(config, &device, SEED)?.export()?;
        for source in ["roots", "children"] {
            let schedule = Schedule::new(&cases, 2, 1, source)?;
            let (train, _) = cases.split_at(32);
            let fit = fit::Fit {
                config,
                weights: &weights,
                schedule: &schedule,
                cases: &cases,
            };
            let packed = cfg!(any(feature = "cpu-fast", feature = "cuda-fast"));
            let reference = fit.measure(&device, 1, packed, None)?;
            let agent = fit_once(config, &schedule, train, SEED)?;
            let result = agent.model().export()?;
            if let Some(message) = fit::mismatch("final", &reference.weights, &result) {
                return Err(message.into());
            }
        }
        Ok(())
    }
}
