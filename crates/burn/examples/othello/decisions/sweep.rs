//! Change the number of evaluated roots, the visit budget, and the model horizon independently. Keep the weights and noise fixed across trials.

use super::*;
#[path = "sweep/sharing.rs"]
mod sharing;
use std::num::NonZeroU32;

pub(in super::super) struct Grid<'a> {
    batches: Vec<usize>,
    pub(in super::super) budgets: Vec<u32>,
    pub(in super::super) depths: Vec<u32>,
    deep: Option<NonZeroU32>,
    repeat: usize,
    views: Views<'a>,
}

impl<'a> Grid<'a> {
    pub(in super::super) fn parse(args: &[String], count: usize, views: Views<'a>) -> Result<Self> {
        let mut settings = Self {
            batches: vec![count],
            budgets: vec![8, 32, 128],
            depths: vec![1, 2, 4, 0],
            repeat: 3,
            views,
            deep: None,
        };
        let mut seen = HashSet::new();
        let (pairs, remainder) = args.as_chunks::<2>();
        for [option, value] in pairs {
            if !seen.insert(option.as_str()) {
                return Err(format!("repeated {option}").into());
            }
            match option.as_str() {
                "--batches" => {
                    settings.batches = value
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?
                }
                "--budgets" | "--row-budgets" => {
                    if seen.contains("--budgets") && seen.contains("--row-budgets") {
                        return Err("specify visits or network rows once".into());
                    }
                    settings.budgets = value
                        .split(',')
                        .map(|n| {
                            let amount = n.parse()?;
                            if option == "--row-budgets" {
                                views.visits(amount)
                            } else {
                                Ok(amount)
                            }
                        })
                        .collect::<Result<_>>()?
                }
                "--depths" => {
                    settings.depths = value
                        .split(',')
                        .map(str::parse)
                        .collect::<std::result::Result<_, _>>()?
                }
                "--deep-budget" => settings.deep = Some(value.parse()?),
                "--repeat" => settings.repeat = value.parse()?,
                _ => return Err(format!("unexpected option {option}").into()),
            }
        }
        if !remainder.is_empty()
            || count == 0
            || settings.repeat == 0
            || settings.budgets.contains(&0)
            || settings
                .batches
                .iter()
                .any(|&n| n == 0 || !count.is_multiple_of(n))
        {
            return Err(
                "use positive budgets, positive repeats and batch sizes dividing the holdout"
                    .into(),
            );
        }
        Ok(settings)
    }
}

struct Run {
    batch: usize,
    budget: u32,
    depth: u32,
    elapsed: Vec<f64>,
    actions: Vec<Move>,
    rows: usize,
    calls: usize,
}

impl Run {
    fn measure<M>(
        &mut self,
        network: &Prediction<M, Planes>,
        positions: &[Position<Board>],
        views: Views,
    ) -> Result<()> {
        let mut actions = Vec::with_capacity(positions.len());
        let mut rows = 0;
        let mut calls = 0;
        let measured = !self.actions.is_empty();
        for chunk in positions.chunks(self.batch) {
            let start = Instant::now();
            let (moves, model) = distill::recommend(
                Model::new(network).with_views(views),
                chunk,
                self.budget,
                NonZeroU32::new(self.depth),
            )?;
            let ms = start.elapsed().as_secs_f64() * 1000.;
            if measured {
                self.elapsed.push(ms);
            }
            actions.extend(moves);
            rows += model.rows;
            calls += model.calls;
        }
        if measured && (actions != self.actions || rows != self.rows || calls != self.calls) {
            return Err("identical search changed moves or inference workload".into());
        }
        self.rows = rows;
        self.calls = calls;
        self.actions = actions;
        Ok(())
    }

    fn report(&mut self, test: &[Case], previous: &[Move]) -> Result<()> {
        let old = distill::regrets(test, previous)?;
        let actual = distill::regrets(test, &self.actions)?;
        let n = actual.len();
        let hits = actual.iter().filter(|&&v| v == 0).count();
        let improved = actual.iter().zip(&old).filter(|(a, b)| a < b).count();
        let worse = actual.iter().zip(&old).filter(|(a, b)| a > b).count();
        let different = self
            .actions
            .iter()
            .zip(previous)
            .filter(|(a, b)| a != b)
            .count();
        let avg = actual.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        self.elapsed.sort_by(f64::total_cmp);
        let samples = self.elapsed.len();
        let per_second =
            self.batch as f64 * samples as f64 * 1000. / self.elapsed.iter().sum::<f64>();
        let p50 = median(&self.elapsed)?;
        let p95 = self
            .elapsed
            .get(samples - samples / 20 - 1)
            .ok_or("missing trials")?;
        println!(
            "batch={} depth={} budget={} samples={samples} optimal={hits}/{n} regret={avg:.6} changed={different} better={improved} worse={worse} rows={} calls={} decisions_per_s={per_second:.2} p50_ms={p50:.4} p95_ms={p95:.4}",
            self.batch, self.depth, self.budget, self.rows, self.calls
        );
        Ok(())
    }
}

fn median(sorted: &[f64]) -> Result<f64> {
    let n = sorted.len();
    let high = *sorted.get(n / 2).ok_or("missing trials")?;
    let low = *sorted.get((n - 1) / 2).ok_or("missing trials")?;
    Ok(low.midpoint(high))
}

pub(in super::super) fn sweep(
    agent: &Agent,
    test: &[Case],
    args: &[String],
    calibration: Option<calibration::Labels<'_>>,
    views: Views,
) -> Result<()> {
    if let [flag, options @ ..] = args
        && matches!(
            flag.as_str(),
            "--readouts" | "--fit-readout" | "--attribute"
        )
    {
        let (errors, options) = match options {
            [name, rest @ ..] if name == "--value-errors" => (true, rest),
            _ => (false, options),
        };
        if !options.is_empty()
            && !matches!(options, [name,_] if name=="--budgets" || name=="--row-budgets")
        {
            return Err(
                "use --readouts, --attribute or --fit-readout with [--value-errors] [--budgets LIST | --row-budgets LIST] for one tree per position and budget".into(),
            );
        }
        let grid = Grid::parse(options, test.len(), views)?;
        if (calibration.is_some() || flag == "--attribute")
            && !grid
                .budgets
                .windows(2)
                .all(|pair| matches!(pair,[a,b] if a<b))
        {
            return Err("use increasing budgets for calibration or attribution".into());
        }
        if flag == "--attribute" {
            if calibration.is_some() {
                return Err("use calibration positions only for fitting the model heads".into());
            }
            return explain::attribute(agent, test, &grid.budgets, views, errors);
        }
        if flag == "--fit-readout" {
            let rows = calibration.ok_or("--fit-readout needs separate --calibrate positions")?;
            return explain::rank(agent, test, &grid.budgets, rows, views, errors);
        }
        return explain::compare(
            agent,
            test,
            &grid.budgets,
            calibration.map(|labels| labels.rows),
            views,
            errors,
        );
    }
    if calibration.is_some() {
        return Err("use --readouts or --fit-readout for calibration".into());
    }
    if let [flag, limits, options @ ..] = args
        && flag == "--sharing"
    {
        return sharing::compare(agent, test, views, limits, options);
    }
    Grid::parse(args, test.len(), views)?.run(agent, test)
}

impl Grid<'_> {
    pub(in super::super) fn run(&self, agent: &Agent, test: &[Case]) -> Result<()> {
        let network = distill::frozen(agent)?;
        let roots = positions(Mode::Pgx, test);
        let baseline = direct_views(&network, test, self.views)?;
        let loss = distill::regrets(test, &baseline)?;
        let hits = loss.iter().filter(|&&v| v == 0).count();
        println!(
            "direct optimal={hits}/{} regret={:.6}",
            loss.len(),
            loss.iter().map(|&v| f64::from(v)).sum::<f64>() / loss.len() as f64
        );
        for &batch in &self.batches {
            for &depth in &self.depths {
                let mut runs = Vec::new();
                let samples = (test.len() / batch)
                    .checked_mul(self.repeat)
                    .ok_or("too many samples")?;
                let extra = self
                    .deep
                    .filter(|_| self.batches.iter().max() == Some(&batch))
                    .map(NonZeroU32::get);
                for budget in self.budgets.iter().copied().chain(extra) {
                    let mut elapsed = Vec::new();
                    elapsed.try_reserve_exact(samples)?;
                    let mut run = Run {
                        batch,
                        budget,
                        depth,
                        elapsed,
                        actions: Vec::new(),
                        rows: 0,
                        calls: 0,
                    };
                    run.measure(&network, &roots, self.views)?;
                    runs.push(run);
                }
                // Rotate the budget at the start of each pass. Restore the requested order before computing changes.
                for i in 0..self.repeat {
                    let offset = i % runs.len();
                    runs.rotate_left(offset);
                    for run in &mut runs {
                        run.measure(&network, &roots, self.views)?;
                    }
                    runs.rotate_right(offset);
                }
                let mut previous = baseline.as_slice();
                for run in &mut runs {
                    run.report(test, previous)?;
                    previous = &run.actions;
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[test]
fn a_short_horizon_reuses_leaf_values_and_a_deep_horizon_preserves_plain_moves() -> Result<()> {
    for options in [
        "--batches 0",
        "--batches 5",
        "--depths -1",
        "--depths",
        "--budgets 0",
        "--row-budgets 1",
        "--budgets 1 --row-budgets 3",
        "--row-budgets 3 --budgets 1",
        "--repeat 0",
        "--repeat 1 --repeat 2",
        "--bad 1",
    ] {
        let args = options
            .split_whitespace()
            .map(String::from)
            .collect::<Vec<_>>();
        assert!(Grid::parse(&args, 8, Views::default()).is_err());
    }
    let test = dataset(8, 2718)?;
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 2026)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let network = distill::frozen(&agent)?;
    let roots = positions(Mode::Pgx, &test);
    for (name, count, visits, rows) in [
        ("--views", "1", [31, 127], 40),
        ("--root-views", "8", [24, 120], 96),
        ("--views", "4", [7, 31], 160),
    ] {
        let (views, _) = Views::parse(&[name.into(), count.into()])?;
        let caps = ["--row-budgets", "33,129"].map(str::to_string);
        let mut expected = visits;
        if name == "--root-views" || count == "1" {
            expected.iter_mut().for_each(|n| *n += 1);
        }
        assert_eq!(Grid::parse(&caps, 8, views)?.budgets, expected);
        let caps = ["--row-budgets", "32,128"].map(str::to_string);
        assert_eq!(Grid::parse(&caps, 8, views)?.budgets, visits);
        for depth in [None, NonZeroU32::new(4)] {
            let (_, work) =
                distill::recommend(Model::new(&network).with_views(views), &roots, 4, depth)?;
            assert_eq!(work.rows, rows);
            assert_eq!(work.calls, 5);
        }
    }
    let (plain, _) = distill::recommend(Model::new(&network), &roots, 32, None)?;
    let (deep, _) = distill::recommend(Model::new(&network), &roots, 32, NonZeroU32::new(32))?;
    assert_eq!(plain, deep);
    let (_, short) = distill::recommend(Model::new(&network), &roots, 32, Some(NonZeroU32::MIN))?;
    assert!(short.rows <= test.iter().map(|c| 1 + c.root.actions.len()).sum());
    let opts = [
        "--batches",
        "4,8",
        "--depths",
        "0,1",
        "--budgets",
        "4,8",
        "--repeat",
        "2",
    ]
    .map(str::to_string);
    sweep(&agent, &test, &opts, None, Views::default())?;
    assert!(
        sweep(
            &agent,
            &test,
            &opts,
            Some(calibration::Labels {
                rows: &test,
                folds: None
            }),
            Views::default()
        )
        .is_err()
    );
    let attribute = ["--attribute", "--budgets", "2,8"].map(str::to_string);
    sweep(&agent, &test, &attribute, None, Views::default())?;
    assert!(
        sweep(
            &agent,
            &test,
            &attribute,
            Some(calibration::Labels {
                rows: &test,
                folds: None
            }),
            Views::default()
        )
        .is_err()
    );
    let invalid = ["--attribute", "--budgets", "8,8"].map(str::to_string);
    assert!(sweep(&agent, &test, &invalid, None, Views::default()).is_err());
    let readouts = ["--readouts", "--budgets", "1,8,32"].map(str::to_string);
    sweep(&agent, &test, &readouts, None, Views::default())?;
    let (views, _) = Views::parse(&["--views".into(), "2".into()])?;
    sweep(&agent, &test, &readouts, None, views)?;
    let calibration = dataset(8, 632)?;
    sweep(
        &agent,
        &test,
        &readouts,
        Some(calibration::Labels {
            rows: &calibration,
            folds: None,
        }),
        Views::default(),
    )?;
    let combined = ["--readouts", "--value-errors", "--budgets", "2,4"].map(str::to_string);
    sweep(&agent, &test, &combined, None, views)?;
    sweep(
        &agent,
        &test,
        &combined,
        Some(calibration::Labels {
            rows: &calibration,
            folds: None,
        }),
        Views::default(),
    )?;
    let invalid = ["--readouts", "--value-errors", "--value-errors"].map(str::to_string);
    assert!(sweep(&agent, &test, &invalid, None, views).is_err());
    let reversed = ["--readouts", "--budgets", "8,4"].map(str::to_string);
    assert!(
        sweep(
            &agent,
            &test,
            &reversed,
            Some(calibration::Labels {
                rows: &calibration,
                folds: None
            }),
            Views::default()
        )
        .is_err()
    );
    let invalid = ["--readouts", "--repeat", "2"].map(str::to_string);
    assert!(sweep(&agent, &test, &invalid, None, Views::default()).is_err());
    Ok(())
}
