//! Paired tests of one sampled MCTS configuration across task families. See docs/design/generalization.md for resource limits and metrics.

#[path = "generalization/beliefs.rs"]
mod beliefs;
mod common;
#[path = "generalization/control.rs"]
mod control;
#[path = "common/cue.rs"]
mod cue;
#[path = "generalization/games.rs"]
mod games;
#[path = "generalization/lakes.rs"]
mod lakes;
#[cfg(test)]
#[path = "generalization/replay.rs"]
mod replay;
#[path = "generalization/tasks.rs"]
mod tasks;
#[path = "common/transfer.rs"]
mod transfer;

use arbolearn::game::Player;
use arbolearn::rng::Rng;
use arbolearn::root::{Comparison, PairedSamples};
use arbolearn::sampled::{self, Config, Game, Outcome};
use std::time::{Duration, Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

// Resource ceilings are shared across tasks. The first-visit control and candidate use the same draw streams, simulator, and root readout.
const BUDGET: u32 = 32;
const DEPTH: usize = 24;
const LIMIT: usize = 64;
const SEEDS: u64 = 32;
const DEVELOPMENT: u64 = 720_000;
const HELD_OUT: u64 = 820_000;
#[cfg(test)]
const ALPHA: u64 = 1_743_000;

fn estimate(summary: Comparison) -> Result<(f64, f64)> {
    let se = summary.standard_error.ok_or("need at least two pairs")?;
    Ok((summary.mean_delta, se))
}

#[derive(Clone, Copy)]
struct Trial {
    seed: u64,
    budget: u32,
}

impl Trial {
    fn streams(self) -> [Rng; 3] {
        let mut rng = Rng::new(self.seed);
        std::array::from_fn(|_| Rng::new(rng.next_u64()))
    }

    fn search<G: Game>(
        self,
        observer: Player,
        seed: u64,
        world: impl FnMut(&mut Rng) -> G,
    ) -> Result<Outcome<G::Action>> {
        self.validated(sampled::rollouts(observer, self.config(seed), world)?)
    }

    fn config(self, seed: u64) -> Config {
        Config {
            seed,
            simulations: self.budget,
            max_depth: DEPTH as u32,
            ..Config::default()
        }
    }

    fn validated<A>(self, result: Outcome<A>) -> Result<Outcome<A>> {
        let visits: u32 = result.policy.iter().map(|p| p.visits).sum();
        let mass: f64 = result.policy.iter().map(|p| p.probability).sum();
        if visits != self.budget
            || (mass - 1.).abs() > 1e-10
            || result
                .policy
                .iter()
                .any(|p| !p.mean.is_finite() || !(0.0..=1.0).contains(&p.probability))
        {
            return Err("invalid root accounting".into());
        }
        Ok(result)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Measurement {
    score: f64,
    real: usize,
    roots: usize,
    simulated: usize,
    audit: Option<Audit>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct Audit {
    optimum: f64,
    regret: f64,
    empty_roots: usize,
    goals: usize,
    // Integrated policy return for random rollouts, exact uniform leaves, greedy leaves, centered transitions and full-width planning.
    expected: Option<[f64; 5]>,
}

#[derive(Default)]
struct Timing {
    durations: Vec<Duration>,
    roots: usize,
    work: usize,
}
impl Timing {
    fn add(&mut self, row: Measurement, duration: Duration) {
        self.durations.push(duration);
        self.roots += row.roots;
        self.work += row.simulated;
    }

    fn report(&mut self, budget: u32) -> Result<()> {
        self.durations.sort_unstable();
        let q = |percent: usize| -> Result<f64> {
            let index = (self.durations.len() * percent).div_ceil(100) - 1;
            Ok(self
                .durations
                .get(index)
                .ok_or("timing sample")?
                .as_secs_f64()
                * 1000.)
        };
        let seconds = self
            .durations
            .iter()
            .map(Duration::as_secs_f64)
            .sum::<f64>();
        println!(
            "  {budget} visits, median {:.3} ms, p95 {:.3} ms per seed, {:.0} roots/s, {:.0} model steps/s",
            q(50)?,
            q(95)?,
            self.roots as f64 / seconds,
            self.work as f64 / seconds
        );
        Ok(())
    }
}

struct Panel {
    first: u64,
    csv: bool,
    timing: bool,
    exact: bool,
    #[cfg(test)]
    history: Option<replay::History>,
}

impl Panel {
    // Same trials, same visit budget. Only the declared intervention changes.
    fn matched(&self, label: &str, a: &[Measurement], b: &[Measurement]) -> Result<()> {
        if self.csv {
            return Ok(());
        }
        assert_eq!(a.len(), b.len());
        let mut changes = PairedSamples::new();
        for (a, b) in a.iter().zip(b) {
            changes.observe(b.score, a.score)?;
        }
        let (mean, se) = estimate(changes.comparison()?)?;
        println!("  {label} fixed-budget change {mean:.4}, se {se:.4}");
        Ok(())
    }

    fn compare(
        &self,
        task: &str,
        mut evaluate: impl FnMut(Trial) -> Result<Measurement>,
    ) -> Result<Vec<Measurement>> {
        #[cfg(test)]
        if let Some(history) = &self.history {
            history.check(task, &mut evaluate)?;
            return Ok(Vec::new());
        }
        let mut base = 0.;
        let mut delta = PairedSamples::new();
        let mut roots = 0;
        let mut real = 0;
        let mut simulated = 0;
        let mut short = Timing::default();
        let mut full = Timing::default();
        let mut measurements = Vec::new();
        let mut gaps = PairedSamples::new();
        let mut expected = PairedSamples::new();
        let mut alternatives = [(); 4].map(|()| PairedSamples::new());
        let mut empty = 0;
        let mut goals = 0;
        for seed in self.first..self.first + SEEDS {
            let mut measure = |budget| -> Result<Measurement> {
                let start = Instant::now();
                let row = evaluate(Trial { seed, budget }).map_err(|error| {
                    format!("{task} seed {seed} budget {budget} failed ({error})")
                })?;
                if self.timing {
                    let timing = if budget == BUDGET {
                        &mut full
                    } else {
                        &mut short
                    };
                    timing.add(row, start.elapsed());
                }
                if !row.score.is_finite()
                    || row.roots == 0
                    || row.simulated > row.roots * budget as usize * DEPTH
                {
                    return Err(format!("{task} invalid measurement on seed {seed}").into());
                }
                Ok(row)
            };
            let (reference, proposed) = if seed.is_multiple_of(2) {
                (measure(1)?, measure(BUDGET)?)
            } else {
                let high = measure(BUDGET)?;
                (measure(1)?, high)
            };
            if self.csv {
                for (budget, row) in [(1, reference), (BUDGET, proposed)] {
                    let audit = row.audit.map_or_else(
                        || ",,,,,,,,".to_owned(),
                        |a| {
                            format!(
                                "{},{},{},{},{}",
                                a.optimum,
                                a.regret,
                                a.empty_roots,
                                a.goals,
                                a.expected
                                    .map(|x| x.map(|v| v.to_string()).join(","))
                                    .unwrap_or_else(|| ",,,,".to_owned())
                            )
                        },
                    );
                    println!(
                        "{task},{seed},{budget},{},{},{},{},{audit}",
                        row.score, row.real, row.roots, row.simulated
                    );
                }
            }
            if let (Some(a), Some(b)) = (reference.audit, proposed.audit) {
                assert_eq!(a.optimum, b.optimum);
                gaps.observe(a.regret, b.regret)?;
                empty += b.empty_roots;
                goals += b.goals;
                if let Some(([low, ..], [high, uniform, greedy, centered, direct])) =
                    a.expected.zip(b.expected)
                {
                    expected.observe(high, low)?;
                    for (column, value) in alternatives
                        .iter_mut()
                        .zip([uniform, greedy, centered, direct])
                    {
                        column.observe(value, high)?;
                    }
                }
            }
            measurements.push(proposed);
            base += reference.score;
            delta.observe(proposed.score, reference.score)?;
            real += proposed.real;
            roots += proposed.roots;
            simulated += proposed.simulated;
        }
        if !self.csv {
            let n = SEEDS as f64;
            let summary = delta.comparison()?;
            let (mean, se) = estimate(summary)?;
            let (wins, losses) = (summary.higher, summary.lower);
            println!(
                "{task:<19} {:>11.4} {:>11.4} {mean:>10.4} {se:>9.4} {wins:>4} {losses:>4} {real:>5} {roots:>5} {simulated:>9}",
                base / n,
                base / n + mean
            );
            if let Some(audit) = measurements.first().and_then(|r| r.audit) {
                let (gain, error) = estimate(gaps.comparison()?)?;
                println!(
                    "  optimal {:.5}, oracle gap reduction {gain:.5}, se {error:.5}, no goal in {empty}/{roots} roots, {goals} simulated successes",
                    audit.optimum
                );
                if self.exact {
                    let summary = expected.comparison()?;
                    let (gain, error) = estimate(summary)?;
                    let losses = summary.lower;
                    println!(
                        "  exact policy change {gain:.5}, se {error:.5}, {losses} losses, realized minus expected change {:.5}",
                        mean - gain
                    );
                    for (values, name) in alternatives.iter().zip([
                        "uniform leaf",
                        "greedy leaf",
                        "centered",
                        "full expansion",
                    ]) {
                        let (effect, error) = estimate(values.comparison()?)?;
                        println!(
                            "  {name} vs rollouts at {BUDGET} visits {effect:.5}, se {error:.5}"
                        );
                    }
                }
            }
            if self.timing {
                short.report(1)?;
                full.report(BUDGET)?;
            }
        }
        Ok(measurements)
    }
}

fn options(mut args: impl Iterator<Item = String>) -> Result<(Panel, bool)> {
    let mut first = None;
    let mut panel = Panel {
        first: DEVELOPMENT,
        csv: false,
        timing: false,
        exact: false,
        #[cfg(test)]
        history: None,
    };
    let mut beliefs = false;
    while let Some(flag) = args.next() {
        match flag.as_str() {
            "--csv" => panel.csv = true,
            "--beliefs" => beliefs = true,
            "--timing" => panel.timing = true,
            "--exact" => panel.exact = true,
            "--held-out" if first.is_none() => first = Some(HELD_OUT),
            "--first-seed" if first.is_none() => {
                let start: u64 = args.next().ok_or("missing first seed")?.parse()?;
                // The preceding block fits the snapshots for the lake tasks.
                if start < SEEDS || start.checked_add(SEEDS).is_none() {
                    return Err("seed needs space for training and evaluation blocks".into());
                }
                first = Some(start);
            }
            _ => {
                return Err(
                    "generalization [--held-out | --first-seed N] [--csv] [--exact | --beliefs | --timing]".into(),
                );
            }
        }
    }
    panel.first = first.unwrap_or(DEVELOPMENT);
    if beliefs && (panel.exact || panel.timing) {
        return Err("belief checks require a separate run".into());
    }
    if (panel.csv || panel.exact) && panel.timing {
        return Err("timing requires a run without CSV or exact diagnostics".into());
    }
    Ok((panel, beliefs))
}

#[test]
fn validates_both_seed_blocks_before_starting() -> Result<()> {
    let parse = |args: &str| options(args.split_whitespace().map(str::to_owned));
    assert_eq!(parse("")?.0.first, DEVELOPMENT);
    assert_eq!(parse("--held-out")?.0.first, HELD_OUT);
    let (panel, beliefs) = parse("--first-seed 1743000 --beliefs --csv")?;
    assert_eq!(panel.first, ALPHA);
    assert!(beliefs && panel.csv);
    for flags in [
        "--first-seed",
        "--first-seed 31",
        "--first-seed 18446744073709551615",
        "--held-out --first-seed 64",
        "--first-seed 64 --held-out",
        "--first-seed 64 --first-seed 96",
    ] {
        assert!(parse(flags).is_err(), "{flags}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let (panel, beliefs) = options(std::env::args().skip(1))?;
    if beliefs {
        return beliefs::run(panel.first, panel.csv);
    }
    if panel.csv {
        println!(
            "task,seed,simulations,score,environment_steps,roots,model_steps,optimal,oracle_loss,empty_roots,goals,expected,uniform_leaf,greedy_leaf,centered,full_expansion"
        );
    } else {
        println!(
            "{} paired seeds from {}, 1 vs {BUDGET} simulations, horizon {DEPTH}, episode limit {LIMIT}",
            SEEDS, panel.first
        );
        println!(
            "task                       one        full      delta        se  won lost  real roots     model"
        );
    }
    tasks::run(&panel)?;
    games::run(&panel)
}
