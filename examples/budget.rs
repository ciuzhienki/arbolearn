//! Separate budget effects on three finite tasks. See docs/performance/budget/calibration.md.

#[path = "budget/adaptation.rs"]
mod adaptation;
#[path = "budget/audit.rs"]
mod audit;
#[path = "../crates/bench/compare/budget/continuation.rs"]
mod continuation;
#[path = "budget/plan.rs"]
mod plan;
#[path = "budget/pooled.rs"]
mod pooled;
#[path = "budget/pricing.rs"]
mod pricing;
#[path = "budget/tasks.rs"]
mod tasks;
#[cfg(test)]
#[path = "budget/tests.rs"]
mod tests;

use arbolearn::root::masked_argmax;
use audit::Intervention;
use plan::Plan;
use std::collections::BTreeMap;
use tasks::{Task, Trial};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const SMALL: u32 = 8;
const CAP: u32 = 128;
const READS: [u32; 5] = [SMALL, 16, 32, 64, CAP];
const RISK: f64 = 0.1;
const TASKS: [Task; 3] = [Task::Lake, Task::Cliff, Task::Contracts];
const PILOT: std::ops::Range<u64> = 530000..530032;
const REPORT: std::ops::Range<u64> = 540000..540256;
const CONFIRM: std::ops::Range<u64> = 550000..550256;

fn winner(values: &[f64]) -> Result<(usize, f64)> {
    Ok(masked_argmax(values, None, None)?)
}

#[derive(Default)]
struct Correlation {
    xx: f64,
    xy: f64,
    yy: f64,
}

impl Correlation {
    // Remove any common shift of each root using all unordered gaps.
    fn add(&mut self, truth: &[f64], x: &[f64], y: &[f64]) {
        for (i, ((a, x0), y0)) in truth.iter().zip(x).zip(y).enumerate() {
            for ((b, x1), y1) in truth.iter().zip(x).zip(y).skip(i + 1) {
                let dx = (x0 - x1) - (a - b);
                let dy = (y0 - y1) - (a - b);
                self.xx += dx * dx;
                self.xy += dx * dy;
                self.yy += dy * dy;
            }
        }
    }
    fn value(&self) -> f64 {
        self.xy / (self.xx * self.yy).sqrt()
    }
}

#[derive(Default)]
struct Summary {
    measurements: BTreeMap<String, Vec<f64>>,
    shared: Correlation,
    independent: Correlation,
    changes: Vec<(u64, f64)>,
    failures: String,
}

impl Summary {
    fn add(&mut self, name: impl Into<String>, x: f64) {
        self.measurements.entry(name.into()).or_default().push(x);
    }

    fn report(&self, task: Task, plan: &Plan, depths: &plan::Depths) {
        println!(
            "{task:?}  trust {:.5}  radius {:.5}  proxy {:.5}  price {:.7}",
            plan.trust,
            plan.guard.radius(),
            plan.proxy.radius(),
            plan.price
        );
        println!("guard calibration calls {}", plan.calibration_calls);
        for (key, (horizon, calls)) in [("selected", depths.action), ("gap", depths.gap)] {
            println!("{key} horizon {horizon}  selection calls {calls}");
        }
        let low = self.changes.iter().min_by(|a, b| a.1.total_cmp(&b.1));
        let high = self.changes.iter().max_by(|a, b| a.1.total_cmp(&b.1));
        println!("extreme changes {low:?} {high:?}");
        println!(
            "gap error correlations  prefix vs cap {:.5}  verifier vs cap {:.5}",
            self.shared.value(),
            self.independent.value()
        );
        self.print_measurements();
    }

    fn print_measurements(&self) {
        for (name, values) in &self.measurements {
            let n = values.len() as f64;
            let mean = values.iter().sum::<f64>() / n;
            let se = (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n / (n - 1.)).sqrt();
            println!("{name:<30} {mean:>12.7}  se {se:>10.7}");
        }
    }

    fn record(
        &mut self,
        t: &Trial,
        seed: u64,
        plan: &Plan,
        task: Task,
        depths: &plan::Depths,
    ) -> Result<()> {
        let mut failed = Vec::new();
        let mut compare = |name: &str, old: usize, new: usize| -> Result<f64> {
            let change = t.regret(new)? - t.regret(old)?;
            if change > 1e-9 {
                failed.push(format!("{name}={old}>{new}"));
            }
            Ok(change)
        };
        let mut small = t.start(plan.trust, SMALL, Intervention::default())?;
        small.advance(SMALL)?;
        let mut full = t.start(plan.trust, CAP, Intervention::default())?;
        let trace = full.trace(|_| Ok(false))?;
        let first = trace.first().ok_or("empty trace")?;
        let last = trace.last().ok_or("empty trace")?;
        let base = small.action()?;
        let change = compare("budget", base, last.played)?;
        self.changes.push((seed, change));
        self.add("regret small", t.regret(base)?);
        self.add("regret prefix", t.regret(first.played)?);
        self.add("regret cap", t.regret(last.played)?);
        self.add("change budget", change);
        self.add(
            "change prefix",
            compare("prefix", first.played, last.played)?,
        );
        self.add("lost roots", f64::from(change > 1e-9));
        self.add("won roots", f64::from(change < -1e-9));
        let mut check = 0.;
        for ((start, end), name) in small.explain()?.into_iter().zip(full.explain()?).zip([
            "coverage", "dynamics", "choices", "chance", "critic", "lead", "readout",
        ]) {
            self.add(format!("contribution {name}"), end - start);
            check += end - start;
        }
        if (change - check).abs() > 1e-9 {
            return Err("incomplete attribution".into());
        }

        for (name, dynamics, values) in [
            ("dynamics", true, false),
            ("critic", false, true),
            ("both", true, true),
        ] {
            let rerun = |budget| -> Result<_> {
                let mut run = t.start(
                    plan.trust,
                    budget,
                    Intervention {
                        dynamics,
                        values,
                        depth: None,
                    },
                )?;
                run.advance(budget)?;
                run.action()
            };
            self.add(
                format!("change fix {name}"),
                compare(name, rerun(SMALL)?, rerun(CAP)?)?,
            );
        }
        let mut previous = None;
        for limit in (0..=CAP.ilog2()).map(|i| 1 << i) {
            let depth = std::num::NonZeroU32::new(limit);
            let mut run = t.start(
                plan.trust,
                CAP,
                Intervention {
                    depth,
                    ..Default::default()
                },
            )?;
            run.advance(CAP)?;
            if let Some(old) = previous.replace(run.action()?) {
                self.add(
                    format!("change horizon {limit:03}"),
                    compare(&format!("h{limit}"), old, run.action()?)?,
                );
            }
            for (name, (chosen, _)) in [("depth", depths.action), ("gap", depths.gap)] {
                if depth == Some(chosen) {
                    self.add(
                        format!("change selected {name}"),
                        compare(name, last.played, run.action()?)?,
                    );
                    self.add(format!("regret selected {name}"), t.regret(run.action()?)?);
                    self.add(format!("calls selected {name}"), run.evaluations() as f64);
                }
            }
            self.add(
                format!("gap loss {limit:03}"),
                plan::gap_loss(&run.values()?, &t.truth)?,
            );
            self.add(
                format!("regret horizon {limit:03}"),
                t.regret(run.action()?)?,
            );
        }
        let mut raw = t.start(1., CAP, Intervention::default())?;
        raw.advance(CAP)?;
        self.add("regret raw prior", t.regret(raw.action()?)?);
        self.add(
            "change trust",
            compare("trust", raw.action()?, last.played)?,
        );
        self.add("regret verifier", t.regret(winner(&t.verifier)?.0)?);
        let verify = |action: usize| t.verifier.get(action).ok_or("missing verifier value");
        let independent = if verify(last.played)? > verify(first.played)? {
            last.played
        } else {
            first.played
        };
        self.add(
            "change verified",
            compare("verified", first.played, independent)?,
        );
        self.add("regret verified", t.regret(independent)?);
        self.shared.add(&t.truth, &first.values, &last.values);
        self.independent.add(&t.truth, &last.values, &t.verifier);
        let covered = plan
            .guard
            .covers(&t.truth, trace.iter().map(|r| r.values.as_slice()))?;
        let proxy_covered = plan
            .proxy
            .covers(&t.verifier, trace.iter().map(|r| r.values.as_slice()))?;
        self.add("uncovered", f64::from(!covered));
        self.add("proxy uncovered", f64::from(!proxy_covered));
        for (name, guard) in [("guard", plan.guard), ("proxy", plan.proxy)] {
            let plan::Decision { reading, stop, .. } = plan.decide(t, guard, plan.price)?;
            let action = reading.action;
            if !trace.contains(&stop) {
                return Err("online stop changed allocation".into());
            }
            self.add(format!("early {name}"), f64::from(stop.visits < CAP));
            self.add(format!("switch {name}"), f64::from(action != first.played));
            self.add(
                format!("change {name}"),
                compare(name, first.played, action)?,
            );
            self.add(
                format!("missed {name}"),
                compare(&format!("{name}-cap"), last.played, action)?,
            );
            // Isolate stopping from imposing the conservative action even after consuming every allowed visit.
            let stopped = if stop.visits < CAP {
                action
            } else {
                last.played
            };
            self.add(
                format!("stop only {name}"),
                compare(&format!("stop-{name}"), last.played, stopped)?,
            );
            self.add(format!("regret {name}"), t.regret(action)?);
            self.add(format!("visits {name}"), f64::from(stop.visits));
            self.add(format!("calls {name}"), stop.evaluations as f64);
            self.add(format!("depth {name}"), stop.depth as f64);
        }
        self.add("calls cap", last.evaluations as f64);
        self.add("depth cap", last.depth as f64);
        if !covered {
            failed.push("uncovered".into());
        }
        if !proxy_covered {
            failed.push("proxy-uncovered".into());
        }
        if !failed.is_empty() {
            self.failures
                .push_str(&format!("{task:?} {seed} {}\n", failed.join(" ")));
        }
        Ok(())
    }
}

fn study(task: Task, seeds: impl Iterator<Item = u64>, failures: bool) -> Result<String> {
    let plan = Plan::fit(task)?;
    let depths = plan.depths(task)?;
    let mut summary = Summary::default();
    for seed in seeds {
        summary.record(&task.trial(seed)?, seed, &plan, task, &depths)?;
    }
    if !failures {
        summary.report(task, &plan, &depths);
    }
    Ok(summary.failures)
}

fn regressions() -> Result<String> {
    let mut out = String::new();
    for task in TASKS {
        out.push_str(&study(task, PILOT.chain(REPORT).chain(CONFIRM), true)?);
    }
    Ok(out)
}

fn explain(task: Task, seed: u64) -> Result<()> {
    let plan = Plan::fit(task)?;
    let t = task.trial(seed)?;
    println!(
        "{task:?} {seed}  state {}  truth {:?}  verifier {:?}",
        t.root, t.truth, t.verifier
    );
    adaptation::diagnose(task, &t, seed)?;
    for (name, guard) in [("guard", plan.guard), ("proxy", plan.proxy)] {
        for (rule, price) in plan.prices() {
            let plan::Decision { reading, stop, .. } = plan.decide(&t, guard, price)?;
            let action = reading.action;
            let potential = reading.potential;
            println!(
                "{name}-{rule}  radius {:.16}  price {price:.10}  incumbent {action}  potential {potential:.10e}  true gain {:.10}  {stop:?}",
                guard.radius(),
                t.regret(action)?,
            );
        }
    }
    let mut cumulative = None;
    for read in t
        .start(plan.trust, CAP, Intervention::default())?
        .trace(|_| Ok(false))?
    {
        let history = cumulative.get_or_insert_with(|| plan.proxy.start(read.played));
        let bound = history.observe(&read.values)?;
        let action = history.action();
        let mut fresh = plan.proxy.start(action);
        let latest = fresh.observe(&read.values)?;
        println!(
            "prefix {read:?} proxy {action} bound {bound:.10e} fresh {} bound {latest:.10e}",
            fresh.action()
        );
    }
    for exact in [false, true] {
        for n in [SMALL, CAP] {
            let mut run = t.start(
                plan.trust,
                n,
                Intervention {
                    dynamics: exact,
                    values: exact,
                    depth: None,
                },
            )?;
            run.advance(n)?;
            let action = run.action()?;
            println!(
                "exact {exact}  {n} visits  play {action}  regret {:.8}",
                t.regret(action)?
            );
            for row in run.rows()? {
                println!("{row:?}");
            }
            if !exact {
                println!(
                    "true outcomes {:?}  fitted {:?}",
                    t.task.outcomes(t.root, action),
                    t.fitted.outcomes(t.root, action)
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let seeds = match args.next().as_deref() {
        None => REPORT,
        Some("--pilot") => PILOT,
        Some("--confirm") => CONFIRM,
        Some("--continuation") => return continuation::run(args.next().as_deref()),
        Some("--pooled") => return pooled::experiment(),
        Some("--support") => return pooled::support::experiment(),
        Some("--prior-cross") => return pooled::priors::experiment(),
        Some("--action-cross") => return pooled::actions::experiment(),
        Some("--slot-cross") => return pooled::slots::experiment(),
        Some("--leaf-cross") => return pooled::leaf_cross::experiment(),
        Some("--chance-cross") => return pooled::chance_cross::experiment(false),
        Some("--chance-leaders") => return pooled::chance_cross::experiment(true),
        Some("--exit-cross") => return pooled::exit::experiment(),
        Some("--exit-cost") => return pooled::exit::cost(),
        Some("--visibility") => return pooled::exit::visibility::experiment(),
        Some("--active-validation") => return pooled::exit::visibility::active::experiment(),
        Some("--menus") => return adaptation::menus::experiment(),
        Some("--adaptive") => {
            adaptation::experiment(false)?;
            return Ok(());
        }
        Some("--adaptive-failures") => {
            print!("{}", adaptation::experiment(true)?);
            return Ok(());
        }
        Some("--shadow") => {
            pricing::shadow::experiment(false)?;
            return Ok(());
        }
        Some("--shadow-failures") => {
            print!("{}", pricing::shadow::experiment(true)?);
            return Ok(());
        }
        Some("--pricing") => {
            pricing::experiment(false)?;
            return Ok(());
        }
        Some("--pricing-failures") => {
            print!("{}", pricing::experiment(true)?);
            return Ok(());
        }
        Some("--failures") => {
            print!("{}", regressions()?);
            return Ok(());
        }
        Some("--explain") => {
            let name = args.next().ok_or("missing task")?;
            let task = TASKS
                .into_iter()
                .find(|t| format!("{t:?}") == name)
                .ok_or("expected Lake, Cliff or Contracts")?;
            return explain(task, args.next().ok_or("missing seed")?.parse()?);
        }
        _ => {
            return Err(
                "expected --pilot, --confirm, --continuation fold|root, --pooled, --support, --prior-cross, --action-cross, --slot-cross, --leaf-cross, --chance-cross, --chance-leaders, --exit-cross, --exit-cost, --visibility, --active-validation, --failures, --menus, --adaptive, --adaptive-failures, --pricing, --pricing-failures, --shadow, --shadow-failures, --explain TASK SEED or no option".into(),
            );
        }
    };
    for task in TASKS {
        study(task, seeds.clone(), false)?;
    }
    Ok(())
}
