//! Compare stopping prices against the same complete search on each root.

use super::{
    CAP, CONFIRM, Intervention, Plan, REPORT, Result, TASKS, Trial, plan::Decision, winner,
};
use arbolearn_validation::BoundedMean;
use std::collections::BTreeMap;
use std::fmt::Write;

#[path = "pricing/shadow.rs"]
pub(super) mod shadow;

const FIRST: std::ops::Range<u64> = 610000..610256;
const SECOND: std::ops::Range<u64> = 620000..620256;

#[derive(Default)]
struct Outcomes {
    full: usize,
    rows: usize,
    early: u64,
    disagreements: u64,
    off_label: u64,
    off_truth: u64,
    early_label: u64,
    early_truth: u64,
    hurt: u64,
    helped: u64,
    changes: Vec<f64>,
}

fn interval(hits: u64, total: u64) -> Result<(f64, f64)> {
    let mut mean = BoundedMean::new(0. ..=1., 0.05)?;
    mean.observe_n(1., hits)?;
    mean.observe_n(0., total - hits)?;
    Ok(mean.fixed())
}

impl Outcomes {
    fn report(&self, name: &str) -> Result<()> {
        let n = self.changes.len() as f64;
        let mean = self.changes.iter().sum::<f64>() / n;
        let se =
            (self.changes.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n / (n - 1.)).sqrt();
        let (lo, hi) = interval(self.early_truth, self.early)?;
        let (hlo, hhi) = interval(self.hurt, self.early)?;
        println!(
            "{name:<18} roots {n} calls {:.4} -> {:.4} early {} label {} true {} early-label {} early-true {} [{lo:.5},{hi:.5}] hurt {} [{hlo:.5},{hhi:.5}] helped {} delta {mean:.8} se {se:.8}",
            self.full as f64 / n,
            self.rows as f64 / n,
            self.early,
            self.off_label,
            self.off_truth,
            self.early_label,
            self.early_truth,
            self.hurt,
            self.helped
        );
        Ok(())
    }

    fn record(
        &mut self,
        t: &Trial,
        labels: &[f64],
        full_action: usize,
        full_calls: usize,
        decision: &Decision,
        stop_rows: Option<usize>,
    ) -> Result<ErrorFlags> {
        let action = decision.reading.action;
        let potential = decision.reading.potential;
        let reference_gain = winner(labels)?.1 - labels.get(action).ok_or("invalid label")?;
        let true_gain = t.regret(action)?;
        let early = stop_rows.is_some();
        let label = reference_gain > potential;
        let truth = true_gain > potential;
        // Evaluate the incumbent's bound before any fallback at the cap.
        self.off_label += u64::from(label);
        self.off_truth += u64::from(truth);
        self.early += u64::from(early);
        self.early_label += u64::from(early && label);
        self.early_truth += u64::from(early && truth);
        self.disagreements += u64::from(early && action != full_action);
        self.full += full_calls;
        self.rows += stop_rows.unwrap_or(full_calls);
        // An unresolved search at exhaustion plays its original recommendation.
        let change = if early {
            true_gain - t.regret(full_action)?
        } else {
            0.
        };
        let hurt = change > 1e-9;
        self.hurt += u64::from(hurt);
        self.helped += u64::from(change < -1e-9);
        self.changes.push(change);
        Ok(ErrorFlags { label, truth, hurt })
    }
}

struct ErrorFlags {
    label: bool,
    truth: bool,
    hurt: bool,
}

fn evaluate(t: &Trial, plan: &Plan, records: &mut BTreeMap<String, Outcomes>) -> Result<String> {
    let trace = t
        .start(plan.trust, CAP, Intervention::default())?
        .trace(|_| Ok(false))?;
    let full = trace.last().ok_or("empty trace")?;
    // Keep the full diagnostic separate from the online measurements.
    let mut online = t.start(plan.trust, CAP, Intervention::default())?;
    let mut decide = Plan::shared_reviewer(&mut online);
    let mut failed = String::new();
    for (source, guard, labels) in [
        ("truth", plan.guard, &t.truth),
        ("proxy", plan.proxy, &t.verifier),
    ] {
        let covered = guard.covers(labels, trace.iter().map(|x| x.values.as_slice()))?;
        if !covered {
            write!(failed, " {source}-miss")?;
        }
        let mut previous = 0;
        for (name, price) in plan.prices() {
            let d = decide(guard, price)?;
            if !trace.contains(&d.stop) || d.stop.visits < previous {
                return Err("pricing changed the search or stopped out of order".into());
            }
            previous = d.stop.visits;
            let key = format!("{source}-{name}");
            let flags = records.entry(key.clone()).or_default().record(
                t,
                labels,
                full.played,
                full.evaluations,
                &d,
                (d.stop.visits < CAP).then_some(d.stop.evaluations),
            )?;
            if covered && flags.label {
                return Err("covered forecast violated its label bound".into());
            }
            if flags.label || flags.truth || flags.hurt {
                let tag = |present, symbol| if present { symbol } else { "" };
                write!(
                    failed,
                    " {key}@{}={}{}{}:{}>{}",
                    d.stop.visits,
                    tag(flags.label, "L"),
                    tag(flags.truth, "T"),
                    tag(flags.hurt, "H"),
                    full.played,
                    d.reading.action
                )?;
            }
        }
    }
    Ok(failed)
}

pub(super) fn experiment(failures: bool) -> Result<String> {
    let mut cases = String::new();
    for task in TASKS {
        let plan = Plan::fit(task)?;
        if !(plan.paired_price.is_finite() && plan.paired_price <= plan.price) {
            return Err("inconsistent calibration prices".into());
        }
        if !failures {
            println!(
                "{task:?} ceiling {:.10} paired {:.10} exact radius {:.8} proxy radius {:.8}",
                plan.price,
                plan.paired_price,
                plan.guard.radius(),
                plan.proxy.radius()
            );
        }
        for seeds in [REPORT, CONFIRM, FIRST, SECOND] {
            let mut records = BTreeMap::new();
            for seed in seeds.clone() {
                let failed = evaluate(&task.trial(seed)?, &plan, &mut records)?;
                if !failed.is_empty() {
                    writeln!(cases, "{task:?} {seed}{failed}")?;
                }
            }
            if !failures {
                println!("{task:?} {seeds:?}");
                for (key, results) in records {
                    results.report(&key)?;
                }
            }
        }
    }
    Ok(cases)
}

#[test]
fn a_rare_intervention_does_not_imply_small_conditional_risk() -> Result<()> {
    assert_eq!(interval(0, 0)?, (0., 1.));
    let (lo, hi) = interval(0, 3)?;
    assert_eq!(lo, 0.);
    assert!((hi - (1. - 0.025_f64.powf(1. / 3.))).abs() < 1e-9);
    Ok(())
}

#[test]
fn shared_readers_keep_their_own_stops_and_inference_costs() -> Result<()> {
    use crate::{READS, SMALL, Task};
    use arbolearn_validation::SearchCalibration;

    // With one perfect calibration trace the radius is infinite at risk 0.05 and zero at risk 0.5.
    let guard = |risk| -> Result<_> {
        let mut fit = SearchCalibration::new(risk)?;
        let labels = [1., 0.];
        fit.observe(&labels, [labels.as_slice(); READS.len()])?;
        Ok(fit.finish()?)
    };
    let short = guard(0.5)?;
    let full = guard(0.05)?;
    for task in [Task::Lake, Task::Cliff, Task::Contracts] {
        let t = task.trial(620180)?;
        let start = || t.start(1., CAP, Intervention::default());
        let mut run = start()?;
        let mut reference = start()?;
        let trace = reference.trace(|_| Ok(false))?;
        // A second short read after a long one must not see future evidence.
        let full_rows = {
            let mut decide = Plan::shared_reviewer(&mut run);
            for (guard, visits) in [(short, SMALL), (full, CAP), (short, SMALL)] {
                let d = decide(guard, 0.)?;
                let expected = trace
                    .iter()
                    .find(|r| r.visits == visits)
                    .ok_or("missing read")?;
                assert_eq!(&d.stop, expected);
                let mut review = guard.start(trace.first().ok_or("missing prefix")?.played);
                for read in &trace {
                    let reading = review.read(read.played, &read.values)?;
                    if read.visits == visits {
                        assert_eq!(reading, d.reading);
                        break;
                    }
                }
            }
            decide(full, 0.)?.stop.evaluations
        };
        assert_eq!(run.evaluations(), full_rows);
        assert_eq!(reference.evaluations(), full_rows);
    }
    Ok(())
}
