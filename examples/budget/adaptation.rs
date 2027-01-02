//! Compare root menus, trust calibration, and paired exploration at fixed cost.

use super::{Intervention, RISK, Result, SMALL, Summary, TASKS, Task, Trial, winner};
use arbolearn::{
    alloc::PairedExploration,
    search::{Noise, RootPolicy, Spec},
};
use arbolearn_validation::{SearchCalibration, SearchGuard};

#[path = "adaptation/menus.rs"]
pub(super) mod menus;
#[path = "adaptation/rollouts.rs"]
mod rollouts;

pub(super) use rollouts::diagnose;

const TEST: std::ops::Range<u64> = 570000..570256;
const REPEAT: std::ops::Range<u64> = 580000..580256;

struct Calibration {
    trust: f64,
    guard: SearchGuard,
    pooled: f64,
    samples: usize,
}

fn fit(task: Task) -> Result<Calibration> {
    let trust = task.trust(560000..560064)?;
    let mut calibration = SearchCalibration::new(RISK)?;
    let mut exploration = PairedExploration::default();
    let mut smaller = PairedExploration::default();
    let mut larger = PairedExploration::default();
    let mut samples = 0;
    for seed in 561000..561127 {
        let t = task.trial(seed)?;
        // The verifier has a separate fit. Ground truth stays out of candidate selection, policy fitting, and UCT calibration.
        calibration.observe(&t.verifier, [t.forecast.as_slice()])?;
        let probes = rollouts::pairs(task, &t, seed | (1 << 61))?;
        samples += 2 * probes.len();
        let c = exploration.observe(probes.iter().copied())?;
        let tiny = smaller.observe(probes.iter().map(|(a, b)| (a / 1024., b / 1024.)))?;
        let huge = larger.observe(probes.iter().map(|(a, b)| (a * 1024., b * 1024.)))?;
        if tiny != c / 1024. || huge != c * 1024. {
            return Err("pooled estimate changed under power-of-two rescaling".into());
        }
    }
    Ok(Calibration {
        trust,
        guard: calibration.finish()?,
        samples,
        pooled: exploration.coefficient()?,
    })
}

fn compare(
    summary: &mut Summary,
    failed: &mut Vec<String>,
    label: &str,
    values: &[f64],
    old: usize,
    new: usize,
) -> Result<()> {
    let q = |slot| values.get(slot).copied().ok_or("unknown action");
    let change = q(old)? - q(new)?;
    summary.add(format!("delta {label}"), change);
    summary.add(format!("lost {label}"), f64::from(change > 1e-9));
    summary.add(format!("won {label}"), f64::from(change < -1e-9));
    if change > 1e-9 {
        failed.push(format!("{label}={old}>{new}"));
    }
    Ok(())
}

fn includes_best(values: &[f64], slots: &[usize]) -> Result<bool> {
    let top = winner(values)?.1;
    Ok(slots
        .iter()
        .any(|&a| values.get(a).is_some_and(|x| top - x <= 1e-9)))
}

impl Calibration {
    fn menus(
        &self,
        task: Task,
        t: &Trial,
        summary: &mut Summary,
        failed: &mut Vec<String>,
    ) -> Result<()> {
        let mask = self.guard.candidate_mask(&t.forecast)?;
        let select = |on| {
            mask.clone()
                .enumerate()
                .filter_map(move |(i, keep)| (keep == on).then_some(i))
                .collect::<Vec<_>>()
        };
        let retained = select(true);
        let excluded = select(false);
        let coverage = self.guard.covers(&t.verifier, [t.forecast.as_slice()])?;
        let verified = includes_best(&t.verifier, &retained)?;
        if coverage && !verified {
            return Err("covered forecast removed every verifier maximum".into());
        }
        summary.add("menu width", retained.len() as f64);
        for (tag, ok) in [
            ("guard", coverage),
            ("verifier", verified),
            ("truth", includes_best(&t.truth, &retained)?),
        ] {
            summary.add(format!("coverage {tag}"), f64::from(ok));
            if !ok {
                failed.push(format!("{tag}-miss"));
            }
        }

        // Every offered menu fits one pass at this budget. A singleton uses the normal forced-move fast path and no recurrent call.
        let base = Spec::adaptive(SMALL);
        let all = Spec {
            root: RootPolicy::Halving {
                candidates: t.forecast.len().try_into()?,
            },
            ..base.clone()
        };
        let limited = Spec {
            exclude: excluded,
            ..all.clone()
        };
        let mut incumbent = None;
        for (label, trust, mut spec) in [
            ("adaptive", self.trust, base.clone()),
            ("uncalibrated", 1., base),
            ("full", self.trust, all),
            ("mask", self.trust, limited),
        ] {
            spec.noise = Noise::Zero;
            let mut run = t.configured(trust, spec, Intervention::default())?;
            let offered = run.finish()?;
            let choice = run.action()?;
            if label == "mask"
                && (offered.len() != retained.len()
                    || !offered.iter().all(|a| retained.contains(a)))
            {
                return Err("search clipped a calibrated menu".into());
            }
            if task == Task::Contracts && label == "full" && !includes_best(&t.forecast, &[choice])?
            {
                return Err("a single pass changed the forecast winner".into());
            }
            let hit = includes_best(&t.truth, &offered)?;
            summary.add(format!("offered {label}"), offered.len() as f64);
            summary.add(format!("covers {label}"), f64::from(hit));
            summary.add(format!("cost {label}"), run.evaluations() as f64);
            summary.add(format!("regret {label}"), t.regret(choice)?);
            if !hit && label != "mask" {
                failed.push(format!("{label}-miss"));
            }
            if let Some(old) = incumbent {
                if label == "uncalibrated" {
                    compare(summary, failed, "trust", &t.truth, choice, old)?;
                } else {
                    compare(summary, failed, label, &t.truth, old, choice)?;
                }
            } else {
                incumbent = Some(choice);
            }
        }
        Ok(())
    }
}

fn panel(task: Task, plan: &Calibration, seeds: std::ops::Range<u64>) -> Result<Summary> {
    let mut summary = Summary::default();
    for seed in seeds {
        let t = task.trial(seed)?;
        let mut failed = Vec::new();
        plan.menus(task, &t, &mut summary, &mut failed)?;
        rollouts::evaluate(task, &t, seed, plan.pooled, &mut summary, &mut failed)?;
        if !failed.is_empty() {
            summary
                .failures
                .push_str(&format!("{task:?} {seed} {}\n", failed.join(" ")));
        }
    }
    Ok(summary)
}

pub(super) fn experiment(failures: bool) -> Result<String> {
    let mut records = String::new();
    for task in TASKS {
        let plan = fit(task)?;
        for seeds in [TEST, REPEAT] {
            let report = panel(task, &plan, seeds.clone())?;
            if !failures {
                println!(
                    "{task:?} {seeds:?}  trust {:.6}  radius {:.6}  pooled c {:.6}  calibration draws {}",
                    plan.trust,
                    plan.guard.radius(),
                    plan.pooled,
                    plan.samples,
                );
                report.print_measurements();
            }
            records.push_str(&report.failures);
        }
    }
    for task in TASKS {
        records.push_str(&rollouts::online(task, failures)?);
    }
    Ok(records)
}
