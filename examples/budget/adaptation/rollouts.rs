//! Two compulsory visits per slot are both calibration data and root evidence.

use super::{Result, Summary, Task, Trial, compare, winner};
use crate::tasks::GAMMA;
use arbolearn::{
    alloc::PairedExploration,
    rng::Rng,
    sampled::{self, RootSchedule, Scenarios, Tree, TreeConfig, Widening},
    utility::Backup,
};
use std::num::NonZeroU32;

const VISITS: u32 = 32;

pub(super) struct Sampler<'a> {
    pub(super) task: Task,
    pub(super) trial: &'a Trial,
}

impl Sampler<'_> {
    // A frozen critic values the next grid state. A contract pays one
    // Bernoulli draw scaled to the discounted lifetime of the contract.
    pub(super) fn draw(&self, slot: usize, rng: &mut Rng) -> Result<f64> {
        let t = self.trial;
        let step = t.task.sample(t.root, slot, rng)?;
        let next = step.observation.state;
        if self.task == Task::Contracts {
            let rate = t.task.sample(next, 0, rng)?.reward;
            Ok(f64::from(rng.open01() < rate) * GAMMA / (1. - GAMMA))
        } else {
            Ok(step
                .backup(GAMMA)
                .apply(*t.critic.get(next).ok_or("missing continuation")?))
        }
    }

    // Only the analysis of a finished search needs the expected payoffs.
    fn means(&self) -> Result<Vec<f64>> {
        let t = self.trial;
        if self.task == Task::Contracts {
            return Ok(t.truth.clone());
        }
        (0..t.task.actions())
            .map(|a| Ok(t.task.action_value(t.root, a, GAMMA, &t.critic)?))
            .collect()
    }

    fn pairs(&self, seed: u64) -> Result<Vec<(f64, f64)>> {
        let mut rng = Rng::new(seed);
        (0..self.trial.task.actions())
            .map(|a| Ok((self.draw(a, &mut rng)?, self.draw(a, &mut rng)?)))
            .collect()
    }
}

pub(super) fn pairs(task: Task, trial: &Trial, seed: u64) -> Result<Vec<(f64, f64)>> {
    Sampler { task, trial }.pairs(seed)
}

struct Sweep<'a> {
    sampler: Sampler<'a>,
    probes: Vec<(f64, f64)>,
    seed: u64,
}

#[derive(PartialEq)]
struct Decision {
    slot: usize,
    visits: Vec<u32>,
}

impl<'a> Sweep<'a> {
    fn new(task: Task, trial: &'a Trial, seed: u64) -> Result<Self> {
        // Keep the probe stream distinct from task fitting and later outcomes.
        let sampler = Sampler { task, trial };
        let probes = sampler.pairs(seed | (1 << 61))?;
        Ok(Self {
            sampler,
            probes,
            seed: seed | (1 << 62),
        })
    }

    fn run(&self, coefficient: f64, units: f64) -> Result<Decision> {
        let width = self.probes.len();
        let config = TreeConfig {
            simulations: VISITS,
            max_depth: 1,
            exploration: coefficient,
            actions: Widening::Fixed(
                NonZeroU32::new(width.try_into()?).ok_or("invalid action count")?,
            ),
            outcomes: Widening::Always,
            schedule: RootSchedule {
                initial_rounds: 2,
                scenarios: Scenarios::BySlot,
            },
        };
        let mut tree = Tree::new((), config, self.seed)?;
        let mut visits = vec![0_u32; width];
        let mut extra = 0;
        while let Some(input) = tree.try_request::<sampled::Error>(|_, i, _| Ok(i))? {
            let i = input.action;
            let n = visits.get_mut(i).ok_or("invalid slot")?;
            let &(a, b) = self.probes.get(i).ok_or("missing pair")?;
            let x = match *n {
                0 => a,
                1 => b,
                _ => {
                    extra += 1;
                    self.sampler.draw(i, &mut Rng::new(input.seed))?
                }
            };
            *n += 1;
            tree.resolve(
                Backup {
                    reward: x * units,
                    discount: 0.,
                },
                0.,
                None,
            )?;
        }
        if tree.completed() != VISITS || extra + width * 2 != VISITS as usize {
            return Err("paired calibration exceeded budget".into());
        }
        let slot = tree
            .outcome()
            .and_then(|o| o.best())
            .ok_or("no UCT decision")?;
        Ok(Decision { slot, visits })
    }
}

pub(super) fn evaluate(
    task: Task,
    trial: &Trial,
    seed: u64,
    global: f64,
    summary: &mut Summary,
    failed: &mut Vec<String>,
) -> Result<()> {
    let sweep = Sweep::new(task, trial, seed)?;
    let estimate = |unit: f64| {
        PairedExploration::default().observe(sweep.probes.iter().map(|(a, b)| (a * unit, b * unit)))
    };
    let local = estimate(1.)?;
    let default = TreeConfig::default().exploration;
    let baseline = sweep.run(default, 1.)?;
    let adaptive = sweep.run(local, 1.)?;
    let pooled = sweep.run(global, 1.)?;
    let means = sweep.sampler.means()?;
    let optimum = winner(&means)?.1;
    let regret = |i| -> Result<f64> { Ok(optimum - means.get(i).ok_or("invalid action")?) };
    summary.add("uct local c", local);
    summary.add("uct zero c", f64::from(local == 0.));
    for (label, decision) in [
        ("fixed", &baseline),
        ("local", &adaptive),
        ("pooled", &pooled),
    ] {
        summary.add(format!("uct regret {label}"), regret(decision.slot)?);
        summary.add(format!("uct task {label}"), trial.regret(decision.slot)?);
        if label != "fixed" {
            compare(
                summary,
                failed,
                &format!("uct-{label}"),
                &means,
                baseline.slot,
                decision.slot,
            )?;
            compare(
                summary,
                failed,
                &format!("task-{label}"),
                &trial.truth,
                baseline.slot,
                decision.slot,
            )?;
        }
    }
    for (name, unit) in [("small", 1. / 1024.), ("large", 1024.)] {
        if sweep.run(estimate(unit)?, unit)? != adaptive
            || sweep.run(global * unit, unit)? != pooled
        {
            return Err("changing units changed paired UCT allocation".into());
        }
        let shifted = sweep.run(default, unit)?;
        summary.add(format!("uct change {name}"), f64::from(shifted != baseline));
        summary.add(format!("uct regret {name}"), regret(shifted.slot)?);
        compare(
            summary,
            failed,
            &format!("units-{name}"),
            &means,
            baseline.slot,
            shifted.slot,
        )?;
    }
    Ok(())
}

pub(crate) fn diagnose(task: Task, trial: &Trial, seed: u64) -> Result<()> {
    let sweep = Sweep::new(task, trial, seed)?;
    let local = PairedExploration::default().observe(sweep.probes.iter().copied())?;
    println!(
        "paired probes {:?}  means {:?}",
        sweep.probes,
        sweep.sampler.means()?
    );
    for (name, c) in [
        ("fixed", TreeConfig::default().exploration),
        ("local", local),
    ] {
        let decision = sweep.run(c, 1.)?;
        println!(
            "uct {name}  c {c:.7}  visits {:?}  choice {}",
            decision.visits, decision.slot
        );
    }
    Ok(())
}

// Pool only probes already paid for by each decision. Group by independent streams for inference because choices within a stream share the same scale.
fn stream(task: Task, start: u64, length: u64, report: &mut Summary) -> Result<()> {
    let mut history = PairedExploration::default();
    let mut block = Summary::default();
    let mut losses = Vec::new();
    for seed in start..start + length {
        let trial = task.trial(seed)?;
        let sweep = Sweep::new(task, &trial, seed)?;
        let local = PairedExploration::default().observe(sweep.probes.iter().copied())?;
        let online = history.observe(sweep.probes.iter().copied())?;
        let fixed = sweep.run(TreeConfig::default().exploration, 1.)?.slot;
        let recent = sweep.run(local, 1.)?.slot;
        let pooled = sweep.run(online, 1.)?.slot;
        let mut failures = Vec::new();
        block.add("online c", online);
        for (tag, slot) in [("fixed", fixed), ("local", recent), ("stream", pooled)] {
            block.add(format!("online regret {tag}"), trial.regret(slot)?);
            if tag != "fixed" {
                compare(&mut block, &mut failures, tag, &trial.truth, fixed, slot)?;
            }
        }
        compare(
            &mut block,
            &mut failures,
            "vs-local",
            &trial.truth,
            recent,
            pooled,
        )?;
        if !failures.is_empty() {
            losses.push(format!("{seed}:{}", failures.join(",")));
        }
    }
    if !losses.is_empty() {
        report
            .failures
            .push_str(&format!("{task:?} {start} {}\n", losses.join(" ")));
    }
    for (name, values) in block.measurements {
        report.add(name, values.iter().sum::<f64>() / values.len() as f64);
    }
    Ok(())
}

pub(super) fn online(task: Task, failures: bool) -> Result<String> {
    let mut records = String::new();
    for base in [590000, 600000] {
        let mut report = Summary::default();
        for i in 0..32 {
            stream(task, base + i * 32, 32, &mut report)?;
        }
        if !failures {
            println!("online {task:?} {base}  32 independent streams of 32 roots");
            report.print_measurements();
        }
        records.push_str(&report.failures);
    }
    Ok(records)
}

#[cfg(test)]
#[test]
fn scaled_pairs_preserve_every_visit_including_probe_rounds() -> Result<()> {
    for (task, seed) in [
        (Task::Lake, 570004),
        (Task::Cliff, 570142),
        (Task::Contracts, 570071),
    ] {
        let trial = task.trial(seed)?;
        let sweep = Sweep::new(task, &trial, seed)?;
        let run = |unit: f64| -> Result<Decision> {
            let c = PairedExploration::default()
                .observe(sweep.probes.iter().map(|(a, b)| (a * unit, b * unit)))?;
            sweep.run(c, unit)
        };
        let original = run(1.)?;
        assert!(original.visits.iter().all(|&n| n >= 2));
        assert_eq!(original.visits.iter().sum::<u32>(), VISITS);
        for unit in [1. / 1024., 1024.] {
            assert!(run(unit)? == original);
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn probes_can_miss_a_fall() -> Result<()> {
    let task = Task::Cliff;
    let trial = task.trial(570219)?;
    let sampler = Sampler {
        task,
        trial: &trial,
    };
    let missing = sampler.pairs(105)?;
    assert_eq!(trial.root, 36);
    assert!(missing.iter().all(|&(a, b)| a == b && a > -100.));
    assert_eq!(PairedExploration::default().observe(missing)?, 0.);
    // All eight draws missed a fall. The true difference still matters.
    assert!((trial.regret(1)? - 33.).abs() < 1e-9);
    Ok(())
}

#[cfg(test)]
#[test]
fn a_single_uct_visit_can_hide_a_large_expected_loss() -> Result<()> {
    let task = Task::Cliff;
    let trial = task.trial(570219)?;
    let sweep = Sweep::new(task, &trial, 570219)?;
    let local = PairedExploration::default().observe(sweep.probes.iter().copied())?;
    let base = sweep.run(TreeConfig::default().exploration, 1.)?;
    let proposed = sweep.run(local, 1.)?;
    assert!((local - 0.0342811).abs() < 1e-7);
    assert_eq!(base.visits, [5, 12, 2, 13]);
    assert_eq!(proposed.visits, [5, 13, 2, 12]);
    assert_eq!((base.slot, proposed.slot), (3, 1));
    assert!((trial.regret(proposed.slot)? - trial.regret(base.slot)? - 33.).abs() < 1e-9);
    Ok(())
}
