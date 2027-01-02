//! Calibrate a transferred option from logged interaction only. A first visit to a key contributes one return to one primitive branch. The optional empirical model uses the same logs. The target's true dynamics and counterfactual resets stay outside training.

use super::{
    CORRIDOR, GAMMA, Result, View,
    adapt::{Evidence, HAZARD, LIMIT, LOWER, Target, Validation, rollout},
    aligned, paired,
};
use arbolearn::{
    rl::{
        EnvExt, Runner, Transition,
        control::{Behavior, EpsilonGreedy, QTable},
        mdp::Empirical,
        options::Skills,
        returns::lambda_returns,
    },
    root::{Branch, BranchSamples, Rule},
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{collections::BTreeMap, io::Write, num::NonZeroUsize, time::Instant};

#[cfg(test)]
#[path = "../../crates/bench/compare/options/commitment/mod.rs"]
mod commitment;
#[path = "observed/countdown.rs"]
mod countdown;
#[path = "observed/estimate.rs"]
mod estimate;
#[path = "observed/oracle.rs"]
mod oracle;
#[cfg(test)]
#[path = "../../crates/bench/compare/options/projection/mod.rs"]
mod projection;
#[cfg(test)]
#[path = "observed/replay.rs"]
mod replay;
#[path = "observed/selection.rs"]
mod selection;
#[cfg(test)]
#[path = "../../crates/bench/compare/options/selection/mod.rs"]
mod selection_study;

const EPISODES: u64 = 4_096;
const EVALUATIONS: usize = 1_024;

struct Menu {
    last_episode: u64,
    branches: BTreeMap<usize, BranchSamples>,
}

#[derive(Default)]
struct FirstVisits {
    menus: BTreeMap<usize, Menu>,
    episode: u64,
    steps: usize,
    start: Option<usize>,
}

impl FirstVisits {
    fn branches(&self, key: usize) -> Option<&BTreeMap<usize, BranchSamples>> {
        self.menus.get(&key).map(|menu| &menu.branches)
    }

    fn add(&mut self, episode: &[Transition<View, usize, f64, Behavior>]) -> Result<()> {
        if let Some(first) = episode.first() {
            self.start.get_or_insert(first.observation.state);
        }
        let values = lambda_returns(episode, GAMMA, 1., |_| 0.)?;
        // Mark the existing menu to avoid a second state lookup and a new set per episode.
        self.episode = self.episode.checked_add(1).ok_or("episode count")?;
        for (row, value) in episode.iter().zip(values) {
            let obs = &row.observation;
            if row.info.probability != 1. / obs.actions.len() as f64 {
                return Err("expected uniform behavior".into());
            }
            // Keep zero-visit branches so partial coverage cannot look complete.
            let menu = self.menus.entry(obs.state).or_insert_with(|| Menu {
                last_episode: 0,
                branches: obs
                    .actions
                    .iter()
                    .map(|&a| (a, BranchSamples::new()))
                    .collect(),
            });
            let branches = &mut menu.branches;
            if obs.actions.len() != branches.len()
                || obs.actions.iter().any(|a| !branches.contains_key(a))
            {
                return Err("key aliases different legal menus".into());
            }
            if menu.last_episode != self.episode {
                branches
                    .get_mut(&row.action)
                    .ok_or("illegal action")?
                    .observe(value)?;
                menu.last_episode = self.episode;
            }
        }
        self.steps += episode.len();
        Ok(())
    }

    fn collect(task: &impl Target, first: u64, mut fit: Option<&mut Empirical>) -> Result<Self> {
        let mut samples = Self::default();
        let table = QTable::default();
        let mut policy = table.policy(EpsilonGreedy::UNIFORM);
        let limit = NonZeroUsize::new(LIMIT).ok_or("limit")?;
        let mut episode = Vec::with_capacity(LIMIT);
        for seed in first..first + EPISODES {
            let mut runner = Runner::new(task.clone(), seed).with_time_limit(limit);
            episode.clear();
            loop {
                let row = runner.step(&mut policy)?;
                if let Some(model) = fit.as_deref_mut() {
                    model.observe(&row)?;
                }
                let done = row.next.end.done();
                episode.push(row);
                if done {
                    break;
                }
            }
            samples.add(&episode)?;
        }
        Ok(samples)
    }

    fn advantage(&self, key: usize, command: usize) -> Result<Option<f64>> {
        let Some(branches) = self.branches(key) else {
            return Ok(None);
        };
        // Missing controls could otherwise appear to be worth zero, especially dangerous with negative rewards.
        if !branches.contains_key(&command) || branches.values().any(|s| s.visits() == 0) {
            return Ok(None);
        }
        let mut values = Vec::with_capacity(branches.len());
        let mut actions = Vec::with_capacity(branches.len());
        for (&action, samples) in branches {
            let branch = samples.branch(action)?;
            values.push(branch.value);
            actions.push(branch.action);
        }
        let estimate = View::new(key, actions).estimate_with(
            &values,
            Some(&command),
            EpsilonGreedy::UNIFORM,
        )?;
        Ok(Some(estimate.q - estimate.value))
    }
}

struct Report<'a> {
    panel: Panel,
    include: &'a dyn Fn(&str, u64) -> bool,
    out: &'a mut dyn Write,
}

fn compare(
    name: &str,
    task: &impl Target,
    source: &Skills<usize>,
    first: u64,
    report: &mut Report<'_>,
    states: usize,
    model: impl FnOnce() -> Result<oracle::Audit>,
) -> Result<()> {
    if !(report.include)(name, first) {
        return Ok(());
    }
    if matches!(
        report.panel,
        Panel::Clock { .. } | Panel::Continuation { .. }
    ) {
        return countdown::compare(name, task, source, first, report, states, model);
    }
    let original = source.entries().first().ok_or("no source skill")?.id;
    let start = Instant::now();
    let mut fit = matches!(
        report.panel,
        Panel::Estimate { model: true, .. } | Panel::Attribution { model: true }
    )
    .then(|| Empirical::new(states, 4))
    .transpose()?;
    let samples = FirstVisits::collect(task, first, fit.as_mut())?;
    let local = estimate::refine(source, &samples, fit.as_ref())?;
    let elapsed = start.elapsed();
    if let Panel::Estimate { timing, .. } = report.panel {
        let outcomes = fit.as_ref().map_or(0, Empirical::outcome_count);
        let missing = fit.as_ref().map_or(0, |m| m.missing().count());
        let starts = local
            .entries()
            .iter()
            .map(|p| p.starts.len())
            .sum::<usize>();
        write!(
            report.out,
            "{},{outcomes},{missing},{starts},",
            samples.steps
        )?;
        if timing {
            writeln!(report.out, "{name},{first},{}", elapsed.as_nanos())?;
            return Ok(());
        }
    }
    let validation = first + 10_000;
    let test = first + 20_000;
    let screen = Validation::new(task, validation)?;
    let (selected, direct) = screen.check(source)?;
    let (checked, refined) = screen.check(&local)?;
    let choice = selection::select(original, &direct, &refined)?;
    let winner = choice.mean;
    if matches!(
        report.panel,
        Panel::Oracle | Panel::Confirmation | Panel::Attribution { .. } | Panel::Estimate { .. }
    ) {
        // Construct the scoring model after the recommendation is final.
        let scorer = model()?;
        let uniform = scorer.value(None)?;
        let initial = scorer.value(Some(source))? - uniform;
        let adapted = scorer.value(Some(&local))? - uniform;
        if matches!(report.panel, Panel::Attribution { .. }) {
            let (skill, change) = match winner {
                "source" if initial < 0. => (source, initial),
                "observed" if adapted < 0. => (&local, adapted),
                _ => return Ok(()),
            };
            let predictions = fit
                .as_ref()
                .filter(|m| m.missing().next().is_none())
                .map(|m| estimate::predict(source, &samples, m))
                .transpose()?;
            for ((key, action), effect) in scorer.effects(skill, change)? {
                let commands = samples.branches(key);
                let n = commands
                    .and_then(|row| row.get(&action))
                    .map_or(0, BranchSamples::visits);
                let min = commands
                    .and_then(|row| row.values().map(BranchSamples::visits).min())
                    .unwrap_or(0);
                let estimated = samples
                    .advantage(key, action)?
                    .map_or_else(|| "NA".to_owned(), |v| v.to_string());
                write!(
                    report.out,
                    "{name},{first},{winner},{change},{key},{action},{n},{min},{estimated},{},{},{},{}",
                    effect.minimum, effect.maximum, effect.visits, effect.contribution
                )?;
                if let Some(trained) = &fit {
                    let value = predictions
                        .as_ref()
                        .and_then(|p| p.get(&(key, action)))
                        .map_or_else(|| "NA".to_owned(), f64::to_string);
                    write!(
                        report.out,
                        ",{},{},{}",
                        trained.visits(key, action),
                        value,
                        effect.full_horizon
                    )?;
                }
                writeln!(report.out)?;
            }
            return Ok(());
        }
        return choice.report(name, first, uniform, initial, adapted, report);
    }
    let reference = (0..EVALUATIONS)
        .map(|i| rollout(task, source, None, test + i as u64))
        .collect::<Result<Vec<_>>>()?;
    for (label, candidate, evidence) in [
        ("uniform", None, None),
        ("source", Some(source), direct.first()),
        ("validated", Some(&selected), direct.first()),
        ("observed", Some(&local), refined.first()),
        ("both", Some(&checked), refined.first()),
    ] {
        let mut rewards = Vec::with_capacity(EVALUATIONS);
        let mut scores = Vec::with_capacity(EVALUATIONS);
        let mut changes = Vec::with_capacity(EVALUATIONS);
        let mut steps = 0;
        let mut decisions = 0;
        let mut won = 0;
        let mut lost = 0;
        for (i, baseline) in reference.iter().enumerate() {
            let row = if let Some(skills) = candidate {
                rollout(task, skills, Some(original), test + i as u64)?
            } else {
                *baseline
            };
            rewards.push(row.raw);
            scores.push(row.value);
            let gain = row.value - baseline.value;
            let tol = 64. * f64::EPSILON * (1. + row.value.abs() + baseline.value.abs());
            won += usize::from(gain > tol);
            lost += usize::from(gain < -tol);
            changes.push(gain);
            steps += row.steps;
            decisions += row.decisions;
        }
        let raw = Branch::from_returns((), &rewards)?.value;
        let value = Branch::from_returns((), &scores)?.value;
        let (delta, se) = paired::estimate(&changes);
        let starts = candidate
            .into_iter()
            .flat_map(|c| c.entries())
            .map(|p| p.starts.len())
            .sum::<usize>();
        let (gain, error) = evidence
            .filter(|_| starts > 0)
            .map_or((0., 0.), |e| (e.branch.value, e.se));
        writeln!(
            report.out,
            "{name},{label},{winner},{first},{validation},{test},{EPISODES},{},{EVALUATIONS},{starts},{raw},{value},{delta},{se},{won},{lost},{steps},{decisions},{gain},{error}",
            samples.steps
        )?;
    }
    Ok(())
}

#[derive(Clone, Copy)]
pub(super) enum Panel {
    Clock { held: bool, timing: bool },
    Continuation { held: bool, timing: bool },
    Development,
    HeldOut,
    Refits,
    Oracle,
    Confirmation,
    Attribution { model: bool },
    Estimate { model: bool, timing: bool },
}

pub(super) fn run(source: &Skills<usize>, panel: Panel) -> Result<()> {
    write(
        source,
        &mut Report {
            panel,
            include: &|_, _| true,
            out: &mut std::io::stdout().lock(),
        },
    )
}

fn write(source: &Skills<usize>, report: &mut Report<'_>) -> Result<()> {
    if source.entries().len() != 1 {
        return Err("this transfer comparison requires one source skill".into());
    }
    if matches!(report.panel, Panel::Estimate { .. }) {
        write!(report.out, "training_steps,outcomes,missing,starts,")?;
    }
    match report.panel {
        Panel::Clock { timing, .. } => countdown::header(report.out, timing, false),
        Panel::Continuation { timing, .. } => countdown::header(report.out, timing, true),
        Panel::Oracle => writeln!(
            report.out,
            "task,collection_seed,selected_policy,uniform,source_delta,observed_delta,selected_delta"
        ),
        Panel::Estimate { timing: true, .. } => writeln!(report.out, "task,collection_seed,fit_ns"),
        Panel::Confirmation | Panel::Estimate { timing: false, .. } => writeln!(
            report.out,
            "task,collection_seed,selected_policy,uniform,source_delta,observed_delta,selected_delta,lower,lower_delta,proposal,split,split_delta,source_mean,source_se,source_first,source_second,observed_mean,observed_se,observed_first,observed_second"
        ),
        Panel::Attribution { model } => writeln!(
            report.out,
            "task,collection_seed,selected_policy,selected_delta,key,command,samples,minimum_samples,estimated_advantage,minimum_advantage,maximum_advantage,discounted_uses,contribution{}",
            if model {
                ",model_samples,model_advantage,full_horizon_advantage"
            } else {
                ""
            }
        ),
        _ => writeln!(
            report.out,
            "task,policy,selected_policy,collection_seed,validation_seed,test_seed,training_episodes,training_steps,test_episodes,starts,raw_reward,discounted_reward,delta,se,wins,losses,steps,decisions,validation_delta,validation_se"
        ),
    }?;
    let panels = match report.panel {
        Panel::Clock { held: false, .. } => 29..37,
        Panel::Clock { held: true, .. } | Panel::Continuation { held: false, .. } => 85..93,
        Panel::Continuation { held: true, .. } => 93..101,
        Panel::Development => 11..12,
        Panel::HeldOut => 12..13,
        Panel::Refits => 13..21,
        Panel::Oracle => 11..21,
        Panel::Confirmation => 21..29,
        Panel::Attribution { model: false } => 11..29,
        Panel::Estimate { .. } | Panel::Attribution { model: true } => 29..37,
    };
    for index in panels {
        measure(source, index * 100_000, index != 11, report)?;
    }
    Ok(())
}

fn measure(source: &Skills<usize>, first: u64, held: bool, report: &mut Report<'_>) -> Result<()> {
    for (kind, p, cliff) in [
        ("dry", 1., CliffWalking::default()),
        ("slippery", 0.9, CliffWalking::slippery()),
    ] {
        let mut targets = vec![("open", CORRIDOR), ("middle", HAZARD)];
        if held {
            // Previously unseen obstacle locations use the same collection and evaluation protocols.
            targets.extend([("near", "SFHFFFFFFFFG"), ("far", "SFFFFFFFFHFG")]);
        }
        for (layout, row) in targets {
            let task = FrozenLake::new(&[row, LOWER], p, LIMIT)?;
            let model = || Ok(oracle::Audit::new(task.model()?, std::convert::identity));
            compare(
                &format!("{kind}-{layout}"),
                &task,
                source,
                first,
                report,
                row.len() + LOWER.len(),
                model,
            )?;
        }
        let task = cliff
            .clone()
            .map_observation(aligned)
            .map_action(|a: &usize| 3 - *a);
        let model = || Ok(oracle::Audit::new(cliff.model()?, aligned));
        compare(
            &format!("{kind}-cliff"),
            &task,
            source,
            first,
            report,
            // The adapter shifts the largest underlying key by twelve.
            48 + 12,
            model,
        )?;
    }
    Ok(())
}

#[test]
fn repeated_keys_do_not_create_artificial_action_coverage() -> Result<()> {
    use arbolearn::rl::Step;
    let view = || View::new(0, [0, 1]);
    let row = |action, next| Transition {
        observation: view(),
        action,
        next,
        info: Behavior { probability: 0.5 },
    };
    let mut samples = FirstVisits::default();
    samples.add(&[
        row(0, Step::new(view(), 0.)),
        row(1, Step::terminal(View::new(1, []), 1.)),
    ])?;
    assert_eq!(samples.advantage(0, 0)?, None);
    let branches = samples.branches(0).ok_or("missing state")?;
    assert_eq!(branches.get(&0).ok_or("missing command")?.visits(), 1);
    assert_eq!(branches.get(&1).ok_or("missing control")?.visits(), 0);
    samples.add(&[row(1, Step::terminal(View::new(1, []), 0.))])?;
    assert_eq!(samples.advantage(0, 0)?, Some(GAMMA * 0.5));
    assert_eq!(samples.advantage(0, 1)?, Some(-GAMMA * 0.5));
    assert_eq!(samples.advantage(0, 2)?, None);
    assert_eq!(samples.advantage(1, 0)?, None);
    // Repeated keys still have to describe the same legal menu.
    let mut changed = row(0, Step::terminal(View::new(1, []), 0.));
    changed.observation = View::new(0, [0, 2]);
    assert!(
        samples
            .add(&[row(0, Step::new(view(), 0.)), changed])
            .is_err()
    );
    Ok(())
}

#[test]
fn first_visit_means_preserve_ties_across_sample_and_menu_orders() -> Result<()> {
    use arbolearn::rl::Step;
    let mut samples = FirstVisits::default();
    for (action, returns) in [
        (0, [f64::MAX, 1., -f64::MAX]),
        (1, [-f64::MAX, f64::MAX, 1.]),
    ] {
        for reward in returns {
            samples.add(&[Transition {
                observation: View::new(0, [action, 1 - action]),
                action,
                next: Step::terminal(View::new(1, []), reward),
                info: Behavior { probability: 0.5 },
            }])?;
        }
        let branch = samples.branches(0).and_then(|row| row.get(&action));
        assert_eq!(
            branch.ok_or("missing branch")?.branch(action)?,
            Branch::from_returns(action, &returns)?
        );
    }
    assert_eq!(samples.advantage(0, 0)?, Some(0.));
    assert_eq!(samples.advantage(0, 1)?, Some(0.));
    Ok(())
}
