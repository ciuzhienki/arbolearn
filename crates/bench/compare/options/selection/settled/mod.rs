//! Preserve a complete held-sample decision without simulating every skill.

use super::{
    Demonstration, EnvExt, Estimate, Mdp, Menu, Result, Skills, Target, View, labels, oracle,
    present, rollout, tasks,
};
use crate::adapt::Score;
use arbolearn::rl::options::Controller;
use decide::{Limits, select};
use std::cell::Cell;

mod audit;
mod decide;

struct Visit {
    seed: u64,
    fallback: Score,
    entry: Option<usize>,
    observed: Option<Score>,
}

struct Arm<'a> {
    name: char,
    candidate: &'a Skills<usize>,
    visits: Vec<Visit>,
}

fn baseline(
    task: &impl Target,
    empty: &Skills<usize>,
    candidate: &Skills<usize>,
    seed: u64,
) -> Result<Visit> {
    // Inspect U, including masks, without ever inserting an option into its action menu.
    let entry = &Cell::new(None);
    let mut index = 0;
    let mut offered = Vec::new();
    let monitor = task.clone().map_observation(move |view| {
        if entry.get().is_none() {
            candidate.offer(&view, &mut offered);
            if !offered.is_empty() {
                entry.set(Some(index));
            }
        }
        index += 1;
        view
    });
    let fallback = rollout(&monitor, empty, None, seed)?;
    // The observation returned by the final step is no longer a decision.
    let entry = entry.get().filter(|&t| t < fallback.steps);
    Ok(Visit {
        seed,
        fallback,
        entry,
        observed: None,
    })
}

#[derive(Clone, Copy)]
enum Mode {
    Pair,
    PairSkip,
    Conditional,
    Certified,
}

impl Visit {
    fn limits(&self, mode: Mode, (lo, hi): Limits) -> Limits {
        match mode {
            Mode::Pair | Mode::PairSkip => (lo - hi, hi - lo),
            Mode::Certified if self.entry.is_none() => (0., 0.),
            Mode::Conditional | Mode::Certified => {
                (lo - self.fallback.value, hi - self.fallback.value)
            }
        }
    }
}

#[derive(Default)]
struct Charge {
    calls: usize,
    work: usize,
}

impl Charge {
    fn pay(&mut self, score: Score) {
        self.calls += 1;
        self.work += score.steps;
    }
}

// The live call has no reference outcomes. Replays charge the same primitive steps and use only the observations requested by that policy.
fn run(
    arms: &mut [Arm<'_>],
    limits: Limits,
    mode: Mode,
    reverse: bool,
    task: Option<&impl Target>,
) -> Result<(usize, Charge)> {
    let mut paid = Charge::default();
    let mut declarations = Vec::new();
    let paired = matches!(mode, Mode::Pair | Mode::PairSkip);
    for arm in arms.iter() {
        let mut row = Vec::new();
        for visit in &arm.visits {
            if !paired {
                paid.pay(visit.fallback);
            }
            row.push(visit.limits(mode, limits));
        }
        if reverse {
            row.reverse();
        }
        declarations.push(row);
    }
    let pick = select(&declarations, |i, t| {
        let arm = arms.get_mut(i).ok_or("arm")?;
        let index = if reverse { arm.visits.len() - 1 - t } else { t };
        let visit = arm.visits.get_mut(index).ok_or("missing visit")?;
        if paired {
            paid.pay(visit.fallback);
        }
        if matches!(mode, Mode::PairSkip) && visit.entry.is_none() {
            return Ok(0.);
        }
        if let Some(environment) = task {
            assert!(visit.observed.is_none());
            visit.observed = Some(rollout(environment, arm.candidate, Some(4), visit.seed)?);
        }
        let observation = visit.observed.ok_or("missing evaluation")?;
        paid.pay(observation);
        Ok(observation.value - visit.fallback.value)
    })?;
    Ok((pick, paid))
}

fn support(name: &str) -> Limits {
    if name.ends_with("cliff") {
        (-3000., 0.)
    } else if name == "harvest" {
        (0., 30.)
    } else {
        (0., 1.)
    }
}

pub(super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    demos: &[Demonstration<usize>],
    menu: &Menu,
) -> Result<()> {
    let first = block * 100_000 + 40_000;
    let seeds = (first..first + 256).collect::<Vec<_>>();
    let mut groups = seeds.chunks(if menu.width() == 2 { 128 } else { 256 });
    let mut arms = Vec::new();
    for (id, lib) in [('o', &menu.o), ('k', &menu.k)] {
        if present(lib) {
            let visits = groups
                .next()
                .ok_or("missing seeds")?
                .iter()
                .map(|&seed| baseline(task, &menu.empty, lib, seed))
                .collect::<Result<_>>()?;
            arms.push(Arm {
                name: id,
                candidate: lib,
                visits,
            });
        }
    }
    let limits = support(name);
    let (pick, live) = run(&mut arms, limits, Mode::Certified, false, Some(task))?;
    let choice = std::iter::once('u')
        .chain(arms.iter().map(|a| a.name))
        .nth(pick)
        .ok_or("pick")?;
    // The full, original selector has not run at the freeze point.
    let reference = audit::reference(task, demos, &seeds, menu, limits, &mut arms)?;
    assert_eq!(choice, reference);
    let mut full = Charge::default();
    let mut skip = Charge::default();
    let (mut empty, mut late) = (0, 0);
    let (mut o, mut k) = (0., 0.);
    for arm in &arms {
        let mut gains = Vec::new();
        for v in &arm.visits {
            let candidate = v.observed.ok_or("missing reference")?;
            full.pay(v.fallback);
            full.pay(candidate);
            skip.pay(v.fallback);
            if let Some(entry) = v.entry {
                late += usize::from(entry > 0);
                skip.pay(candidate);
            } else {
                empty += 1;
            }
            gains.push(candidate.value - v.fallback.value);
        }
        let score = Estimate::from_returns((), &gains)?.value;
        if arm.name == 'o' {
            o = score;
        } else {
            k = score;
        }
    }
    let mut figures = Vec::new();
    for (mode, reverse) in [
        (Mode::Pair, false),
        (Mode::PairSkip, false),
        (Mode::Conditional, false),
        (Mode::Certified, false),
        (Mode::Certified, true),
    ] {
        let (other, cost) = replay(task, &mut arms, limits, mode, reverse)?;
        assert_eq!(other, pick);
        if matches!(mode, Mode::Certified) && !reverse {
            assert_eq!((cost.calls, cost.work), (live.calls, live.work));
        }
        figures.push(format!("{},{}", cost.calls, cost.work));
    }
    let scorer = oracle::Audit::new(model.clone(), project);
    let u_j = scorer.value(None)?;
    let o_j = scorer.value(Some(&menu.o))?;
    let k_j = scorer.value(Some(&menu.k))?;
    let l = labels(&menu.o, model.states())?;
    let r = labels(&menu.k, model.states())?;
    let base = arms
        .iter()
        .flat_map(|a| &a.visits)
        .map(|v| v.fallback.steps)
        .sum::<usize>();
    println!(
        "{name},{block},{l},{r},{u_j},{o_j},{k_j},{o},{k},{choice},{empty},{late},{base},{},{},{},{},{}",
        full.calls,
        full.work,
        skip.calls,
        skip.work,
        figures.join(",")
    );
    Ok(())
}

fn replay<T: Target>(
    _: &T,
    arms: &mut [Arm<'_>],
    limits: Limits,
    mode: Mode,
    reverse: bool,
) -> Result<(usize, Charge)> {
    run(arms, limits, mode, reverse, None::<&T>)
}

fn panel(blocks: std::ops::RangeInclusive<u64>) -> Result<()> {
    println!(
        "\ntask,block,o,k,u_j,o_j,k_j,o_mean,k_mean,pick,absent,late,baseline,full_calls,full_work,skip_calls,skip_work,pair_calls,pair_work,early_calls,early_work,known_calls,known_work,cert_calls,cert_work,reverse_calls,reverse_work"
    );
    tasks(blocks, true)
}

#[test]
#[ignore = "independent smoke"]
fn smoke() -> Result<()> {
    panel(799..=799)
}
#[test]
#[ignore = "first fixed-sample certificate panel"]
fn first() -> Result<()> {
    panel(801..=832)
}
#[test]
#[ignore = "second fixed-sample certificate panel"]
fn second() -> Result<()> {
    panel(833..=864)
}
