//! Compare disjoint and shared skill validation under physical step caps.

use super::{
    CORRIDOR, CliffWalking, Demonstration, EnvExt, Estimate, FiniteModel, FrozenLake, GAMMA,
    HAZARD, LIMIT, LOWER, Mdp, Measured, Noise, Planner, Result, Skills, Target, VISITS, View,
    collect, labels, oracle, project_hidden, rollout, round_trip, uniform,
};
use arbolearn::root::{BranchSamples, Reservation, masked_argmax};
use std::{num::NonZeroU64, ops::RangeInclusive};

#[path = "handoff/mod.rs"]
mod handoff;
#[path = "settled/mod.rs"]
mod settled;

const CAPS: [usize; 2] = [1536, 6144];

#[derive(Clone, Copy)]
enum Study {
    Sharing,
    Certificates,
    Handoff,
    Forks,
    Decomposition,
    Tail,
    Timing,
}

fn validation_seed(block: u64, index: usize) -> u64 {
    block * 100_000 + 10_000 + 2 * index as u64
}

// An empty menu has no round to reserve.
fn charge_round(remaining: &mut u64, quote: usize) -> Option<Reservation<'_>> {
    Reservation::charge(remaining, NonZeroU64::new(quote as u64)?)
}

fn settle_round(order: Reservation<'_>, steps: usize) -> Result<()> {
    let used = NonZeroU64::new(steps as u64).ok_or("zero work")?;
    order.settle(used).ok_or("round exceeded quote")?;
    Ok(())
}

fn present(library: &Skills<usize>) -> bool {
    !library.entries().is_empty()
}

struct Menu {
    empty: Skills<usize>,
    o: Skills<usize>,
    k: Skills<usize>,
}

#[derive(Default)]
struct Round {
    steps: usize,
    decisions: usize,
    baseline: f64,
    o: f64,
    k: f64,
}

impl Menu {
    fn fit(paths: &[Demonstration<usize>]) -> Result<Self> {
        let [empty, o, k] = Skills::discovery_menu(paths, &[4])?;
        Ok(Self { empty, o, k })
    }

    fn width(&self) -> usize {
        usize::from(present(&self.o)) + usize::from(present(&self.k))
    }

    fn quote(&self, shared: bool) -> usize {
        match self.width() {
            0 => 0,
            1 => 2 * LIMIT,
            _ if shared => 3 * LIMIT,
            _ => 4 * LIMIT,
        }
    }

    fn draw(&self, task: &impl Target, block: u64, index: usize, shared: bool) -> Result<Round> {
        let first = validation_seed(block, index);
        let mut row = Round::default();
        let mut run = |library: &Skills<usize>, seed| -> Result<f64> {
            let episode = rollout(task, library, present(library).then_some(4), seed)?;
            row.steps += episode.steps;
            row.decisions += episode.decisions;
            Ok(episode.value)
        };
        let base = run(&self.empty, first)?;
        row.baseline = base;
        if self.width() == 2 && !shared {
            let second = first + 1;
            let other = run(&self.empty, second)?;
            let (a, b) = if block.is_multiple_of(2) {
                ((second, other), (first, base))
            } else {
                ((first, base), (second, other))
            };
            row.o = run(&self.o, a.0)? - a.1;
            row.k = run(&self.k, b.0)? - b.1;
        } else {
            if present(&self.o) {
                row.o = run(&self.o, first)? - base;
            }
            if present(&self.k) {
                row.k = run(&self.k, first)? - base;
            }
        }
        Ok(row)
    }

    fn stream(&self, task: &impl Target, block: u64, shared: bool) -> Result<Vec<Round>> {
        let upper = CAPS.into_iter().max().ok_or("missing cap")?;
        let quote = self.quote(shared);
        let mut remaining = upper as u64;
        let mut rows = Vec::new();
        while let Some(order) = charge_round(&mut remaining, quote) {
            let row = self.draw(task, block, rows.len(), shared)?;
            settle_round(order, row.steps)?;
            rows.push(row);
        }
        assert_eq!(
            upper - remaining as usize,
            rows.iter().map(|r| r.steps).sum::<usize>()
        );
        Ok(rows)
    }

    // Each prefix reuses the fitted menu. An absent arm has zero gain and loses to the fallback at slot zero, even when no round was affordable.
    fn scores(rows: &[Round]) -> Result<[f64; 3]> {
        let mut scores = [0.; 3];
        if !rows.is_empty() {
            let mut original = BranchSamples::new();
            let mut route = BranchSamples::new();
            for row in rows {
                original.observe(row.o)?;
                route.observe(row.k)?;
            }
            scores[1] = original.branch(())?.value;
            scores[2] = route.branch(())?.value;
        }
        Ok(scores)
    }

    fn decide(&self, rows: &[Round]) -> Result<String> {
        let scores = Self::scores(rows)?;
        let [_, o, k] = scores;
        let legal = [true, present(&self.o), present(&self.k)];
        let (winner, _) = masked_argmax(&scores, None, Some(&legal))?;
        let pick = ['u', 'o', 'k'][winner];
        let n = rows.len();
        let steps = rows.iter().map(|r| r.steps).sum::<usize>();
        let decisions = rows.iter().map(|r| r.decisions).sum::<usize>();
        Ok(format!("{n},{steps},{decisions},{o},{k},{pick}"))
    }
}

fn prefix(data: &[Round], mut budget: usize, quote: usize) -> Result<&[Round]> {
    let mut n = 0;
    for r in data {
        if budget < quote {
            break;
        }
        assert!(r.steps <= quote);
        budget -= r.steps;
        n += 1;
    }
    assert!(quote == 0 || budget < quote);
    data.get(..n).ok_or_else(|| "missing paid rounds".into())
}

fn task(
    name: &str,
    source: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    blocks: RangeInclusive<u64>,
    study: Study,
) -> Result<()> {
    let base = uniform(model)?;
    let critic = model.value_iteration(GAMMA, 1e-9, 2048)?;
    let graph = FiniteModel::new(model, GAMMA, Some(&critic.values))?.center_chance()?;
    let task = source.clone().map_observation(project);
    for block in blocks {
        let mut planner = Planner::new(Measured::new(&graph), VISITS);
        planner.spec.noise = Noise::Zero;
        let demos = collect(source, block * 100_000, project, base, planner.recurrent())?;
        if matches!(study, Study::Timing) {
            handoff::reuse::timing::trial(name, block, &task, &demos)?;
            continue;
        }
        if matches!(study, Study::Forks) {
            handoff::reuse::trial(name, block, &task, model, project, &demos)?;
            continue;
        }
        if matches!(study, Study::Tail) {
            handoff::reuse::tail::trial(name, block, &task, model, project, &demos)?;
            continue;
        }
        if matches!(study, Study::Decomposition) {
            handoff::reuse::decomposition::trial(name, block, &task, model, project, &demos)?;
            continue;
        }
        if matches!(study, Study::Handoff) {
            handoff::trial(
                name,
                block,
                &task,
                model,
                project,
                &demos,
                planner.evaluator.counts(),
            )?;
            continue;
        }
        let menu = Menu::fit(&demos)?;
        if matches!(study, Study::Certificates) {
            settled::trial(name, block, &task, model, project, &demos, &menu)?;
            continue;
        }
        let split = menu.stream(&task, block, false)?;
        let shared = menu.stream(&task, block, true)?;
        let mut reports = Vec::new();
        for cap in CAPS {
            let loose = menu.quote(false);
            let fixed = cap.checked_div(loose).unwrap_or(0);
            let d = prefix(&split, cap, loose)?;
            let c = prefix(&shared, cap, menu.quote(true))?;
            let l = prefix(&shared, cap, loose)?;
            let fd = d.get(..fixed).ok_or("short disjoint stream")?;
            let fc = c.get(..fixed).ok_or("short shared stream")?;
            let mut cells = vec![cap.to_string()];
            for data in [d, fd, fc, l, c] {
                cells.push(menu.decide(data)?);
            }
            reports.push(cells.join(","));
        }
        // All choices frozen. Score each possible policy once.
        let audit = oracle::Audit::new(model.clone(), project);
        let u = audit.value(None)?;
        let o = audit.value(Some(&menu.o))?;
        let k = audit.value(Some(&menu.k))?;
        let n = planner.evaluator.counts();
        let width = model.states();
        let left = labels(&menu.o, width)?;
        let right = labels(&menu.k, width)?;
        for report in reports {
            println!(
                "{name},{block},{},{},{left},{right},{u},{o},{k},{report}",
                n.initial_rows, n.recurrent_rows
            );
        }
    }
    Ok(())
}

fn panel(blocks: RangeInclusive<u64>) -> Result<()> {
    let mut fields = String::from("task,block,steps,rows,o,k,u_j,o_j,k_j,cap");
    for arm in ["d", "fd", "fc", "l", "c"] {
        for metric in ["n", "work", "decisions", "o", "k", "pick"] {
            fields.push_str(&format!(",{arm}_{metric}"));
        }
    }
    println!("\n{fields}");
    tasks(blocks, false)
}

fn tasks(blocks: RangeInclusive<u64>, certify: bool) -> Result<()> {
    run(
        blocks,
        if certify {
            Study::Certificates
        } else {
            Study::Sharing
        },
    )
}

fn run(blocks: RangeInclusive<u64>, study: Study) -> Result<()> {
    let identity = std::convert::identity;
    if matches!(
        study,
        Study::Handoff | Study::Forks | Study::Decomposition | Study::Tail | Study::Timing
    ) {
        let dry = FrozenLake::dry();
        task(
            "dry-standard",
            &dry,
            &dry.model()?,
            identity,
            blocks.clone(),
            study,
        )?;
        let key = round_trip(false)?;
        task("key-visible", &key, &key, identity, blocks.clone(), study)?;
    }
    for (name, source) in [
        ("slippery-standard", FrozenLake::default()),
        ("slippery-large", FrozenLake::large()),
        (
            "moderate-open",
            FrozenLake::new(&[CORRIDOR, LOWER], 0.9, LIMIT)?,
        ),
        (
            "moderate-middle",
            FrozenLake::new(&[HAZARD, LOWER], 0.9, LIMIT)?,
        ),
    ] {
        task(
            name,
            &source,
            &source.model()?,
            identity,
            blocks.clone(),
            study,
        )?;
    }
    for (name, source) in [
        ("dry-cliff", CliffWalking::default()),
        ("slippery-cliff", CliffWalking::slippery()),
    ] {
        task(
            name,
            &source,
            &source.model()?,
            identity,
            blocks.clone(),
            study,
        )?;
    }
    let key = round_trip(false)?;
    task(
        "key-hidden",
        &key,
        &key,
        project_hidden,
        blocks.clone(),
        study,
    )?;
    let harvest = round_trip(true)?;
    task("harvest", &harvest, &harvest, identity, blocks, study)?;
    Ok(())
}

#[test]
#[ignore = "held separately from both panels"]
fn smoke() -> Result<()> {
    panel(499..=499)
}

#[test]
#[ignore = "first validation budget panel"]
fn first() -> Result<()> {
    panel(501..=564)
}

#[test]
#[ignore = "second validation budget panel"]
fn second() -> Result<()> {
    panel(565..=628)
}
