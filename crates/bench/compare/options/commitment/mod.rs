//! Separate adding a branch, predicting a skill and committing to execution.

use super::{
    CORRIDOR, CliffWalking, EPISODES, Empirical, EnvExt, FirstVisits, FrozenLake, GAMMA, HAZARD,
    LIMIT, LOWER, Result, Skills, Target, View, aligned, oracle,
};
use crate::VISITS;
use arbolearn::{
    rl::{
        Policy,
        mdp::{Branch, Mdp},
        planning::{FiniteModel, InferenceCounts, Measured, Planner},
    },
    rng::Rng,
    search::Noise,
};
use std::fmt::Write;

mod aliases;
mod model;
mod score;
mod tests;

struct Plan {
    choices: Vec<Option<usize>>,
    counts: InferenceCounts,
}

impl Plan {
    fn fit(mdp: &Mdp, estimates: &[f64], seed: u64) -> Result<Self> {
        let graph = FiniteModel::new(mdp, GAMMA, Some(estimates))?;
        let mut search = Planner::new(Measured::new(graph), VISITS);
        search.spec.noise = Noise::Zero;
        let mut choices = Vec::new();
        for state in 0..mdp.states() {
            let legal = mdp.legal(state).ok_or("missing search root")?;
            if legal.is_empty() {
                choices.push(None);
                continue;
            }
            let mut rng = Rng::new(seed + 50_000 + state as u64);
            let choice = search.recurrent().act(&View::new(state, legal), &mut rng)?;
            assert!(legal.contains(&choice.action));
            choices.push(Some(choice.action));
        }
        let counts = search.evaluator.counts();
        assert_eq!(counts.initial_rows, choices.iter().flatten().count());
        Ok(Self { choices, counts })
    }

    fn slot(&self, key: usize) -> Result<usize> {
        self.choices
            .get(key)
            .copied()
            .flatten()
            .ok_or_else(|| "unobserved key".into())
    }

    fn labels(&self) -> Result<String> {
        self.choices
            .iter()
            .map(|&a| match a {
                Some(k) => char::from_digit(k as u32, 10).ok_or_else(|| "invalid label".into()),
                None => Ok('x'),
            })
            .collect()
    }
}

struct Study {
    skill: Skills<usize>,
    aliases: bool,
}

fn case(
    name: &str,
    block: u64,
    study: &Study,
    task: &impl Target,
    states: usize,
    ground_truth: impl FnOnce() -> Result<Mdp>,
    project: fn(View) -> View,
) -> Result<()> {
    let first = block * 100_000;
    let mut base = Empirical::new(states, 4)?;
    let log = FirstVisits::collect(task, first, Some(&mut base))?;
    if let Some(pair) = base.missing().next() {
        return Err(format!("unseen legal pair {pair:?}").into());
    }
    let fit = base.snapshot(log.start.ok_or("no start")?)?;
    let source = &study.skill;
    let graphs = model::graphs(&fit, source)?;
    if study.aliases {
        let panel = aliases::freeze(&fit, &graphs, block)?;
        let row = format!(
            "{name},{block},{first},{EPISODES},{},{}",
            log.steps,
            base.outcome_count()
        );
        return panel.report(&row, source, &ground_truth()?, project);
    }
    let error = graphs.check(source)?;
    let p = Plan::fit(&graphs.primitive, &graphs.values, first)?;
    let x = Plan::fit(&graphs.alias, &graphs.values, first)?;
    let a = Plan::fit(&graphs.full, &graphs.values, first)?;
    assert_eq!(p.counts.initial_rows, x.counts.initial_rows);
    assert_eq!(p.counts.initial_rows, a.counts.initial_rows);
    let mut row = format!(
        "{name},{block},{first},{EPISODES},{},{},{},{},{},{error},{},{}",
        log.steps,
        base.outcome_count(),
        graphs.updates,
        graphs.starts,
        graphs.endpoints,
        p.counts.initial_rows,
        VISITS,
    );
    for plan in [&p, &x, &a] {
        write!(row, ",{},{}", plan.counts.recurrent_rows, plan.labels()?)?;
    }

    // No exact law, evaluation score or test trajectory enters a search.
    let truth = ground_truth()?;
    for (plan, commit) in [(&p, false), (&x, false), (&a, false), (&a, true)] {
        let frozen = score::Frozen {
            skill: source,
            plan,
            commit,
        };
        let s = frozen.exact(&truth, project)?;
        let checked = frozen.check(task, first + 90_000)?;
        write!(
            row,
            ",{},{},{},{},{},{checked}",
            s.value, s.raw, s.steps, s.decisions, s.selections
        )?;
    }
    println!("{row}");
    Ok(())
}

fn study(blocks: std::ops::RangeInclusive<u64>, smoke: bool, aliases: bool) -> Result<()> {
    let (skill, paths, counts) = crate::discover()?;
    let source = Study { skill, aliases };
    println!(
        "\nsource,{paths},{},{}",
        counts.initial_rows, counts.recurrent_rows
    );
    if aliases {
        aliases::header();
    } else {
        println!(concat!(
            "task,block,first,episodes,steps,outcomes,updates,starts,endpoints,error,roots,visits,",
            "p_rows,p_moves,x_rows,x_moves,a_rows,a_moves,",
            "p_j,p_raw,p_steps,p_decisions,p_slots,p_check,",
            "x_j,x_raw,x_steps,x_decisions,x_slots,x_check,",
            "f_j,f_raw,f_steps,f_decisions,f_slots,f_check,",
            "a_j,a_raw,a_steps,a_decisions,a_slots,a_check"
        ));
    }
    for block in blocks {
        for (kind, p, cliff) in [
            ("dry", 1., CliffWalking::default()),
            ("slippery", 0.9, CliffWalking::slippery()),
        ] {
            for (layout, row) in [
                ("open", CORRIDOR),
                ("middle", HAZARD),
                ("near", "SFHFFFFFFFFG"),
                ("far", "SFFFFFFFFHFG"),
            ] {
                if smoke && (kind != "dry" || layout != "near") {
                    continue;
                }
                let target = FrozenLake::new(&[row, LOWER], p, LIMIT)?;
                let name = format!("{kind}-{layout}");
                case(
                    &name,
                    block,
                    &source,
                    &target,
                    row.len() + LOWER.len(),
                    || Ok(target.model()?),
                    std::convert::identity,
                )
                .map_err(|e| format!("{name} block {block}: {e}"))?;
            }
            if smoke && kind != "slippery" {
                continue;
            }
            let target = cliff
                .clone()
                .map_observation(aligned)
                .map_action(|a: &usize| 3 - *a);
            let name = format!("{kind}-cliff");
            case(
                &name,
                block,
                &source,
                &target,
                48 + 12,
                || Ok(cliff.model()?),
                aligned,
            )
            .map_err(|e| format!("{name} block {block}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
#[ignore = "two independent target fits outside both panels"]
fn smoke() -> Result<()> {
    study(219..=219, true, false)
}

#[test]
#[ignore = "first eight paired blocks across all ten tasks"]
fn first() -> Result<()> {
    study(201..=208, false, false)
}

#[test]
#[ignore = "repeat without changing the protocol"]
fn second() -> Result<()> {
    study(209..=216, false, false)
}
