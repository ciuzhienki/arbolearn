//! Inspect the cost and effect of checking a skill after initiation.

use super::{
    Actor, Controller, EVALUATIONS, EnvExt, Fit, LIMIT, Play, Result, Skills, Target, VALIDATION,
    panel,
    play::{Review, reviewed},
    report::{Summary, difference},
};
use std::cell::RefCell;

const LABELS: [char; 5] = ['p', 'l', 's', 'r', 'f'];

fn traced<C>(
    task: &impl Target,
    controller: C,
    id: usize,
    actor: &Actor,
    seed: u64,
    rule: Review,
) -> Result<(Play, Vec<usize>)>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static> + Clone,
{
    let actions = RefCell::new(Vec::with_capacity(LIMIT));
    let row = {
        let tracked = task.clone().map_action(|&a| {
            actions.borrow_mut().push(a);
            a
        });
        reviewed(&tracked, controller, id, actor, seed, rule)?
    };
    let trace = actions.into_inner();
    assert_eq!(row.score.steps, trace.len());
    Ok((row, trace))
}

pub(super) fn trial<C>(
    name: &str,
    block: u64,
    task: &impl Target,
    fit: &Fit,
    empty: &Skills<usize>,
    skill: C,
    id: usize,
) -> Result<()>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static> + Clone,
{
    let actor = &fit.full;
    let sample = |seed| -> Result<[Play; 5]> {
        let (p, expected) = traced(task, empty, id, actor, seed, Review::None)?;
        let l = reviewed(task, skill.clone(), id, actor, seed, Review::None)?;
        let s = reviewed(task, skill.clone(), id, actor, seed, Review::Second)?;
        let r = reviewed(task, skill.clone(), id, actor, seed, Review::Powers)?;
        let (f, actual) = traced(task, skill.clone(), id, actor, seed, Review::Every)?;
        assert_eq!(actual, expected);
        assert_eq!(f.score.raw, p.score.raw);
        assert_eq!(f.terminated, p.terminated);
        assert_eq!(difference(f, p), 0.);
        assert_eq!(f.score.decisions + f.checks, p.score.steps + f.interrupts);
        assert!(s.checks <= s.starts);
        for candidate in [s, r, f] {
            assert_eq!(candidate.starts == 0, l.starts == 0);
            if candidate.interrupts == 0 {
                candidate.same_path(l);
            }
        }
        Ok([p, l, s, r, f])
    };
    let first = block * 100_000;
    let validation = (first + 10_000..)
        .take(VALIDATION)
        .map(sample)
        .collect::<Result<Vec<_>>>()?;
    let training = summarize(&validation);
    let choice = select(&training)?;
    let test = (first + 20_000..)
        .take(EVALUATIONS)
        .map(sample)
        .collect::<Result<Vec<_>>>()?;
    for ((label, before), after) in LABELS.into_iter().zip(training).zip(summarize(&test)) {
        println!(
            "{name},{block},{},{label},{},{VALIDATION},{},{},{EVALUATIONS},{}",
            fit.steps,
            choice,
            before.gain()?,
            before.costs(true),
            after.report(first, true)?
        );
    }
    Ok(())
}

fn select(validation: &[Summary; 5]) -> Result<char> {
    let [_, l, s, r, _] = validation;
    let mut best = ('p', 0.);
    for (label, report) in [('l', l), ('s', s), ('r', r)] {
        let gain = report.gain()?;
        if gain > best.1 {
            best = (label, gain);
        }
    }
    Ok(best.0)
}

fn summarize(rows: &[[Play; 5]]) -> [Summary; 5] {
    let mut totals: [Summary; 5] = Default::default();
    for &group in rows {
        let [p, l, ..] = group;
        for (total, attempt) in totals.iter_mut().zip(group) {
            total.add(attempt, p, l);
        }
    }
    totals
}

pub(super) fn header() {
    let fields = "steps,decisions,offers,queries,starts,option_steps,active,checks,interrupts";
    let validation = fields.replace(',', ",validation_");
    println!(
        "\ntask,block,train_steps,arm,selected,validation_n,validation_gain,validation_{validation},test_n,raw,j,{fields},failures,timeouts,delta,se,wins,ties,losses,worst_seed,worst_delta,vs_l,vs_l_se,vs_l_wins,vs_l_losses,recovered,forgone"
    );
}

#[test]
#[ignore = "separate review smoke"]
fn smoke() -> Result<()> {
    panel(2099..=2099, true)
}

#[test]
#[ignore = "diagnostic replay on the original fits"]
fn replay() -> Result<()> {
    panel(2001..=2016, true)
}

#[test]
#[ignore = "first held-out review panel"]
fn first() -> Result<()> {
    panel(2101..=2108, true)
}

#[test]
#[ignore = "repeat on fresh blocks"]
fn second() -> Result<()> {
    panel(2109..=2116, true)
}

#[test]
fn validation_ties_keep_the_first_choice_and_exclude_the_control() -> Result<()> {
    let choice = |values: [f64; 5]| {
        let group = values.map(|value| Play {
            score: crate::adapt::Score {
                value,
                ..Default::default()
            },
            ..Default::default()
        });
        select(&summarize(&[group]))
    };
    assert_eq!(choice([1., 1., 1., 1., 2.])?, 'p');
    assert_eq!(choice([1., 2., 2., 2., 3.])?, 'l');
    assert_eq!(choice([1., 1., 2., 2., 3.])?, 's');
    assert_eq!(choice([1., 1., 2., 3., 4.])?, 'r');
    Ok(())
}

#[test]
fn interrupting_a_tied_actor_reuses_the_draw_for_the_same_physical_step() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let task = super::FrozenLake::new(&[super::CORRIDOR], 0.9, LIMIT)?;
    let empty = Skills::discover(&[], [])?;
    let actor = Actor {
        keys: 11,
        best: (0..11).map(|s| (s, vec![0, 2])).collect(),
    };
    let skill = super::Map::Lake(12).local(&source, false);
    let mut interrupts = 0;
    for seed in 0..16 {
        let (p, expected) = traced(&task, &empty, 4, &actor, seed, Review::None)?;
        let (f, actual) = traced(&task, skill.clone(), 4, &actor, seed, Review::Every)?;
        assert_eq!(actual, expected);
        assert_eq!(difference(f, p), 0.);
        assert_eq!(f.score.decisions + f.checks, p.score.steps + f.interrupts);
        interrupts += f.interrupts;
    }
    assert!(interrupts > 0);
    Ok(())
}
