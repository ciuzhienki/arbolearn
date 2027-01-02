use super::super::{GAMMA, round_trip};
use super::{
    Combined, Demonstration, LIMIT, Menu, Result, Skills, Validation, coverage, oracle, prioritized,
};
use std::convert::identity;

fn library(id: usize, steps: &[(usize, usize)], end: usize) -> Result<Skills<usize>> {
    let path = Demonstration {
        steps: steps.to_vec(),
        end,
        gain: 1.,
    };
    let library = Skills::discover(&[path.clone(), path], [id])?;
    assert_eq!(library.entries().len(), 1);
    Ok(library)
}

#[test]
fn the_second_skill_finishes_before_the_first_can_take_over() -> Result<()> {
    let task = round_trip(false)?;
    // On this target the transferred command at key 1 would end the
    // episode. The second skill is still running there. It reaches key 2
    // before the first gets control and completes the sequence.
    let first = library(4, &[(1, 1), (2, 1), (3, 0), (4, 0)], 5)?;
    let second = library(5, &[(0, 0), (1, 0)], 2)?;
    let pair = Combined::new(&first, &second)?;
    let (score, used) = prioritized(&task, pair, &[4, 5], 17)?;
    assert_eq!((score.steps, score.decisions, used), (5, 2, 1));
    let audit = oracle::Audit::new(task, identity);
    let j = audit.prioritized(&[&first, &second])?;
    assert!((j - GAMMA.powi(4)).abs() < 1e-12);
    assert!((j - score.value).abs() < 1e-12);
    Ok(())
}

#[test]
fn identical_initial_commands_can_have_different_continuations() -> Result<()> {
    let task = round_trip(false)?;
    let good = library(4, &[(0, 0), (1, 0), (2, 1), (3, 0), (4, 0)], 5)?;
    let bad = library(5, &[(0, 0), (1, 1)], 5)?;
    let audit = oracle::Audit::new(task.clone(), identity);
    let pair = Combined::new(&good, &bad)?;
    for (ids, order, expected) in [
        ([4, 5], [&good, &bad], GAMMA.powi(4)),
        ([5, 4], [&bad, &good], 0.),
    ] {
        let (score, used) = prioritized(&task, pair.clone(), &ids, 19)?;
        assert_eq!((score.decisions, used), (1, 0));
        assert!((score.value - expected).abs() < 1e-12);
        assert!((audit.prioritized(&order)? - expected).abs() < 1e-12);
    }
    let menu = Menu {
        empty: Skills::discover(&[], [])?,
        o: good,
        k: bad,
    };
    assert_eq!(coverage(&task, identity, &menu)?, [3, 0, 1, 0]);
    Ok(())
}

#[test]
fn a_uniform_action_cannot_activate_a_continuation() -> Result<()> {
    let audit = oracle::Audit::new(round_trip(false)?, identity);
    let absent = library(4, &[(6, 0), (1, 1)], 5)?;
    let uniform = audit.value(None)?;
    assert!(uniform > 0.);
    assert_eq!(audit.prioritized(&[&absent])?, uniform);
    Ok(())
}

#[test]
fn balanced_rounds_reserve_all_five_trajectories_and_refund_short_ones() -> Result<()> {
    let task = round_trip(false)?;
    let menu = Menu {
        empty: Skills::discover(&[], [])?,
        o: library(4, &[(0, 0), (1, 0)], 2)?,
        k: library(4, &[(2, 1), (3, 0), (4, 0)], 5)?,
    };
    let route = library(5, &[(2, 1), (3, 0), (4, 0)], 5)?;
    let mut validation = Validation {
        block: 998,
        pair: Some(Combined::new(&menu.o, &route)?),
        played: Vec::new(),
    };
    let shared = [
        menu.draw(&task, validation.block, 0, true)?,
        menu.draw(&task, validation.block, 1, true)?,
    ];
    let quote = 5 * LIMIT;
    // Both priority orders take the same five primitive steps.
    let second = quote + shared.first().ok_or("missing round")?.steps + 10;
    for (cap, expected) in [(quote - 1, 0), (quote, 1), (second - 1, 1), (second, 2)] {
        let (n, _) = validation.choose(&task, &menu, &shared, cap)?;
        assert_eq!(n, expected);
        assert_eq!(validation.played.len(), expected);
    }
    Ok(())
}
