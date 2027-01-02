use super::{
    Actor, CORRIDOR, FrozenLake, GAMMA, HAZARD, LIMIT, LOWER, Map, Result, Skills, door, play,
};
use crate::adapt::{prioritized, rollout};
use arbolearn_envs::CliffWalking;

fn fixed(rows: impl IntoIterator<Item = (usize, usize)>) -> Actor {
    Actor {
        keys: 0,
        best: rows
            .into_iter()
            .map(|(key, action)| (key, vec![action]))
            .collect(),
    }
}

#[test]
fn identity_keeps_the_original_rollout_and_primitive_draws() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let empty = Skills::discover(&[], [])?;
    let task = FrozenLake::new(&[CORRIDOR], 0.9, LIMIT)?;
    for seed in 0..16 {
        let a = rollout(&task, &source, Some(4), seed)?;
        let b = prioritized(&task, Map::Lake(12).local(&source, false), &[4], seed)?.0;
        assert_eq!(
            (a.value, a.raw, a.steps, a.decisions),
            (b.value, b.raw, b.steps, b.decisions)
        );
        let c = rollout(&task, &source, None, seed)?;
        let d = play(&task, &empty, 4, &Actor::default(), seed)?.score;
        assert_eq!((c.value, c.raw, c.steps), (d.value, d.raw, d.steps));
    }
    Ok(())
}

#[test]
fn only_the_local_fallback_distinguishes_two_visits_to_the_door() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let empty = Skills::discover(&[], [])?;
    let task = door()?;
    let full = fixed([(0, 0), (1, 0), (2, 1), (3, 0), (4, 0)]);
    let global = fixed([(9, 2), (10, 2), (11, 0)]);
    let p = play(&task, &empty, 4, &full, 7)?;
    let l = play(&task, Map::Door.local(&source, false), 4, &full, 7)?;
    let w = play(&Map::Door.whole(&task), &source, 4, &global, 7)?;
    assert_eq!((p.score.raw, l.score.raw, w.score.raw), (1., 1., 0.));
    assert_eq!(
        (l.score.steps, l.score.decisions, l.starts, l.option_steps),
        (5, 4, 1, 2)
    );
    assert!((l.score.value - GAMMA.powi(4)).abs() < 1e-12);
    let n = play(&task, Map::Door.local(&source, true), 4, &full, 7)?;
    n.same_path(p);
    Ok(())
}

#[test]
fn the_first_primitive_can_agree_before_a_harmful_commitment() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let task = FrozenLake::new(&[HAZARD, LOWER], 1., LIMIT)?;
    let actor = fixed((0..24).map(|s| {
        (
            s,
            match s {
                4 => 1,
                23 => 3,
                _ => 2,
            },
        )
    }));
    let p = play(&task, &Skills::discover(&[], [])?, 4, &actor, 9)?;
    let l = play(&task, Map::Lake(12).local(&source, false), 4, &actor, 9)?;
    assert_eq!((p.score.raw, l.score.raw), (1., 0.));
    assert_eq!((p.score.steps, l.score.steps, l.starts), (13, 5, 1));
    Ok(())
}

#[test]
fn reversed_cliff_labels_preserve_execution_when_the_outer_policy_is_uniform() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let task = CliffWalking::slippery();
    let whole = Map::Cliff.whole(&task);
    for seed in 0..16 {
        let w = play(&whole, &source, 4, &Actor::default(), seed)?;
        let l = play(
            &task,
            Map::Cliff.local(&source, false),
            4,
            &Actor::default(),
            seed,
        )?;
        w.same_path(l);
    }
    Ok(())
}

#[test]
fn only_a_check_at_the_turn_admits_the_detour_in_time() -> Result<()> {
    use super::play::{Review, reviewed};
    let (source, _, _) = crate::discover()?;
    for (hole, row) in [(2, "SFHFFFFFFFFG"), (4, "SFFFHFFFFFFG"), (5, HAZARD)] {
        let task = FrozenLake::new(&[row, LOWER], 1., LIMIT)?;
        let actor = fixed((0..24).map(|s| {
            (
                s,
                if s + 1 == hole {
                    1
                } else if s == 23 {
                    3
                } else {
                    2
                },
            )
        }));
        for (rule, safe) in [
            (Review::None, false),
            (Review::Second, hole == 2),
            (Review::Powers, hole != 5),
            (Review::Every, true),
        ] {
            let skill = Map::Lake(12).local(&source, false);
            let trip = reviewed(&task, skill, 4, &actor, 71, rule)?;
            assert_eq!(trip.interrupts, usize::from(safe));
            assert_eq!(trip.score.raw, f64::from(safe));
            assert_eq!(trip.score.steps, if safe { 13 } else { hole });
        }
    }
    Ok(())
}
