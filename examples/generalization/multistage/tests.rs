use super::{fit::Allocation, *};
use std::io::Write;

#[test]
fn observation_keys_hide_the_opponents_action_and_remember_ones_own() {
    let calls = Cell::new(0);
    let key = |bit, pair, cue, player| {
        Round {
            bit,
            stage: Stage::Closing(pair, cue),
            calls: &calls,
        }
        .information(player)
    };
    for g in BITS {
        for r in BITS {
            for cue in BITS {
                assert_eq!(key(true, [g, r], cue, 0), key(false, [g, !r], cue, 0));
                assert_eq!(key(true, [g, r], cue, 1), key(true, [!g, r], cue, 1));
                assert_ne!(key(true, [g, r], cue, 1), key(false, [g, r], cue, 1));
                for player in 0..2 {
                    assert_ne!(
                        key(true, [g, r], cue, player),
                        key(true, [!g, !r], cue, player)
                    );
                    assert_ne!(
                        key(true, [g, r], cue, player),
                        key(true, [g, r], !cue, player)
                    );
                }
            }
        }
    }
}

#[test]
fn posterior_and_returns_account_for_the_reveal_and_switch_cost() {
    let prior = Prior {
        majority: true,
        tenths: 8,
    };
    assert!((prior.positive(Some(false)) - 4. / 13.).abs() < 1e-12);
    assert!((prior.positive(Some(true)) - 36. / 37.).abs() < 1e-12);
    let calls = Cell::new(0);
    let mut world = Round {
        bit: true,
        stage: Stage::Opening,
        calls: &calls,
    };
    world.play(&[false, true]);
    let edge = world.last_transition().unwrap();
    assert_eq!(world.turn(), Turn::Chance);
    world.play(&[true]);
    assert_eq!(world.last_transition(), None);
    world.play(&[true, true]);
    let Turn::Terminal(value) = world.turn() else {
        panic!("unfinished game")
    };
    assert_eq!(value.0, [0.875, 1.]);
    assert_eq!(edge.apply(value).0, [0.4375, 0.75]);
    assert_eq!(calls.get(), 3);
}

#[test]
fn changing_only_the_last_allocation_preserves_the_first_policies() -> Result<()> {
    for i in 0..16 {
        let prior = Prior {
            majority: i % 2 == 0,
            tenths: 8,
        };
        let a = Profile::fit(i, prior, Allocation::Equal)?;
        let b = Profile::fit(i, prior, Allocation::Split)?;
        let c = Profile::fit(i, prior, Allocation::Reach)?;
        assert_eq!(a.0[0], b.0[0]);
        assert_eq!(b.0[..3], c.0[..3]);
        assert_eq!(c.0[3..7].iter().map(|v| v.visits).sum::<u32>(), 128);
        assert_eq!(c.0[7..].iter().map(|v| v.visits).sum::<u32>(), 256);
        assert!(c.0.iter().all(|v| v.visits >= 8));
        assert!(
            c.score(prior.majority)
                .iter()
                .all(|x| (-0.0625..=1.).contains(x))
        );
    }
    Ok(())
}

#[test]
#[ignore = "record the 15 information sets and exact utilities of every policy"]
fn collect() -> Result<()> {
    let mut rows = vec![b'\n'];
    for first in [5_177_001, 5_287_001] {
        for seed in first..first + 256 {
            for majority in BITS {
                for tenths in [8, 5, 2] {
                    let prior = Prior { majority, tenths };
                    for (name, rule) in [
                        ("equal", Allocation::Equal),
                        ("split", Allocation::Split),
                        ("reach", Allocation::Reach),
                    ] {
                        let profile = Profile::fit(seed, prior, rule)?;
                        let [guesser, reporter] = profile.score(majority);
                        write!(rows, "stages,{seed},{},{tenths},{name}", u8::from(majority))?;
                        for v in profile.0 {
                            write!(rows, ",{},{}", v.visits, v.yes)?;
                        }
                        writeln!(rows, ",{guesser},{reporter}")?;
                    }
                }
            }
        }
    }
    print!("{}", std::str::from_utf8(&rows)?);
    Ok(())
}
