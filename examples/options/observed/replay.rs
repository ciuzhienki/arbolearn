//! Refit archived losses and isolate selection errors with frozen commands.
use super::{
    CliffWalking, GAMMA, LIMIT, Panel, Report, Result, Skills, Validation, aligned, oracle, write,
};
use arbolearn::rl::EnvExt;
use std::{collections::BTreeMap, path::Path};

type Scores = BTreeMap<(String, u64), Vec<f64>>;

fn archive(file: &str) -> Result<String> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("docs/performance/generalization")
        .join(file);
    std::fs::read_to_string(path)
        .map_err(|error| format!("restore the archived transfer panel {file} ({error})").into())
}

// Only the slippery cliff lost return. Bound the mean, lower-confidence, and split selectors on each failing seed.
// The full replay verifies the rounded lower bounds against every archived panel.
fn floors(panel: Panel) -> Scores {
    let cases: &[(u64, &[f64])] = match panel {
        Panel::Oracle => &[
            (1_300_000, &[-0.227811857331]),
            (1_400_000, &[-0.684416436997]),
            (2_000_000, &[-1.754023324346]),
        ],
        Panel::Confirmation => &[
            (2_600_000, &[-5.554066623002, 0., 0.]),
            (2_700_000, &[-1.031307701607, 0., 0.]),
        ],
        Panel::Estimate { model: true, .. } => &[
            (2_900_000, &[-0.071797858689, 0., 0.]),
            (3_100_000, &[-0.176676611751, 0., 0.]),
            (3_400_000, &[-0.094081413863, 0., -0.094081413863]),
            (3_600_000, &[-0.019346752959, -0.019346752959, 0.]),
        ],
        _ => &[],
    };
    cases
        .iter()
        .map(|&(seed, bounds)| (("slippery-cliff".to_owned(), seed), bounds.to_vec()))
        .collect()
}

fn parse(text: &str, panel: Panel) -> Result<Scores> {
    let mut scores = BTreeMap::new();
    for line in text.lines().skip(1) {
        let fields: Vec<_> = line.split(',').collect();
        let cells = if matches!(panel, Panel::Estimate { .. }) {
            fields.get(4..).ok_or("missing training metadata")?
        } else {
            fields.as_slice()
        };
        let [name, seed, _, _, _, _, mean, tail @ ..] = cells else {
            return Err("incomplete score".into());
        };
        let mut changes = vec![mean.parse::<f64>()?];
        match (panel, tail) {
            (Panel::Confirmation | Panel::Estimate { .. }, [_, lower, _, _, split, ..]) => {
                changes.extend([lower.parse::<f64>()?, split.parse::<f64>()?]);
            }
            (Panel::Oracle, []) => {}
            _ => return Err("unexpected comparison".into()),
        }
        assert!(changes.iter().all(|v| v.is_finite()));
        let key = ((*name).to_string(), seed.parse()?);
        assert!(scores.insert(key, changes).is_none());
    }
    Ok(scores)
}

fn replay(all: bool) -> Result<()> {
    let (source, _, _) = crate::discover()?;
    for (panel, file, count, losses) in [
        (Panel::Oracle, "transfer-oracle.csv", 96, 3),
        (Panel::Confirmation, "transfer-confirmation.csv", 80, 2),
        (
            Panel::Estimate {
                model: false,
                timing: false,
            },
            "transfer-estimate-mc.csv",
            80,
            0,
        ),
        (
            Panel::Estimate {
                model: true,
                timing: false,
            },
            "transfer-estimate-model.csv",
            80,
            4,
        ),
    ] {
        let mut bounds = floors(panel);
        assert_eq!(bounds.len(), losses);
        let old = if all {
            let archive = parse(&archive(file)?, panel)?;
            assert_eq!(archive.len(), count);
            for (key, row) in &archive {
                if row.iter().any(|&x| x < 0.) {
                    let expected = bounds.remove(key).ok_or("unrecorded loss")?;
                    assert_eq!(expected.len(), row.len());
                    for (bound, x) in expected.into_iter().zip(row) {
                        assert!((bound - x.min(0.)).abs() < 1e-12, "{key:?}");
                    }
                }
            }
            assert!(bounds.is_empty());
            archive
        } else {
            bounds
        };
        let mut rows = Vec::new();
        write(
            &source,
            &mut Report {
                panel,
                include: &|task, first| old.contains_key(&(task.to_owned(), first)),
                out: &mut rows,
            },
        )?;
        let current = parse(std::str::from_utf8(&rows)?, panel)?;
        assert_eq!(old.len(), current.len());
        for (key, expected) in &old {
            let scores = current.get(key).ok_or("missing replay")?;
            assert_eq!(scores.len(), expected.len());
            for (&actual, &previous) in scores.iter().zip(expected) {
                // Improvements can fix an old loss. Reject new losses and any existing one that gets worse.
                let tol = 1e-11 * (1. + actual.abs() + previous.abs());
                assert!(
                    actual + tol >= previous.min(0.),
                    "{key:?} {expected:?} -> {scores:?}"
                );
            }
        }
        if all {
            // A policy that never transfers anything would pass a loss-only test.
            for slot in 0..old.values().next().ok_or("empty archive")?.len() {
                let wins = |data: &Scores| {
                    data.values()
                        .filter(|values| values.get(slot).is_some_and(|&v| v > 0.))
                        .count()
                };
                assert!(wins(&current) >= wins(&old));
            }
        }
    }
    Ok(())
}

#[test]
fn recorded_transfer_losses() -> Result<()> {
    replay(false)
}

#[test]
#[ignore = "Refit and validate all 336 task, estimator and seed combinations in release mode"]
fn no_new_transfer_losses() -> Result<()> {
    replay(true)
}

#[test]
#[ignore = "Refit the four archived comparisons and check all 800 decisions in release mode"]
fn countdown_reproduces_the_archived_decisions() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    for (extended, held, file) in [
        (false, false, "replay.csv"),
        (false, true, "held.csv"),
        (true, false, "continuation-replay.csv"),
        (true, true, "continuation-held.csv"),
    ] {
        let panel = if extended {
            Panel::Continuation {
                held,
                timing: false,
            }
        } else {
            Panel::Clock {
                held,
                timing: false,
            }
        };
        let old = archive(&format!("transfer-countdown/{file}"))?;
        let mut output = Vec::new();
        write(
            &source,
            &mut Report {
                panel,
                include: &|_, _| true,
                out: &mut output,
            },
        )?;
        let new = std::str::from_utf8(&output)?;
        let rows = if extended { 241 } else { 161 };
        assert_eq!(old.lines().count(), rows);
        assert_eq!(new.lines().count(), rows);
        let header = old.lines().next().ok_or("missing header")?;
        assert_eq!(new.lines().next(), Some(header));
        for (index, (a, b)) in old.lines().zip(new.lines()).skip(1).enumerate() {
            assert_eq!(a.split(',').count(), 12);
            assert_eq!(b.split(',').count(), 12);
            for (column, (left, right)) in header.split(',').zip(a.split(',').zip(b.split(','))) {
                match column {
                    "method" | "training_steps" | "missing" | "task" | "collection_seed"
                    | "selected_policy" => assert_eq!(left, right, "{file} {index} {column}"),
                    _ => {
                        let (x, y) = (left.parse::<f64>()?, right.parse::<f64>()?);
                        let tolerance = 1e-11 * (1. + x.abs() + y.abs());
                        assert!(
                            x.is_finite() && y.is_finite() && (x - y).abs() <= tolerance,
                            "{file} {index} {column} {x} -> {y}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

// Reconstruct the learned commands independently of the estimator that proposed them. Preserve the surviving starts, goals, and action IDs.
fn retained(source: &Skills<usize>, keys: &[usize]) -> Result<Skills<usize>> {
    source.refined(|_, key, _| Ok(keys.contains(key).then_some(1.)))
}

#[test]
fn the_second_command_can_make_a_losing_prefix_profitable() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let audit = oracle::Audit::new(CliffWalking::slippery().model()?, aligned);
    let baseline = audit.value(None)?;
    let gain = |keys: &[usize]| -> Result<f64> {
        Ok(audit.value(Some(&retained(&source, keys)?))? - baseline)
    };
    assert!(gain(&[9])? < 0.);
    assert_eq!(gain(&[10])?, 0.);
    let combined = gain(&[9, 10])?;
    assert!(combined > 0.);
    let effects = audit.effects(&retained(&source, &[9, 10])?, combined)?;
    assert_eq!(effects.len(), 2);
    for key in [9, 10] {
        let effect = effects.get(&(key, 2)).ok_or("missing command")?;
        assert!(effect.visits > 0.);
        let advantage = effect.contribution / effect.visits;
        assert!((effect.minimum..=effect.maximum).contains(&advantage));
        assert_eq!(effect.contribution > 0., key == 10);
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete command attribution panels"]
fn frozen_transfer_preserves_each_archived_command_effect() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let audit = oracle::Audit::new(CliffWalking::slippery().model()?, aligned);
    for (name, count) in [
        ("transfer-attribution.csv", 18),
        ("transfer-estimate-effects.csv", 9),
    ] {
        let archive = archive(name)?;
        let rows = archive
            .lines()
            .skip(1)
            .map(|s| s.split(',').collect::<Vec<_>>())
            .collect::<Vec<_>>();
        assert_eq!(rows.len(), count);
        for block in rows.chunk_by(|a, b| a[1] == b[1]) {
            // Commands never reached under this policy cannot affect it.
            let keys = block
                .iter()
                .map(|r| r[4].parse())
                .collect::<std::result::Result<Vec<usize>, _>>()?;
            let candidate = retained(&source, &keys)?;
            let effects = audit.effects(&candidate, block[0][3].parse()?)?;
            assert_eq!(effects.len(), block.len());
            for row in block {
                assert_eq!(row[0], "slippery-cliff");
                let effect = effects
                    .get(&(row[4].parse()?, row[5].parse()?))
                    .ok_or("missing command")?;
                for (column, actual) in [
                    (9, effect.minimum),
                    (10, effect.maximum),
                    (11, effect.visits),
                    (12, effect.contribution),
                    (15, effect.full_horizon),
                ] {
                    if let Some(value) = row.get(column) {
                        let expected = value.parse::<f64>()?;
                        assert!(
                            (actual - expected).abs() <= 1e-11 * (1. + expected.abs()),
                            "{row:?} column {column}: {actual}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn frozen_transfer_can_reverse_the_validation_sign_in_both_directions() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let cliff = CliffWalking::slippery();
    let audit = oracle::Audit::new(cliff.model()?, aligned);
    let task = cliff
        .map_observation(aligned)
        .map_action(|a: &usize| 3 - *a);
    let baseline = audit.value(None)?;
    // All five losses from the two-model arrival study and one missed gain.
    for (first, keys, sampled, expected) in [
        (3_600_000, &[8, 9, 10][..], 0.814036, -0.019346753),
        (3_700_000, &[7, 10][..], 0.549600, -0.071797859),
        (3_800_000, &[9][..], 0.072032, -0.005171026),
        (4_000_000, &[9][..], 0.015052, -0.005171026),
        (4_100_000, &[9, 10][..], -0.188428, 0.004775390),
        (4_300_000, &[9][..], 0.468596, -0.005171026),
    ] {
        let candidate = retained(&source, keys)?;
        let (_, evidence) = Validation::new(&task, first + 10_000)?.check(&candidate)?;
        let [pair] = evidence.as_slice() else {
            return Err("expected one frozen skill".into());
        };
        let gain = audit.value(Some(&candidate))? - baseline;
        assert!((pair.branch.value - sampled).abs() < 1e-6, "{first}");
        assert!((gain - expected).abs() < 1e-9, "{first}: {gain}");
        assert!(pair.branch.value * gain < 0.);
        if first == 3_800_000 || first == 4_100_000 {
            assert!(pair.branch.value.abs() > pair.se);
            assert!(pair.nominate * gain < 0. && pair.confirm * gain < 0.);
        }
        if first == 3_800_000 {
            // Even an exact advantage for a fresh 64-step horizon has the wrong sign under the actual distribution of arrival times.
            let effects = audit.effects(&candidate, gain)?;
            let command = effects.get(&(9, 2)).ok_or("missing command")?;
            assert_eq!(effects.len(), 1);
            assert!(command.full_horizon > 0. && command.contribution < 0.);
        }
    }
    Ok(())
}

#[test]
fn frozen_transfer_checks_subgoal_arrival_and_environment_termination_separately() -> Result<()> {
    use arbolearn::rl::{
        End, Env,
        options::{Options, Stop},
    };
    use arbolearn::rng::Rng;
    use std::num::NonZeroUsize;

    let (source, _, _) = crate::discover()?;
    for (keys, reached) in [(&[9][..], false), (&[9, 10][..], true)] {
        let candidate = retained(&source, keys)?;
        let id = candidate.entries().first().ok_or("missing skill")?.id;
        let task = CliffWalking::default()
            .map_observation(aligned)
            .map_action(|a: &usize| 3 - *a);
        let mut env = Options::new(candidate, GAMMA, NonZeroUsize::new(LIMIT).ok_or("limit")?)?
            .environment(task, 17);
        let mut rng = Rng::new(19);
        env.reset(&mut rng)?;
        // Move up from the start and right to key 9 in the source coordinates.
        let mut state = env.step(&3, &mut rng)?.observation;
        for _ in 0..9 {
            state = env.step(&2, &mut rng)?.observation;
        }
        assert_eq!(state.state, 9);
        assert!(state.actions.contains(&id));
        let row = env.step(&id, &mut rng)?;
        let info = env.last().ok_or("missing outcome")?;
        assert_eq!(info.stop, Stop::Finished);
        assert_eq!(info.duration.get(), keys.len());
        assert_eq!(row.end, End::Continuing);
        let skill = env
            .options
            .controller
            .entries()
            .first()
            .ok_or("missing skill")?;
        assert_eq!(skill.goals.contains(&row.observation.state), reached);

        // Both paths take the same three primitives. On the cliff even the original lake goal requires one more transition to finish the task.
        let bridge = if reached {
            None
        } else {
            Some(env.step(&2, &mut rng)?)
        };
        let last = env.step(&1, &mut rng)?;
        assert_eq!(last.end, End::Terminated);
        let tail = bridge.map_or(last.reward, |step| step.backup(GAMMA).apply(last.reward));
        let value = row.backup(GAMMA).apply(tail);
        assert!((value - (-1. - GAMMA - GAMMA * GAMMA)).abs() < 1e-12);
    }
    Ok(())
}

#[test]
#[ignore = "requires the complete transfer credit panel"]
fn frozen_transfer_distinguishes_half_proposals_from_the_pooled_skill() -> Result<()> {
    use super::View;
    // Only the chosen row shares keys with the skill. Reuse the cliff adapter for action labels.
    fn shifted<const ROW: usize>(state: View) -> View {
        let raw = state.state;
        let mut view = aligned(state);
        view.state = if raw / 12 == ROW { raw % 12 } else { raw + 12 };
        view
    }

    let (source, _, _) = crate::discover()?;
    let archive = archive("transfer-credit.csv")?;
    let mut seen = std::collections::BTreeSet::new();
    let id = source.entries().first().ok_or("missing skill")?.id;
    let (mut losses, mut avoided, mut missed) = (0, 0, 0);
    for line in archive.lines().skip(1) {
        let row = line.split(',').collect::<Vec<_>>();
        let [
            task,
            seed,
            verdict,
            keys,
            full,
            pick,
            left,
            ab,
            a,
            right,
            ba,
            b,
            ..,
        ] = row.as_slice()
        else {
            return Err("incomplete transfer record".into());
        };
        let project: fn(View) -> View = match *task {
            "slippery-cliff" => aligned,
            "upper-cliff-0" => shifted::<0>,
            "upper-cliff-1" => shifted::<1>,
            _ => return Err("unknown cliff row".into()),
        };
        let first = seed.parse::<u64>()?;
        assert!(seen.insert((*task, first)));
        let cliff = CliffWalking::slippery();
        let audit = oracle::Audit::new(cliff.model()?, project);
        let baseline = audit.value(None)?;
        let check = |keys: &str, expected: &str| -> Result<Skills<usize>> {
            let commands = keys
                .split_terminator('|')
                .map(str::parse)
                .collect::<std::result::Result<Vec<usize>, _>>()?;
            let policy = retained(&source, &commands)?;
            let gain = audit.value(Some(&policy))? - baseline;
            assert!((gain - expected.parse::<f64>()?).abs() < 1e-10, "{line}");
            Ok(policy)
        };
        let pooled = check(keys, full)?;
        if *verdict == "abstain" {
            assert_eq!((*left, *right), ("NA", "NA"));
        } else {
            check(left, a)?;
            check(right, b)?;
            let both = ab.parse::<f64>()? > 0. && ba.parse::<f64>()? > 0.;
            assert_eq!(*verdict, if both { "pass" } else { "veto" });
        }
        if *pick == "observed" {
            let task = cliff
                .map_observation(project)
                .map_action(|a: &usize| 3 - *a);
            let screen = Validation::new(&task, first + 10_000)?;
            let (_, direct) = screen.check(&source)?;
            let (_, local) = screen.check(&pooled)?;
            assert_eq!(super::selection::select(id, &direct, &local)?.mean, *pick);
            let gain = full.parse::<f64>()?;
            losses += usize::from(gain < 0.);
            avoided += usize::from(*verdict == "veto" && gain < 0.);
            missed += usize::from(*verdict == "veto" && gain > 0.);
        }
    }
    assert_eq!(seen.len(), 56);
    assert_eq!((losses, avoided, missed), (17, 11, 3));
    Ok(())
}
