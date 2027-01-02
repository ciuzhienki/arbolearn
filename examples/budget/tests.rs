use super::*;
use tasks::GAMMA;

#[test]
fn every_signed_decomposition_recovers_the_actual_regret() -> Result<()> {
    for (task, seed) in [
        (Task::Lake, 540121),
        (Task::Cliff, 540037),
        (Task::Contracts, 540003),
    ] {
        let t = task.trial(seed)?;
        for n in [SMALL, CAP] {
            let mut run = t.start(1., n, Intervention::default())?;
            run.advance(n)?;
            let regret = t.regret(run.action()?)?;
            let total = run.explain()?.into_iter().sum::<f64>();
            assert!((total - regret).abs() < 1e-9);
        }
    }
    Ok(())
}

#[test]
fn a_repeated_reward_error_displaces_the_critic_as_visits_accumulate() -> Result<()> {
    for seed in [540003, 540005] {
        let t = Task::Contracts.trial(seed)?;
        for values in [false, true] {
            let critic = if values { &t.optimal } else { &t.critic };
            let mut run = t.start(
                1.,
                CAP,
                Intervention {
                    values,
                    ..Default::default()
                },
            )?;
            for n in READS {
                run.advance(n)?;
                for row in run.rows()? {
                    let arm = row.action + 1;
                    let fitted = t.fitted_values()?[arm];
                    let visits = row.visits as f64;
                    let weight = (1. - GAMMA.powf(visits)) / ((1. - GAMMA) * visits);
                    let expected = GAMMA * (fitted + weight * (critic[arm] - fitted));
                    assert!((row.q - expected).abs() < 1e-9);
                    assert!(row.choices.abs() < 1e-9 && row.chance == 0.);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn pause_preserves_the_exact_prefix_and_allocation_on_resume() -> Result<()> {
    let t = Task::Lake.trial(540121)?;
    let mut whole = t.start(1., CAP, Intervention::default())?;
    let mut paused = t.start(1., CAP, Intervention::default())?;
    let trace = whole.trace(|_| Ok(false))?;
    let prefix = paused.trace(|read| Ok(read.visits >= 16))?;
    assert_eq!(prefix, trace[..2]);
    assert!(paused.evaluations() < whole.evaluations());
    paused.advance(CAP)?;
    assert_eq!(paused.values()?, whole.values()?);
    assert_eq!(paused.action()?, whole.action()?);
    assert_eq!(paused.evaluations(), whole.evaluations());
    Ok(())
}

#[test]
fn gap_loss_is_invariant_to_a_common_offset() -> Result<()> {
    // The absolute gap errors are 1, 3, and 2.
    for offset in [0., 128.] {
        let values = [offset, offset + 2., offset + 5.];
        let loss = plan::gap_loss(&values, &[0., 1., 2.])?;
        assert!((loss - 14. / 3.).abs() < 1e-12);
    }
    Ok(())
}

// Load records only when the full replay runs, including in release builds.
pub(super) fn archived(path: &str) -> Result<String> {
    std::fs::read_to_string(std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(path))
        .map_err(|error| format!("restore the archived input {path} ({error})").into())
}

fn failures(names: &[&str]) -> Result<String> {
    let mut expected = String::new();
    for name in names {
        expected.push_str(&archived(&format!(
            "examples/budget/regressions/{name}.txt"
        ))?);
    }
    Ok(expected)
}

#[test]
#[ignore = "runs both validation searches and every budget intervention on all three panels"]
fn replay_all_budget_failures() -> Result<()> {
    let expected = failures(&["lake", "cliff", "contracts"])?;
    replay(&expected, &regressions()?);
    Ok(())
}

#[test]
#[ignore = "checks every calibrated mask and all UCT streams"]
fn replay_adaptation_failures() -> Result<()> {
    let expected = failures(&["adaptive", "online"])?;
    replay(&expected, &adaptation::experiment(true)?);
    Ok(())
}

#[test]
#[ignore = "checks both price estimators, zero cost and every labelled early stop"]
fn replay_price_failures() -> Result<()> {
    replay(&failures(&["pricing"])?, &pricing::experiment(true)?);
    Ok(())
}

#[test]
#[ignore = "checks independent agreement tests and every rejected or harmful early decision"]
fn replay_shadow_failures() -> Result<()> {
    let expected = failures(&["shadow-lake", "shadow-cliff", "shadow-contracts"])?;
    replay(&expected, &pricing::shadow::experiment(true)?);
    Ok(())
}

fn replay(expected: &str, actual: &str) {
    assert_eq!(expected.lines().count(), actual.lines().count());
    for (row, fresh) in expected.lines().zip(actual.lines()) {
        assert_eq!(row, fresh);
    }
}
