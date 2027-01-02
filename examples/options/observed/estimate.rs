//! Substitute one learned finite model for first-visit returns. Other parts of the transfer pipeline stay fixed.

use super::{BTreeMap, Empirical, FirstVisits, GAMMA, LIMIT, Result, Rule, Skills, View};
use arbolearn::rl::{ActionEvaluator, ActionQuery, mdp::Mdp};

pub(super) fn refine(
    source: &Skills<usize>,
    samples: &FirstVisits,
    fit: Option<&Empirical>,
) -> Result<Skills<usize>> {
    // A missing legal transition can bias a value anywhere upstream. Fall back to the recorded returns without inventing dynamics or treating incomplete legal masks as terminal.
    let Some(trained) = fit.filter(|m| m.missing().next().is_none()) else {
        return source.refined(|_, &s, &a| samples.advantage(s, a));
    };
    let advantages = predict(source, samples, trained)?;
    source.refined(|_, &s, &a| Ok(advantages.get(&(s, a)).copied()))
}

pub(super) fn predict(
    source: &Skills<usize>,
    samples: &FirstVisits,
    trained: &Empirical,
) -> Result<BTreeMap<(usize, usize), f64>> {
    let model = trained.snapshot(samples.start.ok_or("empty log")?)?;
    let mut policy = model.lookahead(GAMMA, LIMIT, Rule::EpsilonGreedy(1.), None)?;
    let commands = commands(source, &model);
    if commands.is_empty() {
        return Ok(BTreeMap::new());
    }
    let estimates = policy.evaluate_actions(&queries(&commands))?;
    if estimates.len() != commands.len() {
        return Err("incomplete action values".into());
    }
    Ok(commands
        .into_keys()
        .zip(estimates.into_iter().map(|v| v.q - v.value))
        .collect())
}

pub(super) fn commands(source: &Skills<usize>, model: &Mdp) -> BTreeMap<(usize, usize), View> {
    let mut commands = BTreeMap::new();
    for skill in source.entries() {
        for (&key, &action) in &skill.policy {
            if let Some(legal) = model.legal(key).filter(|menu| menu.contains(&action)) {
                commands
                    .entry((key, action))
                    .or_insert_with(|| View::new(key, legal));
            }
        }
    }
    commands
}

pub(super) fn queries(
    commands: &BTreeMap<(usize, usize), View>,
) -> Vec<ActionQuery<'_, View, usize>> {
    commands
        .iter()
        .map(|((_, a), view)| ActionQuery {
            observation: view,
            action: Some(a),
            seed: 0,
        })
        .collect()
}

#[test]
fn a_missing_successor_uses_only_recorded_evidence() -> Result<()> {
    use super::{Behavior, Transition};
    use arbolearn::rl::Step;
    let (source, _, _) = crate::discover()?;
    let mut fit = Empirical::new(3, 4)?;
    let mut samples = FirstVisits::default();
    for action in 0..4 {
        let row = Transition {
            observation: View::new(0, [0, 1, 2, 3]),
            action,
            next: Step::new(View::new(1, [0]), f64::from(action == 2)),
            info: Behavior { probability: 0.25 },
        };
        fit.observe(&row)?;
        samples.add(&[row])?;
    }
    let fallback = refine(&source, &samples, None)?;
    assert_eq!(fallback.entries().len(), 1);
    assert_eq!(fit.missing().next(), Some((1, 0)));
    assert_eq!(refine(&source, &samples, Some(&fit))?, fallback);
    fit.observe(&Transition {
        observation: View::new(1, [0]),
        action: 0,
        next: Step::terminal(View::new(2, []), 0.),
        info: (),
    })?;
    assert_eq!(fit.missing().next(), None);
    assert_eq!(refine(&source, &samples, Some(&fit))?, fallback);
    Ok(())
}
