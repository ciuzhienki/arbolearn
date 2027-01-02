//! Distinguish finite test noise from changes in action, policy, and value.

use super::*;
use arbolearn::rl::mdp::{Mdp, Solution};

type Choices = [Option<usize>];

fn exact(model: &Mdp, policy: &Choices, gamma: f64) -> Result<f64> {
    Ok(*model
        .evaluate_policy(policy, gamma, 100)?
        .get(model.start())
        .ok_or("missing start")?)
}

fn trace(
    model: &Mdp,
    direct: &Choices,
    policy: &Choices,
    priors: &[Vec<f64>],
    values: &[f64],
    reference: &Solution,
) -> Result<()> {
    for (s, (&base, &choice)) in direct.iter().zip(policy).enumerate() {
        if base == choice {
            continue;
        }
        let mut swap = direct.to_vec();
        *swap.get_mut(s).ok_or("state")? = choice;
        let q = |estimates: &[f64]| -> Result<Vec<f64>> {
            Ok((0..model.actions())
                .map(|a| model.action_value(s, a, GAMMA, estimates))
                .collect::<std::result::Result<_, _>>()?)
        };
        println!(
            "State {s}, {} to {}, swap success {:.8}, priors {:.6?}, learned Q {:.6?}, reference Q {:.6?}",
            base.ok_or("action")?,
            choice.ok_or("action")?,
            exact(model, &swap, 1.)?,
            priors.get(s).ok_or("prior")?,
            q(values)?,
            q(&reference.values)?
        );
    }
    Ok(())
}

pub(super) fn compare(
    model: &Mdp,
    reference: &Solution,
    roots: &[Root],
    fit: &Fit,
    config: Config,
) -> Result<()> {
    let direct = &fit.direct();
    let priors = &fit.priors[..];
    let values = &fit.values[..];
    let describe = |name: &str, actions: &Choices| -> Result<()> {
        let code = actions
            .iter()
            .map(|a| match a {
                None => Ok('-'),
                Some(a) => "LDRU".chars().nth(*a).ok_or("slot"),
            })
            .collect::<std::result::Result<String, _>>()?;
        println!(
            "{name}, {code}, success {:.8}, discounted {:.8}",
            exact(model, actions, 1.)?,
            exact(model, actions, GAMMA)?
        );
        Ok(())
    };
    describe("Reference", &reference.actions)?;
    describe("Greedy", direct)?;
    println!(
        "Sample prior, success {:.8}",
        model
            .evaluate_mixture(priors, 1., 100)?
            .get(model.start())
            .ok_or("start")?
    );
    for root in roots {
        let s = root.state;
        let mut corrected = values.to_vec();
        let value = corrected.get_mut(s).ok_or("value")?;
        let old = *value;
        *value = *reference.values.get(s).ok_or("reference")?;
        let new = *value;
        let fixed = Table::from_mdp_with_policy(model, GAMMA, &corrected, priors)?;
        let mut policy = vec![None; model.states()];
        for (r, out) in roots.iter().zip(fixed.search(roots, config)?) {
            *policy.get_mut(r.state).ok_or("state")? = out.action;
        }
        describe(&format!("Correct V({s}) {old:.7} to {new:.7}"), &policy)?;
    }
    for (name, v, p) in [
        ("Both", values, Some(priors)),
        ("Prior only", &reference.values[..], Some(priors)),
        ("Value only", values, None),
        ("Reference", &reference.values[..], None),
    ] {
        let table = if let Some(pi) = p {
            Table::from_mdp_with_policy(model, GAMMA, v, pi)?
        } else {
            Table::from_mdp(model, GAMMA, Some(v))?
        };
        #[cfg(feature = "cuda")]
        let table = table.cuda(0);
        for budget in [4, 8, 16, 32, 64, 128, 256, 512] {
            let mut policy = vec![None; model.states()];
            let results = table.search(roots, Config { budget, ..config })?;
            let mut mixture = vec![vec![0.; model.actions()]; model.states()];
            for (root, output) in roots.iter().zip(results) {
                let state = root.state;
                *policy.get_mut(state).ok_or("state")? = output.action;
                *mixture.get_mut(state).ok_or("state")? = output.improved;
                // Once visited, every one-step prediction should equal the Bellman action value regardless of the prior.
                for (a, &count) in output.visits.iter().enumerate() {
                    if count > 0 {
                        let actual = *output
                            .qvalues
                            .get(a)
                            .and_then(|q| q.first())
                            .ok_or("missing Q")?;
                        if (actual - model.action_value(state, a, GAMMA, v)?).abs() > 1e-10 {
                            return Err("one-step estimate disagrees with the model".into());
                        }
                    }
                }
            }
            describe(&format!("{name} {budget}"), &policy)?;
            if name == "Both" {
                println!(
                    "Sample target {budget}, success {:.8}",
                    model
                        .evaluate_mixture(&mixture, 1., 100)?
                        .get(model.start())
                        .ok_or("start")?
                );
                if matches!(budget, 8 | 32 | 128 | 512) {
                    trace(model, direct, &policy, priors, values, reference)?;
                }
            }
        }
    }
    Ok(())
}
