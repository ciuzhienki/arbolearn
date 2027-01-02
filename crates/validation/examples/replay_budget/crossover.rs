//! Cross the replay schedule with the stream that it induces.
//! The true model enters only after training, for policy evaluation.

use super::{
    Audit, CHECKS, Collection, HORIZON, Mdp, Panel, Result, SEEDS, Schedule, run_with, tasks,
};

struct Fit {
    own: Audit,
    other: Audit,
}

// Keep the replay RNG independent of the data source. Running the other
// learner on the identical stream leaves only the drain timing changed.
fn train(
    model: &Mdp,
    panel: Panel,
    mode: Collection,
    seed: u64,
    collector: Schedule,
    other: Schedule,
) -> Result<Fit> {
    let (mut source, replay_seed) = tasks::source(model, mode, seed)?;
    let mut rows = Vec::with_capacity(panel.rows);
    let (own, _) = run_with(model, panel, collector, replay_seed, |table, i| {
        let row = source.next(table, i)?;
        rows.push(row.clone());
        Ok(row)
    })?;
    let mut frozen = rows.into_iter();
    let (other, _) = run_with(model, panel, other, replay_seed, |_, i| {
        frozen
            .next()
            .filter(|r| r.info == i)
            .ok_or_else(|| "misaligned stream".into())
    })?;
    if frozen.next().is_some()
        || own.reward_sum != other.reward_sum
        || own.positive != other.positive
        || own.draws != other.draws
        || own.updates != other.updates
    {
        return Err("crossover changed input or work".into());
    }
    Ok(Fit { own, other })
}

#[derive(Debug)]
struct Effects {
    change: f64,
    drain: f64,
    stream: f64,
    interaction: f64,
    worst: Option<Loss>,
    residual: f64,
}

#[derive(Debug)]
struct Loss {
    state: usize,
    before: usize,
    after: usize,
    visits: f64,
    contribution: f64,
    revert_gain: f64,
}

fn explain(model: &Mdp, baseline: &Fit, candidate: &Fit) -> Result<Effects> {
    let a = &baseline.own;
    let b = &candidate.own;
    let diff = model.compare_policies(&a.final_policy, &b.final_policy, 1., HORIZON)?;
    if diff.baseline != a.final_return || diff.candidate != b.final_return {
        return Err("inconsistent frozen policy scores".into());
    }
    // Average the two possible orders of changing learner and stream.
    let on_a = baseline.other.final_return - a.final_return;
    let on_b = b.final_return - candidate.other.final_return;
    let drain = (on_a + on_b) * 0.5;
    let stream = ((candidate.other.final_return - a.final_return)
        + (b.final_return - baseline.other.final_return))
        * 0.5;
    let residual = diff
        .residual()
        .abs()
        .max((diff.change() - stream - drain).abs());
    if residual > 1e-9 * (a.final_return.abs() + b.final_return.abs()).max(1.) {
        return Err("unexplained return difference".into());
    }
    let negative = diff
        .states
        .iter()
        .enumerate()
        .filter(|(_, row)| row.contribution < 0.)
        .min_by(|(_, x), (_, y)| x.contribution.total_cmp(&y.contribution));
    let worst = if let Some((state, row)) = negative {
        let before = a
            .final_policy
            .get(state)
            .copied()
            .flatten()
            .ok_or("missing baseline action")?;
        let mut patched = b.final_policy.clone();
        let after = patched
            .get_mut(state)
            .ok_or("missing state")?
            .replace(before)
            .ok_or("missing action")?;
        // A changed action can also change future visits to this and
        // every other state. Evaluate its intervention independently.
        let values = model.evaluate_policy(&patched, 1., HORIZON)?;
        let value = *values.get(model.start()).ok_or("missing start")?;
        Some(Loss {
            state,
            before,
            after,
            visits: row.discounted_visits,
            contribution: row.contribution,
            revert_gain: value - b.final_return,
        })
    } else {
        None
    };
    Ok(Effects {
        change: diff.change(),
        drain,
        stream,
        interaction: on_b - on_a,
        worst,
        residual,
    })
}

fn compare(
    model: &Mdp,
    panel: Panel,
    mode: Collection,
    seed: u64,
    a: Schedule,
    b: Schedule,
) -> Result<(Fit, Fit, Effects)> {
    let baseline = train(model, panel, mode, seed, a, b)?;
    let candidate = train(model, panel, mode, seed, b, a)?;
    if mode == Collection::Coverage
        && (baseline.own != candidate.other || baseline.other != candidate.own)
    {
        return Err("coverage depends on the collector".into());
    }
    let effects = explain(model, &baseline, &candidate)?;
    Ok((baseline, candidate, effects))
}

pub(super) fn experiment() -> Result<()> {
    let models = tasks::models()?;
    println!(
        "panel,task,collection,seed,baseline,candidate,base_on_base,cand_on_base,base_on_cand,cand_on_cand,change,drain,stream,interaction,residual,state,before,after,visits,contribution,revert_gain"
    );
    for panel in CHECKS {
        for seed in panel.first_seed..panel.first_seed + SEEDS {
            for (task, model) in &models {
                for mode in [Collection::Coverage, Collection::Online] {
                    for (a, b) in [
                        (Schedule::Held, Schedule::Paced),
                        (Schedule::Deferred, Schedule::Budget),
                    ] {
                        let (x, y, e) = compare(model, panel, mode, seed, a, b)?;
                        let loss = e.worst.map_or_else(
                            || ",,,,,".to_string(),
                            |w| {
                                format!(
                                    "{},{},{},{},{},{}",
                                    w.state,
                                    w.before,
                                    w.after,
                                    w.visits,
                                    w.contribution,
                                    w.revert_gain
                                )
                            },
                        );
                        println!(
                            "{},{task},{mode:?},{seed},{a:?},{b:?},{},{},{},{},{},{},{},{},{},{loss}",
                            panel.name,
                            x.own.final_return,
                            x.other.final_return,
                            y.other.final_return,
                            y.own.final_return,
                            e.change,
                            e.drain,
                            e.stream,
                            e.interaction,
                            e.residual
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sparse(task: &str, seed: u64) -> Result<Effects> {
        let model = tasks::models()?
            .into_iter()
            .find(|(name, _)| *name == task)
            .ok_or("unknown model")?
            .1;
        let panel = CHECKS
            .iter()
            .find(|p| (p.first_seed..p.first_seed + SEEDS).contains(&seed))
            .ok_or("unknown seed")?;
        Ok(compare(
            &model,
            *panel,
            Collection::Online,
            seed,
            Schedule::Held,
            Schedule::Paced,
        )?
        .2)
    }

    #[test]
    fn the_slippery_start_accounts_for_most_of_a_large_loss() -> Result<()> {
        let effects = sparse("slippery", 63059)?;
        let loss = effects.worst.unwrap();
        assert_eq!((loss.state, loss.before, loss.after), (36, 3, 1));
        assert!((effects.change + 826.2527956).abs() < 1e-6);
        assert!((effects.drain + 337.4614561).abs() < 1e-6);
        assert!((effects.stream + 488.7913395).abs() < 1e-6);
        assert!((loss.revert_gain - 778.4878584).abs() < 1e-6);
        assert!(effects.interaction < -650.);
        assert!(effects.residual < 1e-9);
        Ok(())
    }

    #[test]
    fn a_full_attribution_does_not_guarantee_a_single_move_repair() -> Result<()> {
        let effects = sparse("dry", 63001)?;
        let loss = effects.worst.unwrap();
        assert_eq!(
            (effects.change, effects.drain, effects.stream),
            (-1., -0.5, -0.5)
        );
        assert_eq!((loss.state, loss.visits), (0, HORIZON as f64));
        assert_eq!((loss.contribution, loss.revert_gain), (-1., 0.));
        Ok(())
    }

    #[test]
    fn coverage_erases_stream_effects_even_when_the_two_learners_disagree() -> Result<()> {
        let mut changed = false;
        for (_, task) in tasks::models()? {
            for panel in CHECKS {
                let (_, _, e) = compare(
                    &task,
                    panel,
                    Collection::Coverage,
                    panel.first_seed,
                    Schedule::Deferred,
                    Schedule::Budget,
                )?;
                assert_eq!((e.stream, e.interaction), (0., 0.));
                changed |= e.change.abs() > 1e-8;
            }
        }
        assert!(changed);
        Ok(())
    }
}
