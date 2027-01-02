//! Untimed, paired interventions at target-copy boundaries.
use super::*;

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let seed = args.next().ok_or("expected model seed")?.parse()?;
    let (spec, serve) = protocol::arguments(args)?;
    if serve
        || spec.engine != Engine::Burn
        || spec.method == Method::Returns
        || spec.boundary != Boundary::Fit
        || spec.inference != Inference::Resident
        || spec.group_steps.is_some()
        || spec.sync == 0
    {
        return Err("refresh needs a standalone Burn bootstrap fit with a positive period".into());
    }
    emit(&trace(&Problem::new(spec)?, seed)?)
}

fn bits(model: &Mlp) -> Result<Vec<u64>> {
    Ok(model.export()?.data.into_iter().map(f64::to_bits).collect())
}

fn identical(left: &Mlp, right: &Mlp) -> Result<()> {
    if bits(left)? != bits(right)? {
        return Err("parameter mismatch in target-copy study".into());
    }
    Ok(())
}

fn observe(data: &Problem, agent: &Dqn<Mlp>) -> Result<Value> {
    let observations = data.observations()?;
    let refs = observations.iter().collect::<Vec<_>>();
    let values = agent.policy(Rule::Argmax).values(&refs)?;
    if values.iter().flatten().any(|q| !q.is_finite()) {
        return Err("nonfinite action value".into());
    }
    let quality = data.score(&values)?;
    Ok(json!({"step":agent.updates(), "quality":quality, "values":values}))
}

fn trace(data: &Problem, seed: u64) -> Result<Value> {
    let (mut agent, batches) = match Student::with_seed(data, seed)?.prepared {
        Prepared::Burn { initial, batches } => (*initial, batches),
        #[cfg(all(feature = "mlp-plan", any(feature = "cpu-fast", feature = "cuda-fast")))]
        Prepared::Schedule(..) => return Err("expected ordinary Burn".into()),
    };
    let mut reference = agent.clone();
    let expected = reference.fit_prepared(&batches)?;
    let width = usize::try_from(data.spec.sync)?;
    let mut observed = vec![observe(data, &agent)?];
    let mut omitted = Vec::new();
    let mut losses = Vec::new();
    for (index, batch) in batches.iter().enumerate() {
        let step = index + 1;
        let copy = step.is_multiple_of(width);
        // The target participates in the loss before the scheduled copy.
        let fork = if copy {
            Some((agent.clone(), bits(agent.target())?))
        } else {
            None
        };
        let report = agent.update_prepared(batch)?;
        let check = expected.get(index).ok_or("missing reference update")?;
        if report.step != step as u64
            || report.synced != copy
            || report != *check
            || report.loss.to_bits() != check.loss.to_bits()
        {
            return Err(format!("uninterrupted fit differs at step {step}").into());
        }
        losses.push(report.loss);
        if copy || step == batches.len() {
            observed.push(observe(data, &agent)?);
        }
        if let Some((mut other, old)) = fork {
            identical(agent.model(), agent.target())?;
            let skipped = other
                .at_rate(data.spec.rate)
                .with_target_sync(false)
                .prepared(batch)?;
            if skipped.synced
                || skipped.step != report.step
                || skipped.loss.to_bits() != report.loss.to_bits()
            {
                return Err("copy changed the current update".into());
            }
            identical(agent.model(), other.model())?;
            if bits(other.target())? != old {
                return Err("omitted copy changed the old target".into());
            }
            // Do not feed the fork or its evaluations back into the main trajectory.
            if step < batches.len() {
                for next in batches.iter().skip(step).take(width) {
                    let update = other.update_prepared(next)?;
                    if update.synced != update.step.is_multiple_of(data.spec.sync) {
                        return Err("omitting one copy shifted the target clock".into());
                    }
                }
                omitted.push(observe(data, &other)?);
            }
        }
    }
    identical(agent.model(), reference.model())?;
    identical(agent.target(), reference.target())?;
    if expected.len() != losses.len() || observed.last() != Some(&observe(data, &reference)?) {
        return Err("uninterrupted endpoint differs".into());
    }
    Ok(json!({
        "spec":data.spec, "model_seed":seed, "live":data.live, "legal":data.legal,
        "losses":losses, "observed":observed, "omitted":omitted
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_unrelated_training_modes_and_zero_periods() {
        for input in [
            vec![],
            vec!["12", r#"{"sync":0}"#],
            vec!["12", r#"{"method":"returns"}"#],
            vec!["12", r#"{"group_steps":2}"#],
            vec!["12", "{}", "--serve"],
        ] {
            assert!(run(input.into_iter().map(String::from)).is_err());
        }
    }

    #[test]
    fn each_fork_ends_at_the_next_observation_even_for_short_tails() -> Result<()> {
        for (steps, period, main, forks) in [
            (1, 3, vec![0, 1], vec![]),
            (2, 1, vec![0, 1, 2], vec![2]),
            (4, 2, vec![0, 2, 4], vec![4]),
            (5, 2, vec![0, 2, 4, 5], vec![4, 5]),
        ] {
            let data = Problem::new(Spec {
                batch: 3,
                hidden: 5,
                steps,
                sync: period,
                ..Spec::default()
            })?;
            let trace = trace(&data, 12)?;
            let times = |key| -> Result<Vec<u64>> {
                trace
                    .get(key)
                    .and_then(Value::as_array)
                    .ok_or("missing trace")?
                    .iter()
                    .map(|r| {
                        r.get("step")
                            .and_then(Value::as_u64)
                            .ok_or_else(|| "missing step".into())
                    })
                    .collect()
            };
            assert_eq!(times("observed")?, main);
            assert_eq!(times("omitted")?, forks);
        }
        Ok(())
    }
}
