//! Compare fixed and time-aware proposals from one interaction log.

use super::{
    Empirical, EnvExt, FirstVisits, GAMMA, Instant, LIMIT, Panel, Report, Result, Rule, Skills,
    Target, Validation, View, Write, estimate, oracle, selection,
};
use arbolearn::rl::{
    ActionEvaluator,
    mdp::{Branch, Mdp},
};

struct Gate {
    // Each entry is a source key, so this table requires exactly one skill.
    open: Vec<Vec<bool>>,
    hidden: usize,
}

impl Gate {
    fn closed(source: &Skills<usize>, states: usize) -> Result<Self> {
        let [skill] = source.entries() else {
            return Err("countdown requires one source skill".into());
        };
        let hidden = (0..)
            .find(|s| !skill.policy.contains_key(s) && !skill.goals.contains(s))
            .ok_or("missing inactive key")?;
        Ok(Self {
            open: vec![vec![false; states]; LIMIT],
            hidden,
        })
    }

    fn fit(source: &Skills<usize>, model: &Mdp) -> Result<Self> {
        let mut gate = Self::closed(source, model.states())?;
        let commands = estimate::commands(source, model);
        let queries = estimate::queries(&commands);
        if queries.is_empty() {
            return Ok(gate);
        }
        let layers = model.countdown(GAMMA, LIMIT, Rule::EpsilonGreedy(1.), None)?;
        for (allowed, mut policy) in gate.open.iter_mut().zip(layers) {
            let estimates = policy.evaluate_actions(&queries)?;
            if estimates.len() != commands.len() {
                return Err("incomplete countdown estimates".into());
            }
            for (&(key, _), value) in commands.keys().zip(estimates) {
                *allowed.get_mut(key).ok_or("unknown command")? = value.q > value.value;
            }
        }
        Ok(gate)
    }

    fn continuation(source: &Skills<usize>, model: &Mdp) -> Result<Self> {
        let mut gate = Self::closed(source, model.states())?;
        let graph = control_model(source, model)?;
        let layers = graph.countdown(GAMMA, LIMIT, Rule::Argmax, None)?;
        for (allowed, layer) in gate.open.iter_mut().zip(layers) {
            let tail = layer.source.continuation();
            for (key, admit) in allowed.iter_mut().enumerate() {
                // At a start the command has exactly the same outcome law as
                // in the running copy. Source eligibility still controls entry.
                let running = 2 * key + 1;
                if graph.outcomes(running, 1).is_some() {
                    *admit = graph.action_value(running, 1, GAMMA, tail)?
                        > graph.action_value(running, 0, GAMMA, tail)?;
                }
            }
        }
        Ok(gate)
    }

    fn allows(&self, remaining: usize, key: usize) -> bool {
        remaining
            .checked_sub(1)
            .and_then(|i| self.open.get(i))
            .and_then(|row| row.get(key))
            .copied()
            .unwrap_or(false)
    }

    fn task<E: Target>(&self, task: &E) -> impl Target<Error = E::Error> {
        // Count below the option wrapper. A disabled command looks like
        // an unrecognized key to the skill. No primitive labels change.
        task.clone()
            .with_memory(LIMIT, move |left, previous, mut view: View| {
                if previous.is_some() {
                    *left = left.saturating_sub(1);
                }
                if !self.allows(*left, view.state) {
                    view.state = self.hidden;
                }
                view
            })
    }
}

// Slot zero draws a fallback primitive and hands back control. Slot one
// executes a source command, carrying the running bit into the next state.
// The graph is compiled only from the learned model and the frozen skill.
fn control_model(source: &Skills<usize>, model: &Mdp) -> Result<Mdp> {
    let mut uniform = Vec::with_capacity(model.states());
    for key in 0..model.states() {
        let legal = model.legal(key).ok_or("unknown key")?;
        let mut row = vec![0.; model.actions()];
        for &action in legal {
            *row.get_mut(action).ok_or("unknown slot")? = 1. / legal.len() as f64;
        }
        uniform.push(row);
    }
    let fallback = model.policy_model(&uniform)?;
    let redirect = |outcomes: &[Branch], running: bool| {
        outcomes
            .iter()
            .map(|b| Branch {
                next: 2 * b.next + usize::from(running),
                ..*b
            })
            .collect::<Vec<_>>()
    };
    let mut rows = Vec::with_capacity(2 * model.states());
    for key in 0..model.states() {
        let view = View::new(key, model.legal(key).ok_or("unknown key")?);
        let idle = redirect(fallback.outcomes(key, 0).unwrap_or_default(), false);
        for running in [false, true] {
            let command = match oracle::primitive(source, &view, running)? {
                Some(a) => redirect(model.outcomes(key, a).ok_or("invalid command")?, true),
                None => Vec::new(),
            };
            rows.push(vec![idle.clone(), command]);
        }
    }
    Ok(Mdp::new(2 * model.start(), rows)?)
}

pub(super) fn header(out: &mut dyn Write, timing: bool, continuation: bool) -> std::io::Result<()> {
    if timing {
        writeln!(
            out,
            "task,collection_seed,training_steps,missing,shared_ns,fixed_ns,clock_ns{}",
            if continuation { ",continuation_ns" } else { "" }
        )
    } else {
        writeln!(
            out,
            "method,training_steps,missing,proposal_mean,proposal_se,task,collection_seed,selected_policy,uniform,source_delta,observed_delta,selected_delta"
        )
    }
}

fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<(T, u128)> {
    let start = Instant::now();
    Ok((f()?, start.elapsed().as_nanos()))
}

pub(super) fn compare(
    name: &str,
    task: &impl Target,
    source: &Skills<usize>,
    first: u64,
    report: &mut Report<'_>,
    states: usize,
    model: impl FnOnce() -> Result<oracle::Audit>,
) -> Result<()> {
    let original = source.entries().first().ok_or("no source skill")?.id;
    let ((fit, samples), shared_ns) = timed(|| {
        let mut fit = Empirical::new(states, 4)?;
        let samples = FirstVisits::collect(task, first, Some(&mut fit))?;
        Ok((fit, samples))
    })?;
    let missing = fit.missing().count();
    let fixed = || timed(|| estimate::refine(source, &samples, Some(&fit)));
    let extended = matches!(report.panel, Panel::Continuation { .. });
    let clock = |use_skill: bool| {
        timed(|| {
            if missing != 0 {
                return Ok(None);
            }
            let snapshot = fit.snapshot(samples.start.ok_or("empty log")?)?;
            if use_skill {
                Gate::continuation(source, &snapshot).map(Some)
            } else {
                Gate::fit(source, &snapshot).map(Some)
            }
        })
    };
    let extra = || extended.then(|| clock(true)).transpose();
    let ((local, fixed_ns), clock, continuation) = if (first / 100_000).is_multiple_of(2) {
        (fixed()?, clock(false)?, extra()?)
    } else {
        let result = extra()?;
        let gate = clock(false)?;
        (fixed()?, gate, result)
    };
    let gates =
        std::iter::once(("clock", clock)).chain(continuation.map(|entry| ("continuation", entry)));
    if matches!(
        report.panel,
        Panel::Clock { timing: true, .. } | Panel::Continuation { timing: true, .. }
    ) {
        write!(
            report.out,
            "{name},{first},{},{missing},{shared_ns},{fixed_ns}",
            samples.steps
        )?;
        for (_, (_, elapsed)) in gates {
            write!(report.out, ",{elapsed}")?;
        }
        writeln!(report.out)?;
        return Ok(());
    }
    let validation = Validation::new(task, first + 10_000)?;
    let (_, direct) = validation.check(source)?;
    let (_, fixed) = validation.check(&local)?;
    let control = selection::select(original, &direct, &fixed)?;
    let mut frozen = vec![("fixed", control, fixed.clone(), None)];
    for (label, (gate, _)) in gates {
        let evidence = match &gate {
            Some(gate) => validation.check_on(&gate.task(task), source)?.1,
            // Missing evidence forces the same fallback. Reuse its validation.
            None => fixed.clone(),
        };
        let choice = selection::select(original, &direct, &evidence)?;
        frozen.push((label, choice, evidence, gate));
    }

    // Only the final audit can access the target model.
    let audit = model()?;
    let uniform = audit.value(None)?;
    let initial = audit.value(Some(source))? - uniform;
    let baseline = audit.value(Some(&local))? - uniform;
    for (label, choice, evidence, gate) in frozen {
        let gain = match gate {
            Some(gate) => audit.countdown(source, |h, key| gate.allows(h, key))? - uniform,
            None => baseline,
        };
        let (mean, se) = evidence
            .first()
            .map_or((0., 0.), |e| (e.branch.value, e.se));
        write!(
            report.out,
            "{label},{},{missing},{mean},{se},",
            samples.steps
        )?;
        choice.report(name, first, uniform, initial, gain, report)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::observed::{CORRIDOR, FrozenLake, LOWER};
    use arbolearn::{
        rl::{Env, mdp::Branch, options::Options},
        rng::Rng,
    };
    use std::num::NonZeroUsize;

    #[test]
    fn a_delayed_gain_expires_and_ties_never_open_a_command() -> Result<()> {
        let (source, _, _) = crate::discover()?;
        let mut start = vec![vec![Branch::new(1., 2, 1.)]; 4];
        *start.get_mut(2).ok_or("source action")? = vec![Branch::new(1., 1, 0.)];
        let delay = vec![vec![Branch::new(1., 2, 3.)]; 4];
        let model = Mdp::new(0, vec![start, delay, vec![vec![]; 4]])?;
        for gate in [
            Gate::fit(&source, &model)?,
            Gate::continuation(&source, &model)?,
        ] {
            assert!(gate.allows(2, 0));
            assert!(!gate.allows(1, 0));
            assert!(!gate.allows(0, 0));
            assert!(!gate.allows(1, 1));
            assert!(!gate.allows(LIMIT, 1));
            assert!(!gate.allows(LIMIT, 4));
        }
        Ok(())
    }

    #[test]
    fn continuation_requires_a_live_option_at_the_last_command() -> Result<()> {
        let (source, _, _) = crate::discover()?;
        let model = FrozenLake::new(&[CORRIDOR, LOWER], 0.9, LIMIT)?.model()?;
        let graph = control_model(&source, &model)?;
        assert_eq!(graph.legal(20), Some([0].as_slice()));
        assert_eq!(graph.legal(21), Some([0, 1].as_slice()));
        for slot in 0..2 {
            let outcomes = graph.outcomes(21, slot).ok_or("missing edge")?;
            assert!(outcomes.iter().all(|b| b.next % 2 == slot));
        }
        Ok(())
    }

    #[test]
    fn the_future_skill_changes_the_best_choice_on_the_near_corridor() -> Result<()> {
        let (source, _, _) = crate::discover()?;
        for success in [1., 0.9] {
            let model = FrozenLake::new(&["SFHFFFFFFFFG", LOWER], success, LIMIT)?.model()?;
            let clock = Gate::fit(&source, &model)?;
            let decision = Gate::continuation(&source, &model)?;
            let audit = oracle::Audit::new(model.clone(), std::convert::identity);
            let fixed = audit.countdown(&source, |_, s| clock.allows(LIMIT, s))?;
            let timed = audit.countdown(&source, |h, s| clock.allows(h, s))?;
            let deployed = audit.countdown(&source, |h, s| decision.allows(h, s))?;
            let graph = control_model(&source, &model)?;
            let optimum = graph.lookahead(GAMMA, LIMIT + 1, Rule::Argmax, None)?;
            let value = *optimum
                .source
                .continuation()
                .get(graph.start())
                .ok_or("start")?;
            assert!((deployed - value).abs() < 1e-12);
            assert!(deployed + 1e-12 >= fixed.max(timed));
            if success == 1. {
                let open = (1..=LIMIT).filter(|&h| clock.allows(h, 0));
                assert!(open.eq(13..=28));
                assert!(!decision.allows(24, 0));
                let suppressed = audit.countdown(&source, |h, s| s != 0 && clock.allows(h, s))?;
                assert!((suppressed - fixed).abs() < 1e-12);
                assert!(timed < fixed && fixed < deployed);
            }
        }
        Ok(())
    }

    #[test]
    fn the_episode_clock_runs_through_handoffs_and_resets_only_between_episodes() -> Result<()> {
        let (source, _, _) = crate::discover()?;
        let id = source.entries().first().ok_or("missing skill")?.id;
        let lake = FrozenLake::new(&[CORRIDOR, LOWER], 1., LIMIT)?;
        let mut gate = Gate::fit(&source, &lake.model()?)?;
        // Permit the skill on the first, second and fourth primitive steps.
        for (elapsed, row) in gate.open.iter_mut().rev().enumerate() {
            row.fill(matches!(elapsed, 0 | 1 | 3));
        }
        let options = Options::new(&source, GAMMA, NonZeroUsize::new(LIMIT).ok_or("limit")?)?;
        let mut env = options.environment(gate.task(&lake), 0);
        let mut rng = Rng::new(19);
        for _ in 0..2 {
            assert!(env.reset(&mut rng)?.actions.contains(&id));
            assert!(!env.step(&id, &mut rng)?.observation.actions.contains(&id));
            assert_eq!(env.elapsed(), 2);
            assert!(env.step(&2, &mut rng)?.observation.actions.contains(&id));
            assert_eq!(env.elapsed(), 3);
            assert!(!env.step(&id, &mut rng)?.observation.actions.contains(&id));
            assert_eq!(env.elapsed(), 4);
        }
        Ok(())
    }
}
