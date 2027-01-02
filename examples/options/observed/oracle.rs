//! Score frozen table skills exactly for finite targets after selection from interaction data.

use super::{GAMMA, LIMIT, Result, Skills, View};
use arbolearn::rl::{
    mdp::{Branch, Mdp},
    options::{Call, Command, Controller},
};
use std::collections::BTreeMap;

pub(super) struct Audit {
    model: Mdp,
    // Keep the original slot order while mapping state and action labels.
    project: fn(View) -> View,
}

struct Product {
    model: Mdp,
    policy: Vec<Vec<f64>>,
    commands: Vec<Option<(usize, usize)>>,
}

impl Product {
    fn value(&self) -> Result<f64> {
        self.model
            .evaluate_mixture(&self.policy, GAMMA, LIMIT)?
            .get(self.model.start())
            .copied()
            .ok_or_else(|| "missing start".into())
    }
}

pub(super) struct Effect {
    pub full_horizon: f64,
    pub minimum: f64,
    pub maximum: f64,
    pub visits: f64,
    pub contribution: f64,
}

impl Audit {
    pub(super) fn new(model: Mdp, project: fn(View) -> View) -> Self {
        Self { model, project }
    }

    pub(super) fn value(&self, candidate: Option<&Skills<usize>>) -> Result<f64> {
        self.product(candidate)?.value()
    }

    fn product(&self, candidate: Option<&Skills<usize>>) -> Result<Product> {
        self.product_for(2, |view, running| match candidate {
            Some(controller) => Ok(primitive(controller, view, running != 0)?.map(|a| (1, a))),
            None => Ok(None),
        })
    }

    // Each library has one skill. Mode zero is idle. An active skill gets
    // first refusal even outside its starts. Finish takes no primitive step,
    // so retry the ordered menu on this very observation.
    #[cfg(test)]
    pub(super) fn prioritized(&self, order: &[&Skills<usize>]) -> Result<f64> {
        assert!(order.iter().all(|library| library.entries().len() <= 1));
        self.product_for(order.len() + 1, |view, running| {
            if let Some(i) = running.checked_sub(1)
                && let Some(a) = primitive(order.get(i).ok_or("missing skill")?, view, true)?
            {
                return Ok(Some((running, a)));
            }
            for (i, library) in order.iter().enumerate() {
                if let Some(a) = primitive(library, view, false)? {
                    return Ok(Some((i + 1, a)));
                }
            }
            Ok(None)
        })?
        .value()
    }

    fn product_for(
        &self,
        modes: usize,
        choose: impl Fn(&View, usize) -> Result<Option<(usize, usize)>>,
    ) -> Result<Product> {
        let model = &self.model;
        let mut dynamics = Vec::with_capacity(modes * model.states());
        let mut policy = Vec::with_capacity(modes * model.states());
        let mut commands = Vec::with_capacity(modes * model.states());
        for state in 0..model.states() {
            let actions = model.legal(state).ok_or("missing state")?;
            let view = (self.project)(View::new(state, actions.to_vec()));
            for running in 0..modes {
                let command = choose(&view, running)?;
                let mode = command.map_or(0, |(next, _)| next);
                commands.push(command.map(|(_, a)| (view.state, a)));
                let chosen = if let Some((_, label)) = command {
                    let slot = view
                        .actions
                        .iter()
                        .position(|&a| a == label)
                        .ok_or("illegal command")?;
                    Some(*actions.get(slot).ok_or("missing slot")?)
                } else {
                    None
                };
                let mut row = vec![Vec::new(); model.actions()];
                let mut probabilities = vec![0.; model.actions()];
                for &action in actions {
                    // A uniform draw may match a skill's command. It always returns to idle.
                    let outcomes = model.outcomes(state, action).ok_or("missing action")?;
                    let next = row.get_mut(action).ok_or("outside row")?;
                    next.extend(outcomes.iter().map(|b| Branch {
                        next: modes * b.next + mode,
                        ..*b
                    }));
                    *probabilities.get_mut(action).ok_or("outside menu")? =
                        chosen.map_or(1. / actions.len() as f64, |a| f64::from(a == action));
                }
                dynamics.push(row);
                policy.push(probabilities);
            }
        }
        Ok(Product {
            model: Mdp::new(modes * model.start(), dynamics)?,
            policy,
            commands,
        })
    }

    // Back up the active or fallback row for each decision. Both products
    // share the joint state indices, but have different continuation bits.
    pub(super) fn countdown(
        &self,
        source: &Skills<usize>,
        allows: impl Fn(usize, usize) -> bool,
    ) -> Result<f64> {
        let active = self.product(Some(source))?;
        let fallback = self.product(None)?;
        let mut tail = vec![0.; active.model.states()];
        let mut head = tail.clone();
        for h in 1..=LIMIT {
            for (state, (value, command)) in head.iter_mut().zip(&active.commands).enumerate() {
                let row = if command.is_some_and(|(key, _)| allows(h, key)) {
                    &active
                } else {
                    &fallback
                };
                let policy = row.policy.get(state).ok_or("missing decision")?;
                *value = 0.;
                for (action, &p) in policy.iter().enumerate() {
                    if p > 0. {
                        *value += p * row.model.action_value(state, action, GAMMA, &tail)?;
                    }
                }
            }
            std::mem::swap(&mut head, &mut tail);
        }
        tail.get(active.model.start())
            .copied()
            .ok_or_else(|| "missing start".into())
    }

    // The expected difference telescopes into discounted command counts times their advantages under uniform continuation. A uniform fallback has zero average advantage. Its actions still affect later occupancy.
    pub(super) fn effects(
        &self,
        skills: &Skills<usize>,
        expected: f64,
    ) -> Result<BTreeMap<(usize, usize), Effect>> {
        let skill = self.product(Some(skills))?;
        // The fallback ignores the running bit, so both copies of a physical state use the same uniform policy.
        let comparison = skill.model.compare_mixtures(
            &self.product(None)?.policy,
            &skill.policy,
            GAMMA,
            LIMIT,
        )?;
        // A countdown with `h + 1` steps exposes the uniform value with `h` steps left. Share these sweeps across all commands and both running states.
        let layers = self
            .model
            .countdown(GAMMA, LIMIT + 1, super::Rule::Visits, None)?;
        let mut effects = BTreeMap::new();
        for (joint, ((command, probabilities), row)) in skill
            .commands
            .iter()
            .zip(&skill.policy)
            .zip(&comparison.states)
            .enumerate()
        {
            let Some(key) = command else { continue };
            if row.discounted_visits == 0. {
                continue;
            }
            let state = joint / 2;
            let action = probabilities
                .iter()
                .position(|&p| p == 1.)
                .ok_or("missing command")?;
            let effect = effects.entry(*key).or_insert(Effect {
                full_horizon: 0.,
                minimum: f64::INFINITY,
                maximum: f64::NEG_INFINITY,
                visits: 0.,
                contribution: 0.,
            });
            effect.visits += row.discounted_visits;
            effect.contribution += row.contribution;
            for (tail, head) in layers.iter().zip(layers.iter().skip(1)) {
                let q =
                    self.model
                        .action_value(state, action, GAMMA, tail.source.continuation())?;
                let gain = q - head
                    .source
                    .continuation()
                    .get(state)
                    .ok_or("missing value")?;
                effect.minimum = effect.minimum.min(gain);
                effect.maximum = effect.maximum.max(gain);
                effect.full_horizon = gain;
            }
        }
        let total = effects.values().map(|e| e.contribution).sum::<f64>();
        if !total.is_finite() || (total - expected).abs() > 1e-10 * (1. + expected.abs()) {
            return Err("command effects do not reconstruct the expected return difference".into());
        }
        Ok(effects)
    }
}

// Learned table skills consult the current key and legal mask. They ignore elapsed time and seeds. The option limit equals the episode horizon, so a single running bit supplies all necessary memory.
pub(super) fn primitive(
    mut library: &Skills<usize>,
    view: &View,
    running: bool,
) -> Result<Option<usize>> {
    let Some(skill) = library.entries().first() else {
        return Ok(None);
    };
    let id = skill.id;
    if !running {
        let mut menu = Vec::new();
        library.offer(view, &mut menu);
        if !menu.contains(&id) {
            return Ok(None);
        }
    }
    let mut commands = Vec::new();
    library.commands(
        &[Call {
            observation: view,
            option: &id,
            lane: 0,
            elapsed: usize::from(running),
            seed: 0,
        }],
        &mut commands,
    )?;
    match commands.as_slice() {
        [Command::Act(a)] => Ok(Some(*a)),
        [Command::Finish] if running => Ok(None),
        _ => Err("inconsistent initiation or continuation".into()),
    }
}

#[test]
fn finishing_the_route_requires_continuation_beyond_the_last_start() -> Result<()> {
    use super::{CORRIDOR, FrozenLake, HAZARD, LOWER};
    let (source, _, _) = crate::discover()?;
    let last = View::new(10, [0, 1, 2, 3]);
    assert_eq!(primitive(&source, &last, false)?, None);
    assert_eq!(primitive(&source, &last, true)?, Some(2));
    for (row, expected) in [(CORRIDOR, GAMMA.powi(10)), (HAZARD, 0.)] {
        let lake = FrozenLake::new(&[row, LOWER], 1., LIMIT)?;
        let task = Audit::new(lake.model()?, std::convert::identity);
        assert!((task.value(Some(&source))? - expected).abs() < 1e-12);
        let uniform: Vec<_> = (0..task.model.states())
            .map(|s| match task.model.legal(s) {
                Some([]) => [0.; 4],
                _ => [0.25; 4],
            })
            .collect();
        let values = task.model.evaluate_mixture(&uniform, GAMMA, LIMIT)?;
        assert!((task.value(None)? - values.first().ok_or("start")?).abs() < 1e-12);
        let effects = task.effects(&source, expected - task.value(None)?)?;
        assert_eq!(effects.len(), if row == CORRIDOR { 11 } else { 5 });
        for ((key, command), effect) in effects {
            assert_eq!(command, 2);
            assert!((effect.visits - GAMMA.powi(key as i32)).abs() < 1e-12);
        }
    }
    Ok(())
}

#[test]
fn slip_changes_the_sign_of_local_advantages() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let scorer = Audit::new(super::CliffWalking::slippery().model()?, super::aligned);
    let change = scorer.value(Some(&source))? - scorer.value(None)?;
    assert!(change < 0.);
    let effects = scorer.effects(&source, change)?;
    assert_eq!(effects.len(), 11);
    for ((key, action), row) in effects {
        assert_eq!(action, 2);
        assert!(row.minimum < 0.);
        if key <= 8 {
            assert!(row.maximum < 1e-11);
            assert!(row.contribution < 0.);
        } else {
            assert!(row.maximum > 0.);
        }
    }
    Ok(())
}

#[test]
fn countdown_matches_both_static_controls_across_tasks() -> Result<()> {
    use super::{CORRIDOR, CliffWalking, FrozenLake, LOWER, aligned};
    let (source, _, _) = crate::discover()?;
    for audit in [
        Audit::new(CliffWalking::slippery().model()?, aligned),
        Audit::new(CliffWalking::default().model()?, aligned),
        Audit::new(
            FrozenLake::new(&[CORRIDOR, LOWER], 0.9, LIMIT)?.model()?,
            std::convert::identity,
        ),
    ] {
        for open in [false, true] {
            let actual = audit.countdown(&source, |_, _| open)?;
            let expected = audit.value(open.then_some(&source))?;
            assert!((actual - expected).abs() < 1e-12 * (1. + expected.abs()));
        }
    }
    Ok(())
}

#[test]
fn countdown_isolates_the_late_arrival_loss_of_column_nine() -> Result<()> {
    let (source, _, _) = crate::discover()?;
    let only_nine = source.refined(|_, &s, _| -> Result<_> { Ok((s == 9).then_some(1.)) })?;
    let audit = Audit::new(super::CliffWalking::slippery().model()?, super::aligned);
    let uniform = audit.value(None)?;
    let fixed = audit.value(Some(&only_nine))? - uniform;
    assert!(fixed < 0.);
    // Diagnostic only. Column nine maps to state 33, right to action 1.
    // Remove model error without exposing this information to training.
    let layers = audit
        .model
        .countdown(GAMMA, LIMIT + 1, super::Rule::Visits, None)?;
    let mut open = vec![false];
    for (tail, head) in layers.iter().zip(layers.iter().skip(1)) {
        let q = audit
            .model
            .action_value(33, 1, GAMMA, tail.source.continuation())?;
        let value = *head.source.continuation().get(33).ok_or("cliff state")?;
        open.push(q > value);
    }
    assert_eq!(open.get(1), Some(&false));
    assert_eq!(open.get(LIMIT), Some(&true));
    let timed = audit.countdown(&only_nine, |h, _| open.get(h).copied().unwrap_or(false))?;
    assert!(timed > uniform);
    Ok(())
}

#[test]
fn countdown_changes_the_sign_of_a_move_when_the_future_skill_is_available() -> Result<()> {
    use super::{FrozenLake, LOWER};
    let (source, _, _) = crate::discover()?;
    let lake = FrozenLake::new(&["SFHFFFFFFFFG", LOWER], 1., LIMIT)?;
    let audit = Audit::new(lake.model()?, std::convert::identity);
    // The fixed dry policy keeps the commands beyond the hole at key 2.
    let fixed = source.refined(|_, &s, _| -> Result<_> { Ok((s > 2).then_some(1.)) })?;
    let command = audit.product(Some(&source))?;
    let advantage = |tail_policy| -> Result<f64> {
        let tail = audit.product(tail_policy)?;
        let values = tail.model.evaluate_mixture(&tail.policy, GAMMA, 23)?;
        let start = command.model.start();
        let right = command.model.action_value(start, 2, GAMMA, &values)?;
        // Neither tail policy starts an option at key 0, so its first step
        // here is exactly the uniform draw with 24 primitive steps left.
        let baseline = tail.model.evaluate_mixture(&tail.policy, GAMMA, 24)?;
        Ok(right - baseline.get(start).ok_or("missing start")?)
    };
    assert!((advantage(None)? - 0.000_015_280_032_873_15).abs() < 1e-12);
    assert!((advantage(Some(&fixed))? + 0.004_047_890_343_593).abs() < 1e-12);
    Ok(())
}
