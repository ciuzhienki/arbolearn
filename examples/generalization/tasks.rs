//! The models here translate task semantics. They share the same search, visit limits, cutoffs and readout in `control`.

use super::{LIMIT, Measurement, Panel, Result, Trial, control, cue, transfer};
use arbolearn::rl::{
    Discrete, Env, EnvExt, Step,
    mdp::Mdp,
    options::{Input, Options, Skills},
};
use arbolearn_envs::{CartPole, CliffWalking, Pendulum};
use std::{cell::RefCell, num::NonZeroUsize};

fn cart(trial: Trial) -> Result<Measurement> {
    // Preserve every observed float bit in the information key. The forecast reconstructs the public state without cloning the live task.
    let task = CartPole::default()
        .map_observation(|obs| Discrete::new(obs.state.map(f32::to_bits), obs.actions));
    control::primitive(trial, task, |obs, action, _| {
        let state = obs.state.map(|x| f64::from(f32::from_bits(x)));
        let step = CartPole::simulate(state, *action)?;
        let actions = if step.end.done() { vec![] } else { vec![0, 1] };
        Ok(step.map_observation(|s| Discrete::new(s.map(|v| (v as f32).to_bits()), actions)))
    })
}

fn pendulum(trial: Trial) -> Result<Measurement> {
    control::primitive(trial, Pendulum::default(), |obs, a, _| {
        Ok(Pendulum::predict(*obs, *a)?)
    })
}

fn delayed(trial: Trial, remember: bool) -> Result<Measurement> {
    let [reset, _, _] = trial.streams();
    delayed_with_reset(trial, remember, reset)
}

pub(super) fn delayed_with_reset(
    trial: Trial,
    remember: bool,
    mut reset: arbolearn::rng::Rng,
) -> Result<Measurement> {
    use cue::{Action, Light, Screen};
    let mut light = Light::new(12);
    let [_, mut live, _] = trial.streams();
    let Screen::Flash(bit) = light.reset(&mut reset)? else {
        return Err("missing cue".into());
    };
    let mut waits = 0;
    loop {
        let step = light.step(&Action::Wait, &mut live)?;
        waits += 1;
        if step.observation == Screen::Choose {
            break;
        }
    }
    // Only remembered public history enters the sampler. The blind negative control redraws the hidden bit independently in each world.
    let state = Discrete::new(remember.then_some(bit), [false, true]);
    let mut result = control::episode(
        trial,
        state,
        |_, a, rng, _| {
            Ok((
                light
                    .step(&Action::Choose(*a), rng)?
                    .map_observation(|_| Discrete::new(None, [])),
                1,
            ))
        },
        &|s, a, rng, _| {
            let guess = s.state.unwrap_or_else(|| rng.open01() < 0.5);
            Ok((
                Step::terminal(Discrete::new(None, []), f64::from(guess == *a)),
                1,
            ))
        },
    )?;
    result.real += waits;
    Ok(result)
}

// Both the live task and simulator stop a macro exactly at their primitive time limits. An option uses a single outer root action.
type View = Discrete<usize, usize>;
pub(super) fn traverse(
    options: &mut Options<&Skills<usize>>,
    state: &View,
    action: &usize,
    remaining: usize,
    mut step: impl FnMut(usize, usize) -> Result<Step<View>>,
) -> Result<(Step<View>, usize)> {
    let primitive = Discrete::new(
        state.state,
        state
            .actions
            .iter()
            .copied()
            .filter(|a| *a < 4)
            .collect::<Vec<_>>(),
    );
    let input = Input::new(primitive, *action, 0)
        .with_remaining(NonZeroUsize::new(remaining).ok_or("time")?);
    let result = options.run(input, |s, a| {
        let original = if s.state < 12 {
            s.state + 24
        } else {
            s.state - 12
        };
        step(original, 3 - *a).map(|row| row.map_observation(transfer::aligned))
    })?;
    let mut next = result.next;
    next.observation = options.menu(next.observation)?;
    Ok((next, result.info.duration.get()))
}

fn transferred(trial: Trial, skills: &Skills<usize>, model: &Mdp) -> Result<Measurement> {
    trace_transfer(trial, skills, model, |_| {})
}

pub(super) fn trace_transfer(
    trial: Trial,
    skills: &Skills<usize>,
    model: &Mdp,
    mut record: impl FnMut(usize),
) -> Result<Measurement> {
    let mut real = CliffWalking::default();
    let [mut reset, _, _] = trial.streams();
    let mut live = Options::new(skills, 1., NonZeroUsize::new(LIMIT).ok_or("limit")?)?;
    let simulated = RefCell::new(live.clone());
    let start = live.menu(transfer::aligned(real.reset(&mut reset)?))?;
    control::episode(
        trial,
        start,
        |s, a, rng, cap| {
            traverse(&mut live, s, a, cap, |_, a| {
                record(a);
                Ok(real.step(&a, rng)?)
            })
        },
        &|s, a, rng, cap| {
            traverse(&mut simulated.borrow_mut(), s, a, cap, |k, a| {
                Ok(model.sample(k, a, rng)?)
            })
        },
    )
}

pub(super) fn run(panel: &Panel) -> Result<()> {
    panel.compare("cart-pole", cart)?;
    panel.compare("pendulum", pendulum)?;
    super::lakes::run(panel)?;
    let blind = panel.compare("cue-blind", |trial| delayed(trial, false))?;
    let memory = panel.compare("cue-memory", |trial| delayed(trial, true))?;
    panel.matched("cue memory", &blind, &memory)?;
    let (skills, _, _) = transfer::discover()?;
    if skills.entries().is_empty() {
        return Err("missing source option".into());
    }
    let cliff = CliffWalking::default().model()?;
    let empty = Skills::discover(&[], 4..8)?;
    let primitive = panel.compare("cliff-primitive", |trial| {
        transferred(trial, &empty, &cliff)
    })?;
    let with = panel.compare("cliff-transfer", |trial| {
        transferred(trial, &skills, &cliff)
    })?;
    panel.matched("cliff transfer", &primitive, &with)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BUDGET;

    #[test]
    fn cue_history_survives_forced_waits_and_blind_control_sees_no_clue() -> Result<()> {
        let mut blind = 0.;
        for seed in 0..16 {
            let trial = Trial {
                seed,
                budget: BUDGET,
            };
            let known = delayed(trial, true)?;
            assert_eq!(known.score, 1.);
            assert_eq!((known.real, known.roots), (14, 1));
            blind += delayed(trial, false)?.score;
        }
        assert!(blind > 0. && blind < 16.);
        Ok(())
    }

    #[test]
    fn transferred_skill_stops_at_the_same_primitive_limit_as_search() -> Result<()> {
        let (skills, _, _) = transfer::discover()?;
        let mut options = Options::new(&skills, 1., NonZeroUsize::new(LIMIT).ok_or("limit")?)?;
        let model = CliffWalking::default().model()?;
        let state = options.menu(transfer::aligned(Discrete::new(24, [0, 1, 2, 3])))?;
        let (next, duration) = traverse(&mut options, &state, &4, 3, |s, a| {
            Ok(model.sample(s, a, &mut arbolearn::rng::Rng::new(4))?)
        })?;
        assert_eq!(duration, 3);
        assert_eq!(next.end, arbolearn::rl::End::Truncated);
        assert_eq!(next.observation.state, 3);
        assert_eq!(next.reward, -3.);
        Ok(())
    }
}
