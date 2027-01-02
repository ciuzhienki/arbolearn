//! Translate observations and sampled model steps into the same search protocol. The real task never enters the simulated world.

use super::{DEPTH, LIMIT, Measurement, Result, Trial};
use arbolearn::game::Player;
use arbolearn::rl::{Discrete, Env, Step};
use arbolearn::rng::Rng;
use arbolearn::sampled::{Game, Turn};
use arbolearn::utility::Backup;
use std::cell::{Cell, RefCell};
use std::hash::Hash;

#[cfg(test)]
#[path = "metered.rs"]
mod metered;

pub(super) trait View: Clone {
    type Action: Copy;
    type Key: Eq + Hash;
    fn key(&self) -> Self::Key;
    fn count(&self) -> usize;
    fn action(&self, index: usize) -> Option<Self::Action>;
    const GENERATED: bool = false;
}

impl<S: Clone + Hash + Eq, A: Copy> View for Discrete<S, A> {
    type Action = A;
    type Key = S;
    fn key(&self) -> S {
        self.state.clone()
    }
    fn count(&self) -> usize {
        self.actions.len()
    }
    fn action(&self, index: usize) -> Option<A> {
        self.actions.get(index).copied()
    }
}

// A continuous root samples a fresh proposal for each widened slot.
impl View for [f32; 3] {
    type Action = [f32; 1];
    type Key = [u32; 3];
    const GENERATED: bool = true;
    fn key(&self) -> Self::Key {
        self.map(f32::to_bits)
    }
    fn count(&self) -> usize {
        0
    }
    fn action(&self, index: usize) -> Option<Self::Action> {
        Some([4. * Rng::new(index as u64).open01() as f32 - 2.])
    }
}

type Model<'a, O> =
    dyn Fn(&O, &<O as View>::Action, &mut Rng, usize) -> Result<(Step<O>, usize)> + 'a;

struct World<'a, O: View> {
    observation: O,
    model: &'a Model<'a, O>,
    remaining: usize,
    rng: Rng,
    edge: Option<Backup<f64>>,
    simulated: &'a Cell<usize>,
    failure: &'a RefCell<Option<Box<dyn std::error::Error>>>,
}

impl<O: View> World<'_, O> {
    fn advance(&mut self, slots: &[usize]) -> Result<()> {
        let [slot] = slots else {
            return Err("expected one action".into());
        };
        let action = self
            .observation
            .action(*slot)
            .ok_or("invalid simulated slot")?;
        let (row, duration) =
            (self.model)(&self.observation, &action, &mut self.rng, self.remaining)?;
        if !(1..=self.remaining).contains(&duration) || !(0.0..=1.0).contains(&row.discount) {
            return Err("invalid duration or discount".into());
        }
        self.simulated.set(self.simulated.get() + duration);
        self.edge = Some(row.backup(1.));
        self.remaining = if row.end.done() {
            0
        } else {
            self.remaining - duration
        };
        self.observation = row.observation;
        Ok(())
    }
}

impl<O: View> Game for World<'_, O> {
    type Action = usize;
    type Key = (usize, O::Key);
    type Utility = f64;

    fn turn(&self) -> Turn<f64> {
        if self.remaining == 0 {
            Turn::Terminal(0.)
        } else {
            Turn::Decision(0)
        }
    }
    fn information(&self, _: Player) -> Self::Key {
        (self.remaining, self.observation.key())
    }
    fn generated(&self, _: Player) -> bool {
        O::GENERATED
    }
    fn action_count(&self, _: Player) -> usize {
        self.observation.count()
    }
    fn action(&self, _: Player, index: usize) -> usize {
        index
    }
    fn play(&mut self, actions: &[usize]) {
        if let Err(error) = self.advance(actions) {
            *self.failure.borrow_mut() = Some(error);
            self.remaining = 0;
            self.edge = Some(Backup {
                reward: f64::NAN,
                discount: 0.,
            });
        }
    }
    fn last_transition(&self) -> Option<Backup<f64>> {
        self.edge
    }
}

pub(super) type Leaf<'a, O> = dyn Fn(&O, usize) -> f64 + 'a;

pub(super) fn choose<O: View>(
    trial: Trial,
    state: &O,
    seed: u64,
    available: usize,
    model: &Model<'_, O>,
    simulated: &Cell<usize>,
    leaf: Option<&Leaf<'_, O>>,
) -> Result<O::Action> {
    let failure = RefCell::new(None);
    let world = |rng: &mut Rng| World {
        observation: state.clone(),
        model,
        rng: Rng::new(rng.next_u64()),
        remaining: available.min(DEPTH),
        edge: None,
        simulated,
        failure: &failure,
    };
    let outcome = if let Some(value) = leaf {
        arbolearn::sampled::search(0, trial.config(seed), world, |world, _| {
            value(&world.observation, world.remaining)
        })
        .map_err(Into::into)
        .and_then(|out| trial.validated(out))
    } else {
        trial.search(0, seed, world)
    };
    if let Some(error) = failure.take() {
        return Err(error);
    }
    let slot = outcome?.best().ok_or("empty root")?;
    Ok(state.action(slot).ok_or("unavailable action")?)
}

pub(super) fn episode<O: View>(
    trial: Trial,
    mut state: O,
    mut real: impl FnMut(&O, &O::Action, &mut Rng, usize) -> Result<(Step<O>, usize)>,
    model: &Model<'_, O>,
) -> Result<Measurement> {
    let [_, mut live, mut search] = trial.streams();
    let mut result = Measurement::default();
    let simulated = Cell::new(0);
    while result.real < LIMIT {
        let available = LIMIT - result.real;
        let action = choose(
            trial,
            &state,
            search.next_u64(),
            available,
            model,
            &simulated,
            None,
        )?;
        let (next, duration) = real(&state, &action, &mut live, available)?;
        if !(1..=available).contains(&duration) {
            return Err("invalid real duration".into());
        }
        result.score += next.reward;
        result.real += duration;
        result.roots += 1;
        if next.end.done() {
            break;
        }
        state = next.observation;
    }
    result.simulated = simulated.get();
    Ok(result)
}

pub(super) fn primitive<O: View, E: Env<Observation = O, Action = O::Action, Reward = f64>>(
    trial: Trial,
    mut env: E,
    model: impl Fn(&O, &O::Action, &mut Rng) -> Result<Step<O>>,
) -> Result<Measurement>
where
    Box<dyn std::error::Error>: From<E::Error>,
{
    let [mut reset, _, _] = trial.streams();
    let first = env.reset(&mut reset)?;
    episode(
        trial,
        first,
        |_, a, rng, _| Ok((env.step(a, rng)?, 1)),
        &|s, a, rng, _| Ok((model(s, a, rng)?, 1)),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BUDGET;

    #[test]
    fn rollout_limits_count_primitive_time_and_reject_empty_edges() -> Result<()> {
        let trial = Trial {
            seed: 3,
            budget: BUDGET,
        };
        let observation = || Discrete::new((), [0usize]);
        let advance = |_: &Discrete<(), usize>, _: &usize, _: &mut Rng, remaining: usize| {
            let duration = remaining.min(5);
            Ok((Step::new(observation(), duration as f64), duration))
        };
        let row = episode(trial, observation(), advance, &advance)?;
        assert_eq!(row.real, LIMIT);
        assert_eq!(row.score, LIMIT as f64);
        assert_eq!(row.roots, LIMIT.div_ceil(5));
        let steps: usize = (0..LIMIT).step_by(5).map(|s| (LIMIT - s).min(DEPTH)).sum();
        assert_eq!(row.simulated, steps * BUDGET as usize);
        let empty = |_: &Discrete<(), usize>, _: &usize, _: &mut Rng, _: usize| {
            Ok((Step::new(observation(), 0.), 0))
        };
        assert!(episode(trial, observation(), advance, &empty).is_err());
        assert!(episode(trial, observation(), empty, &advance).is_err());
        Ok(())
    }
}
