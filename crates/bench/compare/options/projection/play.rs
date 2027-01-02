//! The outer policy decides when to commit. A running skill can continue until the next review.

use super::{BTreeMap, FirstVisits, GAMMA, LIMIT, NonZeroUsize, Result, Target, View};
use crate::adapt::Score;
use arbolearn::{
    rl::{
        End, Env,
        options::{Call, Command, Controller, Options},
    },
    rng::Rng,
};

#[derive(Default)]
pub(super) struct Actor {
    pub keys: usize,
    pub best: BTreeMap<usize, Vec<usize>>,
}

impl Actor {
    pub fn fit(log: FirstVisits) -> Result<Self> {
        let mut actor = Self {
            keys: log.menus.len(),
            ..Self::default()
        };
        for (key, menu) in log.menus {
            if menu.branches.values().any(|b| b.visits() == 0) {
                continue;
            }
            let mut maximum = f64::NEG_INFINITY;
            let mut winners = Vec::new();
            for (action, observations) in menu.branches {
                let score = observations.branch(())?.value;
                if score > maximum {
                    maximum = score;
                    winners.clear();
                }
                if score == maximum {
                    winners.push(action);
                }
            }
            actor.best.insert(key, winners);
        }
        Ok(actor)
    }

    // Break exact ties in physical slot order. Partial coverage and unseen states both fall back to uniform primitives.
    fn choose(&self, obs: &View, draws: &Rng) -> Result<usize> {
        let best = self.best.get(&obs.state);
        let mut candidates = obs
            .actions
            .iter()
            .filter(|a| best.is_none_or(|v| v.contains(a)));
        let n = candidates.clone().count();
        let index = draws.clone().index(n).ok_or("no available primitive")?;
        Ok(*candidates.nth(index).ok_or("primitive slot")?)
    }
}

#[derive(Clone, Copy, Default)]
pub(super) struct Play {
    pub score: Score,
    pub offers: usize,
    pub starts: usize,
    pub option_steps: usize,
    pub queries: u64,
    pub checks: usize,
    pub interrupts: usize,
    pub terminated: bool,
}

impl Play {
    pub fn same_path(self, other: Self) {
        assert_eq!(self.score.value.to_bits(), other.score.value.to_bits());
        assert_eq!(self.score.raw.to_bits(), other.score.raw.to_bits());
        assert_eq!(self.score.steps, other.score.steps);
        assert_eq!(self.score.decisions, other.score.decisions);
        assert_eq!(self.terminated, other.terminated);
        assert_eq!(self.starts, other.starts);
        assert_eq!(self.option_steps, other.option_steps);
    }
}

pub(super) fn play<C>(
    task: &impl Target,
    controller: C,
    id: usize,
    actor: &Actor,
    seed: u64,
) -> Result<Play>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static> + Clone,
{
    reviewed(task, controller, id, actor, seed, Review::None)
}

#[derive(Clone, Copy)]
pub(super) enum Review {
    None,
    Second,
    Powers,
    Every,
}

impl Review {
    fn due(self, elapsed: usize) -> bool {
        match self {
            Self::None => false,
            Self::Second => elapsed == 1,
            Self::Powers => elapsed > 0 && (elapsed + 1).is_power_of_two(),
            Self::Every => elapsed > 0,
        }
    }
}

// One live lane needs one copy of the actor's draw at initiation. An interruption must leave the outer clock unchanged.
struct Reviewer<'a, C> {
    skill: C,
    actor: &'a Actor,
    review: Review,
    clock: Rng,
    checks: usize,
    interrupts: usize,
}

impl<C: Controller<usize, Error: std::fmt::Debug>> Controller<usize> for Reviewer<'_, C> {
    type Error = String;

    fn offer(&self, obs: &View, out: &mut Vec<usize>) {
        self.skill.offer(obs, out);
    }

    fn commands(
        &mut self,
        calls: &[Call<'_, usize>],
        out: &mut Vec<Command<usize>>,
    ) -> std::result::Result<(), Self::Error> {
        let index = out.len();
        self.skill
            .commands(calls, out)
            .map_err(|e| format!("{e:?}"))?;
        if matches!(self.review, Review::None) {
            return Ok(());
        }
        let [call] = calls else {
            return Err("expected one live lane".into());
        };
        let reply = out.get_mut(index).ok_or("missing command")?;
        if let Command::Act(a) = reply {
            if self.review.due(call.elapsed) {
                self.checks += 1;
                let next = self
                    .actor
                    .choose(call.observation, &self.clock)
                    .map_err(|e| e.to_string())?;
                if *a != next {
                    self.interrupts += 1;
                    *reply = Command::Interrupt;
                    return Ok(());
                }
            }
            self.clock.next_u64();
        }
        Ok(())
    }
}

pub(super) fn reviewed<C>(
    task: &impl Target,
    controller: C,
    id: usize,
    actor: &Actor,
    seed: u64,
    review: Review,
) -> Result<Play>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static> + Clone,
{
    // Same reset, dynamics and physical-time policy draws as adapt::rollout.
    let mut stream = Rng::new(seed);
    let mut policy = stream.fork();
    let mut dynamics = stream.fork();
    let limit = NonZeroUsize::new(LIMIT).ok_or("limit")?;
    let reviewer = Reviewer {
        skill: controller.clone(),
        actor,
        review,
        clock: policy.clone(),
        checks: 0,
        interrupts: 0,
    };
    let mut env = Options::new(reviewer, GAMMA, limit)?
        .environment(task.clone(), stream.next_u64())
        .with_primitive_limit(limit);
    let mut menu = env.reset(&mut dynamics)?;
    let mut result = Play::default();
    let mut discount = 1.;
    let mut preview = controller;
    let mut output = Vec::new();
    loop {
        let observation = env.primitive_observation().ok_or("missing observation")?;
        let primitive = actor.choose(observation, &policy)?;
        let mut choice = primitive;
        if menu.actions.contains(&id) {
            result.offers += 1;
            // The only controllers here are deterministic frozen tables.
            // Preview on a separate copy, without advancing the real stream.
            output.clear();
            let call = Call {
                observation,
                option: &id,
                lane: 0,
                elapsed: 0,
                seed: 0,
            };
            preview
                .commands(&[call], &mut output)
                .map_err(|e| format!("{e:?}"))?;
            let [Command::Act(command)] = output.as_slice() else {
                return Err("offered skill has no first action".into());
            };
            if *command == primitive {
                env.options.controller.clock.clone_from(&policy);
                result.starts += 1;
                choice = id;
            }
        }
        let step = env.step(&choice, &mut dynamics)?;
        let info = env.last().ok_or("missing duration")?;
        let duration = info.duration.get();
        for _ in 0..duration {
            policy.next_u64();
        }
        if choice == id {
            result.option_steps += duration;
        }
        result.score.steps += duration;
        result.score.decisions += 1;
        result.score.raw += info.reward_sum;
        result.score.value += discount * step.reward;
        discount *= step.backup(GAMMA).discount;
        if step.end.done() {
            result.terminated = step.end == End::Terminated;
            let work = env.options.work();
            result.queries = work.controller_queries;
            result.checks = env.options.controller.checks;
            result.interrupts = env.options.controller.interrupts;
            assert_eq!(result.score.steps as u64, work.environment_steps);
            assert_eq!(result.score.decisions as u64, work.decisions);
            assert_eq!(
                result.score.decisions - result.starts + result.option_steps,
                result.score.steps
            );
            assert!(result.score.steps <= LIMIT);
            return Ok(result);
        }
        menu = step.observation;
    }
}
