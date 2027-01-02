//! Collect the same state and search seed panels for all four methods.
use super::{Model, ROOTS, Result, Root, Run, search};
use arbolearn::{
    rl::{Decision, Env, EpisodeStart, Step},
    rng::Rng,
    sampled::{TreeConfig, Widening},
};
use arbolearn_envs::{CartPole, CliffWalking, FrozenLake, Pendulum};
use std::num::NonZeroU32;

#[derive(Clone, Copy)]
struct Torque([f32; 3]);

impl Model for Torque {
    type Action = [f32; 1];
    fn bits([torque]: Self::Action) -> u64 {
        torque.to_bits().into()
    }
    fn propose(_: usize, rng: &mut Rng) -> Self::Action {
        [4. * rng.open01() as f32 - 2.]
    }
    fn simulate(&self, a: Self::Action, _: u64) -> Result<Step<Self>> {
        Ok(Pendulum::predict(self.0, a)?.map_observation(Self))
    }
}

fn pendulum(run: Run) -> Result<()> {
    let config = TreeConfig {
        simulations: 12,
        max_depth: 6,
        outcomes: Widening::ONE,
        ..Default::default()
    };
    // Reproduce the 128 regular starts of the paired evaluation example at 12 visits.
    let mut roots = Vec::with_capacity(ROOTS);
    let mut score = 0.;
    for start in EpisodeStart::sequence(184_000_000).take(128) {
        let mut actor = |obs: &[f32; 3], rng: &mut Rng| -> Result<Decision<[f32; 1]>> {
            let root = (Torque(*obs), rng.next_u64());
            let decision = search::play::<{ search::FULL }, false, _>(&root, config)?;
            roots.push(root);
            Ok(Decision::new(decision.action))
        };
        let episode = start.evaluate(Pendulum::default(), &mut actor, Pendulum::LIMIT)?;
        assert_eq!(episode.steps, Pendulum::LIMIT);
        score += episode.reward;
    }
    eprintln!("12-visit Pendulum mean across 128 starts: {}", score / 128.);
    run.compare("pendulum", roots, config)
}

// Clone the live environment to preserve all simulator state.
#[derive(Clone)]
struct Snapshot<E>(E);

trait Finite: Env<Reward = f64, Action = usize, Error = arbolearn_envs::Error> + Clone {}
impl<E> Finite for E where
    E: Env<Reward = f64, Action = usize, Error = arbolearn_envs::Error> + Clone
{
}

impl<E: Finite> Model for Snapshot<E> {
    type Action = usize;
    fn bits(a: usize) -> u64 {
        a as u64
    }
    fn propose(slot: usize, _: &mut Rng) -> usize {
        slot
    }
    fn simulate(&self, a: usize, seed: u64) -> Result<Step<Self>> {
        let mut env = self.0.clone();
        Ok(env
            .step(&a, &mut Rng::new(seed))?
            .map_observation(|_| Self(env)))
    }
}

fn finite<E: Finite>(
    run: Run,
    task: &str,
    mut env: E,
    width: u32,
    outcomes: Widening,
    seed: u64,
) -> Result<()> {
    let config = TreeConfig {
        actions: Widening::Fixed(NonZeroU32::try_from(width)?),
        outcomes,
        max_depth: 8,
        ..Default::default()
    };
    let mut worlds = Rng::new(seed);
    let mut actions = worlds.fork();
    let mut searches = worlds.fork();
    let mut roots: Vec<Root<_>> = Vec::with_capacity(ROOTS);
    let mut reset = true;
    for i in 0..ROOTS {
        if reset || i % 32 == 0 {
            env.reset(&mut worlds)?;
        }
        roots.push((Snapshot(env.clone()), searches.next_u64()));
        let action = actions.index(width as usize).ok_or("no actions")?;
        reset = env.step(&action, &mut worlds)?.end.done();
    }
    run.compare(task, roots, config)
}

pub(super) fn run(run: Run) -> Result<()> {
    pendulum(run)?;
    finite(
        run,
        "cartpole",
        CartPole::default(),
        2,
        Widening::ONE,
        191_000_000,
    )?;
    finite(
        run,
        "lake",
        FrozenLake::default(),
        4,
        Widening::Sqrt,
        192_000_000,
    )?;
    finite(
        run,
        "cliff",
        CliffWalking::slippery(),
        4,
        Widening::Sqrt,
        193_000_000,
    )
}
