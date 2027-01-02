//! Validate the source skill after a target changes the route. Calibration, whole-skill selection, and final scoring use disjoint seeds.

use super::{CORRIDOR, GAMMA, Result, View, paired};
use arbolearn::rl::{
    Env,
    options::{Controller, OptionEnv, Options, Skills},
};
use arbolearn::rng::Rng;
use arbolearn::root::{Branch, Rule};
use arbolearn_envs::FrozenLake;
use std::num::NonZeroUsize;

pub(super) const LIMIT: usize = 64;
pub(super) const LOWER: &str = "FFFFFFFFFFFF";
pub(super) const HAZARD: &str = "SFFFFHFFFFFG";

fn adapt(library: &Skills<usize>, task: &FrozenLake) -> Result<Skills<usize>> {
    let model = task.model()?;
    // Evaluate one candidate command and one uniform action from the same state on paired dynamics. A fixed uniform policy supplies the continuation value on both branches.
    let fallback = model.lookahead(GAMMA, LIMIT, Rule::EpsilonGreedy(1.), None)?;
    let values = fallback.source.continuation();
    library.refined(|_, &key, &a| -> Result<_> {
        let Some(legal) = model.legal(key).filter(|row| row.contains(&a)) else {
            return Ok(Vec::new());
        };
        let target = |a, mut draws: Rng| -> Result<f64> {
            let step = model.sample(key, a, &mut draws)?;
            let value = *values.get(step.observation.state).ok_or("missing value")?;
            Ok(step.backup(GAMMA).apply(value))
        };
        (910_000..910_256)
            .map(|seed| {
                let mut stream = Rng::new(seed);
                let draws = stream.fork();
                let index = stream.index(legal.len()).ok_or("empty menu")?;
                let baseline = *legal.get(index).ok_or("slot")?;
                Ok(target(a, draws.clone())? - target(baseline, draws)?)
            })
            .collect()
    })
}

// Clone a fresh environment only before reset. No simulator methods are required for collecting and scoring.
pub(super) trait Target:
    Env<Observation = View, Action = usize, Reward = f64, Error: std::fmt::Debug + 'static> + Clone
{
}
impl<T> Target for T where
    T: Env<Observation = View, Action = usize, Reward = f64, Error: std::fmt::Debug + 'static>
        + Clone
{
}

#[derive(Clone, Copy, Default)]
pub(super) struct Score {
    pub value: f64,
    pub raw: f64,
    pub steps: usize,
    pub decisions: usize,
}

pub(super) fn rollout(
    task: &impl Target,
    library: &Skills<usize>,
    preferred: Option<usize>,
    seed: u64,
) -> Result<Score> {
    Ok(prioritized(task, library, preferred.as_slice(), seed)?.0)
}

// A snapshot includes the fallback and transition streams as well as the controller's private seeds. Cloning is useful only on simulators where a clone is an independent copy of the current episode.
#[derive(Clone)]
pub(super) struct Episode<T: Target, C> {
    env: OptionEnv<T, C>,
    state: View,
    policy: Rng,
    dynamics: Rng,
    discount: f64,
    pub score: Score,
}

impl<T: Target, C> Episode<T, C>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static>,
{
    pub fn start(task: &T, controller: C, seed: u64) -> Result<Self> {
        let mut stream = Rng::new(seed);
        let policy = stream.fork();
        let mut dynamics = stream.fork();
        let limit = NonZeroUsize::new(LIMIT).ok_or("limit")?;
        let mut env = Options::new(controller, GAMMA, limit)?
            .environment(task.clone(), stream.next_u64())
            .with_primitive_limit(limit);
        let state = env.reset(&mut dynamics)?;
        Ok(Self {
            env,
            state,
            policy,
            dynamics,
            discount: 1.,
            score: Score::default(),
        })
    }

    // Only decision boundaries can start a lower-priority option.
    pub fn choose(&self, preferred: &[usize]) -> Result<(usize, bool)> {
        let primitives = &self
            .env
            .primitive_observation()
            .ok_or("inactive episode")?
            .actions;
        let options = self
            .state
            .actions
            .get(primitives.len()..)
            .ok_or("short menu")?;
        if let Some(choice) = preferred.iter().find(|a| options.contains(a)) {
            return Ok((*choice, Some(choice) != preferred.first()));
        }
        // Preview the next draw without changing the fallback stream.
        let slot = self
            .policy
            .clone()
            .index(primitives.len())
            .ok_or("no primitive")?;
        Ok((*primitives.get(slot).ok_or("primitive slot")?, false))
    }

    pub fn advance(&mut self, choice: usize) -> Result<bool> {
        let step = self.env.step(&choice, &mut self.dynamics)?;
        assert!(self.env.elapsed() <= LIMIT);
        let info = self.env.last().ok_or("duration")?;
        // Consume one fallback draw per primitive, including the ones displaced by the option.
        for _ in 0..info.duration.get() {
            self.policy.next_u64();
        }
        self.score.steps += info.duration.get();
        self.score.decisions += 1;
        self.score.raw += info.reward_sum;
        self.score.value += self.discount * step.reward;
        self.discount *= step.backup(GAMMA).discount;
        self.state = step.observation;
        Ok(step.end.done())
    }
}

pub(super) fn prioritized<C>(
    task: &impl Target,
    controller: C,
    preferred: &[usize],
    seed: u64,
) -> Result<(Score, usize)>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static>,
{
    let mut episode = Episode::start(task, controller, seed)?;
    let mut secondary = 0;
    loop {
        let (choice, backup) = episode.choose(preferred)?;
        secondary += usize::from(backup);
        if episode.advance(choice)? {
            return Ok((episode.score, secondary));
        }
    }
}

// Tie all policies in this comparison to one task and one set of paired starts.
pub(super) struct Validation<'a, E> {
    task: &'a E,
    baseline: Vec<(u64, f64)>,
}

#[derive(Clone, Copy)]
pub(super) struct Evidence {
    pub branch: Branch<usize>,
    pub se: f64,
    pub nominate: f64,
    pub confirm: f64,
}

impl<'a, E: Target> Validation<'a, E> {
    pub fn new(task: &'a E, first: u64) -> Result<Self> {
        let empty = Skills::discover(&[], [])?;
        let baseline = (first..first + 256)
            .map(|seed| Ok((seed, rollout(task, &empty, None, seed)?.value)))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self { task, baseline })
    }

    pub fn check(&self, library: &Skills<usize>) -> Result<(Skills<usize>, Vec<Evidence>)> {
        self.check_on(self.task, library)
    }

    // Only the controller's view may change. Keep dynamics, primitive slots, reward and seed streams identical so the existing baseline still pairs.
    pub fn check_on(
        &self,
        task: &impl Target,
        library: &Skills<usize>,
    ) -> Result<(Skills<usize>, Vec<Evidence>)> {
        let mut scores = Vec::new();
        let checked = library.validated(|skill| -> Result<Vec<_>> {
            let differences = self
                .baseline
                .iter()
                .map(|&(seed, baseline)| {
                    let candidate = rollout(task, library, Some(skill.id), seed)?;
                    Ok(candidate.value - baseline)
                })
                .collect::<Result<Vec<_>>>()?;
            let (nominate, confirm) = differences.split_at(differences.len() / 2);
            scores.push(Evidence {
                branch: Branch::from_returns(skill.id, &differences)?,
                se: paired::estimate(&differences).1,
                nominate: Branch::from_returns((), nominate)?.value,
                confirm: Branch::from_returns((), confirm)?.value,
            });
            Ok(differences)
        })?;
        Ok((checked, scores))
    }
}

pub(super) fn compare(library: &Skills<usize>) -> Result<()> {
    let original = library.entries().first().ok_or("missing option")?;
    for success in [1., 0.9] {
        for (name, row) in [("open", CORRIDOR), ("hazard", HAZARD)] {
            let lake = FrozenLake::new(&[row, LOWER], success, LIMIT)?;
            let validation = Validation::new(&lake, 920_000)?;
            let (selected, _) = validation.check(library)?;
            let adapted = adapt(library, &lake)?;
            let (checked, _) = validation.check(&adapted)?;
            let mut totals = [Score::default(); 5];
            let mut wins = [0; 5];
            let mut losses = [0; 5];
            let seeds = 930_000..931_024;
            let count = (seeds.end - seeds.start) as f64;
            for seed in seeds {
                let reference = rollout(&lake, library, None, seed)?;
                let treatments = [
                    (library, None),
                    (library, Some(original.id)),
                    (&selected, Some(original.id)),
                    (&adapted, Some(original.id)),
                    (&checked, Some(original.id)),
                ];
                for (((sum, win), loss), (skills, choice)) in totals
                    .iter_mut()
                    .zip(&mut wins)
                    .zip(&mut losses)
                    .zip(treatments)
                {
                    let result = if choice.is_some() {
                        rollout(&lake, skills, choice, seed)?
                    } else {
                        reference
                    };
                    sum.raw += result.raw;
                    sum.value += result.value;
                    *win += usize::from(result.raw > reference.raw);
                    *loss += usize::from(result.raw < reference.raw);
                    // This task pays one reward at the goal and zero elsewhere.
                    if result.raw > 0. {
                        assert!(result.value >= GAMMA.powi(LIMIT as i32 - 1) - 1e-12);
                    }
                }
            }
            let starts = adapted
                .entries()
                .iter()
                .map(|p| p.starts.len())
                .sum::<usize>();
            let successes = totals.map(|s| s.raw as usize);
            let means = totals.map(|s| s.value / count);
            println!(
                "{name} move probability {success}, {starts} adapted starts, uniform/source/validated/refined/both successes {successes:?} in {count}, wins {wins:?}, losses {losses:?}, mean return {means:.6?}"
            );
        }
    }
    Ok(())
}

#[test]
fn a_new_hole_blocks_transfer_without_altering_the_original_policy() -> Result<()> {
    let (library, _, _) = super::discover()?;
    let open = FrozenLake::new(&[CORRIDOR, LOWER], 1., LIMIT)?;
    let obstacle = FrozenLake::new(&[HAZARD, LOWER], 1., LIMIT)?;
    let source = library.entries().first().ok_or("missing skill")?;
    let id = source.id;
    assert_eq!(source.policy.get(&4), Some(&2));
    assert_eq!(Validation::new(&open, 920_000)?.check(&library)?.0, library);
    assert!(
        Validation::new(&obstacle, 920_000)?
            .check(&library)?
            .0
            .entries()
            .is_empty()
    );
    for seed in 940_000..940_008 {
        assert_eq!(rollout(&open, &library, Some(id), seed)?.raw, 1.);
        assert_eq!(rollout(&obstacle, &library, Some(id), seed)?.raw, 0.);
    }
    let local = adapt(&library, &obstacle)?;
    let skill = local.entries().first().ok_or("missing safe suffix")?;
    assert_eq!(skill.id, id);
    assert!(!skill.policy.contains_key(&4));
    assert!(!skill.starts.contains(&4));
    assert!(!skill.policy.contains_key(&5));
    assert!(skill.starts.contains(&6));
    let mut actor = Options::new(local, GAMMA, NonZeroUsize::new(LIMIT).ok_or("limit")?)?
        .environment(obstacle, 17);
    let mut draws = Rng::new(19);
    let start = actor.reset(&mut draws)?;
    assert!(start.actions.contains(&id));
    let prefix = actor.step(&id, &mut draws)?;
    assert_eq!(actor.elapsed(), 4);
    assert_eq!(prefix.observation.state, 4);
    assert!(!prefix.observation.actions.contains(&id));
    assert!(!prefix.end.done());
    assert_eq!(
        actor.last().ok_or("missing boundary")?.stop,
        arbolearn::rl::options::Stop::Finished
    );
    assert_eq!(adapt(&library, &open)?, library);
    Ok(())
}
