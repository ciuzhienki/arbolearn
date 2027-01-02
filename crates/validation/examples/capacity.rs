//! Select the resolution of an action-value table within a hard parameter budget. The final evaluation runs after Tuner returns a frozen decision.

use arbolearn::{
    rl::{
        Discrete, End, EnvExt, Episode, EpisodeStart, Policy,
        control::QTable,
        mdp::{Branch, Mdp},
    },
    rng::Rng,
    root::{BranchSamples, Rule},
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use arbolearn_validation::{PairedGate, Stop, tuning::Tuner};
use std::{collections::BTreeMap, num::NonZeroUsize, rc::Rc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const GAMMA: f64 = 0.97;
const STEPS: usize = 100;
const SCREEN: u32 = 256;
const PAIRS: usize = 256;
const TEST: usize = 256;

struct Task {
    name: &'static str,
    env: Mdp,
    success: fn(&Episode) -> bool,
    // If present, compare actual episode totals inside the declared reward range. Keep the success indicator for both reports.
    reward_bounds: Option<(f64, f64)>,
}

struct Model {
    stride: usize,
    table: QTable<usize, usize>,
    parameters: usize,
    fit_ns: u128,
}

struct Data {
    samples: Vec<(usize, usize, f64)>,
    states: usize,
    actions: usize,
}

impl Data {
    // Generate one common batch of sampled first edges. The shared frozen teacher supplies a continuation value, never the action.
    fn collect(env: &Mdp, count: usize, rng: &mut Rng) -> Result<Self> {
        let teacher = env.value_iteration(GAMMA, 0., STEPS)?;
        let mut pairs = Vec::new();
        for state in 0..env.states() {
            let legal = env.legal(state).ok_or("missing legal actions")?;
            if legal.len() > 1 {
                pairs.extend(legal.iter().map(|&action| (state, action)));
            }
        }
        let states = pairs.last().ok_or("no decisions")?.0 + 1;
        let mut samples = Vec::with_capacity(count);
        for _ in 0..count {
            let slot = rng.index(pairs.len()).ok_or("no decisions")?;
            let &(state, action) = pairs.get(slot).ok_or("missing pair")?;
            let step = env.sample(state, action, rng)?;
            let tail = *teacher
                .values
                .get(step.observation.state)
                .ok_or("missing value")?;
            samples.push((state, action, step.backup(GAMMA).apply(tail)));
        }
        Ok(Self {
            samples,
            states,
            actions: env.actions(),
        })
    }

    // Bound the entire represented domain even when fitting happened to leave some pairs unseen. Ascending capacity makes the smallest feasible table the incumbent.
    fn strides(&self, limit: usize) -> Vec<usize> {
        std::iter::successors(Some(self.states.next_power_of_two()), |s| {
            (*s > 1).then(|| s / 2)
        })
        .take_while(|&s| self.states.div_ceil(s) <= limit / self.actions)
        .collect()
    }

    fn fit(&self, stride: usize) -> Result<Rc<Model>> {
        let clock = Instant::now();
        let mut roots = BTreeMap::<_, BranchSamples>::new();
        for &(state, action, value) in &self.samples {
            roots
                .entry((state / stride, action))
                .or_default()
                .observe(value)?;
        }
        let mut table = QTable::default();
        for ((state, action), returns) in roots {
            table.set(state, action, returns.branch(action)?.value)?;
        }
        let parameters = table.entries().count();
        Ok(Rc::new(Model {
            stride,
            table,
            parameters,
            fit_ns: clock.elapsed().as_nanos(),
        }))
    }
}

struct Selection {
    models: Vec<Rc<Model>>,
    winner: Option<usize>,
    approved: usize,
    selected: usize,
    verdict: Option<Stop>,
    validation_episodes: usize,
    validation_steps: usize,
    validation_ns: u128,
    compact_ns: u128,
}

impl Task {
    fn run(&self, model: &Model, start: &EpisodeStart) -> Result<Episode> {
        let env = self.env.clone().map_observation(|mut obs| {
            obs.state /= model.stride;
            obs
        });
        Ok(start.evaluate(env, &mut model.table.policy(Rule::Argmax), STEPS)?)
    }

    // Compare actions at every legal decision, including states missed by all sampled trajectories. This relies on the deterministic deployment rule and a finite known state space.
    fn actions(&self, model: &Model) -> Result<Vec<usize>> {
        let mut policy = model.table.policy(Rule::Argmax);
        let mut rng = Rng::new(0);
        let mut actions = Vec::new();
        for state in 0..self.env.states() {
            let legal = self.env.legal(state).ok_or("missing legal actions")?;
            if legal.len() > 1 {
                let obs = Discrete::new(state / model.stride, legal);
                actions.push(policy.act(&obs, &mut rng)?.action);
            }
        }
        Ok(actions)
    }

    fn choose(
        &self,
        data: &Data,
        seed: u64,
        limit: usize,
        pairs: NonZeroUsize,
    ) -> Result<Selection> {
        let strides = data.strides(limit);
        let (&first, candidates) = strides.split_first().ok_or("no table fits the limit")?;
        let incumbent = data.fit(first)?;
        let mut result = Selection {
            models: vec![Rc::clone(&incumbent)],
            winner: None,
            approved: 0,
            selected: 0,
            verdict: None,
            validation_episodes: 0,
            validation_steps: 0,
            validation_ns: 0,
            compact_ns: 0,
        };
        if candidates.is_empty() {
            return Ok(result);
        }
        let (low, high) = self.reward_bounds.unwrap_or((0., 1.));
        let mut tuner = Tuner::new(PairedGate::new(low..=high, 0.05)?, SCREEN, pairs, seed);
        let clock = Instant::now();
        let trial = tuner
            .run(
                &incumbent,
                candidates,
                |_, &stride, _| {
                    let model = data.fit(stride)?;
                    // Keep a read-only handle for the final comparison. Selection sees only screening and confirmation episodes.
                    result.models.push(Rc::clone(&model));
                    Ok(model)
                },
                |model, start| {
                    let episode = self.run(model, start)?;
                    result.validation_episodes += 1;
                    result.validation_steps += episode.steps;
                    Ok::<_, Box<dyn std::error::Error>>(if self.reward_bounds.is_some() {
                        episode.reward
                    } else {
                        f64::from((self.success)(&episode))
                    })
                },
            )
            .map_err(|e| e.to_string())?;
        let elapsed = clock.elapsed().as_nanos();
        let fitting = result
            .models
            .iter()
            .skip(1)
            .map(|model| model.fit_ns)
            .sum::<u128>();
        result.validation_ns = elapsed.saturating_sub(fitting);
        result.winner = Some(trial.winner + 1);
        result.verdict = Some(trial.confirmation.stop);
        if let Some(approved) = trial.promoted {
            result.approved = trial.winner + 1;
            result.selected = result.approved;
            let clock = Instant::now();
            let actions = self.actions(&approved)?;
            // Finer buckets only split observed pairs. The first equivalent table therefore has the fewest fitted entries.
            for (slot, model) in result.models.iter().take(result.approved).enumerate() {
                if self.actions(model)? == actions {
                    result.selected = slot;
                    break;
                }
            }
            result.compact_ns = clock.elapsed().as_nanos();
        }
        Ok(result)
    }

    fn report(&self, seed: u64, count: usize, limit: usize, pairs: NonZeroUsize) -> Result<()> {
        let mut stream = Rng::new(seed);
        let clock = Instant::now();
        let mut draws = Rng::new(stream.next_u64() & ((1 << 61) - 1));
        let data = Data::collect(&self.env, count, &mut draws)?;
        let collect_ns = clock.elapsed().as_nanos();
        let selection = self.choose(&data, stream.next_u64(), limit, pairs)?;

        // Tuner reserves seed domains 0, 1, and 2. Materialize domain 3 only after choosing a model. Every diagnostic uses the same fresh starts.
        let test_seed = stream.next_u64() | (3 << 62);
        for (slot, model) in selection.models.iter().enumerate() {
            let start = Instant::now();
            let mut success = 0;
            let mut reward = 0.;
            let mut steps = 0;
            for scenario in EpisodeStart::sequence(test_seed).take(TEST) {
                let episode = self.run(model, &scenario)?;
                success += usize::from((self.success)(&episode));
                reward += episode.reward;
                steps += episode.steps;
            }
            let test_ns = start.elapsed().as_nanos();
            println!(
                "{},{seed},{count},{limit},{pairs},{slot},{},{},{},{},{},{:?},{collect_ns},{},{},{},{},{},{},{},{steps},{test_ns}",
                self.name,
                model.stride,
                model.parameters,
                usize::from(Some(slot) == selection.winner),
                usize::from(slot == selection.approved),
                usize::from(slot == selection.selected),
                selection.verdict,
                model.fit_ns,
                selection.validation_episodes,
                selection.validation_steps,
                selection.validation_ns,
                selection.compact_ns,
                success as f64 / TEST as f64,
                reward / TEST as f64,
            );
        }
        Ok(())
    }
}

// A forced chance draw selects a context. Its two legal actions win with probabilities 3/4 and 1/4. The size of each contiguous group controls the resolution needed to tell the better actions apart.
fn contexts(group: usize) -> Result<Mdp> {
    const COUNT: usize = 128;
    let terminal = COUNT + 1;
    let mut states = Vec::new();
    for context in 0..COUNT {
        let good = (context / group) % 2;
        states.push(
            (0..2)
                .map(|action| {
                    let p = if action == good { 0.75 } else { 0.25 };
                    vec![
                        Branch::new(p, terminal, 1.),
                        Branch::new(1. - p, terminal, 0.),
                    ]
                })
                .collect(),
        );
    }
    let draw = (0..COUNT)
        .map(|i| Branch::new(1. / COUNT as f64, i, 0.))
        .collect();
    states.push(vec![draw, vec![]]);
    states.push(vec![vec![], vec![]]);
    Ok(Mdp::new(COUNT, states)?)
}

fn tasks() -> Result<Vec<Task>> {
    let rewarded = |episode: &Episode| episode.reward > 0.;
    let arrived = |episode: &Episode| episode.end == End::Terminated;
    let goal = |name, env, success: fn(&Episode) -> bool| Task {
        name,
        env,
        success,
        reward_bounds: None,
    };
    let cliff = CliffWalking::default().model()?;
    let slippery = CliffWalking::slippery().model()?;
    // A cliff transition pays -1 or -100, including falls that reset the position within the episode.
    let reward_bounds = Some((-100. * STEPS as f64, 0.));
    Ok(vec![
        goal("constant", contexts(128)?, rewarded),
        goal("coarse", contexts(64)?, rewarded),
        goal("alternating", contexts(1)?, rewarded),
        goal("dry", FrozenLake::dry().model()?, rewarded),
        goal("ice", FrozenLake::default().model()?, rewarded),
        goal("cliff", cliff.clone(), arrived),
        goal("slippery", slippery.clone(), arrived),
        Task {
            reward_bounds,
            ..goal("cliff_return", cliff, arrived)
        },
        Task {
            reward_bounds,
            ..goal("slippery_return", slippery, arrived)
        },
    ])
}

fn main() -> Result<()> {
    let mut seeds = 0..16;
    let mut limit = 256;
    let mut pairs = NonZeroUsize::try_from(PAIRS)?;
    for arg in std::env::args().skip(1) {
        if arg == "--held-out" {
            seeds = 10_000..10_064;
        } else if let Some(n) = arg.strip_prefix("--limit=") {
            limit = n.parse()?;
        } else if let Some(n) = arg.strip_prefix("--pairs=") {
            pairs = n.parse()?;
        } else {
            return Err(format!("unknown option {arg}").into());
        }
    }
    if limit < 4 {
        return Err("the grid tasks require room for at least four actions".into());
    }
    let tasks = tasks()?;
    println!(
        "task,seed,rows,limit,pairs,slot,stride,parameters,winner,approved,selected,verdict,collect_ns,fit_ns,validation_episodes,validation_steps,validation_ns,compact_ns,test_success,test_reward,test_steps,test_ns"
    );
    for seed in seeds {
        for task in &tasks {
            for count in [128, 4096] {
                task.report(seed, count, limit, pairs)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn exact(group: usize) -> Result<(Task, Data)> {
        let env = contexts(group)?;
        let task = Task {
            name: "exact",
            env,
            success: |e| e.reward > 0.,
            reward_bounds: None,
        };
        let samples = (0..128)
            .flat_map(|s| {
                (0..2).map(move |a| (s, a, if (s / group) % 2 == a { 0.75 } else { 0.25 }))
            })
            .collect();
        Ok((
            task,
            Data {
                samples,
                states: 128,
                actions: 2,
            },
        ))
    }

    #[test]
    fn the_budget_applies_before_screening_and_includes_unseen_pairs() -> Result<()> {
        let (task, mut data) = exact(1)?;
        data.samples.truncate(1);
        let pairs = PAIRS.try_into()?;
        assert!(task.choose(&data, 3, 1, pairs).is_err());
        let only = task.choose(&data, 3, 2, pairs)?;
        assert_eq!(only.validation_episodes, 0);
        assert_eq!(only.models.len(), 1);
        assert_eq!(data.strides(15), [128, 64, 32]);
        let small = task.choose(&data, 3, 15, pairs)?;
        assert!(
            small
                .models
                .iter()
                .all(|m| m.parameters <= 15 && m.stride >= 32)
        );
        Ok(())
    }

    #[test]
    fn deploy_the_smallest_table_preserving_every_decision() -> Result<()> {
        let (task, data) = exact(64)?;
        let trial = task.choose(&data, 42, 256, PAIRS.try_into()?)?;
        assert_eq!(trial.verdict, Some(Stop::Promote));
        assert!(
            (SCREEN as usize..=SCREEN as usize + 2 * PAIRS).contains(&trial.validation_episodes)
        );
        let approved = &trial.models[trial.approved];
        let selected = &trial.models[trial.selected];
        assert_eq!(selected.parameters, 4);
        assert_eq!(task.actions(approved)?, task.actions(selected)?);
        for start in EpisodeStart::sequence(3 << 62).take(64) {
            assert_eq!(task.run(approved, &start)?, task.run(selected, &start)?);
        }
        Ok(())
    }

    #[test]
    fn no_amount_of_screening_recovers_a_missing_state_bit() -> Result<()> {
        let (task, data) = exact(1)?;
        let trial = task.choose(&data, 55, 128, PAIRS.try_into()?)?;
        assert_eq!(trial.selected, 0);
        for model in &trial.models {
            assert!(task.actions(model)?.into_iter().all(|a| a == 0));
        }
        let full = data.fit(1)?;
        assert!(task.actions(&full)?.into_iter().eq((0..128).map(|s| s % 2)));
        Ok(())
    }

    #[test]
    fn the_same_screening_winner_can_need_more_pairs_on_a_wide_reward_range() -> Result<()> {
        let task = tasks()?
            .into_iter()
            .find(|t| t.name == "cliff_return")
            .ok_or("missing cliff")?;
        let mut seeds = Rng::new(0);
        let mut draws = Rng::new(seeds.next_u64() & ((1 << 61) - 1));
        let data = Data::collect(&task.env, 4096, &mut draws)?;
        let seed = seeds.next_u64();
        let short = task.choose(&data, seed, 256, PAIRS.try_into()?)?;
        let long = task.choose(&data, seed, 256, 1024usize.try_into()?)?;
        assert_eq!(short.winner, long.winner);
        assert_eq!(short.selected, 0);
        assert_eq!(long.verdict, Some(Stop::Promote));
        let start = EpisodeStart::sequence(3 << 62)
            .next()
            .ok_or("missing start")?;
        assert_eq!(
            task.run(&short.models[short.selected], &start)?.reward,
            -100.
        );
        assert_eq!(task.run(&long.models[long.selected], &start)?.reward, -13.);
        Ok(())
    }
}
