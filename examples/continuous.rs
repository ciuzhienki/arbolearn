//! Learn a five-parameter controller, then plan over physical torques with the same policy at the leaves.

use arbolearn::rl::evolution::{CemConfig, CrossEntropy};
use arbolearn::rl::planning::{Play, Proposal, SampledPlanner, proposals::Prediction};
use arbolearn::rl::{Decision, Report, Step, evaluate};
use arbolearn::rng::Rng;
use arbolearn::root::Rule;
use arbolearn::sampled::Widening;
use arbolearn::utility::Backup;
use arbolearn_envs::Pendulum;
use std::convert::Infallible;
use std::time::Instant;

type State = [f32; 3];
type Torque = [f32; 1];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[path = "continuous/audit.rs"]
mod audit;
#[path = "continuous/fortify.rs"]
mod fortify;
#[path = "continuous/population.rs"]
mod population;

fn controller(weights: &[f64], [c, s, v]: State) -> Torque {
    let features = [s, v, s * c, v * c, v * c * c];
    let signal = weights
        .iter()
        .zip(features)
        .map(|(w, x)| w * f64::from(x))
        .sum::<f64>();
    [2. * (4. * signal).tanh() as f32]
}

fn score(weights: &[f64], starts: u64, trials: usize) -> Result<Report> {
    let mut actor =
        |s: &State, _: &mut Rng| Ok::<_, Infallible>(Decision::new(controller(weights, *s)));
    Ok(evaluate(
        Pendulum::default(),
        &mut actor,
        starts,
        trials,
        Pendulum::LIMIT,
    )?)
}

const POPULATION: CemConfig = CemConfig {
    population: 48,
    elite: 6,
    floor: 0.04,
};
const GENERATIONS: usize = 12;

fn learn(seed: u64) -> Result<Vec<f64>> {
    let mut optimizer = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
    for _ in 0..GENERATIONS {
        optimizer.step(|w, seed| score(w, seed, 4).map(|r| r.mean_reward()))?;
    }
    Ok(optimizer.center().to_vec())
}

fn simulate(
    s: &State,
    a: &Torque,
    _: &mut Rng,
) -> std::result::Result<Step<State>, arbolearn_envs::Error> {
    Pendulum::predict(*s, *a)
}

// The continuation starts from an observation, then keeps full precision until the rollout ends.
fn rollout(weights: &[f64], [c, s, v]: State, settings: Settings) -> f64 {
    let Settings {
        rollout: steps,
        gamma,
        early,
        ..
    } = settings;
    let mut state = [f64::from(s).atan2(f64::from(c)), f64::from(v)];
    let mut total = Backup::identity();
    for _ in 0..steps {
        let action = controller(weights, Pendulum::observe(state));
        let Ok(step) = Pendulum::simulate(state, action) else {
            return f64::NAN;
        };
        total = total.then(step.backup(gamma));
        state = step.observation;
        // A task-specific approximation. Near the stable upright position the tail cost is usually tiny.
        if early && step.reward > -0.00001 {
            break;
        }
    }
    total.reward
}

#[derive(Clone, Copy, Debug)]
enum Search {
    Tree,
    One,
    Sweep,
}

#[derive(Clone, Copy, Debug)]
struct Settings {
    guided: bool,
    anchor: bool,
    rollout: usize,
    gamma: f64,
    early: bool,
    search: Search,
}

impl Settings {
    fn one(rollout: usize, gamma: f64) -> Self {
        Self {
            guided: true,
            anchor: true,
            rollout,
            gamma,
            early: false,
            search: Search::One,
        }
    }
}

struct Guide<'a> {
    weights: &'a [f64],
    settings: Settings,
}

impl Proposal<State> for Guide<'_> {
    type Action = Torque;
    type Candidate = Torque;
    type Parameters = Torque;
    type Error = Infallible;

    fn predict(
        &mut self,
        states: &[&State],
        out: &mut Vec<Prediction<Torque>>,
    ) -> std::result::Result<(), Infallible> {
        out.extend(states.iter().map(|&&state| Prediction {
            policy: controller(self.weights, state),
            value: rollout(self.weights, state, self.settings),
        }));
        Ok(())
    }

    fn predict_root(
        &mut self,
        states: &[&State],
        out: &mut Vec<Prediction<Torque>>,
    ) -> std::result::Result<(), Infallible> {
        out.extend(states.iter().map(|&&state| Prediction {
            policy: controller(self.weights, state),
            value: 0.,
        }));
        Ok(())
    }

    fn draw(
        &self,
        _: &State,
        &[base]: &Torque,
        slot: usize,
        rng: &mut Rng,
    ) -> std::result::Result<Torque, Infallible> {
        let random = 4. * rng.open01() as f32 - 2.;
        Ok(if self.settings.anchor && slot == 0 {
            [base]
        } else if self.settings.guided && rng.open01() < 0.5 {
            [base + (random - base) * 0.2]
        } else {
            [random]
        })
    }
    fn action(&self, candidate: Torque) -> Torque {
        candidate
    }
}

type Dynamics =
    fn(&State, &Torque, &mut Rng) -> std::result::Result<Step<State>, arbolearn_envs::Error>;
type Actor<'a> = SampledPlanner<Dynamics, Guide<'a>>;

fn actor(weights: &[f64], visits: u32, settings: Settings) -> Actor<'_> {
    let generator = Guide { weights, settings };
    let mut policy = if matches!(settings.search, Search::Sweep) {
        // A square-root widening schedule opens this many slots in the given budget.
        SampledPlanner::sweep(
            simulate as Dynamics,
            generator,
            Widening::Sqrt.draws(visits),
        )
    } else {
        let mut planner = SampledPlanner::new(simulate as Dynamics, generator, visits);
        planner.config.outcomes = Widening::ONE;
        planner.config.max_depth = 8;
        planner.config.exploration = 2.;
        if matches!(settings.search, Search::One) {
            planner.config.max_depth = 1;
            planner.target = Rule::GREEDY.into();
            planner.play = Play::Improved;
        }
        planner
    };
    policy.gamma = settings.gamma;
    policy
}

fn plan(
    weights: &[f64],
    starts: u64,
    trials: usize,
    visits: u32,
    settings: Settings,
) -> Result<Report> {
    let mut policy = actor(weights, visits, settings);
    Ok(evaluate(
        Pendulum::default(),
        &mut policy,
        starts,
        trials,
        Pendulum::LIMIT,
    )?)
}

fn show(weights: &[f64], starts: u64, trials: usize, before: &Report) -> Result<()> {
    let settings = Settings::one(48, 0.99);
    let tree = Settings {
        search: Search::Tree,
        ..settings
    };
    let sweep = Settings {
        search: Search::Sweep,
        ..settings
    };
    for (name, settings) in [
        (
            "uniform",
            Settings {
                guided: false,
                anchor: false,
                ..tree
            },
        ),
        ("guided", tree),
        ("one", settings),
        ("sweep", sweep),
    ] {
        let mut last = before;
        let mut previous;
        for visits in [8_u32, 32, 128] {
            let start = Instant::now();
            let result = plan(weights, starts, trials, visits, settings)?;
            let elapsed = start.elapsed().as_secs_f64();
            let pair = result.paired_rewards(last)?;
            let draws = Widening::Sqrt.draws(visits);
            let used = if matches!(settings.search, Search::Sweep) {
                draws
            } else {
                visits
            };
            println!(
                "{name:<8} visits={used:3} draws={draws:2} return={:9.3} delta={:+8.3} se={:.3} higher={:2} time={elapsed:.3}s",
                result.mean_reward(),
                pair.mean_delta,
                pair.standard_error.unwrap_or_default(),
                pair.higher,
            );
            previous = result;
            last = &previous;
        }
    }
    Ok(())
}

// Separate fits and evaluation streams. Estimate uncertainty over fits, keeping both budgets paired.
fn confirm(validation: bool) -> Result<()> {
    let mut runs = Vec::new();
    let first = if validation { 1300 } else { 1200 };
    for seed in first..first + 16 {
        let weights = learn(seed)?;
        let starts = Rng::new(98_000 + seed).next_u64();
        let baseline = score(&weights, starts, 64)?.mean_reward();
        runs.push((weights, starts, baseline));
    }
    let choices = if validation {
        &[
            (24, 0.99, false),
            (48, 0.99, false),
            (96, 0.99, false),
            (96, 0.99, true),
            (200, 0.99, true),
        ][..]
    } else {
        &[
            (24, 0.99, false),
            (48, 0.99, false),
            (96, 0.99, false),
            (48, 1., false),
            (96, 0.99, true),
            (200, 0.99, true),
        ][..]
    };
    for &(horizon, gamma, early) in choices {
        let start = Instant::now();
        let settings = Settings {
            early,
            search: Search::Sweep,
            ..Settings::one(horizon, gamma)
        };
        let mut means = [0.; 4];
        let mut sum_sq = [0.; 2];
        let mut worst = f64::INFINITY;
        let mut case = (0, 0, 0);
        let mut better = 0;
        let mut losses = 0;
        for (i, (weights, starts, baseline)) in runs.iter().enumerate() {
            let small = plan(weights, *starts, 64, 32, settings)?;
            let large = plan(weights, *starts, 64, 128, settings)?;
            let delta = large.paired_rewards(&small)?.mean_delta;
            let gain = large.mean_reward() - baseline;
            better += usize::from(delta > 0.);
            for (episode, (b, a)) in small.episodes().iter().zip(large.episodes()).enumerate() {
                let change = a.reward - b.reward;
                if change < worst {
                    worst = change;
                    case = (i as u64 + first, *starts, episode);
                }
                losses += usize::from(change < -50.);
            }
            let [_, _, d, g] = means;
            let count = (i + 1) as f64;
            for (mu, x) in
                means
                    .iter_mut()
                    .zip([small.mean_reward(), large.mean_reward(), delta, gain])
            {
                *mu += (x - *mu) / count;
            }
            let [_, _, d1, g1] = means;
            for (m, value) in sum_sq
                .iter_mut()
                .zip([(delta - d) * (delta - d1), (gain - g) * (gain - g1)])
            {
                *m += value;
            }
        }
        let n = runs.len() as f64;
        let [se, gain_se] = sum_sq.map(|x| (x / (n * (n - 1.))).sqrt());
        let [small, large, delta, gain] = means;
        println!(
            "fits={} trials=64 h={horizon} gamma={gamma} early={early} seconds={:.3} six={small:.5} twelve={large:.5} delta={delta:+.5} se={se:.5} better={better} worst={worst:.5} case={case:?} below_minus_50={losses} over_controller={gain:+.5} se={gain_se:.5}",
            runs.len(),
            start.elapsed().as_secs_f64()
        );
    }
    Ok(())
}

const HELP: &str = "\
continuous [--show] [fit=37] [starts=3791] [episodes=8]
  --audit [fit] [starts] [episodes] [lookahead=24] [gamma=0.99] [episode]
      Explain one episode, by default the worst difference between six and twelve proposals.
      Episodes and steps are zero based. The lookahead counts actions after a proposal.
  --confirm
      Compare six and twelve draws across 16 new fits, each on 64 paired starts.
  --validation
      Repeat the rollout comparison on 16 separate fits and starts.
  --partial [first=13700] [fits=16]
      Compare common scenarios when the last round covers only some controllers.
  --generation-streams [first=29000] [fits=32]
      Cross candidate generation and shared scenario streams at equal cost.
  --generations [first=19300] [fits=32]
      Train by alternating shared-scenario root searches and Gaussian updates.
  --population [first=1600] [fits=16]
      Fit the same Gaussian from equal or adaptive episode allocation over controller proposals.
  --fortify
      Replan with the complete six-draw trajectory available as a fallback.
      Requires an exact simulator including the full-precision start state.";

fn read_arg<T: std::str::FromStr>(args: &mut impl Iterator<Item = String>, default: T) -> Result<T>
where
    T::Err: std::error::Error + 'static,
{
    Ok(args
        .next()
        .map(|x| x.parse())
        .transpose()?
        .unwrap_or(default))
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    let flag = args.next_if(|x| x.starts_with('-'));
    match flag.as_deref() {
        Some("--confirm" | "--validation") if args.next().is_none() => {
            return confirm(flag.as_deref() == Some("--validation"));
        }
        Some("--fortify") if args.next().is_none() => return fortify::study(),
        Some(mode @ ("--generations" | "--generation-streams")) => {
            let streams = mode == "--generation-streams";
            let first = read_arg(&mut args, if streams { 29000 } else { 19300 })?;
            let fits = read_arg(&mut args, 32)?;
            if fits < 2 || args.next().is_some() {
                return Err(HELP.into());
            }
            if streams {
                return population::generations::streams(first, fits);
            }
            return population::generations::compare(first, fits);
        }
        Some(mode @ ("--population" | "--partial")) => {
            let partial = mode == "--partial";
            let first = read_arg(&mut args, if partial { 13700 } else { 1600 })?;
            let fits = read_arg(&mut args, 16)?;
            if fits < 2 || args.next().is_some() {
                return Err(HELP.into());
            }
            if partial {
                return population::partial::compare(first, fits);
            }
            return population::compare(first, fits);
        }
        Some("--help" | "-h") => {
            println!("{HELP}");
            return Ok(());
        }
        Some("--audit" | "--show") | None => (),
        _ => return Err(HELP.into()),
    }
    let seed = read_arg(&mut args, 37)?;
    let starts = read_arg(&mut args, 3791)?;
    let trials = read_arg(&mut args, 8)?;
    let audit = if flag.as_deref() == Some("--audit") {
        let rollout = read_arg(&mut args, 24)?;
        let gamma = read_arg(&mut args, 0.99)?;
        let episode = args.next().map(|x| x.parse()).transpose()?;
        if rollout > Pendulum::LIMIT
            || !(0.0..=1.0).contains(&gamma)
            || episode.is_some_and(|e| e >= trials)
        {
            return Err(HELP.into());
        }
        Some((Settings::one(rollout, gamma), episode))
    } else {
        None
    };
    if trials < 2 || args.next().is_some() {
        return Err("provide at least two episodes and check --help for valid arguments".into());
    }
    let weights = learn(seed)?;
    let before = score(&weights, starts, trials)?;
    println!(
        "seed={seed} starts={starts} episodes={trials} controller={:.4} weights={weights:?}",
        before.mean_reward()
    );
    match audit {
        Some((settings, episode)) => audit::compare(&weights, starts, trials, settings, episode),
        None => show(&weights, starts, trials, &before),
    }
}
