//! Keep the previous complete trajectory when the latest proposal gives no improvement.
//! This experiment has more information than the planner acting on public observations alone.

use super::*;
use arbolearn::rl::{Env, Policy, planning::RolloutPlan};

pub(super) fn reset(seeds: &mut Rng) -> Result<(Pendulum, Rng)> {
    let mut reset = seeds.fork();
    let _dynamics = reset.fork();
    let policy = reset.fork();
    let mut env = Pendulum::default();
    env.reset(&mut reset)?;
    Ok((env, policy))
}

pub(super) struct Score {
    pub baseline: f64,
    pub reward: f64,
    pub replacements: usize,
    pub steps: usize,
}

pub(super) fn episode(
    weights: &[f64],
    settings: Settings,
    mut env: Pendulum,
    mut rng: Rng,
    both: bool,
) -> Result<Score> {
    let state = env.state().ok_or("missing state")?;
    let exact = |s: &[f64; 2], a: &Torque| Pendulum::simulate(*s, *a);
    let mut path = RolloutPlan::new(state, exact, Pendulum::LIMIT, 1.)?;
    let mut small = actor(weights, 32, settings);
    let mut baseline_rng = rng.clone();
    let first = path.try_rollout(|_, s| {
        small
            .act(&Pendulum::observe(*s), &mut baseline_rng)
            .map(|d| d.action)
    })?;
    let mut result = Score {
        baseline: first.value,
        reward: 0.,
        replacements: 0,
        steps: first.steps,
    };
    let mut large = actor(weights, 128, settings);
    if both {
        let mut alternative_rng = rng.clone();
        let trial = path.try_rollout(|_, s| {
            large
                .act(&Pendulum::observe(*s), &mut alternative_rng)
                .map(|d| d.action)
        })?;
        result.steps += trial.steps;
        result.baseline = result.baseline.max(trial.value);
    }
    let mut dynamics = Rng::new(0);
    while path.remaining() > 0 {
        let proposal = large.act(&Pendulum::observe(*path.state()), &mut rng)?;
        // Only the first action is the latest recommendation. The rest follows the controller.
        let trial = path.rollout(|i, s| {
            if i == 0 {
                proposal.action
            } else {
                controller(weights, Pendulum::observe(*s))
            }
        })?;
        result.replacements += usize::from(trial.improved);
        result.steps += trial.steps;
        let action = path.advance().ok_or("lost plan")?.action;
        result.reward += env.step(&action, &mut dynamics)?.reward;
        assert_eq!(env.state().as_ref(), Some(path.state()));
        assert!(result.reward + path.value().unwrap_or_default() + 1e-8 >= result.baseline);
    }
    Ok(result)
}

pub(super) fn study() -> Result<()> {
    compare(false)?;
    compare(true)
}

fn compare(both: bool) -> Result<()> {
    let settings = Settings {
        early: true,
        search: Search::Sweep,
        ..Settings::one(96, 0.99)
    };
    let mut means = [0.; 4];
    let mut better = 0;
    let mut below_large = 0;
    let mut elapsed = 0.;
    let mut steps = 0;
    let mut switches = 0;
    let mut smallest = f64::INFINITY;
    for seed in 1300..1316 {
        let weights = learn(seed)?;
        let starts = Rng::new(98_000 + seed).next_u64();
        let small = plan(&weights, starts, 64, 32, settings)?;
        let large = plan(&weights, starts, 64, 128, settings)?;
        let mut seeds = Rng::new(starts);
        let begin = Instant::now();
        for (a, b) in small.episodes().iter().zip(large.episodes()) {
            let (env, rng) = reset(&mut seeds)?;
            let score = episode(&weights, settings, env, rng, both)?;
            let baseline = if both {
                a.reward.max(b.reward)
            } else {
                a.reward
            };
            assert!((baseline - score.baseline).abs() < 1e-8);
            smallest = smallest.min(score.reward - baseline);
            better += usize::from(score.reward > baseline + 1e-8);
            below_large += usize::from(score.reward + 1e-8 < b.reward);
            switches += score.replacements;
            steps += score.steps;
            for (sum, x) in means
                .iter_mut()
                .zip([a.reward, b.reward, baseline, score.reward])
            {
                *sum += x;
            }
        }
        elapsed += begin.elapsed().as_secs_f64();
    }
    let [small, large, baseline, guarded] = means.map(|x| x / 1024.);
    println!(
        "episodes=1024 both={both} six={small:.6} twelve={large:.6} baseline={baseline:.6} guarded={guarded:.6} min_gain={smallest:.9} higher={better} below_twelve={below_large} extra_steps={steps} replacements={switches} seconds={elapsed:.3}"
    );
    Ok(())
}
