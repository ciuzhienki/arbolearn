//! Exact attribution along one changed episode. Hold future policy randomness fixed.

use super::*;
use arbolearn::rl::{Env, Policy};

fn tail(mut env: Pendulum, mut rng: Rng, n: usize, baseline: &mut Actor<'_>) -> Result<f64> {
    let mut total = 0.;
    for _ in 0..n {
        let s = Pendulum::observe(env.state().ok_or("missing state")?);
        let a = baseline.act(&s, &mut rng)?.action;
        total += env.step(&a, &mut rng)?.reward;
    }
    Ok(total)
}

// Q used by search, the same horizon from the unrounded state, and the full remaining return of the controller.
fn estimates(
    weights: &[f64],
    env: &Pendulum,
    a: Torque,
    remaining: usize,
    settings: Settings,
) -> Result<[f64; 4]> {
    let Settings {
        rollout: lookahead,
        gamma,
        ..
    } = settings;
    let state = env.state().ok_or("closed state")?;
    let step = Pendulum::predict(Pendulum::observe(state), a)?;
    let predicted = step
        .backup(gamma)
        .apply(rollout(weights, step.observation, settings));
    let mut total = Backup::identity();
    let mut short = 0.;
    let mut discounted = 0.;
    let mut raw = 0.;
    let mut state = state;
    for i in 0..remaining.max(1 + lookahead) {
        let action = if i == 0 {
            a
        } else {
            controller(weights, Pendulum::observe(state))
        };
        let next = Pendulum::simulate(state, action)?;
        total = total.then(next.backup(gamma));
        if i == lookahead {
            short = total.reward;
        }
        if i < remaining {
            raw += next.reward;
            discounted = total.reward;
        }
        state = next.observation;
    }
    Ok([predicted, short, discounted, raw])
}

pub(super) fn compare(
    weights: &[f64],
    starts: u64,
    trials: usize,
    settings: Settings,
    episode: Option<usize>,
) -> Result<()> {
    // Use the same independent proposal stream as the two sweeps in the paired study. A one-level UCT run can consume extra random draws when breaking allocation ties.
    let settings = Settings {
        search: Search::Sweep,
        ..settings
    };
    let small = plan(weights, starts, trials, 32, settings)?;
    let large = plan(weights, starts, trials, 128, settings)?;
    let pair = large.paired_rewards(&small)?;
    let (index, (b, a)) = small
        .episodes()
        .iter()
        .zip(large.episodes())
        .enumerate()
        .filter(|(i, _)| episode.is_none_or(|n| n == *i))
        .min_by(|(_, (b1, a1)), (_, (b2, a2))| {
            (a1.reward - b1.reward).total_cmp(&(a2.reward - b2.reward))
        })
        .ok_or("no episodes")?;
    println!(
        "lookahead={} gamma={} small={:.6} large={:.6} delta={:+.6} se={:.6} higher={} lower={} episode={index} before={:.6} after={:.6}",
        settings.rollout,
        settings.gamma,
        small.mean_reward(),
        large.mean_reward(),
        pair.mean_delta,
        pair.standard_error.unwrap_or_default(),
        pair.higher,
        pair.lower,
        b.reward,
        a.reward
    );

    // Reconstruct the runner's reset and policy streams. Check both against the observed totals below.
    let mut seeds = Rng::new(starts);
    for _ in 0..index {
        seeds.next_u64();
    }
    let (mut env, mut rng) = super::fortify::reset(&mut seeds)?;
    let guarded = super::fortify::episode(weights, settings, env.clone(), rng.clone(), false)?;
    assert!((guarded.baseline - b.reward).abs() < 1e-8);
    println!(
        "retained={:.6} guarded={:.6} replacements={} extra_steps={}",
        guarded.baseline, guarded.reward, guarded.replacements, guarded.steps
    );
    let mut baseline = actor(weights, 32, settings);
    let mut candidate = actor(weights, 128, settings);
    let mut expected = tail(env.clone(), rng.clone(), Pendulum::LIMIT, &mut baseline)?;
    assert!((expected - b.reward).abs() < 1e-9);
    let mut actual = 0.;
    let mut sum = 0.;
    let mut changes = 0;
    let mut stages = [0.; 4];
    let mut blocks = Vec::new();
    let mut block = 0.;
    let mut first_upright = None;
    let mut ranking = Vec::new();
    for i in 0..Pendulum::LIMIT {
        let before = env.clone();
        let state = before.state().ok_or("closed state")?;
        let s = Pendulum::observe(state);
        let mut other = rng.clone();
        let x = baseline.act(&s, &mut other)?;
        let y = candidate.act(&s, &mut rng)?;
        assert_eq!(rng, other);
        assert!(
            x.info.policy.iter().map(|v| v.0).eq(y
                .info
                .policy
                .iter()
                .take(x.info.policy.len())
                .map(|v| v.0))
        );
        let predicted_delta =
            y.info.value.ok_or("missing best")? - x.info.value.ok_or("missing best")?;
        // A tied optimum split over several slots can round by a few units in the last place.
        assert!(predicted_delta >= -1e-10);
        let reward = env.step(&y.action, &mut Rng::new(0))?.reward;
        actual += reward;
        block += reward;
        if (i + 1) % 25 == 0 {
            blocks.push(block);
            block = 0.;
        }
        let [cos, _, speed] = s;
        if first_upright.is_none() && cos > 0.95 && speed.abs() < 1. {
            first_upright = Some(i);
        }
        if x.action == y.action {
            expected -= reward;
            continue;
        }
        changes += 1;
        let remaining = Pendulum::LIMIT - i;
        let after = tail(env.clone(), rng.clone(), remaining - 1, &mut baseline)?;
        let advantage = Backup {
            reward,
            discount: 1.,
        }
        .shaped(expected, after)
        .reward;
        expected = after;
        sum += advantage;
        let q0 = estimates(weights, &before, x.action, remaining, settings)?;
        let q1 = estimates(weights, &before, y.action, remaining, settings)?;
        let mut delta = q1;
        for (d, q) in delta.iter_mut().zip(q0) {
            *d -= q;
        }
        assert!((delta[0] - predicted_delta).abs() < 1e-10);
        for (total, x) in stages.iter_mut().zip(delta) {
            *total += x;
        }
        ranking.push((advantage, i, state, x.action, y.action, delta));
    }
    assert!((actual - a.reward).abs() < 1e-9);
    assert!((sum - (a.reward - b.reward)).abs() < 1e-8);
    println!(
        "different={changes} exact_sum={sum:+.8} episode_change={:+.8}",
        a.reward - b.reward
    );
    let [predicted, precise, long, raw] = stages;
    println!(
        "predicted={predicted:+.5} precision={:+.5} horizon={:+.5} discount={:+.5} replanning={:+.5}",
        precise - predicted,
        long - precise,
        raw - long,
        sum - raw
    );
    println!("candidate_reward_per_25={blocks:.3?} first_upright={first_upright:?}");
    ranking.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
    for (advantage, i, state, a0, a1, delta) in ranking.iter().take(8) {
        println!(
            "step={i:3} state={state:.8?} torque={a0:.8?}->{a1:.8?} prediction/full_precision/remaining/undiscounted={delta:+.6?} replan={advantage:+.6}"
        );
    }
    Ok(())
}

#[test]
fn reconstructs_both_rng_streams_and_telescope_even_for_the_failed_swing() -> Result<()> {
    let weights = super::learn(37)?;
    compare(&weights, 3791, 3, Settings::one(24, 0.99), Some(2))
}
