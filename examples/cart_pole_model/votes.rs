//! Vote across successive doublings without resetting the tree.
//! Two equally allocated actions make the intermediate recommendations
//! comparable to separate searches with smaller budgets.
use super::*;
use arbolearn::rl::EpisodeStart;
use std::collections::HashMap;

fn path(model: &Forecast, obs: &View, budget: u32) -> Result<([usize; 5], usize)> {
    let first = NonZeroU32::new(budget / 16).ok_or("zero interval")?;
    let tree = run_tree(model, obs, budget, None, Some(first))?;
    let out = tree.outcome();
    if out.missed_checkpoints() != Some(0) {
        return Err("incomplete checkpoint schedule".into());
    }
    let marks = out.checkpoints().ok_or("missing collector")?;
    let last = out.played_action().ok_or("no recommendation")?;
    let targets = out.checkpoint_targets(marks).ok_or("no vote")?;
    let winner = *targets.preferred_mode(&last).ok_or("no winner")?;
    // A driver may stop without polling again at the final count.
    let mut actions = [last; 5];
    let mut samples = marks.observations().iter().copied();
    for (slot, divisor) in actions.iter_mut().zip([16, 8, 4, 2]) {
        let (n, action) = samples.next().ok_or("missing vote")?;
        if n != u64::from(budget / divisor) {
            return Err("unexpected vote count".into());
        }
        *slot = action;
    }
    if let Some(final_row) = samples.next()
        && (final_row != (u64::from(budget), last) || samples.next().is_some())
    {
        return Err("unexpected final checkpoint".into());
    }
    Ok((actions, winner))
}

pub(super) fn fit(train: u64, budget: u32, trials: usize, steps: usize) -> Result<Forecast> {
    if budget < 32 || !budget.is_multiple_of(32) || trials == 0 {
        return Err("expected a positive multiple of 32 visits and positive trial count".into());
    }
    if steps == 0 {
        return Err("expected at least one training transition".into());
    }
    let rows = collect(train, steps)?;
    augment(&Forecast::fit(&rows)?, &rows)
}

pub(crate) fn run(train: u64, start: u64, budget: u32, trials: usize, steps: usize) -> Result<()> {
    let model = fit(train, budget, trials, steps)?;
    let plain = rollout(&model, budget, None, None, false, start, trials)?;
    println!(
        "last train {train} start {start} budget {budget} trials {trials} score {:.6} rail {} pole {} rows {steps}",
        plain.score, plain.rail, plain.pole
    );
    let mut changed = [0; 5];
    let mut roots = 0;
    let voted = score_policy(
        &mut |obs: &View, _: &mut Rng| -> Result<Decision<usize>> {
            let (choices, action) = path(&model, obs, budget)?;
            roots += 1;
            for (count, c) in changed.iter_mut().zip(choices) {
                *count += usize::from(c != action);
            }
            Ok(Decision::new(action))
        },
        start,
        trials,
    )?;
    println!(
        "votes train {train} start {start} budget {budget} trials {trials} roots {roots} changed {changed:?} score {:.6} rail {} pole {} rows {steps}",
        voted.score, voted.rail, voted.pole
    );
    Ok(())
}

#[derive(Clone, Copy, Debug)]
enum Readout {
    Final,
    All,
    Recent,
    Unanimous,
}

impl Readout {
    fn action(self, [a, b, c, d, last]: [usize; 5], vote: usize) -> usize {
        match self {
            Self::Final => last,
            Self::All => vote,
            // Two earlier recommendations can outvote the final move.
            Self::Recent if c == d => c,
            Self::Unanimous if a == b && b == c && c == d => a,
            _ => last,
        }
    }
}

type Cache = HashMap<[u32; 4], ([usize; 5], usize)>;

fn cached(
    cache: &mut Cache,
    model: &Forecast,
    obs: &View,
    budget: u32,
) -> Result<([usize; 5], usize)> {
    let key = obs.state.map(f32::to_bits);
    if cache.len() >= 65536 {
        cache.clear();
    }
    Ok(match cache.entry(key) {
        std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
        std::collections::hash_map::Entry::Vacant(entry) => {
            *entry.insert(path(model, obs, budget)?)
        }
    })
}

/// The state and model determine every search in this experiment.
/// The two legal pushes have a stable order. Cache identical roots only
/// within this fit and budget. After controllers diverge each observes
/// its own trajectory from the same initial conditions.
pub(crate) fn study(
    train: u64,
    start: u64,
    budget: u32,
    trials: usize,
    steps: usize,
) -> Result<()> {
    let model = fit(train, budget, trials, steps)?;
    let mut cache = HashMap::new();
    for rule in [
        Readout::Final,
        Readout::All,
        Readout::Recent,
        Readout::Unanimous,
    ] {
        let mut patterns = [0usize; 16];
        let mut changes = 0;
        let report = score_policy(
            &mut |obs: &View, _: &mut Rng| -> Result<Decision<usize>> {
                let (actions, vote) = cached(&mut cache, &model, obs, budget)?;
                let played = rule.action(actions, vote);
                let [a, b, c, d, last] = actions;
                let mask = [a, b, c, d]
                    .into_iter()
                    .fold(0, |m, x| (m << 1) | usize::from(x != last));
                *patterns.get_mut(mask).ok_or("invalid vote mask")? += 1;
                changes += usize::from(played != last);
                Ok(Decision::new(played))
            },
            start,
            trials,
        )?;
        println!(
            "rule {rule:?} train {train} start {start} budget {budget} trials {trials} rows {steps} score {:.6} rail {} pole {} changed {changes} patterns {patterns:?}",
            report.score, report.rail, report.pole
        );
    }
    Ok(())
}

/// Compare the final recommendation with the vote, or compare a quarter
/// of the visits with the full budget. Only the readout changes.
pub(crate) fn trace(
    train: u64,
    start: u64,
    budget: u32,
    trials: usize,
    steps: usize,
    increase: bool,
) -> Result<()> {
    let model = fit(train, budget, trials, steps)?;
    let tag = if increase { "increase" } else { "branch" };
    for (trial, episode) in EpisodeStart::sequence(start).take(trials).enumerate() {
        let cache = std::cell::RefCell::new(Cache::new());
        let crossed = episode.cross(
            CartPole::default(),
            |obs: &View, _: &mut Rng| -> Result<_> {
                let (actions, vote) = cached(&mut cache.borrow_mut(), &model, obs, budget)?;
                let [_, _, quarter, _, last] = actions;
                Ok(Decision {
                    action: if increase {
                        [quarter, last]
                    } else {
                        [last, vote]
                    },
                    info: actions,
                })
            },
            CartPole::LIMIT,
        )?;
        let fork = crossed
            .fork
            .map(|(obs, decision)| (crossed.common_steps, obs.state, decision.info));
        let [[original, after], [once, both]] = crossed.paths;
        for (first, later, path) in [
            (false, false, original),
            (true, false, once),
            (false, true, after),
            (true, true, both),
        ] {
            let outcome = path.episode;
            let changed = path.changes;
            println!(
                "{tag} train {train} start {start} budget {budget} trial {trial} rows {steps} first {first} later {later} steps {} end {:?} changes {changed} fork {fork:?}",
                outcome.steps, outcome.end
            );
        }
    }
    Ok(())
}

#[test]
fn recent_and_unanimous_are_distinct_binary_votes() {
    for i in 0usize..32 {
        let a: [usize; 5] = std::array::from_fn(|j| (i >> j) & 1usize);
        let last = a[4];
        let vote = usize::from(a.iter().sum::<usize>() >= 3);
        assert_eq!(Readout::All.action(a, vote), vote);
        assert_eq!(
            Readout::Recent.action(a, vote),
            usize::from(a[2..].iter().sum::<usize>() >= 2)
        );
        assert_eq!(
            Readout::Unanimous.action(a, vote) != last,
            a[..4].iter().all(|&x| x != last)
        );
    }
}

#[test]
fn invalid_vote_studies_fail_before_training() {
    for (budget, trials, steps) in [
        (0, 1, 128),
        (40, 1, 128),
        (32, 0, 128),
        (32, 1, 0),
        (32, 1, usize::MAX),
    ] {
        assert!(run(1, 2, budget, trials, steps).is_err());
    }
}

#[test]
fn each_checkpoint_matches_a_separate_two_action_search() -> Result<()> {
    let rows = collect(95007, 8192)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    use arbolearn::rl::{Policy, planning::Play};
    use arbolearn::search::CheckpointVote;
    let dynamics = Deterministic::new(
        GAMMA,
        |s, a| model.step(s, a),
        |obs| mean_value(&model, obs.state),
    )?;
    let guided = Guided::new(dynamics, Boltzmann::new(1.)?, |s, _, a| model.q(*s, a))
        .with_interior_rule(Boltzmann::new(4.)?);
    let mut planner = Planner::new(guided, 512);
    planner.spec.noise = Noise::Zero;
    planner.play = Play::Mode;
    let mut policy = planner
        .recurrent()
        .with_tree_policy(CheckpointVote(NonZeroU32::new(32).ok_or("zero")?));
    for row in rows.iter().step_by(137) {
        let obs = &row.observation;
        let (choices, voted) = path(&model, obs, 512)?;
        let ones = choices.iter().filter(|&&a| a == 1).count();
        assert_eq!(voted, usize::from(ones >= 3));
        let decision = policy.act(obs, &mut Rng::new(1))?;
        assert_eq!(decision.action, voted);
        assert_eq!(decision.info.policy.len(), 2);
        for &(a, p) in &decision.info.policy {
            let n = choices.iter().filter(|&&choice| choice == a).count();
            assert_eq!(p, n as f64 / 5., "{choices:?} {decision:?}");
        }

        for (budget, action) in [32, 64, 128, 256, 512].into_iter().zip(choices) {
            assert_eq!(action, scores(&model, obs, budget)?.action);
        }
    }
    Ok(())
}
