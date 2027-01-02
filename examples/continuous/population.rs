//! Treat a complete controller as one root action. Each fresh outcome is an
//! episode return. Fit a Gaussian from a fixed or adaptive visit allocation.

use super::{
    CrossEntropy, GENERATIONS, POPULATION, Pendulum, Result, Rng, Rule, SampledPlanner, Step, score,
};
use arbolearn::sampled::{Finalists, RootSchedule, Scenarios};

#[path = "population/generations.rs"]
pub(super) mod generations;
#[path = "population/partial.rs"]
pub(super) mod partial;

const REPEATS: u32 = 4;
const HOLDOUT: usize = 64;
const ELITES: Rule = Rule::Elite(POPULATION.elite);

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Allocation {
    Independent,
    Common,
    Uct,
    ScaledUct,
    TwoThenUct,
    TwoThenScaled,
    SharedScaled,
    TwoSharedScaled,
    Halving,
    SharedHalving,
    TwoSharedHalving,
}
use Allocation::*;

const MODES: [Allocation; 11] = [
    Independent,
    Common,
    Uct,
    ScaledUct,
    TwoThenUct,
    TwoThenScaled,
    SharedScaled,
    TwoSharedScaled,
    Halving,
    SharedHalving,
    TwoSharedHalving,
];

impl Allocation {
    fn schedule(self) -> RootSchedule {
        RootSchedule {
            initial_rounds: match self {
                Independent | Common => REPEATS,
                TwoThenUct | TwoThenScaled | TwoSharedScaled | TwoSharedHalving => 2,
                _ => 1,
            },
            scenarios: match self {
                Common | SharedScaled | TwoSharedScaled | SharedHalving | TwoSharedHalving => {
                    Scenarios::Shared
                }
                _ => Scenarios::BySlot,
            },
        }
    }
}

fn generation(
    optimizer: &CrossEntropy,
    allocation: Allocation,
    seed: u64,
    episode: impl FnMut(&[f64; 5], u64) -> Result<f64>,
) -> Result<Finalists<[f64; 5]>> {
    generation_at(optimizer, allocation, seed, 0, episode)
}

fn generation_at(
    optimizer: &CrossEntropy,
    allocation: Allocation,
    seed: u64,
    extra: u32,
    mut episode: impl FnMut(&[f64; 5], u64) -> Result<f64>,
) -> Result<Finalists<[f64; 5]>> {
    let width = u32::try_from(POPULATION.population)?;
    let budget = (width * REPEATS)
        .checked_add(extra)
        .ok_or("invalid episode budget")?;
    let mut evaluations = 0;
    let step = |_: &(), candidate: &[f64; 5], rng: &mut Rng| -> Result<Step<()>> {
        evaluations += 1;
        Ok(Step::terminal((), episode(candidate, rng.next_u64())?))
    };
    let proposal = optimizer.proposal::<5, _>(|_: &()| 0.)?;
    let mut tree = SampledPlanner::repeated_sweep(step, proposal, width, allocation.schedule())?;
    // After coverage the allocator spends the remaining visits.
    tree.config.simulations = budget;
    if matches!(
        allocation,
        ScaledUct | TwoThenScaled | SharedScaled | TwoSharedScaled
    ) {
        // Same UCT order as using the mean reward per time step.
        tree.config.exploration *= Pendulum::LIMIT as f64;
    }
    let result = if matches!(allocation, Halving | SharedHalving | TwoSharedHalving) {
        let minimum = u32::try_from(2 * POPULATION.elite)?;
        tree.search_halving(&[(seed, &())], minimum)?.pop()
    } else {
        tree.search(&[(seed, &())])?.pop().map(Finalists::from)
    }
    .ok_or("no search result")?;
    if result.root().policy.len() != POPULATION.population || evaluations != budget {
        return Err("unmatched population or episode budget".into());
    }
    Ok(result)
}

#[derive(Default)]
struct Stats {
    holdout: Vec<f64>,
    first_gap: Vec<f64>,
    singletons: usize,
    busiest: u64,
}

fn study(first: u64, fits: u64) -> Result<[(Allocation, Stats); MODES.len()]> {
    let mut stats = MODES.map(|mode| (mode, Stats::default()));
    for seed in first..first.checked_add(fits).ok_or("fit seeds overflow")? {
        let mut draw = Rng::new(seed);
        let probe = draw.next_u64();
        let test = draw.next_u64();
        let rounds = [(); GENERATIONS].map(|()| draw.next_u64());
        let mut cohort = Vec::new();
        let mut reference = Vec::new();
        for (allocation, stats) in &mut stats {
            let mut optimizer = CrossEntropy::new([0.; 5], 1., POPULATION, seed)?;
            for (round, tree_seed) in rounds.into_iter().enumerate() {
                let selection = generation(&optimizer, *allocation, tree_seed, |w, reset| {
                    Ok(score(w, reset, 1)?.mean_reward())
                })?;
                let root = selection.root();
                if round == 0 {
                    // Score exactly one common population on held-out starts. This
                    // audit never affects sampling, ranking, or later training.
                    if cohort.is_empty() {
                        for m in &root.policy {
                            cohort.push(m.action);
                            reference.push(score(&m.action, probe, HOLDOUT)?.mean_reward());
                        }
                    }
                    if !root
                        .policy
                        .iter()
                        .map(|m| m.action)
                        .eq(cohort.iter().copied())
                    {
                        return Err("different initial proposals".into());
                    }
                    let means = selection
                        .retained()
                        .policy
                        .iter()
                        .map(|m| m.mean)
                        .collect::<Vec<_>>();
                    let probes = selection
                        .slots()
                        .iter()
                        .map(|&i| reference.get(i).copied().ok_or("missing finalist"))
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let actual = ELITES.expected_with(&means, &probes)?;
                    stats.first_gap.push(ELITES.expected(&reference)? - actual);
                }
                let counts = root.policy.iter().map(|m| m.visits);
                stats.singletons += counts.clone().filter(|&n| n == 1).count();
                stats.busiest += u64::from(counts.max().ok_or("empty root")?);
                optimizer.fit_finalists(&selection, ELITES)?;
            }
            stats
                .holdout
                .push(score(optimizer.center(), test, HOLDOUT)?.mean_reward());
        }
    }
    Ok(stats)
}

// Fits are independent. Episodes sharing the same fitted policy are not.
fn paired(values: &[f64], baseline: &[f64]) -> (f64, f64, usize) {
    let n = values.len() as f64;
    let deltas = values.iter().zip(baseline).map(|(a, b)| a - b);
    let delta = deltas.clone().sum::<f64>() / n;
    let se = (deltas.clone().map(|x| (x - delta).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
    (delta, se, deltas.filter(|&x| x > 0.).count())
}

pub(super) fn compare(first: u64, fits: u64) -> Result<()> {
    let stats = study(first, fits)?;
    let [(Independent, baseline), ..] = &stats else {
        return Err("missing reference".into());
    };
    let common = &stats
        .iter()
        .find(|(mode, _)| matches!(mode, Common))
        .ok_or("missing shared reference")?
        .1;
    let n = fits as f64;
    let generations = n * GENERATIONS as f64;
    println!(
        "first={first} fits={fits} generations={GENERATIONS} evaluations={} probe={HOLDOUT} test={HOLDOUT}",
        POPULATION.population * REPEATS as usize
    );
    for (allocation, row) in &stats {
        let (vs_common, common_se, _) = paired(&row.holdout, &common.holdout);
        let (gap_common, gap_common_se, _) = paired(&row.first_gap, &common.first_gap);
        let (delta, se, better) = paired(&row.holdout, &baseline.holdout);
        let (gap_delta, gap_se, _) = paired(&row.first_gap, &baseline.first_gap);
        println!(
            "{allocation:?} one_episode={:.2} most_episodes={:.2} first_gap={:.3} gap_delta={gap_delta:+.3} gap_se={gap_se:.3} score={:.3} delta={delta:+.3} se={se:.3} better={better} vs_common={vs_common:+.3} common_se={common_se:.3} gap_common={gap_common:+.3} gap_common_se={gap_common_se:.3}",
            row.singletons as f64 / generations,
            row.busiest as f64 / generations,
            row.first_gap.iter().sum::<f64>() / n,
            row.holdout.iter().sum::<f64>() / n,
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allocations_replay_the_same_draws_and_match_per_slot_episode_counts() -> Result<()> {
        let policy = CrossEntropy::new([0.; 5], 1., POPULATION, 31)?;
        let mut baseline = Vec::<([f64; 5], Vec<u64>)>::new();
        for allocation in MODES {
            let mut episodes = Vec::new();
            let selection = generation(&policy, allocation, 17, |w, seed| {
                let reward = score(w, seed, 1)?.mean_reward();
                episodes.push((*w, seed, reward));
                Ok(reward)
            })?;
            let root = selection.root();
            assert_eq!(episodes.len(), POPULATION.population * REPEATS as usize);
            for (slot, m) in root.policy.iter().enumerate() {
                let samples = episodes.iter().filter(|(w, _, _)| *w == m.action);
                let seeds = samples.clone().map(|(_, s, _)| *s).collect::<Vec<_>>();
                if allocation == Independent {
                    baseline.push((m.action, seeds.clone()));
                }
                let (proposal, _) = baseline.get(slot).ok_or("missing draw")?;
                assert_eq!(proposal, &m.action);
                let schedule = allocation.schedule();
                let other = if schedule.scenarios == Scenarios::Shared {
                    0
                } else {
                    slot
                };
                let (_, starts) = baseline.get(other).ok_or("missing starts")?;
                assert!(seeds.iter().zip(starts).all(|(a, b)| a == b));
                assert_eq!(seeds.len(), m.visits as usize);
                assert!(m.visits >= schedule.initial_rounds);
                let reward = samples.map(|(_, _, r)| r).sum::<f64>();
                assert!((reward / f64::from(m.visits) - m.mean).abs() < 1e-9);
            }
            let mut via_root = policy.clone();
            let mut via_labels = policy.clone();
            assert!(via_root.fit_finalists(&selection, ELITES)?);
            via_labels.distill(&selection.retained().targets_with(ELITES)?)?;
            assert_eq!(via_root, via_labels);
        }
        Ok(())
    }

    #[test]
    fn uncertainty_uses_differences_between_fits() {
        assert_eq!(paired(&[1., 15.], &[0., 12.]), (2., 1., 2));
        assert_eq!(paired(&[0., 11.], &[1., 12.]), (-1., 0., 0));
    }

    #[test]
    fn overflowing_fit_seeds_stop_before_training() {
        assert!(study(u64::MAX, 2).is_err());
    }
}
