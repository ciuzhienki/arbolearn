//! Test whether a uniform component can make full replay correction
//! compatible with the table learner's upper bound on the step size.

use super::{
    ALIGNED, CAPACITY as ROWS, Collection, GAMMA, MAX_BATCH as BATCH, Mdp, Result, Row, Rule,
    Table, tasks,
};
use arbolearn::{rl::control::Error, rng::Rng, root::VisitSampler};

const UPDATES: usize = ALIGNED.draws / BATCH;
const DEN: usize = 4;
const ALPHA: f64 = 1. / DEN as f64;
const CAP: u64 = 16;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Arm {
    Uniform,
    SqrtCap,
    MixCap,
    MixRaw,
    FullCap,
}

impl Arm {
    fn mixed(self) -> bool {
        matches!(self, Self::MixCap | Self::MixRaw)
    }

    // For mixed draws, q = a/N + (1-a)m/M with a = 1/DEN.
    // Evaluate a/(Nq) first. Even when conversion rounds both integers
    // to the same float, this ratio stays at most one. Scaling by four
    // and then by the learner's quarter rate is exact.
    fn weight(self, total: u128, n: usize, mass: u64) -> f64 {
        let scaled = n as u128 * u128::from(mass);
        match self {
            Self::Uniform => 1.,
            Self::SqrtCap => (total as f64 / scaled as f64).sqrt(),
            Self::MixCap | Self::MixRaw => {
                let denominator = total + (DEN - 1) as u128 * scaled;
                (total as f64 / denominator as f64) * DEN as f64
            }
            Self::FullCap => total as f64 / scaled as f64,
        }
    }
}

#[derive(Default)]
struct Fit {
    accepted: usize,
    halfway: Option<f64>,
    score: f64,
    policy: String,
    sum_w: f64,
    sum_w2: f64,
    max_rate_tried: f64,
    max_q: f64,
    max_mass: u64,
    above_cap: usize,
}

fn pool(task: &Mdp, seed: u64) -> Result<(Vec<Row>, u64)> {
    let (mut source, sampler_seed) = tasks::source(task, Collection::Coverage, seed)?;
    let empty = Table::default();
    let rows = (0..ROWS)
        .map(|i| source.next(&empty, i))
        .collect::<Result<Vec<_>>>()?;
    Ok((rows, sampler_seed))
}

fn train(task: &Mdp, rows: &[Row], arm: Arm, seed: u64) -> Result<Fit> {
    let n = rows.len();
    let mut priority = Rng::new(seed);
    let mut uniform = priority.fork();
    let mut branch = priority.fork();
    let mut masses: VisitSampler = std::iter::repeat_n(1, n).collect();
    let mut table = Table::default();
    let mut fit = Fit {
        max_mass: 1,
        ..Default::default()
    };
    let mut draws = Vec::with_capacity(BATCH);
    for _ in 0..UPDATES {
        draws.clear();
        let total = masses.total();
        let mut reject = false;
        // Freeze masses for the whole batch. Consume the same three
        // streams in every arm, even when the choice ignores one.
        for _ in 0..BATCH {
            let u = uniform.index(n).ok_or("empty pool")?;
            let p = masses.draw(&mut priority).ok_or("empty priority tree")?;
            let coin = branch.index(DEN) == Some(0);
            let id = if arm == Arm::Uniform || (arm.mixed() && coin) {
                u
            } else {
                p
            };
            let weight = arm.weight(total, n, masses.count(id).ok_or("missing mass")?);
            fit.max_rate_tried = fit.max_rate_tried.max(ALPHA * weight);
            reject |= ALPHA * weight > 1.;
            draws.push((rows.get(id).ok_or("missing row")?, weight));
        }
        let before = reject.then(|| table.clone());
        let result = table
            .learner(ALPHA, GAMMA, Rule::GREEDY)?
            .update_weighted(draws.iter().copied());
        let report = match result {
            Err(Error::InvalidLearningRate) if reject && arm == Arm::FullCap => {
                if before.as_ref() != Some(&table) {
                    return Err("rejected batch changed the table".into());
                }
                break;
            }
            other => other?,
        };
        if reject || report.len() != BATCH {
            return Err("invalid update report".into());
        }
        for (&(row, w), update) in draws.iter().zip(report) {
            fit.sum_w += w;
            fit.sum_w2 += w * w;
            fit.max_q = fit.max_q.max(update.after.abs());
            if arm != Arm::Uniform {
                // Same post-write residual as key_grid/priority. Source
                // records the pool index. Last write wins on duplicates.
                let scaled = (8. * (update.target - update.after).abs()).round();
                if !scaled.is_finite() || scaled >= u64::MAX as f64 {
                    return Err("priority out of range".into());
                }
                let raw = 1 + scaled as u64;
                fit.above_cap += usize::from(raw > CAP);
                let mass = if arm == Arm::MixRaw {
                    raw
                } else {
                    raw.min(CAP)
                };
                masses.set(row.info, mass).ok_or("unknown slot")?;
                fit.max_mass = fit.max_mass.max(mass);
            }
        }
        fit.accepted += 1;
        if fit.accepted == UPDATES / 2 {
            fit.halfway = Some(tasks::score(task, &table)?.0);
        }
    }
    let (score, policy) = tasks::score(task, &table)?;
    fit.score = score;
    fit.policy = tasks::encode(&policy)?;
    Ok(fit)
}

pub(super) fn experiment() -> Result<()> {
    use Arm::*;
    println!(
        "panel,task,seed,arm,rows,batch,accepted_batches,draws,status,half_return,return,policy,max_abs_reward,mean_rate,max_rate_tried,weight_fraction,max_abs_q,max_mass,would_clip"
    );
    for (panel, first) in [("main", 183_701), ("fresh", 184_701)] {
        for (name, task) in tasks::models()? {
            for seed in first..first + 32 {
                let (rows, sampler_seed) = pool(&task, seed)?;
                let scale = rows.iter().map(|r| r.next.reward.abs()).fold(0., f64::max);
                for arm in [Uniform, SqrtCap, MixCap, MixRaw, FullCap] {
                    let fit = train(&task, &rows, arm, sampler_seed)?;
                    let status = if fit.accepted == UPDATES {
                        "complete"
                    } else {
                        "invalid_rate"
                    };
                    let half = fit.halfway.map(|x| x.to_string()).unwrap_or_default();
                    let accepted = BATCH * fit.accepted;
                    let n = accepted as f64;
                    let mean_rate = ALPHA * fit.sum_w / n;
                    let fraction = fit.sum_w.powi(2) / (n * fit.sum_w2);
                    println!(
                        "{panel},{name},{seed},{arm:?},{ROWS},{BATCH},{},{accepted},{status},{half},{},{},{scale},{mean_rate},{},{fraction},{},{},{}",
                        fit.accepted,
                        fit.score,
                        fit.policy,
                        fit.max_rate_tried,
                        fit.max_q,
                        fit.max_mass,
                        fit.above_cap
                    );
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mixed_weights_recover_every_uniform_contribution_with_a_bounded_rate() {
        for counts in [&[1, 15][..], &[1, u64::MAX, 2][..], &[1, 1, 1, 1][..]] {
            let visits: VisitSampler = counts.iter().copied().collect();
            let n = visits.len();
            for (i, &m) in counts.iter().enumerate() {
                let q = ALPHA / n as f64 + (1. - ALPHA) * visits.probability(i).unwrap();
                let w = Arm::MixRaw.weight(visits.total(), n, m);
                assert!(w > 0. && ALPHA * w <= 1.);
                assert!((q * w * n as f64 - 1.).abs() < 1e-14);
            }
        }
        assert_eq!(ALPHA * Arm::FullCap.weight(16, 2, 1), 2.);
    }

    fn cliff() -> Result<Mdp> {
        tasks::models()?
            .into_iter()
            .find_map(|(name, task)| (name == "slippery").then_some(task))
            .ok_or_else(|| "missing cliff task".into())
    }

    #[test]
    fn clipped_priorities_alone_can_still_reject_the_last_batch() -> Result<()> {
        let task = cliff()?;
        for (seed, accepted, excess) in [(183_722, 484, 46.), (184_716, 511, 1.)] {
            let (rows, sampler_seed) = pool(&task, seed)?;
            let full = train(&task, &rows, Arm::FullCap, sampler_seed)?;
            assert_eq!(full.accepted, accepted);
            assert_eq!(full.max_rate_tried, 1. + excess / (DEN * ROWS) as f64);
            let mixed = train(&task, &rows, Arm::MixCap, sampler_seed)?;
            assert_eq!(mixed.accepted, UPDATES);
            assert!(mixed.max_rate_tried <= 1.);
        }
        Ok(())
    }

    #[test]
    fn a_bounded_rate_does_not_guarantee_an_improved_policy() -> Result<()> {
        let task = cliff()?;
        let (rows, sampler_seed) = pool(&task, 184_706)?;
        let capped = train(&task, &rows, Arm::MixCap, sampler_seed)?;
        let raw = train(&task, &rows, Arm::MixRaw, sampler_seed)?;
        assert_eq!((capped.accepted, raw.accepted), (UPDATES, UPDATES));
        assert!(raw.max_mass > CAP && raw.max_rate_tried <= 1.);
        assert!(raw.score + 300. < capped.score);
        Ok(())
    }
}
