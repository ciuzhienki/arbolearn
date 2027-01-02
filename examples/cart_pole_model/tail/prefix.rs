//! Change the depth of the return on a fixed allocation and compare real trajectories.

use super::*;

fn replay_gaps<const N: usize>(
    tree: &ModelSearch<State, usize, f64>,
    horizons: [NonZeroU32; N],
) -> Result<[f64; N]> {
    let rows = tree.outcome().replay_horizons(horizons)?;
    let value = |a| {
        rows.iter()
            .find(|b| b.action == a)
            .map(|r| r.value)
            .ok_or("missing visited action")
    };
    let mut right = value(1)?;
    for (q, left) in right.iter_mut().zip(value(0)?) {
        *q -= left;
    }
    Ok(right)
}

#[derive(Default, Clone, Copy)]
struct Contributions {
    roots: usize,
    changed: usize,
    returns: usize,
    allocation: usize,
    noise: usize,
    restored: usize,
    exceeds: usize,
}

impl Contributions {
    // Change one term in the margin at a time, on the same observation.
    fn observe(&mut self, full: DecisionScores, short: DecisionScores, gap: f64) {
        let original = full.action;
        self.exceeds += usize::from((full.gap - gap).abs() > 1e-9);
        let frozen = DecisionScores { gap, ..full };
        let returns = frozen.choose(frozen.scale);
        let allocated = short.choose(frozen.scale);
        self.roots += 1;
        self.changed += usize::from(original != short.action);
        self.returns += usize::from(original != returns);
        self.allocation += usize::from(returns != allocated);
        self.noise += usize::from(allocated != short.action);
        self.restored += usize::from(original != short.action && returns == short.action);
    }
}

fn fixed_prefix<const N: usize>(
    model: &Forecast,
    budget: u32,
    horizons: [NonZeroU32; N],
    start: u64,
    trials: usize,
) -> Result<([Contributions; N], Metrics, [Metrics; N])> {
    let mut terms = [Contributions::default(); N];
    let baseline = score_policy(
        &mut |obs: &View, _: &mut Rng| -> Result<Decision<usize>> {
            let full = search_tree(model, obs, budget, None)?;
            let gaps = replay_gaps(&full, horizons)?;
            let original = read_scores(&full, budget)?;
            for ((summary, gap), h) in terms.iter_mut().zip(gaps).zip(horizons) {
                let short = search_tree(model, obs, budget, Some(h))?;
                summary.observe(original, read_scores(&short, budget)?, gap);
            }
            Ok(Decision::new(original.action))
        },
        start,
        trials,
    )?;
    // Replay each horizon on its own real trajectory. A new observation after the first changed action still needs a fresh search.
    let mut replays = [Metrics::default(); N];
    for (replay, h) in replays.iter_mut().zip(horizons) {
        *replay = score_policy(
            &mut |obs: &View, _: &mut Rng| -> Result<Decision<usize>> {
                let full = search_tree(model, obs, budget, None)?;
                let [gap] = replay_gaps(&full, [h])?;
                let score = DecisionScores {
                    gap,
                    ..read_scores(&full, budget)?
                };
                Ok(Decision::new(score.choose(score.scale)))
            },
            start,
            trials,
        )?;
    }
    Ok((terms, baseline, replays))
}

pub(crate) fn prefix(panel: Option<(u64, u64)>) -> Result<()> {
    let (seed, start) = panel.unwrap_or((95007, START));
    println!("training seed {seed}, {TRIALS} real starts from {start}");
    let rows = collect(seed, 8192)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    let horizons = [
        NonZeroU32::new(16).ok_or("zero horizon")?,
        NonZeroU32::new(32).ok_or("zero horizon")?,
    ];
    let (terms, base, replays) = fixed_prefix(&model, 512, horizons, start, TRIALS)?;
    for ((depth, t), replay) in horizons.into_iter().zip(terms).zip(replays) {
        println!(
            "depth {depth} roots {} changed {} different_gap {} returns {} allocation {} noise {} restored {} original {:.6} replay {:.6} rail {} pole {}",
            t.roots,
            t.changed,
            t.exceeds,
            t.returns,
            t.allocation,
            t.noise,
            t.restored,
            base.score,
            replay.score,
            replay.rail,
            replay.pole
        );
    }
    Ok(())
}

#[test]
fn trace_drives_the_same_real_trajectory_as_the_controller() -> Result<()> {
    // Exercise the same independent searches in a short debug panel.
    // The release test retains the original fitted model and full budget.
    let (samples, budget, depth) = if cfg!(debug_assertions) {
        (256, 32, 3)
    } else {
        (8192, 512, 16)
    };
    let rows = collect(95007, samples)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    let (counts, measured) = matched(&model, budget, START, 1)?;
    // A horizon beyond every possible expansion leaves all returns and decisions unchanged, including in the separate rollout.
    let ([terms], original, [replay]) = fixed_prefix(&model, budget, [NonZeroU32::MAX], START, 1)?;
    assert_eq!(terms.roots, counts.count);
    assert_eq!(original, measured);
    assert_eq!(replay, measured);
    assert_eq!((terms.changed, terms.exceeds, terms.returns), (0, 0, 0));
    assert_eq!(counts.count as f64, measured.score);
    assert_eq!(
        measured,
        rollout(&model, budget, None, None, false, START, 1)?
    );
    let horizon = NonZeroU32::new(depth);
    let direct = rollout(&model, budget, None, horizon, false, START, 1)?;
    let panel = play(&model, SplitPrior(1., 4., horizon), budget, START, 1, 0.5)?;
    assert!(panel.predictions > 0);
    assert_eq!(direct.score, panel.score);
    assert_eq!((direct.rail, direct.pole), (panel.rail, panel.pole));
    Ok(())
}

#[test]
fn each_binary_margin_change_is_charged_to_a_single_intervention() -> Result<()> {
    let rows = collect(131017, 128)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    let horizons = [NonZeroU32::MIN, NonZeroU32::new(3).ok_or("empty horizon")?];
    let (terms, original, _) = fixed_prefix(&model, 16, horizons, START, 2)?;
    assert!(terms.iter().any(|t| t.returns > 0));
    for term in terms {
        assert_eq!(term.roots as f64, original.score * 2.);
        // The three interventions form a chain of binary choices. An even number of flips restores the original action.
        let flips = term.returns + term.allocation + term.noise;
        assert!(flips >= term.changed);
        assert_eq!(flips % 2, term.changed % 2);
        assert!(term.restored <= term.returns.min(term.changed));
    }
    Ok(())
}
