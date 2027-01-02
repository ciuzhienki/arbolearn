//! One fit per row and one summary per task and panel. Costs cover both frozen searches and the single shared set of paired validation paths. The pilot, model fitting, and final exact policy comparison are offline.
//!
//! Both squared errors compare a pooled estimate to the same J128 - J8. Regret compares the chosen J with the larger of J8 and J128 at reset. All differences are adjusted minus raw, with paired SE across fits.

use super::{Fit, GAMMA, PAIRS, STEPS, Score, Task};

pub(super) fn headers() {
    println!(concat!(
        "\ncontrol_fit,panel,task,seed,horizon,gamma,changed_states,initial_rows,rows8,rows128,",
        "pairs,real_steps1,real_steps2,survival_draws,critic_lookups,j8,j128,delta,",
        "raw1,raw2,raw_switch,raw_sqerr_delta,raw_loss,raw_missed,raw_regret,",
        "adjusted1,adjusted2,adjusted_switch,adjusted_sqerr_delta,adjusted_loss,",
        "adjusted_missed,adjusted_regret"
    ));
    println!(concat!(
        "control_summary,panel,task,n,changed_fits,new_switches,vetoed_switches,",
        "raw_regret,adjusted_regret,d_regret,se_d_regret,raw_mse_delta,adjusted_mse_delta,",
        "d_mse_delta,se_d_mse_delta,raw_losses,raw_missed_wins,raw_mean_loss,raw_mean_missed,",
        "raw_worst_loss,raw_loss_seed,raw_worst_missed,raw_missed_seed,",
        "adjusted_losses,adjusted_missed_wins,adjusted_mean_loss,adjusted_mean_missed,",
        "adjusted_worst_loss,adjusted_loss_seed,adjusted_worst_missed,adjusted_missed_seed"
    ));
}

fn fields(score: Score) -> String {
    let [a, b] = score.estimate.blocks;
    let switch = u8::from(score.estimate.switch);
    let Score {
        squared_error,
        loss,
        missed,
        ..
    } = score;
    let regret = score.regret();
    format!("{a},{b},{switch},{squared_error},{loss},{missed},{regret}")
}

pub(super) fn record(panel: &str, task: Task, fit: &Fit) {
    let [a, b] = fit.recurrent;
    let initial = 2 * fit.roots;
    let pairs = if fit.changed > 0 { PAIRS * 2 } else { 0 };
    let [first, second] = fit.cost.steps;
    let search = format!("{initial},{a},{b}");
    let costs = format!(
        "{pairs},{first},{second},{},{}",
        fit.cost.draws, fit.cost.lookups
    );
    let (old, new) = (fit.baseline, fit.candidate);
    let delta = new - old;
    let raw = fields(fit.raw);
    let adjusted = fields(fit.adjusted);
    println!(
        "control_fit,{panel},{task:?},{},{STEPS},{GAMMA},{},{search},{costs},{old},{new},{delta},{raw},{adjusted}",
        fit.seed, fit.changed,
    );
}

fn paired(rows: &[Fit], value: impl Fn(Score) -> f64) -> String {
    let n = rows.len() as f64;
    let raw = rows.iter().map(|f| value(f.raw)).sum::<f64>() / n;
    let adjusted = rows.iter().map(|f| value(f.adjusted)).sum::<f64>() / n;
    let difference = |f: &Fit| value(f.adjusted) - value(f.raw);
    let mean = rows.iter().map(&difference).sum::<f64>() / n;
    let ss = rows
        .iter()
        .map(|f| (difference(f) - mean).powi(2))
        .sum::<f64>();
    let se = (ss / (n * (n - 1.))).sqrt();
    format!("{raw},{adjusted},{mean},{se}")
}

fn failures(rows: &[Fit], score: impl Fn(&Fit) -> Score) -> String {
    // As in the original report, 1e-9 affects only counts and seed labels.
    // A zero seed denotes no such case. All fits enter each mean.
    let side = |value: fn(Score) -> f64| {
        let cases = rows.iter().map(|f| (value(score(f)), f.seed));
        let mean = cases.clone().map(|(x, _)| x).sum::<f64>() / rows.len() as f64;
        let significant = cases.filter(|&(x, _)| x > 1e-9);
        let count = significant.clone().count();
        let (worst, seed) = significant
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((0., 0));
        (count, mean, worst, seed)
    };
    let (losses, loss, worst, seed) = side(|s| s.loss);
    let (misses, missed, best, other) = side(|s| s.missed);
    format!("{losses},{misses},{loss},{missed},{worst},{seed},{best},{other}")
}

pub(super) fn summary(panel: &str, task: Task, rows: &[Fit]) {
    let n = rows.len();
    let changed = rows.iter().filter(|f| f.changed > 0).count();
    let flips = |to| {
        rows.iter()
            .filter(|f| f.adjusted.estimate.switch == to && f.raw.estimate.switch != to)
            .count()
    };
    let regret = paired(rows, Score::regret);
    let mse = paired(rows, |s| s.squared_error);
    let raw = failures(rows, |f| f.raw);
    let adjusted = failures(rows, |f| f.adjusted);
    println!(
        "control_summary,{panel},{task:?},{n},{changed},{},{},{regret},{mse},{raw},{adjusted}",
        flips(true),
        flips(false),
    );
}
