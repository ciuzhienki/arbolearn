//! One row per fit retains every failure. Count steps across both policies. The two-block rule alone could skip the last block when the first gain is zero or negative. Count revisits to the start after the initial decision, and visits to states where the two actions differ. These two counters include both paths and all repeated decisions.
//!
//! All mean regrets and opportunity costs include unchanged fits. Each comparison is omission minus its indicated reference, paired by fit. Only counts and worst-case seed labels use the historical tolerance of 1e-9. Means and choices use the unrounded values.

use super::{Fit, GAMMA, Readout, STEPS, Task, Tie};

pub(super) fn headers() {
    println!(concat!(
        "\nomit_fit,panel,task,seed,horizon,gamma,changed_states,initial_rows,rows8,rows128,",
        "pairs,steps1,steps2,both_saved_steps,survival_draws,root_revisits,different_visits,",
        "positive1,negative1,zero1,positive2,negative2,zero2,real1,real2,tie,largest,remaining_mean,",
        "raw_switch,both_switch,omit_switch,j8,j128,delta,raw_regret,both_regret,omit_regret,",
        "avoided_loss,forgone_gain"
    ));
    println!(concat!(
        "omit_summary,panel,task,n,skipped,unreached,equal_returns,within,across,",
        "raw_switches,raw_losses,raw_missed_wins,raw_regret,",
        "both_switches,both_losses,both_missed_wins,both_regret,",
        "omit_switches,omit_losses,omit_missed_wins,omit_regret,",
        "d_regret,se_d_regret,d_vs_both,se_d_vs_both,mean_avoided_loss,mean_forgone_gain,",
        "worst_loss,loss_seed,worst_missed,missed_seed,worst_forgone,forgone_seed"
    ));
}

pub(super) fn record(panel: &str, task: Task, fit: &Fit) {
    let choice = &fit.choice;
    let [a, b] = choice.blocks;
    let [x, y] = choice.signs;
    let visits = &choice.visits;
    let [small, large] = fit.recurrent;
    let search = format!("{},{small},{large}", 2 * fit.roots);
    let costs = format!(
        "{},{},{},{},{},{},{}",
        x.count() + y.count(),
        a.steps,
        b.steps,
        choice.saved_steps,
        visits.draws,
        visits.revisits,
        visits.different,
    );
    let signs = format!(
        "{},{},{},{},{},{}",
        x.positive, x.negative, x.zero, y.positive, y.negative, y.zero
    );
    // A missing measurement stays empty for a skipped verification.
    let number = |x: Option<f64>| x.map(|v| v.to_string()).unwrap_or_default();
    let estimates = format!(
        "{},{},{:?},{},{}",
        a.gain,
        b.gain,
        choice.tie,
        number(choice.largest),
        number(choice.remaining)
    );
    let choices = [choice.raw, choice.both, choice.omit];
    let switches = choices.map(|c| u8::from(c).to_string()).join(",");
    let values = format!("{},{},{}", fit.baseline, fit.candidate, fit.delta());
    let regrets = choices.map(|c| fit.regret(c).to_string()).join(",");
    assert_eq!(
        fit.regret(choice.omit) - fit.regret(choice.raw),
        fit.forgone() - fit.avoided()
    );
    println!(
        "omit_fit,{panel},{task:?},{},{STEPS},{GAMMA},{},{search},{costs},{signs},{estimates},{switches},{values},{regrets},{},{}",
        fit.seed,
        fit.changed,
        fit.avoided(),
        fit.forgone(),
    );
}

fn measures(rows: &[Fit], switch: fn(&Readout) -> bool) -> String {
    let selected = |f: &Fit| switch(&f.choice);
    let count = rows.iter().filter(|f| selected(f)).count();
    let losses = rows
        .iter()
        .filter(|f| selected(f) && f.delta() < -1e-9)
        .count();
    let misses = rows
        .iter()
        .filter(|f| !selected(f) && f.delta() > 1e-9)
        .count();
    let regret = rows.iter().map(|f| f.regret(selected(f))).sum::<f64>() / rows.len() as f64;
    format!("{count},{losses},{misses},{regret}")
}

fn comparison(rows: &[Fit], reference: fn(&Readout) -> bool) -> String {
    let n = rows.len() as f64;
    let difference = |f: &Fit| f.regret(f.choice.omit) - f.regret(reference(&f.choice));
    let mean = rows.iter().map(&difference).sum::<f64>() / n;
    let ss = rows
        .iter()
        .map(|f| (difference(f) - mean).powi(2))
        .sum::<f64>();
    let se = (ss / (n * (n - 1.))).sqrt();
    format!("{mean},{se}")
}

pub(super) fn summary(panel: &str, task: Task, rows: &[Fit]) {
    let n = rows.len();
    let ties = [
        Tie::Skipped,
        Tie::Unreached,
        Tie::EqualReturns,
        Tie::Within,
        Tie::Across,
    ]
    .map(|tie| {
        rows.iter()
            .filter(|f| f.choice.tie == tie)
            .count()
            .to_string()
    })
    .join(",");
    let raw = measures(rows, |c| c.raw);
    let both = measures(rows, |c| c.both);
    let omit = measures(rows, |c| c.omit);
    let pooled = comparison(rows, |c| c.raw);
    let split = comparison(rows, |c| c.both);
    let avoided = rows.iter().map(Fit::avoided).sum::<f64>() / n as f64;
    let forgone = rows.iter().map(Fit::forgone).sum::<f64>() / n as f64;
    let worst = |amount: fn(&Fit) -> f64| {
        let (value, seed) = rows
            .iter()
            .map(|f| (amount(f), f.seed))
            .filter(|&(x, _)| x > 1e-9)
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .unwrap_or((0., 0));
        format!("{value},{seed}")
    };
    let loss = worst(|f| if f.choice.omit { -f.delta() } else { 0. });
    let miss = worst(|f| if f.choice.omit { 0. } else { f.delta() });
    let veto = worst(Fit::forgone);
    println!(
        "omit_summary,{panel},{task:?},{n},{ties},{raw},{both},{omit},{pooled},{split},{avoided},{forgone},{loss},{miss},{veto}"
    );
}
