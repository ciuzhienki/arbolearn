//! CSV rows for every fit and each fixed controller. Keep the losses and
//! opportunity costs, including runs that produced identical policies.

use super::{Fit, Task, verify::RULES};

pub(super) fn headers() {
    // Start on a fresh line after the harness' test name.
    println!(
        concat!(
            "\npolicy_fit,panel,task,seed,root,a8,a128,decision_states,rows8,rows128,changed_states,",
            "optimal_gap,first_gap,whole_gap,j8,j128,local_reset,other_reset,",
            "weakest_state,weakest_contribution,state_losses,",
            "fit1,fit1_steps,fit2,fit2_steps,real1,real1_steps,real2,real2_steps,{}"
        ),
        RULES.join(",")
    );
    println!(concat!(
        "policy_summary,panel,task,rule,n,switches,wins,losses,missed_wins,avoided_losses,",
        "gain,se,vs_full,se_vs_full,vs_real_mean,se_vs_real_mean,",
        "remaining_loss,missed_gain,worst_loss,loss_seed,worst_missed,missed_seed,",
        "model_steps,real_steps"
    ));
}

pub(super) fn record(name: &str, task: Task, fit: &Fit) {
    let effects = &fit.effects;
    let observed = fit
        .screens
        .blocks
        .iter()
        .flatten()
        .map(|b| format!("{:.12},{}", b.gain, b.steps))
        .collect::<Vec<_>>()
        .join(",");
    let switches = fit
        .screens
        .choices
        .map(|d| u8::from(d.accept).to_string())
        .join(",");
    println!(
        "policy_fit,{name},{task:?},{},{},{},{},{},{},{},{},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{:.12},{},{:.12},{:.12},{observed},{switches}",
        fit.seed,
        fit.root,
        fit.actions[0],
        fit.actions[1],
        fit.roots,
        fit.recurrent[0],
        fit.recurrent[1],
        fit.changed,
        fit.optimal_gap,
        effects.first,
        effects.whole,
        effects.baseline,
        effects.candidate,
        effects.local,
        effects.others,
        effects.weakest.0,
        effects.weakest.1,
        effects.state_losses,
    );
}

fn moments(rows: &[Fit], value: impl Fn(&Fit) -> f64) -> (f64, f64) {
    let n = rows.len() as f64;
    let mean = rows.iter().map(&value).sum::<f64>() / n;
    let ss = rows
        .iter()
        .map(|row| (value(row) - mean).powi(2))
        .sum::<f64>();
    (mean, (ss / (n * (n - 1.))).sqrt())
}

fn gap(fit: &Fit) -> f64 {
    fit.effects.candidate - fit.effects.baseline
}

pub(super) fn summary(name: &str, task: Task, rows: &[Fit]) {
    let n = rows.len();
    let pooled = RULES.iter().position(|&rule| rule == "real-mean").unwrap();
    for (i, rule) in RULES.iter().enumerate() {
        let choice = |r: &Fit| r.screens.choices[i];
        let retained = |r: &Fit| if choice(r).accept { gap(r) } else { 0. };
        let skipped = |r: &Fit| gap(r) - retained(r);
        let (gain, se) = moments(rows, retained);
        let (full, full_se) = moments(rows, |r| -skipped(r));
        let (paired, paired_se) = moments(rows, |r| {
            retained(r)
                - if r.screens.choices[pooled].accept {
                    gap(r)
                } else {
                    0.
                }
        });
        // Both opportunity costs are unconditional means per fit. The
        // original root-regret tolerance affects only counts and seed labels.
        let loss = moments(rows, |r| (-retained(r)).max(0.)).0;
        let missed = moments(rows, |r| skipped(r).max(0.)).0;
        let switches = rows.iter().filter(|r| choice(r).accept).count();
        let wins = rows.iter().filter(|r| retained(r) > 1e-9).count();
        let losses = rows.iter().filter(|r| retained(r) < -1e-9).count();
        let missed_wins = rows.iter().filter(|r| skipped(r) > 1e-9).count();
        let avoided = rows.iter().filter(|r| skipped(r) < -1e-9).count();
        let worst = |f: &dyn Fn(&Fit) -> f64| {
            rows.iter()
                .map(|r| (f(r), r.seed))
                .filter(|&(x, _)| x > 1e-9)
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .unwrap_or((0., 0))
        };
        let (harm, harm_seed) = worst(&|r| -retained(r));
        let (forgone, forgone_seed) = worst(&skipped);
        let model = moments(rows, |r| choice(r).model_steps as f64).0;
        let real = moments(rows, |r| choice(r).real_steps as f64).0;
        println!(
            "policy_summary,{name},{task:?},{rule},{n},{switches},{wins},{losses},{missed_wins},{avoided},{gain:.12},{se:.12},{full:.12},{full_se:.12},{paired:.12},{paired_se:.12},{loss:.12},{missed:.12},{harm:.12},{harm_seed},{forgone:.12},{forgone_seed},{model:.3},{real:.3}"
        );
    }
}
