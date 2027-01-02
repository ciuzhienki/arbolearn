//! All returns start from reset and end after the same number of real transitions.
//! Verifier prices exclude every diagnostic, including independent endpoint checks.

use super::{Fit, GAMMA, STEPS, TOL, Task};

pub(super) fn headers() {
    println!(concat!(
        "switch_fit,panel,task,seed,horizon,gamma,changed_states,initial_rows,rows8,rows128,",
        "fitted_draws,critic_draws,held_fit_draws,held_demand_draws,sweeps8,sweeps128,",
        "live_rows,outcome_terms,table_values,d_comparisons,d_flags,expected_lookups,",
        "expected_different,held8,held128,held_d,commit_long,j8,j128,a,d,s,u,",
        "long_minus_short,d_minus_a,u_minus_e,e_minus_a,u_minus_d,u_minus_s,s_minus_d,",
        "positive,initial_loss,revisit_loss,later_loss,worst_loss,worst_state,worst_remaining"
    ));
    println!(concat!(
        "switch_summary,panel,task,n,consulted,commit_long,mean_j8,mean_j128,mean_a,mean_d,mean_s,mean_u,",
        "long_minus_short,se_long_minus_short,d_minus_a,se_d_minus_a,",
        "u_minus_e,e_minus_a,u_minus_d,u_minus_s,s_minus_d,",
        "positive,initial_loss,revisit_loss,later_loss,",
        "wins,losses,mean_gain,mean_loss,beats_both,trails_both,",
        "win_seeds,loss_seeds,beats_both_seeds,trails_both_seeds"
    ));
}

pub(super) fn record(panel: &str, task: Task, row: &Fit) {
    let [short, long] = row.recurrent;
    let search = format!("{},{},{short},{long}", row.changed, 2 * row.roots);
    let price = row.draws;
    let demand = price * usize::from(row.forecast.is_some());
    let w = &row.work;
    let [left, right] = w.sweeps;
    let costs = format!(
        "{price},{price},{price},{demand},{left},{right},{},{},{},{},{}",
        w.rows, w.terms, w.values, w.comparisons, w.flags
    );
    let trace = &row.trace;
    let deploy = format!("{},{}", trace.lookups, trace.different);
    let held = row
        .forecast
        .map_or_else(|| ",,".to_owned(), |[x, y, d]| format!("{x},{y},{d}"));
    let [x, y] = row.endpoints;
    let returns = format!(
        "{},{x},{y},{},{},{},{}",
        u8::from(row.long),
        row.a,
        row.d,
        row.s,
        row.u
    );
    let effects = format!(
        "{},{},{},{},{},{},{}",
        y - x,
        row.d - row.a,
        row.u - row.best(),
        row.best() - row.a,
        row.u - row.d,
        row.u - row.s,
        row.s - row.d,
    );
    let occupancy = format!(
        "{},{},{},{}",
        trace.gain, trace.initial, trace.revisit, trace.later
    );
    let worst = trace.worst.map_or_else(
        || "0,,".to_owned(),
        |(loss, state, h)| format!("{loss},{state},{h}"),
    );
    println!(
        "switch_fit,{panel},{task:?},{},{STEPS},{GAMMA},{search},{costs},{deploy},{held},{returns},{effects},{occupancy},{worst}",
        row.seed
    );
}

fn comparison(rows: &[Fit], value: fn(&Fit) -> f64) -> String {
    let n = rows.len() as f64;
    let mean = rows.iter().map(value).sum::<f64>() / n;
    let ss = rows
        .iter()
        .map(|row| (value(row) - mean).powi(2))
        .sum::<f64>();
    let se = (ss / (n * (n - 1.))).sqrt();
    format!("{mean},{se}")
}

pub(super) fn summary(panel: &str, task: Task, rows: &[Fit]) {
    let n = rows.len();
    let mean = |read: fn(&Fit) -> f64| rows.iter().map(read).sum::<f64>() / n as f64;
    let seeds = |test: fn(&Fit) -> bool| {
        rows.iter()
            .filter(|r| test(r))
            .map(|r| r.seed.to_string())
            .collect::<Vec<_>>()
    };
    let consulted = rows.iter().filter(|r| r.forecast.is_some()).count();
    let committed = rows.iter().filter(|r| r.long).count();
    let returns = format!(
        "{},{},{},{},{},{}",
        mean(|r| {
            let [x, _] = r.endpoints;
            x
        }),
        mean(|r| {
            let [_, y] = r.endpoints;
            y
        }),
        mean(|r| r.a),
        mean(|r| r.d),
        mean(|r| r.s),
        mean(|r| r.u),
    );
    let budget = comparison(rows, |r| {
        let [x, y] = r.endpoints;
        y - x
    });
    let primary = comparison(rows, |r| r.d - r.a);
    let effects = format!(
        "{},{},{},{},{}",
        mean(|r| r.u - r.best()),
        mean(|r| r.best() - r.a),
        mean(|r| r.u - r.d),
        mean(|r| r.u - r.s),
        mean(|r| r.s - r.d),
    );
    let occupancy = format!(
        "{},{},{},{}",
        mean(|r| r.trace.gain),
        mean(|r| r.trace.initial),
        mean(|r| r.trace.revisit),
        mean(|r| r.trace.later),
    );
    let wins = seeds(|r| r.d - r.a > TOL);
    let losses = seeds(|r| r.a - r.d > TOL);
    let better = seeds(|r| r.d - r.best() > TOL);
    let worse = seeds(|r| {
        let [x, y] = r.endpoints;
        x.min(y) - r.d > TOL
    });
    let counts = format!(
        "{},{},{},{},{},{}",
        wins.len(),
        losses.len(),
        mean(|r| (r.d - r.a).max(0.)),
        mean(|r| (r.a - r.d).max(0.)),
        better.len(),
        worse.len(),
    );
    println!(
        "switch_summary,{panel},{task:?},{n},{consulted},{committed},{returns},{budget},{primary},{effects},{occupancy},{counts},{},{},{},{}",
        wins.join(" "),
        losses.join(" "),
        better.join(" "),
        worse.join(" ")
    );
}
