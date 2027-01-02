//! Compare proposed moves with a common baseline continuation. See docs/performance/budget/guard.md.

use super::{
    Choice, GAMMA, Layers, Mdp, Pair, Result, SAMPLES, STEPS, TASKS, TOL, Tables, Task, Work,
    freeze, prepare, trace,
};

// Only the short table supplies continuation values. Both choices carry the same reset comparison for the offline audit.
fn guarded(
    held: &Mdp,
    [short, long]: Pair<'_>,
    baseline: &Layers,
    d: &Choice,
) -> Result<(Choice, usize)> {
    let sweeps = d.work.sweeps[0];
    let mut work = Work {
        sweeps: [sweeps, 0],
        values: baseline.len() * held.states(),
        flags: d.layers.len() * held.states(),
        ..Work::default()
    };
    let mut changed = Vec::new();
    let mut extra_terms = 0;
    for (s, (&a, &b)) in short.iter().zip(long).enumerate() {
        let (Some(a), Some(b)) = (a, b) else {
            assert_eq!(a, b);
            continue;
        };
        let terms = |action| {
            held.outcomes(s, action)
                .map(|edges| edges.len())
                .ok_or("missing action")
        };
        work.rows += sweeps;
        work.terms += sweeps * terms(a)?;
        if a != b {
            changed.push((s, b));
            extra_terms += sweeps * terms(b)?;
        }
    }
    work.comparisons = sweeps * changed.len();
    work.rows += work.comparisons;
    work.terms += extra_terms;
    let mut layers = Vec::with_capacity(d.layers.len());
    for (previous, current) in baseline.iter().zip(baseline.iter().skip(1)).take(sweeps) {
        let tail = previous.source.continuation();
        let reference = current.source.continuation();
        let mut flags = vec![0; held.states()];
        for &(s, b) in &changed {
            let q = held.action_value(s, b, GAMMA, tail)?;
            flags[s] = u8::from(q > reference[s]);
        }
        layers.push(flags);
    }
    assert_eq!(layers.len(), sweeps);
    if sweeps < d.layers.len() {
        let fixed = layers.last().ok_or("empty horizon")?.clone();
        layers.resize(d.layers.len(), fixed);
    }
    let choice = Choice {
        reset: d.reset,
        long: d.long,
        layers,
        work,
    };
    Ok((choice, extra_terms))
}

#[derive(Default)]
struct Fit {
    seed: u64,
    j8: f64,
    j128: f64,
    a: f64,
    d: f64,
    g: f64,
    switch: Work,
    guard: Work,
}

fn headers() {
    println!(concat!(
        "guard_fit,panel,task,seed,changed_states,initial_rows,rows8,rows128,draws_per_stream,",
        "held_demand_draws,held8,held128,held_d,held_g,commit_long,j8,j128,a,d,g,",
        "sweeps8,sweeps128,d_rows,d_terms,d_values,d_comparisons,d_flags,",
        "g_rows,g_terms,g_values,g_extra_rows,g_extra_terms,g_flags,d_only,g_only,d_lookups,g_lookups"
    ));
    println!(concat!(
        "guard_summary,panel,task,n,reference,mean_reference,mean_g,net,se,wins,losses,",
        "mean_gain,mean_loss,saved,added,forgone,exposed,worst,worst_seed,best,best_seed,",
        "d_rows,d_terms,g_rows,g_terms,sign_p,passes"
    ));
}

fn run(panel: &str, task: Task, seed: u64, trust: f64) -> Result<Fit> {
    let (trial, held) = task.trial_with_verifier(seed)?;
    let [short, long] = freeze(&trial, trust)?;
    let pair = [&short.policy, &long.policy];
    let changed = short.changes(&long);
    let mut row = Fit {
        seed,
        ..Fit::default()
    };
    let mut forecasts = String::from(",,,");
    let mut commit = false;
    let mut extra_terms = 0;
    let (mut d_only, mut g_only) = (0usize, 0usize);
    let (mut d_lookups, mut g_lookups) = (0., 0.);
    if changed == 0 {
        let values = trial.task.evaluate_policy(&short.policy, GAMMA, STEPS)?;
        let value = values[trial.task.start()];
        row.j8 = value;
        row.j128 = value;
        row.a = value;
        row.d = value;
        row.g = value;
    } else {
        let (d, predicted_d, tables) = prepare(&held, pair, STEPS)?;
        let (g, extra) = guarded(&held, pair, &tables.short, &d)?;
        extra_terms = extra;
        let predicted_g = g.score(&held, pair, None)?;
        let [x, y] = d.reset;
        assert!(predicted_g + TOL >= x);
        forecasts = format!("{x},{y},{predicted_d},{predicted_g}");
        commit = d.long;
        for (&left, &right) in d.layers.iter().flatten().zip(g.layers.iter().flatten()) {
            d_only += usize::from(left > right);
            g_only += usize::from(right > left);
        }

        // Every action is fixed. The true model enters only the return and deployment measurements.
        let truth = Tables::new(&trial.task, pair, STEPS)?;
        let [a, b] = truth.at(STEPS)?;
        row.j8 = a[trial.task.start()];
        row.j128 = b[trial.task.start()];
        row.a = if commit { row.j128 } else { row.j8 };
        let measure = |choice: &Choice| -> Result<_> {
            let value = choice.score(&trial.task, pair, None)?;
            let audit = trace(&trial.task, pair, choice, &truth)?;
            assert!((value - row.j8.max(row.j128) - audit.gain + audit.loss()).abs() < TOL);
            Ok((value, audit.lookups))
        };
        (row.d, d_lookups) = measure(&d)?;
        (row.g, g_lookups) = measure(&g)?;
        row.switch = d.work;
        row.guard = g.work;
    }
    if task == Task::Contracts {
        assert_eq!((row.g, row.d), (row.a, row.a));
        assert_eq!((d_only, g_only), (0, 0));
    }
    let draws = held.actions()
        * SAMPLES as usize
        * if task == Task::Contracts {
            1
        } else {
            short.work.initial_rows
        };
    let demand = draws * usize::from(changed != 0);
    let search = format!(
        "{},{},{}",
        short.work.initial_rows + long.work.initial_rows,
        short.work.recurrent_rows,
        long.work.recurrent_rows
    );
    let scores = format!(
        "{},{},{},{},{},{}",
        u8::from(commit),
        row.j8,
        row.j128,
        row.a,
        row.d,
        row.g
    );
    let d = &row.switch;
    let g = &row.guard;
    let [left, right] = d.sweeps;
    let costs = format!(
        "{left},{right},{},{},{},{},{},{},{},{},{},{extra_terms},{}",
        d.rows,
        d.terms,
        d.values,
        d.comparisons,
        d.flags,
        g.rows,
        g.terms,
        g.values,
        g.comparisons,
        g.flags
    );
    println!(
        "guard_fit,{panel},{task:?},{seed},{changed},{search},{draws},{demand},{forecasts},{scores},{costs},{d_only},{g_only},{d_lookups},{g_lookups}"
    );
    Ok(row)
}

// Upper tail for wins, calculated as the lower tail for losses. The largest panel has 256 fits.
fn sign_p(wins: usize, losses: usize) -> f64 {
    let n = wins + losses;
    let mut term = 2_f64.powi(-i32::try_from(n).expect("bounded panel"));
    let mut p = term;
    for k in 1..=losses {
        term *= (n - k + 1) as f64 / k as f64;
        p += term;
    }
    p.min(1.)
}

fn compare(panel: &str, task: Task, rows: &[Fit], name: &str, read: fn(&Fit) -> f64) -> bool {
    let size = rows.len();
    let n = size as f64;
    let mean_g = rows.iter().map(|r| r.g).sum::<f64>() / n;
    let mean_ref = rows.iter().map(read).sum::<f64>() / n;
    let delta = |r: &Fit| r.g - read(r);
    let net = rows.iter().map(delta).sum::<f64>() / n;
    let ss = rows.iter().map(|r| (delta(r) - net).powi(2)).sum::<f64>();
    let se = (ss / (n * (n - 1.))).sqrt();
    let (mut wins, mut losses) = (0, 0);
    let (mut worst, mut best) = ((f64::INFINITY, 0), (f64::NEG_INFINITY, 0));
    let (mut saved, mut added, mut forgone, mut exposed) = (0., 0., 0., 0.);
    let (mut dr, mut dt, mut gr, mut gt) = (0usize, 0usize, 0usize, 0usize);
    for r in rows {
        let gap = delta(r);
        wins += usize::from(gap > TOL);
        losses += usize::from(gap < -TOL);
        if gap < worst.0 {
            worst = (gap, r.seed);
        }
        if gap > best.0 {
            best = (gap, r.seed);
        }
        let x = read(r);
        saved += (r.g.min(r.j8) - x).max(0.) / n;
        added += (r.g - x.max(r.j8)).max(0.) / n;
        forgone += (x - r.g.max(r.j8)).max(0.) / n;
        exposed += (x.min(r.j8) - r.g).max(0.) / n;
        dr += r.switch.rows;
        dt += r.switch.terms;
        gr += r.guard.rows;
        gt += r.guard.terms;
    }
    let gain = saved + added;
    let loss = forgone + exposed;
    assert!((net - gain + loss).abs() < TOL);
    let primary = name == "D" && task != Task::Contracts;
    let p = sign_p(wins, losses);
    let passes = p <= 0.05 / 4. && net > 2. * se && exposed <= saved && gr <= dr && gt <= dt;
    let test = if primary {
        format!("{p},{}", u8::from(passes))
    } else {
        ",".to_owned()
    };
    let extremes = format!("{},{},{},{}", worst.0, worst.1, best.0, best.1);
    println!(
        "guard_summary,{panel},{task:?},{size},{name},{mean_ref},{mean_g},{net},{se},{wins},{losses},{gain},{loss},{saved},{added},{forgone},{exposed},{extremes},{dr},{dt},{gr},{gt},{test}"
    );
    !primary || passes
}

#[test]
#[ignore = "preregistered comparison on two fresh panels per task"]
fn guard_budget_fresh() -> Result<()> {
    headers();
    let mut advance = true;
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for (panel, start) in [("8960", 8_960_000), ("8961", 8_961_000)] {
            let mut rows = Vec::with_capacity(256);
            for seed in start..start + 256 {
                rows.push(
                    run(panel, task, seed, trust)
                        .map_err(|e| format!("panel {panel}, task {task:?}, seed {seed}: {e}"))?,
                );
            }
            advance &= compare(panel, task, &rows, "D", |r| r.d);
            compare(panel, task, &rows, "A", |r| r.a);
            compare(panel, task, &rows, "8", |r| r.j8);
            compare(panel, task, &rows, "128", |r| r.j128);
        }
    }
    println!("guard_verdict,advance");
    println!("guard_verdict,{}", u8::from(advance));
    Ok(())
}

#[test]
fn the_common_tail_can_reject_or_recover_a_profitable_move() -> Result<()> {
    use arbolearn::rl::mdp::Branch;
    let end = |pay| Branch::new(1., 2, pay);
    let fork = |left, right| {
        Mdp::new(
            0,
            vec![
                vec![vec![end(5.)], vec![Branch::new(1., 1, 0.)]],
                vec![vec![end(left)], vec![end(right)]],
                vec![vec![], vec![]],
            ],
        )
    };
    let short = vec![Some(0), Some(0), None];
    let long = vec![Some(1), Some(1), None];
    let pair = [&short, &long];
    for (left, right, expected) in [(4., 9., (8.1, 5.)), (9., 4., (5., 8.1))] {
        let held = fork(left, right)?;
        let (d, predicted, tables) = prepare(&held, pair, 2)?;
        let (g, extra) = guarded(&held, pair, &tables.short, &d)?;
        assert_eq!((predicted, g.score(&held, pair, None)?), expected);
        assert_eq!((g.work.rows, g.work.terms, extra), (8, 8, 4));
        if left == 4. {
            let actual = fork(left, 0.)?;
            assert_eq!(d.score(&actual, pair, None)?, 0.);
            assert_eq!(g.score(&actual, pair, None)?, 5.);
        }
    }
    Ok(())
}

#[test]
fn a_tie_at_the_fixed_point_keeps_the_short_action() -> Result<()> {
    use arbolearn::rl::mdp::Branch;
    let held = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 1.)], vec![Branch::new(1., 1, 1.)]],
            vec![vec![], vec![]],
        ],
    )?;
    let short = vec![Some(1), None];
    let long = vec![Some(0), None];
    let pair = [&short, &long];
    let (d, _, tables) = prepare(&held, pair, 8)?;
    let (g, extra) = guarded(&held, pair, &tables.short, &d)?;
    assert_eq!(g.layers, vec![vec![0, 0]; 8]);
    assert_eq!((g.work.rows, g.work.terms, extra), (4, 4, 2));
    assert_eq!(g.work.flags, 16);
    Ok(())
}

#[test]
fn sign_test_excludes_ties_and_resolves_the_corrected_cutoff() {
    assert_eq!(sign_p(0, 0), 1.);
    assert_eq!(sign_p(2, 1), 0.5);
    assert!(sign_p(6, 0) > 0.05 / 4.);
    assert!(sign_p(7, 0) < 0.05 / 4.);
}
