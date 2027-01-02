//! Complete comparisons are outside the clocks for delivering root vectors.
use super::{Direct, Model, Output, Result, Root, Rule, Scan, Snapshot, denominator, evidence};

#[derive(Default)]
struct Changes {
    all: usize,
    roots: usize,
    tied: usize,
    lost: usize,
    sum: f64,
    peak: f64,
    worst: usize,
}

impl Changes {
    fn record(&mut self, i: usize, root: bool, changed: bool, gap: f64) {
        if changed {
            self.all += 1;
        }
        if !root {
            return;
        }
        self.roots += usize::from(changed);
        if changed && gap == 0. {
            self.tied += 1;
        }
        if gap > 0. {
            self.lost += 1;
        }
        if gap > self.peak {
            self.peak = gap;
            self.worst = i;
        }
        self.sum += gap;
    }

    fn fields(&self) -> String {
        format!(
            "{}\t{}\t{}\t{}\t{}\t{}",
            self.all, self.roots, self.tied, self.lost, self.sum, self.peak
        )
    }
}

#[derive(Default)]
struct Summary {
    value: f64,
    policy: f64,
    mass: f64,
    best: Changes,
    mode: Changes,
    optimal: Changes,
}

fn numeric(
    report: &Output,
    reference: &Output,
    model: &Model,
    rule: Rule,
    approximate: bool,
) -> Result<Summary> {
    let mut stats = Summary::default();
    for (j, (test, truth)) in [
        (&report.values, &reference.values),
        (&report.q, &reference.q),
        (&report.policy, &reference.policy),
    ]
    .into_iter()
    .enumerate()
    {
        if test.len() != truth.len() {
            return Err("bad vector length".into());
        }
        for (&x, &y) in test.iter().zip(truth) {
            if !x.is_finite() || !y.is_finite() {
                return Err("nonfinite result".into());
            }
            let error = (x - y).abs() / y.abs().max(1.);
            if !approximate && (error > 2e-12 || rule == Rule::Max && x != y) {
                return Err(format!("numeric mismatch for {} field {j}", rule.name()).into());
            }
            if j == 2 {
                if !(0.0..=1.0).contains(&x) {
                    return Err("probability range".into());
                }
                stats.policy = stats.policy.max(error);
            } else {
                stats.value = stats.value.max(error);
            }
        }
    }
    let leaf = model.stores.len();
    if report.best.len() != leaf + 1
        || report.mode.len() != leaf + 1
        || report.best[leaf] != -1
        || report.mode[leaf] != -1
        || report.values[leaf] != 0.
    {
        return Err("bad terminal".into());
    }
    Ok(stats)
}

fn first(xs: &[f64]) -> usize {
    (1..xs.len()).fold(0, |j, i| if xs[i] > xs[j] { i } else { j })
}

#[allow(clippy::too_many_arguments)]
fn compare(
    model: &Model,
    oracle: &Direct,
    rule: Rule,
    report: &Output,
    reference: &Output,
    roots: &[Root],
    approximate: bool,
) -> Result<()> {
    let mut stats = numeric(report, reference, model, rule, approximate)?;
    let mut first_slot = 0;
    let mut samples = Vec::with_capacity(roots.len());
    for (depth, bounds) in model.levels.windows(2).enumerate() {
        let denominator = denominator(model, model.spec.horizon - depth) as f64;
        for i in bounds[0]..bounds[1] {
            let end = first_slot + model.width(i);
            let q = &report.q[first_slot..end];
            let pi = &report.policy[first_slot..end];
            let true_q = &reference.q[first_slot..end];
            let true_pi = &reference.policy[first_slot..end];
            let b = first(q);
            let m = first(pi);
            if report.best[i] != b as isize || report.mode[i] != m as isize {
                return Err("slot inconsistent with fields".into());
            }
            let db = true_q[reference.best[i] as usize] - true_q[b];
            let dm = if rule == Rule::Max {
                db
            } else {
                true_pi[reference.mode[i] as usize] - true_pi[m]
            };
            if db < 0.
                || dm < 0.
                || (!approximate
                    && (db > 4e-12 * true_q[reference.best[i] as usize].abs().max(1.)
                        || dm > 4e-12))
            {
                return Err("excess readout gap".into());
            }
            let bad_mass = (pi.iter().sum::<f64>() - 1.).abs();
            if bad_mass > if approximate { 2e-5 } else { 2e-12 } {
                return Err("policy mass".into());
            }
            stats.mass = stats.mass.max(bad_mass);
            if rule == Rule::Max {
                if pi.iter().enumerate().any(|(k, &p)| p != f64::from(k == b)) {
                    return Err("invalid one-hot policy".into());
                }
                if reference.values[i] * denominator != oracle.values[i] as f64
                    || reference.best[i] != oracle.slots[i] as isize
                    || reference.mode[i] != reference.best[i]
                {
                    return Err("integer optimality mismatch".into());
                }
                for (k, &x) in true_q.iter().enumerate() {
                    if x * denominator != oracle.action_q(model, depth, i, k) as f64 {
                        return Err("integer score mismatch".into());
                    }
                }
            }
            stats
                .best
                .record(i, depth == 0, report.best[i] != reference.best[i], db);
            stats
                .mode
                .record(i, depth == 0, report.mode[i] != reference.mode[i], dm);
            if depth == 0 {
                if roots[i]
                    != (Root {
                        value: report.values[i].to_bits(),
                        best: b as u32,
                        mode: m as u32,
                    })
                {
                    return Err("root and full reports disagree".into());
                }
                let gap = (oracle.values[i] - oracle.action_q(model, 0, i, m)) as f64 / denominator;
                stats.optimal.record(i, true, m != oracle.slots[i], gap);
                samples.push((db, dm, gap));
            }
            first_slot = end;
        }
    }
    println!(
        "stat\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        rule.name(),
        stats.value,
        stats.policy,
        stats.mass,
        stats.best.fields(),
        stats.mode.fields(),
        stats.optimal.fields()
    );
    for (i, (db, dm, gap)) in samples.into_iter().enumerate() {
        if i < 8 || [stats.best.worst, stats.mode.worst, stats.optimal.worst].contains(&i) {
            println!(
                "sample\t{}\t{i}\t{}\t{}\t{}\t{}\t{}\t{db}\t{dm}\t{gap}",
                rule.name(),
                report.values[i],
                model.target(i, report.best[i] as usize),
                model.target(i, report.mode[i] as usize),
                model.target(i, reference.best[i] as usize),
                model.target(i, reference.mode[i] as usize)
            );
        }
    }
    Ok(())
}

pub(super) fn inspect(
    model: &Model,
    rules: &[Rule],
    roots: &[Root],
    snap: &Snapshot,
    approximate: bool,
    source: Option<crate::model::Rows>,
    work: Option<(usize, usize)>,
) -> Result<()> {
    let mut oracle = Direct::new(model);
    oracle.solve(model, Scan::Full);
    let raw = source.unwrap_or_else(|| model.rows());
    evidence::emit(&raw, rules, roots, snap)?;
    let (a, e) = work.unwrap_or((oracle.actions * rules.len(), oracle.branches * rules.len()));
    if oracle.actions != raw.actions.len() || oracle.branches != raw.outcomes.len() {
        return Err("inconsistent model work".into());
    }
    let mut begin = 0;
    let mut layers = Vec::new();
    for bounds in raw.levels.windows(2) {
        let end = raw.states[bounds[1] - 1].3;
        layers.push(format!("{},{}", bounds[1] - bounds[0], end - begin));
        begin = end;
    }
    println!(
        "shape\t{}\t{}\t{}\t{a}\t{e}\t{}",
        raw.states.len(),
        raw.actions.len(),
        raw.outcomes.len(),
        layers.join("/")
    );
    match snap {
        Snapshot::Direct(v, u) => {
            if v != &oracle.values || u != &oracle.slots {
                return Err("wrong direct report".into());
            }
            let scale = denominator(model, model.spec.horizon) as f64;
            for (i, x) in roots.iter().enumerate() {
                if f64::from_bits(x.value) * scale != v[i] as f64
                    || x.best != x.mode
                    || x.best as usize != u[i]
                {
                    return Err("wrong direct root".into());
                }
                if i < 8 {
                    let y = model.target(i, u[i]);
                    println!(
                        "sample\tmax\t{i}\t{}\t{y}\t{y}\t{y}\t{y}\t0\t0\t0",
                        f64::from_bits(x.value)
                    );
                }
            }
        }
        Snapshot::Reports(reports) => {
            if reports.len() != rules.len() {
                return Err("missing report".into());
            }
            let graph = raw.pack()?;
            for ((&rule, row), part) in rules
                .iter()
                .zip(reports)
                .zip(roots.chunks_exact(model.spec.roots))
            {
                compare(
                    model,
                    &oracle,
                    rule,
                    row,
                    &graph.solve(rule)?,
                    part,
                    approximate,
                )?;
            }
        }
    }
    Ok(())
}
