//! Join split_fit to held_fit by panel, task, and seed. The extra work serves both decisions once.
//! Every comparison in split_summary concerns the same fits. Its cost columns repeat across references.

use super::{Decision, Row, Task};

#[derive(Clone, Copy)]
struct Reference {
    name: &'static str,
    switch: fn(&Row, &Decision) -> bool,
}

const fn reference(name: &'static str, switch: fn(&Row, &Decision) -> bool) -> Reference {
    Reference { name, switch }
}

const REFERENCES: [Reference; 7] = [
    reference("raw", |r, _| r.fit.choice.raw),
    reference("both", |r, _| r.fit.choice.both),
    reference("omit", |r, _| r.fit.choice.omit),
    reference("held", |r, _| r.switched),
    reference("fit", |r, _| r.fit_switch()),
    reference("sample", |r, _| r.sampled_switch()),
    reference("mean", |_, d| d.mean),
];

pub(super) fn headers() {
    let mut fit = String::from(concat!(
        "split_fit,panel,task,seed,path,signs,first_delta,second_delta,first_error,second_error,",
        "shuffled_observations,extra_calls,extra_rows_cap,extra_live_cap,extra_terms_cap,",
        "split_unchanged_calls,mean_unchanged_calls,delta,split_switch,split_regret"
    ));
    for reference in REFERENCES {
        let name = reference.name;
        fit.push_str(&format!(
            ",{name}_switch,{name}_regret,d_vs_{name},effect_vs_{name}"
        ));
    }
    println!("{fit}");
    println!(concat!(
        "split_summary,panel,task,reference,n,probes,extra_calls,split_unchanged_calls,mean_unchanged_calls,",
        "split_switches,split_losses,split_missed,split_regret,",
        "ref_switches,ref_losses,ref_missed,ref_regret,d_regret,se_d_regret,",
        "added_losses,mean_added_loss,avoided_losses,mean_avoided_loss,",
        "recoveries,mean_recovery,forgone_gains,mean_forgone_gain,",
        "split_loss_seeds,split_missed_seeds,ref_loss_seeds,ref_missed_seeds,",
        "added_loss_seeds,avoided_loss_seeds,recovery_seeds,forgone_seeds"
    ));
}

fn path(row: &Row, decision: &Decision) -> &'static str {
    if row.fit.changed == 0 {
        "Skipped"
    } else if row.diagnostic.is_none() {
        "Real"
    } else if !row.switched {
        "HeldRejected"
    } else if decision.split {
        "Accepted"
    } else if decision.mean {
        "MeanOnly"
    } else {
        "BothRejected"
    }
}

fn sign(value: f64) -> char {
    if value > 0. {
        'P'
    } else if value < 0. {
        'N'
    } else {
        'Z'
    }
}

fn extra(row: &Row, decision: &Decision) -> String {
    let Some([a, b]) = decision.extra else {
        return ",,,,,0,0,0,0,0,0,0".to_owned();
    };
    let delta = row.fit.delta();
    format!(
        "{}{},{},{},{},{},{},4,{},{},{},{},{}",
        sign(a.delta),
        sign(b.delta),
        a.delta,
        b.delta,
        a.delta - delta,
        b.delta - delta,
        row.training,
        a.rows_cap + b.rows_cap,
        a.live_cap + b.live_cap,
        a.outcomes_cap + b.outcomes_cap,
        4 * usize::from(decision.split),
        4 * usize::from(decision.mean),
    )
}

// Only the event labels use the historical tolerance. Every magnitude uses the original delta.
const TOL: f64 = 1e-9;

fn effect(delta: f64, selected: bool, baseline: bool) -> &'static str {
    if selected == baseline {
        "Same"
    } else if delta.abs() <= TOL {
        "Tie"
    } else {
        match (selected, delta > 0.) {
            (true, false) => "AddedLoss",
            (false, false) => "AvoidedLoss",
            (true, true) => "Recovery",
            (false, true) => "Forgone",
        }
    }
}

pub(super) fn record(panel: &str, task: Task, row: &Row, decision: &Decision) {
    let fit = &row.fit;
    let split = fit.regret(decision.split);
    let mut line = format!(
        "split_fit,{panel},{task:?},{},{},{},{},{},{split}",
        fit.seed,
        path(row, decision),
        extra(row, decision),
        fit.delta(),
        u8::from(decision.split),
    );
    for reference in REFERENCES {
        let selected = (reference.switch)(row, decision);
        let regret = fit.regret(selected);
        line.push_str(&format!(
            ",{},{regret},{},{}",
            u8::from(selected),
            split - regret,
            effect(fit.delta(), decision.split, selected),
        ));
    }
    println!("{line}");
}

#[derive(Default)]
struct Event {
    total: f64,
    seeds: Vec<String>,
}

impl Event {
    fn observe(&mut self, seed: u64, amount: f64) {
        self.total += amount;
        if amount > TOL {
            self.seeds.push(seed.to_string());
        }
    }
}

#[derive(Default)]
struct Outcomes {
    switches: usize,
    losses: Event,
    misses: Event,
}

impl Outcomes {
    fn observe(&mut self, row: &Row, selected: bool) -> f64 {
        let regret = row.fit.regret(selected);
        self.switches += usize::from(selected);
        if selected {
            self.losses.observe(row.fit.seed, regret);
        } else {
            self.misses.observe(row.fit.seed, regret);
        }
        regret
    }

    fn fields(&self, n: f64) -> String {
        format!(
            "{},{},{},{}",
            self.switches,
            self.losses.seeds.len(),
            self.misses.seeds.len(),
            (self.losses.total + self.misses.total) / n,
        )
    }
}

pub(super) fn summary(panel: &str, task: Task, rows: &[Row], decisions: &[Decision]) {
    assert_eq!(rows.len(), decisions.len());
    let n = rows.len() as f64;
    let probes = decisions.iter().filter(|d| d.extra.is_some()).count();
    let same_split = decisions
        .iter()
        .filter(|d| d.extra.is_some() && d.split)
        .count();
    let same_mean = decisions
        .iter()
        .filter(|d| d.extra.is_some() && d.mean)
        .count();
    for reference in REFERENCES {
        let mut split = Outcomes::default();
        let mut other = Outcomes::default();
        let mut added = Event::default();
        let mut avoided = Event::default();
        let mut recovered = Event::default();
        let mut forgone = Event::default();
        let mut paired = Vec::with_capacity(rows.len());
        for (row, decision) in rows.iter().zip(decisions) {
            let baseline = (reference.switch)(row, decision);
            let here = split.observe(row, decision.split);
            let there = other.observe(row, baseline);
            paired.push(here - there);
            if decision.split && !baseline {
                added.observe(row.fit.seed, here);
                recovered.observe(row.fit.seed, there);
            } else if !decision.split && baseline {
                avoided.observe(row.fit.seed, there);
                forgone.observe(row.fit.seed, here);
            }
        }
        let mean = paired.iter().sum::<f64>() / n;
        let ss = paired.iter().map(|d| (d - mean).powi(2)).sum::<f64>();
        let se = (ss / (n * (n - 1.))).sqrt();
        let mut line = format!(
            "split_summary,{panel},{task:?},{},{},{probes},{},{},{},{},{},{mean},{se}",
            reference.name,
            rows.len(),
            4 * probes,
            4 * same_split,
            4 * same_mean,
            split.fields(n),
            other.fields(n),
        );
        for event in [&added, &avoided, &recovered, &forgone] {
            line.push_str(&format!(",{},{}", event.seeds.len(), event.total / n));
        }
        for event in [
            &split.losses,
            &split.misses,
            &other.losses,
            &other.misses,
            &added,
            &avoided,
            &recovered,
            &forgone,
        ] {
            line.push(',');
            line.push_str(&event.seeds.join(" "));
        }
        println!("{line}");
    }
}
