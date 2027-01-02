//! Independent screening against the action from the same completed tree.

use super::{ErrorFlags, Outcomes, interval};
use crate::{CAP, Intervention, Plan, READS, RISK, Result, TASKS, Task, Trial, plan::Decision};
use std::fmt::Write;
use std::ops::Range;

const RULES: [&str; 4] = ["base", "veto", "wait", "renew"];

// Each group starts with a fixed number of shadow runs followed by two test panels. Freeze a new rule before examining its group's first seed.
const GROUPS: [[Range<u64>; 3]; 5] = [
    [630000..631024, 640000..640512, 650000..650512],
    [660000..661024, 670000..670512, 680000..680512],
    [690000..691024, 700000..700512, 710000..710512],
    [720000..721024, 730000..730512, 740000..740512],
    // Final larger comparison with all four rules fixed.
    [750000..752048, 760000..762048, 770000..772048],
];

// The offline gate sees only two actions per early stop. It uses neither the verifier labels nor ground truth.
fn eligible(disagreements: u64, early: u64) -> Result<bool> {
    Ok(interval(disagreements, early)?.1 <= RISK)
}

struct Shadow {
    proposal: Decision,
    rows: [Option<usize>; RULES.len()],
    full: usize,
    calls: usize,
}

impl Shadow {
    fn run(t: &Trial, plan: &Plan) -> Result<Self> {
        let mut run = t.start(plan.trust, CAP, Intervention::default())?;
        let price = plan.paired_price.max(0.);
        let mut proposal = Plan::review(&mut run, plan.proxy, price)?;
        let stop = &proposal.stop;
        let base = (stop.visits < CAP).then_some(stop.evaluations);
        let veto = base.filter(|_| proposal.reading.agreed);

        // Never replace the candidate. A failed check always falls back to the ordinary final action. All four arms share one search.
        let mut wait = None;
        let mut renew = None;
        if let Some(next) = READS.into_iter().find(|&n| n > stop.visits && n < CAP)
            && veto.is_some()
        {
            run.advance(next)?;
            let played = run.action()?;
            if proposal.reading.action == played {
                wait = Some(run.evaluations());
            }
            let check = proposal.review.read(played, &run.values()?)?;
            if check
                .confirmation
                .is_some_and(|gain| Plan::affordable(next, gain, price))
            {
                renew = Some(run.evaluations());
            }
        }
        if base.is_some() {
            run.advance(CAP)?;
        }
        Ok(Self {
            proposal,
            rows: [base, veto, wait, renew],
            full: run.action()?,
            calls: run.evaluations(),
        })
    }

    // Keep the first rejected check and every early error, including the ones shared by all policies and the ones revealed only by truth.
    fn failure(&self, flags: ErrorFlags) -> String {
        let [base, veto, wait, renew] = self.rows;
        let d = &self.proposal;
        if base.is_none() || (d.reading.action == self.full && !flags.label && !flags.truth) {
            return String::new();
        }
        let rejected = if veto.is_none() {
            "V"
        } else if wait.is_none() {
            "W"
        } else if renew.is_none() {
            "R"
        } else {
            ""
        };
        format!(
            "@{} {}>{} {}{}{}{}{rejected}",
            d.stop.visits,
            d.reading.action,
            self.full,
            if d.reading.action != self.full {
                "D"
            } else {
                ""
            },
            if flags.label { "L" } else { "" },
            if flags.truth { "T" } else { "" },
            if flags.hurt { "H" } else { "" },
        )
    }
}

fn measure(
    task: Task,
    plan: &Plan,
    seeds: Range<u64>,
    cases: &mut String,
) -> Result<[Outcomes; RULES.len()]> {
    let mut records = [(); RULES.len()].map(|()| Outcomes::default());
    for seed in seeds {
        let t = task.trial(seed)?;
        let s = Shadow::run(&t, plan)?;
        for (i, (outcome, rows)) in records.iter_mut().zip(s.rows).enumerate() {
            let flags = outcome.record(&t, &t.verifier, s.full, s.calls, &s.proposal, rows)?;
            if i == 0 {
                let details = s.failure(flags);
                if !details.is_empty() {
                    writeln!(cases, "{task:?} {seed} {details}")?;
                }
            }
        }
    }
    for (a, b) in records.iter().zip(records.iter().skip(1)) {
        if b.rows < a.rows || b.hurt > a.hurt || b.early > a.early {
            return Err("readout veto introduced a decision".into());
        }
    }
    Ok(records)
}

pub(crate) fn experiment(failures: bool) -> Result<String> {
    let mut cases = String::new();
    for task in TASKS {
        let plan = Plan::fit(task)?;
        if !failures {
            println!("{task:?} calibration rows {}", plan.calibration_calls);
        }
        for group in GROUPS {
            let mut approved = [false; RULES.len()];
            for (panel, seeds) in group.into_iter().enumerate() {
                let training = panel == 0;
                let rows = measure(task, &plan, seeds.clone(), &mut cases)?;
                for ((name, results), enabled) in RULES.into_iter().zip(rows).zip(&mut approved) {
                    if results.hurt + results.helped > results.disagreements
                        || results.rows > results.full
                    {
                        return Err("inconsistent shadow comparison".into());
                    }
                    if training {
                        *enabled = eligible(results.disagreements, results.early)?;
                    }
                    if failures {
                        writeln!(
                            cases,
                            "{task:?} {seeds:?} {name} {}/{} enabled={enabled} rows={}/{}",
                            results.disagreements, results.early, results.rows, results.full
                        )?;
                    } else {
                        let (lo, hi) = interval(results.disagreements, results.early)?;
                        let used = if training || !*enabled {
                            results.full
                        } else {
                            results.rows
                        };
                        println!(
                            "{task:?} {seeds:?} {name} changed {} [{lo:.6},{hi:.6}] approved {enabled} rows full {} stopped {} actual {used}",
                            results.disagreements, results.full, results.rows,
                        );
                        results.report("proxy-paired")?;
                    }
                }
            }
        }
    }
    Ok(cases)
}

#[test]
fn agreement_needs_actual_early_stops() -> Result<()> {
    assert!(!eligible(0, 0)?);
    assert!(!eligible(0, 35)?);
    assert!(eligible(0, 36)?);
    assert!(!eligible(1, 36)?);
    Ok(())
}

#[test]
fn agreement_can_outlast_the_evidence_at_the_current_read() -> Result<()> {
    let task = Task::Cliff;
    let plan = Plan::fit(task)?;
    // The ordinary recommendation can disagree now, change next, or persist after the gap has ceased to justify the remaining gain.
    for (seed, expected) in [
        (670330, [true, false, false, false]),
        (670058, [true, true, false, false]),
        (700293, [true, true, true, false]),
    ] {
        let trial = task.trial(seed)?;
        let s = Shadow::run(&trial, &plan)?;
        assert_eq!(s.rows.map(|x| x.is_some()), expected);
        assert!(trial.regret(s.proposal.reading.action)? > trial.regret(s.full)?);
    }
    Ok(())
}
