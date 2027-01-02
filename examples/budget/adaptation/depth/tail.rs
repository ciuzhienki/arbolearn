//! Test whether a repeated discounted correction should veto a depth cap.
//! The two calibration labels compare continuations of the same search.
//! Only pilot returns and a previously fitted radius enter the online rule.

use super::{
    CAP, Decision, Fit, GAMMA, Horizon, Result, Root, SMALL, TASKS, Tree, Trial, audit, forced,
    gate::{self, Evidence},
    initial, read, search, start,
};
use crate::{RISK, Task};
use arbolearn::rl::planning::{FiniteModel, Measured};
use arbolearn_validation::{CandidateCalibration, CandidateGuard};
use std::{
    io::{self, Write},
    num::NonZeroU32,
};

#[path = "tail/contrast.rs"]
mod contrast;
#[path = "tail/tests.rs"]
mod tests;

fn base(id: usize, stream: u64) -> u64 {
    0x7461_696c_0000_0000 + id as u64 * 1_000_000 + stream * 4096
}

// This is a scenario, not a bound. Repeat the first change with geometric
// decay at the task discount. A chance edge may span less than a task step.
fn extrapolate([one, two]: [f64; 2], gamma: f64) -> Option<f64> {
    let tail = one + (two - one) / (1. - gamma);
    tail.is_finite().then_some(tail)
}

fn margin(values: impl Iterator<Item = [f64; 2]> + Clone, discount: Option<f64>) -> f64 {
    let Some(gamma) = discount.filter(|v| (0.0..1.0).contains(v)) else {
        return 0.;
    };
    let Some((leader, _)) = values
        .clone()
        .enumerate()
        .max_by(|(_, [a, _]), (_, [b, _])| a.total_cmp(b))
    else {
        return 0.;
    };
    let mut lower = f64::INFINITY;
    let mut rival = f64::NEG_INFINITY;
    for (i, [one, two]) in values.enumerate() {
        let Some(tail) = extrapolate([one, two], gamma) else {
            return 0.;
        };
        if i == leader {
            lower = one.min(two).min(tail);
        } else {
            rival = rival.max(one.max(two).max(tail));
        }
    }
    let gap = lower.next_down() - rival.next_up();
    if gap.is_finite() {
        gap.next_down().max(0.)
    } else {
        0.
    }
}

#[derive(Clone, Copy, Debug)]
struct Signal {
    width: usize,
    reason: Evidence,
    margin: f64,
}

struct Live {
    mask: Vec<bool>,
    model: Measured<FiniteModel>,
    root: Root,
    tree: Tree,
}

impl Live {
    fn resume(&mut self, prefix: Decision, freeze: bool) -> Result<Decision> {
        assert_eq!(self.model.counts().recurrent_rows, prefix.rows);
        if freeze {
            assert_eq!(self.tree.freeze_horizon()?, NonZeroU32::new(prefix.depth));
        }
        audit::advance(&mut self.tree, &mut self.model, CAP)?;
        let end = read(&self.tree, self.model.take_counts().recurrent_rows)?;
        assert!(end.rows >= prefix.rows && end.depth >= prefix.depth);
        assert!(!freeze || end.depth == prefix.depth);
        Ok(end)
    }

    fn control(&mut self, horizon: Horizon) -> Result<Decision> {
        search(&mut self.model, &self.root, &self.mask, CAP, horizon)
    }
}

struct Pilot {
    signal: Signal,
    prefix: Decision,
    live: Option<Live>,
}

fn pilot(fit: &Fit, trial: &Trial) -> Result<Pilot> {
    let mask = fit
        .menu
        .candidate_mask(&trial.forecast)?
        .collect::<Vec<_>>();
    let width = mask.iter().filter(|&&on| on).count();
    if width == 1 {
        return Ok(Pilot {
            signal: Signal {
                width,
                reason: Evidence::Forced,
                margin: 0.,
            },
            prefix: forced(&mask)?,
            live: None,
        });
    }
    let (mut model, root) = initial(fit, trial, mask.len())?;
    let mut tree = start(&root, &mask, CAP, None)?;
    audit::advance(&mut tree, &mut model, SMALL)?;
    let (reason, rows) = gate::inspect(&tree)?;
    let margin = if reason.freeze() {
        margin(rows.iter().map(|row| row.values), Some(GAMMA))
    } else {
        0.
    };
    Ok(Pilot {
        signal: Signal {
            width,
            reason,
            margin,
        },
        prefix: read(&tree, model.counts().recurrent_rows)?,
        live: Some(Live {
            mask,
            model,
            root,
            tree,
        }),
    })
}

fn verifier(t: &Trial, decision: Decision) -> Result<f64> {
    t.verifier
        .get(decision.action)
        .copied()
        .ok_or_else(|| "missing verifier label".into())
}

struct Training {
    calibration: CandidateCalibration,
    eligible: usize,
}

impl Training {
    fn new() -> Result<Self> {
        Ok(Self {
            calibration: CandidateCalibration::new(RISK)?,
            eligible: 0,
        })
    }

    fn observe(&mut self, gap: f64, values: [f64; 2]) -> Result<()> {
        assert!(gap.is_finite() && gap > 0.);
        self.calibration.observe(&values, &[gap, 0.])?;
        self.eligible += 1;
        Ok(())
    }

    fn finish(self) -> Result<Guard> {
        let guard = if self.eligible == 0 {
            None
        } else {
            Some(self.calibration.finish()?)
        };
        Ok(Guard(guard))
    }
}

struct Guard(Option<CandidateGuard>);

impl Guard {
    fn radius(&self) -> f64 {
        self.0.map_or(f64::INFINITY, |g| g.radius())
    }

    fn freeze(&self, gap: f64) -> Result<bool> {
        let Some(guard) = self.0 else {
            return Ok(false);
        };
        if gap == 0. {
            return Ok(false);
        }
        // When both continuations remain, keep unrestricted depth.
        let freeze = guard.candidate_mask(&[gap, 0.])?.eq([true, false]);
        assert_eq!(freeze, gap > self.radius());
        Ok(freeze)
    }
}

fn train(fit: &Fit, task: Task, stream: u64, base: u64, out: &mut impl Write) -> Result<Guard> {
    let mut training = Training::new()?;
    for offset in 0..127 {
        let t = task.trial(base + 512 + offset)?;
        let Pilot {
            signal: s,
            prefix,
            live,
        } = pilot(fit, &t)?;
        write!(
            out,
            "tail_train,{task:?},{stream},{offset},{},{},{},{}",
            s.width,
            s.reason.label(),
            s.margin,
            prefix.rows
        )?;
        if s.margin == 0. {
            // No second arm and no read of the held-out labels.
            writeln!(out, ",-,-,-,-,-,-")?;
            continue;
        }
        let mut run = live.ok_or("positive margin on singleton")?;
        let freeze = run.resume(prefix, true)?;
        let full = run.control(Horizon::Full)?;
        let frozen_value = verifier(&t, freeze)?;
        let full_value = verifier(&t, full)?;
        training.observe(s.margin, [frozen_value, full_value])?;
        writeln!(
            out,
            ",{},{},{},{},{frozen_value},{full_value}",
            freeze.rows, full.rows, freeze.action, full.action
        )?;
    }
    let eligible = training.eligible;
    let guard = training.finish()?;
    writeln!(
        out,
        "tail_fit,{task:?},{stream},{eligible},{}",
        guard.radius()
    )?;
    Ok(guard)
}

const ARMS: [&str; 6] = ["prefix", "full", "freeze", "gate", "tail", "calibrated"];

fn evaluate(pilot: Pilot, guard: &Guard) -> Result<[Decision; 6]> {
    let Pilot {
        signal,
        prefix,
        live,
    } = pilot;
    let Some(mut run) = live else {
        return Ok([prefix; 6]);
    };
    let old = signal.reason.freeze();
    let tail = signal.margin > 0.;
    let calibrated = guard.freeze(signal.margin)?;
    assert!((!calibrated || tail) && (!tail || old));
    let online = run.resume(prefix, calibrated)?;

    // The actual run is complete before either potential outcome is read.
    let full = run.control(Horizon::Full)?;
    let frozen = run.control(Horizon::Freeze)?;
    assert_eq!(frozen.depth, prefix.depth);
    let selected = |cap| if cap { frozen } else { full };
    assert_eq!(online, selected(calibrated));
    Ok([prefix, full, frozen, selected(old), selected(tail), online])
}

#[test]
#[ignore = "independent calibration and test roots for the discounted tail scenario"]
fn tail_depth_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "tail_train,task,stream,offset,width,reason,margin,prefix_rows,freeze_rows,full_rows,freeze_action,full_action,freeze_value,full_value"
    )?;
    writeln!(out, "tail_fit,task,stream,eligible,radius")?;
    writeln!(
        out,
        "tail_panel,task,stream,offset,width,reason,margin,arm,visits,rows,depth,action,regret,verifier"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let base = base(id, stream);
            let fit = Fit::new(task, base)?;
            let guard = train(&fit, task, stream, base, &mut out)?;
            for offset in 0..128 {
                let t = task.trial(base + 1024 + offset)?;
                let trial = pilot(&fit, &t)?;
                let s = trial.signal;
                let decisions = evaluate(trial, &guard)?;
                for (arm, d) in ARMS.into_iter().zip(decisions) {
                    writeln!(
                        out,
                        "tail_panel,{task:?},{stream},{offset},{},{},{},{arm},{},{},{},{},{},{}",
                        s.width,
                        s.reason.label(),
                        s.margin,
                        d.visits,
                        d.rows,
                        d.depth,
                        d.action,
                        t.regret(d.action)?,
                        verifier(&t, d)?
                    )?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}
