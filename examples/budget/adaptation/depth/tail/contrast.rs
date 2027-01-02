//! Follow the largest reversals with the original mask and one 128-visit plan.
//! The controls change only the stated input. All truth labels are for diagnosis.
use super::{CAP, Fit, Result, SMALL, Task, Trial, Write, audit, base, io};
use crate::adaptation::menus::schedule;
use arbolearn::{rl::mdp::Mdp, search::RootPolicy};

const CASES: [(u64, u64); 3] = [(18, 70), (21, 100), (22, 70)];

#[derive(Clone, Copy)]
struct Replay<'a> {
    stream: u64,
    offset: u64,
    fit: &'a Fit,
    t: &'a Trial,
}

impl Replay<'_> {
    fn trace(self, out: &mut impl Write, control: &str) -> Result<()> {
        let Self {
            fit,
            t,
            stream,
            offset,
        } = self;
        let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
        let mut spec = schedule(CAP, Some(&mask))?;
        assert_eq!(spec.root, RootPolicy::Halving { candidates: 2 });
        if control == "tracking" {
            spec.root = RootPolicy::Interior;
        }
        let trust = if control == "uniform" { 0. } else { fit.trust };
        let priors = t.priors(trust);
        let change = audit::Intervention {
            dynamics: matches!(control, "exact" | "dynamics"),
            values: matches!(control, "exact" | "values"),
            depth: None,
        };
        let mut run = t.configured(trust, spec, change)?;
        for n in SMALL..=CAP {
            run.advance(n)?;
            let action = run.action()?;
            let regret = t.regret(action)?;
            let rows = run.rows()?;
            assert_eq!(rows.iter().map(|r| r.visits).sum::<u64>(), u64::from(n));
            let (_, depth) = run.shape();
            for row in &rows {
                assert!(row.max_residual < 1e-9);
                let slot = row.action;
                let p = priors
                    .get(t.root)
                    .and_then(|r| r.get(slot))
                    .ok_or("missing prior")?;
                let get = |xs: &[f64]| xs.get(slot).copied().ok_or("unknown action");
                writeln!(
                    out,
                    "reversal,{stream},{offset},{},{control},{n},{action},{regret},{depth},{},{slot},{p},{},{},{},{},{},{},{},{},{},{},{}",
                    t.root,
                    run.evaluations(),
                    get(&t.truth)?,
                    get(&t.forecast)?,
                    get(&t.verifier)?,
                    row.visits,
                    row.q,
                    row.reference,
                    row.predictions,
                    row.choices,
                    row.chance,
                    row.greedy,
                    row.with_reference_values()
                )?;
            }
            if control == "fitted" && n == SMALL {
                assert_eq!(action, 0);
                assert_eq!(regret, 0.);
            }
            if control == "fitted" && n == CAP {
                assert_eq!(action, 3);
                assert!(regret > 33.);
                let first = rows.iter().find(|r| r.action == 0).ok_or("absent 0")?;
                let last = rows.iter().find(|r| r.action == 3).ok_or("absent 3")?;
                assert_eq!((first.visits, last.visits), (64, 64));
                assert!(first.reference > last.reference);
                assert!(first.q < last.q);
                assert!(first.with_reference_values() < last.with_reference_values());
                assert!(first.q - first.choices > last.q - last.choices);
                assert!(first.greedy > last.greedy);
            }
            if n == CAP && matches!(control, "values" | "omit") {
                assert_eq!(action, 3);
            }
            if matches!(control, "exact" | "dynamics" | "repair") {
                assert_eq!(action, 0);
            }
        }
        Ok(())
    }
}

// Swap just one transition distribution. This also changes every revisit
// to the state, while the critic, prior logits and mask stay unchanged.
// Build before asking the fresh trial for any cached reference values.
fn replace_row(t: &Trial, repair: bool) -> Result<Mdp> {
    let source = |s, a| {
        if (s == t.root && a == 3) == repair {
            &t.task
        } else {
            &t.fitted
        }
    };
    let states = (0..t.task.states())
        .map(|s| {
            (0..t.task.actions())
                .map(|a| source(s, a).outcomes(s, a).unwrap_or_default().to_vec())
                .collect()
        })
        .collect();
    Ok(Mdp::new(t.task.start(), states)?)
}

#[test]
fn revisit_the_largest_tail_reversals() -> Result<()> {
    replay(io::sink())
}

#[test]
#[ignore = "per-visit counterfactuals for the three largest held-out reversals"]
fn trace_tail_reversals() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    replay(&mut out)?;
    Ok(out.flush()?)
}

fn replay(mut out: impl Write) -> Result<()> {
    writeln!(
        out,
        "reversal,stream,offset,state,control,n,played,regret,depth,rows,slot,prior,truth,forecast,verifier,count,q,ref,predictions,choices,chance,greedy,fixed"
    )?;
    for (stream, offset) in CASES {
        let seed = base(1, stream);
        let fit = Fit::new(Task::Cliff, seed)?;
        let test = seed + 1024 + offset;
        let (t, held) = Task::Cliff.trial_with_verifier(test)?;
        let fall = |m: &Mdp| {
            m.outcomes(t.root, 3)
                .into_iter()
                .flatten()
                .filter(|e| e.reward == -100.)
                .map(|e| e.probability)
                .sum::<f64>()
        };
        assert!((fall(&t.task) - 1. / 3.).abs() < 1e-12);
        assert_eq!(fall(&t.fitted), 0.);
        assert!(fall(&held) > 0.);
        let replay = Replay {
            stream,
            offset,
            fit: &fit,
            t: &t,
        };
        for control in [
            "fitted", "dynamics", "values", "exact", "tracking", "uniform",
        ] {
            replay.trace(&mut out, control)?;
        }
        for (control, repair) in [("repair", true), ("omit", false)] {
            let mut trial = Task::Cliff.trial(test)?;
            trial.fitted = replace_row(&trial, repair)?;
            Replay {
                t: &trial,
                ..replay
            }
            .trace(&mut out, control)?;
        }
    }
    Ok(())
}
