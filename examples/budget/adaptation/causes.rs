//! Replay two separate contrasts, keeping the original forecast, prior, and masks.

use super::{Fit, Intervention, Result, TASKS, Task, Trial, audit, forecast, stream_base};
use arbolearn::root::masked_argmax;
use std::{
    io::{self, Write},
    num::NonZeroU32,
};

struct Arm<'a> {
    fit: &'a Fit,
    trial: &'a Trial,
    budget: u32,
    mask: &'a [bool],
    run: audit::Run<'a>,
    played: usize,
    regret: f64,
    depth: usize,
}

impl<'a> Arm<'a> {
    fn new(fit: &'a Fit, trial: &'a Trial, budget: u32, mask: &'a [bool]) -> Result<Self> {
        let mut run = fit.search(trial, budget, Some(mask), Intervention::default())?;
        let offered = run.finish()?;
        assert_eq!(offered.len(), mask.iter().filter(|&&x| x).count());
        let played = run.action()?;
        let regret = trial.regret(played)?;
        let depth = run.shape().1;
        Ok(Self {
            fit,
            trial,
            budget,
            mask,
            run,
            played,
            regret,
            depth,
        })
    }

    fn replan(&self, dynamics: bool, values: bool, depth: Option<NonZeroU32>) -> Result<f64> {
        let change = Intervention {
            dynamics,
            values,
            depth,
        };
        let mut run = self
            .fit
            .search(self.trial, self.budget, Some(self.mask), change)?;
        run.finish()?;
        self.trial.regret(run.action()?)
    }

    fn audit(&self, out: &mut impl Write, trim: &[bool], cap: Option<NonZeroU32>) -> Result<()> {
        let bits = self
            .mask
            .iter()
            .enumerate()
            .fold(0_u32, |v, (i, &on)| v | (u32::from(on) << i));
        let (terms, q, trimmed) = if bits.count_ones() == 1 {
            // A forced action has no completed edge. All its regret is loss of support.
            (
                [self.regret, 0., 0., 0., 0., 0., 0.],
                self.regret,
                self.regret,
            )
        } else {
            let estimates = self.run.values()?;
            let greedy = |mask| {
                self.trial
                    .regret(masked_argmax(&estimates, None, Some(mask))?.0)
            };
            (self.run.explain()?, greedy(self.mask)?, greedy(trim)?)
        };
        let [
            support,
            model,
            later,
            chance,
            predictions,
            selection,
            readout,
        ] = terms;
        assert!((terms.iter().sum::<f64>() - self.regret).abs() < 1e-9);
        assert!((q + readout - self.regret).abs() < 1e-9);
        let dynamics = self.replan(true, false, None)?;
        let values = self.replan(false, true, None)?;
        let both = self.replan(true, true, None)?;
        let capped = if cap.is_some() {
            self.replan(false, false, cap)?
        } else {
            self.regret
        };
        let capped_both = if cap.is_some() {
            self.replan(true, true, cap)?
        } else {
            both
        };
        writeln!(
            out,
            "{},{bits},{},{},{},{},{support},{model},{later},{chance},{predictions},{selection},{readout},{q},{trimmed},{dynamics},{values},{both},{capped},{capped_both}",
            self.budget,
            self.depth,
            self.run.evaluations(),
            self.played,
            self.regret
        )?;
        Ok(())
    }
}

fn compare(
    out: &mut impl Write,
    key: (Task, u64),
    kind: &str,
    equal: bool,
    first: &Arm<'_>,
    last: &Arm<'_>,
) -> Result<()> {
    if last.regret - first.regret <= 1e-9 {
        return Ok(());
    }
    let (task, seed) = key;
    // Count recurrent edges including chance. Depth zero denotes a forced move.
    let cap = NonZeroU32::new(first.depth.min(last.depth).try_into()?);
    for (side, arm) in [("first", first), ("last", last)] {
        write!(
            out,
            "menu_cross,{task:?},{seed},{kind},{},{},{side},",
            u8::from(equal),
            cap.map_or(0, NonZeroU32::get)
        )?;
        arm.audit(out, last.mask, cap)?;
    }
    Ok(())
}

#[test]
#[ignore = "paired search and model interventions on the fixed menu panel"]
fn replay_menu_causes() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "menu_cross,task,seed,kind,equal,cap,side,budget,mask,depth,rows,played,regret,support,model,later,chance,predictions,selection,readout,q,trimmed,dynamics,values,both,capped,capped_both"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let base = stream_base(id, stream);
            let fit = Fit::new(task, base)?;
            for seed in base + 1024..base + 1152 {
                let trial = task.trial(seed)?;
                let scores = forecast(&trial)?;
                let gap = fit.gap.candidate_mask(scores)?.collect::<Vec<_>>();
                let menu = fit.menu.candidate_mask(scores)?.collect::<Vec<_>>();
                assert!(menu.iter().zip(&gap).all(|(&a, &b)| !a || b));
                let equal = menu == gap;
                let short = Arm::new(&fit, &trial, 8, &menu)?;
                let long = Arm::new(&fit, &trial, 128, &menu)?;
                compare(&mut out, (task, seed), "budget", equal, &short, &long)?;
                if !equal {
                    for n in [8, 16, 32, 128] {
                        let wide = Arm::new(&fit, &trial, n, &gap)?;
                        let other;
                        let narrow = match n {
                            8 => &short,
                            128 => &long,
                            _ => {
                                other = Arm::new(&fit, &trial, n, &menu)?;
                                &other
                            }
                        };
                        compare(&mut out, (task, seed), "width", false, &wide, narrow)?;
                    }
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}
