//! Paired replay at the same four budgets, including forced one-step decisions.
use super::{Intervention, RISK, Result, TASKS, Task, Trial, winner};
use crate::audit;
use arbolearn::{
    rl::{Discrete, control::Scorer, planning::FiniteModel},
    search::{RootPolicy, Spec},
};
use arbolearn_validation::{CandidateCalibration, CandidateGuard, SearchCalibration, SearchGuard};
use std::io::{self, Write};

#[cfg(test)]
#[path = "causes.rs"]
mod causes;
#[cfg(test)]
#[path = "confirm.rs"]
mod confirm;

// Cross-check the table used to construct priors against the one-step graph.
// A deployed controller only needs one of the two forecasts.
fn forecast(t: &Trial) -> Result<&[f64]> {
    let model = FiniteModel::new(&t.fitted, crate::tasks::GAMMA, Some(&t.critic))?;
    let obs = Discrete::new(t.root, t.fitted.legal(t.root).ok_or("unknown root")?);
    let row = (&model).scores(&[&obs])?.pop().ok_or("empty forecast")?;
    if !row
        .values
        .into_iter()
        .eq(t.forecast.iter().copied().enumerate())
    {
        return Err("one-step graph changed a slot or its score".into());
    }
    Ok(&t.forecast)
}

fn schedule(budget: u32, mask: Option<&[bool]>) -> Result<Spec<usize>> {
    let mut spec = audit::schedule(budget);
    if let Some(mask) = mask {
        spec.root = RootPolicy::Halving {
            candidates: mask.iter().filter(|&&on| on).count().try_into()?,
        };
        spec.exclude = mask
            .iter()
            .enumerate()
            .filter_map(|(i, &on)| (!on).then_some(i))
            .collect();
    }
    Ok(spec)
}

struct Fit {
    trust: f64,
    gap: SearchGuard,
    menu: CandidateGuard,
}

impl Fit {
    fn new(task: Task, base: u64) -> Result<Self> {
        let trust = task.trust(base..base + 64)?;
        let mut gap = SearchCalibration::new(RISK)?;
        let mut menu = CandidateCalibration::new(RISK)?;
        for seed in base + 256..base + 383 {
            let (q, verifier) = task.calibration(seed)?;
            gap.observe(&verifier, [q.as_slice()])?;
            menu.observe(&verifier, &q)?;
        }
        let gap = gap.finish()?;
        let menu = menu.finish()?;
        if menu.radius() > gap.radius() {
            return Err("wider retention radius".into());
        }
        Ok(Self { trust, gap, menu })
    }

    fn search<'a>(
        &self,
        t: &'a Trial,
        budget: u32,
        mask: Option<&[bool]>,
        change: Intervention,
    ) -> Result<audit::Run<'a>> {
        let spec = schedule(budget, mask)?;
        t.configured(self.trust, spec, change)
    }

    fn evaluate(&self, task: Task, seed: u64, out: &mut impl Write) -> Result<()> {
        let t = task.trial(seed)?;
        let q = forecast(&t)?;
        let old = self.gap.candidate_mask(q)?.collect::<Vec<_>>();
        let new = self.menu.candidate_mask(q)?.collect::<Vec<_>>();
        if new
            .iter()
            .zip(&old)
            .any(|(&keep, &allowed)| keep && !allowed)
        {
            return Err("wider retention mask".into());
        }
        let direct = winner(q)?.0;
        let direct_regret = t.regret(direct)?;
        let peak = winner(&t.verifier)?.1;
        for budget in [8, 16, 32, 128] {
            for (variant, mask) in [
                ("adaptive", None),
                ("gap", Some(old.as_slice())),
                ("menu", Some(new.as_slice())),
            ] {
                let mut run = self.search(&t, budget, mask, Intervention::default())?;
                let offered = run.finish()?;
                let width = offered.len();
                let played = run.action()?;
                let rows = run.evaluations();
                let (visits, depth) = run.shape();
                if let Some(mask) = mask {
                    if width != mask.iter().filter(|&&x| x).count()
                        || !offered.iter().all(|&i| mask.get(i) == Some(&true))
                    {
                        return Err("search clipped a calibrated menu".into());
                    }
                    if width == 1 && (direct != played || rows != 0) {
                        return Err("forced move changed one-step play or evaluated a child".into());
                    }
                }
                let proxy = usize::from(offered.iter().any(|&i| t.verifier.get(i) == Some(&peak)));
                let truth = usize::from(super::includes_best(&t.truth, &offered)?);
                let regret = t.regret(played)?;
                writeln!(
                    out,
                    "{task:?},{seed},{budget},{variant},{width},{proxy},{truth},{visits},{rows},{depth},{played},{regret},{direct},{direct_regret}"
                )?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "depth.rs"]
mod depth;

fn stream_base(id: usize, stream: u64) -> u64 {
    0x6d65_6e75_0000_0000_u64 + id as u64 * 1_000_000 + stream * 4096
}

pub(crate) fn experiment() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "task,seed,budget,variant,width,verifier,truth,visits,recurrent,tree_depth,played,regret,direct,direct_regret"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let base = stream_base(id, stream);
            let fit = Fit::new(task, base)?;
            for seed in base + 1024..base + 1152 {
                fit.evaluate(task, seed, &mut out)?;
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "refits the independent streams for every archived candidate-set loss"]
fn replay_candidate_losses() -> Result<()> {
    use std::collections::{BTreeMap, btree_map::Entry};
    let archive = crate::tests::archived("docs/performance/budget/menus/menu-cases.csv")?;
    let mut rows = archive.lines();
    let header = rows.next().ok_or("missing header")?;
    assert_eq!(rows.clone().count(), 362);
    let mut fits = BTreeMap::new();
    for row in rows {
        let field = |column: &str| {
            header
                .split(',')
                .zip(row.split(','))
                .find_map(|(key, value)| (key == column).then_some(value))
                .ok_or("missing column")
        };
        let name = field("task")?;
        let (id, task) = TASKS
            .into_iter()
            .enumerate()
            .find(|(_, task)| format!("{task:?}") == name)
            .ok_or("unknown task")?;
        let seed = field("seed")?.parse::<u64>()?;
        let budget = field("budget")?.parse::<u32>()?;
        let base = (0..32)
            .map(|s| stream_base(id, s))
            .find(|&b| (b + 1024..b + 1152).contains(&seed))
            .ok_or("seed outside test panel")?;
        let fit = match fits.entry(base) {
            Entry::Occupied(e) => e.into_mut(),
            Entry::Vacant(e) => e.insert(Fit::new(task, base)?),
        };
        let t = task.trial(seed)?;
        let q = forecast(&t)?;
        let gap = fit.gap.candidate_mask(q)?.collect::<Vec<_>>();
        let menu = fit.menu.candidate_mask(q)?.collect::<Vec<_>>();
        for (label, mask) in [("gap", gap), ("menu", menu)] {
            let mut run = fit.search(&t, budget, Some(&mask), Intervention::default())?;
            let offered = run.finish()?;
            let expected =
                |key: &str| -> Result<usize> { Ok(field(&format!("{label}_{key}"))?.parse()?) };
            assert_eq!(run.action()?, expected("played")?, "{row}");
            assert_eq!(offered.len(), expected("width")?, "{row}");
            assert_eq!(run.evaluations(), expected("recurrent")?, "{row}");
            let regret = field(&format!("{label}_regret"))?.parse::<f64>()?;
            assert!((t.regret(run.action()?)? - regret).abs() <= 1e-9, "{row}");
        }
    }
    Ok(())
}
