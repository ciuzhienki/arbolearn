//! Evaluate a paid pilot on all roots. Only the validation split can choose a controller.
use super::{Fit, Result, TASKS, Trial, stream_base};
use crate::{CAP, SMALL, audit, tasks::GAMMA};
use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{FiniteModel, Measured, Model},
    },
    search::Config,
};
use std::{
    io::{self, Write},
    num::NonZeroU32,
};

#[path = "depth/gate.rs"]
mod gate;
#[path = "depth/tail.rs"]
mod tail;

type Tree = ModelSearch<usize, usize, f64>;
type Root = Prediction<usize, usize, f64>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Decision {
    action: usize,
    visits: u64,
    rows: usize,
    depth: u32,
}

enum Horizon {
    Fixed(NonZeroU32),
    Full,
    Freeze,
}

fn start(root: &Root, mask: &[bool], budget: u32, horizon: Option<NonZeroU32>) -> Result<Tree> {
    let spec = super::schedule(budget, Some(mask))?;
    let config = Config {
        progressive_widening: true,
        ..Config::default()
    };
    let mut tree = match horizon {
        Some(h) => ModelSearch::new_with_horizon(root, config, h)?,
        None => ModelSearch::new(root, config)?,
    };
    tree.begin(spec)?;
    Ok(tree)
}

fn read(tree: &Tree, rows: usize) -> Result<Decision> {
    let outcome = tree.outcome();
    let action = outcome.played_action().ok_or("missing recommendation")?;
    let visits = outcome.visits().1;
    let mut stack = vec![(outcome.root_node(), 0_u32)];
    let mut depth = 0;
    while let Some((node, level)) = stack.pop() {
        depth = depth.max(level);
        stack.extend(
            node.touched_edges()
                .filter_map(|e| Some((e.child?, level + 1))),
        );
    }
    assert!(outcome.allows(action));
    assert!(depth > 0 && depth as usize <= rows && rows as u64 <= visits);
    Ok(Decision {
        action,
        visits,
        rows,
        depth,
    })
}

fn search(
    model: &mut Measured<FiniteModel>,
    root: &Root,
    mask: &[bool],
    budget: u32,
    horizon: Horizon,
) -> Result<Decision> {
    let mut tree = start(
        root,
        mask,
        budget,
        match horizon {
            Horizon::Fixed(h) => Some(h),
            _ => None,
        },
    )?;
    let limit = match horizon {
        Horizon::Fixed(h) => h.get(),
        Horizon::Full => u32::MAX,
        Horizon::Freeze => {
            audit::advance(&mut tree, model, SMALL)?;
            tree.freeze_horizon()?.ok_or("pilot did not expand")?.get()
        }
    };
    model::single_until(&mut tree, model, 1, |_| false)?;
    let decision = read(&tree, model.take_counts().recurrent_rows)?;
    let width = mask.iter().filter(|&&on| on).count();
    let outcome = tree.outcome();
    assert_eq!(outcome.allowed_edges().count(), width);
    // Halving only offers positive-prior slots unless it needs the uniform fallback.
    let positive = outcome.allowed_edges().filter(|e| e.prior > 0.).count();
    assert_eq!(
        outcome.allowed_edges().filter(|e| e.visits != 0).count(),
        if positive == 0 { width } else { positive }
    );
    assert_eq!(mask.get(decision.action), Some(&true));
    assert_eq!(decision.visits, u64::from(budget));
    assert!(decision.depth <= limit);
    if matches!(horizon, Horizon::Freeze) {
        assert_eq!(decision.depth, limit);
    }
    Ok(decision)
}

fn initial(fit: &Fit, t: &Trial, slots: usize) -> Result<(Measured<FiniteModel>, Root)> {
    let mut model = Measured::new(FiniteModel::with_policy(
        &t.fitted,
        GAMMA,
        &t.critic,
        &t.priors(fit.trust),
    )?);
    let obs = Discrete::new(t.root, (0..slots).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let root = roots.pop().ok_or("missing root")?;
    assert_eq!(model.take_counts().initial_rows, 1);
    Ok((model, root))
}

fn forced(mask: &[bool]) -> Result<Decision> {
    Ok(Decision {
        action: mask.iter().position(|&on| on).ok_or("empty menu")?,
        visits: 0,
        rows: 0,
        depth: 0,
    })
}

struct Panel {
    width: usize,
    pilot: Decision,
    full: Decision,
    paid: Decision,
    diagnostics: Option<(Decision, Decision)>,
    resumed: Option<Decision>,
}

#[derive(PartialEq, Eq)]
enum Arms {
    Select,
    Restart,
    Resume,
}

// Reuse one initial prediction. Set the halving budget before the first visit of each arm.
fn plan(fit: &Fit, t: &Trial, arms: Arms) -> Result<Panel> {
    let mask = fit.menu.candidate_mask(&t.forecast)?.collect::<Vec<_>>();
    let width = mask.iter().filter(|&&on| on).count();
    if width == 1 {
        let direct = forced(&mask)?;
        return Ok(Panel {
            width,
            pilot: direct,
            full: direct,
            paid: direct,
            diagnostics: (arms != Arms::Select).then_some((direct, direct)),
            resumed: (arms == Arms::Resume).then_some(direct),
        });
    }
    let (mut model, root) = initial(fit, t, mask.len())?;
    let mut run = |n, h| search(&mut model, &root, &mask, n, h);
    let pilot = run(SMALL, Horizon::Full)?;
    let depth = NonZeroU32::new(pilot.depth).ok_or("missing pilot depth")?;
    let paid = run(CAP - SMALL, Horizon::Fixed(depth))?;
    let full = run(CAP, Horizon::Full)?;
    let diagnostics = if arms == Arms::Select {
        None
    } else {
        Some((
            run(CAP - SMALL, Horizon::Full)?,
            run(CAP, Horizon::Fixed(depth))?,
        ))
    };
    let resumed = if arms == Arms::Resume {
        let d = run(CAP, Horizon::Freeze)?;
        let limit = NonZeroU32::new(d.depth).ok_or("missing resumed depth")?;
        // A fresh search given the same schedule and depth must do exactly the same work in the model.
        let fixed = if limit == depth {
            diagnostics.ok_or("missing fixed control")?.1
        } else {
            run(CAP, Horizon::Fixed(limit))?
        };
        assert_eq!(d, fixed);
        assert!(full.depth >= d.depth);
        Some(d)
    } else {
        None
    };
    Ok(Panel {
        width,
        pilot,
        full,
        paid,
        diagnostics,
        resumed,
    })
}

#[test]
#[ignore = "all-root depth comparison with a separate fit-level selector"]
fn paid_depth_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "depth_panel,task,stream,seed,width,initial,arm,visits,rows,depth,action,regret"
    )?;
    writeln!(
        out,
        "depth_fit,task,stream,seed,width,initial,visits,rows,full,stop,paid"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..64 {
            let base = stream_base(id, stream);
            let fit = Fit::new(task, base)?;
            let mut stop = 0.;
            let mut paid = 0.;
            for seed in base + 512..base + 640 {
                let trial = task.trial(seed)?;
                let p = plan(&fit, &trial, Arms::Select)?;
                let value = |d: Decision| {
                    trial
                        .verifier
                        .get(d.action)
                        .copied()
                        .ok_or("missing verifier label")
                };
                let (a, b, c) = (value(p.full)?, value(p.pilot)?, value(p.paid)?);
                stop += b - a;
                paid += c - a;
                let visits = p.full.visits + p.pilot.visits + p.paid.visits;
                let rows = p.full.rows + p.pilot.rows + p.paid.rows;
                writeln!(
                    out,
                    "depth_fit,{task:?},{stream},{seed},{},{},{visits},{rows},{a},{b},{c}",
                    p.width,
                    u8::from(p.width > 1)
                )?;
            }
            let choice = if stop > 0. && stop >= paid {
                "stop"
            } else if paid > 0. {
                "paid"
            } else {
                "full"
            };
            writeln!(out, "depth_choice,{task:?},{stream},{choice}")?;
            for seed in base + 1024..base + 1152 {
                let trial = task.trial(seed)?;
                let p = plan(&fit, &trial, Arms::Restart)?;
                let (control, extra) = p.diagnostics.ok_or("missing controls")?;
                // Two 136-visit diagnostics charge both arms their small search. Three 128-visit alternatives expose the cost of a restart.
                for (arm, d, pilot) in [
                    ("stop", p.pilot, false),
                    ("full", p.full, false),
                    ("paid", p.paid, true),
                    ("control", control, true),
                    ("extra_open", p.full, true),
                    ("extra_cut", extra, true),
                ] {
                    let visits = d.visits + if pilot { p.pilot.visits } else { 0 };
                    let rows = d.rows + if pilot { p.pilot.rows } else { 0 };
                    writeln!(
                        out,
                        "depth_panel,{task:?},{stream},{seed},{},{},{arm},{visits},{rows},{},{},{}",
                        p.width,
                        u8::from(p.width > 1),
                        d.depth,
                        d.action,
                        trial.regret(d.action)?
                    )?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

#[test]
#[ignore = "refits three candidate masks to replay both gains and rare losses"]
fn depth_changes_in_both_directions() -> Result<()> {
    // Stream numbers and offsets index depth-cases.csv. Include the Cliff recovery that changes the sign of the fit-level average.
    for ((id, task), (stream, offset, actions, delta)) in TASKS.into_iter().enumerate().zip([
        (36, 66, [1, 3, 1, 3, 1], -0.11398077034886794),
        (47, 90, [2, 0, 2, 0, 2], 33.01720978008191),
        (62, 68, [1, 4, 1, 4, 1], 3.6607492854807324),
    ]) {
        let base = stream_base(id, stream);
        let fit = Fit::new(task, base)?;
        let trial = task.trial(base + 1024 + offset)?;
        let p = plan(&fit, &trial, Arms::Restart)?;
        let (control, extra) = p.diagnostics.ok_or("missing controls")?;
        assert_eq!(
            [p.pilot, p.full, p.paid, control, extra].map(|d| d.action),
            actions
        );
        let observed = trial.regret(p.paid.action)? - trial.regret(p.full.action)?;
        assert!((observed - delta).abs() <= 1e-9);
    }
    Ok(())
}

// Separate seeds keep the resumption comparison out of both the original menu panels and their fit-level selector.
fn resume_base(id: usize, stream: u64) -> u64 {
    0x7273_6d65_0000_0000 + id as u64 * 1_000_000 + stream * 4096
}

#[test]
#[ignore = "independent fits for a single schedule with a frozen frontier"]
fn resume_depth_panel() -> Result<()> {
    let mut out = io::BufWriter::new(io::stdout().lock());
    writeln!(
        out,
        "resume_panel,task,stream,offset,width,arm,visits,rows,depth,action,regret"
    )?;
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let base = resume_base(id, stream);
            let fit = Fit::new(task, base)?;
            for offset in 0..128 {
                let trial = task.trial(base + 1024 + offset)?;
                let p = plan(&fit, &trial, Arms::Resume)?;
                for (arm, d, restart) in p.arms()? {
                    let visits = d.visits + if restart { p.pilot.visits } else { 0 };
                    let rows = d.rows + if restart { p.pilot.rows } else { 0 };
                    writeln!(
                        out,
                        "resume_panel,{task:?},{stream},{offset},{},{arm},{visits},{rows},{},{},{}",
                        p.width,
                        d.depth,
                        d.action,
                        trial.regret(d.action)?
                    )?;
                }
            }
        }
    }
    out.flush()?;
    Ok(())
}

impl Panel {
    fn arms(&self) -> Result<[(&'static str, Decision, bool); 6]> {
        let frozen = self.resumed.ok_or("missing resumed search")?;
        let (control, extra) = self.diagnostics.ok_or("missing restart controls")?;
        Ok([
            ("stop", self.pilot, false),
            ("full", self.full, false),
            ("paid", self.paid, true),
            ("control", control, true),
            ("extra", extra, true),
            ("resume", frozen, false),
        ])
    }
}

#[test]
#[ignore = "replays all pilot disagreements, including ties and rare regressions"]
fn replay_resume_disagreements() -> Result<()> {
    let archive = crate::tests::archived("docs/performance/budget/menus/resume-cases.csv")?;
    let mut cases = archive.lines();
    assert_eq!(
        cases.next(),
        Some("task,stream,offset,stop,full,paid,control,extra,resume")
    );
    assert_eq!(cases.clone().count(), 1928);
    let mut cases = cases.peekable();
    for (id, task) in TASKS.into_iter().enumerate() {
        for stream in 0..32 {
            let prefix = format!("{task:?},{stream},");
            let base = resume_base(id, stream);
            if !cases.peek().is_some_and(|s| s.starts_with(&prefix)) {
                continue;
            }
            let fit = Fit::new(task, base)?;
            let mut previous = None;
            while let Some(row) = cases.next_if(|row| row.starts_with(&prefix)) {
                let fields = row[prefix.len()..].split(',');
                let mut fields = fields.map(str::parse::<u64>);
                let offset = fields.next().ok_or("missing root offset")??;
                assert!(offset < 128 && previous.is_none_or(|n| n < offset), "{row}");
                previous = Some(offset);
                let trial = task.trial(base + 1024 + offset)?;
                let p = plan(&fit, &trial, Arms::Resume)?;
                for (name, d, _) in p.arms()? {
                    let slot = fields.next().ok_or("missing arm")??;
                    assert_eq!(d.action, usize::try_from(slot)?, "{name} {row}");
                }
                assert!(fields.next().is_none());
            }
        }
    }
    assert!(cases.next().is_none());
    Ok(())
}
