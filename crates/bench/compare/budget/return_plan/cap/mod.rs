//! Hold the fitted return plan fixed and vary how far the search can expand.

use super::{
    CAP, Frozen, Learned, Ordinary, PolicyScores, Result, ReturnPlan, TASKS, Task, Trial,
    control::Interior, moves, weights,
};
use arbolearn::rl::returns::ReturnFit;
use std::num::{NonZeroU32, NonZeroUsize};

const EPS: f64 = 1e-9;

fn last_positive(plan: &ReturnPlan) -> Result<NonZeroU32> {
    let (last, _) = plan
        .weights()
        .filter(|(_, mass)| *mass > 0.)
        .last()
        .ok_or("empty mixture")?;
    Ok(NonZeroU32::try_from(u32::try_from(last)?)?)
}

struct Action {
    prior: f64,
    visits: u64,
    q: f64,
}

struct Root {
    state: usize,
    unit_scale: f64,
    play_scale: f64,
    actions: Vec<Action>,
}

struct Arm {
    played: Frozen,
    tree: Interior,
    roots: Vec<Root>,
}

impl Arm {
    fn run(trial: &Trial, plan: Option<&ReturnPlan>, cap: Option<NonZeroU32>) -> Result<Self> {
        let mut tree = Interior::default();
        let mut roots = Vec::new();
        let limit = cap.map(|n| n.get() as usize);
        let rule = plan.map_or(Ordinary, Learned);
        let played = trial.search.inspect_until(plan, cap, |state, model, out| {
            let root = out.root_node();
            tree.inspect(root, model, (state, 0), rule, limit);
            let mut most = 0;
            let mut actions = Vec::new();
            // Stored edges follow prior order. Keep the trace in action ID order.
            for step in &model.nodes()[state].edges {
                assert_eq!(step.action, actions.len());
                let edge = root.edge(step.action).ok_or("missing root action")?;
                assert!(edge.visits > 0 && edge.prior > 0.);
                most = most.max(edge.visits);
                actions.push(Action {
                    prior: edge.prior,
                    visits: edge.visits,
                    q: edge.value().ok_or("missing action value")?,
                });
            }
            assert_eq!(actions.len(), root.edge_count());
            assert_eq!(root.visits(), u64::from(CAP));
            roots.push(Root {
                state,
                unit_scale: out.standardized_scale(1),
                play_scale: out.standardized_scale(most),
                actions,
            });
            Ok(())
        })?;
        assert_eq!(played.work.initial_rows, roots.len());
        assert_eq!(played.work.recurrent_rows, tree.rows);
        assert!(limit.is_none_or(|n| tree.depth <= n));
        Ok(Self {
            played,
            tree,
            roots,
        })
    }

    fn work(&self) -> String {
        format!(
            "{},{},{},{}",
            self.tree.rows, self.played.work.recurrent_batches, self.tree.depth, self.tree.chance
        )
    }
}

fn changes(full: &Arm, capped: &Arm) -> String {
    let (mut noise, mut allocation, mut revalued, mut moved) = (0, 0, 0, 0);
    let mut evidence = Vec::new();
    for (a, b) in full.roots.iter().zip(&capped.roots) {
        let s = a.state;
        assert_eq!(s, b.state);
        let different = full.played.policy[s] != capped.played.policy[s];
        let mut total = 0;
        let mut gap = 0_f64;
        let mut details = String::new();
        for (x, y) in a.actions.iter().zip(&b.actions) {
            assert_eq!(x.prior, y.prior);
            total += x.visits.abs_diff(y.visits);
            gap = gap.max((x.q - y.q).abs());
            if different {
                use std::fmt::Write;
                write!(
                    details,
                    ":{}:{}:{}:{}:{}",
                    x.prior, x.visits, x.q, y.visits, y.q
                )
                .unwrap();
            }
        }
        let scale = a.unit_scale.max(b.unit_scale).max(1.);
        noise += usize::from((a.unit_scale - b.unit_scale).abs() > EPS * scale);
        allocation += usize::from(total > 0);
        revalued += usize::from(gap > EPS);
        assert_eq!(total % 2, 0);
        moved += total / 2;
        if different {
            evidence.push(format!(
                "{s}:{}:{}:{}:{}{details}",
                a.unit_scale, b.unit_scale, a.play_scale, b.play_scale
            ));
        }
    }
    assert_eq!(evidence.len(), full.played.changes(&capped.played));
    format!(
        "{noise},{allocation},{revalued},{moved},{}",
        evidence.join("|")
    )
}

fn record(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let trial = Trial::new(task, seed, trust)?;
    let plan = &trial.trained.plan;
    let h = last_positive(plan)?;
    let ordinary = Arm::run(&trial, None, None)?;
    let full = Arm::run(&trial, Some(plan), None)?;
    let capped = Arm::run(&trial, Some(plan), Some(h))?;
    assert_eq!(ordinary.played, trial.pilot);
    let work = trial.pilot.work;
    let mut scores = PolicyScores::new(&trial.truth);
    let mut policies = Vec::new();
    for arm in [&ordinary, &full, &capped] {
        let played = &arm.played;
        assert_eq!(played.work.initial_rows, work.initial_rows);
        assert_eq!(played.work.initial_batches, work.initial_batches);
        policies.push(format!(
            "{},{}",
            scores.get(played)?,
            moves(&played.policy)?
        ));
    }
    let shifts = changes(&full, &capped);
    if smoke {
        let first = ReturnFit::<f64>::new(NonZeroUsize::MIN).freeze();
        let short = Arm::run(&trial, Some(&first), Some(last_positive(&first)?))?;
        assert_eq!(short.tree.depth, 1);
        assert!(short.tree.cuts > 0);
        assert_eq!(short.tree.chance == 0, task == Task::Contracts);
        assert!(short.tree.rows < ordinary.tree.rows);
        let remote = Arm::run(&trial, Some(plan), NonZeroU32::new(CAP))?;
        assert_eq!(full.played, remote.played);
        return Ok(());
    }
    println!(
        "cap,{task:?},{seed},{trust},{},{},{},{},{},{},{},{h},{},{},{},{},{},{shifts}",
        trial.draws,
        work.initial_rows,
        work.initial_batches,
        work.initial_rows * CAP as usize,
        trial.trained.work.paths,
        trial.trained.work.transitions,
        weights(plan),
        ordinary.work(),
        full.work(),
        capped.work(),
        capped.tree.cuts,
        policies.join(",")
    );
    Ok(())
}

fn panel(first: u64) -> Result<()> {
    println!(concat!(
        "\ncap,task,seed,trust,draws,roots,initial_batches,visits,paths,transitions,",
        "s1,s2,s4,s8,s16,s32,s64,s128,horizon,",
        "a_rows,a_batches,a_depth,a_chance,m_rows,m_batches,m_depth,m_chance,",
        "c_rows,c_batches,c_depth,c_chance,cuts,A,pA,M,pM,C,pC,",
        "noise,allocation,revalued,moved,evidence"
    ));
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in first..first + 256 {
            record(task, seed, trust, false).map_err(|e| format!("{task:?} seed {seed}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn cap_counts_live_decisions_and_retains_the_critic() -> Result<()> {
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in [6072, 6073] {
            record(task, seed, trust, true)?;
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn replay_a() -> Result<()> {
    panel(31_843_000)
}

#[test]
#[ignore]
fn replay_b() -> Result<()> {
    panel(31_844_000)
}

#[test]
#[ignore]
fn fresh_a() -> Result<()> {
    panel(31_847_000)
}

#[test]
#[ignore]
fn fresh_b() -> Result<()> {
    panel(31_848_000)
}
