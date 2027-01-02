//! Compare changes from the first forecast on a single mixed tree. See response.md.

use super::super::{FiniteModel, GAMMA, Learned, Ordinary, weights};
use super::{CLIFF, EPS, Result, TASKS, Task, Trial, best_by, moves, score};
use arbolearn::{model::ModelOutcome, search::NodeKind};
use std::fmt::Write;

#[derive(Clone, Copy)]
struct Action {
    id: usize,
    visits: u64,
    prior: f64,
    first: f64,
    ordinary: f64,
    mixed: f64,
}

// Only relative changes can affect the ranking. The same count divides both sums of squares.
fn spread(actions: &[Action], read: fn(&Action) -> f64) -> f64 {
    let change = |a: &Action| read(a) - a.first;
    let mean = actions.iter().map(change).sum::<f64>() / actions.len() as f64;
    actions
        .iter()
        .map(|a| (change(a) - mean).powi(2))
        .sum::<f64>()
        .sqrt()
}

fn response(leaders: &[Action]) -> (f64, bool) {
    let base = spread(leaders, |a| a.ordinary);
    if base == 0. {
        (1., true)
    } else {
        ((spread(leaders, |a| a.mixed) / base).min(1.), false)
    }
}

fn pick(leaders: &[Action], scale: f64, weight: f64) -> Result<usize> {
    // Compare centered scores in stored edge order, keeping the first exact tie.
    let origin = leaders.first().ok_or("missing leader")?.mixed;
    let mut best = None;
    let mut peak = f64::NEG_INFINITY;
    for a in leaders {
        let logit = scale.mul_add(a.mixed - origin, weight * a.prior.ln());
        assert!(logit.is_finite());
        if logit > peak {
            peak = logit;
            best = Some(a.id);
        }
    }
    best.ok_or_else(|| "empty leader set".into())
}

#[derive(Default)]
struct Audit {
    edges: usize,
    coverage: usize,
    first_error: f64,
    mixed_error: f64,
    weight: f64,
    flat: usize,
    reduced: usize,
    changes: usize,
    traces: Vec<String>,
}

impl Audit {
    fn read(
        &mut self,
        trial: &Trial,
        state: usize,
        model: &FiniteModel,
        out: &ModelOutcome<'_, usize, f64>,
        diagnostic: bool,
    ) -> Result<[usize; 4]> {
        let rule = Learned(&trial.trained.plan);
        let root = out.root_node();
        let replay = out.try_replay_backups(&(state, 0), |&path, edge| {
            let kind = edge.child.ok_or(arbolearn::root::Error::NoDecision)?.kind();
            let (next, raw) = Ordinary.advance(model, path, edge.action, kind);
            let (other, mixed) = rule.advance(model, path, edge.action, kind);
            assert_eq!(next, other);
            assert_eq!(edge.backup(), Some(mixed));
            self.edges += 1;
            Ok::<_, arbolearn::root::Error>((next, [raw, mixed]))
        })?;
        assert_eq!(replay.len(), root.edge_count());
        assert_eq!(
            replay.len(),
            out.halving().ok_or("missing halving")?.candidates().count()
        );
        let most = replay
            .iter()
            .map(|row| row.visits)
            .max()
            .ok_or("missing actions")?;
        let scale = out.standardized_scale(most);
        assert!(scale.is_finite() && scale > 0.);
        let mut actions = Vec::new();
        for row in replay {
            let id = row.action;
            let edge = root.edge(id).ok_or("missing edge")?;
            assert_eq!(edge.visits, row.visits);
            assert!(edge.visits > 0 && edge.prior > 0.);
            let child = edge.child.ok_or("missing linked child")?;
            let estimate = if child.kind() == NodeKind::Terminal {
                child.value()
            } else {
                child.evaluation()
            }
            .ok_or("missing first prediction")?;
            let (_, raw) = Ordinary.advance(model, (state, 0), id, child.kind());
            let first = raw.apply(estimate);
            let seen = edge.backup().ok_or("missing backup")?.apply(estimate);
            let forecast = trial
                .fit
                .fitted
                .action_value(state, id, GAMMA, &trial.fit.critic)?;
            let first_error = (first - seen).abs().max((first - forecast).abs());
            let mixed = edge.value().ok_or("missing completed Q")?;
            let [ordinary, check] = row.value;
            let mixed_error = (mixed - check).abs();
            assert!(first_error <= EPS && mixed_error <= EPS);
            self.first_error = self.first_error.max(first_error);
            self.mixed_error = self.mixed_error.max(mixed_error);
            actions.push(Action {
                id,
                visits: row.visits,
                prior: edge.prior,
                first,
                ordinary,
                mixed,
            });
        }
        self.coverage += actions.len();
        let leaders = actions
            .iter()
            .copied()
            .filter(|a| a.visits == most)
            .collect::<Vec<_>>();
        let (weight, flat) = response(&leaders);
        self.weight += weight;
        self.flat += usize::from(flat);
        self.reduced += usize::from(weight < 1.);
        let played = out.played_action().ok_or("missing recommendation")?;
        let incumbent = leaders
            .iter()
            .find(|a| a.id == played)
            .ok_or("play outside leaders")?;
        for a in &leaders {
            let diff = scale.mul_add(
                a.mixed - incumbent.mixed,
                a.prior.ln() - incumbent.prior.ln(),
            );
            assert!(diff <= EPS * (1. + (scale * incumbent.mixed).abs()));
        }
        let candidate = if weight == 1. {
            played
        } else {
            pick(&leaders, scale, weight)?
        };
        self.changes += usize::from(candidate != played);
        if diagnostic || candidate != played {
            let mut row = format!("{state}:{scale}:{weight}");
            for a in &actions {
                write!(
                    row,
                    ":{}:{}:{}:{}:{}:{}",
                    a.id, a.visits, a.prior, a.first, a.ordinary, a.mixed
                )?;
            }
            self.traces.push(row);
        }
        Ok([
            best_by(actions.iter().map(|a| (a.id, a.ordinary)))?,
            best_by(actions.iter().map(|a| (a.id, a.mixed)))?,
            best_by(leaders.iter().map(|a| (a.id, a.mixed)))?,
            candidate,
        ])
    }
}

fn record(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let trial = Trial::new(task, seed, trust)?;
    let diagnostic = task == Task::Cliff && CLIFF.contains(&seed);
    let mut audit = Audit::default();
    let mut policies = std::array::from_fn::<_, 4, _>(|_| trial.pilot.policy.clone());
    let play = trial
        .search
        .inspect(Some(&trial.trained.plan), |state, model, out| {
            let actions = audit.read(&trial, state, model, out, diagnostic)?;
            for (policy, action) in policies.iter_mut().zip(actions) {
                policy[state] = Some(action);
            }
            Ok(())
        })?;
    let [ma, mq, mv, md] = policies;
    let roots = trial.pilot.work.initial_rows;
    assert_eq!(roots, play.work.initial_rows);
    assert_eq!(audit.edges, play.work.recurrent_rows);
    assert_eq!(
        audit.traces.len(),
        if diagnostic { roots } else { audit.changes }
    );
    let mut scores = Vec::new();
    let mut movesets = Vec::new();
    for policy in [&trial.pilot.policy, &play.policy, &ma, &mq, &mv, &md] {
        scores.push(score(&trial.truth, policy)?);
        movesets.push(moves(policy)?);
    }
    if smoke {
        if diagnostic {
            let state = match seed {
                31_835_145 => 17,
                31_843_253 => 14,
                _ => return Ok(()),
            };
            assert_eq!(play.policy[state], Some(1));
            assert_eq!(md[state], Some(0));
        }
        return Ok(());
    }
    println!(
        "response,{task:?},{seed},{trust},{},{roots},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
        trial.draws,
        trial.pilot.work.recurrent_rows,
        play.work.recurrent_rows,
        trial.trained.work.transitions,
        weights(&trial.trained.plan),
        audit.edges,
        audit.coverage,
        audit.first_error,
        audit.mixed_error,
        audit.weight,
        audit.flat,
        audit.reduced,
        audit.changes,
        super::super::fields(scores.into_iter()),
        movesets.join(","),
        audit.traces.join("|")
    );
    Ok(())
}

fn panel(first: u64) -> Result<()> {
    println!(concat!(
        "\nresponse,task,seed,trust,draws,roots,a_rows,m_rows,transitions,",
        "s1,s2,s4,s8,s16,s32,s64,s128,edges,coverage,first_error,mixed_error,",
        "weight,flat,reduced,changes,AP,MP,MA,MQ,MV,MD,pAP,pMP,pMA,pMQ,pMV,pMD,traces"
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
fn centered_changes_ignore_common_offsets_and_preserve_ties() -> Result<()> {
    let a = Action {
        id: 3,
        visits: 4,
        prior: 0.5,
        first: 0.,
        ordinary: 2.,
        mixed: 1.,
    };
    let b = Action {
        id: 0,
        ordinary: 4.,
        mixed: 2.,
        ..a
    };
    assert_eq!(response(&[a, b]), (0.5, false));
    assert_eq!(response(&[a, a]), (1., true));
    assert_eq!(response(&[a, Action { mixed: 5., ..b }]), (1., false));
    assert_eq!(pick(&[a, Action { mixed: 1., ..b }], 1., 0.)?, 3);
    Ok(())
}

#[test]
fn replay_reuses_the_mixed_allocations_and_recovers_the_first_forecast() -> Result<()> {
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in [6072, 6073] {
            record(task, seed, trust, true)?;
        }
        if task == Task::Cliff {
            for seed in CLIFF {
                record(task, seed, trust, true)?;
            }
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn original() -> Result<()> {
    for first in [
        31_834_000, 31_835_000, 31_843_000, 31_844_000, 31_845_000, 31_846_000,
    ] {
        panel(first)?;
    }
    Ok(())
}

#[test]
#[ignore]
fn fresh_a() -> Result<()> {
    panel(31_849_000)
}

#[test]
#[ignore]
fn fresh_b() -> Result<()> {
    panel(31_850_000)
}
