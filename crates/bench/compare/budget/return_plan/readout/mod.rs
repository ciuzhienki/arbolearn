//! Cross visit leaders and prior scores on a fixed completed search.

use super::super::{
    leaf_cross::{EPS, best_by},
    score,
};
use super::{Frozen, Result, TASKS, Task, Trial, moves};
use arbolearn::model::ModelOutcome;

mod response;

const CLIFF: [u64; 4] = [31_835_145, 31_843_253, 31_844_052, 31_844_001];
type Policy = Vec<Option<usize>>;

struct Read {
    played: Frozen,
    other: [Policy; 3],
}

struct Arm {
    task: Task,
    seed: u64,
    mixed: bool,
    trace: bool,
}

impl Arm {
    fn choices(&self, state: usize, out: &ModelOutcome<'_, usize, f64>) -> Result<[usize; 3]> {
        let root = out.root_node();
        let rows = root.edges().collect::<Vec<_>>();
        assert!(rows.iter().all(|e| e.visits > 0 && e.prior > 0.));
        assert_eq!(
            out.halving().ok_or("no halving")?.candidates().count(),
            rows.len()
        );
        let most = rows.iter().map(|e| e.visits).max().ok_or("no action")?;
        let scale = out.standardized_scale(most);
        let best = |n| {
            best_by(
                rows.iter()
                    .filter(|e| e.visits >= n)
                    .map(|e| (e.action, e.value().unwrap())),
            )
        };
        let q = best(1)?;
        let v = best(most)?;
        let r = out
            .improved_policy()
            .into_iter()
            .max_by(|(a, x), (b, y)| x.total_cmp(y).then_with(|| b.cmp(a)))
            .ok_or("missing mode")?
            .0;
        let p = out.played_action().ok_or("no play")?;
        let check = |chosen, leaders| -> Result<()> {
            let winner = root.edge(chosen).ok_or("missing winner")?;
            if leaders {
                assert_eq!(winner.visits, most);
            }
            let logit = scale.mul_add(winner.value().unwrap(), winner.prior.ln());
            assert!(logit.is_finite());
            for edge in rows.iter().filter(|e| !leaders || e.visits == most) {
                let other = scale.mul_add(edge.value().unwrap(), edge.prior.ln());
                assert!(
                    other - logit <= EPS * (1. + logit.abs()),
                    "state {state}: {other} > {logit}"
                );
            }
            Ok(())
        };
        check(r, false)?;
        check(p, true)?;
        if self.trace {
            let seed = self.seed;
            let rule = if self.mixed { "M" } else { "A" };
            for edge in rows {
                println!(
                    "choice,{seed},{rule},{state},{},{},{},{},{scale},{q},{v},{r},{p}",
                    edge.action,
                    edge.visits,
                    edge.value().unwrap(),
                    edge.prior
                );
            }
        }
        Ok([q, v, r])
    }

    fn read(&self, trial: &Trial) -> Result<Read> {
        let mut other = std::array::from_fn(|_| trial.pilot.policy.clone());
        let plan = self.mixed.then_some(&trial.trained.plan);
        let played = trial.search.inspect(plan, |state, _, out| {
            let actions = self
                .choices(state, out)
                .map_err(|e| format!("{:?} {} state {state}: {e}", self.task, self.seed))?;
            for (policy, action) in other.iter_mut().zip(actions) {
                policy[state] = Some(action);
            }
            Ok(())
        })?;
        if !self.mixed {
            assert_eq!(played, trial.pilot);
        }
        Ok(Read { played, other })
    }
}

fn record(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let trial = Trial::new(task, seed, trust)?;
    let trace = !smoke && task == Task::Cliff && CLIFF.contains(&seed);
    let read = |mixed| {
        Arm {
            task,
            seed,
            mixed,
            trace,
        }
        .read(&trial)
    };
    let a = read(false)?;
    let m = read(true)?;
    let mut scores = Vec::new();
    let mut actions = Vec::new();
    for arm in [&a, &m] {
        for policy in arm.other.iter().chain([&arm.played.policy]) {
            scores.push(score(&trial.truth, policy)?);
            actions.push(moves(policy)?);
        }
    }
    if smoke {
        if task == Task::Cliff && seed == 31_844_001 {
            assert!(scores[3] - scores[0] > 50.);
            assert!(scores[7] - scores[4] > 50.);
        }
        return Ok(());
    }
    println!(
        "read,{task:?},{seed},{trust},{},{},{},{},{},{}",
        trial.draws,
        trial.pilot.work.initial_rows,
        a.played.work.recurrent_rows,
        m.played.work.recurrent_rows,
        super::fields(scores.into_iter()),
        actions.join(",")
    );
    Ok(())
}

fn panel(first: u64) -> Result<()> {
    println!(concat!(
        "\nread,task,seed,trust,draws,roots,a_rows,m_rows,",
        "AQ,AV,AR,AP,MQ,MV,MR,MP,pAQ,pAV,pAR,pAP,pMQ,pMV,pMR,pMP\n",
        "choice,seed,rule,state,action,visits,value,prior,scale,Q,V,R,P"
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
fn prior_and_leader_checks_recover_the_played_score() -> Result<()> {
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in CLIFF {
            record(task, seed, trust, true)?;
        }
    }
    Ok(())
}

#[test]
#[ignore]
fn original() -> Result<()> {
    for first in [31_834_000, 31_835_000, 31_843_000, 31_844_000] {
        panel(first)?;
    }
    Ok(())
}

#[test]
#[ignore]
fn fresh_a() -> Result<()> {
    panel(31_845_000)
}

#[test]
#[ignore]
fn fresh_b() -> Result<()> {
    panel(31_846_000)
}
