//! Historical screen for switching between two MCTS policies under uncertain dynamics.
//! See docs/performance/budget/paired-guard/protocol.md.

// Import the exact original stream generation and search schedules. Other
// diagnostics attached to these private example modules are not needed here.
#[allow(dead_code)]
#[path = "../../../examples/budget/audit.rs"]
mod audit;
#[path = "paired_guard/filter.rs"]
mod filter;
#[allow(dead_code)]
#[path = "../../../examples/budget/tasks.rs"]
mod tasks;
#[cfg(test)]
#[path = "paired_guard/tests.rs"]
mod tests;

use arbolearn::{rl::mdp::Mdp, root::masked_argmax};
use filter::{Checks, Work};
use std::{collections::BTreeMap, fmt::Write};
use tasks::{Counts, GAMMA, Task};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Policy = Vec<Option<usize>>;
const STEPS: usize = 512;
const EPS: f64 = 1e-9;
const READS: [u32; 5] = [8, 16, 32, 64, 128];
const TASKS: [Task; 3] = [Task::Lake, Task::Cliff, Task::Contracts];

fn winner(values: &[f64]) -> Result<(usize, f64)> {
    Ok(masked_argmax(values, None, None)?)
}

fn encode(policy: &Policy) -> Result<String> {
    policy
        .iter()
        .map(|a| {
            Ok(match a {
                None => 'x',
                Some(i) => char::from_digit(u32::try_from(*i)?, 10).ok_or("bad action")?,
            })
        })
        .collect()
}

fn decode(text: &str) -> Result<Policy> {
    text.bytes()
        .map(|c| match c {
            b'x' => Ok(None),
            b'0'..=b'9' => Ok(Some(usize::from(c - b'0'))),
            _ => Err("bad policy".into()),
        })
        .collect()
}

struct Pair {
    source: &'static str,
    rows: [usize; 2],
    short: Policy,
    long: Policy,
    critic: Work,
}

impl Pair {
    // The historical input deliberately has no ground-truth score columns.
    fn read(line: &str, task: Task, seed: u64, source: &'static str, other: &Mdp) -> Result<Self> {
        let fields: Vec<_> = line.split(',').collect();
        let &[name, id, model, rows8, rows128, short, long] = fields.as_slice() else {
            return Err("unexpected input columns".into());
        };
        if name != format!("{task:?}") || id != seed.to_string() || source != model {
            return Err("wrong task, fit or model order".into());
        }
        let mut critic = Work::default();
        critic.solve(other)?;
        Ok(Self {
            source,
            rows: [rows8.parse()?, rows128.parse()?],
            short: decode(short)?,
            long: decode(long)?,
            critic,
        })
    }

    fn check(&self, ab: &Mdp, roots: usize) -> Result<()> {
        ab.policy_union(&[&self.short, &self.long])?;
        for (rows, budget) in self.rows.into_iter().zip([8, 128]) {
            if !(roots..=roots * budget).contains(&rows) {
                return Err("impossible recurrent rows".into());
            }
        }
        Ok(())
    }
}

struct Record {
    search: Pair,
    checks: Checks,
}

fn run(task: Task, seed: u64, trust: f64, input: [&str; 2]) -> Result<()> {
    let mut scenario = task.scenario(seed)?;
    let a = scenario.observe()?;
    let b = scenario.observe()?;
    let draws = a.draws + b.draws;
    assert_eq!(a.slots.len(), b.slots.len());
    let ab = scenario.model(&Counts {
        slots: a.slots.iter().zip(&b.slots).map(|(x, y)| x + y).collect(),
        per_row: a.per_row + b.per_row,
        draws,
    })?;
    let (ma, mb) = (scenario.model(&a)?, scenario.model(&b)?);
    let [first, second] = input;
    let left = Pair::read(first, task, seed, "A", &mb)?;
    let right = Pair::read(second, task, seed, "B", &ma)?;

    let mut solve = Work::default();
    let one = solve.solve(&ab)?;
    let mut prior = Work::default();
    prior.charge(&ab, 1)?;
    let mut logits = tasks::forecasts(&ab, &one.values)?;
    tasks::standardize(&mut logits);
    let priors = tasks::priors(&logits, ab.actions(), trust);
    let [short, long] = audit::freeze(&ab, &one.values, &priors, [8, 128])?;
    let roots = short.work.initial_rows;
    assert_eq!(roots, long.work.initial_rows);
    let fresh = Pair {
        source: "AB",
        rows: [short.work.recurrent_rows, long.work.recurrent_rows],
        short: short.policy,
        long: long.policy,
        critic: Work::default(),
    };
    let mut records = Vec::new();
    for search in [left, right, fresh] {
        search.check(&ab, roots)?;
        let checks = filter::compare([&ma, &mb], &ab, &search.short, &search.long)?;
        records.push(Record { search, checks });
    }

    // Every decision is frozen before looking up any true score.
    let mut scores = BTreeMap::new();
    for Record { search, checks } in records {
        let [small, large] = search.rows;
        let mut line = format!(
            "{},{task:?},{seed},{},{draws},{roots},{small},{large},{},{}",
            seed / 1000,
            search.source,
            checks.changed,
            checks.error
        );
        let [common, pair, robust] = &checks.guards;
        for work in [
            solve,
            prior,
            search.critic,
            common.work,
            pair.work,
            robust.work,
        ] {
            write!(line, ",{},{}", work.rows, work.slots)?;
        }
        for policy in [
            &search.short,
            &search.long,
            &one.actions,
            &common.policy,
            &pair.policy,
            &robust.policy,
        ] {
            let moves = encode(policy)?;
            let j = if let Some(&score) = scores.get(&moves) {
                score
            } else {
                let v = scenario.task.evaluate_policy(policy, GAMMA, STEPS)?;
                let score = *v.get(scenario.task.start()).ok_or("missing reset")?;
                scores.insert(moves.clone(), score);
                score
            };
            write!(line, ",{j},{moves}")?;
        }
        println!("{line}");
    }
    Ok(())
}

fn main() -> Result<()> {
    let path = std::env::args_os()
        .nth(1)
        .ok_or("expected paired-input.csv")?;
    let text = std::fs::read_to_string(path)?;
    let mut lines = text.lines();
    if lines.next() != Some("task,seed,source,rows8,rows128,short,long") {
        return Err("bad input header".into());
    }
    println!(concat!(
        "panel,task,seed,source,draws,roots,rows8,rows128,changed,proof_error,",
        "solve_rows,solve_slots,prior_rows,prior_slots,critic_rows,critic_slots,",
        "pooled_rows,pooled_slots,pair_rows,pair_slots,robust_rows,robust_slots,",
        "short_j,short_moves,long_j,long_moves,one_j,one_moves,",
        "pooled_j,pooled_moves,pair_j,pair_moves,robust_j,robust_moves"
    ));
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for start in [9_300_000, 9_301_000] {
            for seed in start..start + 256 {
                let a = lines.next().ok_or("missing A record")?;
                let b = lines.next().ok_or("missing B record")?;
                run(task, seed, trust, [a, b]).map_err(|e| format!("{task:?} seed {seed}: {e}"))?;
            }
        }
    }
    if lines.next().is_some() {
        return Err("extra input".into());
    }
    Ok(())
}
