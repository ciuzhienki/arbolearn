//! Verify frozen action rankings and compare two schedules using the public planner.

#[path = "../../../../../validation/examples/common/inventory.rs"]
mod inventory;

use arbolearn::{
    rl::{Discrete, Policy, mdp::Mdp},
    rng::Rng,
    root::Rule,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::{
    collections::{BTreeMap, BTreeSet},
    error::Error,
    io,
};

type Result<T> = std::result::Result<T, Box<dyn Error>>;
type Actions = Vec<Option<usize>>;
const GAMMA: f64 = 0.95;
const STEPS: usize = 256;

fn maxima(values: impl Iterator<Item = (usize, f64)> + Clone) -> usize {
    let best = values
        .clone()
        .map(|(_, v)| v)
        .fold(f64::NEG_INFINITY, f64::max);
    values
        .filter(|&(_, v)| v == best)
        .map(|(a, _)| 1 << a)
        .sum()
}

// The policy at index zero uses the unmodified network. The other four consume that network's best values at their leaves.
fn policies(
    model: &Mdp,
    rows: &mut impl Iterator<Item = io::Result<String>>,
    cliff: bool,
) -> Result<Vec<Actions>> {
    let mut choices = vec![vec![None; model.states()]; 5];
    let mut leaf = vec![0.; model.states()];
    let mut checks = Vec::new();
    let mut rng = Rng::new(0);
    for (state, value) in leaf.iter_mut().enumerate() {
        let legal = model.legal(state).ok_or("missing state")?;
        if legal.is_empty() {
            continue;
        }
        let line = rows.next().ok_or("missing scores")??;
        let mut fields = line.split_ascii_whitespace();
        assert_eq!(
            fields.next().ok_or("missing state id")?.parse::<usize>()?,
            state
        );
        let actions = fields
            .by_ref()
            .take(legal.len())
            .map(str::parse::<usize>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let q = fields
            .by_ref()
            .take(legal.len())
            .map(str::parse::<f64>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        let masks = fields
            .map(str::parse::<usize>)
            .collect::<std::result::Result<Vec<_>, _>>()?;
        assert_eq!(masks.len(), if cliff { 5 } else { 0 });
        assert!(actions.len() == legal.len() && legal.iter().all(|a| actions.contains(a)));
        *value = q.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let obs = Discrete::new(state, actions);
        let first = obs.choose_with(&q, Rule::Argmax, &mut rng)?.action;
        if cliff {
            assert_eq!(
                maxima(obs.actions.iter().copied().zip(q.into_iter())),
                masks[0]
            );
            assert_eq!(
                obs.actions.iter().find(|&&a| masks[0] & (1 << a) != 0),
                Some(&first)
            );
        }
        choices[0][state] = Some(first);
        checks.push((obs, masks));
    }
    let plans = model.countdown(GAMMA, 4, Rule::Argmax, Some(&leaf))?;
    assert_eq!(plans.len(), 4);
    for (index, mut plan) in plans.into_iter().enumerate() {
        for (obs, masks) in &checks {
            let first = plan.act(obs, &mut rng)?.action;
            if cliff {
                let mask = masks[index + 1];
                assert_eq!(maxima(plan.source.at(obs.state)?.values.into_iter()), mask);
                assert_eq!(
                    obs.actions.iter().find(|&&a| mask & (1 << a) != 0),
                    Some(&first)
                );
            }
            choices[index + 1][obs.state] = Some(first);
        }
    }
    Ok(choices)
}

fn countdown_return(model: &Mdp, choices: &[Actions], depth: usize) -> Result<f64> {
    let mut values = vec![0.; model.states()];
    let mut next = values.clone();
    for turn in (0..STEPS).rev() {
        let policy = &choices[depth - turn % depth];
        for (s, action) in policy.iter().enumerate() {
            if let Some(a) = action {
                next[s] = model.action_value(s, *a, GAMMA, &values)?;
            }
        }
        std::mem::swap(&mut values, &mut next);
    }
    Ok(values[model.start()])
}

fn main() -> Result<()> {
    let mut rows = io::stdin().lines();
    let mut groups = BTreeMap::new();
    let mut seen = BTreeSet::new();
    let mut checks = 0;
    while let Some(header) = rows.next() {
        let header = header?;
        let fields = header.split_ascii_whitespace().collect::<Vec<_>>();
        let [task, worker, fit, method, seed, start, mean] = fields[..] else {
            return Err("expected a fit header".into());
        };
        let model = match task {
            "cliff" => CliffWalking::default().model()?,
            "lake" => FrozenLake::default().model()?,
            "inventory" => inventory::model()?,
            _ => return Err("unknown task".into()),
        };
        let seed = seed.parse::<u32>()?;
        assert!((8501..=8506).contains(&seed));
        assert!(matches!(method, "dqn" | "double"));
        assert!(matches!(worker, "rust" | "jax" | "controls"));
        assert!(fit == "original" || task == "cliff" && matches!(fit, "896" | "960" | "1024"));
        let key = ([task, worker, fit, method].map(str::to_owned), seed);
        assert!(seen.insert(key), "duplicate fit {header}");
        let table = policies(&model, &mut rows, task == "cliff")?;
        let live = table[0].iter().flatten().count();
        if task == "cliff" {
            checks += live * table.len();
        }
        let fixed = |depth: usize| model.evaluate_policy(&table[depth], GAMMA, STEPS);
        let direct = fixed(0)?;
        let s = model.start();
        assert!((direct[s] - start.parse::<f64>()?).abs() < 1e-9);
        assert!((direct.iter().sum::<f64>() / live as f64 - mean.parse::<f64>()?).abs() < 1e-9);
        if fit == "original" {
            let results = [
                direct[s],
                fixed(1)?[s],
                fixed(2)?[s],
                countdown_return(&model, &table, 2)?,
                fixed(4)?[s],
                countdown_return(&model, &table, 4)?,
            ];
            groups
                .entry((task.to_owned(), worker.to_owned()))
                .or_insert_with(Vec::new)
                .push(results);
        }
    }
    assert_eq!(seen.len(), 216);
    assert_eq!(checks, 26_640);
    eprintln!("{checks} first actions and maximizing sets agree");
    assert_eq!(groups.len(), 9);
    println!("task\tworker\tdirect\tD1\tD2\tB2\tD4\tB4\thigher\tlower");
    for ((task, worker), values) in groups {
        assert_eq!(values.len(), 12);
        print!("{task}\t{worker}");
        for i in 0..6 {
            let avg = values.iter().map(|v| v[i]).sum::<f64>() / values.len() as f64;
            print!("\t{avg:.6}");
        }
        let higher = values.iter().filter(|v| v[5] - v[4] > 1e-9).count();
        let lower = values.iter().filter(|v| v[4] - v[5] > 1e-9).count();
        println!("\t{higher}\t{lower}");
    }
    Ok(())
}
