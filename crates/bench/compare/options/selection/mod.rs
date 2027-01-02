//! Compare alternative subgoals with a fixed number of paired validation starts.

use super::{
    CORRIDOR, CliffWalking, EnvExt, FrozenLake, GAMMA, HAZARD, LIMIT, LOWER, NonZeroUsize, Result,
    Runner, Skills, Target, View, oracle, rollout,
};
use crate::VISITS;
use arbolearn::rl::{
    mdp::{Branch, Mdp},
    options::Demonstration,
    planning::{FiniteModel, Measured, Planner},
};
use arbolearn::search::Noise;
use arbolearn::{rl::Policy, root::Branch as Estimate};

const N: u64 = 16;

fn uniform(m: &Mdp) -> Result<f64> {
    let mut policy = Vec::new();
    for state in 0..m.states() {
        let legal = m.legal(state).ok_or("missing state")?;
        let mut row = vec![0.; m.actions()];
        for &a in legal {
            *row.get_mut(a).ok_or("bad slot")? = 1. / (legal.len() as f64);
        }
        policy.push(row);
    }
    m.evaluate_mixture(&policy, GAMMA, LIMIT)?
        .get(m.start())
        .copied()
        .ok_or_else(|| "bad start".into())
}

fn project_hidden(mut view: View) -> View {
    if view.state == 4 {
        view.state = 2;
    }
    view
}

// A sparse door requires leaving and returning to the same position. In
// harvest, collecting a reward repeatedly is preferable to taking the exit.
fn round_trip(harvest: bool) -> Result<Mdp> {
    let edge = |s, r| vec![Branch::new(1., s, r)];
    let stop = || edge(5, 0.);
    let mut table = vec![vec![edge(1, 0.), stop()], vec![edge(2, 0.), stop()]];
    if harvest {
        table.push(vec![edge(3, 1.), stop()]);
        table.push(vec![edge(2, 0.), stop()]);
        table.push(vec![vec![], vec![]]);
    } else {
        table.push(vec![stop(), edge(3, 0.)]);
        table.push(vec![edge(4, 0.), stop()]);
        table.push(vec![edge(5, 1.), stop()]);
    }
    table.push(vec![vec![], vec![]]);
    Ok(Mdp::new(0, table)?)
}

fn collect<P: Policy<View, Action = usize>>(
    task: &impl Target,
    first: u64,
    project: fn(View) -> View,
    base: f64,
    mut policy: P,
) -> Result<Vec<Demonstration<usize>>>
where
    P::Error: std::fmt::Debug,
{
    let bound = NonZeroUsize::new(LIMIT).ok_or("limit")?;
    let mut demos = Vec::new();
    let mut rows = Vec::new();
    for seed in first..first + N {
        rows.clear();
        let mut env = Runner::new(task.clone(), seed).with_time_limit(bound);
        loop {
            let row = env.step(&mut policy).map_err(|e| format!("{e:?}"))?;
            let done = row.next.end.done();
            rows.push(row);
            if done {
                break;
            }
        }
        let mut example = Demonstration::from_rows(&rows, GAMMA, base, 0.)?;
        for (state, _) in &mut example.steps {
            *state = project(View::new(*state, [])).state;
        }
        example.end = project(View::new(example.end, [])).state;
        demos.push(example);
    }
    Ok(demos)
}

fn labels(library: &Skills<usize>, n: usize) -> Result<String> {
    let skill = library.entries().first();
    let mut labels = String::new();
    for state in 0..n {
        let mut c = 'x';
        if let Some(s) = skill {
            if s.goals.contains(&state) {
                c = 'g';
            } else if let Some(cmd) = s.policy.get(&state) {
                let offset = if s.starts.contains(&state) { 4 } else { 0 };
                c = char::from_digit((cmd + offset) as u32, 10).ok_or("invalid command")?;
            }
        }
        labels.push(c);
    }
    Ok(labels)
}

fn paired(
    task: &impl Target,
    library: &Skills<usize>,
    seeds: &[u64],
    gains: &mut [f64],
) -> Result<usize> {
    assert_eq!(seeds.len(), gains.len());
    assert_eq!(library.entries().len(), 1);
    let empty = Skills::discover(&[], [])?;
    let mut steps = 0;
    for (&seed, gain) in seeds.iter().zip(gains) {
        let control = rollout(task, &empty, None, seed)?;
        let treatment = rollout(task, library, Some(4), seed)?;
        *gain = treatment.value - control.value;
        steps += treatment.steps + control.steps;
    }
    Ok(steps)
}

// Replay the original full validation and the assigned half only after
// freezing the winner. Neither replay can affect discovery.
fn baseline(
    task: &impl Target,
    library: &Skills<usize>,
    seeds: &[u64],
    half: Option<bool>,
    audit: &oracle::Audit,
    width: usize,
) -> Result<String> {
    if library.entries().is_empty() {
        return Ok("-,,,,0,".into());
    }
    let mut gains = vec![0.; seeds.len()];
    let (left, right) = seeds.split_at(seeds.len() / 2);
    let (a, b) = gains.split_at_mut(left.len());
    let (x, y) = (
        paired(task, library, left, a)?,
        paired(task, library, right, b)?,
    );
    let chosen = library.validated(|_| -> Result<_> { Ok(gains.iter().copied()) })?;
    let full = Estimate::from_returns((), &gains)?.value;
    assert_eq!(chosen.entries().is_empty(), full <= 0.);
    let (first, second) = gains.split_at(gains.len() / 2);
    let (assigned, cost) = match half {
        Some(true) => (
            Estimate::from_returns((), first)?.value.to_string(),
            x.to_string(),
        ),
        Some(false) => (
            Estimate::from_returns((), second)?.value.to_string(),
            y.to_string(),
        ),
        None => (String::new(), String::new()),
    };
    let j = audit.value(Some(&chosen))?;
    Ok(format!(
        "{},{full},{assigned},{j},{},{cost}",
        labels(library, width)?,
        x + y
    ))
}

fn task(
    name: &str,
    source: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    blocks: std::ops::RangeInclusive<u64>,
) -> Result<()> {
    let base = uniform(model)?;
    let critic = model.value_iteration(GAMMA, 1e-9, 2048)?;
    let graph = FiniteModel::new(model, GAMMA, Some(&critic.values))?.center_chance()?;
    let task = source.clone().map_observation(project);
    for block in blocks {
        let first = block * 100_000;
        for teach in ["tree", "one"] {
            let mut planner = Planner::new(Measured::new(&graph), VISITS);
            planner.spec.noise = Noise::Zero;
            let demos = if teach == "tree" {
                collect(source, first, project, base, planner.recurrent())?
            } else {
                collect(source, first, project, base, planner.one_step())?
            };
            let mut seeds: Vec<_> = (first + 10_000..first + 10_256).collect();
            if block % 2 == 0 {
                seeds.rotate_left(128);
            }
            let original = Skills::discover(&demos, [4])?;
            let mut alternative = None;
            let mut pairs = 0;
            let mut work = 0;
            let winner = Skills::discover_validated(
                &demos,
                &[4],
                &seeds,
                |library, batch, gains| -> Result<()> {
                    if library.entries() != original.entries() {
                        assert!(alternative.replace(library.clone()).is_none());
                    }
                    work += paired(&task, library, batch, gains)?;
                    pairs += batch.len();
                    Ok(())
                },
            )?;

            let audit = oracle::Audit::new(model.clone(), project);
            let j = audit.value(Some(&winner))?;
            let pick = if winner.entries().is_empty() {
                "u"
            } else if winner.entries() == original.entries() {
                "o"
            } else {
                assert_eq!(
                    Some(winner.entries()),
                    alternative.as_ref().map(Skills::entries)
                );
                "k"
            };
            let split = alternative.is_some() && !original.entries().is_empty();
            let o = baseline(
                &task,
                &original,
                &seeds,
                split.then_some(true),
                &audit,
                model.states(),
            )?;
            let k = match alternative {
                Some(k) => baseline(
                    &task,
                    &k,
                    &seeds,
                    split.then_some(false),
                    &audit,
                    model.states(),
                )?,
                None => "=,,,,,".to_string(),
            };
            let n = planner.evaluator.counts();
            println!(
                "{name},{block},{teach},{},{},{o},{k},{pick},{j},{pairs},{work}",
                n.initial_rows, n.recurrent_rows,
            );
        }
    }
    Ok(())
}

fn panel(blocks: std::ops::RangeInclusive<u64>) -> Result<()> {
    println!(
        "\ntask,block,teacher,steps,rows,o,o_full,o_half,o_j,o_work,o_cost,k,k_full,k_half,k_j,k_work,k_cost,pick,j,pairs,work"
    );
    let identity = std::convert::identity;
    for (name, source) in [
        ("dry-standard", FrozenLake::dry()),
        ("slippery-standard", FrozenLake::default()),
        ("slippery-large", FrozenLake::large()),
        (
            "moderate-open",
            FrozenLake::new(&[CORRIDOR, LOWER], 0.9, LIMIT)?,
        ),
        (
            "moderate-middle",
            FrozenLake::new(&[HAZARD, LOWER], 0.9, LIMIT)?,
        ),
    ] {
        task(name, &source, &source.model()?, identity, blocks.clone())?;
    }
    for (name, source) in [
        ("dry-cliff", CliffWalking::default()),
        ("slippery-cliff", CliffWalking::slippery()),
    ] {
        task(name, &source, &source.model()?, identity, blocks.clone())?;
    }
    let key = round_trip(false)?;
    task("key-visible", &key, &key, identity, blocks.clone())?;
    task("key-hidden", &key, &key, project_hidden, blocks.clone())?;
    let harvest = round_trip(true)?;
    task("harvest", &harvest, &harvest, identity, blocks)?;
    Ok(())
}

#[test]
#[ignore = "independent smoke"]
fn smoke() -> Result<()> {
    panel(439..=439)
}
#[test]
#[ignore = "first paired competition"]
fn first() -> Result<()> {
    panel(301..=364)
}
#[test]
#[ignore = "repeat without changes"]
fn second() -> Result<()> {
    panel(365..=428)
}

mod work;
