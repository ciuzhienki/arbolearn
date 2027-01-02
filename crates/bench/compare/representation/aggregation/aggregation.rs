//! Learn a partition without labels, plan once per cluster, then act by table lookup.
use arbolearn::{
    learning::KMeans,
    rl::{
        Decision, Discrete, End, Env, EnvExt, Runner, Transition, evaluate,
        mdp::{Empirical, Mdp},
        planning::{FiniteModel, Measured, Planner},
        reanalyze,
    },
    rng::Rng,
    search::Noise,
};
use arbolearn_envs::{CartPole, Error, Pendulum};
use std::num::NonZeroUsize;

mod bellman;
mod budget;
mod crossfit;
mod packets;
mod prediction;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[path = "../observation.rs"]
mod observation;
use observation::{Features, Frame, View, pendulum, pole};
type Row = Transition<Frame, usize>;
const GAMMA: f64 = 0.97;
const VISITS: usize = 1024;
const STARTS: usize = 32;

// Preserve the rounding order of the first two archived experiments.
fn standardize(rows: &[Features]) -> impl Fn(Features) -> Features + use<> {
    let n = rows.len() as f64;
    let mut mean = [0.; 4];
    let mut var = [0.; 4];
    for row in rows {
        for (m, x) in mean.iter_mut().zip(row) {
            *m += x / n;
        }
    }
    for row in rows {
        for ((v, x), m) in var.iter_mut().zip(row).zip(mean) {
            *v += (x - m).powi(2) / n;
        }
    }
    let sd = var.map(f64::sqrt);
    move |mut point| {
        for ((x, m), s) in point.iter_mut().zip(mean).zip(sd) {
            *x = if s > 0. { (*x - m) / s } else { 0. };
        }
        point
    }
}

// Restrict every policy to observed actions. Only a true terminal gets its own ID.
fn aggregate(
    train: &[Row],
    k: usize,
    width: usize,
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<Empirical> {
    let mut roots = (0..=k).map(|s| Discrete::new(s, [])).collect::<Vec<_>>();
    let mut states = Vec::with_capacity(train.len());
    for row in train {
        let s = id(row.observation)?;
        let root = roots.get_mut(s).ok_or("missing cluster")?;
        if !root.actions.contains(&row.action) {
            root.actions.push(row.action);
        }
        states.push(s);
    }
    for root in roots.iter_mut().take(k) {
        if root.actions.is_empty() {
            return Err("empty cluster".into());
        }
        root.actions.sort_unstable();
    }
    let at = |s: usize| roots.get(s).cloned().ok_or("missing cluster");
    let mut data = Empirical::new(k + 1, width)?;
    for (&row, s) in train.iter().zip(states) {
        let next = at(if row.next.end == End::Terminated {
            k
        } else {
            id(row.next.observation)?
        })?;
        data.observe(&Transition {
            observation: at(s)?,
            action: row.action,
            info: (),
            next: row.next.map_observation(|_| next),
        })?;
    }
    Ok(data)
}

struct Actions {
    direct: usize,
    search: usize,
    solved: usize,
    direct_gap: f64,
    search_gap: f64,
}

struct Table {
    rows: Vec<Actions>,
    pairs: usize,
    minimum: u64,
    requests: usize,
    sweeps: usize,
}

fn prepared(graph: &Mdp, visits: usize) -> Result<Planner<Measured<FiniteModel>, usize>> {
    let warm = graph.value_iteration(GAMMA, 0., 3)?;
    let model = FiniteModel::new(graph, GAMMA, Some(&warm.values))?;
    let mut planner = Planner::new(Measured::new(model), visits.try_into()?);
    planner.config.search_single_action = true;
    planner.spec.noise = Noise::Zero;
    Ok(planner)
}

fn plan(data: &Empirical, k: usize, seed: u64) -> Result<Table> {
    let graph = data.snapshot(0)?;
    let mut roots = Vec::new();
    let mut pairs = 0;
    let mut minimum = u64::MAX;
    for s in 0..k {
        let legal = graph.legal(s).ok_or("missing state")?;
        for &a in legal {
            pairs += 1;
            minimum = minimum.min(data.visits(s, a));
        }
        roots.push(Discrete::new(s, legal));
    }
    let mut planner = prepared(&graph, VISITS / k)?;
    let inputs = || roots.iter().map(move |o| (seed + 10 + o.state as u64, o));
    let direct = reanalyze(&mut planner.one_step(), inputs())?;
    assert_eq!(planner.evaluator.take_counts().recurrent_rows, pairs);
    let search = reanalyze(&mut planner.recurrent(), inputs())?;
    let calls = planner.evaluator.counts();
    assert_eq!(calls.initial_rows, k);

    // Only this diagnostic reference sees the converged values.
    let exact = graph.value_iteration(GAMMA, 1e-9, 1024)?;
    assert!(exact.residual <= 1e-9);
    let mut rows = Vec::with_capacity(k);
    for (s, (one, tree)) in direct.into_iter().zip(search).enumerate() {
        let solved = exact.actions.get(s).copied().flatten().ok_or("no action")?;
        let q = |a| graph.action_value(s, a, GAMMA, &exact.values);
        let best = q(solved)?;
        rows.push(Actions {
            direct: one.action,
            search: tree.action,
            solved,
            direct_gap: best - q(one.action)?,
            search_gap: best - q(tree.action)?,
        });
    }
    Ok(Table {
        rows,
        pairs,
        minimum,
        requests: calls.recurrent_rows,
        sweeps: exact.sweeps,
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Study {
    Original,
    Budgets,
    Packets,
    PacketReadout,
    PacketFork(&'static str),
    PacketValidation(&'static str),
    Crossfit,
    Prediction,
    Bellman,
}

fn panel(
    task: &str,
    base: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    width: usize,
    limit: usize,
    study: Study,
) -> Result<()> {
    let cap = NonZeroUsize::new(limit).ok_or("empty task")?;
    let readout = matches!(
        study,
        Study::PacketReadout | Study::PacketFork(_) | Study::PacketValidation(_)
    );
    let fixed_size = readout || matches!(study, Study::Budgets | Study::Packets);
    let sizes: &[usize] = if fixed_size { &[budget::K] } else { &[8, 32] };
    let uniform =
        |_: &Frame, rng: &mut Rng| rng.index(width).map(Decision::new).ok_or("no actions");
    let collect = |seed, n| -> Result<Vec<Row>> {
        let mut runner = Runner::new(env.clone(), seed).with_time_limit(cap);
        let mut random = uniform;
        (0..n).map(|_| Ok(runner.step(&mut random)?)).collect()
    };
    for b in 0..8 {
        let seed = base + 100 * b;
        let train = collect(seed, 4096)?;
        if study == Study::Crossfit {
            crossfit::block(task, b, seed, env.clone(), width, limit, &train)?;
            continue;
        }
        let diagnostic = if readout {
            Vec::new()
        } else {
            collect(seed + 1, 1024)?
        };
        if matches!(study, Study::Prediction | Study::Bellman) {
            prediction::block(
                &format!("{task},{b}"),
                seed,
                env.clone(),
                width,
                limit,
                (&train, &diagnostic),
                study == Study::Bellman,
            )?;
            continue;
        }
        let validation = if let Study::PacketValidation(panel) = study {
            Some((
                panel,
                [collect(seed + 75, 4096)?, collect(seed + 76, 4096)?],
            ))
        } else {
            None
        };
        let mut control = uniform;
        let random = (!fixed_size)
            .then(|| evaluate(env.clone(), &mut control, seed + 3, STARTS, limit))
            .transpose()?;
        for view in [View::Position, View::History, View::Full] {
            let mut x = train
                .iter()
                .map(|r| view.project(r.observation))
                .collect::<Vec<_>>();
            let scale = standardize(&x);
            for point in &mut x {
                *point = scale(*point);
            }
            for &k in sizes {
                let centers = KMeans::fit(&x, k, &mut Rng::new(seed + 2))?;
                let assign = |f| centers.predict(scale(view.project(f)));
                let id = |f| Ok(assign(f)?.0);
                let data = aggregate(&train, k, width, id)?;
                if fixed_size {
                    let mut label = format!("{task},{b},{view:?}");
                    if let Some((panel, held)) = &validation {
                        packets::validation::run(
                            &format!("{panel},{label}"),
                            seed,
                            env.clone(),
                            limit,
                            &data,
                            [&train, &held[0], &held[1]],
                            id,
                        )?;
                        continue;
                    }
                    let measure = match study {
                        Study::Packets => packets::run,
                        Study::PacketReadout => packets::readout::run,
                        Study::PacketFork(panel) => {
                            label = format!("{panel},{label}");
                            packets::readout::fork
                        }
                        _ => budget::run,
                    };
                    measure(
                        &label,
                        seed,
                        env.clone(),
                        limit,
                        &data,
                        if readout { &train } else { &diagnostic },
                        id,
                    )?;
                    continue;
                }
                let random = random
                    .as_ref()
                    .ok_or("missing uniform control")?
                    .mean_reward();
                let table = plan(&data, k, seed)?;
                let at = |s: usize| table.rows.get(s).ok_or("missing decision");
                let score = |pick: fn(&Actions) -> usize| {
                    let mut policy = |f: &Frame, _: &mut Rng| -> Result<Decision<usize>> {
                        Ok(Decision::new(pick(at(assign(*f)?.0)?)))
                    };
                    evaluate(env.clone(), &mut policy, seed + 3, STARTS, limit)
                };
                let direct = score(|row| row.direct)?;
                let tree = score(|row| row.search)?;
                let solved = score(|row| row.solved)?;
                let delta = tree.paired_rewards(&direct)?;
                let (trial, worst) = tree
                    .episodes()
                    .iter()
                    .zip(direct.episodes())
                    .map(|(a, b)| a.reward - b.reward)
                    .enumerate()
                    .min_by(|a, b| a.1.total_cmp(&b.1))
                    .ok_or("empty evaluation")?;
                let (mut distance, mut gap, mut tree_gap) = (0., 0., 0.);
                for row in &diagnostic {
                    let (s, d) = assign(row.observation)?;
                    let action = at(s)?;
                    distance += d;
                    gap += action.direct_gap;
                    tree_gap += action.search_gap;
                }
                let n = diagnostic.len() as f64;
                println!(
                    "{task},{b},{view:?},{k},{},{},{},{},{},{},{},{},{random},{},{},{},{},{},{},{},{},{trial},{worst}",
                    distance / n,
                    table.pairs,
                    table.minimum,
                    data.outcome_count(),
                    table.sweeps,
                    table.requests,
                    gap / n,
                    tree_gap / n,
                    direct.mean_reward(),
                    tree.mean_reward(),
                    solved.mean_reward(),
                    direct.truncated(),
                    tree.truncated(),
                    solved.truncated(),
                    delta.higher,
                    delta.lower
                );
            }
        }
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (study, base, header) = match (args.next().as_deref(), args.next()) {
        (None, None) => (
            Study::Original,
            32_000_000,
            "task,block,view,k,distance,pairs,minimum,outcomes,sweeps,requests,direct_gap,search_gap,random,direct,search,solved,direct_limit,search_limit,solved_limit,wins,losses,worst_index,worst_delta",
        ),
        (Some("--budgets"), None) => (Study::Budgets, 33_000_000, budget::HEADER),
        (Some("--packets"), None) => (Study::Packets, 48_000_000, packets::HEADER),
        (Some("--packets-repeat"), None) => (Study::Packets, 49_000_000, packets::HEADER),
        (Some("--packet-readout"), None) => (Study::PacketReadout, 48_000_000, packets::readout::HEADER),
        (Some("--packet-readout-repeat"), None) => (Study::PacketReadout, 49_000_000, packets::readout::HEADER),
        (Some(flag @ ("--packet-fork" | "--packet-validation")), None) => {
            let study = if flag == "--packet-fork" {
                println!("{}", packets::readout::FORK_HEADER);
                Study::PacketFork as fn(&'static str) -> Study
            } else {
                println!("{}", packets::validation::HEADER);
                Study::PacketValidation
            };
            panels(study("confirmation"), 48_000_000)?;
            panels(study("holdout"), 49_000_000)?;
            if std::io::stdin().read_line(&mut String::new())? != 0 {
                return Err("extra policy rows".into());
            }
            return Ok(());
        }
        (Some("--crossfit"), None) => (Study::Crossfit, 34_000_000, crossfit::HEADER),
        (Some("--prediction"), None) => (Study::Prediction, 35_000_000, prediction::HEADER),
        (Some("--bellman"), None) => (Study::Bellman, 35_000_000, bellman::HEADER),
        _ => return Err("usage: aggregation [--budgets|--packets|--packets-repeat|--packet-readout|--packet-readout-repeat|--packet-fork|--packet-validation|--crossfit|--prediction|--bellman]".into()),
    };
    println!("{header}");
    panels(study, base)
}

fn panels(study: Study, base: u64) -> Result<()> {
    let cart = CartPole::default().with_memory(None, |p, _, obs| pole(p, obs.state));
    panel("cart", base, cart, 2, CartPole::LIMIT, study)?;
    let swing = Pendulum::default()
        .map_action(|a: &usize| [2. * (*a as f32 - 1.)])
        .with_memory(None, |p, _, obs| pendulum(p, obs));
    panel("pendulum", base + 10_000, swing, 3, Pendulum::LIMIT, study)
}

#[test]
fn a_time_limit_keeps_the_continuation_of_the_last_cluster() -> Result<()> {
    use arbolearn::rl::Step;
    let observation = pole(&mut None, [0.; 4]);
    let row = |action, next| Transition {
        observation,
        action,
        info: (),
        next,
    };
    let terminal = row(0, Step::terminal(observation, 1.));
    let timed = row(
        1,
        Step {
            end: End::Truncated,
            ..Step::new(observation, 1.)
        },
    );
    let graph = aggregate(&[terminal, timed], 1, 2, |_| Ok(0))?.snapshot(0)?;
    assert_eq!(graph.action_value(0, 0, 0.5, &[7., 0.])?, 1.);
    assert_eq!(graph.action_value(0, 1, 0.5, &[7., 0.])?, 4.5);
    Ok(())
}

#[test]
fn zero_distance_at_reset_can_hide_opposite_first_actions() -> Result<()> {
    let mut rng = Rng::new(0);
    for omega in [-5.2, 5.2] {
        for first in [0, 1] {
            for second in [0, 1] {
                for third in [0, 1] {
                    let mut task = CartPole::default();
                    let state = task.reset_to([0., 0., 0., omega])?.state;
                    let frame = pole(&mut None, state);
                    assert_eq!(View::Position.project(frame), [0.; 4]);
                    assert_eq!(View::History.project(frame), [0.; 4]);
                    let mut reward = 0.;
                    for a in [first, second, third] {
                        let step = task.step(&a, &mut rng)?;
                        reward += step.reward;
                        if step.end.done() {
                            break;
                        }
                    }
                    assert_eq!(reward, 2. + f64::from(first == usize::from(omega > 0.)));
                }
            }
        }
    }
    Ok(())
}

#[test]
fn displacements_reveal_different_velocity_times() -> Result<()> {
    let mut rng = Rng::new(32_020_000);
    let mut cart = CartPole::default().with_memory(None, |p, _, obs| pole(p, obs.state));
    let first = cart.reset(&mut rng)?;
    assert_eq!(first.delta, [0.; 2]);
    let next = cart.step(&1, &mut rng)?.observation;
    for ((dx, old), new) in next
        .delta
        .into_iter()
        .zip(first.velocity)
        .zip(next.velocity)
    {
        assert!((dx - 0.02 * old).abs() < 1e-7);
        assert!((dx - 0.02 * new).abs() > 1e-4);
    }

    let mut swing = Pendulum::default().with_memory(None, |p, _, obs| pendulum(p, obs));
    for _ in 0..2 {
        let initial = swing.reset(&mut rng)?;
        assert_eq!(initial.delta, [0.; 2]);
        for _ in 0..Pendulum::LIMIT {
            let frame = swing.step(&[2.], &mut rng)?.observation;
            let [angle, _] = frame.delta;
            let [speed, _] = frame.velocity;
            assert!((angle - 0.05 * speed).abs() < 2e-7);
        }
    }
    Ok(())
}
