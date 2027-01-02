//! Separate streams for two fitted models, reference trajectories, calibration, and scoring.

use super::{GAMMA, LIMIT, Result};
use arbolearn::{
    rl::{
        Discrete, Transition,
        mdp::{Empirical, Mdp},
        returns::{Forecast, ReturnPlan},
    },
    rng::Rng,
    utility::Backup,
};

pub(super) type Table = Vec<Vec<f64>>;
pub(super) type Path = Vec<(Backup<f64>, usize)>;

pub(super) fn fitted(task: &Mdp, mut rng: Rng) -> Result<(Mdp, usize)> {
    let mut model = Empirical::new(task.states(), task.actions())?;
    let mut draws = 0;
    for state in 0..task.states() {
        let actions = task.legal(state).ok_or("missing state")?;
        for &action in actions {
            for _ in 0..4 {
                model.observe(&Transition {
                    observation: Discrete::new(state, actions),
                    action,
                    next: task.sample(state, action, &mut rng)?,
                    info: (),
                })?;
                draws += 1;
            }
        }
    }
    Ok((model.snapshot(task.start())?, draws))
}

// Entry t is the continuation after t decisions, including a zero tail.
pub(super) fn values(task: &Mdp) -> Result<Table> {
    let mut policy = vec![vec![0.; task.actions()]; task.states()];
    for (s, row) in policy.iter_mut().enumerate() {
        let actions = task.legal(s).ok_or("missing state")?;
        for &a in actions {
            *row.get_mut(a).ok_or("bad action")? = 1. / actions.len() as f64;
        }
    }
    (0..=LIMIT)
        .map(|t| Ok(task.evaluate_mixture(&policy, GAMMA, LIMIT - t)?))
        .collect()
}

fn draw(task: &Mdp, state: usize, rng: &mut Rng) -> Result<(Backup<f64>, usize)> {
    let actions = task.legal(state).ok_or("unknown state")?;
    let i = rng.index(actions.len()).ok_or("terminal state")?;
    let step = task.sample(state, *actions.get(i).ok_or("bad action")?, rng)?;
    Ok((step.backup(GAMMA), step.observation.state))
}

fn complete(task: &Mdp, first: (Backup<f64>, usize), mut rng: Rng) -> Result<Path> {
    let mut path = Vec::with_capacity(LIMIT);
    let (mut edge, mut state) = first;
    for t in 1..=LIMIT {
        if t == LIMIT {
            edge.discount = 0.;
        }
        path.push((edge, state));
        if edge.discount == 0. {
            break;
        }
        (edge, state) = draw(task, state, &mut rng)?;
    }
    Ok(path)
}

pub(super) fn references(task: &Mdp, n: usize, mut stream: Rng) -> Result<Vec<(f64, usize)>> {
    (0..n)
        .map(|_| {
            let mut rng = stream.fork();
            let path = complete(task, draw(task, task.start(), &mut rng)?, rng)?;
            let value = path.iter().rev().fold(0., |v, (edge, _)| edge.apply(v));
            Ok((value, path.len()))
        })
        .collect()
}

pub(super) struct Paths {
    pub real: Vec<Path>,
    pub hybrid: Vec<Path>,
}

pub(super) fn paths(task: &Mdp, model: &Mdp, n: usize, stream: Rng) -> Result<Paths> {
    let [real, hybrid] = shared_paths(task, [task, model], n, stream)?;
    Ok(Paths { real, hybrid })
}

pub(super) fn shared_paths<const N: usize>(
    task: &Mdp,
    tails: [&Mdp; N],
    n: usize,
    mut stream: Rng,
) -> Result<[Vec<Path>; N]> {
    let mut paths = std::array::from_fn(|_| Vec::with_capacity(n));
    for _ in 0..n {
        let mut rng = stream.fork();
        let first = draw(task, task.start(), &mut rng)?;
        // Pair subsequent random words too, without coupling this start to the next.
        for (set, tail) in paths.iter_mut().zip(tails) {
            set.push(complete(tail, first, rng.clone())?);
        }
    }
    Ok(paths)
}

pub(super) fn forecast(plan: &ReturnPlan, path: &Path, critic: &Table) -> Result<Forecast> {
    let mut rows = Vec::with_capacity(path.len());
    for ((edge, state), next) in path.iter().zip(critic.iter().skip(1)) {
        rows.push((*edge, *next.get(*state).ok_or("missing value")?));
    }
    assert_eq!(rows.len(), path.len());
    Ok(plan.edges(rows)?)
}
