//! Shared task contracts and independent evaluation for tabular experiments.
use arbolearn::{
    rl::{
        Discrete, End, Env, Episode, EpisodeStart, PairedEpisodes, Policy, Transition,
        control::QTable, mdp::Mdp,
    },
    rng::Rng,
    root::Rule,
};
use arbolearn_envs::{CliffWalking, FrozenLake};

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
pub type Obs = Discrete<usize, usize>;
pub type Row = Transition<Obs, usize>;
pub type Table = QTable<usize, usize>;

pub const HORIZON: usize = 100;
pub const GAMMA: f64 = 0.97;
const TEST: usize = 128;

pub trait Grid:
    Env<Observation = Obs, Action = usize, Reward = f64, Error = arbolearn_envs::Error> + Clone
{
    fn dynamics(&self) -> Result<Mdp>;
    fn success(&self, end: &Episode) -> bool;
}

impl Grid for FrozenLake {
    fn dynamics(&self) -> Result<Mdp> {
        Ok(self.model()?)
    }
    fn success(&self, end: &Episode) -> bool {
        end.reward > 0.
    }
}

impl Grid for CliffWalking {
    fn dynamics(&self) -> Result<Mdp> {
        Ok(self.model()?)
    }
    fn success(&self, end: &Episode) -> bool {
        end.end == End::Terminated
    }
}

pub fn rollout(task: &impl Grid, model: &Table, start: &EpisodeStart) -> Result<Episode> {
    Ok(start.evaluate(task.clone(), &mut model.policy(Rule::Argmax), HORIZON)?)
}

// Grid snapshots clone independently. Both greedy policies keep their own action streams.
pub(super) fn paired(
    task: &impl Grid,
    left: &Table,
    right: &Table,
    start: &EpisodeStart,
) -> Result<PairedEpisodes> {
    Ok(start.paired(
        task.clone(),
        &mut left.policy(Rule::Argmax),
        &mut right.policy(Rule::Argmax),
        HORIZON,
    )?)
}

pub fn test(task: &impl Grid, model: &Table, seed: u64) -> Result<(f64, f64)> {
    let [result] = holdout(task, seed, |start| Ok([rollout(task, model, start)?]))?;
    Ok(result)
}

// Accumulate each controller in the same start order, even when the
// simulator can share the beginning of a pair of trajectories.
pub fn holdout<const N: usize>(
    task: &impl Grid,
    seed: u64,
    mut play: impl FnMut(&EpisodeStart) -> Result<[Episode; N]>,
) -> Result<[(f64, f64); N]> {
    let mut totals = [(0_usize, 0.); N];
    for start in EpisodeStart::sequence(seed).take(TEST) {
        for ((wins, reward), row) in totals.iter_mut().zip(play(&start)?) {
            *wins += usize::from(task.success(&row));
            *reward += row.reward;
        }
    }
    Ok(totals.map(|(wins, reward)| (wins as f64 / TEST as f64, reward / TEST as f64)))
}

pub fn score(task: &impl Grid, ep: &Episode) -> f64 {
    if task.success(ep) {
        1. - 0.5 * ep.steps as f64 / HORIZON as f64
    } else {
        0.
    }
}

pub fn actions(views: &[Obs], table: &Table) -> Result<Vec<Option<usize>>> {
    let mut policy = table.policy(Rule::Argmax);
    let mut rng = Rng::new(0);
    views
        .iter()
        .map(|o| {
            if o.actions.is_empty() {
                Ok(None)
            } else {
                Ok(Some(policy.act(o, &mut rng)?.action))
            }
        })
        .collect()
}
