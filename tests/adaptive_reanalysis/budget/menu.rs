//! Compare whole policies, their combined support and an unconstrained planner.
//! Read every decision from the fitted model before replaying it in the real task.
use super::{CAP, GAMMA, Mdp, READS, Result, TASKS, Task, Trial, audit};
use arbolearn::{
    rl::{
        Discrete, Policy,
        control::{ActionProbability, ValuePolicy},
        mdp::Lookahead,
        planning::{FiniteModel, Measured},
    },
    rng::Rng,
    root::Rule,
};

type Rows = Vec<Vec<f64>>;
type Choices = [Rows; 2];
type Obs = Discrete<usize, usize>;
const TOL: f64 = 1e-9;

// Use the same fitted model for two independent searches per decision state.
fn freeze(trial: &Trial) -> Result<Choices> {
    let task = &trial.fitted;
    let mut model = Measured::new(FiniteModel::with_policy(
        task,
        GAMMA,
        &trial.critic,
        &trial.priors(1.),
    )?);
    let mut visits = |budget| -> Result<Rows> {
        let mut rows = vec![vec![0.; task.actions()]; task.states()];
        let frozen = audit::search(task, &mut model, budget, |s, _, tree| {
            let row = rows.get_mut(s).ok_or("missing state")?;
            tree.outcome()
                .targets_with(Rule::Visits)?
                .write_policy(row, |_, &a| Some(a))?;
            Ok(())
        })?;
        for (row, played) in rows.iter_mut().zip(frozen.policy) {
            // A forced move never starts a search.
            if let Some(a) = played
                && row.iter().all(|&x| x == 0.)
            {
                *row.get_mut(a).ok_or("invalid forced move")? = 1.;
            }
        }
        Ok(rows)
    };
    Ok([visits(READS[0])?, visits(CAP)?])
}

fn views(m: &Mdp) -> Vec<Obs> {
    (0..m.states())
        .filter_map(|s| {
            let legal = m.legal(s)?;
            (!legal.is_empty()).then(|| Discrete::new(s, legal))
        })
        .collect()
}

struct Plan<'a> {
    task: &'a Mdp,
    observations: Vec<Obs>,
    layers: Vec<ValuePolicy<Lookahead>>,
}

impl<'a> Plan<'a> {
    fn new(task: &'a Mdp, horizon: usize) -> Result<Self> {
        Ok(Self {
            task,
            observations: views(task),
            layers: task.countdown(GAMMA, horizon, Rule::GREEDY, None)?,
        })
    }
    fn at(&mut self, index: usize) -> Result<Rows> {
        let labels = self
            .layers
            .get_mut(index)
            .ok_or("missing horizon")?
            .targets(&self.observations.iter().collect::<Vec<_>>())?;
        let states = self.observations.iter().map(|obs| obs.state);
        Ok(self.task.mixture_from_targets(states.zip(&labels))?)
    }
}

fn deploy(select: &Rows, [first, second]: &Choices) -> Result<Rows> {
    select
        .iter()
        .zip(first)
        .zip(second)
        .map(|((distribution, a), b)| {
            let &[left, right] = distribution.as_slice() else {
                return Err("expected two policies".into());
            };
            Ok(a.iter().zip(b).map(|(p, q)| left * p + right * q).collect())
        })
        .collect()
}

fn assess(
    model: &Mdp,
    task: &Mdp,
    choices: &Choices,
    horizons: &[usize],
    mut emit: impl FnMut(usize, usize, [f64; 6]),
) -> Result<()> {
    let steps = *horizons.last().ok_or("no horizon")?;
    let [p, q] = choices;
    let first = model.policy_menu(choices)?;
    let all = model.mixture_union(choices)?;
    let shared = (0..model.states())
        .filter(|&s| model.legal(s) != all.legal(s))
        .count();
    let mut choose = Plan::new(&first, steps)?;
    let mut raw = Plan::new(&all, steps)?;
    // No-search control. With full support the candidate set is the entire model.
    let mut direct = Plan::new(model, steps)?;
    let safe = model.guarded_countdown(p, q, GAMMA, steps)?;
    let deployment = task.policy_menu(choices)?;
    let mut rng = Rng::new(0);
    let mut predicted: [Vec<f64>; 6] = std::array::from_fn(|_| vec![0.; task.states()]);
    let mut actual = predicted.clone();
    for (index, mut guard) in safe.into_iter().enumerate() {
        let picks = choose.at(index)?;
        let inherited = deploy(&picks, choices)?;
        let candidate = raw.at(index)?;
        let unconstrained = direct.at(index)?;
        if shared == 0 {
            assert_eq!(candidate, unconstrained);
        }
        let mut limited = vec![vec![0.; model.actions()]; model.states()];
        for obs in &direct.observations {
            let decision = guard.act(obs, &mut rng)?;
            let row = limited.get_mut(obs.state).ok_or("bad state")?;
            for &a in &obs.actions {
                *row.get_mut(a).ok_or("bad slot")? = guard
                    .action_probability(obs, &decision, &a)
                    .ok_or("missing probability")?;
            }
        }

        // Check compilation independently by deploying the exact same policy
        // twice, once on policy indices and once on primitive actions.
        let [_, _, prev, ..] = &actual;
        let compiled = deployment.backup_mixture(&picks, GAMMA, prev)?;
        let distributions = [p, q, &inherited, &candidate, &limited, &unconstrained];
        for ((forecast, value), row) in predicted.iter_mut().zip(&mut actual).zip(distributions) {
            *forecast = model.backup_mixture(row, GAMMA, forecast)?;
            *value = task.backup_mixture(row, GAMMA, value)?;
        }
        let [_, _, real, ..] = &actual;
        assert!(real.iter().zip(compiled).all(|(a, b)| (a - b).abs() <= TOL));
        for s in 0..model.states() {
            let [a, b, c, d, e, f] = predicted
                .each_ref()
                .map(|v| v.get(s).copied().unwrap_or(f64::NAN));
            assert!(c + TOL >= a.max(b) && d + TOL >= c.max(e) && e + TOL >= a && f + TOL >= d);
        }
        if horizons.contains(&(index + 1)) {
            let scores = actual
                .each_ref()
                .map(|v| v.get(task.start()).copied().unwrap_or(f64::NAN));
            assert!(scores.iter().all(|s| s.is_finite()));
            emit(index + 1, shared, scores);
        }
    }
    Ok(())
}

fn run(task: Task, seed: u64, horizons: &[usize], write: bool) -> Result<()> {
    let (t, held) = task.trial_with_verifier(seed)?;
    let choices = freeze(&t)?;
    for (law, model) in [
        ("fit", &t.fitted),
        ("independent", &held),
        ("oracle", &t.task),
    ] {
        assess(
            model,
            &t.task,
            &choices,
            horizons,
            |steps, restricted, [a, b, c, d, e, f]| {
                if write {
                    println!(
                        "menu,{task:?},{seed},{steps},{law},{a},{b},{c},{d},{e},{f},{restricted}"
                    );
                }
            },
        )?;
    }
    Ok(())
}

#[test]
fn switch_after_a_policy_draw() -> Result<()> {
    for task in TASKS {
        run(task, 7305007, &[8], false)?;
    }
    Ok(())
}

#[test]
#[ignore = "two held-out panels of complete search policies"]
fn policy_menu_panels() -> Result<()> {
    for first in [7305100, 7315100] {
        for task in TASKS {
            for seed in first..first + 16 {
                run(task, seed, &[8, 128], true)?;
            }
        }
    }
    Ok(())
}
