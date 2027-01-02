//! Keep allocation fixed for one decomposition. Run a new search for interventions.

use super::{
    READS, Result,
    tasks::{GAMMA, Trial},
    winner,
};
use arbolearn::{
    model::{self, ModelSearch},
    rl::{
        Discrete,
        mdp::Mdp,
        planning::{FiniteModel, InferenceCounts, Measured, Model},
    },
    root::ranked_argmax,
    search::{Config, Noise, Spec},
};
use std::num::NonZeroU32;

#[derive(Clone, Copy, Debug, Default)]
pub(super) struct Intervention {
    pub dynamics: bool,
    pub values: bool,
    pub depth: Option<NonZeroU32>,
}

pub(super) struct Run<'a> {
    model: Measured<FiniteModel>,
    tree: ModelSearch<usize, usize, f64>,
    trial: &'a Trial,
    dynamics: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub(super) struct Read {
    pub values: Vec<f64>,
    pub played: usize,
    pub visits: u32,
    pub evaluations: usize,
    pub depth: usize,
}

pub(super) fn schedule(budget: u32) -> Spec<usize> {
    let mut spec = Spec::adaptive(budget);
    spec.noise = Noise::Zero;
    spec
}

pub(super) fn begin(
    model: &mut Measured<FiniteModel>,
    state: usize,
    width: usize,
    spec: Spec<usize>,
    depth: Option<NonZeroU32>,
) -> Result<ModelSearch<usize, usize, f64>> {
    let mut roots = Vec::new();
    let observation = Discrete::new(state, (0..width).collect::<Vec<_>>());
    model.initial(&[&observation], &mut roots);
    let root = roots.pop().ok_or("missing prediction")?;
    let config = Config {
        progressive_widening: true,
        ..Config::default()
    };
    let mut tree = match depth {
        Some(horizon) => ModelSearch::new_with_horizon(&root, config, horizon)?,
        None => ModelSearch::new(&root, config)?,
    };
    tree.begin(spec)?;
    Ok(tree)
}

impl Trial {
    fn transitions(&self, dynamics: bool) -> &Mdp {
        if dynamics { &self.task } else { &self.fitted }
    }

    pub fn start(&self, trust: f64, budget: u32, change: Intervention) -> Result<Run<'_>> {
        self.configured(trust, schedule(budget), change)
    }

    pub fn configured(
        &self,
        trust: f64,
        spec: Spec<usize>,
        change: Intervention,
    ) -> Result<Run<'_>> {
        let transitions = self.transitions(change.dynamics);
        let estimates = if change.values {
            &self.optimal
        } else {
            &self.critic
        };
        let mut model = Measured::new(FiniteModel::with_policy(
            transitions,
            GAMMA,
            estimates,
            &self.priors(trust),
        )?);
        let tree = begin(
            &mut model,
            self.root,
            transitions.actions(),
            spec,
            change.depth,
        )?;
        Ok(Run {
            model,
            tree,
            trial: self,
            dynamics: change.dynamics,
        })
    }

    pub fn regret(&self, action: usize) -> Result<f64> {
        Ok(winner(&self.truth)?.1 - self.truth.get(action).ok_or("missing action label")?)
    }
}

// Draining a single visit at a time gives exact checkpoints even when the model serves several cached terminals with no inference.
pub(super) fn advance(
    tree: &mut ModelSearch<usize, usize, f64>,
    model: &mut Measured<FiniteModel>,
    n: u32,
) -> Result<()> {
    model::single_until(tree, model, 1, |out| out.visits().1 >= u64::from(n))?;
    if tree.outcome().visits().1 != u64::from(n) {
        return Err("missed checkpoint".into());
    }
    Ok(())
}

impl Run<'_> {
    pub fn trace(&mut self, mut stop: impl FnMut(&Read) -> Result<bool>) -> Result<Vec<Read>> {
        let mut trace = Vec::new();
        for n in READS {
            let read = self.checkpoint(n)?;
            let done = stop(&read)?;
            trace.push(read);
            if done {
                break;
            }
        }
        Ok(trace)
    }

    pub fn advance(&mut self, n: u32) -> Result<()> {
        advance(&mut self.tree, &mut self.model, n)
    }

    pub fn finish(&mut self) -> Result<Vec<usize>> {
        model::single_until(&mut self.tree, &mut self.model, 1, |_| false)?;
        let out = self.tree.outcome();
        Ok(out
            .allowed_edges()
            .filter(|e| e.visits != 0 || out.played_action() == Some(e.action))
            .map(|e| e.action)
            .collect())
    }

    pub fn evaluations(&self) -> usize {
        self.model.counts().recurrent_rows
    }

    pub fn action(&self) -> Result<usize> {
        self.tree
            .outcome()
            .played_action()
            .ok_or_else(|| "missing recommendation".into())
    }

    // Match the positive-visit root edges and first-touch order of rows()
    // without solving a reference model or replaying any descendants.
    #[cfg(test)]
    pub(super) fn visited_root(&self) -> impl Iterator<Item = (usize, u64, Option<f64>)> + '_ {
        self.tree
            .outcome()
            .root_node()
            .touched_edges()
            .filter(|e| e.visits > 0)
            .map(|e| (e.action, e.visits, e.value()))
    }

    pub fn values(&self) -> Result<Vec<f64>> {
        let mut values = vec![f64::NAN; self.trial.transitions(self.dynamics).actions()];
        for edge in self.tree.outcome().allowed_edges() {
            *values.get_mut(edge.action).ok_or("unknown slot")? =
                edge.value().ok_or("unvisited alternative")?;
        }
        Ok(values)
    }

    // A completed masked tree need not have estimates for every root action.
    pub fn shape(&self) -> (u64, usize) {
        let tree = self.tree.outcome();
        let mut stack = vec![(tree.root_node(), 0)];
        let mut depth = 0;
        while let Some((node, level)) = stack.pop() {
            depth = depth.max(level);
            stack.extend(
                node.touched_edges()
                    .filter_map(|edge| Some((edge.child?, level + 1))),
            );
        }
        (tree.visits().1, depth)
    }

    pub fn checkpoint(&mut self, visits: u32) -> Result<Read> {
        self.advance(visits)?;
        let (_, depth) = self.shape();
        Ok(Read {
            values: self.values()?,
            played: self.action()?,
            visits,
            evaluations: self.evaluations(),
            depth,
        })
    }

    fn reference(&self) -> Result<(&Mdp, &[f64])> {
        let values = if self.dynamics {
            self.trial.optimal.as_slice()
        } else {
            self.trial.fitted_values()?
        };
        Ok((self.trial.transitions(self.dynamics), values))
    }

    pub fn rows(&self) -> Result<Vec<model::ActionBreakdown<usize>>> {
        let (model, values) = self.reference()?;
        let reference = FiniteModel::new(model, GAMMA, Some(values))?;
        Ok(reference.explain(self.trial.root, &self.tree.outcome())?)
    }

    // Use the same two visited actions for every contrast. Ranking again after each correction can turn rounding at a tie into a large effect.
    pub fn explain(&self) -> Result<[f64; 7]> {
        let t = self.trial;
        let rows = self.rows()?;
        let (model, values) = self.reference()?;
        let truth = |slot| t.truth.get(slot).copied().unwrap_or(f64::NAN);
        for row in &rows {
            let exact = model.action_value(t.root, row.action, GAMMA, values)?;
            if row.max_residual > 1e-9 || (row.reference - exact).abs() > 1e-9 {
                return Err("inconsistent decomposition".into());
            }
        }
        let (greedy, predicted) =
            ranked_argmax(rows.iter().map(|r| (r.action, r.q, truth(r.action))))?;
        let (best, covered) = ranked_argmax(
            rows.iter()
                .map(|r| (r.action, truth(r.action), truth(r.action))),
        )?;
        let row = |action| {
            rows.iter()
                .find(|r| r.action == action)
                .ok_or("unvisited action")
        };
        let a = row(greedy)?;
        let b = row(best)?;
        Ok([
            winner(&t.truth)?.1 - covered,
            (a.reference - predicted) - (b.reference - covered),
            a.choices - b.choices,
            a.chance - b.chance,
            a.predictions - b.predictions,
            b.q - a.q,
            predicted - truth(self.action()?),
        ])
    }
}

#[derive(Debug, PartialEq)]
pub(super) struct Frozen {
    pub policy: Vec<Option<usize>>,
    pub work: InferenceCounts,
}

impl Frozen {
    pub fn changes(&self, other: &Self) -> usize {
        self.policy
            .iter()
            .zip(&other.policy)
            .filter(|(x, y)| x != y)
            .count()
    }
}

// Inspect a completed tree without retaining it or requesting any new evaluations.
pub(super) fn search(
    dynamics: &Mdp,
    model: &mut Measured<FiniteModel>,
    budget: u32,
    mut inspect: impl FnMut(usize, usize, &ModelSearch<usize, usize, f64>) -> Result<()>,
) -> Result<Frozen> {
    let width = dynamics.actions();
    let mut policy = Vec::with_capacity(dynamics.states());
    for s in 0..dynamics.states() {
        let action = match dynamics.legal(s).ok_or("missing state")? {
            [] => None,
            [a] => Some(*a),
            actions => {
                assert_eq!(actions.len(), width);
                let mut tree = begin(model, s, width, schedule(budget), None)?;
                advance(&mut tree, model, budget)?;
                let played = tree.outcome().played_action().ok_or("missing decision")?;
                inspect(s, played, &tree)?;
                Some(played)
            }
        };
        policy.push(action);
    }
    Ok(Frozen {
        policy,
        work: model.take_counts(),
    })
}

// Reuse the compiled model, with fresh trees and independent visit schedules at both budgets.
pub(super) fn freeze(
    dynamics: &Mdp,
    critic: &[f64],
    priors: &[Vec<f64>],
    [short, long]: [u32; 2],
) -> Result<[Frozen; 2]> {
    let mut model = Measured::new(FiniteModel::with_policy(dynamics, GAMMA, critic, priors)?);
    let mut run = |budget| search(dynamics, &mut model, budget, |_, _, _| Ok(()));
    Ok([run(short)?, run(long)?])
}
