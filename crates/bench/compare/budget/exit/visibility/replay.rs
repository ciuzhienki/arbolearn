//! Freeze the controller before looking at the next search or the new sample.

use super::super::super::{audit, tasks};
use super::*;
use arbolearn::model::ModelSearch;

const CUT: u32 = 16;

struct Prefix {
    model: Measured<FiniteModel>,
    trees: Vec<Option<ModelSearch<usize, usize, f64>>>,
    policy: Policy,
    rows: Vec<usize>,
}

fn prefix(model: &Mdp, fit: &Fit) -> Result<Prefix> {
    let mut measured = Measured::new(FiniteModel::with_policy(
        model,
        GAMMA,
        &fit.critic,
        &fit.priors,
    )?);
    let mut policy = Vec::new();
    let mut trees = Vec::new();
    let mut rows = Vec::new();
    for s in 0..model.states() {
        let (action, tree) = match model.legal(s).ok_or("missing state")? {
            [] => (None, None),
            [a] => (Some(*a), None),
            legal => {
                assert_eq!(legal.len(), model.actions());
                let mut t = audit::begin(
                    &mut measured,
                    s,
                    model.actions(),
                    audit::schedule(CAP),
                    None,
                )?;
                audit::advance(&mut t, &mut measured, CUT)?;
                let choice = t.outcome().played_action().ok_or("no incumbent")?;
                (Some(choice), Some(t))
            }
        };
        let cost = measured.take_counts();
        assert_eq!(cost.initial_rows, usize::from(tree.is_some()));
        assert!(cost.recurrent_rows <= CUT as usize);
        rows.push(cost.recurrent_rows);
        policy.push(action);
        trees.push(tree);
    }
    Ok(Prefix {
        model: measured,
        trees,
        policy,
        rows,
    })
}

fn rivals(fit: &Fit, policy: &Policy) -> Result<Setup> {
    let mut setup = prepare(&fit.pooled, &fit.priors)?;
    for (s, (rival, &action)) in setup.prior.iter_mut().zip(policy).enumerate() {
        let legal = fit.pooled.legal(s).ok_or("missing state")?;
        if legal.len() > 1 && *rival == action {
            let weights = fit.priors.get(s).ok_or("missing prior")?;
            let rows = legal.iter().filter(|&&a| Some(a) != action).map(|&a| {
                let weight = weights.get(a).copied().unwrap_or(f64::NAN);
                (a, weight, weight)
            });
            *rival = Some(ranked_argmax(rows)?.0);
        }
    }
    Ok(setup)
}

fn vote(model: &Mdp, setup: &Setup, policy: &Policy, critic: &[f64]) -> Result<(Vec<char>, usize)> {
    let mut check = collect(model, setup, policy)?;
    assert_eq!(check.pairs.len(), setup.roots);
    let values = check.exit_values(model, policy, critic)?;
    let mut result = vec!['.'; model.states()];
    for p in check.pairs {
        let q = |a| model.action_value(p.state, a, GAMMA, &values);
        let gap = q(p.proposal)? - q(p.original)?;
        if !gap.is_finite() {
            return Err("invalid vote".into());
        }
        *result.get_mut(p.state).ok_or("missing vote")? = if gap > 0. {
            '+'
        } else if gap < 0. {
            '-'
        } else {
            '='
        };
    }
    Ok((result, check.work.slots()))
}

pub(super) struct Pending {
    scenario: tasks::Scenario,
    ab: tasks::Counts,
    fit: Fit,
    prefix: Prefix,
    pub rival: Policy,
    pub roots: usize,
    pub checks: usize,
    pub votes: [Vec<char>; 2],
    pub jobs: Vec<char>,
}

pub(super) fn decide(task: Task, seed: u64, trust: f64) -> Result<Pending> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let prefix = prefix(&fit.pooled, &fit)?;
    let setup = rivals(&fit, &prefix.policy)?;
    let eval = |model: &Mdp| vote(model, &setup, &prefix.policy, &fit.critic);
    let (left, x) = eval(&fit.fitted)?;
    let (right, y) = eval(&scenario.model(&b)?)?;
    let jobs = left
        .iter()
        .zip(&right)
        .zip(&prefix.policy)
        .map(|((&l, &r), current)| match (l, r) {
            ('-', '-') => 's',
            ('+', '+') => 'm',
            ('.', '.') if current.is_some() => 'f',
            ('.', '.') => 'x',
            _ => 'c',
        })
        .collect();
    Ok(Pending {
        scenario,
        ab: a.pooled(&b),
        fit,
        prefix,
        rival: setup.prior,
        roots: setup.roots,
        checks: setup.legal_rows + x + y,
        votes: [left, right],
        jobs,
    })
}

pub(super) struct Replay {
    pub frozen: Pending,
    pub more: Policy,
    pub fresh: Policy,
    pub draws: usize,
    pub assembly: usize,
    pub more_rows: Vec<usize>,
    pub fresh_rows: Vec<usize>,
}

impl Pending {
    pub(super) fn finish(mut self) -> Result<Replay> {
        let mut more = self.prefix.policy.clone();
        let mut more_rows = Vec::new();
        for (tree, action) in self.prefix.trees.iter_mut().zip(&mut more) {
            if let Some(t) = tree {
                audit::advance(t, &mut self.prefix.model, CAP)?;
                *action = Some(t.outcome().played_action().ok_or("no continued action")?);
            }
            let cost = self.prefix.model.take_counts();
            assert_eq!(cost.initial_rows, 0);
            assert!(cost.recurrent_rows <= (CAP - CUT) as usize);
            more_rows.push(cost.recurrent_rows);
        }
        self.prefix.trees.clear();
        let fresh = self.scenario.observe()?;
        let updated = self.scenario.model(&self.ab.pooled(&fresh))?;
        let mut assembly = self.ab.slots.len();
        for s in 0..updated.states() {
            assert_eq!(self.fit.pooled.legal(s), updated.legal(s));
            for &a in updated.legal(s).ok_or("missing refreshed state")? {
                assembly += row(&updated, s, a)?.len();
            }
        }
        let restart = prefix(&updated, &self.fit)?;
        Ok(Replay {
            frozen: self,
            more,
            fresh: restart.policy,
            draws: fresh.draws,
            assembly,
            more_rows,
            fresh_rows: restart.rows,
        })
    }
}

impl Replay {
    pub(super) fn reference(&self) -> (&Mdp, &[f64]) {
        (&self.frozen.fit.pooled, &self.frozen.fit.critic)
    }

    pub(super) fn world(&self) -> &Mdp {
        &self.frozen.scenario.task
    }

    pub(super) fn initial(&self) -> &Policy {
        &self.frozen.prefix.policy
    }

    pub(super) fn common_rows(&self) -> usize {
        self.frozen.prefix.rows.iter().sum()
    }

    pub(super) fn select(&self, jobs: &[char]) -> Result<(Policy, usize)> {
        assert_eq!(jobs.len(), self.initial().len());
        let mut result = self.initial().clone();
        let mut rows = 0;
        for (s, (&job, action)) in jobs.iter().zip(&mut result).enumerate() {
            let (policy, cost, initial) = match job {
                'm' => (&self.more, &self.more_rows, 0),
                'c' => (&self.fresh, &self.fresh_rows, 1),
                's' | 'f' | 'x' => continue,
                _ => return Err("unknown work assignment".into()),
            };
            *action = Some(incumbent(policy, s)?);
            rows += initial + cost.get(s).ok_or("missing search count")?;
        }
        Ok((result, rows))
    }
}
