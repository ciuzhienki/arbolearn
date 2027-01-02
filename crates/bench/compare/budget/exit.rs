//! Compare a long policy and the prior after following the incumbent to the next different state. See docs/performance/budget/exit-protocol.md.

use super::{
    CAP, FiniteModel, Fit, Frozen, GAMMA, Mdp, Measured, Result, SMALL, STEPS, Task, moves, panels,
    sample, score, search,
};
use arbolearn::{rl::mdp::Branch, root::ranked_argmax};

#[path = "exit/records.rs"]
mod records;
#[cfg(test)]
#[path = "exit/tests.rs"]
mod tests;
#[path = "exit/visibility.rs"]
pub(crate) mod visibility;

pub(crate) use records::{cost, experiment};

const FIRST: u64 = 9020;
type Policy = Vec<Option<usize>>;

fn row(model: &Mdp, state: usize, action: usize) -> Result<&[Branch]> {
    model
        .outcomes(state, action)
        .ok_or_else(|| "missing fitted action".into())
}

fn incumbent(policy: &[Option<usize>], state: usize) -> Result<usize> {
    policy
        .get(state)
        .copied()
        .flatten()
        .ok_or_else(|| "missing incumbent".into())
}

struct Setup {
    prior: Policy,
    roots: usize,
    live: usize,
    legal_rows: usize,
    bound: usize,
    reserved: u32,
}

// Read only the fitted priors, legal actions, and lengths of the outcome rows. Reserve slots for every possible challenger before seeing a search result.
fn prepare(model: &Mdp, priors: &[Vec<f64>]) -> Result<Setup> {
    let mut prior = Vec::with_capacity(model.states());
    let (mut roots, mut live, mut legal_rows, mut bound) = (0usize, 0usize, 0usize, 0usize);
    for s in 0..model.states() {
        let choices = model.legal(s).ok_or("missing fitted state")?;
        if choices.is_empty() {
            prior.push(None);
            continue;
        }
        let weights = priors.get(s).ok_or("missing prior")?;
        let scores = choices.iter().map(|&a| {
            let p = weights.get(a).copied().unwrap_or(f64::NAN);
            (a, p, p)
        });
        prior.push(Some(ranked_argmax(scores)?.0));
        live += 1;
        legal_rows += choices.len();
        let mut width = 0;
        for &a in choices {
            width = width.max(row(model, s, a)?.len());
        }
        bound += 2 * width;
        if choices.len() > 1 {
            roots += 1;
            bound += 4 * width;
        }
    }
    if roots == 0 {
        return Err("no decision roots".into());
    }
    let reserved = u32::try_from(bound.div_ceil(roots))?;
    if reserved >= CAP - SMALL {
        return Err("reservation leaves too few visits".into());
    }
    Ok(Setup {
        prior,
        roots,
        live,
        legal_rows,
        bound,
        reserved,
    })
}

fn plan(fit: &Fit, budget: u32) -> Result<Frozen> {
    let model = FiniteModel::with_policy(&fit.pooled, GAMMA, &fit.critic, &fit.priors)?;
    search(&fit.pooled, &mut Measured::new(model), budget, |_, _, _| {
        Ok(())
    })
}

struct Pair {
    state: usize,
    proposal: usize,
    original: usize,
}

#[derive(Default)]
struct Work {
    differ: usize,
    paired_slots: usize,
    targets: usize,
    target_slots: usize,
    loops: usize,
    max_self: f64,
    exit_error: f64,
}

impl Work {
    fn rows(&self) -> usize {
        4 * self.differ + 2 * self.targets
    }

    fn slots(&self) -> usize {
        2 * (self.paired_slots + self.target_slots)
    }
}

struct Check {
    pairs: Vec<Pair>,
    targets: Vec<usize>,
    work: Work,
}

fn collect(model: &Mdp, setup: &Setup, long: &[Option<usize>]) -> Result<Check> {
    if long.len() != model.states() {
        return Err("missing decisions".into());
    }
    let mut seen = vec![false; model.states()];
    let mut pairs = Vec::new();
    let mut targets = Vec::new();
    let mut work = Work::default();
    for (s, (&p, &l)) in setup.prior.iter().zip(long).enumerate() {
        if p == l {
            continue;
        }
        let (Some(proposal), Some(original)) = (p, l) else {
            return Err("changed terminal state".into());
        };
        pairs.push(Pair {
            state: s,
            proposal,
            original,
        });
        for a in [proposal, original] {
            let dist = row(model, s, a)?;
            work.paired_slots += dist.len();
            for edge in dist {
                if edge.discount == 0.
                    || model.legal(edge.next).is_some_and(|legal| legal.is_empty())
                {
                    continue;
                }
                let visited = seen.get_mut(edge.next).ok_or("missing successor")?;
                if !*visited {
                    *visited = true;
                    targets.push(edge.next);
                }
            }
        }
    }
    work.differ = pairs.len();
    work.targets = targets.len();
    Ok(Check {
        pairs,
        targets,
        work,
    })
}

// Suppress only this row's continuation at itself. This retains all immediate rewards, even for repeated outcomes with different payments or discounts.
fn first_exit(
    model: &Mdp,
    state: usize,
    action: usize,
    boundary: &mut [f64],
    work: &mut Work,
) -> Result<f64> {
    let dist = row(model, state, action)?;
    work.target_slots += dist.len();
    let w = dist
        .iter()
        .filter(|edge| edge.next == state)
        .map(|edge| edge.probability * (GAMMA * edge.discount))
        .sum::<f64>();
    if !(0.0..1.0).contains(&w) {
        return Err("non-contracting self transition".into());
    }
    work.loops += usize::from(w > 0.);
    work.max_self = work.max_self.max(w);
    let slot = boundary.get_mut(state).ok_or("missing boundary")?;
    let saved = std::mem::take(slot);
    let base = model.action_value(state, action, GAMMA, boundary);
    *boundary.get_mut(state).ok_or("missing boundary")? = saved;
    let b = base?;
    let value = b / (1. - w);
    let error = (value - (b + w * value)).abs();
    if !value.is_finite() || !error.is_finite() || error > 1e-9 {
        return Err("first exit identity failed".into());
    }
    work.exit_error = work.exit_error.max(error);
    Ok(value)
}

impl Check {
    fn exit_values(
        &mut self,
        model: &Mdp,
        policy: &[Option<usize>],
        critic: &[f64],
    ) -> Result<Vec<f64>> {
        let mut boundary = critic.to_vec();
        let mut values = critic.to_vec();
        for &t in &self.targets {
            let action = incumbent(policy, t)?;
            *values.get_mut(t).ok_or("missing boundary")? =
                first_exit(model, t, action, &mut boundary, &mut self.work)?;
        }
        Ok(values)
    }

    // Each comparison uses both actions with the same frozen continuation.
    fn select(&self, model: &Mdp, long: &[Option<usize>], values: &[f64]) -> Result<Policy> {
        let mut result = long.to_vec();
        for pair in &self.pairs {
            let q = |action| model.action_value(pair.state, action, GAMMA, values);
            if q(pair.proposal)? > q(pair.original)? {
                *result.get_mut(pair.state).ok_or("missing decision")? = Some(pair.proposal);
            }
        }
        Ok(result)
    }

    fn jacobi(&self, model: &Mdp, long: &[Option<usize>], critic: &[f64]) -> Result<Policy> {
        let mut values = critic.to_vec();
        for &t in &self.targets {
            *values.get_mut(t).ok_or("missing critic")? =
                model.action_value(t, incumbent(long, t)?, GAMMA, critic)?;
        }
        self.select(model, long, &values)
    }

    fn full(&self, model: &Mdp, long: &[Option<usize>]) -> Result<Policy> {
        if self.pairs.is_empty() {
            return Ok(long.to_vec());
        }
        let values = model.evaluate_policy(long, GAMMA, STEPS - 1)?;
        self.select(model, long, &values)
    }
}

// This path is shared between the timed planner and the quality panel. No other search, evaluator, or true environment is available to the check.
fn revise(
    model: &Mdp,
    setup: &Setup,
    long: &[Option<usize>],
    critic: &[f64],
) -> Result<(Policy, Check)> {
    let mut check = collect(model, setup, long)?;
    if check.pairs.is_empty() {
        return Ok((long.to_vec(), check));
    }
    let values = check.exit_values(model, long, critic)?;
    if check.work.slots() > setup.bound {
        return Err("exceeded reservation".into());
    }
    let policy = check.select(model, long, &values)?;
    Ok((policy, check))
}
