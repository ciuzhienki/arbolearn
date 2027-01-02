//! Guard a change against rows from either fit, sharing the continuation at each successor.

use super::{EPS, GAMMA, Mdp, Policy, Result, STEPS};
use arbolearn::rl::mdp::{Branch, Solution};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(super) struct Work {
    pub rows: usize,
    pub slots: usize,
}

fn row(model: &Mdp, s: usize, a: usize) -> Result<&[Branch]> {
    model
        .outcomes(s, a)
        .ok_or_else(|| "missing model row".into())
}

impl Work {
    pub fn charge(&mut self, model: &Mdp, sweeps: usize) -> Result<()> {
        for s in 0..model.states() {
            for &a in model.legal(s).ok_or("missing state")? {
                self.rows += sweeps;
                self.slots += sweeps * row(model, s, a)?.len();
            }
        }
        Ok(())
    }

    pub fn solve(&mut self, model: &Mdp) -> Result<Solution> {
        let solution = model.value_iteration(GAMMA, 1e-12, 1024)?;
        if solution.residual > 1e-12 {
            return Err("unresolved continuation".into());
        }
        self.charge(model, solution.sweeps + 1)?;
        Ok(solution)
    }

    fn value(&mut self, model: &Mdp, s: usize, a: usize, values: &[f64]) -> Result<f64> {
        self.rows += 1;
        self.slots += row(model, s, a)?.len();
        Ok(model.action_value(s, a, GAMMA, values)?)
    }
}

type Fits<'a> = [&'a Mdp; 2];

// Choose which model supplies S's transition independently in each state.
// Negating rewards gives the lower envelope via the same maximizing solver.
fn bound(fits: Fits<'_>, short: &Policy, sign: f64, work: &mut Work) -> Result<Vec<f64>> {
    let mut states = Vec::with_capacity(short.len());
    for (state, &action) in short.iter().enumerate() {
        let mut choices = Vec::new();
        for model in fits {
            let mut outcomes = Vec::new();
            if let Some(a) = action {
                outcomes.extend(row(model, state, a)?.iter().map(|b| Branch {
                    reward: b.reward * sign,
                    ..*b
                }));
            }
            choices.push(outcomes);
        }
        states.push(choices);
    }
    let [first, _] = fits;
    let solution = work.solve(&Mdp::new(first.start(), states)?)?;
    let margin = solution.residual / (1. - GAMMA);
    Ok(solution
        .values
        .iter()
        .zip(short)
        .map(|(&v, action)| {
            if action.is_some() {
                sign * (v + margin)
            } else {
                0.
            }
        })
        .collect())
}

#[derive(Clone, Copy)]
struct Change {
    state: usize,
    old: usize,
    new: usize,
}

impl Change {
    fn gap(&self, model: &Mdp, values: &[f64], work: &mut Work) -> Result<f64> {
        Ok(work.value(model, self.state, self.new, values)?
            - work.value(model, self.state, self.old, values)?)
    }

    // Compare the two actions with ONE continuation for every common successor.
    // Aggregate repeated slots before choosing the unfavorable bound.
    fn worst(&self, fits: Fits<'_>, low: &[f64], high: &[f64], work: &mut Work) -> Result<f64> {
        let mut next = vec![0.; low.len()];
        let mut worst = f64::INFINITY;
        for new in fits {
            for old in fits {
                next.fill(0.);
                for (model, action, sign) in [(new, self.new, 1.), (old, self.old, -1.)] {
                    let edges = row(model, self.state, action)?;
                    work.rows += 1;
                    work.slots += edges.len();
                    for edge in edges {
                        *next.get_mut(edge.next).ok_or("missing successor")? +=
                            sign * edge.probability * edge.discount * GAMMA;
                    }
                }
                for ((v, &l), &u) in next.iter_mut().zip(low).zip(high) {
                    *v = if *v < 0. { u } else { l };
                }
                let gap = work.value(new, self.state, self.new, &next)?
                    - work.value(old, self.state, self.old, &next)?;
                worst = worst.min(gap);
            }
        }
        Ok(worst)
    }
}

pub(super) struct Guard {
    pub policy: Policy,
    pub work: Work,
}

impl Guard {
    fn retain(&mut self, change: Change, accept: bool) -> Result<()> {
        if accept {
            *self.policy.get_mut(change.state).ok_or("missing state")? = Some(change.new);
        }
        Ok(())
    }
}

pub(super) struct Checks {
    pub guards: [Guard; 3],
    pub changed: usize,
    pub error: f64,
}

pub(super) fn compare(
    fits: Fits<'_>,
    pooled: &Mdp,
    short: &Policy,
    long: &Policy,
) -> Result<Checks> {
    if short.len() != long.len() || short.len() != pooled.states() {
        return Err("policy length".into());
    }
    let mut checks = Checks {
        guards: std::array::from_fn(|_| Guard {
            policy: short.clone(),
            work: Work::default(),
        }),
        changed: 0,
        error: 0.,
    };
    if short == long {
        return Ok(checks);
    }
    let [common, pair, robust] = &mut checks.guards;
    let [a, b] = fits;
    let combined = common.work.solve(&pooled.policy_union(&[short])?)?.values;
    let va = pair.work.solve(&a.policy_union(&[short])?)?.values;
    let vb = pair.work.solve(&b.policy_union(&[short])?)?.values;
    let low = bound(fits, short, -1., &mut robust.work)?;
    let high = bound(fits, short, 1., &mut robust.work)?;
    for (state, (&x, &y)) in short.iter().zip(long).enumerate() {
        if x == y {
            continue;
        }
        let c = Change {
            state,
            old: x.ok_or("missing incumbent")?,
            new: y.ok_or("missing proposal")?,
        };
        checks.changed += 1;
        let merged = c.gap(pooled, &combined, &mut common.work)? > EPS;
        let ga = c.gap(a, &va, &mut pair.work)?;
        let gb = c.gap(b, &vb, &mut pair.work)?;
        let both = ga.min(gb) > EPS;
        let every = c.worst(fits, &low, &high, &mut robust.work)? > EPS;
        if every && !(merged && both) {
            return Err("inconsistent row envelope".into());
        }
        common.retain(c, merged)?;
        pair.retain(c, both)?;
        robust.retain(c, every)?;
    }
    // Offline checks of complete policy values at every state, after all choices are frozen.
    for (model, guard) in [(pooled, &*common), (a, &*pair), (b, &*pair)] {
        let baseline = model.evaluate_policy(short, GAMMA, STEPS)?;
        for candidate in [guard, &*robust] {
            if candidate.policy == *short {
                continue;
            }
            let after = model.evaluate_policy(&candidate.policy, GAMMA, STEPS)?;
            for (before, value) in baseline.iter().zip(after) {
                checks.error = checks.error.max(before - value);
            }
        }
    }
    if checks.error > EPS {
        return Err("model improvement check failed".into());
    }
    Ok(checks)
}
