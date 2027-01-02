//! A child module of a temporary copy of the checked graph evaluator.

use super::{Graph, Output, Rule, expectation, improve};

pub const SEPARATE: u8 = 0;
pub const SUFFIX: u8 = 1;
pub const EQUAL: u8 = 2;

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Work {
    pub actions: usize,
    pub outcomes: usize,
    pub probes: usize,
}

fn identical<const COUNT: bool>(
    graph: &Graph,
    edges: std::ops::Range<usize>,
    out: &[Output; 4],
    work: &mut Work,
) -> bool {
    for e in edges {
        if COUNT {
            work.probes += 1;
        }
        let i = graph.next[e];
        let bits = out[0].values[i].to_bits();
        if out[1..].iter().any(|o| o.values[i].to_bits() != bits) {
            return false;
        }
    }
    true
}

pub fn solve<const MODE: u8, const COUNT: bool>(
    graph: &Graph,
    out: &mut [Output; 4],
) -> Result<Work, String> {
    let mut work = Work::default();
    let n = graph.prediction.len();
    let k = graph.prior.len();
    for o in out.iter() {
        if o.values.len() != n
            || o.best.len() != n
            || o.mode.len() != n
            || o.q.len() != k
            || o.policy.len() != k
        {
            return Err("workspace dimensions do not match graph".into());
        }
    }
    // All processed successor layers so far consist only of leaves or forced moves.
    let mut suffix = MODE != SEPARATE;
    for level in graph.levels.windows(2).rev() {
        let invariant = suffix;
        for s in level[0]..level[1] {
            let row = graph.actions[s]..graph.actions[s + 1];
            suffix &= row.len() <= 1;
            let v = graph.prediction[s];
            if row.is_empty() {
                for o in out.iter_mut() {
                    o.values[s] = v;
                    o.best[s] = -1;
                    o.mode[s] = -1;
                }
                continue;
            }
            for i in row.clone() {
                let edges = graph.outcomes[i]..graph.outcomes[i + 1];
                let shared = invariant
                    || (MODE == EQUAL && identical::<COUNT>(graph, edges.clone(), out, &mut work));
                let score = |o: &Output| graph.action(i, &o.values);
                if shared {
                    let x = score(&out[0])?;
                    if COUNT {
                        work.actions += 1;
                        work.outcomes += edges.len();
                    }
                    for o in out.iter_mut() {
                        o.q[i] = x;
                    }
                } else {
                    for o in out.iter_mut() {
                        o.q[i] = score(o)?;
                    }
                }
            }
            for (rule, o) in Rule::ALL.into_iter().zip(out.iter_mut()) {
                let r = &o.q[row.clone()];
                let pi = &mut o.policy[row.clone()];
                (o.best[s], o.mode[s]) = improve(
                    rule,
                    r,
                    &graph.prior[row.clone()],
                    &graph.log_prior[row.clone()],
                    graph.penalty[s],
                    pi,
                )?;
                let x = expectation(pi, r.iter().copied())?;
                let m = graph.mix[s];
                o.values[s] = if v == x { v } else { m * v + (1. - m) * x };
                if !o.values[s].is_finite() {
                    return Err(format!("state {s} overflow"));
                }
            }
        }
    }
    Ok(work)
}
