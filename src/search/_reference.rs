//! A plain sequential search that the tests compare the core against: one simulation at a time, sequential halving at the root with the same Gumbel draws, and interior tracking of the improved policy over every edge, with either transform of values.
//!
//! With `reconsider` the reference simply checks the exact visit count in the `mctx` schedule over all initial candidates. With fixed cuts it ranks once per phase as in `docs/design/root.md`.

use super::*;
use crate::alloc::Sigma;
use crate::alloc::{considered_visits, improved_policy, mixed_value, rescale};
use crate::driver::Evaluator;
use crate::game::ZeroSum;

/// How the reference turns completed values into logits, with the differences between evaluations from which the standardized transform estimates the noise of the evaluator.
pub(super) struct Rule {
    sigma: Sigma,
    transform: Transform,
    noise: (f64, u64),
}

impl Rule {
    pub(super) fn new(transform: Transform) -> Self {
        Self {
            sigma: Sigma::default(),
            transform,
            noise: (0.0, 0),
        }
    }

    /// The factor of the completed values, as the design defines it for each transform.
    fn scale(&self, max_visits: u32) -> f64 {
        match self.transform {
            Transform::Gumbel => self.sigma.scale(max_visits),
            Transform::Standardized => {
                let (sum, count) = self.noise;
                let s = if count == 0 {
                    0.0
                } else {
                    (sum / (2.0 * count as f64)).sqrt()
                };
                f64::from(max_visits).sqrt() / s.max(1e-8)
            }
        }
    }
}

/// A node of the reference search: a plain recursive tree with one evaluation per node.
pub(super) struct RefNode<A> {
    pub(super) player: u8,
    pub(super) eval: f64,
    pub(super) terminal: bool,
    pub(super) actions: Vec<A>,
    pub(super) priors: Vec<f64>,
    pub(super) children: Vec<Option<RefNode<A>>>,
    pub(super) visits: Vec<u32>,
    pub(super) sum: f64,
    pub(super) count: u32,
}

impl<A: Copy> RefNode<A> {
    pub(super) fn value(&self) -> f64 {
        if self.terminal {
            self.eval
        } else {
            self.sum / f64::from(self.count)
        }
    }

    /// Completed values for the player to move, rescaled under the Gumbel transform, and the factor of the transform, as the design defines them.
    fn completed(&self, rule: &Rule) -> (Vec<f64>, f64) {
        let p = self.player;
        let q: Vec<Option<f64>> = self
            .children
            .iter()
            .zip(&self.visits)
            .map(|(c, &n)| {
                c.as_ref()
                    .filter(|_| n > 0)
                    .map(|c| ZeroSum(c.value()).of(p))
            })
            .collect();
        let v_mix = mixed_value(
            ZeroSum(self.eval).of(p),
            q.iter()
                .zip(&self.priors)
                .zip(&self.visits)
                .filter_map(|((q, &pr), &n)| q.map(|q| (pr, n, q))),
        );
        let mut values: Vec<f64> = q.iter().filter_map(|&q| q).collect();
        let unvisited = q.iter().any(Option::is_none);
        if unvisited {
            values.push(v_mix);
        }
        let standardized = rule.transform == Transform::Standardized;
        if !standardized {
            rescale(&mut values);
        }
        let q_unvisited = if unvisited {
            *values.last().unwrap()
        } else if standardized {
            values
                .iter()
                .copied()
                .fold(f64::INFINITY, f64::min)
                .min(0.0)
        } else {
            0.0
        };
        let mut own = values.into_iter();
        let normalized = q
            .iter()
            .map(|q| {
                if q.is_some() {
                    own.next().unwrap()
                } else {
                    q_unvisited
                }
            })
            .collect();
        let max_visits = self.visits.iter().copied().max().unwrap_or(0);
        (normalized, rule.scale(max_visits))
    }
}

/// Plays one sequential simulation below `node` with state `state` and returns nothing; the node updates itself.
fn simulate<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    node: &mut RefNode<G::Action>,
    state: G,
    rule: &mut Rule,
    evaluator: &mut E,
) {
    let (q, scale) = node.completed(rule);
    let mut pi = Vec::new();
    improved_policy(&node.priors, &q, scale, &mut pi);
    let total: u32 = node.visits.iter().sum();
    let a = (0..node.actions.len())
        .fold(None, |best: Option<(usize, f64)>, a| {
            let s = pi[a] - f64::from(node.visits[a]) / (1.0 + f64::from(total));
            match best {
                Some((_, bs)) if bs >= s => best,
                _ => Some((a, s)),
            }
        })
        .unwrap()
        .0;
    descend(node, a, state, rule, evaluator);
}

/// Visits edge `a` of `node`: expands its child on the first visit, otherwise simulates below it, then updates the node.
fn descend<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    node: &mut RefNode<G::Action>,
    a: usize,
    mut state: G,
    rule: &mut Rule,
    evaluator: &mut E,
) {
    state.play(node.actions[a]);
    let (player, eval) = (node.player, node.eval);
    match &mut node.children[a] {
        Some(child) if !child.terminal => simulate(child, state, rule, evaluator),
        Some(_) => {}
        slot @ None => {
            let child = make_node(&state, evaluator);
            // The core samples the noise from every evaluated node below the root against the nearest decision node above it, which is the parent here, since the reference has no chance nodes.
            if !child.terminal {
                let d = ZeroSum(child.eval).of(player) - ZeroSum(eval).of(player);
                rule.noise.0 += d * d;
                rule.noise.1 += 1;
            }
            *slot = Some(child);
        }
    }
    node.visits[a] += 1;
    node.count += 1;
    node.sum = node.eval
        + node
            .children
            .iter()
            .zip(&node.visits)
            .filter_map(|(c, &n)| c.as_ref().map(|c| f64::from(n) * c.value()))
            .sum::<f64>();
}

/// Creates and evaluates a node, normalizing and sorting priors exactly as the store does.
pub(super) fn make_node<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    state: &G,
    evaluator: &mut E,
) -> RefNode<G::Action> {
    if let Some(u) = state.outcome() {
        return RefNode {
            player: state.to_move(),
            eval: u.0,
            terminal: true,
            actions: vec![],
            priors: vec![],
            children: vec![],
            visits: vec![],
            sum: u.0,
            count: 1,
        };
    }
    let mut actions = Vec::new();
    state.legal_actions(&mut actions);
    let mut out = Vec::new();
    evaluator.evaluate(&[state], &mut out);
    let e = out.pop().unwrap();
    let total: f64 = e.priors.iter().map(|&p| f64::from(p.max(0.0))).sum();
    let normalized: Vec<f32> = e
        .priors
        .iter()
        .map(|&p| (f64::from(p.max(0.0)) / total) as f32)
        .collect();
    let mut order: Vec<usize> = (0..actions.len()).collect();
    order.sort_by(|&a, &b| normalized[b].total_cmp(&normalized[a]));
    let n = actions.len();
    RefNode {
        player: state.to_move(),
        eval: e.value.0,
        terminal: false,
        actions: order.iter().map(|&i| actions[i]).collect(),
        priors: order.iter().map(|&i| f64::from(normalized[i])).collect(),
        children: (0..n).map(|_| None).collect(),
        visits: vec![0; n],
        sum: e.value.0,
        count: 1,
    }
}

/// The reference: sequential halving at the root with the same Gumbel draws, interior tracking, one simulation at a time. Returns the root visits per edge, the played edge, and the root value.
pub fn reference<G: Game<Utility = ZeroSum>, E: Evaluator<G>>(
    state: &G,
    budget: u32,
    m: u32,
    config: Config,
    evaluator: &mut E,
) -> (Vec<u32>, usize, f64) {
    let mut rule = Rule::new(config.transform);
    let mut root = make_node(state, evaluator);
    let mut rng = Rng::new(config.seed);
    let g: Vec<f64> = (0..root.actions.len()).map(|_| rng.gumbel()).collect();
    let mut ranked: Vec<(usize, f64)> = (0..root.actions.len())
        .filter(|&a| root.priors[a] > 0.0)
        .map(|a| (a, g[a] + root.priors[a].ln()))
        .collect();
    ranked.sort_by(|x, y| y.1.total_cmp(&x.1).then(x.0.cmp(&y.0)));
    let m = m.min(ranked.len() as u32);
    let candidates: Vec<usize> = ranked.iter().take(m as usize).map(|&(a, _)| a).collect();
    let schedule = considered_visits(m, budget);
    let score = |root: &RefNode<G::Action>, rule: &Rule, a: usize| {
        let (q, scale) = root.completed(rule);
        g[a] + root.priors[a].ln() + scale * q[a]
    };
    let mut survivors = candidates.clone();
    let mut start = 0;
    while let Some(&target) = schedule.get(start) {
        let run = schedule[start..]
            .iter()
            .take_while(|&&v| v == target)
            .count();
        // A run shorter than the survivors starts a phase: the best by score at this moment survive, ties to the lower edge.
        if !config.reconsider && run < survivors.len() {
            survivors.sort_by(|&a, &b| {
                score(&root, &rule, b)
                    .total_cmp(&score(&root, &rule, a))
                    .then(a.cmp(&b))
            });
            survivors.truncate(run);
        }
        for _ in 0..run {
            let a = survivors
                .iter()
                .copied()
                .filter(|&a| root.visits[a] == target)
                .fold(None, |best: Option<(usize, f64)>, a| {
                    let s = score(&root, &rule, a);
                    match best {
                        Some((_, bs)) if bs >= s => best,
                        _ => Some((a, s)),
                    }
                })
                .unwrap()
                .0;
            descend(&mut root, a, state.clone(), &mut rule, evaluator);
        }
        start += run;
    }
    let most = candidates.iter().map(|&a| root.visits[a]).max().unwrap();
    let played = candidates
        .iter()
        .copied()
        .filter(|&a| root.visits[a] == most)
        .fold(None, |best: Option<(usize, f64)>, a| {
            let s = score(&root, &rule, a);
            match best {
                Some((_, bs)) if bs >= s => best,
                _ => Some((a, s)),
            }
        })
        .unwrap()
        .0;
    (root.visits.clone(), played, root.value())
}
