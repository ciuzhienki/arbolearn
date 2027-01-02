//! Finite-horizon paired validation after both policies are frozen. The only tasks here have unit environment discounts and shared random draws by slot (grids) or by Bernoulli threshold (Contracts).

use super::*;
use std::collections::BTreeMap;

struct Edge {
    mass: f64,
    next: usize,
    difference: f64,
}

struct Node {
    disagree: bool,
    live: f64,
    edges: Vec<Edge>,
}

#[derive(Default, Clone, Copy, Debug)]
pub(super) struct Moments {
    pub action: f64,
    pub reward: f64,
    pub mean: f64,
    second: f64,
    pub steps: f64,
}

impl Moments {
    pub(super) fn variance(&self) -> f64 {
        (self.second - self.mean * self.mean).max(0.)
    }
}

fn outcomes(world: &Mdp, s: usize, action: Option<usize>) -> Result<&[Branch]> {
    match action {
        Some(a) => {
            let result = row(world, s, a)?;
            if result.iter().any(|e| e.discount != 1.) {
                return Err("validation assumes unit task discounts".into());
            }
            Ok(result)
        }
        None if world.legal(s).is_some_and(|a| a.is_empty()) => Ok(&[]),
        None => Err("missing live action".into()),
    }
}

// A completed policy stays silent while the other continues. In these grids every live row has the same relative slot probabilities in the same order.
fn couple(
    world: &Mdp,
    policies: [&Policy; 2],
    [s, t]: [usize; 2],
    payments: bool,
    mut visit: impl FnMut([usize; 2]) -> usize,
) -> Result<Node> {
    let [left, right] = policies;
    let a = *left.get(s).ok_or("missing incumbent")?;
    let b = *right.get(t).ok_or("missing alternative")?;
    let x = outcomes(world, s, a)?;
    let y = outcomes(world, t, b)?;
    let mut node = Node {
        disagree: a != b,
        live: f64::from(a.is_some()) + f64::from(b.is_some()),
        edges: Vec::new(),
    };
    if x.is_empty() && y.is_empty() {
        return Ok(node);
    }
    if !x.is_empty() && !y.is_empty() && x.len() != y.len() {
        return Err("unmatched draw slots".into());
    }
    let mut add = |mass, next, difference| {
        if mass > 0. {
            node.edges.push(Edge {
                mass,
                next: visit(next),
                difference,
            });
        }
    };
    for i in 0..x.len().max(y.len()) {
        let u = x.get(i);
        let v = y.get(i);
        let p = u.or(v).ok_or("empty slot")?.probability;
        if v.is_some_and(|e| e.probability != p) {
            return Err("unmatched slot weights".into());
        }
        let next = [u.map_or(s, |e| e.next), v.map_or(t, |e| e.next)];
        let r = u.map_or(0., |e| e.reward);
        let q = v.map_or(0., |e| e.reward);
        if payments {
            if p != 1. || !(0.0..=1.0).contains(&r) || !(0.0..=1.0).contains(&q) {
                return Err("expected a deterministic row with a Bernoulli mean".into());
            }
            // A shared uniform lies between the two probabilities exactly when the realized payments differ.
            let mass = (q - r).abs();
            add(mass, next, (q - r).signum());
            add(1. - mass, next, 0.);
        } else {
            add(p, next, q - r);
        }
    }
    Ok(node)
}

fn reachable(world: &Mdp, policies: [&Policy; 2], payments: bool) -> Result<Vec<Node>> {
    let start = [world.start(); 2];
    let mut seen = BTreeMap::from([(start, 0)]);
    let mut queue = vec![start];
    let mut nodes = Vec::new();
    while let Some(&pair) = queue.get(nodes.len()) {
        nodes.push(couple(world, policies, pair, payments, |child| {
            *seen.entry(child).or_insert_with(|| {
                queue.push(child);
                queue.len() - 1
            })
        })?);
    }
    Ok(nodes)
}

// The shared survival draw multiplies the second moment by gamma once. Squaring gamma here would describe deterministic discounting.
fn backup(node: &Node, previous: &[Moments]) -> Result<Moments> {
    let mut value = Moments {
        steps: node.live,
        ..Moments::default()
    };
    for &Edge {
        mass,
        next,
        difference: d,
    } in &node.edges
    {
        let child = previous.get(next).ok_or("missing product state")?;
        value.action += mass * GAMMA * child.action;
        value.reward += mass * if d != 0. { 1. } else { GAMMA * child.reward };
        value.mean += mass * (d + GAMMA * child.mean);
        value.second += mass * (d * d + GAMMA * (2. * d * child.mean + child.second));
        value.steps += mass * GAMMA * child.steps;
    }
    if node.disagree {
        value.action = 1.;
    }
    Ok(value)
}

pub(super) fn estimate(
    world: &Mdp,
    policies: [&Policy; 2],
    payments: bool,
    horizon: usize,
) -> Result<Moments> {
    let nodes = reachable(world, policies, payments)?;
    let mut prior = vec![Moments::default(); nodes.len()];
    let mut current = prior.clone();
    for _ in 0..horizon {
        for (target, node) in current.iter_mut().zip(&nodes) {
            *target = backup(node, &prior)?;
        }
        std::mem::swap(&mut prior, &mut current);
    }
    let result = *prior.first().ok_or("empty product")?;
    if !(0.0..=1. + 1e-12).contains(&result.action)
        || !(0.0..=result.action + 1e-12).contains(&result.reward)
        || !result.second.is_finite()
        || result.second + 1e-10 < result.mean.powi(2)
    {
        return Err("invalid paired moment".into());
    }
    Ok(result)
}
