//! Derive the two skill slots from one primitive empirical model.

use super::{Branch, GAMMA, LIMIT, Mdp, Result, Skills, View, oracle};
use arbolearn::utility::Backup;
use std::collections::BTreeMap;

#[derive(Default)]
struct Moment {
    mass: f64,
    reward: f64,
    discount: f64,
}

// The final factor of gamma belongs to the planner. Taking a conditional
// mean per endpoint keeps the expected backup for any continuation there.
fn extend(head: &[Branch], previous: &[Vec<Branch>], updates: &mut usize) -> Result<Vec<Branch>> {
    let mut table = BTreeMap::new();
    let mut add = |next, p: f64, edge: Backup<f64>| {
        let total = table.entry(next).or_insert_with(Moment::default);
        total.mass += p;
        total.reward += p * edge.reward;
        total.discount += p * edge.discount;
        *updates += 1;
    };
    for b in head {
        let first = Backup {
            reward: b.reward,
            discount: b.discount,
        };
        let suffix = previous.get(b.next).ok_or("unknown successor")?;
        if suffix.is_empty() {
            add(b.next, b.probability, first);
            continue;
        }
        let charged = Backup {
            discount: first.discount * GAMMA,
            ..first
        };
        for tail in suffix {
            let edge = charged.then(Backup {
                reward: tail.reward,
                discount: tail.discount,
            });
            add(tail.next, b.probability * tail.probability, edge);
        }
    }
    let mut out = Vec::with_capacity(table.len());
    for (next, row) in table {
        let discount = row.discount / row.mass;
        if !(0.0..=1.0 + 1e-12).contains(&discount) {
            return Err("invalid merged discount".into());
        }
        out.push(Branch {
            probability: row.mass,
            next,
            reward: row.reward / row.mass,
            discount: discount.min(1.),
        });
    }
    Ok(out)
}

pub(super) struct Graphs {
    pub(super) values: Vec<f64>,
    pub(super) primitive: Mdp,
    pub(super) alias: Mdp,
    pub(super) full: Mdp,
    pub(super) updates: usize,
    pub(super) starts: usize,
    pub(super) endpoints: usize,
}

impl Graphs {
    // Independently unfold the command one primitive at a time. Compare at
    // two distinct bootstraps to detect a misplaced final discount.
    pub(super) fn check(&self, source: &Skills<usize>) -> Result<f64> {
        let primitive = &self.primitive;
        let mut commands = Vec::new();
        for s in 0..primitive.states() {
            let view = View::new(s, primitive.legal(s).ok_or("unknown state")?);
            commands.push(oracle::primitive(source, &view, true)?);
        }
        let slot = self.full.actions() - 1;
        let mut largest = 0f64;
        for bootstrap in [&self.values, &vec![1.; primitive.states()]] {
            let mut tail = bootstrap.clone();
            for _ in 0..LIMIT {
                let mut head = bootstrap.clone();
                for (s, (&command, value)) in commands.iter().zip(&mut head).enumerate() {
                    if let Some(a) = command {
                        *value = primitive.action_value(s, a, GAMMA, &tail)?;
                    }
                }
                tail = head;
            }
            for (s, expected) in tail.into_iter().enumerate() {
                if self.full.outcomes(s, slot).is_some() {
                    let got = self.full.action_value(s, slot, GAMMA, bootstrap)?;
                    let error = (got - expected).abs();
                    if error > 1e-10 * (1. + expected.abs()) {
                        return Err(format!("skill prediction mismatch at key {s}").into());
                    }
                    largest = largest.max(error);
                }
            }
        }
        Ok(largest)
    }
}

pub(super) fn graphs(base: &Mdp, source: &Skills<usize>) -> Result<Graphs> {
    let [skill] = source.entries() else {
        return Err("expected one skill".into());
    };
    if skill.id != base.actions() {
        return Err("expected next free option slot".into());
    }
    let mut start = Vec::new();
    let mut running = Vec::new();
    let mut primitive = Vec::new();
    let mut uniform = Vec::new();
    for key in 0..base.states() {
        let legal = base.legal(key).ok_or("unknown state")?;
        let view = View::new(key, legal);
        let entry = oracle::primitive(source, &view, false)?;
        let command = oracle::primitive(source, &view, true)?;
        if entry.is_some() && entry != command {
            return Err("a start changed its first command".into());
        }
        start.push(entry);
        running.push(command);
        let mut slots = vec![Vec::new(); base.actions() + 1];
        let mut row = vec![0.; base.actions() + 1];
        for &a in legal {
            *slots.get_mut(a).ok_or("bad slot")? =
                base.outcomes(key, a).ok_or("missing branch")?.to_vec();
            *row.get_mut(a).ok_or("bad slot")? = 1. / legal.len() as f64;
        }
        primitive.push(slots);
        uniform.push(row);
    }
    // All three constructors normalize the very same input rows exactly once.
    let mut alias = primitive.clone();
    for (s, (slots, &entry)) in alias.iter_mut().zip(&start).enumerate() {
        if let Some(a) = entry {
            *slots.last_mut().ok_or("missing slot")? =
                base.outcomes(s, a).ok_or("missing primitive")?.to_vec();
        }
    }
    let primitive = Mdp::new(base.start(), primitive)?;
    let values = primitive.evaluate_mixture(&uniform, GAMMA, LIMIT)?;
    let mut full = alias.clone();
    let mut previous = vec![Vec::new(); base.states()];
    let mut updates = 0;
    for _ in 0..LIMIT {
        let mut next = vec![Vec::new(); base.states()];
        for (s, (&action, row)) in running.iter().zip(&mut next).enumerate() {
            if let Some(a) = action {
                *row = extend(
                    primitive.outcomes(s, a).ok_or("missing primitive")?,
                    &previous,
                    &mut updates,
                )?;
            }
        }
        previous = next;
    }
    let mut starts = 0;
    let mut endpoints = 0;
    for ((row, a), law) in full.iter_mut().zip(&start).zip(previous) {
        if a.is_some() {
            *row.last_mut().ok_or("missing final slot")? = law;
            starts += 1;
            endpoints += row.last().ok_or("missing endpoint")?.len();
        }
    }
    let alias = Mdp::new(base.start(), alias)?;
    let full = Mdp::new(base.start(), full)?;
    for (s, a) in start.iter().enumerate() {
        for &p in primitive.legal(s).ok_or("bad key")? {
            assert_eq!(primitive.outcomes(s, p), alias.outcomes(s, p));
            assert_eq!(primitive.outcomes(s, p), full.outcomes(s, p));
        }
        assert_eq!(alias.legal(s), full.legal(s));
        assert_eq!(
            alias.outcomes(s, skill.id),
            a.and_then(|p| primitive.outcomes(s, p))
        );
    }
    Ok(Graphs {
        values,
        primitive,
        alias,
        full,
        updates,
        starts,
        endpoints,
    })
}
