//! Rebuild decisions from the paid rows using explicit outcome lists and a separate Bellman sweep.

use super::model::{Meter, Paid, Plan, Rule, Schedule};

fn cost(row: &[u8], state: usize, values: &[f64]) -> f64 {
    let falls = row.iter().filter(|&&x| x >= 64).count();
    let m = row.len() as f64;
    let price = if falls > 0 {
        1. + 99. * ((falls + 1) as f64 / (m + 2.))
    } else if row.iter().all(|&x| usize::from(x) == state) {
        1. + 99. / 16.
    } else {
        1. + 99. * (1. / (m + 2.).powi(2))
    };
    row.iter()
        .fold(price * m, |q, &x| q + values[usize::from(x % 64)])
        / m
}

fn connected(rows: &[Vec<u8>], p: usize) -> Vec<bool> {
    let n = rows.len() / p;
    let mut hit = vec![false; n + 1];
    hit[n] = true;
    loop {
        let mut change = false;
        for (i, events) in rows.iter().enumerate() {
            if !hit[i / p] && events.iter().any(|e| hit[usize::from(*e % 64)]) {
                hit[i / p] = true;
                change = true;
            }
        }
        if !change {
            return hit;
        }
    }
}

pub struct Initial {
    visits: Vec<f64>,
    actions: Vec<usize>,
    marked: Vec<bool>,
    values: Vec<f64>,
}

impl Initial {
    pub fn new(p: usize, reset: usize, bank: &[u8], policy: &[usize]) -> Self {
        let n = policy.len();
        let rows: Vec<_> = bank
            .as_chunks::<8>()
            .0
            .iter()
            .map(|r| r[..2].to_vec())
            .collect();
        let chosen: Vec<_> = policy
            .iter()
            .enumerate()
            .map(|(s, a)| rows[s * p + a].clone())
            .collect();
        let path = connected(&chosen, 1);
        let mut visits = vec![0.; n];
        let mut mass = vec![0.; n + 1];
        mass[reset] = 1.;
        let mut values = vec![0.; n + 1];
        values[n] = -64.;
        for t in 0..64 {
            let mut after = vec![0.; n + 1];
            for (s, events) in chosen.iter().enumerate() {
                visits[s] += mass[s];
                for &e in events {
                    after[usize::from(e % 64)] += mass[s] * 0.5;
                }
            }
            mass = after;
            if t < 63 {
                let old = values.clone();
                for (s, menu) in rows.chunks_exact(p).enumerate() {
                    values[s] = menu
                        .iter()
                        .map(|row| cost(row, s, &old))
                        .fold(f64::INFINITY, f64::min);
                }
            }
        }
        let marked = rows
            .chunks_exact(p)
            .enumerate()
            .map(|(s, menu)| !path[s] || menu.iter().flatten().any(|&e| e >= 64))
            .collect();
        Self {
            visits,
            actions: policy.to_vec(),
            marked,
            values,
        }
    }

    fn candidate(
        &self,
        menu: &[Vec<u8>],
        s: usize,
        rule: Rule,
        meter: &mut Meter,
    ) -> Option<usize> {
        let event = menu
            .iter()
            .find_map(|a| a.iter().rev().find(|&&x| x >= 64))?;
        let original = menu
            .iter()
            .enumerate()
            .map(|(i, r)| (i, cost(r, s, &self.values)))
            .min_by(|a, b| a.1.total_cmp(&b.1))?
            .0;
        let mut plus = menu[original].clone();
        if plus.len() >= 8 {
            return None;
        }
        if rule == Rule::Flip {
            meter.tests += 1;
            plus.push(*event);
            let updated = cost(&plus, s, &self.values);
            if !menu
                .iter()
                .enumerate()
                .any(|(i, r)| i != original && cost(r, s, &self.values) < updated)
            {
                return None;
            }
            meter.changes += 1;
        }
        Some(original)
    }
}

pub fn verify(
    witness: Option<&Initial>,
    order: &[usize],
    schedule: (Schedule, Rule),
    reset: usize,
    p: usize,
    bank: &[u8],
    fitted: (&Paid, &Plan),
) {
    let (paid, fit) = fitted;
    let (mode, rule) = schedule;
    let mut rows: Vec<_> = bank
        .as_chunks::<8>()
        .0
        .iter()
        .map(|r| r[..2].to_vec())
        .collect();
    let reserve = match mode {
        Schedule::Fixed(0) | Schedule::Check => 0,
        Schedule::Fixed(1) => fit.trace.len().div_ceil(2),
        Schedule::Fixed(2) | Schedule::Occupied => fit.trace.len(),
        _ => unreachable!(),
    };
    let check = mode == Schedule::Check;
    let fixed = matches!(mode, Schedule::Fixed(_));
    let start = if mode == Schedule::Occupied { 6 * p } else { 0 };
    let mut meter = Meter::default();
    let mut urgent = 0;
    let mut selected = vec![None; rows.len() / p];
    for (step, &observed) in fit.trace.iter().enumerate() {
        let mut best = None;
        let mut ranks = vec![(9, 0., 0); rows.len()];
        for (s, menu) in rows.chunks_exact(p).enumerate() {
            let visits = if !fixed {
                witness.unwrap().visits[s]
            } else {
                0.
            };
            let active = visits > 0. && (!check || witness.unwrap().marked[s]);
            let alert = check
                && active
                && menu.iter().flatten().any(|&e| e >= 64)
                && !menu
                    .iter()
                    .any(|r| r.iter().all(|&e| e < 64) && r.iter().any(|&e| usize::from(e) != s));
            if rule != Rule::Skip
                && step >= start
                && (step == start || usize::from(fit.trace[step - 1]) / p == s)
            {
                meter.updates += 1;
                selected[s] = if active {
                    witness.unwrap().candidate(menu, s, rule, &mut meter)
                } else {
                    None
                };
            }
            for (a, row) in menu.iter().enumerate() {
                let t = row.len();
                if t == 8 {
                    continue;
                }
                let w = visits / (1 + t) as f64;
                ranks[s * p + a] = if alert && row.iter().all(|&x| x < 64) {
                    (0, 0., t)
                } else if step < reserve && s == reset {
                    (1, 0., t)
                } else if selected[s] == Some(a) {
                    (2, -w, t)
                } else if active && (check || witness.unwrap().actions[s] == a) {
                    (3, -w, 0)
                } else {
                    (4, 0., t)
                };
            }
        }
        if !fixed && ranks.iter().all(|r| r.0 >= 4) {
            let goal = connected(&rows, p);
            for (i, r) in ranks.iter_mut().enumerate() {
                r.0 += usize::from(goal[i / p]);
            }
        }
        for &i in order {
            if best.is_none_or(|old| ranks[i] < ranks[old]) {
                best = Some(i);
            }
        }
        let i = best.unwrap();
        assert_eq!(i, usize::from(observed));
        urgent += usize::from(ranks[i].0 == 0);
        meter.assignments += usize::from(ranks[i].0 == 2);
        let t = rows[i].len();
        rows[i].push(bank[8 * i + t]);
    }
    assert_eq!(meter, paid.meter);
    assert_eq!(urgent, paid.probes);
    assert_eq!(paid.checks, usize::from(check) * fit.trace.len());
}
