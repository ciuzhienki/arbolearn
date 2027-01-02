//! Held-out graph structures and the bitwise action table.

use super::{Branch, Error, Mdp, Solution, step};
use std::fmt::Write;

pub(super) fn service(everywhere: bool) -> Result<Mdp, Error> {
    let mut rows = Vec::new();
    for state in 0..128 {
        let reward = 0.08 * (1. - f64::from(state as u32) / 127.);
        let run = if state == 127 {
            vec![]
        } else {
            vec![
                Branch::new(0.9, state, reward),
                Branch::new(0.1, state + 1, reward),
            ]
        };
        let reset = if state == 127 || everywhere {
            step(0, -0.4)
        } else {
            vec![]
        };
        rows.push(vec![step(128, 1.), run, reset]);
    }
    rows.push(vec![vec![]; 3]);
    Mdp::new(0, rows)
}

pub(super) fn dense() -> Result<Mdp, Error> {
    let full = super::mixing(128, 128)?;
    let mut rows = vec![vec![step(128, 1.), vec![]]];
    for s in 1..128 {
        rows.push(
            (0..2)
                .map(|a| full.outcomes(s, a).unwrap().to_vec())
                .collect(),
        );
    }
    rows.push(vec![vec![]; 2]);
    Mdp::new(0, rows)
}

pub(super) fn details(name: &str, limit: usize, model: &Mdp, base: &Solution) {
    let mut bits = String::new();
    for (&value, &action) in base.values.iter().zip(&base.actions) {
        write!(
            &mut bits,
            "{:016x}{:02x}",
            value.to_bits(),
            action.unwrap_or(255)
        )
        .unwrap();
    }
    println!(
        "result\t{name}\t{limit}\t{}\t{:016x}\t{bits}",
        model.table_bytes(),
        base.residual.to_bits()
    );
}
