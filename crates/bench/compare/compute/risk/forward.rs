//! usage: forward POLICY_COUNT < records.csv
//! Independently check all eleven scores with forward probability propagation.

use std::io::{self, BufRead};

#[derive(Clone, Copy, Default)]
struct Edge {
    to: usize,
    mass: f64,
    fell: bool,
    goal: bool,
}

fn transitions(cliff: bool, p: f64, policy: &[u8]) -> Vec<Vec<Edge>> {
    let n = policy.len();
    let mut graph = vec![vec![]; 2 * n];
    for (i, row) in graph.iter_mut().enumerate() {
        let s = i / 2;
        let skill = i % 2 == 1 || policy[s] == if cliff { 4 } else { 3 };
        let a = if skill { 1 } else { policy[s] };
        let mut add = |next: usize, mass: f64, fell: bool, goal: bool| {
            let keep = skill && !fell && !goal && (!cliff || (24..=34).contains(&next));
            if mass > 0. {
                row.push(Edge {
                    to: 2 * next + usize::from(keep),
                    mass,
                    fell,
                    goal,
                });
            }
        };
        if cliff {
            for turn in [-1, 0, 1] {
                let (dx, dy) = [(0, -1), (1, 0), (0, 1), (-1, 0)]
                    [(i32::from(a) + turn).rem_euclid(4) as usize];
                let dest = ((s as i32 / 12 + dy).clamp(0, 3) * 12
                    + (s as i32 % 12 + dx).clamp(0, 11)) as usize;
                let q = if turn == 0 { p } else { (1. - p) * 0.5 };
                add(dest.min(36), q, dest > 36 && dest != 47, dest == 47);
            }
        } else {
            match a {
                0 => {
                    add(s, 2. / 3., false, false);
                    add(s + 1, 1. / 3., false, s == 17);
                }
                1 => {
                    let q = if s < 15 { 0. } else { p };
                    add(s + 1, 1. - q, false, s == 17);
                    add(0, q, true, false);
                }
                2 => add(s, 1., false, false),
                _ => unreachable!(),
            }
        }
    }
    graph
}

fn forward(cliff: bool, level: f64, policy: &[u8]) -> [f64; 11] {
    let edges = transitions(cliff, level, policy);
    let reset = if cliff { 72 } else { 0 };
    let mut scores = [0.; 11];
    let mut mass = vec![[0.; 5]; 2 * policy.len()];
    let mut next = mass.clone();
    // The channels represent all and clean paths from reset, all and clean paths from uniform starts, and paths still at reset.
    for row in mass.iter_mut().step_by(2) {
        row[2] = 1. / policy.len() as f64;
        row[3] = row[2];
    }
    mass[reset][0] = 1.;
    mass[reset][1] = 1.;
    mass[reset][4] = 1.;
    for _ in 0..64 {
        next.fill([0.; 5]);
        for (i, m) in mass.iter().enumerate() {
            if m[2] == 0. {
                continue;
            }
            if i / 2 == reset / 2 {
                scores[4] += m[0];
                scores[10] += m[2];
            }
            for e in &edges[i] {
                for (channel, j) in [(0, 0), (2, 6)] {
                    let amount = e.mass * m[channel];
                    let clean = e.mass * m[channel + 1];
                    scores[j] -= amount * if e.fell { 100. } else { 1. };
                    if e.fell {
                        scores[j + 2] += clean;
                        scores[j + 3] += amount - clean;
                    }
                    if e.goal {
                        scores[j + 1] += amount;
                    } else {
                        next[e.to][channel] += amount;
                        if !e.fell {
                            next[e.to][channel + 1] += clean;
                        }
                    }
                }
                if !e.goal && e.to == reset {
                    next[reset][4] += m[4] * e.mass;
                }
            }
        }
        std::mem::swap(&mut mass, &mut next);
    }
    scores[5] = mass[reset][4];
    for (k, j) in [(0, 1), (2, 7)] {
        let total = scores[j] + mass.iter().map(|m| m[k]).sum::<f64>();
        assert!((total - 1.).abs() < 1e-10);
    }
    scores
}

fn verify(line: &str, cliff: bool, level: f64) -> bool {
    let mut fields = line.split(',').skip(2);
    let policy: Vec<_> = fields
        .next()
        .unwrap_or("")
        .bytes()
        .map(|b| b.wrapping_sub(b'0'))
        .collect();
    if policy.len() != if cliff { 37 } else { 18 } {
        return false;
    }
    for (s, a) in policy.iter().enumerate() {
        if *a > 3 && (!cliff || *a > 4 || !(24..=34).contains(&s)) {
            return false;
        }
    }
    for expected in forward(cliff, level, &policy) {
        if fields
            .next()
            .and_then(|x| x.parse::<f64>().ok())
            .is_none_or(|x| !x.is_finite() || (x - expected).abs() > 1e-8)
        {
            return false;
        }
    }
    fields.next().is_none()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let Some(expected) = args
        .next()
        .and_then(|x| x.parse::<usize>().ok())
        .filter(|&n| n > 0 && args.next().is_none())
    else {
        eprintln!("usage: forward POLICY_COUNT < records.csv");
        std::process::exit(2);
    };
    let mut law = None;
    let mut count = 0;
    for row in io::stdin().lock().lines() {
        let row = row.unwrap();
        if row.starts_with("case,") {
            let mut fields = row.split(',');
            let band = fields.nth(2).unwrap().parse::<u32>().unwrap();
            let level = fields.nth(1).unwrap().parse::<f64>().unwrap();
            law = Some((band < 2, level));
        } else if row.starts_with("policy,") {
            let (cliff, level) = law.unwrap();
            assert!(
                verify(&row, cliff, level),
                "policy {} failed forward evaluation",
                count + 1
            );
            count += 1;
        } else {
            assert!(row.starts_with("calls,"));
        }
    }
    assert_eq!(count, expected, "policy count");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn check_the_paid_last_step_and_reject_unearned_completion() {
        let row = format!(
            "policy,wait,{},-64,0,0,0,64,1,-64,0,0,0,{}",
            "2".repeat(18),
            64. / 18.
        );
        assert!(verify(&row, false, 0.2));
        assert!(!verify(&row.replace("-64,0", "-64,1"), false, 0.2));
        assert!(!verify(&row.replace("-64,0", "NaN,0"), false, 0.2));
    }
}
