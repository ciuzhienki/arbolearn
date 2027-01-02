//! Read only paid prefixes from the two stored wait panels.

use super::*;
use crate::{Law, Task, diagnose, forward, score};
use std::collections::HashMap;
use std::io::{self, BufRead, Write};

#[derive(Clone, Copy, PartialEq)]
enum Price {
    Ordinary,
    Anchor,
    Late,
    Mask,
    Flat,
}

fn price(r: &mut Row, s: usize, rule: Price) {
    if rule == Price::Ordinary || r.hits > 0 {
        return;
    }
    anchor_wait(r, s);
    // Distinguish a newly observed departure from the price change it causes.
    if rule == Price::Flat || (matches!(rule, Price::Late | Price::Mask) && r.next[..2] == [s, s]) {
        r.cost = 1. + 99. / 16.;
        if rule == Price::Mask {
            r.next.fill(s);
            r.support = 1 << s;
        }
    }
}

fn fit_paid(mut rows: Vec<Row>, p: usize, rule: Price) -> [Vec<usize>; 5] {
    let mut graph = vec![0; rows.len() / p];
    for (i, r) in rows.iter_mut().enumerate() {
        price(r, i / p, rule);
        graph[i / p] |= r.support;
    }
    let mut plan = Plan {
        missing: (graph.len() + 1) as u32 - route(&graph).count_ones(),
        ..Plan::default()
    };
    finite(&rows, p, &mut plan);
    let mut choices = std::array::from_fn(|_| plan.repaired.clone());
    for (s, &a) in plan.repaired.iter().enumerate() {
        let i = s * p + a;
        let pure = |r: &Row| r.hits == 0 && r.support == 1 << s;
        if !pure(&rows[i]) {
            continue;
        }
        // A pure wait cannot repair a route. Only exchange it for a wait at the same price.
        assert_eq!(plan.raw[s], a);
        for j in s * p..(s + 1) * p {
            if !pure(&rows[j]) || rows[j].cost != rows[i].cost {
                continue;
            }
            if plan.q[j].total_cmp(&plan.q[i]).is_eq() {
                if rows[j].next.len() == rows[i].next.len() {
                    choices[1][s] = j % p;
                }
                choices[2][s] = j % p;
            }
            choices[3][s] = choices[3][s].min(j % p);
            choices[4][s] = j % p;
        }
    }
    choices
}

fn bytes(text: &str) -> Vec<u8> {
    (0..text.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&text[i..i + 2], 16).unwrap())
        .collect()
}

fn paid(
    bank: &[u8],
    p: usize,
    reset: usize,
    initial: &[usize],
    record: &[&str],
) -> (Vec<Row>, usize, usize) {
    let mut rows = vec![Row::default(); bank.len() / 8];
    for (r, outcomes) in rows.iter_mut().zip(bank.chunks_exact(8)) {
        r.add(outcomes[0]);
        r.add(outcomes[1]);
    }
    let mut probes = 0;
    let mut exits = Vec::new();
    let mut flags = vec![false; rows.len()];
    let weights = priorities(&rows, p, reset, initial, Check);
    for choice in bytes(&record[12][1..]) {
        let j = usize::from(choice);
        let t = rows[j].next.len();
        assert!(t < 8);
        let x = bank[j * 8 + t];
        if record[5] == "Check" {
            checks(&rows, p, &mut flags);
            if flags[j] && weights[j] > 0. {
                probes += 1;
                if x < 64 && usize::from(x) != j / p {
                    exits.push(j);
                }
            }
        }
        rows[j].add(x);
    }
    assert_eq!(probes, record[3].parse::<usize>().unwrap());
    let kept = exits.iter().filter(|&&i| rows[i].hits == 0).count();
    (rows, exits.len(), kept)
}

fn evaluate(law: &Law, policy: &[usize]) -> (u8, [f64; 11]) {
    let actions: Vec<_> = policy.iter().map(|&v| v as u8).collect();
    let y = score::evaluate(law, policy);
    let z = forward::forward(law.task == Task::Cliff, law.level, &actions);
    for (a, b) in y.iter().zip(z) {
        assert!((a - b).abs() < 1e-8);
    }
    (diagnose(law, policy)[1], y)
}

pub fn run() {
    let mut input = io::stdin().lock().lines().map(Result::unwrap);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for index in 0.. {
        let Some(line) = input.next() else { break };
        let head: Vec<_> = line.split_whitespace().collect();
        assert_eq!(head[0].parse::<usize>().unwrap(), index);
        let task = if index % 6 < 2 {
            Task::Cliff
        } else {
            Task::Bridge
        };
        let law = Law {
            task,
            level: head[1].parse().unwrap(),
        };
        let bank = bytes(head[2]);
        let p = task.primitives();
        assert_eq!(bank.len(), 8 * p * task.live());
        let lines: Vec<_> = input.by_ref().take(29).collect();
        let entries: Vec<Vec<_>> = lines
            .iter()
            .map(|s| s.split_whitespace().collect())
            .collect();
        let initial: Vec<_> = entries[0][13]
            .bytes()
            .map(|b| usize::from(b - b'0'))
            .collect();
        let mut seen = HashMap::new();
        for (j, record) in entries.iter().enumerate() {
            let (cap, arm) = (record[4], record[5]);
            let anchored = match arm {
                "B" => "B",
                "Menu" => "Anchor",
                "Check" => "Both",
                _ => continue,
            };
            let (rows, exits, kept) = paid(&bank, p, task.reset(), &initial, record);
            writeln!(out, "{index} {cap} {arm} {} {exits} {kept}", record[3]).unwrap();
            for (price, label) in [
                (Price::Ordinary, arm),
                (Price::Anchor, anchored),
                (Price::Late, "Late"),
                (Price::Mask, "Mask"),
                (Price::Flat, "Flat"),
            ] {
                if arm == "B" && price != Price::Ordinary {
                    break;
                }
                let choices = fit_paid(rows.clone(), p, price);
                for (order, policy) in choices.iter().enumerate() {
                    if order > 0 && !matches!(price, Price::Ordinary | Price::Anchor) {
                        break;
                    }
                    let (trap, y) = *seen
                        .entry(policy.clone())
                        .or_insert_with(|| evaluate(&law, policy));
                    let digits: String =
                        policy.iter().map(|&a| char::from(b'0' + a as u8)).collect();
                    if order == 0 && matches!(price, Price::Ordinary | Price::Anchor) {
                        let expected = &entries[j + usize::from(price == Price::Anchor)];
                        assert_eq!(
                            (expected[5], expected[12], expected[13]),
                            (label, record[12], digits.as_str())
                        );
                        assert_eq!(expected[15].parse::<u8>().unwrap(), trap);
                        for (a, b) in y.iter().zip(&expected[17..]) {
                            assert!((a - b.parse::<f64>().unwrap()).abs() < 1e-8);
                        }
                    }
                    writeln!(
                        out,
                        "{label} {order} {digits} {trap} {} {} {}",
                        y[0], y[1], y[2]
                    )
                    .unwrap();
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn row(outcomes: &[u8]) -> Row {
        let mut r = Row::default();
        for &x in outcomes {
            r.add(x);
        }
        r
    }

    #[test]
    fn reverse_only_equal_waits() {
        let paid = vec![row(&[0, 0]), row(&[64, 64]), row(&[0, 0])];
        let chosen = |r, mode| fit_paid(r, 3, mode).map(|x| x[0]);
        assert_eq!(chosen(paid.clone(), Price::Anchor), [0, 2, 2, 0, 2]);
        let mut more = paid;
        more[0] = row(&[0; 4]);
        assert_eq!(chosen(more.clone(), Price::Ordinary), [0; 5]);
        assert_eq!(chosen(more.clone(), Price::Anchor), [0, 0, 2, 0, 2]);
        more[2] = row(&[1, 1]);
        assert_eq!(chosen(more, Price::Anchor), [2; 5]);
    }

    #[test]
    fn a_later_fall_cancels_a_clean_exit() {
        let mut bank = vec![0; 24];
        bank[2] = 1;
        bank[3] = 64;
        bank[8..10].fill(64);
        let mut record = [""; 13];
        record[3] = "1";
        record[5] = "Check";
        record[12] = ".00";
        let (rows, exits, kept) = paid(&bank, 3, 0, &[0], &record);
        assert_eq!((exits, kept, rows[0].hits), (1, 1, 0));
        record[12] = ".0000";
        let (_, exits, kept) = paid(&bank, 3, 0, &[0], &record);
        assert_eq!((exits, kept), (1, 0));
    }

    #[test]
    fn keep_departure_separate_from_price() {
        let reprice = |x: &[u8], rule| {
            let mut r = row(x);
            price(&mut r, 0, rule);
            (r.cost, r.support, r.next)
        };
        let late = [0, 0, 0, 0, 0, 1];
        let early = [1, 0, 0, 0, 0, 0];
        assert_eq!(reprice(&late, Price::Anchor).0, 1. + 99. / 64.);
        assert_eq!(
            reprice(&late, Price::Late),
            (7.1875, 3, late.map(usize::from).to_vec())
        );
        assert_eq!(reprice(&late, Price::Mask), (7.1875, 1, vec![0; 6]));
        assert_eq!(reprice(&early, Price::Late).0, 1. + 99. / 64.);
        assert_eq!(
            reprice(&early, Price::Flat),
            (7.1875, 3, early.map(usize::from).to_vec())
        );
        let hit = [0, 0, 1, 64];
        for rule in [Price::Anchor, Price::Late, Price::Mask, Price::Flat] {
            assert_eq!(reprice(&hit, rule), reprice(&hit, Price::Ordinary));
        }
    }
}
