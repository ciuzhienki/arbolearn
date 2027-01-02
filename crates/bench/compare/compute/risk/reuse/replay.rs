//! usage: replay POLICY_COUNT < records.csv
//! Independently reconstruct every decision and audit state coverage from observed histograms.

use std::{
    collections::BTreeMap,
    io::{self, BufRead},
};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Outcome {
    to: usize,
    length: usize,
    fall: bool,
}

type Row = Vec<(Outcome, usize)>;
type Model = Vec<Row>;

fn empty(n: usize) -> Model {
    vec![vec![]; 5 * n]
}

fn decode(text: &str, n: usize, skills: bool) -> Model {
    let mut result = empty(n);
    for token in text.split_terminator('/') {
        let (key, count) = token.split_once('.').unwrap();
        let v = usize::from_str_radix(key, 16).unwrap();
        let num = usize::from_str_radix(count, 16).unwrap();
        let slot = v / (40 * 19 * 2);
        let event = Outcome {
            to: (v / 38) % 40,
            length: (v / 2) % 19,
            fall: v % 2 == 1,
        };
        let (s, a) = (slot / 5, slot % 5);
        let prim = if n == 18 { 3 } else { 4 };
        if a == prim {
            assert!(skills && (n == 18 || (24..35).contains(&s)));
            assert!(event.length <= if n == 18 { 18 - s } else { 35 - s });
        } else {
            assert!(a < prim && event.length == 1);
        }
        assert!(event.length > 0 && num > 0 && event.to <= n);
        assert!(!event.fall || event.to == if n == 18 { 0 } else { 36 });
        assert!(!result[slot].iter().any(|x| x.0 == event));
        result[slot].push((event, num));
    }
    result
}

fn merge(parts: &[Model], indices: &[usize]) -> Model {
    let mut bins = parts[0].clone();
    for &idx in indices {
        for (row, extra) in bins.iter_mut().zip(&parts[idx]) {
            for &(event, count) in extra {
                if let Some(pair) = row.iter_mut().find(|x| x.0 == event) {
                    pair.1 += count;
                } else {
                    row.push((event, count));
                }
            }
        }
    }
    bins
}

fn counts(row: &Row) -> (usize, usize) {
    (
        row.iter().map(|x| x.1).sum(),
        row.iter().filter(|x| x.0.fall).map(|x| x.1).sum(),
    )
}

fn estimate(total: usize, hits: usize) -> f64 {
    if hits > 0 {
        (hits + 1) as f64 / (total + 2) as f64
    } else {
        1. / ((total + 2) * (total + 2)) as f64
    }
}

// Keep the original distinction between the smoothed immediate fine and the empirical successor. Calculate both terminal preferences together.
fn decide(calibration: &Model, observed: &Model) -> [String; 2] {
    let n = calibration.len() / 5;
    let mut moves = vec![vec![]; 5 * n];
    for (i, terms) in moves.iter_mut().enumerate() {
        let (c, f) = counts(&calibration[i]);
        let (m, k) = counts(&observed[i]);
        let total = c + m;
        let hits = f + k;
        let price = 99. * estimate(total, hits);
        for (event, count) in calibration[i].iter().chain(&observed[i]) {
            let mass = *count as f64 / total as f64;
            let fine = match (hits, event.fall) {
                (0, _) => mass * price,
                (_, true) => (*count as f64 / hits as f64) * price,
                _ => 0.,
            };
            terms.push((*event, mass, fine));
        }
    }
    let mut history = vec![vec![[0.; 2]; n + 1]; 65];
    let mut picked = [String::new(), String::new()];
    for row in &mut history {
        row[n][1] = 64.;
    }
    for t in 1usize..=64 {
        for (s, row) in moves.chunks(5).enumerate() {
            let mut best = [f64::NEG_INFINITY; 2];
            let mut chosen = [0; 2];
            for (a, terms) in row.iter().enumerate() {
                if terms.is_empty() {
                    continue;
                }
                let mut scores = [0.; 2];
                for &(event, mass, fine) in terms {
                    for (k, q) in scores.iter_mut().enumerate() {
                        *q += match t.checked_sub(event.length) {
                            Some(r) => {
                                mass * (history[r][event.to][k] - event.length as f64) - fine
                            }
                            None => -(t as f64) * mass,
                        };
                    }
                }
                for k in 0..2 {
                    if scores[k] > best[k] {
                        best[k] = scores[k];
                        chosen[k] = a;
                    }
                }
            }
            history[t][s] = best;
            if t == 64 {
                for k in 0..2 {
                    picked[k].push((b'0' + chosen[k] as u8) as char);
                }
            }
        }
    }
    picked
}

fn audit(n: usize, setup: &Model, input: &[Model], calls: &[Vec<usize>]) {
    let prim = if n == 18 { 3 } else { 4 };
    let sum = |column| calls.iter().map(|row| row[column]).sum::<usize>();
    let total = |model: &Model| model.iter().map(counts).map(|x| x.0).sum::<usize>();
    let falls = |model: &Model| model.iter().map(counts).map(|x| x.1).sum::<usize>();
    let goals = |model: &Model| {
        model
            .iter()
            .flatten()
            .filter(|x| x.0.to == n)
            .map(|x| x.1)
            .sum::<usize>()
    };
    for (s, row) in calls.iter().enumerate() {
        let mut m = 0;
        for a in 0..prim {
            assert_eq!(counts(&setup[5 * s + a]).0, 8);
            m += counts(&input[0][5 * s + a]).0;
        }
        let skill = &input[0][5 * s + prim];
        assert_eq!(m, row[9]);
        assert_eq!(counts(skill).0, row[5]);
        assert_eq!(
            skill.iter().map(|(x, k)| x.length * k).sum::<usize>(),
            row[6]
        );
        assert_eq!(
            skill
                .iter()
                .filter(|x| x.0.fall && x.0.length > 1)
                .map(|x| x.1)
                .sum::<usize>(),
            row[7]
        );
    }
    assert_eq!(total(&input[1]), sum(6));
    assert_eq!(total(&input[2]), sum(10));
    assert_eq!(total(&input[3]), sum(4));
    assert_eq!(goals(&input[3]), sum(13));
    assert_eq!(falls(&input[3]), sum(14));
    assert_eq!(falls(&input[0]) + falls(&input[2]), sum(15));
    assert_eq!(goals(&input[0]) + goals(&input[2]), sum(16));
}

#[derive(Default)]
struct Coverage {
    rows: usize,
    totals: [usize; 10],
    selected: [usize; 2],
    bias: [f64; 4],
    zero: [usize; 2],
    missed: [f64; 2],
}

// These true primitive risks serve only to audit calibration after all policies in this case are frozen.
fn truth(n: usize, s: usize, a: usize, p: f64) -> f64 {
    if n == 18 {
        return if s >= 15 && a == 1 { p } else { 0. };
    }
    let danger = match s {
        36 => 1,
        25..=34 => 2,
        _ => return 0.,
    };
    match (a + 4 - danger) % 4 {
        0 => p,
        2 => 0.,
        _ => (1. - p) / 2.,
    }
}

impl Coverage {
    fn record(&mut self, setup: &Model, hist: &[Model], p: f64, s: usize, chosen: [usize; 2]) {
        let n = setup.len() / 5;
        let k = if n == 18 { 3 } else { 4 };
        self.rows += 1;
        for a in 0..k {
            let key = s * 5 + a;
            let (mut m, mut hits) = counts(&setup[key]);
            let rate = truth(n, s, a, p);
            for (i, part) in hist.iter().enumerate() {
                let (draws, falls) = counts(&part[key]);
                self.totals[2 * i] += draws;
                self.totals[2 * i + 1] += falls;
                m += draws;
                hits += falls;
                if i == 0 || i == 2 {
                    self.bias[i] += hits as f64 / m as f64 - rate;
                    self.bias[i + 1] += estimate(m, hits) - rate;
                    if hits == 0 {
                        self.zero[i / 2] += 1;
                        self.missed[i / 2] += rate;
                    }
                }
            }
        }
        let (seen, hits) = counts(&hist[0][s * 5 + k]);
        self.totals[8] += seen;
        self.totals[9] += hits;
        for (x, command) in self.selected.iter_mut().zip(chosen) {
            *x += usize::from(command == k);
        }
    }
}

fn main() {
    let count = std::env::args()
        .nth(1)
        .and_then(|s| s.parse::<usize>().ok())
        .expect("usage: replay POLICY_COUNT < records.csv");
    let mut expected = BTreeMap::new();
    let mut stats: BTreeMap<_, Coverage> = BTreeMap::new();
    let (mut n, mut band, mut cap, mut id, mut p) = (0, 0, 0, 0, 0.);
    let mut setup = vec![];
    let mut calls = vec![];
    let mut verified = 0;
    for line in io::stdin().lock().lines() {
        let line = line.unwrap();
        let f: Vec<&str> = line.split(',').collect();
        match f[0] {
            "case" => {
                assert!(expected.is_empty());
                id = f[1].parse::<usize>().unwrap();
                band = f[2].parse::<usize>().unwrap();
                cap = f[3].parse::<usize>().unwrap();
                p = f[4].parse::<f64>().unwrap();
                n = if band < 2 { 37 } else { 18 };
            }
            "setup" => setup = decode(f[1], n, false),
            "calls" => {
                calls = f[2..]
                    .iter()
                    .map(|s| s.split(':').map(|x| x.parse::<usize>().unwrap()).collect())
                    .collect()
            }
            "evidence" => {
                let mode = f[1];
                let h: Vec<_> = f[2..]
                    .iter()
                    .enumerate()
                    .map(|(i, s)| decode(s, n, i == 0))
                    .collect();
                audit(n, &setup, &h, &calls);
                for (pname, jname, extra) in [
                    ("old", "first", &[][..]),
                    ("inner", "inside", &[1][..]),
                    ("after", "later", &[2][..]),
                    ("plain", "joint", &[1, 2][..]),
                    ("extra", "tail", &[1, 2, 3][..]),
                ] {
                    let [plain, joint] = decide(&setup, &merge(&h, extra));
                    expected.insert(format!("{pname}{mode}"), plain);
                    expected.insert(format!("{jname}{mode}"), joint);
                }
                if id >= 6000 {
                    for s in 0..n {
                        let chosen = ["first", "joint"].map(|name| {
                            (expected[&format!("{name}{mode}")].as_bytes()[s] - b'0') as usize
                        });
                        stats
                            .entry((band, cap, mode.to_owned(), s))
                            .or_default()
                            .record(&setup, &h, p, s, chosen);
                    }
                }
            }
            "policy" => {
                assert_eq!(
                    expected.remove(f[1]).as_deref(),
                    Some(f[2]),
                    "draw {id} band {band} cap {cap} rule {}",
                    f[1]
                );
                verified += 1;
            }
            _ => panic!("unknown record"),
        }
    }
    assert_eq!(verified, count);
    assert!(count > 0 && expected.is_empty());
    println!(
        "band\tcap\tmode\tstate\tdraws\tdirect\tdirect_falls\tinside\tinside_falls\tlater\tlater_falls\ttail\ttail_falls\tskills\tskill_falls\tfirst_selected\treuse_selected\tfirst_error\tfirst_posterior_error\treuse_error\treuse_posterior_error\tfirst_clean\treuse_clean\tfirst_hidden_risk\treuse_hidden_risk"
    );
    for ((b, c, m, s), data) in stats {
        print!("{b}\t{c}\t{m}\t{s}\t{}", data.rows);
        for x in data.totals.into_iter().chain(data.selected) {
            print!("\t{x}");
        }
        for x in data.bias {
            print!("\t{x:.9}");
        }
        for x in data.zero {
            print!("\t{x}");
        }
        for x in data.missed {
            print!("\t{x:.9}");
        }
        println!();
    }
}
