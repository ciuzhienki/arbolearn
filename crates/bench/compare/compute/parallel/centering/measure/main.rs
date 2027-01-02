//! Compare the training signals on one and sixteen packets, keeping the same bounded scalar.

mod baseline;
mod clocks;
#[path = "../../endpoints/measure/baselines.rs"]
pub mod dense;
#[path = "../../endpoints/measure/input.rs"]
pub mod input;
#[path = "../../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;
mod score;
#[path = "../../../../../../../examples/posterior/service.rs"]
pub mod service;

use arbolearn::rng::Rng;
use baseline::Literal;
use clocks::Observation;
use input::{HIGH, Inputs, LOW};
use score::{NAMES, Stats, Truth, fold};
use std::{env, fmt::Display, path::Path};

const REPEATS: usize = 16;

fn list<T: Display>(it: impl IntoIterator<Item = T>) -> String {
    it.into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn run(data: &Inputs, online: bool, first: bool, seeds: [u64; 3]) {
    let mut draws = Rng::new(seeds[0]);
    let mut other = Rng::new(seeds[1]);
    let mut packets = Vec::with_capacity(data.rows.len() * REPEATS);
    let mut hash = 0;
    let mut visits = 0;
    let mut truths = Vec::new();
    for (i, row) in data.rows.iter().enumerate() {
        if online || first {
            println!("MENU {i} {} {}", list(&row.prior), list(&row.multipliers));
        }
        for ((&p, &m), &q) in row.prior.iter().zip(&row.multipliers).zip(&row.scores) {
            fold(&mut hash, p);
            fold(&mut hash, m);
            fold(&mut hash, q.to_bits());
        }
        let truth = Truth::new(row);
        let check: f64 = truth
            .target
            .iter()
            .zip(&row.scores)
            .map(|(t, q)| t * q)
            .sum();
        assert!((check - row.mean).abs() < 1e-12);
        truths.push(truth);
        visits += row.prior.len();
        for _ in 0..REPEATS {
            packets.push(Observation::new(row, i, draws.next_u64(), &mut other));
        }
    }
    clocks::time(data, &packets, online, seeds[2]);

    let mut stats: [Stats; NAMES.len()] = Default::default();
    let (
        mut calls,
        mut paid,
        mut retained,
        mut full,
        mut peak,
        mut longest,
        mut largest,
        mut union,
    ) = (0, 0, 0, 0, 0, 0, 0, 0);
    let mut visited = Vec::new();
    let mut original_rows = 0;
    let mut stamp = 0;
    let mut mse = 0.;
    let mut largest_error = 0f64;
    let mut slow = 0;
    for Observation {
        plan,
        old,
        q,
        m,
        seed,
        root,
    } in packets
    {
        let row = &data.rows[root];
        let truth = &truths[root];
        let prior = &row.prior;
        if calls % REPEATS == 0 {
            visited = vec![false; prior.len()];
        }
        let indices = plan.needs().to_vec();
        let positions: usize = plan.lists().iter().map(Vec::len).sum();
        assert!(positions <= 8 * indices.len());
        peak = peak.max(positions);
        retained += positions;
        paid += indices.len();
        largest = largest.max(indices.len());
        for &i in &indices {
            if !visited[i] {
                visited[i] = true;
                union += 1;
            }
        }
        for (compressed, literal) in plan.lists().iter().zip(&old.lists) {
            full += literal.len();
            longest = longest.max(literal.len());
            let mut ends = vec![(usize::MAX, 0); indices.len()];
            for (j, &i) in literal.iter().enumerate() {
                ends[i].0 = ends[i].0.min(j);
                ends[i].1 = j;
            }
            let compact = literal
                .iter()
                .enumerate()
                .filter_map(|(j, &i)| (j == ends[i].0 || j == ends[i].1).then_some(i));
            assert!(compact.eq(compressed.iter().copied()));
        }

        if online {
            let mut old_rng = Rng::new(seed);
            let mut control = old_rng.clone();
            let scores = |ids: &[usize]| {
                ids.iter()
                    .map(|&action| service::Sample {
                        action,
                        score: row.scores[action],
                        multiplier: row.multipliers[action],
                    })
                    .collect::<Vec<_>>()
            };
            let (old_label, _, tickets) = baseline::original(row, &mut old_rng, |ids| {
                original_rows += ids.len();
                scores(ids)
            });
            let earlier = dense::literal(row, (LOW, HIGH), &mut control, true, scores);
            assert_eq!((old_label, tickets), earlier);
            assert_eq!(old_rng, control);
        }

        let answer = plan.training(&m, &q).unwrap();
        let expected = plan.value(&m, &q).unwrap();
        assert_eq!(expected.to_bits(), answer.value.to_bits());
        let error = (answer.value - row.mean).abs();
        mse += error * error;
        if error > largest_error {
            largest_error = error;
            slow = calls;
        }
        fold(&mut stamp, expected.to_bits());
        let gradient = answer.logit_gradient(prior, &truth.prior).unwrap();
        let mut y: Vec<_> = prior.iter().map(|&p| p as f64 * answer.factor()).collect();
        for (i, value) in answer.replacements() {
            y[i] = value;
        }
        for (i, &g) in gradient.iter().enumerate() {
            assert_eq!(truth.prior[i] - y[i], g);
        }
        let signed = old.signed().expand(prior, &indices);
        if calls == 0 {
            println!(
                "FIRST {} {} {} {}",
                list(&indices),
                old.lists.iter().map(list).collect::<Vec<_>>().join("/"),
                list(&signed),
                list(&y)
            );
        }
        let fill = old.fill().expand(prior, &indices);
        let mut rng = Rng::new(seed);
        let replica = sampler::Plan::draw(prior, LOW, HIGH, 4, &mut || rng.next_u64()).unwrap();
        assert_eq!(replica.needs(), plan.needs());
        assert_eq!(replica.lists(), plan.lists());
        let mut cloned = rng.clone();
        let slots = plan.finish(&m, &mut || rng.next_u64()).unwrap();
        assert_eq!(
            slots,
            replica.finish(&m, &mut || cloned.next_u64()).unwrap()
        );
        assert_eq!(rng, cloned);
        let mut wins = vec![0.; prior.len()];
        for j in slots {
            let action = indices[j];
            fold(&mut stamp, action as u64);
            wins[action] += 0.25;
        }
        for (k, target) in [&wins, &fill, &signed, &y, &truth.target, &truth.prior]
            .into_iter()
            .enumerate()
        {
            let negative = stats[k].observe(truth, target);
            if k == 3 {
                assert!(negative <= (HIGH - LOW) as f64 / HIGH as f64 + 1e-11);
            }
        }
        calls += 1;
    }
    println!(
        "WORK {} {visits} {hash:016x} {calls} {paid} {retained} {full} {largest} {peak} {longest} {union} {} {largest_error} {slow} {stamp:016x} {original_rows}",
        data.rows.len(),
        mse / calls as f64
    );
    for (name, s) in NAMES.iter().zip(stats) {
        s.print(name);
    }
}

fn main() {
    let args = env::args().collect::<Vec<_>>();
    let file = Path::new(&args[1]);
    let online = match args[2].as_str() {
        "stations" => true,
        "boards" => false,
        _ => unreachable!(),
    };
    let block = args[3].parse::<usize>().unwrap();
    let map = args[4].parse::<u32>().unwrap();
    let seeds = std::array::from_fn(|i| args[5 + i].parse().unwrap());
    let data = if online {
        Inputs::stations(file, map, 32, true)
    } else {
        Inputs::boards(file)
    };
    run(&data, online, block == 0, seeds);
}
