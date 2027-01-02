//! One response batch, multiple estimates. Historical mode replays only the earlier Go steps.

#[path = "../../centering/measure/baseline.rs"]
pub mod baseline;
#[path = "../certify.rs"]
pub mod certify;
#[path = "../../centering/measure/clocks.rs"]
pub mod clocks;
pub mod control;
#[path = "../../endpoints/measure/baselines.rs"]
pub mod dense;
pub mod flow;
pub mod gain;
#[path = "../../endpoints/measure/input.rs"]
pub mod input;
pub mod policy;
#[path = "../../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;
#[path = "../../../../../../../examples/posterior/service.rs"]
pub mod service;
mod time;

use arbolearn::rng::Rng;
use baseline::Literal;
use clocks::Observation;
use control::Paid;
use gain::GAINS;
use input::{HIGH, Inputs, LOW};
use policy::{DIAGNOSE, POLICIES, Stats, Truth};
use sampler::Plan;
use std::{env, fmt::Display, path::Path};

fn csv<T: Display>(values: impl IntoIterator<Item = T>) -> String {
    values
        .into_iter()
        .map(|x| x.to_string())
        .collect::<Vec<_>>()
        .join(",")
}

fn run(
    data: &Inputs,
    online: bool,
    repeats: usize,
    seeds: [u64; 3],
    historical: bool,
    centers: [u64; 3],
) {
    let mut draws = Rng::new(seeds[0]);
    let mut gaps = Rng::new(seeds[1]);
    let mut stats: [Stats; POLICIES.len()] = Default::default();
    let mut old: [Stats; DIAGNOSE.len()] = Default::default();
    let mut observations = Vec::new();
    let mut counts = Vec::new();
    let mut truth = Vec::new();
    for (i, row) in data.rows.iter().enumerate() {
        truth.push(Truth::new(row));
        for _ in 0..repeats {
            let pkt = Observation::new(row, i, draws.next_u64(), &mut gaps);
            if historical {
                policy::diagnose(row, &truth[i], &pkt, &mut old);
            } else {
                counts.push(Paid::new(&row.prior, &pkt.plan));
                observations.push(pkt);
            }
        }
    }
    if historical {
        for (label, result) in DIAGNOSE.iter().zip(old) {
            result.print(label);
        }
        return;
    }
    time::measure(data, &observations, &counts, online, seeds[2], centers);
    let mut moves = [0; 6];
    let (mut paid, mut all, mut cert, mut risk, mut limit, mut tail, mut lower, mut expected) =
        (0, 0, 0, 0., 0., 0., 0., 0.);
    for (index, (obs, p)) in observations.into_iter().zip(counts).enumerate() {
        let row = &data.rows[obs.root];
        let t = &truth[obs.root];
        let plan = &obs.plan;
        let value = plan.value(&obs.m, &obs.q).unwrap();
        let mut gains = gain::read(plan, &p, &obs.m, &obs.q, value);
        let rate = if online { 8. } else { 4. };
        if let Some(bound) = policy::observe(row, t, &obs, &p, &mut stats, rate, gains[18]) {
            cert += 1;
            limit += bound;
        }
        paid += plan.needs().len();
        all += row.prior.len();
        risk += t.gain;
        lower += t.lower;
        expected += t.expected;
        let mut rng = Rng::new(obs.seed);
        let control = Plan::draw(&row.prior, LOW, HIGH, 4, &mut || rng.next_u64()).unwrap();
        assert_eq!(control.lists(), plan.lists());
        let mut copy = rng.clone();
        let ordinary = control.finish(&obs.m, &mut || copy.next_u64()).unwrap();
        let indices = plan.needs().to_vec();
        let words = if index == 0 {
            plan.lists().iter().map(csv).collect::<Vec<_>>().join("/")
        } else {
            String::new()
        };
        let pairs = obs.plan.paired(&obs.m, &mut || rng.next_u64()).unwrap();
        assert_eq!(copy, rng);
        assert!(pairs.iter().map(|pair| pair.winner()).eq(ordinary));
        gain::estimate(
            &pairs, &mut rng, &obs.m, &obs.q, value, &mut gains, &mut moves,
        );
        if index == 0 {
            println!(
                "FIRST {} {} {} {} {words} {}",
                csv(&row.prior),
                csv(&row.multipliers),
                csv(&row.scores),
                csv(indices),
                csv(&obs.q)
            );
        }
        assert_eq!(gains.len(), GAINS.len());
        let gain = t.gain;
        println!("POINT {gain} {}", csv(gains));
        tail = f64::max(tail, (gain - gains[18]).abs());
    }
    println!(
        "WORK {} {paid} {all} {cert} {limit} {risk} {tail} {lower} {expected} {}",
        data.rows.len() * repeats,
        csv(moves)
    );
    for (name, s) in POLICIES.iter().zip(stats) {
        s.print(name);
    }
}

fn main() {
    let args = env::args().collect::<Vec<_>>();
    let source = Path::new(&args[1]);
    let online = match args[2].as_str() {
        "stations" => true,
        "boards" => false,
        _ => unreachable!(),
    };
    let map = args[3].parse().unwrap();
    let repeats = args[4].parse().unwrap();
    let historical = args[5] == "history";
    let seeds = std::array::from_fn(|i| args[i + 6].parse().unwrap());
    let inputs = if online {
        Inputs::stations(source, map, 32, true)
    } else {
        Inputs::boards(source)
    };
    let centers = std::array::from_fn(|i| args[9 + i].parse().unwrap());
    run(&inputs, online, repeats, seeds, historical, centers);
}
