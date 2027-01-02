//! Replay one shared trajectory in all requested return coordinates.
use arbolearn::rl::{Discrete, Step, Transition, control::EpsilonGreedy};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp, MlpWeights, default_device,
    dqn::{QPolicy, Row, Rule},
};
use serde_json::{Value, json};
use std::{collections::BTreeSet, time::Instant};
use task::TRAIN;
use units::Map;

#[allow(dead_code)]
#[path = "../../system/repair/state.rs"]
mod state;
#[allow(dead_code, unused_imports)]
#[path = "../regions/task.rs"]
mod task;
mod units;

type Obs = Discrete<[f32; 3], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STOPS: [usize; 2] = [96, 192];
const H: u64 = 14;
const RATE: [f64; 3] = [0.001, 0.004, 0.016];
const ORIGIN: [usize; 5] = [8, 8, 8, 12, 12];
const REPEAT: [usize; 5] = [9, 10, 11, 14, 15];

fn timing<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let clock = Instant::now();
    let x = f();
    *ns += clock.elapsed().as_nanos();
    x
}

#[derive(Clone)]
struct Entry {
    action: usize,
    next: Option<usize>,
    ticks: i64,
    u: i64,
}

struct Tape {
    data: Vec<Entry>,
    query: Vec<Obs>,
    gamma: f64,
    initial: u64,
    maps: Vec<Map>,
}

fn observation(i: usize) -> Obs {
    Discrete::new(task::features(i).map(|x| x as f32), [0, 1, 2])
}

fn draw(throughput: bool, i: usize, x: f64, a: usize, ticket: f64) -> (i64, usize) {
    let stage = (i / 2 % 3) as i64;
    let s = (i % 2) as i64;
    if throughput {
        let p = (0.60 + 0.30 * s as f64) / (1. + x).powi(a as i32);
        let y = i64::from(ticket < p);
        (
            16 * a as i64 - 6 * i64::from(a == 2) + 20 * s - 25 * (1 + stage) * (1 - y),
            y as usize,
        )
    } else {
        let base = (0.50 + 0.35 * s as f64) / (1. + 2. * x * x);
        let y = i64::from(ticket < 1. - (1. - base) * 0.6_f64.powi(a as i32));
        (100 * y - 18 * a as i64, y as usize)
    }
}

fn bits(w: &[f64]) -> Vec<u32> {
    w.iter().map(|&x| (x as f32).to_bits()).collect()
}

fn score(w: &MlpWeights, device: &Device, query: &[&Obs]) -> Result<Vec<u32>> {
    let model = Mlp::from_weights(w, device)?;
    let policy = QPolicy::from_model(model, device, EpsilonGreedy::GREEDY)?;
    Ok(bits(&policy.values(query)?.concat()))
}

impl Tape {
    fn make(seeds: [u64; 4], throughput: bool, test: bool) -> Result<(Self, Value, Value)> {
        let [seed, initial, layout, phase] = seeds;
        let h = if throughput { 7 } else { 6 };
        let mut sample_ns = 0;
        let (data, query, outcomes, order) = timing(&mut sample_ns, || {
            let xs = task::support(layout);
            task::ANCHORS.set(xs).unwrap();
            let order: [usize; TRAIN] =
                std::array::from_fn(|i| (task::draw(phase, i) * 3.) as usize);
            let query = (0..TRAIN + if test { task::TEST } else { 0 })
                .map(observation)
                .collect();
            let mut data = Vec::with_capacity(STOPS[1] * TRAIN);
            let mut outcomes = vec![0u32; STOPS[1]];
            for (t, packed) in outcomes.iter_mut().enumerate() {
                for (i, &first) in order.iter().enumerate() {
                    let action = (t + first) % 3;
                    let (cents, y) = draw(
                        throughput,
                        i,
                        xs[i / 6],
                        action,
                        task::draw(seed, (t * TRAIN + i) * 3 + action),
                    );
                    *packed |= (y as u32) << i;
                    let next = (i % 6 < 4).then_some(i / 2 * 2 + 2 + y);
                    data.push(Entry {
                        action,
                        next,
                        ticks: 8 * cents,
                        u: if next.is_some() { 8 - h } else { 8 },
                    });
                }
            }
            (data, query, outcomes, order)
        });
        let mut maps = vec![];
        let mut evidence = vec![];
        let mut clocks = vec![];
        for k in 0..16 {
            let mut ns = [0; 2];
            let map = timing(&mut ns[0], || Map::fit(&data, k))
                .ok_or("unidentified return coordinate")?;
            let check: BTreeSet<_> = timing(&mut ns[1], || {
                data.iter()
                    .map(|r| (r.ticks, r.u, map.apply(r).to_bits()))
                    .collect()
            });
            if let Some(j) = maps.iter().position(|m: &Map| m.key() == map.key()) {
                assert_eq!(evidence[j], json!([map.key(), check]));
            }
            evidence.push(json!([map.key(), check]));
            maps.push(map);
            clocks.push(ns);
        }
        Ok((
            Self {
                data,
                query,
                gamma: h as f64 / 8.,
                initial,
                maps,
            },
            json!([order, outcomes, evidence]),
            json!([sample_ns, clocks]),
        ))
    }

    fn fit(
        &self,
        device: &Device,
        arm: usize,
        rate: usize,
        witness: bool,
        verify: bool,
    ) -> Result<(Value, Value)> {
        let map = self.maps[arm];
        let config = DqnConfig {
            rule: Rule::Double,
            gamma: self.gamma,
            learning_rate: RATE[rate],
            sync_every: H,
        };
        let query: Vec<_> = self.query.iter().collect();
        let mut ns = [0; 7];
        let mut agent = timing(&mut ns[0], || {
            Dqn::new(Mlp::new(3, 32, 3, device, self.initial)?, device, config)
        })?;
        let mut sums = [[0.; 227]; 2];
        let mut losses = vec![];
        let mut reads = vec![];
        let mut trace = vec![];
        let mut compare = String::new();
        let mut clocks = vec![];
        for (i, chunk) in self.data.as_chunks::<TRAIN>().0.iter().enumerate() {
            let t = i + 1;
            let rews: [f32; TRAIN] =
                timing(&mut ns[1], || std::array::from_fn(|j| map.apply(&chunk[j])));
            let update = timing(&mut ns[2], || {
                let rows: Vec<Row<[f32; 3], ()>> = chunk
                    .iter()
                    .enumerate()
                    .map(|(j, entry)| {
                        let r = f64::from(rews[j]);
                        let next = match entry.next {
                            Some(k) => Step::new(self.query[k].clone(), r),
                            None => Step::terminal(Discrete::new([0.; 3], []), r),
                        };
                        Transition {
                            observation: self.query[j].clone(),
                            action: entry.action,
                            next,
                            info: (),
                        }
                    })
                    .collect();
                agent.update(&rows.iter().collect::<Vec<_>>())
            })?;
            assert_eq!(update.step, t as u64);
            assert_eq!(update.synced, update.step.is_multiple_of(H));
            assert!(update.loss.is_finite() && update.loss >= 0.);
            if verify || STOPS.contains(&t) {
                losses.push(update.loss.to_bits());
            }
            if verify && matches!(t, 1 | 14 | 15 | 96 | 98 | 192) {
                timing(&mut ns[6], || {
                    let (state, _) = state::State::capture(&agent)?;
                    state.emit(&t.to_string(), &mut compare)
                })?;
            }
            let due = STOPS.map(|n| t >= n / 3 && t <= n && t.is_multiple_of(n / 12));
            if due.contains(&true) {
                let mut weights = timing(&mut ns[3], || -> Result<_> {
                    let w = agent.model().export()?;
                    for (active, sum) in due.into_iter().zip(&mut sums) {
                        if active {
                            for (x, p) in sum.iter_mut().zip(&w.data) {
                                *x += p;
                            }
                        }
                    }
                    Ok(w)
                })?;
                if witness {
                    trace.push((t, bits(&weights.data)));
                }
                if let Some(k) = STOPS.iter().position(|&s| s == t) {
                    let last = timing(&mut ns[4], || score(&weights, device, &query))?;
                    let uniform = timing(&mut ns[5], || {
                        weights.data = sums[k].map(|x| x / 9.).to_vec();
                        score(&weights, device, &query)
                    })?;
                    reads.push([last, uniform]);
                    clocks.push(ns);
                }
            }
        }
        Ok((json!([reads, losses, trace, compare]), json!(clocks)))
    }
}

fn check() {
    let mut flat = vec![
        Entry {
            ticks: 8,
            u: 8,
            next: None,
            action: 0
        };
        units::PREFIX
    ];
    for a in [8, 12] {
        assert!(Map::fit(&flat, a).is_none());
    }
    flat[0].ticks = 16;
    assert!(Map::fit(&flat, 8).is_some());
    for row in &mut flat {
        row.u = 0;
    }
    assert!(Map::fit(&flat, 8).is_none());
    for row in &mut flat {
        row.ticks = 0;
    }
    assert!(Map::fit(&flat, 4).is_none());
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--check"] {
        check();
        return Ok(());
    }
    let seeds = std::array::from_fn(|j| args[j].parse().unwrap());
    let offset = args[6].parse::<usize>()?;
    let witness = offset == 1;
    let validate = args[5] == "validation" && witness;
    let (tape, data, shared) = Tape::make(
        seeds,
        args[4] == "throughput",
        matches!(args[5].as_str(), "a" | "b"),
    )?;
    if args[5] == "example" {
        println!("{}", data);
        return Ok(());
    }
    let mut jobs = vec![];
    for (k, mask) in args[7].bytes().enumerate() {
        let first = tape
            .maps
            .iter()
            .position(|m| m.key() == tape.maps[k].key())
            .unwrap();
        for rate in 0..3 {
            if (mask - b'0') & (1 << rate) != 0 && !jobs.contains(&(first, rate)) {
                jobs.push((first, rate));
            }
        }
    }
    let len = jobs.len();
    jobs.rotate_left((offset - 1) % len);
    let device = default_device();
    let mut fits = vec![];
    let mut clocks = vec![];
    for &(arm, rate) in &jobs {
        let verify = validate
            && rate == 1
            && ORIGIN
                .iter()
                .any(|&j| tape.maps[j].key() == tape.maps[arm].key());
        let (fit, clock) = tape.fit(&device, arm, rate, witness && rate == 1, verify)?;
        fits.push(fit);
        clocks.push(clock);
    }
    if validate {
        for (arm, origin) in REPEAT.into_iter().zip(ORIGIN) {
            let reference = jobs
                .iter()
                .position(|&(j, r)| r == 1 && tape.maps[j].key() == tape.maps[origin].key())
                .unwrap();
            assert_eq!(tape.maps[arm].key(), tape.maps[origin].key());
            let (fit, clock) = tape.fit(&device, arm, 1, true, true)?;
            assert_eq!(fits[reference], fit);
            jobs.push((arm, 1));
            fits.push(fit);
            clocks.push(clock);
        }
    }
    println!(
        "{}",
        json!({"args":args,"tape":data,"jobs":jobs,"fits":fits,"ns":[shared,clocks]})
    );
    Ok(())
}
