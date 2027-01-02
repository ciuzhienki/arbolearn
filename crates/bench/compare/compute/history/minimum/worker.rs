//! Fit one shared sparse tape with detached Bellman targets.
use arbolearn::rl::{Discrete, Step, Transition, control::EpsilonGreedy};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp, MlpWeights, default_device,
    dqn::{QPolicy, Row, Rule},
};
use serde_json::{Value, json};
use std::time::Instant;
use task::{GAMMA, TRAIN};

#[allow(dead_code)]
#[path = "../missing/planning.rs"]
mod planning;
#[path = "../missing/sampling.rs"]
mod sampling;
#[allow(dead_code)]
#[allow(unused_imports)]
#[path = "../regions/task.rs"]
mod task;

type Table = [(f64, u16, u16); 90];
type Item = Row<[f32; 3], ()>;
type Obs = Discrete<[f32; 3], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STOPS: [usize; 2] = [336, 672];
const GREEDY: EpsilonGreedy = EpsilonGreedy::GREEDY;

fn timed<T>(sum: &mut u128, f: impl FnOnce() -> T) -> T {
    let clock = Instant::now();
    let out = f();
    *sum += clock.elapsed().as_nanos();
    out
}

fn greedy<T: PartialOrd>(q: [T; 3]) -> u8 {
    (1..3).fold(0, |a, b| if q[b] > q[a] { b } else { a }) as u8
}

fn continuation(kind: u8, online: [f32; 3], frozen: [f32; 3]) -> f32 {
    match kind {
        b'Q' | b'S' => frozen[greedy(frozen) as usize],
        b'D' => frozen[greedy(online) as usize],
        b'M' => {
            let lower = std::array::from_fn(|j| online[j].min(frozen[j]));
            lower[greedy(lower) as usize]
        }
        _ => unreachable!(),
    }
}

fn bits(data: &[f64]) -> Vec<u32> {
    data.iter().map(|&v| (v as f32).to_bits()).collect()
}

fn labels(agent: &Dqn<Mlp>, rows: &[&Item], kind: u8, witness: bool) -> Result<(Vec<f64>, Value)> {
    let live: Vec<_> = rows
        .iter()
        .filter(|r| r.next.backup(GAMMA).discount > 0.)
        .map(|r| &r.next.observation)
        .collect();
    assert_eq!(live.len(), 20);
    let target = agent.target_policy(GREEDY).values(&live)?;
    let online = if matches!(kind, b'M' | b'D') {
        Some(agent.policy(GREEDY).values(&live)?)
    } else {
        None
    };
    let mut j = 0;
    let mut evidence = Value::Null;
    let mut y = Vec::with_capacity(TRAIN);
    for row in rows {
        let step = row.next.backup(GAMMA);
        let r = step.reward as f32;
        let value = if step.discount == 0. {
            r
        } else {
            let frozen = std::array::from_fn(|k| target[j][k] as f32);
            let o = online
                .as_ref()
                .map_or(frozen, |v| std::array::from_fn(|k| v[j][k] as f32));
            let y = r + step.discount as f32 * continuation(kind, o, frozen);
            if witness && j == 0 {
                evidence = json!([
                    r.to_bits(),
                    o.map(f32::to_bits),
                    frozen.map(f32::to_bits),
                    y.to_bits()
                ]);
            }
            j += 1;
            y
        };
        y.push(f64::from(value));
    }
    assert_eq!(j, 20);
    Ok((y, evidence))
}

struct Tape {
    initial: u64,
    query: Vec<Obs>,
    batches: Vec<Vec<Item>>,
}

fn generate(seeds: [u64; 4], throughput: bool, blind: bool) -> (Tape, Value, Value) {
    let [seed, initial, layout, mask] = seeds;
    let xs = task::support(layout);
    task::ANCHORS.set(xs).unwrap();
    let generator =
        sampling::Generator::new(xs, [seed, initial, layout, mask, 0], 1, throughput, false);
    let mut order = vec![];
    generator.describe(&mut order);
    let visible: Vec<_> = order[5..]
        .as_chunks::<3>()
        .0
        .iter()
        .map(|a| a[0] as usize)
        .collect();
    let query: Vec<_> = (0..TRAIN + if blind { task::TEST } else { 0 })
        .map(|i| Discrete::new(task::features(i).map(|x| x as f32), [0, 1, 2]))
        .collect();
    let mut tape = Tape {
        initial,
        query,
        batches: vec![],
    };
    let mut outcomes = vec![];
    let mut plans = vec![];
    let mut clocks = vec![];
    let mut raw = [(0., 0, 0); 90];
    let mut sample = 0;
    let mut count = 0;
    for t in 1..=STOPS[1] {
        let batch = timed(&mut sample, || generator.sample(t - 1));
        timed(&mut count, || sampling::accumulate(&mut raw, &batch));
        timed(&mut sample, || {
            let mut packed = 0u32;
            let rows = batch
                .iter()
                .enumerate()
                .map(|(i, group)| {
                    let action = visible[i];
                    let item = group[action];
                    assert!(item.reward.is_finite());
                    let y = item.next.map_or_else(
                        || {
                            usize::from(if throughput {
                                item.reward >= 0.
                            } else {
                                item.reward > 0.
                            })
                        },
                        |j| j % 2,
                    );
                    packed |= (y as u32) << i;
                    let next = match item.next {
                        Some(j) => Step::new(tape.query[j].clone(), item.reward),
                        None => Step::terminal(Discrete::new([0.; 3], []), item.reward),
                    };
                    Transition {
                        observation: tape.query[i].clone(),
                        action,
                        next,
                        info: (),
                    }
                })
                .collect();
            tape.batches.push(rows);
            outcomes.push(packed);
        });
        if STOPS.contains(&t) {
            let mut ns = [0; 8];
            let local = timed(&mut ns[0], || planning::complete(xs, &raw));
            let pool = timed(&mut ns[1], || planning::pool(&raw));
            let sol = planning::Plans::new(xs, &pool, &local, &mut ns[2..5]);
            let decisions: Vec<Vec<u8>> = (0..3)
                .map(|m| {
                    timed(&mut ns[5 + m], || {
                        (0..tape.query.len())
                            .map(|i| {
                                if i < TRAIN {
                                    sol.act(m, i, xs[i / 6], false)
                                } else {
                                    sol.act(m, i - TRAIN, task::midpoint(i - TRAIN), true)
                                }
                            })
                            .collect()
                    })
                })
                .collect();
            plans.push(decisions);
            clocks.push(json!([sample, count, ns]));
        }
    }
    (
        tape,
        json!({"visible":visible,"outcomes":outcomes,"plans":plans}),
        json!(clocks),
    )
}

fn score(weights: &MlpWeights, device: &Device, query: &[&Obs]) -> Result<Vec<u32>> {
    let model = Mlp::from_weights(weights, device)?;
    let policy = QPolicy::from_model(model, device, GREEDY)?;
    Ok(bits(&policy.values(query)?.concat()))
}

impl Tape {
    fn fit(
        &self,
        device: &Device,
        key: &str,
        witness: bool,
        check: bool,
    ) -> Result<(Value, Value)> {
        let kind = key.as_bytes()[0];
        let h = key[1..].parse::<u64>()?;
        let config = DqnConfig {
            rule: if kind == b'D' {
                Rule::Double
            } else {
                Rule::Dqn
            },
            gamma: GAMMA,
            learning_rate: 0.004,
            sync_every: h,
        };
        let query: Vec<_> = self.query.iter().collect();
        let mut ns = [0; 5];
        let mut agent = timed(&mut ns[0], || {
            Dqn::new(Mlp::new(3, 32, 3, device, self.initial)?, device, config)
        })?;
        let mut sums = [[0.; 227]; 2];
        let mut trace = vec![];
        let mut targets = vec![];
        let mut windows = vec![];
        let mut clocks = vec![];
        for (i, batch) in self.batches.iter().enumerate() {
            let t = i + 1;
            let record = witness
                && matches!(
                    t,
                    1 | 2 | 7 | 8 | 14 | 15 | 28 | 29 | 100 | 101 | 335 | 336 | 337 | 672
                );
            let (update, probe) = timed(&mut ns[1], || -> Result<_> {
                let rows: Vec<_> = batch.iter().collect();
                let (y, probe) = labels(&agent, &rows, kind, record)?;
                if check {
                    assert_eq!(
                        y,
                        agent
                            .targets(&rows)?
                            .into_iter()
                            .map(f64::from)
                            .collect::<Vec<_>>()
                    );
                    if h == 1 {
                        assert_eq!(agent.model().export()?, agent.target().export()?);
                        for id in *b"DM" {
                            assert_eq!(y, labels(&agent, &rows, id, false)?.0);
                        }
                    }
                }
                Ok((agent.update_returns(&rows, &y)?, probe))
            })?;
            assert_eq!(update.step, t as u64);
            assert_eq!(update.synced, update.step.is_multiple_of(h));
            if record {
                targets.push((t, probe));
            }
            let due = STOPS.map(|n| t >= n / 3 && t <= n && t.is_multiple_of(n / 12));
            if due.contains(&true) {
                let mut weights = timed(&mut ns[2], || -> Result<_> {
                    let weights = agent.model().export()?;
                    for (active, sum) in due.into_iter().zip(&mut sums) {
                        if active {
                            for (p, w) in sum.iter_mut().zip(&weights.data) {
                                *p += w;
                            }
                        }
                    }
                    Ok(weights)
                })?;
                if witness {
                    trace.push((t, bits(&weights.data)));
                }
                if let Some(k) = STOPS.iter().position(|&n| n == t) {
                    let last = timed(&mut ns[3], || score(&weights, device, &query))?;
                    let mean = timed(&mut ns[4], || {
                        weights.data = sums[k].map(|x| x / 9.).to_vec();
                        score(&weights, device, &query)
                    })?;
                    windows.push(json!([last, mean, update.loss.to_bits(), update.step / h]));
                    clocks.push(ns);
                }
            }
        }
        Ok((
            json!({"key":key,"trace":trace,"targets":targets,"windows":windows}),
            json!(clocks),
        ))
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let device = default_device();
    if args == ["--check"] {
        let (tape, _, _) = generate([1, 2, 3, 4], false, false);
        for key in ["S1", "D7", "Q14"] {
            tape.fit(&device, key, false, true)?;
        }
        for (f, d, m) in [([0., 2., -1.], 0., 0.5), ([2., 0., -1.], 2., 1.)] {
            assert_eq!(continuation(b'D', [1., 0.5, 0.], f), d);
            assert_eq!(continuation(b'M', [1., 0.5, 0.], f), m);
        }
        assert_eq!(continuation(b'D', [1., 1., 0.], [0., 1., 2.]), 0.);
        return Ok(());
    }
    let seeds = std::array::from_fn(|j| args[j].parse().unwrap());
    let (tape, data, shared) = generate(seeds, args[4] == "throughput", args[5] == "test");
    let mut records = vec![];
    let mut clocks = vec![];
    for key in &args[7..] {
        let (record, time) = tape.fit(&device, key, args[6] == "1", false)?;
        records.push(record);
        clocks.push(time);
    }
    println!(
        "{}",
        json!({"args":args,"data":data,"arms":records,"ns":[shared,clocks]})
    );
    Ok(())
}
