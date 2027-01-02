//! One independent paired history through the public CPU learner.
use arbolearn::rl::{Discrete, Step, Transition, control::EpsilonGreedy};
use arbolearn::root::Rule as RootRule;
use arbolearn_burn::dqn::{Row, Rule};
use arbolearn_burn::{Checkpoint, Device, Dqn, DqnConfig, Mlp, MlpWeights, default_device};
use models::{Model, Normalized};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;

mod models;
#[allow(dead_code)]
mod running;
#[allow(dead_code)]
mod sampling;
#[allow(dead_code)]
mod task;

const TRAIN: usize = task::TRAIN;
type Table = [(f64, u16, u16); 90];
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Item = Row<[f32; 3], ()>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    seeds: [u64; 4],
    throughput: bool,
    ends: [usize; 2],
    order: [usize; 7],
    witness: bool,
}

fn timed<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let v = f();
    *ns += t.elapsed().as_nanos();
    v
}

struct Tape {
    batches: Vec<Vec<Item>>,
    events: Vec<u32>,
    visible: Vec<u8>,
}

impl Input {
    fn tape(&self) -> Tape {
        let [s, w, layout, mask] = self.seeds;
        let xs = task::support(layout);
        let generator =
            sampling::Generator::new(xs, [s, w, layout, mask, 0], 1, self.throughput, false);
        let obs = |i| Discrete::new(task::encode(i, &xs).map(|x| x as f32), [0, 1, 2]);
        let mut order = Vec::new();
        generator.describe(&mut order);
        let visible: Vec<u8> = order[5..].chunks_exact(3).map(|a| a[0]).collect();
        let mut events = Vec::new();
        let mut batches = Vec::new();
        for t in 0..self.ends[1] {
            let mut bits = 0;
            let mut rows = Vec::new();
            for (i, group) in generator.sample(t).into_iter().enumerate() {
                let a = visible[i] as usize;
                let item = group[a];
                assert_eq!(group.iter().filter(|x| x.reward.is_finite()).count(), 1);
                let y = item.next.map_or_else(
                    || {
                        usize::from(if self.throughput {
                            item.reward >= 0.
                        } else {
                            item.reward > 0.
                        })
                    },
                    |j| j % 2,
                );
                let r = if self.throughput {
                    0.16 * a as f64 - 0.06 * f64::from(a == 2) + 0.20 * (i % 2) as f64
                        - (1 - y) as f64 * (0.25 + 0.25 * (i / 2 % 3) as f64)
                } else {
                    y as f64 - 0.18 * a as f64
                };
                assert_eq!(item.reward, r);
                assert_eq!(item.next, (i % 6 < 4).then_some(i / 2 * 2 + 2 + y));
                bits |= (y as u32) << i;
                let next = match item.next {
                    Some(j) => Step::new(obs(j), r),
                    None => Step::terminal(Discrete::new([0.; 3], []), r),
                };
                rows.push(Transition {
                    observation: obs(i),
                    action: a,
                    next,
                    info: (),
                });
            }
            events.push(bits);
            batches.push(rows);
        }
        Tape {
            batches,
            events,
            visible,
        }
    }
}

fn bits(values: &[f32]) -> Vec<u32> {
    values
        .iter()
        .map(|x| {
            assert!(x.is_finite());
            x.to_bits()
        })
        .collect()
}

fn predict<M: Model>(m: &Dqn<M>, tape: &Tape, ns: &mut [u128; 2]) -> Result<Vec<u32>> {
    let obs: Vec<_> = tape.batches[0].iter().map(|r| &r.observation).collect();
    let policy = timed(&mut ns[0], || m.policy(EpsilonGreedy::GREEDY));
    let q = timed(&mut ns[1], || policy.values(&obs))?;
    Ok(bits(
        &q.into_iter()
            .flatten()
            .map(|x| x as f32)
            .collect::<Vec<_>>(),
    ))
}

fn config(id: usize) -> DqnConfig {
    if id == 6 {
        return DqnConfig {
            gamma: task::GAMMA,
            ..DqnConfig::default()
        };
    }
    DqnConfig {
        rule: if id < 4 { Rule::Dqn } else { Rule::Double },
        sync_every: if id < 2 { 1 } else { 14 },
        learning_rate: 0.004,
        gamma: task::GAMMA,
    }
}

struct Trial<'a> {
    input: &'a Input,
    tape: &'a Tape,
    initial: &'a MlpWeights,
    device: &'a Device,
}

impl Trial<'_> {
    fn fit<M: Model>(&self, id: usize, resume: bool, double: bool) -> Result<(Value, Value)> {
        let mut cfg = config(id);
        if double {
            assert!(id < 2);
            cfg.rule = Rule::Double;
        }
        let mut setup = 0;
        let mut prepare = 0;
        let mut train = 0;

        let mut reference = 0;
        let mut window_ns = Vec::new();
        let fresh = || -> Result<Dqn<M>> {
            Ok(Dqn::new(
                M::fresh(self.initial, self.device)?,
                self.device,
                cfg,
            )?)
        };
        let mut model = timed(&mut setup, fresh)?;
        let initial = model.model().weights()?;
        assert_eq!(
            initial[..227],
            self.initial
                .data
                .iter()
                .map(|&v| v as f32)
                .collect::<Vec<_>>()
        );
        if initial.len() != 227 {
            assert_eq!(initial[227..259], [1.; 32]);
            assert_eq!(initial[259..], [0.; 32]);
        }
        assert_eq!(model.target().weights()?, initial);
        let schedules = self.input.ends.map(running::dates);
        let mut dates = schedules.into_iter().flatten().collect::<Vec<_>>();
        dates.sort_unstable();
        dates.dedup();
        let mut averages: [Vec<f64>; 2] = std::array::from_fn(|_| Vec::new());
        let mut samples = Vec::new();
        let mut windows = Vec::new();
        let mut losses = Vec::new();
        let mut old = 0;
        let mut groups = 0;
        let mut copies = 0;
        let mut selectors = 0;

        for t in dates {
            let batches = timed(&mut prepare, || {
                self.tape.batches[old..t]
                    .iter()
                    .map(|rows| {
                        let refs: Vec<_> = rows.iter().collect();
                        model.prepare_with_rule(&refs, RootRule::Argmax)
                    })
                    .collect::<std::result::Result<Vec<_>, _>>()
            })?;
            let reports = timed(&mut train, || model.fit_prepared(&batches))?;
            groups += 1;
            let mut synced = false;
            assert_eq!(reports.len(), t - old);
            for report in reports {
                selectors += usize::from(cfg.rule == Rule::Double && !synced);
                synced = report.synced;
                copies += usize::from(synced);
                assert_eq!(report.step as usize, losses.len() + 1);
                assert_eq!(synced, report.step.is_multiple_of(cfg.sync_every));
                assert!(report.loss.is_finite() && report.loss >= 0.);
                losses.push(report.loss.to_bits());
            }
            assert_eq!(model.updates(), t as u64);
            old = t;

            if id == 4 {
                let current = timed(&mut reference, || -> Result<_> {
                    let current = model.model().weights()?;
                    for (idx, schedule) in schedules.iter().enumerate() {
                        if let Some(k) = schedule.iter().position(|&x| x == t) {
                            if k == 0 {
                                averages[idx] = current.iter().copied().map(f64::from).collect();
                            } else {
                                let ratio = 1. / (k + 1) as f64;
                                for (m, &x) in averages[idx].iter_mut().zip(&current) {
                                    *m += ratio * (f64::from(x) - *m);
                                }
                            }
                        }
                    }
                    Ok(current)
                })?;
                samples.push(json!([t, bits(&current)]));
            }
            if let Some(h) = self.input.ends.iter().position(|&x| x == t) {
                let mut restart = 0;
                let mut bytes = 0;
                let mut prediction = [0; 2];
                let mut u_prediction = [0; 2];
                let mut u_setup = 0;
                let values = predict(&model, self.tape, &mut prediction)?;
                let w = bits(&model.model().weights()?);
                let target = bits(&model.target().weights()?);
                if t.is_multiple_of(cfg.sync_every as usize) {
                    assert_eq!(w, target);
                }
                let mut u = Value::Null;
                if id == 4 {
                    let avg = timed(&mut u_setup, || -> Result<_> {
                        let weights = MlpWeights {
                            inputs: 3,
                            hidden: 32,
                            outputs: 3,
                            data: averages[h].clone(),
                        };
                        Ok(Dqn::new(
                            Mlp::from_weights(&weights, self.device)?,
                            self.device,
                            cfg,
                        )?)
                    })?;
                    let uv = predict(&avg, self.tape, &mut u_prediction)?;
                    u = json!([bits(&avg.model().weights()?), uv]);
                }
                if h == 0 && resume {
                    let rebuilt = timed(&mut restart, || -> Result<_> {
                        let saved = model.checkpoint()?.to_bytes()?;
                        bytes = saved.len();
                        let mut restored = fresh()?;
                        restored.restore(&Checkpoint::from_bytes(saved)?)?;
                        Ok(restored)
                    })?;
                    assert_eq!(rebuilt.updates(), model.updates());
                    assert_eq!(bits(&rebuilt.model().weights()?), w);
                    assert_eq!(bits(&rebuilt.target().weights()?), target);
                    model = rebuilt;
                }
                windows.push(json!({
                    "t":t,"w":w,"target":target,"values":values,"u":u,
                    "groups":groups,"copies":copies,"selectors":selectors,
                }));
                window_ns.push(json!({
                    "setup":setup,"prepare":prepare,"train":train,"restart":restart,
                    "snapshot":prediction[0],"infer":prediction[1],"bytes":bytes,
                    "u_setup":u_setup,"average":reference,
                    "u_snapshot":u_prediction[0],"u_infer":u_prediction[1],
                }));
            }
        }
        Ok((
            json!({"id":id,"losses":losses,"windows":windows,"samples":samples}),
            json!(window_ns),
        ))
    }

    fn arm<M: Model>(&self, id: usize, self_test: bool) -> Result<(Value, Value)> {
        let (record, cost) = self.fit::<M>(id, true, false)?;
        let start = Instant::now();
        if self.input.witness {
            let uninterrupted = self.fit::<M>(id, false, false)?.0;
            assert_eq!(record, uninterrupted, "restart changed arm {id}");
        }
        let audit = if self.input.witness {
            start.elapsed().as_nanos()
        } else {
            0
        };
        if id < 2 && self_test {
            let mut same = self.fit::<M>(id, true, true)?.0;
            for w in same["windows"].as_array_mut().expect("stops") {
                assert_eq!(w["selectors"], w["groups"]);
                w["selectors"] = json!(0);
            }
            assert_eq!(record, same, "synchronized Double changed arm {id}");
        }
        Ok((record, json!({"id":id,"audit":audit,"windows":cost})))
    }
}

fn main() -> Result<()> {
    let self_test = std::env::args().nth(1).as_deref() == Some("--self-test");
    let input: Input = serde_json::from_reader(std::io::stdin())?;
    let mut order = input.order;
    order.sort_unstable();
    assert_eq!(order, [0, 1, 2, 3, 4, 5, 6]);
    assert!((252..336).contains(&input.ends[0]) && (504..672).contains(&input.ends[1]));
    let device = default_device();
    let mut initialization = 0;
    let mut sampling = 0;
    let tape = timed(&mut sampling, || input.tape());
    let weights = timed(&mut initialization, || {
        Mlp::new(3, 32, 3, &device, input.seeds[1])?.export()
    })?;
    if self_test {
        models::check(&weights, &device, &tape)?;
    }
    let trial = Trial {
        input: &input,
        tape: &tape,
        initial: &weights,
        device: &device,
    };
    let mut records = Vec::new();
    let mut costs = Vec::new();
    for id in input.order {
        let (record, cost) = if matches!(id, 1 | 3 | 5) {
            trial.arm::<Normalized>(id, self_test)?
        } else {
            trial.arm::<Mlp>(id, self_test)?
        };
        records.push(record);
        costs.push(cost);
    }
    let initial = bits(&weights.data.iter().map(|&v| v as f32).collect::<Vec<_>>());
    let result = json!({
        "initial":initial,"visible":tape.visible,"outcomes":tape.events,
        "arms":records,"audited":input.witness,"self_test":self_test,
        "cost":{"sampling":sampling,"initialization":initialization,"arms":costs},
    });
    println!("lag result {result}");
    Ok(())
}
