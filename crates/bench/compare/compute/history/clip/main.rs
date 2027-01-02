//! Public CPU updates with controls for the initial and later backup rules.
use arbolearn::rl::{Discrete, control::EpsilonGreedy};
use arbolearn_burn::{Checkpoint, Device, Dqn, DqnConfig, Mlp, default_device, dqn::Row};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;
#[allow(dead_code)]
mod common;
mod contract;

const GAMMA: f64 = 0.95;
type Item = Row<[f32; 2], ()>;
type Observation = Discrete<[f32; 2], usize>;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    seeds: [u64; 3],
    period: u64,
    rotation: usize,
}

#[derive(Default, Clone, Copy)]
struct Bounds {
    running: [f32; 2],
    published: [f32; 2],
}

impl Bounds {
    fn commit(&mut self, labels: &[f64], step: u64, copy: bool) {
        if step == 1 {
            self.running = [labels[0] as f32; 2];
        }
        for &v in labels {
            let y = v as f32;
            assert!(y.is_finite());
            self.running[0] = self.running[0].min(y);
            self.running[1] = self.running[1].max(y);
        }
        if copy {
            self.published = self.running;
        }
    }

    fn bits(self) -> [u32; 4] {
        let [a, b] = self.running;
        let [lo, hi] = self.published;
        [a, b, lo, hi].map(f32::to_bits)
    }
}

fn clamp(value: f32, r: f32, d: f32, [lo, hi]: [f32; 2]) -> f32 {
    assert!(value.is_finite() && r.is_finite() && (0.0..=1.0).contains(&d));
    assert!(lo.is_finite() && hi.is_finite() && lo <= hi);
    if d == 0. {
        return r;
    }
    let a = r + d * lo;
    let b = r + d * hi;
    assert!(a.is_finite() && b.is_finite());
    value.clamp(a, b)
}

fn timed<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let result = f();
    *ns += t.elapsed().as_nanos();
    result
}

fn scores(model: &Dqn<Mlp>, starts: &[Observation]) -> Result<Vec<u32>> {
    let values = model
        .policy(EpsilonGreedy::GREEDY)
        .values(&starts.iter().collect::<Vec<_>>())?;
    Ok(values
        .into_iter()
        .flatten()
        .map(|v| (v as f32).to_bits())
        .collect())
}

fn choices(values: &[u32]) -> u16 {
    assert_eq!(values.len(), 32);
    values
        .chunks_exact(2)
        .enumerate()
        .fold(0u16, |bits, (i, v)| {
            bits | (u16::from(f32::from_bits(v[1]) > f32::from_bits(v[0])) << i)
        })
}

// These two independent policy queries are diagnostics, never training inputs.
fn probe(model: &Dqn<Mlp>, rows: &[&Item]) -> Result<Vec<[u32; 2]>> {
    let obs: Vec<_> = rows
        .iter()
        .filter(|r| r.next.backup(GAMMA).discount > 0.)
        .map(|r| &r.next.observation)
        .collect();
    let online = model.policy(EpsilonGreedy::GREEDY).values(&obs)?;
    let frozen = model.target_policy(EpsilonGreedy::GREEDY).values(&obs)?;
    let mut values = Vec::new();
    for (v, q) in online.iter().zip(frozen) {
        let index = usize::from(v.len() == 2 && v[1] > v[0]);
        values.push([index as u32, (q[index] as f32).to_bits()]);
    }
    assert_eq!(values.len(), 24);
    Ok(values)
}

fn fresh(device: &Device, initial: u64, arm: &str, h: u64) -> Result<Dqn<Mlp>> {
    let mut cfg = DqnConfig {
        gamma: GAMMA,
        ..DqnConfig::default()
    };
    if arm != "D" {
        cfg.learning_rate = 0.004;
        cfg.sync_every = h;
    }
    Ok(Dqn::new(Mlp::new(2, 32, 2, device, initial)?, device, cfg)?)
}

struct Trial<'a> {
    device: &'a Device,
    input: &'a Input,
    tape: &'a contract::Tape,
}

impl Trial<'_> {
    fn fit(&self, arm: &str, h: u64, restart: bool) -> Result<(Value, Value)> {
        let mut setup = 0;
        let mut train = 0;
        let mut diagnostic = 0;
        let make = || fresh(self.device, self.input.seeds[1], arm, h);
        let mut model = timed(&mut setup, make)?;
        let mut bounds = Bounds::default();
        let mut losses = Vec::new();
        let mut labels = Vec::new();
        let mut limits = Vec::new();
        let mut picks = Vec::new();
        let mut probes = Vec::new();
        let mut windows = Vec::new();
        let mut costs = Vec::new();
        let mut copies = 0;
        let mut reads = 0;
        let mut writes = 0;
        let host = matches!(arm, "C" | "S" | "W");
        for (i, batch) in self.tape.batches.iter().enumerate() {
            let step = i as u64 + 1;
            let rows = batch.iter().collect::<Vec<_>>();
            let warm = step <= h;
            if arm == "C" && !warm {
                probes.push(timed(&mut diagnostic, || probe(&model, &rows))?);
            }
            let mut raw = Vec::new();
            let mut target = Vec::new();
            let update = timed(&mut train, || -> Result<_> {
                if !host {
                    return Ok(model.update(&rows)?);
                }
                if !warm {
                    raw = model.targets(&rows)?;
                    reads += 1;
                }
                target.reserve(rows.len());
                for (j, row) in rows.iter().enumerate() {
                    let r = row.next.reward as f32;
                    let d = row.next.backup(GAMMA).discount as f32;
                    let y = if warm {
                        r
                    } else if arm == "W" {
                        raw[j]
                    } else {
                        let range = if arm == "C" {
                            bounds.published
                        } else {
                            [
                                0.,
                                if row.observation.state[1] < 0. {
                                    0.39
                                } else {
                                    0.20
                                },
                            ]
                        };
                        clamp(raw[j], r, d, range)
                    };
                    assert!(y.is_finite());
                    target.push(f64::from(y));
                }
                let report = model.update_returns(&rows, &target)?;
                writes += 1;
                if arm == "C" {
                    bounds.commit(&target, report.step, report.synced);
                }
                Ok(report)
            })?;
            timed(&mut diagnostic, || -> Result<()> {
                assert_eq!(step, update.step);
                assert_eq!(
                    update.synced,
                    step.is_multiple_of(model.config().sync_every)
                );
                assert!(update.loss.is_finite() && update.loss >= 0.);
                copies += usize::from(update.synced);
                losses.push(update.loss.to_bits());
                if host && !warm {
                    let mut live = Vec::with_capacity(24);
                    for (j, row) in rows.iter().enumerate() {
                        if row.next.backup(GAMMA).discount == 0. {
                            assert_eq!(raw[j].to_bits(), (row.next.reward as f32).to_bits());
                            assert_eq!(raw[j].to_bits(), (target[j] as f32).to_bits());
                        } else {
                            live.push([raw[j].to_bits(), (target[j] as f32).to_bits()]);
                        }
                    }
                    assert_eq!(live.len(), 24);
                    labels.push(live);
                }
                if arm == "C" {
                    limits.push(bounds.bits());
                }
                if matches!(arm, "C" | "W") {
                    picks.push(choices(&scores(&model, &self.tape.starts[..16])?));
                }
                if restart && step == 17 {
                    let saved = model.checkpoint()?.to_bytes()?;
                    let sidecar = bounds.bits();
                    let mut rebuilt = make()?;
                    rebuilt.restore(&Checkpoint::from_bytes(saved)?)?;
                    assert_eq!(rebuilt.model().export()?, model.model().export()?);
                    assert_eq!(rebuilt.target().export()?, model.target().export()?);
                    model = rebuilt;
                    let [a, b, lo, hi] = sidecar.map(f32::from_bits);
                    bounds = Bounds {
                        running: [a, b],
                        published: [lo, hi],
                    };
                }
                Ok(())
            })?;
            if matches!(step, 96 | 192) {
                let mut inference = 0;
                let prediction = timed(&mut inference, || scores(&model, &self.tape.starts))?;
                windows.push(json!({"step":step,"scores":prediction,"copies":copies,
                                    "reads":reads,"writes":writes}));
                costs.push(json!({"setup":setup,"train":train,"diagnostic":diagnostic,
                                  "inference":inference}));
            }
        }
        Ok((
            json!({"arm":arm,"h":h,"losses":losses,"labels":labels,
                   "probes":probes,"limits":limits,"picks":picks,"windows":windows}),
            json!({"arm":arm,"windows":costs}),
        ))
    }

    fn verify(&self) -> Result<()> {
        assert_eq!(clamp(0., -0., 0., [0., 1.]).to_bits(), (-0f32).to_bits());
        let mut b = Bounds::default();
        b.commit(&[0.1, 0.25], 1, false);
        assert_eq!(b.running, [0.1, 0.25]);
        assert_eq!(b.published, [0., 0.]);
        b.commit(&[0.15], 2, true);
        assert_eq!(b.published, [0.1, 0.25]);
        b.commit(&[-0.1], 3, false);
        assert_eq!(b.published, [0.1, 0.25]);
        assert_eq!(b.running, [-0.1, 0.25]);
        assert_eq!(self.fit("C", 14, false)?.0, self.fit("C", 14, true)?.0);
        let mut a = fresh(self.device, self.input.seeds[1], "N", 14)?;
        let mut b = fresh(self.device, self.input.seeds[1], "W", 14)?;
        for batch in &self.tape.batches {
            let rows = batch.iter().collect::<Vec<_>>();
            let ys = b
                .targets(&rows)?
                .into_iter()
                .map(f64::from)
                .collect::<Vec<_>>();
            let x = a.update(&rows)?;
            let y = b.update_returns(&rows, &ys)?;
            assert_eq!(x.step, y.step);
            assert_eq!(x.synced, y.synced);
            assert_eq!(x.loss.to_bits(), y.loss.to_bits());
            assert_eq!(a.model().export()?, b.model().export()?);
            assert_eq!(a.target().export()?, b.target().export()?);
        }
        Ok(())
    }
}

fn main() -> Result<()> {
    let input: Input = serde_json::from_reader(std::io::stdin().lock())?;
    let mut generation = 0;
    let tape = timed(&mut generation, || contract::generate(&input));
    let device = default_device();
    let trial = Trial {
        device: &device,
        input: &input,
        tape: &tape,
    };
    if std::env::args().nth(1).as_deref() == Some("--self-test") {
        trial.verify()?;
    }
    let mut arms = match input.period {
        0 => vec![("P7", 7), ("P14", 14), ("P28", 28)],
        h @ (7 | 14 | 28) => vec![("N", h), ("W", h), ("C", h), ("S", h), ("D", 100)],
        _ => panic!("invalid period"),
    };
    arms.rotate_left(input.rotation);
    let mut records = Vec::new();
    let mut costs = Vec::new();
    for (arm, h) in arms {
        let (record, cost) = trial.fit(arm, h, false)?;
        records.push(record);
        costs.push(cost);
    }
    let out = json!({"mask":tape.mask,"payments":tape.payments,"arms":records,
                   "cost":{"arms":costs,"generation":generation}});
    println!("{out}");
    Ok(())
}
