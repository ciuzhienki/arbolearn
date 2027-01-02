//! One fit history per process, sharing fresh independent observations across methods.
use arbolearn::rl::{Discrete, Step, Transition, control::EpsilonGreedy};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp, MlpWeights, default_device,
    dqn::{QPolicy, Row, Rule},
};
use sample::Tape;
use serde_json::{Value, json};
use std::time::Instant;

mod backup;
mod sample;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Obs = Discrete<[f32; 3], usize>;
const STOPS: [usize; 2] = [48, 96];
const TRAIN_STEPS: usize = STOPS[1];

fn timed<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let start = Instant::now();
    let result = f();
    *ns += start.elapsed().as_nanos();
    result
}

fn bits(w: &[f64]) -> Vec<u32> {
    w.iter().map(|&x| (x as f32).to_bits()).collect()
}

fn forecast(w: &MlpWeights, device: &Device, query: &[&Obs]) -> Result<Vec<u32>> {
    let model = Mlp::from_weights(w, device)?;
    let policy = QPolicy::from_model(model, device, EpsilonGreedy::GREEDY)?;
    Ok(bits(&policy.values(query)?.concat()))
}

impl Tape {
    fn fit(&self, device: &Device, init: u64, key: &str, witness: bool) -> Result<(Value, Value)> {
        let rule = key.as_bytes()[0];
        let (h, rate) = key[1..].split_once('-').unwrap();
        let period = h.parse::<u64>()?;
        let config = DqnConfig {
            rule: Rule::Double,
            gamma: self.discount,
            learning_rate: [0.004, 0.016, 0.032][rate.parse::<usize>()?],
            sync_every: period,
        };
        let mut ns = [0; 9];
        let mut model = timed(&mut ns[0], || {
            Dqn::new(Mlp::new(3, 32, 3, device, init)?, device, config)
        })?;
        let mut sums = [[0.; 227]; 2];
        let query: Vec<_> = self.query.iter().collect();
        let mut windows = vec![];
        let mut copies = 0;
        let mut clocks = vec![];
        let mut trace = vec![];
        let mut evidence = vec![];
        let mut choices = String::new();
        let mut traffic = [0usize; 4];
        for (i, batch) in self.trajectories.iter().enumerate() {
            let t = i + 1;
            let prove = witness && matches!(t, 1 | 2 | 7 | 8 | 14 | 15 | 28 | 29 | 48 | 49 | 96);
            let backup = backup::Step {
                model: &model,
                query: &self.query,
                discount: self.discount as f32,
                immediate: period == 1,
                rule,
            };
            let labels = backup.apply(batch, &mut ns[1..4], prove)?;
            traffic[0] += 1;
            traffic[1] += batch.live.len();
            traffic[2] += usize::from(labels.target_inputs > 0);
            traffic[3] += labels.target_inputs;
            choices.push_str(&labels.policy);
            if let Some(proof) = labels.evidence {
                let current = timed(&mut ns[8], || {
                    model
                        .policy(EpsilonGreedy::GREEDY)
                        .values(&query[..batch.rows.len()])
                })?;
                evidence.push((t, proof, bits(&current.concat())));
            }
            let rows = timed(&mut ns[4], || {
                let mut items: Vec<Row<[f32; 3], ()>> = Vec::with_capacity(batch.rows.len() * 3);
                for (s, group) in batch.rows.iter().enumerate() {
                    for edge in group {
                        let r = f64::from(edge.reward);
                        let next = match edge.next {
                            Some(j) => Step::new(self.query[j].clone(), r),
                            None => Step::terminal(Discrete::new([0.; 3], []), r),
                        };
                        items.push(Transition {
                            observation: self.query[s].clone(),
                            action: edge.action,
                            next,
                            info: (),
                        });
                    }
                }
                items
            });
            let refs: Vec<_> = timed(&mut ns[4], || rows.iter().collect());
            if prove {
                timed(&mut ns[8], || -> Result<()> {
                    if period == 1 {
                        assert_eq!(model.model().export()?, model.target().export()?);
                    }
                    if rule == b'D' {
                        let ordinary = model.targets(&refs)?;
                        let diff = ordinary
                            .iter()
                            .zip(&labels.y)
                            .map(|(&x, &y)| (f64::from(x) - y).abs())
                            .fold(0., f64::max);
                        assert!(diff < 1e-4);
                    }
                    Ok(())
                })?;
            }
            let update = timed(&mut ns[4], || model.update_returns(&refs, &labels.y))?;
            assert_eq!(update.step, t as u64);
            assert_eq!(update.synced, update.step.is_multiple_of(period));
            assert!(update.loss.is_finite() && update.loss >= 0.);
            copies += usize::from(update.synced);
            let due = STOPS.map(|stop| t >= stop / 3 && t <= stop && t.is_multiple_of(stop / 12));
            if due.contains(&true) {
                let mut w = timed(&mut ns[5], || -> Result<_> {
                    let params = model.model().export()?;
                    for (apply, sum) in due.into_iter().zip(&mut sums) {
                        if apply {
                            for (x, &v) in sum.iter_mut().zip(&params.data) {
                                *x += v;
                            }
                        }
                    }
                    Ok(params)
                })?;
                if witness {
                    trace.push((t, bits(&w.data)));
                }
                if let Some(k) = STOPS.iter().position(|&n| n == t) {
                    let last = timed(&mut ns[6], || forecast(&w, device, &query))?;
                    let mean = timed(&mut ns[7], || {
                        w.data = sums[k].map(|x| x / 9.).to_vec();
                        forecast(&w, device, &query)
                    })?;
                    windows.push(json!([last, mean, traffic, copies, update.loss.to_bits()]));
                    clocks.push(ns);
                }
            }
        }
        Ok((
            json!([key, choices, windows, trace, evidence]),
            json!(clocks),
        ))
    }
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--check"] {
        sample::check();
        backup::check();
        return Ok(());
    }
    let seeds = std::array::from_fn(|j| args[j].parse().unwrap());
    let mut sample_ns = 0;
    let data = timed(&mut sample_ns, || {
        sample::Samples::generate(seeds, args[4] == "relay", &args[5])
    });
    let observations = json!([data.outcomes, data.phases]);
    if args[5] == "example" {
        println!("{observations}");
        return Ok(());
    }
    let offset = args[6].parse::<usize>()?;
    let mut results = vec![];
    let mut clocks = vec![];
    let device = default_device();
    for index in 0..2 {
        let sparse = (index + offset - 1) % 2 == 1;
        let mut ns = 0;
        let tape = timed(&mut ns, || data.build(sparse));
        let mut items = vec![];
        let mut costs = vec![];
        for key in args[7 + usize::from(sparse)].split(',') {
            let proof = offset == 1;
            let (entry, clock) = tape.fit(&device, seeds[1], key, proof)?;
            items.push(entry);
            costs.push(clock);
        }
        results.push((sparse, items));
        clocks.push((ns, costs));
    }
    println!(
        "{}",
        json!({"args":args,"tape":observations,"results":results,"ns":[sample_ns,clocks]})
    );
    Ok(())
}
