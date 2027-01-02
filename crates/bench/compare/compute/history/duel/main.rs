//! One independent paired history through the public CPU learner.
use arbolearn::rl::{Discrete, Step, Transition};
use arbolearn_burn::{
    Checkpoint, Device, Dqn, DqnConfig, Mlp, MlpWeights, Network, default_device, dqn::Row,
};
use burn::module::Module;
use burn::tensor::{Tensor, TensorData};
use models::{Head, Split, data};
use serde::Deserialize;
use serde_json::{Value, json};
use std::time::Instant;

#[allow(dead_code)]
mod common;
mod models;
mod route;
#[allow(dead_code)]
mod running;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Item = Row<[f32; 3], ()>;
type Observation = Discrete<[f32; 3], usize>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Input {
    seeds: [u64; 3],
    task: String,
    screen: bool,
    order: Vec<usize>,
}

fn timed<T>(ns: &mut u128, f: impl FnOnce() -> T) -> T {
    let t = Instant::now();
    let x = f();
    *ns += t.elapsed().as_nanos();
    x
}
fn config(id: usize) -> DqnConfig {
    DqnConfig {
        gamma: 0.95,
        learning_rate: if id % 2 == 0 { 0.004 } else { 0.002 },
        sync_every: if id % 4 < 2 { 14 } else { 7 },
        ..DqnConfig::default()
    }
}

fn weights(w: &MlpWeights) -> Vec<u32> {
    w.data
        .iter()
        .map(|&v| {
            assert!(v.is_finite() && f64::from(v as f32) == v);
            (v as f32).to_bits()
        })
        .collect()
}

fn scores(m: &impl Network, inputs: &Tensor<2>) -> Vec<u32> {
    data(m.valid().forward(inputs.clone()))
        .into_iter()
        .map(f32::to_bits)
        .collect()
}

struct Trial<'a> {
    device: &'a Device,
    initial: &'a MlpWeights,
    tape: &'a route::Tape,
    query: Tensor<2>,
    initial_scores: Vec<u32>,
}

impl Trial<'_> {
    fn fit<M: Head>(&self, id: usize, resume: bool) -> Result<(Value, Value)> {
        assert!(id < 12);
        let cfg = config(id);
        let fresh = || -> Result<_> {
            Ok(Dqn::new(
                M::initial(self.initial, self.device, id / 4)?,
                self.device,
                cfg,
            )?)
        };
        let (mut setup, mut fit, mut fold, mut average, mut audit) = (0, 0, 0, 0, 0);
        let mut model = timed(&mut setup, fresh)?;
        let first = timed(&mut audit, || -> Result<_> {
            assert_eq!(weights(&model.model().fold()?), weights(self.initial));
            assert_eq!(weights(&model.target().fold()?), weights(self.initial));
            assert_eq!(scores(model.model(), &self.query), self.initial_scores);
            assert_eq!(scores(model.target(), &self.query), self.initial_scores);
            let rows = self.tape.batches[0].iter().collect::<Vec<_>>();
            Ok(model
                .targets(&rows)?
                .into_iter()
                .map(f32::to_bits)
                .collect::<Vec<_>>())
        })?;
        let dates = [120, 288].map(running::dates);
        let mut accum = [vec![0f64; 392], vec![0f64; 392]];
        let mut n = [0usize; 2];
        let mut samples = vec![];
        let mut windows = vec![];
        let mut costs = vec![];
        let mut losses = vec![];
        let mut copies = 0;
        for (index, batch) in self.tape.batches.iter().enumerate() {
            let k = index + 1;
            let report = timed(&mut fit, || model.update(&batch.iter().collect::<Vec<_>>()))?;
            assert!(report.loss.is_finite() && report.loss >= 0.);
            assert_eq!(report.step, k as u64);
            assert_eq!(report.synced, report.step.is_multiple_of(cfg.sync_every));
            losses.push(report.loss.to_bits());
            copies += usize::from(report.synced);
            if resume && k == 129 {
                let saved = model.checkpoint()?.to_bytes()?;
                let mut rebuilt = fresh()?;
                rebuilt.restore(&Checkpoint::from_bytes(saved)?)?;
                assert_eq!(model.model().fold()?, rebuilt.model().fold()?);
                assert_eq!(model.target().fold()?, rebuilt.target().fold()?);
                model = rebuilt;
            }
            if !dates.iter().any(|d| d.contains(&k)) {
                continue;
            }
            let last = timed(&mut fold, || model.model().fold())?;
            samples.push(json!([k, weights(&last)]));
            timed(&mut average, || {
                for j in 0..2 {
                    if dates[j].contains(&k) {
                        n[j] += 1;
                        for (sum, v) in accum[j].iter_mut().zip(&last.data) {
                            *sum += *v;
                        }
                    }
                }
            });
            if !matches!(k, 120 | 288) {
                continue;
            }
            let j = usize::from(k == 288);
            assert_eq!(n[j], 9);
            let mean = timed(&mut average, || MlpWeights {
                inputs: 3,
                hidden: 32,
                outputs: 8,
                data: accum[j]
                    .iter()
                    .map(|s| f64::from((s / 9.) as f32))
                    .collect(),
            });
            let mut build = [0; 2];
            let mut inference = [0; 2];
            let mut predictions = vec![];
            for (i, w) in [&last, &mean].into_iter().enumerate() {
                let deployed = timed(&mut build[i], || Mlp::from_weights(w, self.device))?;
                predictions.push(timed(&mut inference[i], || scores(&deployed, &self.query)));
            }
            timed(&mut audit, || {
                assert_eq!(scores(model.model(), &self.query), predictions[0])
            });
            windows
                .push(json!({"step":k,"copies":copies,"mean":weights(&mean),"scores":predictions}));
            costs.push(json!({"fit":fit,"fold":fold,"average":average,"audit":audit,"build":build,"inference":inference}));
        }
        Ok((
            json!({"id":id,"first":first,"losses":losses,"samples":samples,"windows":windows}),
            json!({"id":id,"setup":setup,"windows":costs}),
        ))
    }

    fn impulse<M: Head>(&self, head: usize, expected: [f64; 2]) -> Result<Vec<f64>> {
        let mut zero = self.initial.clone();
        zero.data.fill(0.);
        let cfg = config(0);
        let mut learner = Dqn::new(M::initial(&zero, self.device, head)?, self.device, cfg)?;
        let row: Item = Transition {
            observation: Discrete::new([0.; 3], [0, 1, 2, 3, 4, 5, 6, 7]),
            action: 0,
            next: Step::terminal(Discrete::new([0.; 3], []), 0.5),
            info: (),
        };
        learner.update(&[&row])?;
        let w = learner.model().fold()?;
        assert!(w.data[..384].iter().all(|&x| x == 0.));
        let ratios = w.data[384..]
            .iter()
            .map(|v| v / cfg.learning_rate)
            .collect::<Vec<_>>();
        for (i, x) in ratios.iter().enumerate() {
            assert!((x - expected[usize::from(i != 0)]).abs() < 2e-6);
        }
        Ok(ratios)
    }
    fn verify(&self) -> Result<()> {
        // For a residual of -0.5 include the public Adam denominator epsilon.
        let adam = |g: f64| g / (g.abs() + 1e-5);
        let v = adam(0.5);
        let a = adam(0.5 * 7. / 8.);
        let other = adam(-0.5 / 8.);
        let mean = (a + 7. * other) / 8.;
        let impulses = vec![
            self.impulse::<Mlp>(0, [v, 0.])?,
            self.impulse::<Split>(1, [v + v, v])?,
            self.impulse::<Split>(2, [v + a - mean, v + other - mean])?,
        ];
        let mut rounding = vec![];
        for head in 1..=2 {
            let m = Split::initial(self.initial, self.device, head)?.valid();
            let q1 = data(m.forward(self.query.clone()));
            let q2 = data(m.score_first(self.query.clone()));
            let max = q1
                .iter()
                .zip(&q2)
                .map(|(x, y)| (x - y).abs())
                .fold(0., f32::max);
            let changed = q1
                .iter()
                .zip(&q2)
                .filter(|(x, y)| x.to_bits() != y.to_bits())
                .count();
            let winner = |x: &[f32]| (1..8).fold(0, |i, j| if x[j] > x[i] { j } else { i });
            let flips = q1
                .chunks_exact(8)
                .zip(q2.chunks_exact(8))
                .filter(|(x, y)| winner(x) != winner(y))
                .count();
            assert!(max < 1e-5);
            rounding.push(json!({"max":max,"changed":changed,"flips":flips}));
        }
        assert_eq!(
            self.fit::<Split>(8, false)?.0,
            self.fit::<Split>(8, true)?.0
        );
        println!("{}", json!({"impulses":impulses,"rounding":rounding}));
        Ok(())
    }
}

fn main() -> Result<()> {
    let req: Input = serde_json::from_reader(std::io::stdin().lock())?;
    let mut setup = 0;
    let device = default_device();
    let (tape, init) = timed(&mut setup, || -> Result<_> {
        Ok((
            route::generate(&req),
            Mlp::new(3, 32, 8, &device, req.seeds[1])?,
        ))
    })?;
    let initial = init.export()?;
    let values = tape
        .queries
        .iter()
        .flat_map(|x| x.state)
        .collect::<Vec<_>>();
    let query: Tensor<2> =
        Tensor::from_data(TensorData::new(values, [tape.queries.len(), 3]), &device);
    let initial_scores = scores(&init, &query);
    let trial = Trial {
        device: &device,
        initial: &initial,
        tape: &tape,
        query,
        initial_scores,
    };
    if std::env::args().nth(1).as_deref() == Some("--self-test") {
        return trial.verify();
    }
    let mut arms: Vec<Value> = Vec::new();
    let mut costs = vec![];
    for id in req.order {
        let (result, cost) = if id < 4 {
            trial.fit::<Mlp>(id, false)?
        } else {
            trial.fit::<Split>(id, false)?
        };
        if let Some(a) = arms.first() {
            assert_eq!(a["first"], result["first"]);
            assert_eq!(a["losses"][0], result["losses"][0]);
        }
        arms.push(result);
        costs.push(cost);
    }
    let record = json!({"support":tape.support,"trace":tape.trace,"initial":weights(&initial),
        "scores":trial.initial_scores,"arms":arms,"cost":{"setup":setup,"arms":costs}});
    // Share the transport format of the existing CPU dispatcher.
    if std::env::args().nth(1).as_deref() == Some("lag::record") {
        print!("lag result ");
    }
    println!("{record}");
    Ok(())
}
