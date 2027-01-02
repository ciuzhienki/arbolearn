//! One fresh block. The sampled behavior path never follows a teacher.
use arbolearn::learning::Learner;
use arbolearn_burn::{
    Mlp, default_device,
    supervised::{Objective, Supervised},
};
use problem::{Counts, N, Path, State, action, tree};
use serde_json::{Value, json};
use std::{cell::Cell, collections::BTreeMap, time::Instant};

mod problem;
#[allow(dead_code)]
#[path = "../../history/task.rs"]
mod stream;
use stream::draw;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STUDY: usize = 128;
const H: usize = 16;
const TEACHERS: [&str; 3] = ["C", "S", "F"];
const EPOCHS: usize = 12;

fn elapsed<T>(f: impl FnOnce() -> T) -> (T, u128) {
    let now = Instant::now();
    let result = f();
    (result, now.elapsed().as_nanos())
}

fn sampled(paths: &[Path], seed: u64) -> Vec<State<'_>> {
    let mut all = Vec::with_capacity(STUDY * N);
    for path in paths {
        let mut state = path.start();
        for _ in 0..N {
            let actions: Vec<_> = (0..3).filter(|&a| state.legal(a)).collect();
            let j = (draw(seed, all.len()) * actions.len() as f64) as usize;
            all.push(state);
            state = state.step(actions[j]).1;
        }
    }
    all
}

fn teacher(key: &str, states: &[State<'_>]) -> Result<(Vec<usize>, Counts)> {
    let mut labels = Vec::with_capacity(states.len());
    let work = Cell::new([0; 7]);
    let mut n = [0; 7];
    for batch in states.as_chunks::<N>().0 {
        let plan = (key == "F").then(|| batch[0].path.solve(&mut n));
        for &state in batch {
            let a = match key {
                "C" => state.improve(&mut n),
                "S" => action(&mut tree(state, &work), &work, false)?,
                "F" => plan.as_ref().unwrap()[state.t][state.stock],
                _ => unreachable!(),
            };
            assert!(state.legal(a));
            labels.push(a);
        }
    }
    assert_eq!(labels.len(), states.len());
    Ok((labels, if key == "S" { work.get() } else { n }))
}

struct Network {
    inputs: usize,
    outputs: usize,
    w: Vec<f64>,
}
impl Network {
    fn predict(&self, state: State<'_>) -> [f64; 3] {
        let x = state.features();
        let (first, tail) = self.w.split_at(self.inputs * H);
        let (bias, tail) = tail.split_at(H);
        let (second, out) = tail.split_at(H * self.outputs);
        let mut q = [0.; 3];
        for (i, &b) in bias.iter().enumerate() {
            let mut dot = b;
            for j in 0..self.inputs {
                dot += first[j * H + i] * f64::from(x[j]);
            }
            for a in 0..self.outputs {
                q[a] += dot.max(0.) * second[i * self.outputs + a];
            }
        }
        for a in 0..self.outputs {
            q[a] += out[a];
        }
        q
    }

    fn fit(
        states: &[State<'_>],
        labels: &[usize],
        rate: usize,
        initial: u64,
        shuffle: u64,
    ) -> Result<(Self, Value)> {
        let storage = states[0].path.storage;
        let inputs = if storage { 10 } else { 18 };
        let outputs = if storage { 3 } else { 2 };
        let data: Vec<_> = states
            .iter()
            .zip(labels)
            .map(|(&s, &a)| {
                let mut y = vec![0.; outputs];
                y[a] = 1.;
                (s.features()[..inputs].to_vec(), y)
            })
            .collect();
        let device = default_device();
        let net = Mlp::new(inputs, H, outputs, &device, initial)?;
        let mut agent =
            Supervised::new(net, &device, Objective::CrossEntropy, [0.003, 0.01][rate])?;
        let mut loss = 0f32;
        for epoch in 0..EPOCHS {
            let mut order: Vec<_> = data.iter().collect();
            for i in (1..order.len()).rev() {
                let j = (draw(shuffle, epoch * data.len() + i) * (i + 1) as f64) as usize;
                order.swap(i, j);
            }
            for batch in order.chunks(32) {
                loss = agent.update(batch)?;
            }
        }
        let model = Self {
            inputs,
            outputs,
            w: agent.model().export()?.data,
        };
        let probes = agent
            .predictor()
            .predict(&data[..32].iter().map(|r| &r.0).collect::<Vec<_>>())?;
        for (s, expected) in states.iter().zip(&probes) {
            let q = model.predict(*s);
            for a in 0..outputs {
                assert!((q[a] - f64::from(expected[a])).abs() <= 2e-5);
            }
        }
        let bits: Vec<_> = model.w.iter().map(|&x| (x as f32).to_bits()).collect();
        let probe: Vec<_> = probes.into_iter().flatten().map(f32::to_bits).collect();
        Ok((model, json!({"w":bits,"probe":probe,"loss":loss.to_bits()})))
    }
}

fn play(paths: &[Path], key: &str, net: Option<&Network>) -> Result<(Vec<[i32; 2]>, Counts)> {
    let mut scores = Vec::with_capacity(paths.len());
    let mut n = [0; 7];
    let work = Cell::new([0; 7]);
    for path in paths {
        let mut s = path.start();
        let dp = (key == "dp").then(|| path.solve(&mut n));
        let mut retained = (key == "reuse").then(|| tree(s, &work));
        let mut ticks = 0;
        let mut code = 0;
        for _ in 0..N {
            let chosen = match key {
                "greedy" => s.greedy(),
                "improve" => s.improve(&mut n),
                "dp" => dp.as_ref().unwrap()[s.t][s.stock],
                "search" => action(&mut tree(s, &work), &work, false)?,
                "reuse" => action(retained.as_mut().unwrap(), &work, true)?,
                _ => {
                    let q = net.unwrap().predict(s);
                    s.best(|a| q[a])
                }
            };
            assert!(s.legal(chosen));
            code = code * 3 + chosen as i32;
            let (reward, next) = s.step(chosen);
            ticks += reward;
            s = next;
            if s.t < N
                && let Some(root) = &mut retained
            {
                root.advance(chosen)?;
            }
        }
        scores.push([code, ticks]);
    }
    Ok((
        scores,
        if matches!(key, "search" | "reuse") {
            work.get()
        } else {
            n
        },
    ))
}

fn rotate<T>(list: &mut [T], by: usize) {
    list.rotate_left(by % list.len());
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let storage = args[0] == "storage";
    let test = matches!(args[1].as_str(), "a" | "b");
    let rotation = args[2].parse::<usize>()?;
    let [train, behavior, initial, shuffle, eval] =
        std::array::from_fn(|i| args[i + 3].parse::<u64>().unwrap());
    let ((training, tests), paths_ns) = elapsed(|| {
        let source = (0..STUDY)
            .map(|i| Path::new(storage, train, i, false))
            .collect::<Vec<_>>();
        let tests = (0..=usize::from(test))
            .map(|shift| {
                (0..if test { 64 } else { 32 })
                    .map(|i| Path::new(storage, eval, i, shift == 1))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        (source, tests)
    });
    let (states, behavior_ns) = elapsed(|| sampled(&training, behavior));
    let mut teachers = BTreeMap::new();
    let mut networks = BTreeMap::new();
    let mut models = BTreeMap::new();
    let mut cost = BTreeMap::new();
    let mut order = TEACHERS;
    rotate(&mut order, rotation);
    for name in order {
        let (raw, ns) = elapsed(|| teacher(name, &states));
        let (labels, work) = raw?;
        cost.insert(name.to_owned(), ns);
        teachers.insert(name, json!({"labels":labels,"work":work}));
        let rates: Vec<_> = if args[8] == "both" {
            vec![rotation % 2, 1 - rotation % 2]
        } else {
            let index = TEACHERS.iter().position(|&k| k == name).unwrap();
            vec![(args[8].as_bytes()[index] - b'0') as usize]
        };
        for r in rates {
            let key = format!("{name}{r}");
            let (res, ns) = elapsed(|| Network::fit(&states, &labels, r, initial, shuffle));
            let (model, info) = res?;
            models.insert(key.clone(), model);
            networks.insert(key.clone(), info);
            cost.insert(key, ns);
        }
    }
    let mut methods = vec!["greedy", "improve", "dp", "search", "reuse"];
    methods.extend(models.keys().map(String::as_str));
    rotate(&mut methods, rotation);
    let mut deploy = BTreeMap::new();
    let mut times = BTreeMap::new();
    for key in methods {
        let mut trials = vec![];
        let mut clocks = vec![];
        for paths in &tests {
            let (run, ns) = elapsed(|| play(paths, key, models.get(key)));
            trials.push(run?);
            clocks.push(ns);
        }
        deploy.insert(key, trials);
        times.insert(key, clocks);
    }
    println!(
        "{}",
        json!({"args":args,"teachers":teachers,"networks":networks,"deploy":deploy,
        "ns":{"paths":paths_ns,"behavior":behavior_ns,"prepare":cost,"deploy":times}})
    );
    Ok(())
}
