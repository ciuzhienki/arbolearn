//! Record independent single, duplicate, full, and explicit CPU readouts.
//! Use the same replay and optimization stream for every readout in a run.

use arbolearn::{
    rl::{Discrete, Step, Transition},
    root::Rule,
};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp,
    dqn::{QPolicy, Row},
};
use problem::{Problem, Task};
use serde::Serialize;
use std::{
    fmt::Write,
    hash::{DefaultHasher, Hash, Hasher},
    hint::black_box,
    time::Instant,
};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type View<'a> = Discrete<&'a [f32], usize>;
type Policy = QPolicy<Mlp, Rule>;
const STEPS: usize = 64;
const BATCH: usize = 4;

#[allow(dead_code)]
#[path = "../../../../../burn/bench/q_control/problem.rs"]
mod problem;

#[derive(PartialEq, Serialize)]
enum Method {
    Double,
    Dqn,
}

#[derive(Serialize)]
struct Spec {
    task: Task,
    method: Method,
    seed: u64,
    batch: usize,
    steps: usize,
    gamma: f64,
    rate: f64,
    sync: u64,
}

fn stamp(data: &[f64]) -> u64 {
    let mut hash = DefaultHasher::new();
    for x in data {
        assert!(x.is_finite());
        x.to_bits().hash(&mut hash);
    }
    hash.finish()
}

fn features(view: &View<'_>, hash: &mut DefaultHasher) {
    for x in view.state {
        x.to_bits().hash(hash);
    }
    view.actions.hash(hash);
}

fn replay(rows: &[Row<&[f32], ()>]) -> u64 {
    let mut hash = DefaultHasher::new();
    for r in rows {
        features(&r.observation, &mut hash);
        r.action.hash(&mut hash);
        features(&r.next.observation, &mut hash);
        r.next.continuation().to_bits().hash(&mut hash);
        r.next.reward.to_bits().hash(&mut hash);
    }
    hash.finish()
}

fn words(scores: &[f64]) -> String {
    let mut text = String::new();
    for &x in scores {
        let v = x as f32;
        assert!(v.is_finite() && f64::from(v) == x);
        write!(text, "{:08x}", v.to_bits()).unwrap();
    }
    text
}

fn readout(
    normal: &Policy,
    reduced: &Policy,
    states: &[View<'_>],
    step: usize,
    out: &mut String,
) -> Result<()> {
    let full = normal.values(&states.iter().collect::<Vec<_>>())?;
    assert_eq!(states.len(), full.len());
    for (i, (view, row)) in states.iter().zip(full).enumerate() {
        let single = normal.values(&[view])?;
        let pair = normal.values(&[view, view])?;
        assert_eq!(words(&pair[0]), words(&pair[1]));
        let explicit = reduced.values(&[view])?;
        let mut scores = String::new();
        for values in [&single[0], &pair[0], &row, &explicit[0]] {
            assert_eq!(values.len(), view.actions.len());
            scores.push_str(&words(values));
        }
        writeln!(out, "Q {step} {i} {scores}")?;
    }
    Ok(())
}

fn time(
    normal: &Policy,
    reduced: &Policy,
    states: &[View<'_>],
    offset: usize,
    out: &mut String,
) -> Result<()> {
    for calls in [32, 256] {
        for position in 0..4 {
            let arm = (offset + position) % 4;
            let policy = if arm == 3 { reduced } else { normal };
            let count = if arm == 2 { 2 } else { 1 };
            let start = Instant::now();
            for i in 0..calls {
                let rows = [&states[i % states.len()]; 2];
                black_box(policy.values(&rows[..count])?);
            }
            writeln!(out, "T {calls} {arm} {}", start.elapsed().as_nanos())?;
        }
    }
    Ok(())
}

fn label(rows: &[&Row<&[f32], ()>], agent: &Dqn<Mlp>) -> Result<String> {
    let mut mask = 0u8;
    for (i, r) in rows.iter().enumerate() {
        if r.next.continuation() != 0. {
            mask |= 1 << i;
        }
    }
    // Evaluate each transition once in each grouping before the optimizer moves.
    let y = agent.targets(rows)?;
    let mut pairs = agent.targets(&rows[..2])?;
    pairs.extend(agent.targets(&rows[2..])?);
    let mut text = mask.to_string();
    for batch in [&y, &pairs] {
        assert_eq!(batch.len(), BATCH);
        text.push(' ');
        for &v in batch {
            assert!(v.is_finite());
            write!(text, "{:08x}", v.to_bits())?;
        }
    }
    for i in 0..BATCH {
        if mask & (1 << i) == 0 {
            assert_eq!(y[i].to_bits(), pairs[i].to_bits());
        }
    }
    if mask.count_ones() == 1 {
        let live = mask.trailing_zeros() as usize;
        let mut extended = rows.to_vec();
        extended.push(rows[live]);
        let z = agent.targets(&extended)?;
        assert_eq!(z.len(), BATCH + 1);
        assert_eq!(z[live].to_bits(), z[BATCH].to_bits());
        for (i, (&a, &b)) in y.iter().zip(&z).enumerate() {
            assert!(b.is_finite());
            if i != live {
                assert_eq!(a.to_bits(), b.to_bits());
            }
        }
        write!(text, " {:08x}", z[live].to_bits())?;
    }
    Ok(text)
}

struct Run {
    seed: u64,
    offset: usize,
    device: Device,
}
impl Run {
    fn train(
        &self,
        mut agent: Dqn<Mlp>,
        states: &[View<'_>],
        rows: &[Row<&[f32], ()>],
        out: &mut String,
    ) -> Result<()> {
        assert_eq!(rows.len(), STEPS * BATCH);
        let mut fit = 0;
        let mut copy = 0;
        let mut last = 0;
        let mut labels = 0;
        let mut reads = 0;
        let mut clock = 0;
        let init = stamp(&agent.model().export()?.data);
        writeln!(out, "D {:016x} {init:016x}", replay(rows))?;
        for view in states {
            assert!(view.actions.iter().all(|&x| x < 10));
            let ids: String = view
                .actions
                .iter()
                .map(|x| char::from(b'0' + *x as u8))
                .collect();
            writeln!(out, "M {ids}")?;
        }
        for (index, batch) in rows.as_chunks::<BATCH>().0.iter().enumerate() {
            let step = index + 1;
            let refs = batch.each_ref();
            let now = Instant::now();
            let live = label(&refs, &agent)?;
            labels += now.elapsed().as_nanos();
            let now = Instant::now();
            let update = agent.update(&refs)?;
            fit += now.elapsed().as_nanos();
            assert_eq!(update.step, step as u64);
            assert_eq!(update.synced, step.is_multiple_of(7));
            assert!(update.loss.is_finite());
            writeln!(out, "B {step} {:08x} {live}", update.loss.to_bits())?;
            if step.is_multiple_of(8) {
                let normal = agent.policy(Rule::Argmax);
                let now = Instant::now();
                let weights = agent.model().export()?;
                let model = Mlp::from_weights(&weights, &self.device)?.with_reductions();
                let explicit = Dqn::new(model, &self.device, agent.config())?;
                let reduced = explicit.policy(Rule::Argmax);
                last = now.elapsed().as_nanos();
                copy += last;
                assert_eq!(explicit.model().export()?, weights);
                let now = Instant::now();
                readout(&normal, &reduced, states, step, out)?;
                reads += now.elapsed().as_nanos();
                if step == STEPS {
                    let now = Instant::now();
                    time(&normal, &reduced, states, self.offset, out)?;
                    clock += now.elapsed().as_nanos();
                    writeln!(out, "F {:016x}", stamp(&weights.data))?;
                }
            }
        }
        writeln!(out, "C {fit} {copy} {last} {labels} {reads} {clock}")?;
        Ok(())
    }

    fn task(&self, task: Task, out: &mut String) -> Result<()> {
        let data = Problem::new(Spec {
            task,
            seed: self.seed,
            method: Method::Double,
            batch: BATCH,
            steps: STEPS,
            gamma: 0.9,
            rate: 0.003,
            sync: 7,
        })?;
        let net = Mlp::new(
            data.input_width(),
            127,
            data.output_width(),
            &self.device,
            self.seed,
        )?;
        let agent = Dqn::new(net, &self.device, data.config())?;
        self.train(agent, &data.observations()?, &data.rows()?, out)
    }

    fn control(&self, out: &mut String) -> Result<()> {
        let net = Mlp::new(2, 16, 3, &self.device, self.seed)?;
        let config = DqnConfig {
            gamma: 0.9,
            learning_rate: 0.01,
            sync_every: 7,
            ..Default::default()
        };
        let agent = Dqn::new(net, &self.device, config)?;
        let start = Discrete::new([1., 0.].as_slice(), [1, 0]);
        let later = Discrete::new([0., 1.].as_slice(), [2, 0]);
        let end = |reward| Step::terminal(Discrete::new([0., 0.].as_slice(), []), reward);
        let sample = |observation, action, next| Transition {
            observation,
            action,
            next,
            info: (),
        };
        let batch = [
            sample(start.clone(), 0, end(0.4)),
            sample(start.clone(), 1, Step::new(later.clone(), 0.)),
            sample(later.clone(), 0, end(-0.25)),
            sample(later.clone(), 2, end(1.)),
        ];
        let rows = batch
            .iter()
            .cycle()
            .take(BATCH * STEPS)
            .cloned()
            .collect::<Vec<_>>();
        self.train(agent, &[start, later], &rows, out)
    }
}
fn main() -> Result<()> {
    for (offset, arg) in std::env::args().skip(1).enumerate() {
        let seed: u64 = arg.parse()?;
        let run = Run {
            seed,
            offset,
            device: Device::flex(),
        };
        for (label, model) in [
            ("lake", Some(Task::Lake)),
            ("cliff", Some(Task::Cliff)),
            ("inventory", Some(Task::Inventory)),
            ("control", None),
        ] {
            let mut out = format!("S {seed} {label}\n");
            let start = Instant::now();
            if let Some(task) = model {
                run.task(task, &mut out)?;
            } else {
                run.control(&mut out)?;
            }
            writeln!(out, "E {}", start.elapsed().as_nanos())?;
            print!("{out}");
        }
    }
    Ok(())
}
