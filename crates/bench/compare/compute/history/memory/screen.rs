// The build helper binds the reference learner and sampler without modifying their sources.
#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../retarget/margin.rs"]
mod margin;
#[cfg(test)]
mod tests;
mod window;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use loss::Loss;
use std::io::{Read, Write};
use std::time::Instant;
use task::{Sample, TRAIN, Task};
use window::{ADAPTIVE, Method};

const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];

type Batch = [[Sample; 3]; TRAIN];
type Stream = [(Average, u64); 7];

#[derive(Default)]
struct Report {
    data: Vec<u8>,
    clocks: Vec<u64>,
}

impl Report {
    fn predict(&mut self, model: &Model) {
        let start = Instant::now();
        let q: [_; TRAIN] = std::array::from_fn(|i| scores(model, i));
        self.clocks.push(start.elapsed().as_nanos() as u64);
        for row in q {
            assert!(row.iter().all(|v| v.is_finite()));
            let a = (1..3).fold(0, |a, b| if row[b] > row[a] { b } else { a });
            self.data.push(a as u8);
        }
    }

    fn fit(&mut self, batches: &[Batch], init: u64, visible: usize, id: usize, switch: usize) {
        let mut traces = Vec::new();
        let mut streams: [Stream; 2] =
            std::array::from_fn(|_| RULES.map(|r| (Average::new(r, 9), 0)));
        let mut start = Instant::now();
        let mut elapsed = 0;
        let mut learner = Learner::new(init, Loss::Huber);
        let mut method = Method::new(visible, id);
        for batch in batches {
            let loss = learner.advance(&mut method, batch);
            assert!(loss.objective.is_finite());
            let t = learner.step;
            if id == ADAPTIVE && [switch - 1, switch + 27, 336, 672].contains(&t) {
                traces.push(method.short());
            }
            if t.is_multiple_of(28) {
                elapsed += start.elapsed().as_nanos() as u64;
                for (end, stream) in [336, 672].into_iter().zip(&mut streams) {
                    if t >= end / 3 && t <= end && t.is_multiple_of(end / 12) {
                        for (average, ns) in &mut *stream {
                            let clock = Instant::now();
                            average.push(&learner.online, &[]).unwrap();
                            *ns += clock.elapsed().as_nanos() as u64;
                        }
                    }
                    if t == end {
                        self.clocks.push(elapsed);
                        self.predict(&learner.online);
                        for (average, ns) in stream {
                            self.clocks.push(*ns);
                            self.predict(average.weights().unwrap().try_into().unwrap());
                        }
                    }
                }
                start = Instant::now();
            }
        }
        for value in traces {
            self.data.extend(value.to_le_bytes());
        }
    }

    fn run(&mut self, task: Task, [replay, init, mask, jump]: [u64; 4]) {
        let order = sampling::order(mask);
        let switch = 169 + (132. * task::draw(jump, 0)) as usize;
        self.data.extend((switch as u16).to_le_bytes());
        self.data.extend(order.iter().map(|a| a[2] as u8));
        for change in [false, true] {
            let start = Instant::now();
            let mut batches: Vec<Batch> = (0..672)
                .map(|step| task.batch(replay, step, change && step + 1 >= switch))
                .collect();
            self.clocks.push(start.elapsed().as_nanos() as u64);
            for visible in [3, 2] {
                if visible == 2 {
                    let start = Instant::now();
                    for batch in &mut batches {
                        for (samples, slots) in batch.iter_mut().zip(&order) {
                            samples[slots[2]] = Sample {
                                reward: f64::NEG_INFINITY,
                                next: None,
                            };
                        }
                    }
                    self.clocks.push(start.elapsed().as_nanos() as u64);
                }
                for id in 0..=ADAPTIVE {
                    self.fit(&batches, init, visible, id, switch);
                }
            }
        }
    }
}

fn main() -> std::io::Result<()> {
    let mut input = [0; 37];
    std::io::stdin().lock().read_exact(&mut input)?;
    assert_eq!(&input[..4], b"MEM1");
    let seeds = std::array::from_fn(|i| {
        u64::from_le_bytes(input[4 + i * 8..12 + i * 8].try_into().unwrap())
    });
    let task = [Task::Dispatch, Task::Reserve][input[36] as usize];
    let mut report = Report {
        data: input.to_vec(),
        ..Report::default()
    };
    report.run(task, seeds);
    std::io::stdout().lock().write_all(&report.data)?;
    let mut clock = std::io::stderr().lock();
    for v in report.clocks {
        writeln!(clock, "{v}")?;
    }
    Ok(())
}
