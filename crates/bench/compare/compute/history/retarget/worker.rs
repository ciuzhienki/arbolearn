// The build helper binds the reference learner and shared sampler without modifying their sources.
#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
mod margin;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;
#[cfg(test)]
mod tests;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use loss::Loss;
use margin::Method;
use std::io::{Read, Write};
use std::time::Instant;
use task::{Sample, TRAIN, Task};

const RULES: [Rule; 7] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Ema(0.5),
    Rule::Swa(2),
    Rule::Swa(3),
    Rule::Swa(5),
    Rule::Swa(7),
];
const BUDGETS: [usize; 2] = [336, 672];
const LOSSES: usize = 12;
type Batch = [[Sample; 3]; TRAIN];

#[derive(Default)]
struct Report {
    data: Vec<u8>,
    clocks: Vec<u64>,
    rows: usize,
    witness: bool,
}

struct Stream {
    end: usize,
    averages: Vec<(usize, Average, u64)>,
    witness: Vec<Model>,
}

impl Stream {
    fn new(end: usize, mask: u8) -> Self {
        assert_ne!(mask, 0);
        assert_ne!(mask & 129, 129);
        let averages = (0..8)
            .filter(|j| mask & (1 << j) != 0)
            .map(|j| (j, Average::new(RULES[j % 7], 9), 0))
            .collect();
        Self {
            end,
            averages,
            witness: Vec::new(),
        }
    }
    fn push(&mut self, model: &Model, witness: bool) {
        if witness {
            self.witness.push(*model);
        }
        for (_, average, ns) in &mut self.averages {
            let start = Instant::now();
            average.push(model, &[]).unwrap();
            *ns += start.elapsed().as_nanos() as u64;
        }
    }
    fn write(&self, report: &mut Report) {
        for &(j, ref average, elapsed) in &self.averages {
            report.clocks.push(elapsed);
            let model: &Model = average.weights().unwrap().try_into().unwrap();
            let start = Instant::now();
            let output: Vec<_> = (0..report.rows).map(|row| scores(model, row)).collect();
            report.clocks.push(start.elapsed().as_nanos() as u64);
            for row in output {
                assert!(row.iter().all(|q| q.is_finite()));
                if j == 7 {
                    let action = (1..3).fold(0, |a, b| if row[b] > row[a] { b } else { a });
                    report.data.push(action as u8);
                } else {
                    for q in row {
                        report.data.extend(q.to_le_bytes());
                    }
                }
            }
        }
        if report.witness {
            assert_eq!(self.witness.len(), 9);
            for v in self.witness.iter().flatten() {
                assert!(v.is_finite());
                report.data.extend(v.to_le_bytes());
            }
        }
    }
}

impl Report {
    fn fit(&mut self, data: &[Batch], init: u64, visible: usize, id: u8, masks: [u8; 2]) {
        let mut streams: Vec<_> = BUDGETS
            .into_iter()
            .zip(masks)
            .filter(|(_, m)| *m != 0)
            .map(|(b, m)| Stream::new(b, m))
            .collect();
        let until = streams.last().unwrap().end;
        let mut start = Instant::now();
        let mut learner = Learner::new(init, Loss::Huber);
        let mut method = Method::new(visible, id);
        let mut elapsed = 0;
        for batch in &data[..until] {
            let m = learner.advance(&mut method, batch);
            assert!(m.objective.is_finite() && m.common.is_finite());
            let t = learner.step;
            if t.is_multiple_of(28) {
                elapsed += start.elapsed().as_nanos() as u64;
                for s in &mut streams {
                    if t >= s.end / 3 && t <= s.end && t.is_multiple_of(s.end / 12) {
                        s.push(&learner.online, self.witness);
                    }
                    if t == s.end {
                        self.clocks.push(elapsed);
                        s.write(self);
                    }
                }
                start = Instant::now();
            }
        }
    }

    fn run(&mut self, task: Task, seeds: [u64; 3], request: &[u8]) {
        let order = sampling::order(seeds[2]);
        self.data
            .extend(order.into_iter().flatten().map(|v| v as u8));
        let start = Instant::now();
        let mut batches: Vec<Batch> = (0..672).map(|step| task.batch(seeds[0], step)).collect();
        self.clocks.push(start.elapsed().as_nanos() as u64);
        // The larger mask owns all observations. Record each physical transition aggregate only once.
        let mut r = [0.; 90];
        let mut hits = [0u16; 90];
        for (step, batch) in batches.iter().enumerate() {
            for (k, s) in batch.iter().flatten().enumerate() {
                r[k] += s.reward;
                hits[k] += s.next.map_or(0, |j| (j % 2) as u16);
            }
            if BUDGETS.contains(&(step + 1)) {
                for k in 0..90 {
                    self.data.extend(r[k].to_le_bytes());
                    self.data.extend(hits[k].to_le_bytes());
                }
            }
        }
        for visible in [3, 2] {
            if visible == 2 {
                for batch in &mut batches {
                    for (samples, slots) in batch.iter_mut().zip(&order) {
                        samples[slots[2]] = Sample {
                            reward: f64::NEG_INFINITY,
                            next: None,
                        };
                    }
                }
            }
            let begin = (3 - visible) * LOSSES * 2;
            for (id, pair) in request[begin..begin + LOSSES * 2]
                .as_chunks::<2>()
                .0
                .iter()
                .copied()
                .enumerate()
            {
                if pair != [0, 0] {
                    self.fit(&batches, seeds[1], visible, id as u8, pair);
                }
            }
        }
    }
}

fn main() -> std::io::Result<()> {
    let mut input = [0; 31 + 4 * LOSSES];
    std::io::stdin().lock().read_exact(&mut input)?;
    assert_eq!(&input[..4], b"RTG1");
    let seeds = std::array::from_fn(|i| {
        u64::from_le_bytes(input[4 + i * 8..12 + i * 8].try_into().unwrap())
    });
    let task = match input[28] {
        0 => Task::Dispatch,
        1 => Task::Reserve,
        2 => Task::Service,
        _ => panic!("task"),
    };
    assert!(input[29] <= 1 && input[30] <= 1);
    let mut report = Report {
        data: input.to_vec(),
        rows: if input[29] == 0 { 30 } else { 54 },
        witness: input[30] == 1,
        ..Report::default()
    };
    report.run(task, seeds, &input[31..]);
    std::io::stdout().lock().write_all(&report.data)?;
    let mut clock = std::io::stderr().lock();
    for v in report.clocks {
        writeln!(clock, "{v}")?;
    }
    Ok(())
}
