// The private build helper supplies the training loop, action order, and empirical planner.
#[allow(dead_code)]
#[path = "../average.rs"]
mod average;
#[allow(dead_code)]
#[path = "../loss.rs"]
mod loss;
#[cfg(test)]
mod tests;

use average::{Average, Rule};
use learn::{Learner, Model, scores};
use std::io::{Read, Write};
use std::time::Instant;
use task::{GAMMA, Sample, TRAIN, Task};

type Batch = [[Sample; 3]; TRAIN];
type Policy = [u8; TRAIN];

fn policy_pass(policy: &Policy, batch: &Batch) -> f64 {
    let mut value = [0.; TRAIN];
    for i in (0..TRAIN).rev() {
        let obs = batch[i][usize::from(policy[i])];
        value[i] = obs.reward + obs.next.map_or(0., |j| GAMMA * value[j]);
    }
    value.iter().sum::<f64>() / TRAIN as f64
}

fn difference(policies: &[Policy; 2], batch: &Batch) -> f64 {
    policy_pass(&policies[1], batch) - policy_pass(&policies[0], batch)
}

fn choose(d: &[f64]) -> (f64, f64, u8) {
    assert!(d.len() > 1);
    let n = d.len() as f64;
    let mean = d.iter().sum::<f64>() / n;
    let variance = d.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.);
    let se = (variance / n).sqrt();
    assert!(mean.is_finite() && se.is_finite());
    (mean, se, u8::from(mean > se + 1e-10))
}

fn reading(model: &Model, n: usize) -> Vec<u8> {
    (0..n)
        .map(|i| {
            let row = scores(model, i);
            assert!(row.iter().all(|q| q.is_finite()));
            greedy(row)
        })
        .collect()
}

fn weights(avg: &Average) -> &Model {
    avg.weights().unwrap().try_into().unwrap()
}

struct Stream {
    end: usize,
    spacing: usize,
    rows: usize,
    means: [Average; 7],
    singles: Vec<u8>,
    tables: [Table; 5],
    proxy: Option<[Average; 2]>,
    policies: [Policy; 2],
    old: Vec<Batch>,
    fresh: Vec<f64>,
    ids: [u8; 2],
    clocks: [u64; 8],
}

impl Stream {
    fn new(end: usize, ids: [u8; 2]) -> Self {
        assert!(ids == [255; 2] || ids[0] != ids[1]);
        let active = ids != [255; 2];
        Self {
            end,
            spacing: end / 12,
            rows: if active { 54 } else { 30 },
            means: RULES.map(|r| Average::new(r, 9)),
            singles: Vec::new(),
            tables: [[(0., 0); 90]; 5],
            proxy: active.then(|| ids.map(|id| Average::new(RULES[usize::from(id)], 9))),
            policies: [[0; TRAIN]; 2],
            old: Vec::new(),
            fresh: Vec::new(),
            ids,
            clocks: [0; 8],
        }
    }

    fn at(&self, t: usize) -> bool {
        t >= self.end / 3 && t <= self.end && t.is_multiple_of(self.spacing)
    }

    // Capture training predictions before using the next batch. The final checkpoint is not yet available.
    fn observe(&mut self, step: usize, rows: &[[f64; 3]; TRAIN]) {
        if step >= self.end || !self.at(step) {
            return;
        }
        if let Some(proxies) = &mut self.proxy {
            let now = Instant::now();
            for (j, avg) in proxies.iter_mut().enumerate() {
                avg.push(rows.as_flattened(), &[]).unwrap();
                if step + self.spacing == self.end {
                    let q = avg.weights().unwrap();
                    for (k, r) in q.as_chunks::<3>().0.iter().enumerate() {
                        self.policies[j][k] = greedy(r.map(|x| x as f32));
                    }
                }
            }
            self.clocks[1] += now.elapsed().as_nanos() as u64;
        }
    }

    fn after(&mut self, t: usize, model: &Model, batch: &Batch) {
        if t > self.end {
            return;
        }
        if self.at(t) {
            let start = Instant::now();
            self.singles.extend(reading(model, self.rows));
            self.clocks[2] += start.elapsed().as_nanos() as u64;
            let start = Instant::now();
            for avg in &mut self.means {
                avg.push(model, &[]).unwrap();
            }
            self.clocks[3] += start.elapsed().as_nanos() as u64;
        }
        let start = Instant::now();
        for (table, blocks) in self.tables.iter_mut().zip([1, 2, 4, 8, 12]) {
            if t > self.end - blocks * self.spacing {
                for ((sum, hits), obs) in table.iter_mut().zip(batch.iter().flatten()) {
                    *sum += obs.reward;
                    *hits += obs.next.map_or(0, |i| (i % 2) as u16);
                }
            }
        }
        self.clocks[4] += start.elapsed().as_nanos() as u64;
        if self.proxy.is_some() {
            if t > self.end - self.spacing {
                let start = Instant::now();
                self.fresh.push(difference(&self.policies, batch));
                self.clocks[5] += start.elapsed().as_nanos() as u64;
            } else if t > self.end - 2 * self.spacing {
                let start = Instant::now();
                self.old.push(*batch);
                self.clocks[6] += start.elapsed().as_nanos() as u64;
            }
        }
    }

    fn write(&mut self, prefix: &[u8], out: &mut Vec<u8>, clocks: &mut Vec<u64>) {
        assert_eq!(self.singles.len(), 9 * self.rows);
        out.extend(&self.singles);
        let start = Instant::now();
        for avg in &self.means {
            out.extend(reading(weights(avg), self.rows));
        }
        self.clocks[7] += start.elapsed().as_nanos() as u64;
        let start = Instant::now();
        for (table, blocks) in self.tables.iter().zip([1, 2, 4, 8, 12]) {
            let q = optimal(table, (self.spacing * blocks) as f64);
            assert!(q.iter().all(|x| x.is_finite()));
            out.extend(q.as_chunks::<3>().0.iter().copied().map(greedy));
            if self.rows == 54 {
                out.extend(interpolate(&q));
            }
        }
        self.clocks[4] += start.elapsed().as_nanos() as u64;
        if self.proxy.is_some() {
            assert_eq!(prefix.len(), 60);
            out.extend(prefix);
            out.extend(self.policies.as_flattened());
            let start = Instant::now();
            let earlier: Vec<_> = self
                .old
                .iter()
                .map(|batch| difference(&self.policies, batch))
                .collect();
            self.clocks[6] += start.elapsed().as_nanos() as u64;
            for (j, row) in [earlier.as_slice(), self.fresh.as_slice()]
                .into_iter()
                .enumerate()
            {
                assert_eq!(row.len(), self.spacing);
                let start = Instant::now();
                let (mean, se, winner) = choose(row);
                self.clocks[6 - j] += start.elapsed().as_nanos() as u64;
                for v in row.iter().chain([mean, se].iter()) {
                    out.extend(v.to_le_bytes());
                }
                out.push(winner);
            }
        }
        clocks.extend(self.clocks);
    }
}

fn main() -> std::io::Result<()> {
    let mut input = [0; 42];
    std::io::stdin().lock().read_exact(&mut input)?;
    assert_eq!(&input[..4], b"CHL1");
    let [replay, init, jump, local] = std::array::from_fn(|i| {
        u64::from_le_bytes(input[4 + 8 * i..12 + 8 * i].try_into().unwrap())
    });
    let task = [Task::Dispatch, Task::Reserve][usize::from(input[36])];
    let change = |seed, k| 169 + (132. * task::draw(seed, k)) as usize;
    let times = match input[37] {
        0 => [673; 5],
        1 => [change(jump, 0); 5],
        2 => std::array::from_fn(|x| change(local, x)),
        _ => panic!("invalid schedule"),
    };
    let mut streams: [_; 2] =
        std::array::from_fn(|j| Stream::new([336, 672][j], [input[38 + 2 * j], input[39 + 2 * j]]));
    let mut out = input.to_vec();
    let mut clocks = Vec::new();
    let mut prefix = [Vec::new(), Vec::new()];
    let mut shared = [0_u64; 2];
    let begin = Instant::now();
    let mut learner = Learner::new(init, loss::Loss::Huber);
    shared[1] += begin.elapsed().as_nanos() as u64;
    for step in 0..672 {
        let t = step + 1;
        let now = Instant::now();
        let batch = task.batch(replay, step, times.map(|start| t >= start));
        shared[0] += now.elapsed().as_nanos() as u64;
        let now = Instant::now();
        let stats = learner.advance(&batch, |q| {
            for s in &mut streams {
                s.observe(step, &q);
            }
        });
        shared[1] += now.elapsed().as_nanos() as u64;
        assert!(stats.objective.is_finite());
        for (s, previous) in streams.iter_mut().zip(&mut prefix) {
            s.after(t, &learner.online, &batch);
            if s.proxy.is_some() && t + s.spacing == s.end {
                let now = Instant::now();
                for id in s.ids {
                    previous.extend(reading(weights(&s.means[usize::from(id)]), TRAIN));
                }
                s.clocks[7] += now.elapsed().as_nanos() as u64;
            }
            if t == s.end {
                s.clocks[0] = shared[1];
                s.write(previous, &mut out, &mut clocks);
            }
        }
    }
    clocks.push(shared[0]);
    std::io::stdout().lock().write_all(&out)?;
    let mut report = std::io::stderr().lock();
    for v in clocks {
        writeln!(report, "{v}")?;
    }
    Ok(())
}
