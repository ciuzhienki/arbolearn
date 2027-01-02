//! Keep direct probes separate from simulated first commands and setup draws.

use super::task::{HORIZON, PENALTY, Step, Task};

#[derive(Clone, Default)]
pub struct Counts {
    pub n: usize,
    pub hits: usize,
    pub calls: usize,
    bins: Vec<(Step, usize)>,
}

impl Counts {
    pub fn add(&mut self, step: Step) {
        self.n += 1;
        self.hits += usize::from(step.fell);
        self.calls += step.duration;
        if let Some((_, n)) = self.bins.iter_mut().find(|x| x.0 == step) {
            *n += 1;
        } else {
            self.bins.push((step, 1));
        }
    }

    pub fn disagreements(&self) -> usize {
        self.n - self.bins.iter().map(|(_, n)| *n).max().unwrap_or(0)
    }

    pub fn exit(&self, s: usize) -> bool {
        self.bins
            .iter()
            .any(|&(step, _)| step.dest != s && !step.fell)
    }

    pub fn risk(&self) -> f64 {
        posterior(self.n, self.hits).0
    }
}

// Point mass at zero plus a uniform failure rate, with equal prior odds.
pub fn posterior(n: usize, hits: usize) -> (f64, f64) {
    let d = n as f64 + 2.;
    let mean = if hits == 0 {
        1. / (d * d)
    } else {
        (hits + 1) as f64 / d
    };
    let second = mean * (hits + 2) as f64 / (d + 1.);
    (mean, (second - mean * mean).sqrt())
}

pub fn empty(task: Task, s: usize) -> Vec<Counts> {
    vec![Counts::default(); task.count(s)]
}

// Aggregate once per distinct observation. Posterior smoothing changes the immediate penalty only. Use empirical durations for failures, or all durations when every observation was clean.
struct Outcome {
    dest: usize,
    duration: usize,
    probability: f64,
    penalty: f64,
}

fn estimates(streams: [&Counts; 2]) -> Vec<Outcome> {
    let n = streams.iter().map(|x| x.n).sum::<usize>();
    let hits = streams.iter().map(|x| x.hits).sum::<usize>();
    let risk = posterior(n, hits).0;
    let mut outcomes = vec![];
    for stream in streams {
        for &(step, count) in &stream.bins {
            let probability = count as f64 / n as f64;
            let failure_weight = if hits == 0 {
                probability
            } else if step.fell {
                count as f64 / hits as f64
            } else {
                0.
            };
            outcomes.push(Outcome {
                dest: step.dest,
                duration: step.duration,
                probability,
                penalty: PENALTY * risk * failure_weight,
            });
        }
    }
    outcomes
}

// Evaluate both terminal preferences on exactly the same evidence and at identical remaining primitive horizons.
pub fn pooled(setup: &[Vec<Counts>], online: &[Vec<Counts>]) -> [Vec<usize>; 2] {
    let model: Vec<Vec<_>> = setup
        .iter()
        .zip(online)
        .map(|(left, right)| {
            left.iter()
                .zip(right)
                .map(|(a, b)| estimates([a, b]))
                .collect()
        })
        .collect();
    let goal = setup.len();
    let mut values = vec![vec![[0.; 2]; goal + 1]; HORIZON + 1];
    for row in &mut values {
        row[goal][1] = HORIZON as f64;
    }
    let mut best = [vec![0; goal], vec![0; goal]];
    for t in 1..=HORIZON {
        for (s, menu) in model.iter().enumerate() {
            let mut maximum = [f64::NEG_INFINITY; 2];
            for (a, bins) in menu.iter().enumerate() {
                if bins.is_empty() {
                    continue;
                }
                let mut q = [0.; 2];
                for bin in bins {
                    if bin.duration > t {
                        for x in &mut q {
                            *x -= bin.probability * t as f64;
                        }
                    } else {
                        for (k, x) in q.iter_mut().enumerate() {
                            *x += bin.probability
                                * (values[t - bin.duration][bin.dest][k] - bin.duration as f64)
                                - bin.penalty;
                        }
                    }
                }
                for (k, score) in q.into_iter().enumerate() {
                    if score > maximum[k] {
                        maximum[k] = score;
                        best[k][s] = a;
                    }
                }
            }
            values[t][s] = maximum;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clean_observations_do_not_rule_out_a_future_fall() {
        let (mean, sd) = posterior(0, 0);
        assert_eq!(mean, 0.25);
        assert!((sd * sd + mean * mean - 1. / 6.).abs() < 1e-12);
        assert_eq!(posterior(14, 0).0, 1. / 256.);
        assert_eq!(posterior(14, 1).0, 0.125);
    }

    #[test]
    fn a_hazard_at_release_cannot_charge_an_earlier_deadline() {
        let mut data = Counts::default();
        for duration in [2, 2, 5] {
            data.add(Step {
                dest: 0,
                fell: duration == 5,
                duration,
            });
        }
        let bins = estimates([&data, &Counts::default()]);
        assert_eq!(bins[0].penalty, 0.);
        assert_eq!(bins[1].penalty, PENALTY * 0.4);
    }
}
