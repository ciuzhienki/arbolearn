//! Paired designs share indexed observations. All comparisons use primary test dynamics.

#[cfg(test)]
mod checks;
mod dynamics;
mod planner;
#[allow(dead_code)]
#[path = "../task.rs"]
mod task;

use dynamics::{Law, Observations, Policy, TEST, Table, Tape, act, evaluate, target};
use planner::{Schedule, allocate, policy};
use std::io::{self, BufRead, Write};
use std::time::Instant;

const METHODS: usize = 15;
const COLUMNS: usize = 7;
type Profile = [u128; 5];

fn choices(indices: [usize; COLUMNS]) -> [(usize, usize); METHODS] {
    let [b, smooth, a, r, t, tuned, peak] = indices;
    assert!(b < 8 && (8..24).contains(&a) && (8..24).contains(&t));
    let group = (a - 8) / 4;
    [
        (b, smooth),
        (a, smooth),
        (a, smooth),
        (a, smooth),
        (a, r),
        (t, tuned),
        (24, peak),
        (0, smooth),
        (1, smooth),
        (2, smooth),
        (3, smooth),
        (4 + group, smooth),
        (8 + 4 * group, smooth),
        (b, 0),
        (b, 1),
    ]
}

struct Judge {
    exact: [Table; TEST],
    best: [f64; TEST],
}

impl Judge {
    fn new(law: Law) -> Self {
        let exact = std::array::from_fn(|i| law.rows(target(i)).map(|o| o.expected()));
        let best = exact.map(|table| evaluate(&table, act(&table)));
        Self { exact, best }
    }

    fn score(&self, actions: &Policy) -> [f64; TEST] {
        std::array::from_fn(|i| {
            let value = evaluate(&self.exact[i], actions[i]);
            assert!(value.is_finite() && value <= self.best[i] + 1e-10);
            value
        })
    }
}

fn mean(values: &[f64; TEST]) -> f64 {
    values.iter().sum::<f64>() / TEST as f64
}

fn largest(a: &[f64; TEST], b: &[f64; TEST]) -> (usize, f64) {
    let mut worst = (0, f64::NEG_INFINITY);
    for j in 0..TEST {
        if a[j] - b[j] > worst.1 {
            worst = (j, a[j] - b[j]);
        }
    }
    worst
}

fn emit(out: &mut Vec<u8>, a: &[f64; TEST], b: &[f64; TEST]) {
    let (i, gap) = largest(a, b);
    out.push(i as u8);
    out.extend(gap.to_le_bytes());
}

struct Runner<'a> {
    judge: &'a Judge,
    primary: &'a Tape,
    donor: Option<&'a Tape>,
    matched: Option<&'a Tape>,
    center: f64,
    seed: u64,
    budget: usize,
    output: &'a mut Vec<u8>,
    times: &'a mut [Profile],
}

impl Runner<'_> {
    fn sample(&mut self, index: usize, design: usize) -> (Schedule, Observations) {
        let now = Instant::now();
        let source = match index {
            2 => self.donor.unwrap(),
            3 => self.matched.unwrap(),
            _ => self.primary,
        };
        let known = (design == 24).then_some(self.center);
        let schedule = allocate(source, self.seed, self.budget, design, known);
        let data = self.primary.observe(&schedule.counts);
        self.times[index][0] += 1;
        self.times[index][1] += now.elapsed().as_nanos();
        (schedule, data)
    }

    fn assess(
        &mut self,
        index: usize,
        design: usize,
        smooth: usize,
        schedule: Schedule,
        data: &Observations,
    ) -> [f64; TEST] {
        let now = Instant::now();
        let actions = policy(smooth, &schedule.counts, data);
        self.times[index][2] += 1;
        self.times[index][3] += now.elapsed().as_nanos();
        let now = Instant::now();
        let scores = self.judge.score(&actions);
        let value = mean(&scores);
        self.times[index][4] += now.elapsed().as_nanos();
        self.output.extend([design as u8, smooth as u8]);
        self.output.extend(schedule.counts.map(|n| n as u8));
        self.output.extend(schedule.picks);
        for row in actions {
            self.output.extend(row.map(|x| x as u8));
        }
        self.output.extend(value.to_le_bytes());
        emit(self.output, &self.judge.best, &scores);
        scores
    }

    fn develop(&mut self) {
        for design in 0..25 {
            let (schedule, data) = self.sample(0, design);
            for smooth in 0..6 {
                self.assess(0, design, smooth, schedule, &data);
            }
        }
    }

    fn locked(&mut self, controls: [usize; COLUMNS]) {
        let mut values = [[0.; TEST]; 4];
        for (i, (design, smooth)) in choices(controls).into_iter().enumerate() {
            let (schedule, data) = self.sample(i, design);
            let scores = self.assess(i, design, smooth, schedule, &data);
            if i < 4 {
                values[i] = scores;
            }
        }
        for (first, second) in [(1, 0), (1, 2), (1, 3), (3, 2)] {
            emit(self.output, &values[first], &values[second]);
            emit(self.output, &values[second], &values[first]);
        }
    }
}

fn main() -> io::Result<()> {
    let args = std::env::args()
        .skip(1)
        .map(|s| s.parse::<usize>().unwrap())
        .collect::<Vec<_>>();
    let develop = args.is_empty();
    assert!(develop || args.len() == 2 * COLUMNS);
    let mut clocks = [[[0; 5]; METHODS]; 2];
    let mut tape_ns = [0; 3];
    let mut writer = io::BufWriter::new(io::stdout().lock());
    let mut output = Vec::new();
    let mut n: usize = 0;
    for line in io::stdin().lock().lines() {
        let seeds: [u64; 5] = line?
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let [law, replay, other, donor, order] = seeds;
        let ramp = n.is_multiple_of(2);
        let world = Law::new(ramp, law);
        let judge = Judge::new(world);
        let now = Instant::now();
        let tape = Tape::new(world, replay, 160);
        tape_ns[0] += now.elapsed().as_nanos();
        let extra = if develop {
            None
        } else {
            let now = Instant::now();
            let extra = Tape::new(Law::new(ramp, other), donor, 160);
            tape_ns[1] += now.elapsed().as_nanos();
            Some(extra)
        };
        let matched = if develop {
            None
        } else {
            let now = Instant::now();
            let alt = Tape::new(world, donor, 160);
            tape_ns[2] += now.elapsed().as_nanos();
            Some(alt)
        };
        output.clear();
        output.extend(b"SIT1");
        for seed in seeds {
            output.extend(seed.to_le_bytes());
        }
        output.extend(mean(&judge.best).to_le_bytes());
        for (k, budget) in [140, 280].into_iter().enumerate() {
            let mut runner = Runner {
                judge: &judge,
                primary: &tape,
                donor: extra.as_ref(),
                matched: matched.as_ref(),
                center: world.center,
                seed: order,
                budget,
                output: &mut output,
                times: &mut clocks[k],
            };
            if develop {
                runner.develop();
            } else {
                runner.locked(args[COLUMNS * k..COLUMNS * (k + 1)].try_into().unwrap());
            }
        }
        writer.write_all(&output)?;
        n += 1;
    }
    assert!(n > 0 && n.is_multiple_of(2));
    writer.flush()?;
    eprintln!("{} {} {} {}", n, tape_ns[0], tape_ns[1], tape_ns[2]);
    for budget in clocks {
        for [alloc, choose, n, plan, score] in
            budget.into_iter().take(if develop { 1 } else { METHODS })
        {
            eprintln!("{alloc} {choose} {n} {plan} {score}");
        }
    }
    Ok(())
}
