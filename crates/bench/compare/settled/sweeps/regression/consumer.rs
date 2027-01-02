// Temporary public API regression check. One line requests one workload.
use arbolearn::{
    rl::{
        End, Step,
        planning::{
            Generator, SampledPlanner,
            proposals::{Prediction, Proposal},
        },
    },
    rng::Rng,
    sampled::{RootSchedule, Scenarios, Widening},
};
use std::{
    convert::Infallible,
    fmt::Debug,
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

struct Head {
    weights: Vec<[f64; 8]>,
}
impl Proposal<[f64; 4]> for Head {
    type Action = [f64; 2];
    type Candidate = [f64; 2];
    type Error = Infallible;
    type Parameters = [f64; 2];
    fn predict(
        &mut self,
        inputs: &[&[f64; 4]],
        output: &mut Vec<Prediction<[f64; 2]>>,
    ) -> Result<(), Infallible> {
        for &s in inputs {
            let mut out = [0.; 3];
            for w in &self.weights {
                let h = (w[0] * s[0] + w[1] * s[1] + w[2] * s[2] + w[3] * s[3] + w[4]).tanh();
                for i in 0..3 {
                    out[i] += w[5 + i] * h;
                }
            }
            output.push(Prediction {
                policy: [out[0], out[1]],
                value: out[2],
            });
        }
        Ok(())
    }
    fn draw(
        &self,
        _: &[f64; 4],
        policy: &[f64; 2],
        _: usize,
        rng: &mut Rng,
    ) -> Result<[f64; 2], Infallible> {
        Ok(policy.map(|x| (x + rng.open01() - 0.5).tanh()))
    }
    fn action(&self, candidate: [f64; 2]) -> [f64; 2] {
        candidate
    }
}

struct Job<'a> {
    task: &'a str,
    op: &'a str,
    width: u32,
    rounds: u32,
    roots: usize,
    limit: usize,
    stream: Scenarios,
    cached: bool,
    seed: u64,
    repeat: usize,
}

fn time<R>(repeat: usize, mut f: impl FnMut() -> R) {
    for _ in 0..3 {
        drop(black_box(f()));
    }
    let mut block = [0_u128; 31];
    for elapsed in &mut block {
        let t = Instant::now();
        for _ in 0..repeat {
            drop(black_box(f()));
        }
        *elapsed = t.elapsed().as_nanos();
    }
    block.sort_unstable();
    println!("[{},{}]", block[15], block[29]);
}

impl Job<'_> {
    fn run<T, M, S, A>(&self, step: T, model: M, states: Vec<S>)
    where
        T: FnMut(&S, &A, &mut Rng) -> Result<Step<S>, Infallible>,
        M: Proposal<S, Parameters: Debug, Action = A, Candidate = A, Error = Infallible>,
        A: Copy + Debug + PartialEq,
    {
        let schedule = RootSchedule {
            initial_rounds: if self.op == "halving" { 1 } else { self.rounds },
            scenarios: self.stream,
        };
        let mut p = SampledPlanner::repeated_sweep(step, model, self.width, schedule).unwrap();
        p.gamma = 0.965;
        p.lambda = 0.725;
        if self.limit > 0 {
            p = p.with_batch_limit(self.limit);
        }
        let floor = self.width.div_ceil(4).min(3);
        if self.op == "halving" {
            p.config.simulations = self.width * 4 + self.width / 3;
        }
        if self.cached {
            p.config.outcomes = Widening::ONE;
        }
        let roots: Vec<_> = states
            .iter()
            .enumerate()
            .map(|(i, s)| (self.seed + 31 * i as u64, s))
            .collect();
        let budget = p.config.simulations;
        if self.repeat == 0 {
            match self.op {
                "search" => {
                    let rows = p.search(&roots).unwrap();
                    assert_eq!(rows.len(), self.roots);
                    for r in &rows {
                        assert_eq!(r.policy.len(), self.width as usize);
                        assert_eq!(r.policy.iter().map(|m| m.visits).sum::<u32>(), budget);
                    }
                    println!("{rows:?}");
                }
                "recommend" => {
                    let decisions = p.recommend(&roots).unwrap();
                    let rows = p.search(&roots).unwrap();
                    assert_eq!(
                        decisions,
                        rows.iter().map(|r| r.best().unwrap()).collect::<Vec<_>>()
                    );
                    println!("{decisions:?}");
                }
                "halving" => {
                    let rows = p.search_halving(&roots, floor).unwrap();
                    assert_eq!(rows.len(), self.roots);
                    for f in &rows {
                        let r = f.root();
                        assert_eq!(r.policy.len(), self.width as usize);
                        assert_eq!(r.policy.iter().map(|m| m.visits).sum::<u32>(), budget);
                        assert_eq!(f.slots().len(), f.retained().policy.len());
                        assert!(f.slots().len() >= floor as usize);
                    }
                    println!("{rows:?}");
                }
                _ => unreachable!(),
            }
            return;
        }
        match self.op {
            "search" => time(self.repeat, || p.search(black_box(&roots)).unwrap()),
            "recommend" => time(self.repeat, || p.recommend(black_box(&roots)).unwrap()),
            "halving" => time(self.repeat, || {
                p.search_halving(black_box(&roots), black_box(floor))
                    .unwrap()
            }),
            _ => unreachable!(),
        }
    }
    fn dispatch(&self) {
        let mut g = Rng::new(self.seed);
        match self.task {
            "terminal" => {
                let model = Generator::new(|_: &(), r: &mut Rng| r.open01(), |_: &()| 0.);
                self.run(
                    |_: &(), a: &f64, _: &mut Rng| Ok(Step::terminal((), *a)),
                    model,
                    vec![(); self.roots],
                );
            }
            "scalar" => {
                let model = Generator::new(
                    |s: &f64, r: &mut Rng| s * 0.5 + r.open01(),
                    |s: &f64| 0.75 * s,
                );
                let step = |s: &f64, a: &f64, r: &mut Rng| {
                    Ok(Step::new(s * 0.3 + a + r.open01(), s - a * 0.2))
                };
                self.run(step, model, (0..self.roots).map(|_| g.open01()).collect());
            }
            "head16" => {
                let model = Head {
                    weights: (0..16)
                        .map(|_| std::array::from_fn(|_| g.open01() - 0.5))
                        .collect(),
                };
                let step = |s: &[f64; 4], a: &[f64; 2], r: &mut Rng| {
                    let v0 = s[2] * 0.93 + 0.1 * a[0] + 0.03 * (r.open01() - 0.5);
                    let v1 = s[3] * 0.95 + 0.1 * a[1] + 0.03 * (r.open01() - 0.5);
                    let next = [s[0] + v0 * 0.1, s[1] + v1 * 0.1, v0, v1];
                    let mut b = Step::new(
                        next,
                        -(next[0] * next[0] + next[1] * next[1])
                            - 0.02 * (a[0] * a[0] + a[1] * a[1]),
                    );
                    b.end = if r.open01() < 0.2 {
                        End::Terminated
                    } else if r.open01() < 0.15 {
                        End::Truncated
                    } else {
                        End::Continuing
                    };
                    Ok(b)
                };
                self.run(
                    step,
                    model,
                    (0..self.roots)
                        .map(|_| std::array::from_fn(|_| g.open01() - 0.5))
                        .collect(),
                );
            }
            _ => unreachable!(),
        }
    }
}

fn main() {
    for l in io::stdin().lock().lines() {
        let l = l.unwrap();
        let v: Vec<_> = l.split_whitespace().collect();
        assert_eq!(v.len(), 10);
        let task = Job {
            task: v[0],
            op: v[1],
            width: v[2].parse().unwrap(),
            rounds: v[3].parse().unwrap(),
            roots: v[4].parse().unwrap(),
            limit: v[5].parse().unwrap(),
            stream: match v[6] {
                "seq" => Scenarios::Sequential,
                "slot" => Scenarios::BySlot,
                "shared" => Scenarios::Shared,
                _ => unreachable!(),
            },
            cached: v[7] == "cached",
            seed: v[8].parse().unwrap(),
            repeat: v[9].parse().unwrap(),
        };
        task.dispatch();
        io::stdout().flush().unwrap();
    }
}
