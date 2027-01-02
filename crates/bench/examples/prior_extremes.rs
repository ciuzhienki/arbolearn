//! Compare regular and extreme prior updates with one row per workload. See `docs/performance/regression/priors.md` for the comparison procedure.

use arbolearn::{
    alloc::{Sigma, Touched, Waterfill, track_improved},
    game::{Game, ZeroSum},
    root::{PriorUpdate, improved_policy},
    sampled::{Move, Outcome},
    search::{Config, Evaluation, Noise, RootPolicy, Search, Spec, Status, StopReason, Transform},
};
use std::{hint::black_box, sync::Arc, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

fn digest(values: impl Iterator<Item = f64>, extra: f64) -> u64 {
    assert!(extra.is_finite());
    let mut bits = extra.to_bits();
    let mut sum = 0.;
    for p in values {
        assert!(p >= 0. && p.is_finite());
        bits = bits.rotate_left(9).wrapping_mul(0x9e3779b97f4a7c15) ^ p.to_bits();
        sum += p;
    }
    assert!((sum - 1.).abs() < 1e-10);
    bits
}

fn bench(
    name: &str,
    width: usize,
    shape: &str,
    mut action: impl FnMut(bool) -> Result<u64>,
) -> Result<()> {
    let check = action(true)?;
    let mut repeat = 1usize;
    let mut sample = |count| -> Result<f64> {
        let now = Instant::now();
        for _ in 0..count {
            black_box(action(false)?);
        }
        Ok(now.elapsed().as_secs_f64() * 1e9 / count as f64)
    };
    while sample(repeat)? * (repeat as f64) < 500_000. && repeat < (1 << 19) {
        repeat *= 2;
    }
    let mut runs = [0.; 21];
    for v in &mut runs {
        *v = sample(repeat)?;
    }
    runs.sort_unstable_by(f64::total_cmp);
    assert_eq!(action(true)?, check);
    println!(
        "{name},{width},{shape},{repeat},{:.3},{:.3},{:.0},{check:016x}",
        runs[10],
        runs[19],
        1e9 / runs[10]
    );
    Ok(())
}

#[derive(Clone)]
struct Single(Arc<[f64]>, Option<usize>);
impl Game for Single {
    type Action = usize;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<usize>) {
        if self.1.is_none() {
            out.extend(0..self.0.len());
        }
    }
    fn play(&mut self, a: usize) {
        self.1 = Some(a);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.1.and_then(|i| self.0.get(i).copied()).map(ZeroSum)
    }
}

// Construct and evaluate only the root. Every child is a cheap terminal.
fn prepare(
    q: &[f64],
    p: &[f64],
    cfg: Config,
    spec: Spec<usize>,
    value: f64,
) -> Result<Search<Single>> {
    let mut s = Search::new(Single(q.into(), None), cfg);
    s.begin(spec)?;
    let mut jobs = Vec::new();
    s.step(1, &mut jobs);
    let [job] = jobs.as_slice() else {
        return Err("expected a single root evaluation".into());
    };
    s.resolve(
        job.token,
        Evaluation {
            actions: &(0..q.len()).collect::<Vec<_>>(),
            priors: &p.iter().map(|x| *x as f32).collect::<Vec<_>>(),
            value: ZeroSum(value),
        },
    )?;
    Ok(s)
}

fn discrete(shape: &str, q: &[f64], p: &[f64], beta: f64) -> Result<()> {
    let n = q.len();
    let covered = n.isqrt().max(2) as u32;
    let spec = Spec {
        root: RootPolicy::Halving {
            candidates: covered,
        },
        noise: Noise::Zero,
        ..Spec::halving(covered)
    };
    let cfg = Config {
        transform: Transform::Gumbel,
        sigma: Sigma {
            c_visit: 0.,
            c_scale: beta,
        },
        ..Default::default()
    };
    for (name, value) in [("read_high", 100.), ("read_low", -100.)] {
        if value < 0. && n == 2 {
            continue;
        }
        let mut s = prepare(q, p, cfg, spec.clone(), value)?;
        let mut jobs = Vec::new();
        while !matches!(s.step(8, &mut jobs).status, Status::Finished(_)) {
            assert!(jobs.is_empty());
        }
        assert_eq!(s.outcome().visits().0, u64::from(covered));
        bench(name, n, shape, |check| {
            let row = black_box(&s).outcome().improved_policy();
            black_box(&row);
            Ok(if check {
                digest(row.iter().map(|x| x.1), 0.)
            } else {
                0
            })
        })?;
    }
    if n == 2 {
        // End-to-end, including reset and 32 single visits on the cached binary root.
        let spec = Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(32)
        };
        let mut s = prepare(q, p, Config::default(), spec.clone(), 0.)?;
        let mut jobs = Vec::new();
        bench("pair_search", n, shape, |check| {
            s.begin(spec.clone())?;
            loop {
                match s.step(1, &mut jobs).status {
                    Status::Finished(StopReason::Budget) => break,
                    Status::Running => {}
                    other => return Err(format!("unexpected search status {other:?}").into()),
                }
            }
            Ok(if check {
                assert!(jobs.is_empty());
                assert_eq!(s.outcome().visits(), (32, 32));
                s.outcome()
                    .visit_counts()
                    .fold(0, |a, (id, n, _)| a * 131 + id as u64 * 37 + n)
            } else {
                0
            })
        })?;
    }
    Ok(())
}

fn run(n: usize, shape: &str, beta: f64) -> Result<()> {
    // Irregular support, deterministic score order, no input generation inside the timed loop.
    let q: Vec<_> = (0..n)
        .map(|i| {
            if shape == "tail" && i != 0 {
                -1.
            } else {
                -((i * 73 % 251) as f64) / 251.
            }
        })
        .collect();
    let mut p: Vec<_> = (0..n)
        .map(|i| match shape {
            "sharp" if i + 1 == n => 1e-4,
            "tail" if i == 0 => 1e-35,
            _ => 1. + (i * 29 % 19) as f64 / 19.,
        })
        .collect();
    let critic: Vec<_> = (0..n)
        .map(|i| match shape {
            "tail" if i == 1 => 1e300,
            "tail" => 0.,
            _ => (i * 53 % 29) as f64 - 14.,
        })
        .collect();
    let total: f64 = p.iter().sum();
    p.iter_mut().for_each(|v| *v /= total);
    let mut weights = vec![0.; n];
    let update = PriorUpdate::new(beta);
    improved_policy(&p, &q, beta, &mut weights);
    let expected = digest(weights.iter().copied(), 0.);
    bench("dense", n, shape, |check| {
        improved_policy(black_box(&p), black_box(&q), beta, &mut weights);
        black_box(&weights);
        Ok(if check {
            digest(weights.iter().copied(), 0.)
        } else {
            0
        })
    })?;
    bench("critic", n, shape, |check| {
        let v = update.write_targets_with(black_box(&q), &critic, &p, &mut weights)?;
        black_box((&weights, v));
        Ok(if check {
            assert_eq!(digest(weights.iter().copied(), 0.), expected);
            digest(weights.iter().copied(), v)
        } else {
            0
        })
    })?;
    let outcome = Outcome {
        policy: q
            .iter()
            .zip(&p)
            .enumerate()
            .map(|(i, (&mean, &probability))| Move {
                action: i,
                visits: 1,
                mean,
                probability,
            })
            .collect(),
        information_sets: 1,
        edges: n,
    };
    bench("sampled", n, shape, |check| {
        let (v, cost) = black_box(&outcome).write_targets_with_cost(update, &mut weights)?;
        black_box((&weights, v, cost));
        Ok(if check {
            assert_eq!(digest(weights.iter().copied(), 0.), expected);
            digest(weights.iter().copied(), v)
        } else {
            0
        })
    })?;
    let arms: Vec<Touched> = q
        .iter()
        .zip(&p)
        .enumerate()
        .map(|(edge, (&q, &prior))| Touched {
            edge,
            prior,
            q,
            count: 1 + (edge % 7) as u32,
        })
        .collect();
    let mut scratch = Waterfill::new();
    let mut out = Vec::new();
    bench("packet", n, shape, |check| {
        track_improved(
            &mut scratch,
            black_box(&arms),
            &[],
            0.,
            0.,
            beta,
            8,
            &mut out,
        );
        black_box(&out);
        Ok(if check {
            assert_eq!(out.iter().map(|x| x.1).sum::<u32>(), 8);
            out.iter().fold(0u64, |a, &(i, k)| {
                a.wrapping_mul(65537) ^ ((i as u64) << 32) ^ u64::from(k)
            })
        } else {
            0
        })
    })?;
    discrete(shape, &q, &p, beta)
}

fn main() -> Result<()> {
    let mut p = Vec::new();
    for (name, priors, gap) in [
        ("exp", [1e-35, 1e35], 750.),
        ("product", [0.5; 2], 745.),
        ("scaled", [1e-35; 2], 675.),
    ] {
        improved_policy(&priors, &[0., -gap], 1., &mut p);
        let [_, tail] = p.as_slice() else {
            return Err("expected a pair of probabilities".into());
        };
        eprintln!("probe={name} tail={tail:.17e}");
    }
    println!("case,width,shape,iterations,median_ns,p95_ns,ops_s,fingerprint");
    for width in [2, 31, 1021] {
        for (shape, beta) in [("normal", 1.), ("sharp", 96.), ("tail", 750.)] {
            run(width, shape, beta)?;
        }
    }
    Ok(())
}
