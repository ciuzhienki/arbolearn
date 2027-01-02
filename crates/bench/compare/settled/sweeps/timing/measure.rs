//! Paired timings for action-only recommendation with fixed fresh quotas.
use arbolearn::{
    rl::{
        Decision, Discrete, Step, evaluate,
        evolution::{CemConfig, CrossEntropy},
        planning::{Generator, Proposal, SampledPlanner},
    },
    rng::Rng,
    sampled::{RootSchedule, Scenarios},
};
use arbolearn_envs::{CartPole, Pendulum};
use std::{convert::Infallible, fmt::Debug};

type Trial = (f64, usize);
type Limits = (f64, f64);

// The reference callbacks in examples/cart_pole.rs and examples/continuous.rs.
fn cart(w: &[f64; 4], rng: &mut Rng) -> Trial {
    let mut policy = |obs: &Discrete<[f32; 4], usize>, _: &mut Rng| {
        let signal = obs
            .state
            .iter()
            .zip(w)
            .map(|(&x, w)| f64::from(x) * w)
            .sum::<f64>();
        Ok::<_, Infallible>(Decision::new(usize::from(signal > 0.)))
    };
    let r = evaluate(
        CartPole::default(),
        &mut policy,
        rng.next_u64(),
        1,
        CartPole::LIMIT,
    )
    .unwrap();
    (r.mean_reward(), r.mean_length() as usize)
}

fn pendulum(w: &[f64; 5], rng: &mut Rng) -> Trial {
    let mut policy = |&[c, s, v]: &[f32; 3], _: &mut Rng| {
        let features = [s, v, s * c, v * c, v * c * c];
        let signal = w
            .iter()
            .zip(features)
            .map(|(w, x)| w * f64::from(x))
            .sum::<f64>();
        Ok::<_, Infallible>(Decision::new([2. * (4. * signal).tanh() as f32]))
    };
    let r = evaluate(
        Pendulum::default(),
        &mut policy,
        rng.next_u64(),
        1,
        Pendulum::LIMIT,
    )
    .unwrap();
    (r.mean_reward(), r.mean_length() as usize)
}

fn binary(&risk: &bool, rng: &mut Rng) -> Trial {
    (
        if risk {
            10. * f64::from(rng.open01() < 0.5)
        } else {
            6.
        },
        1,
    )
}

use std::{cell::Cell, hint::black_box, time::Instant};

const N: usize = 32;
const PAIRS: usize = 24;
const BLOCKS: [u64; 2] = [28_493_000, 28_494_000];
type Limit<A> = fn(&usize, &A) -> Limits;
type Payoff<A> = fn(&A, &mut Rng) -> Trial;
type Root<'a> = (u64, &'a usize);

struct Times {
    block: u64,
    queries: Vec<u64>,
}

fn block<T, M, A>(
    actor: &mut SampledPlanner<T, M>,
    limits: Limit<A>,
    roots: &[Root<'_>],
    batch: usize,
    passes: usize,
    bounded: bool,
) -> Times
where
    M: Proposal<usize, Action = A>,
    M::Error: Debug,
    T: FnMut(&usize, &A, &mut Rng) -> Result<Step<usize>, Infallible>,
{
    let mut queries = Vec::with_capacity(passes * roots.len() / batch);
    let start = Instant::now();
    for _ in 0..passes {
        for group in roots.chunks(batch) {
            let t = Instant::now();
            let actions = if bounded {
                actor.recommend_bounded(black_box(group), limits)
            } else {
                actor.recommend(black_box(group))
            }
            .unwrap();
            drop(black_box(actions));
            queries.push(t.elapsed().as_nanos() as u64);
        }
    }
    let ns = start.elapsed().as_nanos() as u64;
    Times { block: ns, queries }
}

fn verify<A, M>(
    task: &str,
    batch: usize,
    width: u32,
    schedule: RootSchedule,
    model: M,
    payoff: Payoff<A>,
    limits: Limit<A>,
) -> M
where
    A: PartialEq + Debug,
    M: Proposal<usize, Action = A>,
    M::Error: Debug,
{
    let used = vec![Cell::new((0usize, 0usize)); N];
    let step = |&id: &usize, action: &A, stream: &mut Rng| {
        let (value, n) = payoff(action, stream);
        let (visits, steps) = used[id].get();
        used[id].set((visits + 1, steps + n));
        Ok::<_, Infallible>(Step::terminal(id, value))
    };
    let mut actor = SampledPlanner::repeated_sweep(step, model, width, schedule).unwrap();
    let ids = std::array::from_fn::<_, N, _>(|i| i);
    for first in BLOCKS {
        let roots = (first..).zip(&ids).collect::<Vec<_>>();
        let mut full = Vec::with_capacity(N);
        let mut part = Vec::with_capacity(N);
        for group in roots.chunks(batch) {
            full.extend(actor.recommend(group).unwrap());
        }
        let costs = used
            .iter()
            .map(|cell| cell.replace((0, 0)))
            .collect::<Vec<_>>();
        for group in roots.chunks(batch) {
            part.extend(actor.recommend_bounded(group, limits).unwrap());
        }
        assert_eq!(full.len(), N);
        assert_eq!(full, part);
        for ((seed, &id), (visits, steps)) in roots.into_iter().zip(costs) {
            let (p, s) = used[id].replace((0, 0));
            assert_eq!(visits, (width * schedule.initial_rounds) as usize);
            assert!(p >= width as usize && p <= visits && s <= steps);
            if task == "tie" {
                assert_eq!((visits, steps), (p, s));
            }
            println!("audit,{task},{batch},{seed},{visits},{steps},{p},{s}");
        }
    }
    actor.model
}

fn measure<A, M>(task: &str, batch: usize, model: M, payoff: Payoff<A>, limits: Limit<A>)
where
    A: PartialEq + Debug,
    M: Proposal<usize, Action = A>,
    M::Error: Debug,
{
    let (width, rounds) = if task == "pendulum48" {
        (48, 4)
    } else {
        (8, 16)
    };
    let schedule = RootSchedule {
        initial_rounds: rounds,
        scenarios: Scenarios::Sequential,
    };
    let model = verify(task, batch, width, schedule, model, payoff, limits);
    // The timing callback has no counters, logging, or feedback from the oracle.
    let step = |&id: &usize, action: &A, stream: &mut Rng| {
        let (value, _) = payoff(action, stream);
        Ok::<_, Infallible>(Step::terminal(id, value))
    };
    let mut actor = SampledPlanner::repeated_sweep(step, model, width, schedule).unwrap();
    let ids = std::array::from_fn::<_, N, _>(|i| i);
    let root_list = |first: u64| (first..).zip(&ids).collect::<Vec<_>>();
    let pilot = root_list(28_491_000);
    let a = block(&mut actor, limits, &pilot, batch, 1, false).block;
    let b = block(&mut actor, limits, &pilot, batch, 1, true).block;
    let passes = 8_000_000_u64.div_ceil(a.min(b).max(1)).clamp(1, 256) as usize;
    let roots = BLOCKS.map(root_list);
    let mut plain = Vec::with_capacity(PAIRS * passes * N / batch);
    let mut guarded = Vec::with_capacity(plain.capacity());
    let mut log = Vec::with_capacity(PAIRS);
    for index in 0..PAIRS {
        let panel = index % 2;
        let reverse = matches!(index % 4, 1 | 2);
        let mut arm = |mode| block(&mut actor, limits, &roots[panel], batch, passes, mode);
        let (full, bounded) = if reverse {
            let second = arm(true);
            (arm(false), second)
        } else {
            (arm(false), arm(true))
        };
        plain.extend(full.queries);
        guarded.extend(bounded.queries);
        log.push((index, usize::from(reverse), full.block, bounded.block));
    }
    for (i, rev, full, bounded) in log {
        println!("pair,{task},{batch},{i},{rev},{passes},{full},{bounded}");
    }
    plain.sort_unstable();
    guarded.sort_unstable();
    let count = plain.len();
    assert_eq!(count, guarded.len());
    let p50 = (count * 50).div_ceil(100) - 1;
    let p95 = (count * 95).div_ceil(100) - 1;
    println!(
        "latency,{task},{batch},{count},{},{},{},{}",
        plain[p50], plain[p95], guarded[p50], guarded[p95]
    );
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let task = args[1].as_str();
    let batch = args[2].parse::<usize>().unwrap();
    assert!(matches!(batch, 1 | 32));
    let cfg = CemConfig {
        population: 48,
        elite: 6,
        floor: 0.04,
    };
    match task {
        "cart" => measure(
            task,
            batch,
            CrossEntropy::new([0.; 4], 1., cfg, 0)
                .unwrap()
                .proposal::<4, _>(|_: &usize| 0.)
                .unwrap(),
            cart,
            |_, _| (1., 500.),
        ),
        "pendulum8" | "pendulum48" => measure(
            task,
            batch,
            CrossEntropy::new([0.; 5], 1., cfg, 0)
                .unwrap()
                .proposal::<5, _>(|_: &usize| 0.)
                .unwrap(),
            pendulum,
            |_, _| (-3400., 0.),
        ),
        "binary-safe" | "tie" => {
            let coin = Generator::new(|_: &usize, rng| rng.open01() < 0.5, |_| 0.);
            if task == "tie" {
                measure(task, batch, coin, |_, _| (0.5, 1), |_, _| (0., 1.));
            } else {
                measure(task, batch, coin, binary, |_, &risk| {
                    if risk { (0., 10.) } else { (6., 6.) }
                });
            }
        }
        _ => panic!("unknown task"),
    }
}
