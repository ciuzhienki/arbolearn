//! Compare equal paid menus on the fixed historical input stream.
//! usage: experiment MENUS <jobs >records
mod engine;
mod sample;
#[path = "../coupled/learn"]
mod arithmetic {
    pub mod round;
}
use arithmetic::round;

use arbolearn::{
    rng::Rng,
    root::{Posterior, VisitSampler},
};
use engine::Order;
use std::{
    hint::black_box,
    io::{self, BufRead, Write},
    time::Instant,
};

const K: usize = 4;
const BOUNDS: [(u64, u64); 2] = [(6_171_993, 45_605_201), (2_270_549, 123_967_790)];
const METHODS: usize = 5;
const BASE: u64 = 1 << 24;

struct Root {
    counts: Vec<u64>,
    teachers: [Vec<u64>; 2],
}

fn load(path: &str) -> Vec<Root> {
    let bytes = std::fs::read(path).unwrap();
    assert_eq!(bytes.len() % 8, 0);
    let mut values = bytes
        .chunks_exact(8)
        .map(|x| u64::from_le_bytes(x.try_into().unwrap()));
    let mut roots = vec![];
    while let Some(n) = values.next() {
        assert!((1..=362).contains(&n));
        let mut counts = vec![];
        let mut teachers = [vec![], vec![]];
        for _ in 0..n {
            counts.push(values.next().unwrap());
            for t in &mut teachers {
                t.push(values.next().unwrap());
            }
        }
        roots.push(Root { counts, teachers });
    }
    assert_eq!(roots.len(), 336);
    roots
}

fn gradient(method: usize, signal: Order<'_>, request: &Posterior, pair: u64) -> Vec<f64> {
    let m = signal.student;
    let x = signal.teacher;
    match method {
        0 => request.gradient(m, x).unwrap(),
        1 => signal.gradient().unwrap().0,
        2 => request.linear(m, x).unwrap(),
        3 | 4 => {
            let pairs = request.coupled(m, x, &mut Rng::new(pair)).unwrap();
            sample::crossed(&pairs, m, x, method == 4)
        }
        _ => unreachable!(),
    }
}

fn main() {
    let roots = load(&std::env::args().nth(1).unwrap());
    let mut sink = io::BufWriter::new(io::stdout().lock());
    let mut log = |value: u64| sink.write_all(&value.to_le_bytes()).unwrap();
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let fields: Vec<u64> = line
            .unwrap()
            .split_ascii_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let [id, i, beta, plan, pair, thin, ref methods @ ..] = fields[..] else {
            unreachable!()
        };
        assert_eq!(id as usize, index);
        assert_eq!(methods.len(), METHODS);
        let root = &roots[i as usize];
        let b = beta as usize - 1;
        let (lo, hi) = BOUNDS[b];
        let start = Instant::now();
        let mut prior: VisitSampler = root.counts.iter().copied().collect();
        let total = prior.total();
        let request = prior.posterior(K, lo..=hi, &mut Rng::new(plan)).unwrap();
        let slots = black_box(request.slots());
        let planned = Instant::now();
        let c: Vec<_> = slots.iter().map(|&v| root.counts[v]).collect();
        let m = vec![BASE; slots.len()];
        let x: Vec<_> = slots.iter().map(|&v| root.teachers[b][v]).collect();
        let signal = black_box(Order {
            k: K,
            total,
            lo,
            hi,
            counts: &c,
            student: &m,
            teacher: &x,
        });
        let paid = Instant::now();
        let mut results: [Option<_>; METHODS] = std::array::from_fn(|_| None);
        for &method in methods {
            let j = method as usize;
            let begin = Instant::now();
            let g = black_box(gradient(j, signal, &request, pair));
            let computed = Instant::now();
            let mut shared = g.clone();
            let copied = Instant::now();
            let wide = round::thin(&mut shared, 3, false, &mut Rng::new(thin)).unwrap();
            black_box(&shared);
            let end = Instant::now();
            assert!(
                results[j]
                    .replace((g, shared, wide, computed - begin, end - copied))
                    .is_none()
            );
        }
        let elapsed = Instant::now() - start;
        for v in [
            id,
            i,
            beta,
            slots.len() as u64,
            (planned - start).as_nanos() as u64,
            (paid - planned).as_nanos() as u64,
            elapsed.as_nanos() as u64,
        ] {
            log(v);
        }
        for &slot in slots {
            log(slot as u64);
        }
        for result in results {
            let (raw, compressed, wide, time, extra) = result.unwrap();
            log(time.as_nanos() as u64);
            log(extra.as_nanos() as u64);
            log(u64::from(wide));
            for v in raw.iter().chain(&compressed) {
                log(v.to_bits());
            }
        }
    }
    sink.flush().unwrap();
}
