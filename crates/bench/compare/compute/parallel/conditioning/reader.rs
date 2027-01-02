//! A standard-library streaming reader for paid packets. The timer starts after validation and never includes parsing or the common ticket plan.

#[path = "cuts/kernel.rs"]
mod cuts;
mod project;

use project::{Method, Packet};
use std::hint::black_box;
use std::io;
use std::time::Instant;

#[derive(Clone, Copy)]
enum Read {
    Cut(cuts::Method),
    Order(Method),
    Small(cuts::Method),
}

use Read::{Cut, Order, Small};
use cuts::Method::{Anchor, Cyclic, Paired};

const METHODS: [(&str, Read); 8] = [
    ("anchor", Cut(Anchor)),
    ("paired", Cut(Paired)),
    ("cyclic", Cut(Cyclic)),
    ("forward", Order(Method::Forward)),
    ("reverse", Order(Method::Reverse)),
    ("rotations", Order(Method::Rotations)),
    ("set_paired", Small(Paired)),
    ("set_cyclic", Small(Cyclic)),
];

impl Read {
    fn eval(self, p: &Packet) -> f64 {
        match self {
            Order(m) => p.estimate(m),
            Small(_) if p.prior.len() <= 8 => p.estimate(Method::Set),
            Cut(method) | Small(method) => cuts::estimate(
                method,
                p.total,
                &p.prior,
                p.low,
                p.high,
                &p.multiplier,
                &p.score,
                &p.lists,
            ),
        }
    }
}

fn read(line: &str) -> Packet {
    let mut fields = line.split_whitespace();
    let mut next = || fields.next().unwrap();
    let d = next().parse::<usize>().unwrap();
    let packet = Packet {
        total: next().parse().unwrap(),
        low: next().parse().unwrap(),
        high: next().parse().unwrap(),
        prior: (0..d).map(|_| next().parse().unwrap()).collect(),
        multiplier: (0..d).map(|_| next().parse().unwrap()).collect(),
        score: (0..d).map(|_| next().parse().unwrap()).collect(),
        lists: std::array::from_fn(|_| {
            (0..next().parse::<usize>().unwrap())
                .map(|_| next().parse().unwrap())
                .collect()
        }),
    };
    assert!(fields.next().is_none());
    packet.check().unwrap();
    packet
}

// Each path is computed once. The columns combining paths are fully timed separately in time(). No combination gets to reuse another path's result.
fn compare(packet: Packet) {
    let anchor = Cut(Anchor).eval(&packet);
    let pair = Cut(Paired).eval(&packet);
    let cyclic = Cut(Cyclic).eval(&packet);
    let forward = packet.estimate(Method::Forward);
    let reverse = packet.estimate(Method::Reverse);
    let rotations = packet.estimate(Method::Rotations);
    let (mix_p, mix_c) = if packet.prior.len() <= 8 {
        let small = packet.estimate(Method::Set);
        (small, small)
    } else {
        (pair, cyclic)
    };
    println!("{anchor} {pair} {cyclic} {forward} {reverse} {rotations} {mix_p} {mix_c}");
}

fn time(packets: &[Packet], rounds: usize) {
    assert!(!packets.is_empty());
    let measure = |method: Read| {
        let start = Instant::now();
        let mut sum = 0.;
        for p in packets {
            sum += black_box(method.eval(black_box(p)));
        }
        (start.elapsed().as_nanos(), sum)
    };
    for (_, method) in METHODS {
        black_box(measure(method));
    }
    let count = METHODS.len();
    for r in 0..rounds {
        for j in 0..count {
            let pos = if r % 2 == 0 { j } else { count - 1 - j };
            let (name, method) = METHODS[(r / 2 + pos) % count];
            let (ns, sum) = measure(method);
            println!("{r} {j} {name} {ns} {sum}");
        }
    }
}

// A separate warm pass includes the cost of reading the clock for each packet. Interlace the order instead of assigning all long cases to one path.
fn latency(packets: &[Packet]) {
    for (_, method) in METHODS {
        for p in packets {
            black_box(method.eval(black_box(p)));
        }
    }
    let mut results = Vec::with_capacity(packets.len());
    for (k, p) in packets.iter().enumerate() {
        let mut ns = [0; METHODS.len()];
        for j in 0..METHODS.len() {
            let index = (k + j) % METHODS.len();
            let method = METHODS[index].1;
            let start = Instant::now();
            black_box(method.eval(black_box(p)));
            ns[index] = start.elapsed().as_nanos();
        }
        results.push(ns);
    }
    for row in results {
        println!("{row:?}");
    }
}

fn main() {
    let input = io::stdin().lines().map(|line| read(&line.unwrap()));
    match std::env::args().nth(1) {
        None => input.for_each(compare),
        Some(s) if s == "latency" => latency(&input.collect::<Vec<_>>()),
        Some(s) => time(&input.collect::<Vec<_>>(), s.parse().unwrap()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_paid_rows() {
        let mut p = read("2 7 3 7 2 3 5 7 0.5 -0.5 1 0 1 1 1 0 1 0");
        assert!(p.check().is_ok());
        p.lists[1][0] = 0;
        assert!(p.check().is_err());
        p.lists[1][0] = 2;
        assert!(p.check().is_err());
        p.lists[1][0] = 1;
        p.total = 4;
        assert!(p.check().is_err());
        p.total = 7;
        p.score[0] = f64::NAN;
        assert!(p.check().is_err());
    }

    #[test]
    fn singleton_and_binary_floor() {
        let one = read("1 100 1 2 15 1 -1 1 0 1 0 1 0 2 0 0");
        for (_, method) in METHODS {
            assert_eq!(method.eval(&one), -1.);
        }
        let two = read("2 2 1 2 1 1 1 2 0 1 1 0 1 1 1 0 2 1 1");
        // Each singleton has probability (1/3)^4. On the remaining event the mean high mass is (2/3 - 1/81)/(1 - 2/81) = 53/79.
        assert!((two.estimate(Method::Set) - 53. / 79.).abs() < 1e-14);
    }
}
