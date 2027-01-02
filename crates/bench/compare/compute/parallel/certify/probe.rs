//! Stream hand-built audit cases from the rational checker.

pub mod scan;
#[path = "../chains/serial.rs"]
pub mod serial;
use serial::{Decision, Row};

fn primitives(input: &str) {
    for line in input.lines() {
        let mut fields = line.split_ascii_whitespace();
        let op = fields.next().unwrap();
        let mut interval = || {
            let mut number = || fields.next().unwrap().parse::<f64>().unwrap();
            scan::Interval::checked(number(), number()).unwrap()
        };
        let a = interval();
        let b = interval();
        let result = match op {
            "plus" => a.plus(b),
            "times" => a.times(b),
            "over" => a.over(b),
            "mix" => interval().mix(a, b),
            _ => panic!("unknown operation"),
        };
        assert!(fields.next().is_none());
        match result {
            Ok(v) => println!("{:.17e} {:.17e}", v.lo, v.hi),
            Err(scan::Error::Range) => println!("range"),
            _ => panic!("unexpected interval error"),
        }
    }
}

fn main() {
    let data = std::io::read_to_string(std::io::stdin()).unwrap();
    if std::env::args().nth(1).as_deref() == Some("--intervals") {
        return primitives(&data);
    }
    let mut tokens = data.split_ascii_whitespace();
    while let Some(n) = tokens.next() {
        let n: usize = n.parse().unwrap();
        let width = tokens.next().unwrap().parse().unwrap();
        let mut next = || tokens.next().unwrap().parse::<f64>().unwrap();
        let terminal = [next(), next()];
        let mut rows = Vec::new();
        let mut out = Vec::new();
        for _ in 0..n {
            let pair = std::array::from_fn::<_, 2, _>(|_| {
                (
                    Row {
                        p: next(),
                        penalty: next(),
                        reward: [next(), next()],
                        next: [next(), next()],
                    },
                    Decision {
                        probability: next(),
                        value: next(),
                        gap: next(),
                        greedy: match next() {
                            0. => 0,
                            1. => 1,
                            _ => panic!("invalid action"),
                        },
                    },
                )
            });
            rows.push(pair.map(|a| a.0));
            out.push(pair.map(|a| a.1));
        }
        let c = scan::audit(&rows, terminal, &out, width).unwrap();
        println!(
            "{:.17e} {:.17e} {:.17e} {} {}",
            c.value,
            c.execution,
            c.gap,
            u8::from(c.probability),
            c.uncertain
        );
        for s in c.states.iter().flatten() {
            for b in [s.j, s.z, s.v, s.w, s.signed, s.regret, s.gap] {
                print!("{:.17e} {:.17e} ", b.lo, b.hi);
            }
            println!(
                "{:.17e} {:.17e} {} {}",
                s.value_error,
                s.gap_error,
                u8::from(s.greedy),
                u8::from(s.probability)
            );
        }
    }
}
