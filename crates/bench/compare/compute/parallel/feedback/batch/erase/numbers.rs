//! Read order cases and export answers and mass closure in little-endian f64.
//! usage: numbers <jobs >computed
mod engine;
use engine::Order;
use std::io::{self, BufRead, Write};

fn main() {
    let mut log = io::BufWriter::new(io::stdout().lock());
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let mut tokens = line.split_ascii_whitespace();
        let n: usize = tokens.next().unwrap().parse().unwrap();
        let k = tokens.next().unwrap().parse().unwrap();
        let total = tokens.next().unwrap().parse().unwrap();
        let mut word = || tokens.next().unwrap().parse().unwrap();
        let lo = word();
        let hi = word();
        let (mut counts, mut student, mut teacher) = (vec![], vec![], vec![]);
        for _ in 0..n {
            counts.push(word());
            student.push(word());
            teacher.push(word());
        }
        assert!(tokens.next().is_none());
        let request = Order {
            k,
            total,
            lo,
            hi,
            counts: &counts,
            student: &student,
            teacher: &teacher,
        };
        let Some((result, check)) = request.gradient() else {
            panic!("input {index} rejected")
        };
        let other = Order {
            student: &teacher,
            teacher: &student,
            ..request
        };
        let (reverse, _) = other.gradient().unwrap();
        let mut delta = 0.0_f64;
        for (&a, &b) in result.iter().zip(&reverse) {
            delta = delta.max((a + b).abs());
            log.write_all(&a.to_le_bytes()).unwrap();
        }
        for v in [delta, check] {
            log.write_all(&v.to_le_bytes()).unwrap();
        }
    }
    log.flush().unwrap();
}
