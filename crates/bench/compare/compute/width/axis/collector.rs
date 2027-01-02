//! One clock for each complete decision, alternating order within an instance.

use std::fmt::Write;
use std::io::{self, BufRead};
use std::time::Instant;

struct Trial<'a> {
    name: &'a str,
    rule: &'a str,
    mode: &'a str,
    visits: u32,
    prior: bool,
}

impl<'a> Trial<'a> {
    fn parse(name: &'a str) -> Self {
        let mut it = name.split(':');
        let rule = it.next().unwrap();
        let mode = it.next().unwrap();
        let visits = it.next().unwrap().parse().unwrap();
        let prior = it.next().unwrap() == "1";
        assert!(it.next().is_none());
        Self {
            name,
            rule,
            mode,
            visits,
            prior,
        }
    }
}

fn measure(line: &str) -> String {
    let mut fields = line.split_whitespace();
    let id = fields.next().unwrap();
    let data = fields.next().unwrap();
    let swap = id.rsplit('.').next().unwrap().parse::<usize>().unwrap() % 2 == 1;
    let tasks = fields.map(Trial::parse).collect::<Vec<_>>();
    let start = Instant::now();
    let reference = base::Case::new(data);
    let candidate = axis::Case::new(data);
    let prep = start.elapsed().as_nanos();
    let start = Instant::now();
    let values = reference.labels();
    let oracle = start.elapsed().as_nanos();
    assert!(values.len() >= 2);
    let run = |t: &Trial<'_>| {
        let start = Instant::now();
        let row = if t.rule == "Axis" {
            candidate.evaluate(swap, t.rule, t.mode, t.visits, t.prior)
        } else {
            reference.evaluate(swap, t.rule, t.mode, t.visits, t.prior)
        };
        (row, start.elapsed().as_nanos())
    };
    let first: Vec<_> = tasks.iter().map(run).collect();
    let mut second: Vec<_> = tasks.iter().rev().map(run).collect();
    second.reverse();
    let mut out = format!("case\t{id}\t{data}");
    for (i, (a, [v, w])) in values.into_iter().enumerate() {
        let delim = if i == 0 { '\t' } else { ';' };
        write!(out, "{delim}{a},{v},{w}").unwrap();
    }
    writeln!(out, "\t{prep}\t{oracle}").unwrap();
    for ((task, (row, x)), (other, y)) in tasks.iter().zip(first).zip(second) {
        assert_eq!(row, other);
        let (action, n, rows, moves, hints, reason, edges) = row;
        write!(
            out,
            "run\t{id}\t{}\t{action}\t{n}\t{rows}\t{moves}\t{hints}\t{reason}\t",
            task.name
        )
        .unwrap();
        for (i, (a, k, bits)) in edges.into_iter().enumerate() {
            if i != 0 {
                out.push(';');
            }
            write!(out, "{a},{k},").unwrap();
            if let Some(q) = bits {
                write!(out, "{q:016x}").unwrap();
            }
        }
        writeln!(out, "\t{x}\t{y}").unwrap();
    }
    out
}

fn main() {
    for line in io::stdin().lock().lines() {
        print!("{}", measure(&line.unwrap()));
    }
}
