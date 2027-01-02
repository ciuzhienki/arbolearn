//! Collect one randomized block. Output follows verification of all four windows.

use std::{fmt::Write, time::Instant};

// The builder supplies the mixer from opening/matches.rs.
include!("mix.rs");

type ResultRow = (u64, u64, u64, u64, u64);
type Engine = fn(u32, u64, &mut Vec<u8>) -> ResultRow;

#[derive(PartialEq, Eq, Debug)]
struct Row {
    moves: Vec<u8>,
    fields: ResultRow,
}

impl Row {
    fn new() -> Self {
        Self {
            moves: Vec::with_capacity(128),
            fields: (0, 0, 0, 0, 0),
        }
    }

    fn append(&self, out: &mut String) {
        out.push('\t');
        for m in &self.moves {
            write!(out, "{m:02x}").unwrap();
        }
        let (score, aux, rows, visits, nodes) = self.fields;
        write!(out, "\t{score}\t{aux}\t{rows}\t{visits}\t{nodes}").unwrap();
    }

    fn work(&self) -> (u64, u64, u64) {
        (self.fields.2, self.fields.3, self.fields.4)
    }
}

fn window(engine: Engine, case: u32, seeds: &[u64], rows: &mut [Row]) -> u128 {
    let start = Instant::now();
    for (&seed, row) in seeds.iter().zip(rows) {
        row.fields = engine(case, seed, &mut row.moves);
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let mode = args.next().unwrap();
    let seed: u64 = args.next().unwrap().parse().unwrap();
    let games: u16 = args.next().unwrap().parse().unwrap();
    assert!(games > 0 && args.next().is_none());
    let control = reference_games::collect as Engine;
    let other = match mode.as_str() {
        "sham" => control,
        "clock" => new_games::collect,
        _ => panic!("unknown mode"),
    };
    let mut cases = [0_u32, 1, 2, 3, 4, 5];
    cases.sort_by_key(|&c| mix(seed ^ u64::from(c)));
    let mut out = String::new();
    for case in cases {
        let budget = if case < 2 { 8 } else { 32 };
        let n = usize::from(games) * if case < 4 { 1 } else { 32 };
        let first = seed.wrapping_add(u64::from(case.min(4)) << 32);
        let seeds: Vec<_> = (0..n).map(|i| mix(first.wrapping_add(i as u64))).collect();
        let order = mix(seed ^ u64::from(case) ^ 0x2019_1247_9713_1213) & 1;
        let [a, b] = if order == 0 {
            [control, other]
        } else {
            [other, control]
        };
        let mut runs: [Vec<_>; 4] = std::array::from_fn(|_| (0..n).map(|_| Row::new()).collect());
        let warm = [a, b].map(|engine| {
            let mut row = Row::new();
            row.fields = engine(case, seeds[0], &mut row.moves);
            row
        });
        let mut ns = [0; 4];
        for ((clock, run), engine) in ns.iter_mut().zip(&mut runs).zip([a, b, b, a]) {
            *clock = window(engine, case, &seeds, run);
        }
        let [x, y, z, w] = ns;
        let [outer, inner, check_inner, check_outer] = runs;
        assert!(ns.iter().all(|&x| x > 0));
        assert_eq!(outer, check_outer, "outer {case}");
        assert_eq!(inner, check_inner, "inner {case}");
        assert_eq!(outer[0], warm[0]);
        assert_eq!(inner[0], warm[1]);
        let (left, right) = if order == 0 {
            (outer, inner)
        } else {
            (inner, outer)
        };
        let mut delta = [0; 4];
        for (l, r) in left.iter().zip(&right) {
            delta[0] += usize::from(l.moves != r.moves);
            delta[1] += usize::from(l.fields.0 != r.fields.0);
            delta[2] += usize::from(l.fields.1 != r.fields.1);
            delta[3] += usize::from(l.work() != r.work());
        }
        if mode == "sham" {
            assert_eq!(delta, [0; 4]);
        }
        let [moves, score, aux, work] = delta;
        writeln!(out, "T\t{mode}\t{seed}\t{case}\t{budget}\t{n}\t{order}\t{x}\t{y}\t{z}\t{w}\t{moves}\t{score}\t{aux}\t{work}").unwrap();
        for (i, ((l, r), s)) in left.iter().zip(&right).zip(&seeds).enumerate() {
            write!(out, "D\t{case}\t{i}\t{s}").unwrap();
            l.append(&mut out);
            r.append(&mut out);
            out.push('\n');
        }
    }
    print!("{out}");
}
