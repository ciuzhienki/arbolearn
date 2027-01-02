//! Run the same single-request search in each build, with no solver or supplied proofs.

use arbolearn::driver::Uniform;
use arbolearn::game::{Game, GeneralSum};
use arbolearn::search::{Config, Noise, Search, Spec, Status};
pub use arbolearn::{driver, game, rng};
use std::io::{self, BufRead};

#[path = "src/_testing/dots.rs"]
pub mod dots;
use dots::Dots;

#[derive(Clone)]
struct Position<const N: usize, const STRICT: bool> {
    id: u8,
    rotate: u8,
    reverse: bool,
    lottery: bool,
    declared: bool,
    total: f64,
    weights: [f64; 3],
    ends: [GeneralSum<N>; 4],
    board: Option<Dots<N>>,
}

impl<const N: usize, const STRICT: bool> Game for Position<N, STRICT> {
    const ENCLOSE_RETURNS: bool = STRICT;
    type Action = u8;
    type Utility = GeneralSum<N>;

    fn to_move(&self) -> u8 {
        if let Some(b) = self.board {
            return b.to_move();
        }
        (self.rotate + self.id) % N as u8
    }

    fn key(&self) -> Option<u128> {
        self.board.map_or(Some(self.id.into()), |b| b.key())
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if let Some(b) = self.board {
            b.legal_actions(out);
        } else if self.id < 3 {
            if self.lottery && self.id > 0 {
                out.extend(0..if self.id == 1 { 1 } else { 3 });
            } else {
                out.extend(if self.reverse { [1, 0] } else { [0, 1] });
            }
        }
    }

    fn play(&mut self, a: u8) {
        if let Some(b) = &mut self.board {
            b.play(a);
        } else {
            self.id = match self.id {
                0 => [3, 1][usize::from(a)],
                1 if self.lottery => 2,
                1 => [4, 2][usize::from(a)],
                2 if self.lottery => 4 + a,
                2 => 5 + a,
                _ => unreachable!(),
            }
        }
    }

    fn chance_outcomes(&self, out: &mut Vec<(u8, f64)>) -> bool {
        if self.lottery && self.id == 2 {
            out.extend((0..3).zip(self.weights));
            true
        } else {
            false
        }
    }

    fn outcome(&self) -> Option<Self::Utility> {
        if let Some(b) = self.board {
            return b.outcome();
        }
        self.id.checked_sub(3).map(|k| self.ends[usize::from(k)])
    }

    fn constant_sum(&self) -> Option<f64> {
        self.declared.then_some(self.total)
    }

    fn utility_range(&self) -> Option<(Self::Utility, Self::Utility)> {
        if let Some(b) = self.board {
            return b.utility_range();
        }
        let coord = |i: usize| self.ends.map(|v| v.0[i]).into_iter();
        Some((
            GeneralSum(std::array::from_fn(|i| coord(i).reduce(f64::min).unwrap())),
            GeneralSum(std::array::from_fn(|i| coord(i).reduce(f64::max).unwrap())),
        ))
    }
}

fn sample<const N: usize, const STRICT: bool>(
    index: usize,
    root: Position<N, STRICT>,
    budget: u32,
) {
    let (key, declared, estimate) = (root.key().unwrap(), u8::from(root.declared), root.ends[0]);
    let mut search = Search::new(root, Config::default());
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    let mut intersection = [(f64::NEG_INFINITY, f64::INFINITY); N];
    let mut check = |tree: &Search<Position<N, STRICT>>| {
        for (i, pair) in intersection.iter_mut().enumerate() {
            let (l, h) = tree.outcome().bounds_for(i as u8).unwrap();
            assert!(l.is_finite() && h.is_finite());
            pair.0 = pair.0.max(l);
            pair.1 = pair.1.min(h);
        }
    };
    let mut requests = Vec::new();
    let mut rows = 0;
    for _ in 0..budget + 8 {
        let report = search.step(1, &mut requests);
        check(&search);
        if matches!(report.status, Status::Finished(_)) {
            assert!(requests.is_empty());
            break;
        }
        for r in requests.drain(..) {
            let mut prediction = Uniform::predict(&r.state);
            prediction.value = estimate;
            search.resolve(r.token, prediction.as_evaluation()).unwrap();
            rows += 1;
            check(&search);
        }
    }
    let answer = search.outcome();
    let (visits, added) = answer.visits();
    assert_eq!(visits, added);
    let mut mask = 0_u16;
    let mut sum = 0;
    for (a, n, _) in answer.visit_counts() {
        if n > 0 {
            mask |= 1 << a;
        }
        sum += n;
    }
    assert_eq!(sum, visits);
    let strict = u8::from(STRICT);
    let action = answer.played_action().unwrap();
    let stop = answer.stop_reason().unwrap();
    let nodes = answer.node_count();
    let bounds = intersection.map(|(l, h)| format!("{l},{h}")).join(" ");
    println!(
        "{index}\t{key}\t{budget}\t{strict}\t{declared}\t{stop:?}\t{action}\t{visits}\t{mask}\t{rows}\t{nodes}\t{bounds}"
    );
}

fn collect<const N: usize, const STRICT: bool>(
    index: usize,
    mut fields: std::str::SplitWhitespace<'_>,
) {
    let kind = fields.next().unwrap();
    let rotate = fields.next().unwrap().parse().unwrap();
    let reverse = fields.next().unwrap() == "1";
    let total = fields.next().unwrap().parse().unwrap();
    let mut weights = [0.; 3];
    let mut ends = [GeneralSum([0.; N]); 4];
    let board = if kind == "D" {
        let mut state = Dots::new(2, 2);
        for token in fields {
            state.play(token.parse().unwrap());
        }
        assert_eq!(Some(total), state.constant_sum());
        Some(state)
    } else {
        assert!(matches!(kind, "S" | "L"));
        if kind == "L" {
            weights = std::array::from_fn(|_| fields.next().unwrap().parse().unwrap());
        }
        ends = std::array::from_fn(|_| {
            GeneralSum(std::array::from_fn(|_| {
                fields.next().unwrap().parse().unwrap()
            }))
        });
        assert!(fields.next().is_none());
        None
    };
    for budget in [32, 128] {
        for declared in [false, true] {
            sample(
                index,
                Position::<N, STRICT> {
                    id: 0,
                    rotate,
                    reverse,
                    lottery: kind == "L",
                    declared,
                    total,
                    weights,
                    ends,
                    board,
                },
                budget,
            );
        }
    }
}

fn main() {
    println!(
        "case\tkey\tbudget\tstrict\tdeclared\tstop\taction\tvisits\tmask\trows\tnodes\tbounds"
    );
    for (index, line) in io::stdin().lock().lines().enumerate() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        macro_rules! both {
            ($n:literal) => {{
                collect::<$n, false>(index, fields.clone());
                collect::<$n, true>(index, fields);
            }};
        }
        match fields.next().unwrap() {
            "2" => both!(2),
            "3" => both!(3),
            "4" => both!(4),
            "5" => both!(5),
            _ => panic!("bad player count"),
        }
    }
}
