//! Compare two independent builds with identical table inputs.
//! The two adapters come from the same source. See `build.md`.

mod candidate;
mod control;
#[allow(dead_code)]
mod kernel;
#[allow(dead_code)]
mod layout;
#[allow(dead_code)]
mod world;

use arbolearn::rng::Rng;
use std::{
    collections::BTreeSet,
    io::{self, BufRead},
    time::Instant,
};

struct Cell {
    key: String,
    width: usize,
    budget: usize,
    rows: usize,
    seed: u32,
    mode: String,
    order: u64,
}

impl Cell {
    fn parse(line: &str) -> Self {
        let fields: [&str; 7] = line
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let [key, width, budget, rows, seed, mode, order] = fields;
        let cell = Self {
            key: key.into(),
            width: width.parse().unwrap(),
            budget: budget.parse().unwrap(),
            rows: rows.parse().unwrap(),
            seed: seed.parse().unwrap(),
            mode: mode.into(),
            order: order.parse().unwrap(),
        };
        assert!(matches!(cell.width, 4 | 32));
        assert!(matches!(cell.budget, 32 | 128));
        assert!((1..=1024).contains(&cell.rows));
        assert!(matches!(mode, "T16" | "T4" | "F16" | "P16" | "U16"));
        assert!(
            key.len() <= 128
                && key
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b"._-".contains(&b))
        );
        cell
    }

    fn starts(&self, roots: usize) -> Vec<(u32, u32)> {
        let mut rng = Rng::new(u64::from(self.seed) + 0xa03218b300000000);
        let mut ids: Vec<_> = (0..roots as u32).collect();
        (0..self.rows)
            .map(|_| {
                let index = rng.index(ids.len()).unwrap();
                (ids.swap_remove(index), rng.next_u64() as u32)
            })
            .collect()
    }

    fn header(&self) -> String {
        let players = if self.width == 4 { 2 } else { 1 };
        format!(
            "{} {} {} {} {} {} {} {players}",
            self.key, self.width, self.budget, self.rows, self.seed, self.mode, self.order
        )
    }
}

fn checksum(bytes: impl IntoIterator<Item = u8>) -> u64 {
    bytes.into_iter().fold(0xcbf29ce484222325, |x, b| {
        (x ^ u64::from(b)).wrapping_mul(0x100000001b3)
    })
}

struct Report {
    actions: Vec<i64>,
    bytes: Vec<u8>,
}

impl Report {
    fn compare(&self, other: &Self, key: &str, roots: u64) -> String {
        assert_eq!(self.bytes.len(), other.bytes.len(), "columns {key}");
        if let Some(at) = self
            .bytes
            .iter()
            .zip(&other.bytes)
            .position(|(a, b)| a != b)
        {
            panic!(
                "columns {key} differ at byte {at} ({} vs {})",
                self.bytes[at], other.bytes[at]
            );
        }
        let actions = checksum(self.actions.iter().flat_map(|a| a.to_le_bytes()));
        let columns = checksum(self.bytes.iter().copied());
        format!("{roots:016x} {actions:016x} {columns:016x}")
    }
}

// Compare every output byte before measuring decisions.

macro_rules! report {
    ($cell:ident, $v:ident) => {{
        let (n, a, p) = ($cell.rows, $v.actions, $v.players);
        assert_eq!(a, $cell.width);
        assert_eq!(p, if a == 4 { 2 } else { 1 });
        assert_eq!($v.action.len(), n);
        assert_eq!($v.visits.len(), n * a);
        for (choice, counts) in $v.action.iter().zip($v.visits.chunks_exact(a)) {
            assert!((0..a as i64).contains(choice));
            assert_eq!(
                counts.iter().map(|&v| u64::from(v)).sum::<u64>(),
                $cell.budget as u64
            );
        }
        let mut bytes: Vec<_> = $v.action.iter().flat_map(|x| x.to_le_bytes()).collect();
        bytes.extend($v.visits.iter().flat_map(|x| x.to_le_bytes()));
        for (field, columns) in [
            (&$v.value, p),
            (&$v.improved, a),
            (&$v.policy_value, p),
            (&$v.qvalues, a * p),
        ] {
            assert_eq!(field.len(), n * columns);
            assert!(field.iter().all(|v| v.is_finite()));
            bytes.extend(field.iter().flat_map(|x| x.to_le_bytes()));
        }
        Report {
            actions: $v.action,
            bytes,
        }
    }};
}

fn timed<T>(run: impl FnOnce() -> T) -> (T, u128) {
    let start = Instant::now();
    let value = run();
    (value, start.elapsed().as_nanos())
}

#[cfg(feature = "cuda")]
fn clocks(
    cell: &Cell,
    expected: &[i64],
    mut a: impl FnMut() -> Vec<i64>,
    mut b: impl FnMut() -> Vec<i64>,
) {
    let mut rows = Vec::with_capacity(68);
    for group in 0..=16 {
        let bit = (cell.order >> group) & 1;
        for pass in 0..2 {
            for position in 0..2 {
                let (arm, (result, ns)) = if bit ^ pass ^ position == 0 {
                    ('A', timed(&mut a))
                } else {
                    ('B', timed(&mut b))
                };
                assert_eq!(
                    result, expected,
                    "actions {} {group} {pass} {position} {arm}",
                    cell.key
                );
                rows.push((group, pass, position, arm, ns));
            }
        }
    }
    for (group, pass, position, arm, ns) in rows {
        println!("clock {} {group} {pass} {position} {arm} {ns}", cell.key);
    }
}

fn run(cell: Cell, check: bool) {
    let model = world::build(cell.width, cell.seed);
    let starts = cell.starts(model.roots);
    let roots = checksum(starts.iter().flat_map(|(s, _)| s.to_le_bytes()));

    macro_rules! pack {
        ($lib:ident, $adapter:ident, $($convert:tt)*) => {{
            timed(|| {
                let table = $adapter::pack(&model.table)$($convert)*;
                let (rows, mut config) = $adapter::plan(&starts, cell.budget);
                match cell.mode.as_str() {
                    "T4" => config.root = Some($lib::RootPolicy::from_candidates(4)),
                    "P16" => config.rule = $lib::Rule::Puct { c: 0.4, fpu: 0.2 },
                    "U16" => config.rule = $lib::Rule::Uct { c: 1.0 },
                    _ => {}
                }
                (table, rows, config)
            })
        }};
    }
    macro_rules! compare {
        ($($convert:tt)*) => {{
            let ((a, ar, ac), pack_a) = pack!(arbolearn_device, control, $($convert)*);
            let ((b, br, bc), pack_b) = pack!(device_variant, candidate, $($convert)*);
            if check {
                let (left, right) = (a.search_columns(&ar, ac, 1).unwrap(), b.search_columns(&br, bc, 1).unwrap());
                let hashes = report!(cell, left).compare(&report!(cell, right), &cell.key, roots);
                println!("cpu {} {hashes}", cell.header());
                return;
            }
            #[cfg(feature = "cuda")]
            {
                let started = Instant::now();
                let device_a = a.cuda(0);
                let mut first = device_a.prepare(&ar, ac).unwrap();
                let setup_a = started.elapsed().as_nanos();
                let started = Instant::now();
                let device_b = b.cuda(0);
                let mut second = device_b.prepare(&br, bc).unwrap();
                let setup_b = started.elapsed().as_nanos();
                let bytes = first.tree_bytes();
                assert_eq!(bytes, second.tree_bytes());
                let (left, labels_a) = timed(|| first.run_columns().unwrap());
                let (right, labels_b) = timed(|| second.run_columns().unwrap());
                let base = report!(cell, left);
                let hashes = base.compare(&report!(cell, right), &cell.key, roots);
                println!("cell {} {bytes} {pack_a} {pack_b} {setup_a} {setup_b} {labels_a} {labels_b} {hashes}", cell.header());
                clocks(&cell, &base.actions, || first.run_actions().unwrap(), || second.run_actions().unwrap());
            }
            #[cfg(not(feature = "cuda"))]
            let _ = (pack_a, pack_b);
        }};
    }
    if cell.mode == "F16" {
        compare!(.to_f32().unwrap());
    } else {
        compare!();
    }
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let check = args == ["--check"];
    assert!(
        check || (args.is_empty() && cfg!(feature = "cuda")),
        "usage: worker [--check]"
    );
    let mut keys = BTreeSet::new();
    for line in io::stdin().lock().lines() {
        let cell = Cell::parse(&line.unwrap());
        assert!(keys.insert(cell.key.clone()), "repeated key");
        run(cell, check);
    }
    assert!(!keys.is_empty(), "missing input");
}
