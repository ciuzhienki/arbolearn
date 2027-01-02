// Appended to the temporary fronts worker after its search and method definitions.
#[path = "model.rs"]
mod network;

use network::{Board, Model as Mlp, STATES, features, predict};
use std::path::Path;

const WIDTH: usize = 32;
const JOBS: usize = 68;
const SINK: usize = STATES - 1;

fn first_max(q: &[f64]) -> usize {
    (1..q.len()).fold(0, |i, j| if q[j] > q[i] { j } else { i })
}

fn look(
    table: &Table,
    starts: &[(u32, u32)],
    mut forecast: impl FnMut(usize) -> f64,
) -> Vec<(usize, [f64; WIDTH])> {
    starts
        .iter()
        .map(|&(s, _)| {
            let q = std::array::from_fn(|a| {
                let e = s as usize * WIDTH + a;
                table.data[e] + forecast(table.table[e] as usize)
            });
            (first_max(&q), q)
        })
        .collect()
}

fn prior(table: &Table, starts: &[(u32, u32)]) -> Vec<usize> {
    starts
        .iter()
        .map(|&(s, _)| {
            let offset = table.edges + s as usize * WIDTH;
            let row = &table.table[offset..offset + WIDTH];
            (1..WIDTH).fold(0, |i, j| if row[j] > row[i] { j } else { i })
        })
        .collect()
}

fn batch(line: &str, net: &Mlp, out: &mut impl Write) {
    let request: Vec<u32> = line
        .split_ascii_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    assert_eq!(request.len(), 1 + 2 * WIDTH + JOBS);
    let seed = request[0];
    let starts: Vec<_> = request[1..1 + 2 * WIDTH]
        .as_chunks::<2>()
        .0
        .iter()
        .map(|[s, key]| (*s, *key))
        .collect();
    let order = &request[1 + 2 * WIDTH..];
    let mut check = order.to_vec();
    check.sort_unstable();
    assert!(
        check
            .into_iter()
            .eq((0..70).filter(|&i| i != 35 && i != 67))
    );

    let game = world::build(WIDTH, seed);
    let mut t = game.table;
    assert_eq!(t.edges, STATES * WIDTH);
    assert!(starts.iter().all(|&(s, _)| (s as usize) < game.roots));
    let start = Instant::now();
    let local = t.data[t.edges..].to_vec();
    let copy_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let x = features(seed);
    let feature_ns = start.elapsed().as_nanos();
    let start = Instant::now();
    let learned: Vec<_> = (0..STATES).map(|s| net.value(&x, s)).collect();
    let cache_ns = start.elapsed().as_nanos();
    assert_eq!(learned[SINK], 0.);
    assert_eq!(local[SINK], 0.);
    assert!(learned.iter().all(|v| v.is_finite()));
    drop(x);

    writeln!(out, "{line} {} {}", game.dp_edges, game.dp_bytes).unwrap();
    let codes: Vec<_> = learned.iter().map(|&v| (v as f32).to_bits()).collect();
    writeln!(out, "{}", join(&codes)).unwrap();
    for &(root, _) in &starts {
        let off = root as usize * WIDTH;
        let q: Vec<_> = game.q[off..off + WIDTH]
            .iter()
            .map(|v| (v * 32.) as i32)
            .collect();
        writeln!(out, "{}", join(&q)).unwrap();
    }

    let mut cached = None;
    let mut cached_local = None;
    let mut online_local = None;
    let mut online = None;
    let mut is_network = false;
    let mut switches = 0;
    let mut switch_ns = 0;
    let mut board_ns = 0;
    let mut clocks = Vec::with_capacity(JOBS);
    for &job in order {
        let id = job as usize;
        let learned_job = id == 2 || (id >= 4 && (id - 4) % 32 >= 16);
        if id != 0 && id != 3 && id < 68 && learned_job != is_network {
            let start = Instant::now();
            t.data[t.edges..].copy_from_slice(if learned_job { &learned } else { &local });
            switch_ns += start.elapsed().as_nanos();
            switches += 1;
            is_network = learned_job;
        }
        match id {
            0 => {
                let start = Instant::now();
                let actions = prior(&t, &starts);
                clocks.push(start.elapsed().as_nanos());
                writeln!(out, "{id} {}", join(&actions)).unwrap();
            }
            69 => {
                let start = Instant::now();
                let actions: Vec<_> = starts
                    .iter()
                    .map(|&(s, _)| {
                        let p = s as usize * WIDTH;
                        first_max(&game.q[p..p + WIDTH])
                    })
                    .collect();
                clocks.push(start.elapsed().as_nanos());
                writeln!(out, "{id} {}", join(&actions)).unwrap();
            }
            1..=3 | 68 => {
                let start = Instant::now();
                let rows = if id == 3 {
                    let board = Board::new(seed);
                    board_ns = start.elapsed().as_nanos();
                    look(&t, &starts, |s| f64::from(predict(net, &board.row(s))))
                } else if id == 68 {
                    look(&t, &starts, |s| {
                        let p = s * WIDTH;
                        t.data[p..p + WIDTH]
                            .iter()
                            .copied()
                            .fold(f64::NEG_INFINITY, f64::max)
                    })
                } else {
                    look(&t, &starts, |s| t.data[t.edges + s])
                };
                clocks.push(start.elapsed().as_nanos());
                for (a, q) in &rows {
                    writeln!(out, "{id} {a} {}", q[*a]).unwrap();
                }
                match id {
                    1 => cached_local = Some(rows),
                    2 => cached = Some(rows),
                    3 => online = Some(rows),
                    _ => online_local = Some(rows),
                }
            }
            _ => {
                let b = if id < 36 { 32 } else { 128 };
                let slot = (id - 4) % 16;
                if slot >= 14 {
                    let depth = if slot == 14 { 4 } else { 8 };
                    let start = Instant::now();
                    let actions = flat::cpu(&t, &starts, b, depth);
                    clocks.push(start.elapsed().as_nanos());
                    writeln!(out, "{id} {}", join(&actions)).unwrap();
                } else {
                    let name = TREES[slot];
                    let start = Instant::now();
                    let rows: Vec<_> = starts
                        .iter()
                        .map(|&(s, k)| search(&t, name, b, k, s as usize))
                        .collect();
                    clocks.push(start.elapsed().as_nanos());
                    for ((o, pad, zero), (s, k)) in rows.into_iter().zip(&starts) {
                        assert!(
                            o.counts[o.action] > 0
                                && o.value.is_finite()
                                && pad <= zero
                                && zero <= b
                        );
                        write!(
                            out,
                            "{id} {s} {k} {} {} {pad} {zero} {} {}",
                            o.action,
                            o.depth,
                            o.value,
                            join(&o.counts)
                        )
                        .unwrap();
                        if name.starts_with('K') {
                            writeln!(out, " {}", join(&o.policy)).unwrap();
                        } else {
                            writeln!(out).unwrap();
                        }
                    }
                }
            }
        }
    }
    assert!(cached.is_some() && cached == online);
    assert!(cached_local.is_some() && cached_local == online_local);
    writeln!(out, "done {seed}").unwrap();
    eprintln!(
        "{seed} {} {} {copy_ns} {feature_ns} {cache_ns} {switches} {switch_ns} {board_ns} {}",
        game.table_ns,
        game.dp_ns,
        join(&clocks)
    );
}

fn main() {
    let file = std::env::args().nth(1).expect("frozen weights");
    let start = Instant::now();
    let net = Mlp::read(Path::new(&file)).unwrap();
    eprintln!("{}", start.elapsed().as_nanos());
    assert_eq!(net.packed().len(), network::PARAMETERS);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        batch(&line.unwrap(), &net, &mut out);
    }
}
