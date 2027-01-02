use board::Othello;
use inputs::Entry;
use std::collections::HashMap;

fn position(record: &str) -> Othello {
    let [own, opp, player, passes]: [&str; 4] =
        record.split(',').collect::<Vec<_>>().try_into().unwrap();
    let b = Othello {
        own: u64::from_str_radix(own, 16).unwrap(),
        opp: u64::from_str_radix(opp, 16).unwrap(),
        to_move: player.parse().unwrap(),
        passes: passes.parse().unwrap(),
    };
    assert_eq!(b.own & b.opp, 0);
    assert_eq!((b.own | b.opp).count_ones(), 61);
    assert!(b.to_move < 2 && b.passes < 2 && b.move_mask().count_ones() >= 2);
    b
}

fn generate(data: &str, name: &str, seed: u64, budget: u32) -> (Input, Vec<Othello>) {
    let mut fields = data.split_ascii_whitespace();
    let size: usize = fields.next().unwrap().parse().unwrap();
    let mut nodes = fields.map(position).collect::<Vec<_>>();
    let mut index: HashMap<_, _> = nodes.iter().enumerate().map(|(k, &b)| (b, k)).collect();
    assert_eq!(index.len(), nodes.len());
    assert_eq!(
        nodes.len(),
        if matches!(name, "su" | "sp") { 64 } else { 1 }
    );
    assert_eq!(nodes[0].move_mask().count_ones(), 3);
    let mut table = Vec::new();
    while table.len() < nodes.len() {
        let b = nodes[table.len()];
        let mut moves = Vec::new();
        b.legal_moves(&mut moves);
        let mut slots: Vec<_> = (0..65).map(|_| None).collect();
        for (i, &a) in moves.iter().enumerate() {
            let mut next = b;
            next.play(a);
            let child = *index.entry(next).or_insert_with(|| {
                nodes.push(next);
                nodes.len() - 1
            });
            let weight = if i == 0 && moves.len() == 3 {
                0.
            } else {
                1. + f64::from(b.flips(a).count_ones())
            };
            slots[usize::from(a)] = Some(Entry {
                weight,
                child,
                reward: 0.,
            });
        }
        table.push(slots);
    }
    assert_eq!(table.len(), size);
    let mut rng = Rng::new(seed ^ 0x39ae_4ad5_c8c6_112b);
    let mut streams = Vec::new();
    let rows = (0..64)
        .map(|i| {
            let state = if name == "su" { i } else { 0 };
            let mut slots: Vec<_> = table[state]
                .iter()
                .enumerate()
                .filter_map(|(k, v)| v.as_ref().map(|_| k))
                .collect();
            if name == "zr" {
                slots.remove(0);
            } else if name == "qr" || (name == "mr" && i == 63) {
                slots.pop();
            }
            rng.shuffle(&mut slots);
            streams.push(rng.next_u64());
            View::new(state, slots)
        })
        .collect();
    let task = Input {
        width: 65,
        rows,
        table,
        streams,
        seed,
        budget,
        noise: 0.,
        single: false,
        chance_child: false,
    };
    (task, nodes)
}

macro_rules! model {
    ($lib:ident, $task:expr, $nodes:expr) => {{
        let states = $task
            .table
            .iter()
            .zip(&$nodes)
            .map(|(slots, b)| {
                let value = if b.is_over() {
                    f64::from(b.black_lead().signum())
                } else {
                    f64::from(b.black_lead()) / 64.
                };
                $lib::State {
                    player: b.to_move as usize,
                    chance: false,
                    value: vec![value, -value],
                    actions: slots
                        .iter()
                        .map(|s| {
                            s.as_ref().map(|e| $lib::Edge {
                                prior: e.weight,
                                child: e.child,
                                discount: 1.,
                                reward: vec![0.; 2],
                            })
                        })
                        .collect(),
                }
            })
            .collect::<Vec<_>>();
        $lib::Table::new(&states).unwrap()
    }};
}

fn main() {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args == ["--check"] {
        return tests();
    }
    let probe = args == ["--probe"];
    assert!(probe || args == ["--panel"]);
    for line in io::stdin().lock().lines() {
        let request = line.unwrap();
        let (job, data) = request.split_once('|').unwrap();
        let [name, b, s, n, o]: [&str; 5] = job
            .split_ascii_whitespace()
            .collect::<Vec<_>>()
            .try_into()
            .unwrap();
        let budget = b.parse().unwrap();
        assert!(matches!(budget, 2 | 32) && n == "2");
        let (task, nodes) = generate(data, name, s.parse().unwrap(), budget);
        assert!(!task.single);
        // The inherited root fingerprint holds only placements. Descendants may pass.
        assert!(
            task.rows
                .iter()
                .all(|row| task.table[row.state][64].is_none()
                    && row.actions.iter().all(|&a| a < 64))
        );
        let a = model!(left, task, nodes);
        let b = model!(right, task, nodes);
        let mut one = a.planner(x::config(&task));
        let mut two = b.planner(y::config(&task));
        print!("{job} {:016x}", geometry(&task));
        if probe {
            let out = x::explicit(&a, &task);
            assert!(out == y::explicit(&b, &task));
            let exact = x::inspect(&mut one, &task);
            assert!(out == exact.0);
            compare(&exact, &y::inspect(&mut two, &task));
            compare(
                &x::inspect(&mut a.to_f32().unwrap().planner(x::config(&task)), &task),
                &y::inspect(&mut b.to_f32().unwrap().planner(y::config(&task)), &task),
            );
            let first = a.to_f32().unwrap().with_compensated_backups();
            let second = b.to_f32().unwrap().with_compensated_backups();
            compare(
                &x::inspect(&mut first.planner(x::config(&task)), &task),
                &y::inspect(&mut second.planner(y::config(&task)), &task),
            );
            println!();
        } else {
            clocks(&mut one, &mut two, &task, 2, o.parse().unwrap());
        }
    }
}
