use std::hint::black_box;
use std::time::Instant;
macro_rules! define {
    ($name:ident, $dep:ident) => {
        mod $name {
            use super::*;
            use $dep::{Config, Edge, Root, State, Table};
            pub(super) fn build(a: usize) -> Table {
                Table::new(
                    &(0..127)
                        .map(|i| State {
                            value: vec![(i as f64 - 63.) / 128.],
                            chance: false,
                            player: 0,
                            actions: (0..a)
                                .map(|j| {
                                    Some(Edge {
                                        child: (i * 67 + j * 37 + 11) % 127,
                                        reward: vec![((i * 7 + j * 17) % 29) as f64 / 60.],
                                        discount: 0.875,
                                        prior: (1 + (i + j * 11) % 17) as f64,
                                    })
                                })
                                .collect(),
                        })
                        .collect::<Vec<_>>(),
                )
                .unwrap()
            }
            pub(super) fn read(t: &Table, s: &[usize], b: u32) -> (u128, Vec<u64>) {
                let roots = s.iter().map(|&id| Root::new(id)).collect::<Vec<_>>();
                let cfg = Config {
                    budget: b,
                    ..Default::default()
                };
                let now = Instant::now();
                let out = black_box(t.search(&roots, cfg).unwrap());
                let duration = now.elapsed().as_nanos();
                let mut words = Vec::new();
                for r in out {
                    words.push(r.action.unwrap() as u64);
                    words.extend(r.visits.into_iter().map(u64::from));
                    words.extend(
                        r.value
                            .into_iter()
                            .chain(r.policy_value)
                            .chain(r.improved)
                            .chain(r.qvalues.into_iter().flatten())
                            .map(f64::to_bits),
                    );
                }
                (duration, words)
            }
        }
    };
}
define!(ordinary, original);
define!(ranges, changed);

fn main() {
    for (n, a) in [(12, 5), (48, 21)] {
        let base = ordinary::build(a);
        let rows = ranges::build(a);
        for b in [2, 24] {
            for kind in 0..6 {
                let states = (0..n)
                    .map(|i| {
                        let slot = match kind {
                            0 => 0,
                            1 => i / 3,
                            2 => i % (n / 3),
                            3 => (i * i + 3 * i + 4) % (n / 2),
                            4 => i.min(n - 2),
                            _ => i,
                        };
                        (slot * 29 + 37) % 127
                    })
                    .collect::<Vec<_>>();
                let mut reference = None;
                let mut results = [vec![], vec![]];
                for it in 0..24 {
                    for which in [[0, 1], [1, 0]][it % 2] {
                        let (duration, words) = match which {
                            0 => ordinary::read(&base, &states, b),
                            _ => ranges::read(&rows, &states, b),
                        };
                        if let Some(r) = &reference {
                            assert_eq!(&words, r);
                        } else {
                            reference = Some(words);
                        }
                        if it >= 6 {
                            results[which].push(duration);
                        }
                    }
                }
                let med = results.map(|mut v| {
                    v.sort_unstable();
                    (v[8] + v[9]) as f64 / 2.
                });
                println!(
                    "{n}\t{a}\t{b}\t{kind}\t{}\t{}\t{}",
                    med[0],
                    med[1],
                    med[1] / med[0]
                );
            }
        }
    }
}
