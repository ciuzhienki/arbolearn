//! Compare all six public fields within each backend, then count cross-backend differences.

type Fields = [Vec<u64>; 6];
const NAMES: [&str; 6] = [
    "action",
    "visits",
    "value",
    "improved",
    "policy_value",
    "qvalues",
];
const P: usize = 2;
const N: usize = 21;

fn verify(fields: &Fields, w: usize, mode: &str) {
    let visits = |row: usize| &fields[1][row * w..(row + 1) * w];
    if mode == "tie" && w == 8 {
        // The cut already chose slot 7. The other two draws must use 0 and 1.
        assert_eq!(visits(5), &[2, 2, 1, 1, 1, 1, 1, 2]);
    }
    if mode == "default" {
        // A full list starts in prior order. The first positive maximum is slot 1.
        assert_eq!(visits(1)[1], 1);
        if w >= 3 {
            assert_eq!(visits(16)[2], 0);
        }
        // Equal fallback weights restore the legal all-zero row.
        assert_eq!(visits(17).iter().sum::<u64>(), 128);
        for row in [0, 18, 19] {
            assert!(visits(row).iter().all(|&n| n == 0));
        }
    }
}

// Compare each new row with its matching original row through every field.
fn reordered(reference: &Fields, other: &Fields, indices: &[usize]) {
    for (field, copy) in reference.iter().zip(other) {
        let stride = field.len() / N;
        assert_eq!(copy.len(), stride * indices.len());
        for (&i, row) in indices.iter().zip(copy.chunks_exact(stride)) {
            assert_eq!(row, &field[i * stride..(i + 1) * stride]);
        }
    }
}

macro_rules! adapter {
    ($name:ident, $lib:ident) => {
        mod $name {
            use super::*;
            use $lib::{Columns, Config, Edge, Root, RootPolicy, Rule, State, Table, Transform};

            fn fields(c: Columns, w: usize, n: usize) -> Fields {
                assert_eq!((c.actions, c.players), (w, P));
                let real = |v: Vec<f64>, m| {
                    assert_eq!(v.len(), n * m);
                    assert!(v.iter().all(|x| x.is_finite()));
                    v.into_iter().map(f64::to_bits).collect()
                };
                assert_eq!((c.action.len(), c.visits.len()), (n, n * w));
                [
                    c.action.into_iter().map(|a| a as u64).collect(),
                    c.visits.into_iter().map(u64::from).collect(),
                    real(c.value, P),
                    real(c.improved, w),
                    real(c.policy_value, P),
                    real(c.qvalues, w * P),
                ]
            }

            pub fn run(w: usize, mode: &str, single: bool, check: bool) -> Vec<Fields> {
                assert!(check || cfg!(feature = "cuda"));
                let fixed = mode == "tie";
                let states = (0..5usize)
                    .map(|i| State {
                        player: i % P,
                        chance: mode == "chance" && i == 2,
                        value: vec![i as f64 / 16., -(i as f64) / 8.],
                        actions: (0..w)
                            .map(|a| {
                                if i == 4 || (i == 1 && a % 5 == 1) {
                                    return None;
                                }
                                let q = if fixed {
                                    f64::from(a + 1 == w)
                                } else {
                                    ((a * 3 + i * 5) % 9) as f64 / 8. - 0.5
                                };
                                Some(Edge {
                                    prior: if fixed {
                                        1.
                                    } else if (i == 1 && a % 4 == 2)
                                        || (mode == "default" && i == 2)
                                    {
                                        0.
                                    } else {
                                        1. + ((a * 7 + i) % 4) as f64
                                    },
                                    reward: vec![q, -q],
                                    discount: if fixed { 0. } else { 0.75 },
                                    child: if fixed { 4 } else { (i + a + 1) % 5 },
                                })
                            })
                            .collect(),
                    })
                    .collect::<Vec<_>>();
                let t = Table::new(&states).unwrap();
                let mut c = Config {
                    budget: 128,
                    ..Config::default()
                };
                match mode {
                    "default" | "chance" | "tie" => (),
                    "delay" => c.reconsider = true,
                    "range" => c.transform = Transform::Gumbel,
                    "interior" => c.root = Some(RootPolicy::Interior),
                    "bandit" => c.max_depth = Some(1),
                    "noise" => c.gumbel_scale = 0.5,
                    "adaptive" => c.root = None,
                    "uct" => c.rule = Rule::Uct { c: 1. },
                    "puct" => c.rule = Rule::Puct { c: 0.4, fpu: 0.2 },
                    "trace" => c.trace_decay = 0.125,
                    "cap4" => c.root = Some(RootPolicy::from_candidates(4)),
                    "cap2" => c.root = Some(RootPolicy::from_candidates(2)),
                    _ => unreachable!(),
                }
                let budgets: [usize; N] = [
                    0,
                    1,
                    w - 1,
                    w,
                    w + 1,
                    11,
                    12,
                    16,
                    23,
                    32,
                    47,
                    63,
                    64,
                    65,
                    127,
                    128,
                    128,
                    128,
                    128,
                    128,
                    128,
                ];
                let roots = budgets
                    .into_iter()
                    .enumerate()
                    .map(|(j, b)| {
                        let mut r = Root::new(match j {
                            16 => 1,
                            17 => 2,
                            18 => 4,
                            _ => 0,
                        });
                        r.budget = Some(b as u32);
                        r.seed = Some(u64::MAX - j as u64);
                        r.exclude = match j {
                            9 => (1..w).step_by(3).collect(),
                            19 => (0..w).collect(),
                            20 => (0..w - 1).collect(),
                            _ => vec![],
                        };
                        r
                    })
                    .collect::<Vec<_>>();
                // The first extra row has both holes and legal moves of zero weight.
                let mut varied = Vec::new();
                if w == 32 && matches!(mode, "cap4" | "cap2") {
                    for count in [1, 64] {
                        let indices = [16, 15, 9, 17]
                            .into_iter()
                            .cycle()
                            .take(count)
                            .collect::<Vec<usize>>();
                        let rows = indices
                            .iter()
                            .map(|&i| roots[i].clone())
                            .collect::<Vec<_>>();
                        varied.push((indices, rows));
                    }
                }
                macro_rules! test {
                    ($t:expr) => {{
                        let table = $t;
                        let host = fields(table.search_columns(&roots, c, 1).unwrap(), w, N);
                        verify(&host, w, mode);
                        for (indices, rows) in &varied {
                            let result = table.search_columns(rows, c, 1).unwrap();
                            reordered(&host, &fields(result, w, rows.len()), indices);
                        }
                        #[cfg(feature = "cuda")]
                        if !check {
                            let uploaded = table.cuda(0);
                            let mut prepared = uploaded.prepare(&roots, c).unwrap();
                            let gpu = fields(prepared.run_columns().unwrap(), w, N);
                            verify(&gpu, w, mode);
                            for (indices, rows) in &varied {
                                let result = uploaded.search_columns(rows, c).unwrap();
                                reordered(&gpu, &fields(result, w, rows.len()), indices);
                            }
                            let actions = prepared.run_actions().unwrap();
                            assert!(
                                actions
                                    .into_iter()
                                    .map(|a| a as u64)
                                    .eq(gpu[0].iter().copied())
                            );
                            assert_eq!(fields(prepared.run_columns().unwrap(), w, N), gpu);
                            return vec![host, gpu];
                        }
                        vec![host]
                    }};
                }
                if single {
                    test!(t.to_f32().unwrap())
                } else {
                    test!(t)
                }
            }
        }
    };
}
adapter!(control, arbolearn_device);
adapter!(candidate, device_variant);

fn main() {
    let mut args = std::env::args().skip(1);
    let check = match (args.next().as_deref(), args.next()) {
        (None, None) => false,
        (Some("--check"), None) => true,
        _ => panic!("expected probe [--check]"),
    };
    let mut cases = 0;
    let mut counts = [0usize; 6];
    let mut cross = [0usize; 6];
    for w in [2, 3, 4, 5, 8, 9, 16, 17, 31, 32, 33] {
        for mode in [
            "default", "tie", "noise", "trace", "adaptive", "uct", "puct", "chance", "delay",
            "range", "interior", "bandit", "cap4", "cap2",
        ] {
            for single in [false, true] {
                let old = control::run(w, mode, single, check);
                let new = candidate::run(w, mode, single, check);
                assert_eq!(old.len(), new.len());
                for i in 0..6 {
                    counts[i] += old[0][i].len();
                    for (backend, (a, b)) in old.iter().zip(&new).enumerate() {
                        assert_eq!(a[i].len(), b[i].len());
                        if let Some(j) = a[i].iter().zip(&b[i]).position(|(x, y)| x != y) {
                            panic!(
                                "{w} {mode} f32={single} backend {backend} {}[{j}] {:016x} != {:016x}",
                                NAMES[i], a[i][j], b[i][j]
                            );
                        }
                    }
                    if old.len() == 2 {
                        let changes = old[0][i]
                            .iter()
                            .zip(&old[1][i])
                            .filter(|(x, y)| x != y)
                            .count();
                        if changes > 0 {
                            println!("cross {w} {mode} f32={single} {} {changes}", NAMES[i]);
                        }
                        cross[i] += changes;
                    }
                }
                cases += 1;
            }
        }
    }
    println!(
        "arms agree on {cases} cases, {} roots. Fields {NAMES:?} totals {counts:?}",
        cases * N
    );
    if !check {
        println!("CPU vs CUDA bit differences {cross:?}");
    }
}
