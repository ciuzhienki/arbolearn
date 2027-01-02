//! One internal Tracking decision per row, with fresh output buffers marked by `NaN`.
use super::*;
use arbolearn_device::cuda::CudaMatrix;

#[cube]
fn decide(
    row: usize,
    params: &[u32],
    reals: &[f64],
    tree: &[u32],
    data: &[f64],
    out: &mut [u32],
    scores: &mut [f64],
    #[comptime] mode: u32,
) {
    let d = dims(params);
    let node = row + d.b;
    let action = if comptime![mode == 0] {
        original(d, row, node, tree, data, out, scores, reals, 0)
    } else if comptime![mode == 1] {
        general(d, row, node, tree, data, out, scores, reals, 0)
    } else if comptime![mode == 2] {
        observe_old(d, row, node, tree, data, out, scores, reals, 0)
    } else {
        observe_new(d, row, node, tree, data, out, scores, reals, 0)
    };
    out[row] = action as u32;
}

#[cube(launch)]
fn step(
    params: &[u32],
    reals: &[f64],
    tree: &[u32],
    data: &[f64],
    out: &mut [u32],
    scores: &mut [f64],
    #[comptime] mode: u32,
) {
    let row = ABSOLUTE_POS;
    if row < params[0] as usize {
        decide(row, params, reals, tree, data, out, scores, mode);
    }
}

struct Batch {
    params: [u32; 13],
    tree: Vec<u32>,
    data: Vec<f64>,
    scores: Vec<f64>,
    cases: Vec<&'static str>,
}

impl Batch {
    fn run(&self, mode: u32, host: bool) -> (Vec<u32>, Vec<f64>) {
        let b = self.cases.len();
        let mut out = vec![u32::MAX; self.scores.len()];
        let mut scores = self.scores.clone();
        if host {
            for row in 0..b {
                decide(
                    row,
                    &self.params,
                    &[0.; 3],
                    &self.tree,
                    &self.data,
                    &mut out,
                    &mut scores,
                    mode,
                );
            }
            return (out, scores);
        }
        let params = CudaMatrix::from_rows(1, self.params.to_vec(), 0).unwrap();
        let reals = CudaMatrix::from_rows(1, vec![0.0f64; 3], 0).unwrap();
        let tree = CudaMatrix::from_rows(1, self.tree.clone(), 0).unwrap();
        let data = CudaMatrix::from_rows(1, self.data.clone(), 0).unwrap();
        let out = CudaMatrix::from_rows(1, out, 0).unwrap();
        let scores = CudaMatrix::from_rows(1, scores, 0).unwrap();
        // SAFETY: each lane owns a distinct row in both output buffers. All inputs use device zero.
        unsafe {
            step::launch(
                out.client(),
                CubeCount::Static(1, 1, 1),
                CubeDim::new_1d(64),
                params.arg(),
                reals.arg(),
                tree.arg(),
                data.arg(),
                out.arg(),
                scores.arg(),
                mode,
            );
        }
        (out.read().unwrap(), scores.read().unwrap())
    }
}

type Move = (usize, f64, u32, f64);

fn inputs(a: usize) -> Batch {
    let x = 0.375f64.next_up();
    let y = x.next_up();
    let tiny = f64::from_bits(1);
    let mut cases: Vec<(&str, f64, Vec<Move>)> = vec![("one", 0., vec![(0, 1., 1, -0.)])];
    if a >= 2 {
        cases.push(("two", 0., vec![(0, 0.25, 2, 1.), (1, 0.75, 0, 9.)]));
    }
    if a == 32 {
        cases.extend([
            (
                "tie",
                -2.,
                vec![(0, 1. - (x + y), 1, -0.), (1, x, 0, 0.), (31, y, 0, 0.)],
            ),
            (
                "equal",
                -0.,
                vec![(0, 0.25, 1, 0.), (4, 0.375, 0, 0.), (31, 0.375, 0, 0.)],
            ),
            (
                "underflow",
                -4096.,
                vec![(2, 0.5, 1, 0.), (19, 0.25, 0, 0.), (31, 0.25, 0, 0.)],
            ),
            (
                "subnormal",
                tiny,
                vec![(0, 0.5, 1, -tiny), (1, 0.5, 1, tiny), (31, tiny, 0, 0.)],
            ),
            (
                "masked",
                0.25,
                vec![(7, 0.75, 1, -2.), (25, 0.0, 0, 0.), (31, 0.25, 0, 0.)],
            ),
            (
                "zero_prior",
                -0.,
                vec![(8, -0.0, 0, 9.), (30, 0., 0, 0.), (31, 1., 1, 1.)],
            ),
            (
                "cancel",
                0.,
                vec![(1, 0.25, 2, 1.), (18, 0.25, 1, -1.), (31, 0.5, 0, 0.)],
            ),
            (
                "large",
                1e120,
                vec![(0, 0.25, 2, -1e120), (5, 0.5, 1, 1e120), (31, 0.25, 0, 0.)],
            ),
            (
                "dense",
                0.,
                (0..32)
                    .map(|i| (i, 1. / 32., (i % 4 + 1) as u32, (i as f64 - 16.) / 8.))
                    .collect(),
            ),
            ("first", 1., vec![(0, 0.125, 0, 0.), (31, 0.875, 0, 0.)]),
            (
                "rescaled",
                f64::MAX,
                vec![(0, 0.25, 1, -f64::MAX), (31, 0.75, 0, 0.)],
            ),
        ]);
    }
    let b = cases.len();
    assert!(b <= 64);
    let n = (a + 2) * b;
    let mut t = Batch {
        params: [
            b as u32,
            a as u32,
            2,
            n as u32,
            64,
            0,
            1,
            u32::MAX,
            0,
            (a + 2) as u32,
            n as u32,
            0,
            n as u32,
        ],
        tree: vec![0; (6 + a) * n],
        data: vec![-1.; (7 + a) * n],
        scores: vec![f64::NAN; (4 + 2 * a) * b],
        cases: vec![],
    };
    for (r, (name, initial, items)) in cases.into_iter().enumerate() {
        let node = r + b;
        let player = r % 2;
        t.cases.push(name);
        t.scores[r] = if name == "rescaled" { RESCALE } else { 1. };
        t.scores[r + (3 + 2 * a) * b] = 1.;
        t.tree[node + 2 * n] = player as u32;
        t.data[node + (1 + player) * n] = initial;
        t.tree[node + 4 * n] = 1;
        let end = items.iter().map(|e| e.0 + 1).max().unwrap();
        t.tree[node + 5 * n] = support_word(a, items.len() as u32, end);
        for (slot, prior, count, q) in items {
            let child = (2 + slot) * b + r;
            t.data[node + (7 + slot) * n] = prior;
            if count > 0 || slot == 31 {
                t.tree[node + (6 + slot) * n] = child as u32;
                t.tree[child + 4 * n] = count;
                t.data[child + (5 + player) * n] = q;
            }
            t.tree[node + 4 * n] += count;
        }
    }
    t
}

pub(crate) fn check(host: bool) {
    let mut hits = 0;
    let mut total = 0;
    for width in [1, 2, 32, 33] {
        let batch = inputs(width);
        let d = dims(&batch.params);
        let results: Vec<_> = (0..4).map(|mode| batch.run(mode, host)).collect();
        for (row, name) in batch.cases.iter().enumerate() {
            let action = results[0].0[row];
            assert!(action < width as u32);
            assert!(prob(d, &batch.data, d.b + row, action as usize) >= 0.);
            match *name {
                "tie" | "first" => assert_eq!(action, 31),
                "equal" => assert_eq!(action, 4),
                _ => {}
            }
            for (out, _) in &results {
                assert_eq!(out[row], action, "action {width} {name}");
            }
            let span = action_span(d, &batch.tree, d.b + row);
            let live = |mode: usize, slot: usize| results[mode].1[row + (3 + slot) * d.b];
            // Only the mask branch writes the selected weight without filling the temporary Q plane.
            let marked =
                |mode: usize| live(mode, action as usize).is_finite() && live(mode, width).is_nan();
            let hit = marked(1);
            assert_eq!(
                hit,
                width == 32 && !matches!(*name, "first" | "rescaled"),
                "branch {width} {name}"
            );
            assert!(!marked(0));
            assert_eq!(hit, marked(3));
            let mass = results[2].1[row + d.b];
            assert_eq!(
                mass.to_bits(),
                results[3].1[row + d.b].to_bits(),
                "mass {width} {name}"
            );
            if width > 2 && *name != "first" {
                assert!(mass.is_finite() && mass > 0.);
            } else {
                assert!(mass.is_nan());
            }
            if hit {
                assert!(
                    (0..span)
                        .all(|i| live(0, width + i).is_finite() && live(1, width + i).is_nan())
                );
            }
            for i in 0..span {
                assert_eq!(
                    live(0, i).to_bits(),
                    live(2, i).to_bits(),
                    "control {name} {i}"
                );
                if live(1, i).is_finite() {
                    assert_eq!(
                        live(0, i).to_bits(),
                        live(1, i).to_bits(),
                        "weight {name} {i}"
                    );
                }
                assert_eq!(
                    live(1, i).to_bits(),
                    live(3, i).to_bits(),
                    "observed {name} {i}"
                );
            }
            hits += usize::from(hit);
            total += 1;
            println!(
                "row {width} {name} {span} {action} {} {:016x}",
                u8::from(hit),
                mass.to_bits()
            );
        }
    }
    assert_eq!((total, hits), (18, 11));
    println!("summary {total} {hits}");
}
