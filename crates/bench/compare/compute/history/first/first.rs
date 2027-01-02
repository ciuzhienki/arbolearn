// Test entry point appended to the unchanged linear worker in a scratch build.
type Coefficients = [[[f64; WIDTH]; ACTIONS]; 2];

fn regress(counts: &Counts, z: &Features) -> Coefficients {
    std::array::from_fn(|live| {
        std::array::from_fn(|a| {
            let mut gram: Matrix<WIDTH> =
                std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1. } else { 0. }));
            let mut rhs = [0.; WIDTH];
            for (i, row) in z.iter().enumerate() {
                if live == 1 && i % 6 >= 4 {
                    continue;
                }
                let [n, pay, ones] = counts[i][a];
                let y = if live == 1 {
                    f64::from(ones)
                } else {
                    f64::from(pay) / 100.
                };
                for (k, &u) in row.iter().enumerate() {
                    rhs[k] += u * y;
                    for (j, &v) in row.iter().enumerate() {
                        gram[k][j] += u * v * f64::from(n);
                    }
                }
            }
            Lu::new(gram).unwrap().solve(rhs).unwrap().0
        })
    })
}

fn interpolate<const N: usize>(
    x: &[f64; 5],
    u: f64,
    get: impl Fn(usize) -> Option<[f64; N]>,
) -> [f64; N] {
    let lo = (0..5).rev().find(|&i| x[i] <= u && get(i).is_some());
    let hi = (0..5).find(|&i| x[i] >= u && get(i).is_some());
    match (lo, hi) {
        (Some(i), Some(j)) if i != j => {
            let f = (u - x[i]) / (x[j] - x[i]);
            let l = get(i).unwrap();
            let r = get(j).unwrap();
            std::array::from_fn(|a| (1. - f) * l[a] + f * r[a])
        }
        (Some(i), _) | (_, Some(i)) => get(i).unwrap(),
        _ => panic!("no donor"),
    }
}

struct Deployment<'a> {
    x: [f64; 5],
    counts: &'a Counts,
    fqi: [f64; DIM],
    linear: Coefficients,
    local: Values,
    poly: Values,
    pooled: Values,
}

impl Deployment<'_> {
    fn query(&self, u: f64) -> [[[f64; 3]; 6]; 6] {
        let mut q = [[[0.; 3]; 6]; 6];
        for h in (0..6).rev() {
            let s = if h % 2 == 0 { -1. } else { 1. };
            let t = (h / 2) as f64 - 1.;
            let z = [1., u, s, t, u * s, u * t];
            q[1][h] = interpolate(&self.x, u, |i| Some(self.local[6 * i + h]));
            q[4][h] = self.pooled[h];
            for a in 0..3 {
                q[0][h][a] = dot(&z, &self.fqi[a * WIDTH..(a + 1) * WIDTH]);
                // Recover the original quadratic from three distinct fitted nodes.
                for (i, j, k) in [(0, 2, 4), (2, 0, 4), (4, 0, 2)] {
                    q[3][h][a] += self.poly[6 * i + h][a] * (u - self.x[j]) * (u - self.x[k])
                        / ((self.x[i] - self.x[j]) * (self.x[i] - self.x[k]));
                }
                let local = interpolate(&self.x, u, |i| {
                    let [n, r, y] = self.counts[6 * i + h][a].map(f64::from);
                    (n > 0.).then(|| [r / (100. * n), y / n])
                });
                let linear = [
                    dot(&z, &self.linear[0][a]),
                    dot(&z, &self.linear[1][a]).clamp(0., 1.),
                ];
                for (m, [r, p]) in [(2, local), (5, linear)] {
                    let j = h - h % 2 + 2;
                    q[m][h][a] = r + if h < 4 {
                        GAMMA * ((1. - p) * peak(q[m][j]) + p * peak(q[m][j + 1]))
                    } else {
                        0.
                    };
                }
            }
        }
        q
    }
}

fn first_fit(x: [f64; 5], counts: Counts) {
    let stats = Stats::build(&x, &counts);
    let mut fit = Fit::default();
    fit.train(&stats, false).unwrap();
    let local = empirical(&counts, &x, false);
    let model = Deployment {
        x,
        counts: &counts,
        fqi: *fit.weights.last().unwrap(),
        linear: regress(&counts, &stats.z),
        local,
        poly: quadratic(&x, &local),
        pooled: empirical(&counts, &x, true),
    };
    // Supply new coordinates only after all six trained objects are fixed.
    let values = std::array::from_fn::<_, 8, _>(|k| model.query((2 * k + 1) as f64 / 8. - 1.));
    assert!(
        values
            .iter()
            .flatten()
            .flatten()
            .flatten()
            .all(|v| v.is_finite())
    );
    println!(
        "first {{\"status\":\"ok\",\"weights\":{:?},\"moves\":{:?},\"checks\":{:?},\"linear\":{:?},\"values\":{:?}}}",
        fit.weights, fit.moves, fit.checks, model.linear, values
    );
}

#[test]
fn first_policy() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    assert!(!input.is_empty());
    let mut raw = input.as_slice();
    while !raw.is_empty() {
        let anchors: [u8; 5] = raw[..5].try_into().unwrap();
        assert!(matches!(anchors, [0, 1, 2, 6, 8] | [0, 2, 6, 7, 8]));
        raw = &raw[5..];
        let mut counts = [[[0; 3]; 3]; 30];
        for cell in counts.iter_mut().flatten().flatten() {
            *cell = i32::from_le_bytes(raw[..4].try_into().unwrap());
            raw = &raw[4..];
        }
        for (i, row) in counts.iter().enumerate() {
            assert_eq!(row.iter().map(|cell| cell[0]).sum::<i32>(), 256);
            for &[n, _, y] in row {
                assert!(n >= 0 && (0..=n).contains(&y) && (i % 6 < 4 || y == 0));
            }
        }
        first_fit(anchors.map(|j| f64::from(j) / 4. - 1.), counts);
    }
}
