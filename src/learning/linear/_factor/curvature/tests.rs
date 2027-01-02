use super::*;
use std::{hint::black_box, time::Instant};

fn row<const N: usize>(i: usize) -> [f64; N] {
    let mut seed = i as u32 + 117;
    std::array::from_fn(|_| {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        f64::from(seed) * (2. / f64::from(u32::MAX)) - 1.
    })
}

fn compare<const N: usize>(data: &[[f64; N]], penalty: f64) -> Result<(), Error> {
    let mut givens = Factor::regularized(penalty)?;
    let mut block = Curvature::new(givens.clone(), ROWS);
    for &input in data {
        givens.add(input, [0.])?;
        block.add(input)?;
    }
    let rhs = row(917);
    let want = givens.solve_gram(rhs)?;
    let got = block.solve_gram(rhs)?;
    for ([x], [y]) in got.weights.iter().zip(want.weights.iter()) {
        assert!((x - y).abs() <= 1e-9 * (1. + y.abs()), "{x} != {y}");
    }
    Ok(())
}

#[test]
fn partial_and_full_panels_preserve_regularized_solutions() -> Result<(), Error> {
    let data = (0..160).map(row::<13>).collect::<Vec<_>>();
    for n in [0, 1, ROWS - 1, ROWS, ROWS + 1, 2 * ROWS, 2 * ROWS + 7, 160] {
        compare(&data[..n], 0.25)?;
        compare(&data[..n], 1e-4)?;
        compare(&[[0.; 8]; 160][..n], 1e-8)?;
        compare(&[[1., 1., 2., 0.]; 160][..n], 0.1)?;
    }
    Ok(())
}

#[test]
fn extreme_or_invalid_rows_can_follow_a_partial_panel() -> Result<(), Error> {
    let mut data = (0..(ROWS * 3)).map(row::<8>).collect::<Vec<_>>();
    for x in [1e-260, 1e145] {
        data[ROWS + 3][3] = x;
        compare(&data, 0.5)?;
    }
    let mut panel = Curvature::<5>::new(Factor::regularized(1.)?, ROWS);
    panel.add(row(23))?;
    assert_eq!(panel.add([f64::INFINITY; 5]), Err(Error::NonFinite));
    assert!((length(&[1e-230; ROWS]) / 1e-230 - (ROWS as f64).sqrt()).abs() < 1e-14);
    Ok(())
}

#[test]
fn contrasts_and_multiple_responses_match_sequential_rotations() -> Result<(), Error> {
    for len in [1, ROWS - 1, ROWS, ROWS + 5, ROWS * 3, ROWS * 4 + 1] {
        let data = (0..len)
            .map(|i| {
                let mut x = row::<7>(i);
                x[2] = x[0];
                x[4] = 0.;
                (x, row::<3>(i + 3))
            })
            .collect::<Vec<_>>();
        let mut direct = Factor::regularized(0.125)?;
        for &(x, y) in &data {
            direct.add(x, y)?;
        }
        let expected = direct.solve()?;
        let actual = Linear::fit(data.iter().copied(), 0.125)?;
        for (a, b) in actual
            .weights
            .iter()
            .flatten()
            .zip(expected.weights.iter().flatten())
        {
            assert!((a - b).abs() < 2e-12, "{a} vs {b}");
        }
        // The iterator has no useful upper bound. Contrasts can cross a panel.
        let roots = data.chunks(6);
        if len > 1 {
            let fit = Linear::fit_advantages(roots.clone(), 0.125)?;
            let mut direct = Factor::regularized(0.125)?;
            for group in roots {
                for ((x, y), (u, v)) in group
                    .iter()
                    .enumerate()
                    .flat_map(|(i, a)| group[..i].iter().map(move |b| (a, b)))
                {
                    let n = group.len() as f64;
                    direct.add(
                        std::array::from_fn(|i| (x[i] - u[i]) / n),
                        std::array::from_fn(|i| (y[i] - v[i]) / n),
                    )?;
                }
            }
            let expected: Linear<7, 3> = direct.solve()?;
            for (x, _) in &data {
                for (a, b) in fit.predict(*x).into_iter().zip(expected.predict(*x)) {
                    assert!((a - b).abs() < 1e-12);
                }
            }
        }
    }
    Ok(())
}

#[test]
fn fit_handles_unregularized_guard_panels_and_extreme_responses() -> Result<(), Error> {
    let mut data = Vec::new();
    for i in 0..(ROWS * 2 + 1) {
        let x = [1., 1., 0., 0.];
        let u = [1., 1., 1., 0.];
        data.push((x, [0., 0.], true));
        data.push((u, [1., -1.], false));
        if i == 0 {
            data.push(([0.; 4], [0.; 2], true));
        }
    }
    let model = Linear::fit_guarded(&data, 0.125)?;
    assert_eq!(model.predict([1., 1., 0., 0.]), [0.; 2]);
    let [a, b] = model.predict([0., 0., 1., 0.]);
    assert!(a > 0.99 && b < -0.99);
    let mut fit = LeastSquares::new(Factor::regularized(0.25)?, ROWS);
    for i in 0..(ROWS + 11) {
        fit.add(row::<5>(i), row::<2>(i + 9))?;
    }
    fit.add([0.; 5], [1e-210, 1e151])?;
    assert!(fit.columns.is_empty());
    assert_eq!(fit.add([0.; 5], [f64::NAN, 0.]), Err(Error::NonFinite));
    Ok(())
}

fn profile<const N: usize, const M: usize>() -> Result<(), Error> {
    const COUNT: usize = 65_536;
    let data = (0..COUNT).map(row::<N>).collect::<Vec<_>>();
    let mut logs = [Vec::new(), Vec::new()];
    for round in 0..10 {
        for order in 0..2 {
            let blocked = (round + order) % 2;
            let start = Instant::now();
            if M == 0 {
                let mut factor = Curvature::new(Factor::regularized(1.)?, blocked * COUNT);
                for &x in black_box(&data) {
                    factor.add(x)?;
                }
                black_box(factor.solve_gram([1.; N])?);
            } else {
                let mut factor = LeastSquares::new(Factor::regularized(1.)?, blocked * COUNT);
                for &x in black_box(&data) {
                    factor.add(x, std::array::from_fn::<_, M, _>(|j| x[j % N]))?;
                }
                black_box(factor.finish()?.solve()?);
            }
            if round != 0 {
                logs[blocked].push(start.elapsed().as_secs_f64() * 1e3);
            }
        }
    }
    let [single, blocked] = logs.map(|mut sample| {
        sample.sort_by(f64::total_cmp);
        sample[sample.len() / 2]
    });
    println!(
        "rows={COUNT} features={N} outputs={M} givens_ms={single:.3} blocked_ms={blocked:.3} ratio={:.2}",
        single / blocked
    );
    Ok(())
}

#[test]
#[ignore = "release timing on an idle CPU"]
fn profile_curvature() -> Result<(), Error> {
    profile::<4, 0>()?;
    profile::<7, 0>()?;
    profile::<13, 0>()?;
    profile::<23, 0>()?;
    profile::<27, 0>()?;
    profile::<7, 2>()?;
    profile::<23, 1>()?;
    profile::<27, 1>()
}
