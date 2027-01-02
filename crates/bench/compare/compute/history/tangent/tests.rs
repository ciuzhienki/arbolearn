use crate::model::{DEEP, Point, SHALLOW, Weights, initial, norm};
use crate::optimizer::{ADAM, CELLS, Fit, K, UM, direction, split};
use crate::tape::{Order, permutation};
use crate::task::{Sample, TRAIN, Task};
use std::array;

fn derivatives<const N: usize>() {
    let w = initial::<N>(87);
    let v = initial::<N>(99);
    let eps = 1e-6;
    let shifted = |x: f64| -> Weights<N> { array::from_fn(|i| w[i] + x * v[i]) };
    for i in [2, 9, 27, 31, 50] {
        let y = Point::new(&w, i);
        let high = Point::new(&shifted(eps), i);
        let low = Point::new(&shifted(-eps), i);
        let actual = y.tangent(&w, &v);
        for (a, z) in actual.iter().enumerate() {
            let expected = (high.q[a] - low.q[a]) / (2. * eps);
            assert!((expected - z).abs() < 1e-8);
            let mut g = [0.; N];
            let mut row = [0.; 3];
            row[a] = 1.;
            y.add(&w, row, &mut g);
            assert!((norm(&g) - y.row_norm2(&w, a)).abs() < 1e-12);
            let dot = g.iter().zip(v).fold(0., |s, (a, b)| s + a * b);
            assert!((expected - dot).abs() < 1e-8);
        }
    }
}

#[test]
fn both_networks_match_directional_differences_and_row_norms() {
    derivatives::<SHALLOW>();
    derivatives::<DEEP>();
}

#[test]
fn both_steps_fully_fit_three_orthogonal_linear_rows() {
    let m = [0.; SHALLOW];
    let batch = [[1., 2., -3.].map(|reward| Sample { reward, next: None }); TRAIN];
    for code in [UM, K] {
        let mut fit = Fit::new(m, code);
        let (rate, _) = fit.advance(&batch, &[0, 1, 2]);
        assert!((rate - 3.).abs() < 1e-13);
        assert_eq!(Point::new(&fit.m, 0).q, [1., 2., -3.]);
    }
}

#[test]
fn a_single_linear_projection_can_converge_to_the_wrong_action() {
    let mut weight = 0.;
    let mut sum = 0.;
    for x in [0.5, 1.] {
        let g: f64 = (weight * x - 0.5) * x;
        let c = (x * g).powi(2);
        weight -= g * g / c * g;
        sum += weight;
    }
    let safety = 0.65;
    assert_eq!(sum / 2., 0.75);
    let least_squares = (0.5 * 0.5 + 0.5) / (0.25 + 1.);
    assert!(sum / 2. > safety && least_squares < safety);
}

#[test]
fn rate_and_direction_terms_reconstruct_the_group_difference() {
    let m = initial::<SHALLOW>(91);
    let b = Task::Dispatch.batch(23, 0);
    let all: Order = array::from_fn(|i| i);
    let order = permutation(318, 0);
    let x = split(&m, &b, &all, &order);
    assert!(x[0] > 0. && x[1] > 0. && x[2] > 0.);
    let (g, rate, _) = direction(&m, None, UM, &b, &all);
    assert_eq!(rate, x[4]);
    for key in order.as_chunks::<15>().0 {
        let (h, r, _) = direction(&m, None, UM, &b, key);
        assert!(norm(&h) > 0. && r > 0.);
    }
    assert!(norm(&g) > 0.);
}

// Test-only little-endian record binds task, model, cursor, and all three stream keys.
fn save<const N: usize>(fit: &Fit<N>, keys: [u64; 3], small: bool) -> Vec<u8> {
    let mut bytes = Vec::new();
    let header = [
        1_u64,
        N as u64,
        fit.code as u64,
        u64::from(small),
        fit.count as u64,
    ];
    for n in header.into_iter().chain(keys) {
        bytes.extend(n.to_le_bytes());
    }
    let mut put = |values: &[f64]| {
        for x in values {
            bytes.extend(x.to_le_bytes());
        }
    };
    put(&fit.m);
    put(&fit.sum);
    if let Some(adam) = &fit.adam {
        put(&adam.first);
        put(&adam.second);
    }
    if let Some(q) = &fit.frozen {
        for row in q.iter() {
            put(row);
        }
    }
    bytes
}

fn restore<const N: usize>(
    data: &[u8],
    keys: [u64; 3],
    small: bool,
    code: usize,
) -> Option<Fit<N>> {
    let mut words = data
        .as_chunks::<8>()
        .0
        .iter()
        .map(|v| u64::from_le_bytes(*v));
    if !data.len().is_multiple_of(8)
        || words.next()? != 1
        || words.next()? != N as u64
        || words.next()? != code as u64
        || words.next()? != u64::from(small)
    {
        return None;
    }
    let count = usize::try_from(words.next()?).ok()?;
    if count > 768 * if small { 6 } else { 1 } {
        return None;
    }
    for k in keys {
        if words.next()? != k {
            return None;
        }
    }
    let mut fit = Fit::new([0.; N], code);
    fit.count = count;
    let mut get = |dest: &mut [f64]| {
        for x in dest {
            *x = f64::from_bits(words.next()?);
            if !x.is_finite() {
                return None;
            }
        }
        Some(())
    };
    get(&mut fit.m)?;
    get(&mut fit.sum)?;
    if let Some(adam) = &mut fit.adam {
        get(&mut adam.first)?;
        get(&mut adam.second)?;
        if adam.second.iter().any(|x| *x < 0.) {
            return None;
        }
    }
    if let Some(q) = &mut fit.frozen {
        for row in q.iter_mut() {
            get(row)?;
        }
    }
    words.next().is_none().then_some(fit)
}

fn resume<const N: usize>(small: bool) {
    let keys = [123, 456, 789];
    let all: Order = array::from_fn(|i| i);
    let advance = |f: &mut Fit<N>| {
        let pass = if small { f.count / 6 } else { f.count };
        let b = Task::Reserve.batch(keys[1], pass);
        let order = permutation(keys[2], pass);
        let start = f.count % 6 * 15;
        let group = if small {
            &order[start..start + 15]
        } else {
            &all[..]
        };
        f.advance(&b, group);
        f.add();
        let mut sorted = order;
        sorted.sort_unstable();
        assert_eq!(sorted, all);
    };
    for code in [UM, K, ADAM, ADAM + 12] {
        let mut x = Fit::new(initial(keys[0]), code);
        let mut y = x.clone();
        for t in 1..=45 {
            advance(&mut x);
            advance(&mut y);
            if [13, 19, 30].contains(&t) {
                let bytes = save(&x, keys, small);
                assert!(restore::<N>(&bytes[..bytes.len() - 1], keys, small, code).is_none());
                assert!(restore::<N>(&bytes, [123, 456, 790], small, code).is_none());
                assert!(restore::<N>(&bytes, keys, !small, code).is_none());
                assert!(restore::<N>(&bytes, keys, small, code + 1).is_none());
                x = restore(&bytes, keys, small, code).unwrap();
            }
            assert_eq!(x, y);
            assert_eq!(x.mean(), y.mean());
        }
    }
}

#[test]
fn interrupted_updates_reproduce_sums_moments_and_multiple_target_refreshes() {
    resume::<SHALLOW>(false);
    resume::<SHALLOW>(true);
    resume::<DEEP>(false);
}

#[test]
fn replay_is_deterministic_and_bound_to_the_sampling_stream() {
    let row = |seed: u64| crate::trial(&format!("dispatch 91 {seed} 439 main:0@96"));
    let body = |source: String| {
        source
            .lines()
            .filter(|x| x.starts_with("Q "))
            .map(|line| line.split_ascii_whitespace().last().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    assert_eq!(body(row(93)), body(row(93)));
    assert_ne!(body(row(93)), body(row(94)));
    assert_eq!(permutation(7, 0).len(), CELLS);
}

#[test]
fn correlated_rows_can_stop_the_normalized_direction_without_stopping_the_clock() {
    let mut m = [0.; SHALLOW];
    // Two pre-activations 10 and 100 with a shared action and zero outgoing weight.
    m[0] = 45.;
    m[96] = 55.;
    let mut batch = [[Sample {
        reward: -1.,
        next: None,
    }; 3]; TRAIN];
    batch[24][0].reward = 1.;
    let mut fit = Fit::new(m, K);
    let keys = [0, 24 * 3];
    let (rate, blocked) = fit.advance(&batch, &keys);
    assert!(blocked);
    fit.add();
    assert_eq!(rate, 0.);
    assert_eq!(fit.mean(), m);
    assert_eq!(fit.count, 1);
    assert!(Fit::new(m, UM).advance(&batch, &keys).0 > 0.);
}
