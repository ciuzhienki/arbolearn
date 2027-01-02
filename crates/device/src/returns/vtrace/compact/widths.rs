//! Check all available lane counts against the portable encoder.

use super::*;
use std::{hint::black_box, time::Instant};

#[allow(clippy::indexing_slicing)]
fn encode<const WIDTH: usize, const LEAD: usize>(
    rows: VTraceColumns<'_>,
    out: &mut [f64],
    same: bool,
) -> bool {
    let n = out.len() / 3;
    let (r, rest) = out.split_at_mut(n);
    let (d, end) = rest.split_at_mut(n);
    let run = [r, d, end];
    match (rows.target.is_some(), rows.cuts.is_some()) {
        (false, false) => {
            rows.encode::<false, false, WIDTH, LEAD, false>(run, same, |x| *x, |x| *x)
        }
        (false, true) => rows.encode::<false, true, WIDTH, LEAD, false>(run, same, |x| *x, |x| *x),
        (true, false) => rows.encode::<true, false, WIDTH, LEAD, false>(run, same, |x| *x, |x| *x),
        (true, true) => rows.encode::<true, true, WIDTH, LEAD, false>(run, same, |x| *x, |x| *x),
    }
}

#[allow(clippy::indexing_slicing)]
fn compare(n: usize, lanes: usize, repeat: usize) {
    let samples = |k| {
        (0..n + lanes)
            .map(|i| ((i * k % 997) as f64 - 500.) / 971.)
            .collect::<Vec<_>>()
    };
    let r = samples(103);
    let v = samples(31);
    let mut d = vec![0.97; n];
    let mut target = (0..n).map(|i| (i % 53) as f64 / 52.).collect::<Vec<_>>();
    let mut behavior = (0..n)
        .map(|i| (i % 17 + 1) as f64 / 17.)
        .collect::<Vec<_>>();
    let flags = (0..n)
        .map(|i| i % 37 == 3 || i % 77 == 29)
        .collect::<Vec<_>>();
    let mut child = v[lanes..].to_vec();
    for i in 0..n {
        if flags[i] {
            child[i] = -r[i];
        }
        if i % 43 == 2 {
            d[i] = if i % 2 == 0 { -0. } else { 0. };
            child[i] = f64::NAN;
        }
    }
    target[3] = -0.;
    target[5] = f64::from_bits(1);
    behavior[5] = f64::from_bits(3);
    behavior[6] = f64::from_bits(1);
    let mut expected = vec![f64::NAN; 3 * n];
    let mut dst = vec![f64::NAN; 3 * n];
    for off in [false, true] {
        for cut in [false, true] {
            let data = VTraceColumns {
                lanes,
                rewards: &r[..n],
                discounts: &d,
                values: &v[..n],
                next_values: if cut { &child } else { &v[lanes..] },
                target: off.then_some(&target),
                behavior: off.then_some(&behavior),
                cuts: cut.then_some(&flags),
            };
            let same = !cut;
            assert!(encode::<1, 0>(data, &mut expected, same));
            let mut times: [Vec<f64>; 6] = Default::default();
            for round in 0..=repeat {
                let mut order = [0, 1, 2, 3, 4, 5];
                order.rotate_left(round % 6);
                for j in order {
                    let input = black_box(data);
                    let start = Instant::now();
                    let valid = match j {
                        0 => encode::<1, 0>(input, &mut dst, same),
                        1 => encode::<4, 0>(input, &mut dst, same),
                        2 => encode::<8, 0>(input, &mut dst, same),
                        3 => encode::<8, 8>(input, &mut dst, same),
                        4 => encode::<8, 24>(input, &mut dst, same),
                        _ => encode::<8, 64>(input, &mut dst, same),
                    };
                    let us = start.elapsed().as_secs_f64() * 1e6;
                    assert!(valid);
                    for (a, b) in dst.iter().zip(&expected) {
                        assert_eq!(a.to_bits(), b.to_bits());
                    }
                    if round > 0 {
                        times[j].push(us);
                    }
                }
            }
            if repeat != 0 {
                for (j, mut t) in times.into_iter().enumerate() {
                    t.sort_unstable_by(f64::total_cmp);
                    let median = t[repeat / 2].midpoint(t[(repeat - 1) / 2]);
                    let tail = t[(repeat * 95).div_ceil(100) - 1];
                    eprintln!(
                        "compact n={n} off={off} cut={cut} variant={j} median_us={median:.3} p95_us={tail:.3}"
                    );
                }
            }
        }
    }
}

#[test]
fn a_cancelling_reward_matches_the_single_rounding_of_the_tree() {
    // Cover intact four- and eight-lane blocks, one remainder and a
    // final transition. Every other lane uses the other interpolation base.
    const N: usize = 74;
    let v = std::array::from_fn::<_, N, _>(|i| if i % 2 == 0 { -0.27 } else { 0.63 });
    let rewards = std::array::from_fn::<_, N, _>(|i| if i % 2 == 0 { 0.63 } else { -0.27 });
    let target = std::array::from_fn::<_, N, _>(|i| if i % 2 == 0 { 0.3 } else { 0.7 });
    let columns = VTraceColumns {
        lanes: 1,
        rewards: &rewards,
        discounts: &[0.; N],
        values: &v,
        next_values: &[0.; N],
        target: Some(&target),
        behavior: Some(&[1.; N]),
        cuts: None,
    };
    let expected = [
        f64::from_bits(0xbc78_51eb_851e_b852),
        f64::from_bits(0x3c80_a3d7_0a3d_70a4),
    ];
    let mut buf = [0.; 3 * N];
    for check in [encode::<1, 0>, encode::<4, 0>, encode::<8, 0>] {
        assert!(check(columns, &mut buf, false));
        assert!(buf[..N].iter().eq(expected.iter().cycle().take(N)));
    }
    assert!(
        columns
            .run(1., 1.)
            .unwrap()
            .iter()
            .eq(expected.iter().cycle().take(N))
    );
}

#[test]
fn all_state_lanes_and_each_remainder_have_identical_bits() {
    for lanes in 1..=17 {
        compare(135 * lanes, lanes, 0);
    }
}

#[test]
#[ignore = "release timing of state validation, weighting and compaction"]
fn compare_state_packing() {
    for n in [65536, 262144] {
        compare(n, 128, 66);
    }
}
