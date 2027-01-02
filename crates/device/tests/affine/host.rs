//! Check the complete tree while varying inference schedules.
use super::*;

fn fixture(d: usize, a: usize, terminal: bool) -> Recurrent<Affine> {
    let n = d + 1;
    let values = |len| {
        (0..len)
            .map(|i| ((i * 73 + 17) % 101) as f64 / (81. * d as f64) - 0.6 / d as f64)
            .collect::<Vec<_>>()
    };
    let states = values(d * 17);
    let mut discount = vec![0.9375; a];
    if terminal {
        discount[0] = 0.;
    }
    Recurrent::from_affine(
        &states.chunks_exact(d).collect::<Vec<_>>(),
        &values(a * n * n),
        &discount,
        &values(n * (a + 1)),
    )
    .unwrap()
}

#[test]
fn large_matrix_remainders_keep_the_same_rounding() {
    for d in [192, 193, 194, 195, 387] {
        let tree = fixture(d, 1, false);
        let roots: Vec<_> = (0..7).map(Root::new).collect();
        let cfg = Config {
            budget: 2,
            search_single_action: true,
            ..Config::default()
        };
        let expected = fixture(d, 1, false)
            .with_host_batch(false)
            .search(&roots, cfg)
            .unwrap();
        assert_eq!(tree.search(&roots, cfg).unwrap(), expected);
        assert_eq!(
            tree.with_host_batch(true).search(&roots, cfg).unwrap(),
            expected
        );
    }
}

#[test]
fn automatic_schedule_matches_inline_across_partial_blocks_and_repeated_states() {
    let d = 65;
    let roots: Vec<_> = (0..73).map(|k| Root::new(k % 17)).collect();
    let cfg = Config {
        budget: 5,
        ..Config::default()
    };
    let auto = fixture(d, 4, false);
    let serial = fixture(d, 4, false).with_host_batch(false);
    let expected = serial.search(&roots, cfg).unwrap();
    for n in [1, 2, 5] {
        assert_eq!(auto.search_parallel(&roots, cfg, n).unwrap(), expected);
    }
}

#[test]
fn batched_rows_group_by_original_action_and_preserve_dot_products() {
    for (d, a) in [(1, 2), (7, 1), (8, 3), (17, 5), (33, 4), (64, 33), (131, 2)] {
        let roots: Vec<_> = (0..73)
            .map(|i| {
                let mut r = Root::new(i % 17);
                if a > 1 && i % 5 == 3 {
                    r.exclude.push(i % a);
                }
                r.budget = Some(1 + (i % 13) as u32);
                r
            })
            .collect();
        let cfg = Config {
            budget: 13,
            max_depth: Some(4),
            search_single_action: true,
            ..Config::default()
        };
        for terminal in [false, true] {
            let model = fixture(d, a, terminal);
            let expected = fixture(d, a, terminal)
                .with_host_batch(false)
                .search(&roots, cfg)
                .unwrap();
            assert_eq!(model.search(&roots, cfg).unwrap(), expected);
            let grouped = model.with_host_batch(true);
            assert_eq!(grouped.search_parallel(&roots, cfg, 2).unwrap(), expected);
            let smaller = grouped.into_f32().unwrap();
            assert_eq!(
                smaller.search(&roots, cfg).unwrap(),
                smaller.with_host_batch(false).search(&roots, cfg).unwrap()
            );
        }
    }
}

#[test]
#[ignore = "measure CPU schedules after warmup in release builds"]
fn compare_affine_host_schedules() {
    use std::time::Instant;
    let roots: Vec<_> = (0..128).map(|i| Root::new(i % 17)).collect();
    let cfg = Config {
        budget: 16,
        ..Config::default()
    };
    for d in [16, 32, 64, 128, 256, 512] {
        let models = [false, true].map(|grouped| fixture(d, 4, false).with_host_batch(grouped));
        let expected = models[0].search(&roots, cfg).unwrap();
        assert_eq!(models[1].search(&roots, cfg).unwrap(), expected);
        let mut elapsed = [Vec::new(), Vec::new()];
        for rep in 0..35 {
            for i in [rep % 2, 1 - rep % 2] {
                let now = Instant::now();
                let found = models[i].search(&roots, cfg).unwrap();
                elapsed[i].push(now.elapsed().as_secs_f64() * 1000.);
                assert_eq!(found, expected);
            }
        }
        let timing = elapsed.map(|mut t| {
            t.sort_by(f64::total_cmp);
            (t[t.len() / 2], t[t.len() * 95 / 100])
        });
        println!(
            "width={d} roots=128 visits=16 scalar_ms={:?} batch_ms={:?}",
            timing[0], timing[1]
        );
    }
}

#[test]
#[ignore = "locate the host batch crossover on a single core"]
fn host_batch_crossover() {
    use std::time::Instant;
    let cfg = Config {
        budget: 16,
        max_depth: Some(4),
        search_single_action: true,
        ..Config::default()
    };
    for d in [64, 128, 256, 512] {
        for a in [1, 2, 4, 8, 16] {
            let models = [false, true].map(|grouped| fixture(d, a, false).with_host_batch(grouped));
            for rows in [1, 3, 8, 16, 32] {
                let roots: Vec<_> = (0..rows).map(|i| Root::new(i % 17)).collect();
                let expected = models[0].search(&roots, cfg).unwrap();
                assert_eq!(models[1].search(&roots, cfg).unwrap(), expected);
                let mut ms = [Vec::new(), Vec::new()];
                let reps = if d < 256 { 69 } else { 27 };
                for rep in 0..reps {
                    for i in [rep % 2, 1 - rep % 2] {
                        let t = Instant::now();
                        let result = models[i].search(&roots, cfg).unwrap();
                        ms[i].push(t.elapsed().as_secs_f64() * 1000.);
                        assert_eq!(result, expected);
                    }
                }
                let pairs = ms.map(|mut t| {
                    t.sort_by(f64::total_cmp);
                    (t[t.len() / 2], t[t.len() * 95 / 100])
                });
                let [(s, sp), (b, bp)] = pairs;
                println!(
                    "cross d={d} a={a} rows={rows} runs={reps} inline={s:.6} batch={b:.6} inline95={sp:.6} batch95={bp:.6}"
                );
            }
        }
    }
}
