//! Check the streamed and single-buffer upload paths on identical data.

use super::*;
use std::time::Instant;

#[test]
fn retries_streamed_columns_with_closed_edges_in_time_order() -> Result<(), Error> {
    let lanes = 8;
    let n = 8193 * lanes;
    let m = n - lanes;
    let r: Vec<_> = (0..n).map(|i| (i % 29) as f64 / 29.).collect();
    let mut d = vec![1.; n];
    d[7] = 0.;
    let mut q = vec![1.; m];
    q[7] = f64::NAN;
    let mut mu = vec![0.5; m];
    mu[7] = 0.;
    let mut p = vec![0.625; m];
    let pool = RootStaging::new(0, 4 << 20);
    for shared in [true, false] {
        for off in [true, false] {
            let input = TraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &r,
                q: if shared { &r[..m] } else { &q },
                target: &p,
                behavior: off.then_some(&mu),
            };
            let mut reference = input.prepare()?.into_cuda(0);
            let expected = reference.read(0.97, 0.85)?;
            for group in 1..=3 {
                let mut batch = pool.stream(input, |x| *x, group)?;
                let result = batch.read(0.97, 0.85)?;
                assert_eq!(expected.as_slice(), result.as_slice());
            }
        }
    }
    // The earlier invalid probability is encountered last by plane.
    q[m - 1] = f64::INFINITY;
    p[19] = 1.125;
    let input = TraceColumns {
        lanes,
        rewards: &r,
        discounts: &d,
        values: &r,
        q: &q,
        target: &p,
        behavior: Some(&mu),
    };
    assert!(matches!(
        pool.upload_traces(input, |x| *x),
        Err(Error::Transition { row: 19 })
    ));
    assert!(matches!(
        pool.upload_traces(
            TraceColumns {
                q: &q[..m - 1],
                ..input
            },
            |x| *x
        ),
        Err(Error::Dimensions)
    ));
    Ok(())
}

#[test]
#[ignore = "rotate the order of CUDA input uploads on full trajectories"]
fn compare_trace_transfers() -> Result<(), Error> {
    let pool = RootStaging::new(0, 64 << 20);
    for (lanes, steps) in [(8, 8192), (4, 32768), (128, 1024), (128, 2048)] {
        let n = lanes * steps;
        let m = n - lanes;
        let column = |k| {
            (0..n)
                .map(|i| (i * k % 127) as f64 / 127.)
                .collect::<Vec<_>>()
        };
        let (r, q, v, d, mu) = (
            column(3),
            column(37),
            column(19),
            vec![1.; n],
            vec![0.75; m],
        );
        for (shared, cuts) in [(false, false), (false, true), (true, false)] {
            let p: Vec<_> = (0..m)
                .map(|i| {
                    if cuts {
                        (i / lanes * 13 % 41) as f64 / 41.
                    } else {
                        1.
                    }
                })
                .collect();
            let data = TraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &v,
                q: if shared { &v[..m] } else { &q[..m] },
                target: &p,
                behavior: (!shared).then_some(mu.as_slice()),
            };
            let reference = data.prepare()?.into_cuda(0).read(0.97, 0.85)?;
            let mut times: [Vec<f64>; 4] = Default::default();
            for round in 0..=43 {
                let mut order = [0, 1, 2, 3];
                order.rotate_left(round % 4);
                for group in order {
                    let start = Instant::now();
                    let mut batch = if group == 0 {
                        pool.traces(data, |x| *x)?.upload()?
                    } else {
                        pool.stream(data, |x| *x, group)?
                    };
                    let result = batch.read(0.97, 0.85)?;
                    let ms = start.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(result.as_slice(), reference.as_slice());
                    if round > 0 {
                        times[group].push(ms);
                    }
                }
            }
            for (group, mut row) in times.into_iter().enumerate() {
                row.sort_unstable_by(f64::total_cmp);
                eprintln!(
                    "stream {lanes}x{steps} shared={shared} cuts={cuts} group={group} median={:.4} p95={:.4}",
                    row[21], row[40]
                );
            }
        }
    }
    Ok(())
}

#[test]
fn state_flags_match_dense_scans_with_and_without_segmentation() -> Result<(), Error> {
    let pool = RootStaging::new(0, 16 << 20);
    for (lanes, steps) in [(71, 77), (3, 4097), (64, 1024), (100, 2622)] {
        let n = lanes * steps;
        let mut d = vec![0.97; n];
        let v: Vec<_> = (0..n + lanes).map(|i| (i % 11) as f64 / 11.).collect();
        let mut next = v[lanes..].to_vec();
        let r: Vec<_> = (0..n).map(|i| (i % 37) as f64 / 37. - 0.5).collect();
        let p: Vec<_> = (0..n).map(|i| (i % 41 + 1) as f64 / 41.).collect();
        let mu = vec![0.37; n];
        d[2] = f64::from_bits(1);
        for cut in [false, true] {
            let cuts: Vec<_> = (0..n)
                .map(|i| cut && (i / lanes + 3 * i) % 29 == 0)
                .collect();
            for (value, &reset) in next.iter_mut().zip(&cuts) {
                if reset {
                    *value = -1.5;
                }
            }
            let states = VTraceColumns {
                lanes,
                rewards: &r,
                discounts: &d,
                values: &v[..n],
                next_values: &next,
                target: Some(&p),
                behavior: Some(&mu),
                cuts: Some(&cuts),
            };
            let mut compact = pool.state_traces(&states, None, |x| *x, |x| *x)?.upload()?;
            let mut streamed = if n > 65536 {
                pool.upload_state_traces(&states, |x| *x, |x| *x)?
            } else {
                pool.stream_state(&states, |x| *x, |x| *x, 4001, true)?
            };
            let mut reference = states.prepare()?.into_cuda(0);
            assert_eq!(compact.input_bytes(), 3 * n * size_of::<f64>());
            for (gamma, decay) in [(0.97, 0.85), (0.97, 0.85), (1., 1.), (0., 0.)] {
                for exact in [false, true] {
                    let read = |batch: &mut CudaTraceBatch| {
                        if exact {
                            batch.read_compensated(gamma, decay)
                        } else {
                            batch.read(gamma, decay)
                        }
                    };
                    let a = read(&mut compact)?;
                    let s = read(&mut streamed)?;
                    assert!(
                        s.as_slice()
                            .iter()
                            .map(|x| x.to_bits())
                            .eq(a.as_slice().iter().map(|x| x.to_bits()))
                    );
                    let b = read(&mut reference)?;
                    assert_eq!(a.as_slice().len(), b.as_slice().len());
                    assert!(
                        a.as_slice()
                            .iter()
                            .zip(b.as_slice())
                            .all(|(x, y)| x.to_bits() == y.to_bits())
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn late_mismatch_replays_all_state_blocks_before_releasing_inputs() -> Result<(), Error> {
    let lanes = 7;
    let n = lanes * 10001;
    let pool = RootStaging::new(0, 16 << 20);
    let r = vec![1.; n];
    let v = vec![0.; n];
    let mut next = v.clone();
    next[65568] = -0.;
    let states = VTraceColumns {
        lanes,
        rewards: &r,
        discounts: &r,
        values: &v,
        next_values: &next,
        target: None,
        behavior: None,
        cuts: None::<&[bool]>,
    };
    let mut uploaded = pool.upload_state_traces(&states, |x| *x, |x| *x)?;
    assert_eq!(uploaded.input_bytes(), 5 * n * size_of::<f64>());
    let reference = states.prepare()?.into_cuda(0).read(0.97, 0.85)?;
    let actual = uploaded.read(0.97, 0.85)?;
    assert_eq!(actual.as_slice(), reference.as_slice());
    let mut invalid = r.clone();
    invalid[65573] = f64::NAN;
    invalid[65599] = f64::INFINITY;
    assert!(matches!(
        pool.upload_state_traces(
            &VTraceColumns {
                rewards: &invalid,
                ..states
            },
            |x| *x,
            |x| *x
        ),
        Err(Error::Transition { row: 65573 })
    ));
    let again = uploaded.read(0.97, 0.85)?;
    assert_eq!(again.as_slice(), reference.as_slice());
    Ok(())
}

// Restore the same conditions at each timing scope. Sharing a slice
// exercises the layout fast path in addition to equal copied values.
fn state_inputs(
    lanes: usize,
    steps: usize,
    alias: bool,
    mut run: impl FnMut(VTraceColumns<'_>, bool, bool) -> Result<(), Error>,
) -> Result<(), Error> {
    let n = lanes * steps;
    let r: Vec<_> = (0..n).map(|i| (i % 29) as f64 / 29. - 0.5).collect();
    let v: Vec<_> = (0..n + lanes).map(|i| (i % 13) as f64 / 13.).collect();
    let next = v[lanes..].to_vec();
    let d = vec![1.; n];
    let pi: Vec<_> = (0..n).map(|i| ((i % 53) + 1) as f64 / 53.).collect();
    let mu = vec![0.625; n];
    let flags: Vec<_> = (0..n)
        .map(|i| (i / lanes + i % lanes).is_multiple_of(41))
        .collect();
    for (cut, off) in [(true, true), (false, false), (true, false), (false, true)] {
        let states = VTraceColumns {
            lanes,
            rewards: &r,
            discounts: &d,
            values: &v[..n],
            next_values: if cut || !alias { &next } else { &v[lanes..] },
            target: off.then_some(&pi),
            behavior: off.then_some(&mu),
            cuts: cut.then_some(&flags),
        };
        run(states, cut, off)?;
    }
    Ok(())
}

#[test]
#[ignore = "compare shared state transfers with and without an explicit mask"]
fn compare_state_transfers() -> Result<(), Error> {
    let pool = RootStaging::new(0, 64 << 20);
    for (lanes, steps) in [(8, 8192), (128, 1024), (128, 2048)] {
        state_inputs(lanes, steps, false, |states, cut, off| {
            let n = states.rewards.len();
            let reference = states.prepare()?.into_cuda(0).read(0.97, 0.85)?;
            let mut times: [[Vec<f64>; 3]; 2] = Default::default();
            for round in 0..=37 {
                for compact in [round % 2 == 0, round % 2 != 0] {
                    let start = Instant::now();
                    let input = if compact {
                        pool.state_traces(&states, None, |x| *x, |x| *x)?
                    } else {
                        let input = states.dense_with(
                            None,
                            |x| *x,
                            |x| *x,
                            |n| Column::reserve(n, Some(&pool)),
                            Column::writable,
                        )?;
                        TraceUpload {
                            device: 0,
                            lanes,
                            len: n,
                            input: Payload::Dense(input),
                        }
                    };
                    let pack = start.elapsed().as_secs_f64() * 1000.;
                    let mut gpu = input.upload()?;
                    let result = gpu.read(0.97, 0.85)?;
                    let host = start.elapsed().as_secs_f64() * 1000.;
                    let again = Instant::now();
                    let second = gpu.read(0.97, 0.85)?;
                    let ready = again.elapsed().as_secs_f64() * 1000.;
                    assert_eq!(result.as_slice(), reference.as_slice());
                    assert_eq!(second.as_slice(), reference.as_slice());
                    if round > 0 {
                        for (series, ms) in times[usize::from(compact)]
                            .iter_mut()
                            .zip([pack, host, ready])
                        {
                            series.push(ms);
                        }
                    }
                }
            }
            for (i, row) in times.into_iter().enumerate() {
                let [pack, host, ready] = row.map(|mut t| {
                    t.sort_unstable_by(f64::total_cmp);
                    t[18]
                });
                eprintln!(
                    "state_transfer {lanes}x{steps} cut={cut} off={off} compact={i} pack={pack:.4} host={host:.4} ready={ready:.4}"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "rotate checked state upload sizes and include the device result"]
fn compare_state_streams() -> Result<(), Error> {
    let pool = RootStaging::with_capacity(0, 64 << 20, 24);
    for (lanes, steps) in [(128, 2048), (128, 512), (128, 1024), (128, 256)] {
        state_inputs(lanes, steps, true, |states, cut, off| {
            let reference = states.prepare()?.into_cuda(0).read(0.97, 0.85)?;
            let mut modes = [
                (0, false),
                (32768, false),
                (65536, false),
                (32768, true),
                (65536, true),
                (131072, true),
            ]
            .map(|layout| (layout, Vec::new()));
            for round in 0..63 {
                for ((block, overlap), times) in &mut modes {
                    let t = Instant::now();
                    let mut batch = if *block == 0 {
                        pool.state_traces(&states, None, |x| *x, |x| *x)?.upload()?
                    } else {
                        pool.stream_state(&states, |x| *x, |x| *x, *block, *overlap)?
                    };
                    let actual = batch.read(0.97, 0.85)?;
                    if round >= 3 {
                        times.push(t.elapsed().as_secs_f64() * 1e3);
                    }
                    assert_eq!(actual.as_slice(), reference.as_slice());
                }
                modes.rotate_left(1);
            }
            modes.sort_by_key(|m| m.0);
            for ((block, overlap), mut times) in modes {
                times.sort_unstable_by(f64::total_cmp);
                let med = (times[29] + times[30]) * 0.5;
                let p95 = times.get(56).ok_or(Error::Dimensions)?;
                eprintln!(
                    "stream steps={steps} cut={cut} off={off} block={block} overlap={overlap} median={med:.4} p95={p95:.4}"
                );
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
#[ignore = "rotate direct and pinned state transfers at small widths"]
fn compare_small_state_uploads() -> Result<(), Error> {
    let pool = RootStaging::new(0, 16 << 20);
    for (lanes, steps) in [(64, 64), (64, 128), (128, 128), (128, 256)] {
        state_inputs(lanes, steps, true, |states, cut, off| {
            for centered in [None, Some(0.97)] {
                let gamma = if centered.is_some() { 1. } else { 0.97 };
                let direct = || match centered {
                    None => states.prepare(),
                    Some(g) => states.advantage_edges(g),
                };
                let reference = direct()?.into_cuda(0).read(gamma, 0.85)?;
                let mut durations: [Vec<f64>; 2] = Default::default();
                for round in 0..102 {
                    for staged in [round % 2 == 0, round % 2 != 0] {
                        let start = Instant::now();
                        let mut batch = if staged {
                            pool.state_traces(&states, centered, |x| *x, |x| *x)?
                                .upload()?
                        } else {
                            direct()?.into_cuda(0)
                        };
                        let actual = batch.read(gamma, 0.85)?;
                        if round >= 6 {
                            durations[usize::from(staged)]
                                .push(start.elapsed().as_secs_f64() * 1000.);
                        }
                        assert_eq!(actual.as_slice(), reference.as_slice());
                    }
                }
                let advantage = centered.is_some();
                for (stage, mut times) in durations.into_iter().enumerate() {
                    times.sort_unstable_by(f64::total_cmp);
                    let med = 0.5 * (times[47] + times[48]);
                    let p95 = times[91];
                    eprintln!(
                        "small n={} cut={cut} off={off} advantage={advantage} stage={stage} median={med:.4} p95={p95:.4}",
                        lanes * steps
                    );
                }
            }
            Ok(())
        })?;
    }
    Ok(())
}

#[path = "profile.rs"]
mod profile;
