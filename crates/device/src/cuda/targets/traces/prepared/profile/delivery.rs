//! Exercise the event handoff with simultaneous producers and consumers.
use super::*;

#[test]
fn snapshots_pass_between_streams_after_the_producer_reuses_its_columns() -> Result<(), Error> {
    let rules = [
        Rule::Argmax,
        Rule::Visits,
        Rule::GREEDY,
        Rule::Boltzmann(0.5),
    ];
    let mut reference = pair(173, 61)?;
    let expected = rules
        .iter()
        .map(|&rule| reference.run(rule))
        .collect::<Result<Vec<_>, _>>()?;
    std::thread::scope(|scope| {
        let mut consumers = Vec::new();
        for offset in 0..3 {
            let producer = scope.spawn(move || {
                let mut b = pair(173, 61)?;
                let mut ordered = rules;
                ordered.rotate_left(offset);
                let first = b.prepare(ordered[0])?;
                let mut next = b.prepare_many(&ordered[1..])?;
                next.insert(0, first);
                drop(b.prepare(Rule::Visits)?);
                next.rotate_right(offset);
                Ok::<_, Error>(next)
            });
            let expected = &expected;
            consumers.push(scope.spawn(move || {
                for (frozen, want) in producer.join().unwrap()?.into_iter().zip(expected) {
                    let got = frozen.read()?;
                    assert_eq!(got.policy.as_slice(), want.policy);
                    assert_eq!(got.value.as_slice(), want.value);
                }
                Ok::<_, Error>(())
            }));
        }
        for consumer in consumers {
            consumer.join().unwrap()?;
        }
        Ok(())
    })
}

#[test]
fn an_inline_callback_can_finish_before_the_wait_starts() -> Result<(), Error> {
    let mut batch = pair(86, 31)?;
    let client = batch.client.clone();
    let expected = batch.run(Rule::Visits)?;
    let snapshot = client
        .exclusive(|| batch.prepare(Rule::Visits))
        .map_err(|e| Error::Device(e.to_string()))??;
    let got = client
        .exclusive(|| snapshot.read())
        .map_err(|e| Error::Device(e.to_string()))??;
    assert_eq!(got.policy.as_slice(), expected.policy);
    assert_eq!(got.value.as_slice(), expected.value);
    Ok(())
}

#[test]
#[ignore = "compare a synchronous host read to handing the transfer to the caller"]
fn profile_download_gaps() -> Result<(), Error> {
    const REPEATS: usize = 61;
    for (rows, width) in [(2048, 31), (4096, 64)] {
        for rule in [Rule::Visits, Rule::Argmax] {
            let mut batch = pair(rows, width)?;
            let expected = batch.run(rule)?;
            let mut results = Vec::new();
            for handoff in [false, true] {
                for gap in [0, 2000] {
                    results.push((handoff, gap, Vec::with_capacity(REPEATS)));
                }
            }
            for round in 0..3 + REPEATS {
                results.rotate_left(1 + round % 3);
                for (handoff, gap, times) in &mut results {
                    let _ = batch.prepare(rule)?;
                    if *gap > 0 {
                        std::thread::sleep(std::time::Duration::from_micros(*gap));
                    }
                    let start = Instant::now();
                    batch.launch(rule, false)?;
                    let handles = vec![batch.value.handle.clone()];
                    let columns = if *handoff {
                        fence::read(&batch.client, handles)?
                    } else {
                        batch
                            .client
                            .read(handles)
                            .map_err(|e| Error::Device(e.to_string()))?
                    };
                    let elapsed = start.elapsed().as_secs_f64();
                    let actual: &[f64] = bytemuck::cast_slice(&columns[0]);
                    assert_eq!(actual, expected.value);
                    if round >= 3 {
                        times.push(elapsed * 1e6);
                    }
                }
            }
            for (handoff, gap, mut times) in results {
                times.sort_by(f64::total_cmp);
                println!(
                    "read_gap={gap} rows={rows} width={width} {rule:?} handoff={handoff} median_us={:.2} p95_us={:.2}",
                    times[REPEATS / 2],
                    times[REPEATS * 95 / 100]
                );
            }
        }
    }
    Ok(())
}
