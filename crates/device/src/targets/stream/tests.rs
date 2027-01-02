use super::*;
use std::rc::Rc;

fn spec(workers: usize) -> RootStream {
    RootStream {
        actions: 33,
        rows: 67,
        block_rows: 5,
        workers,
        rule: Rule::Visits,
    }
}

fn fill(rows: Range<usize>, block: &mut RootBlock) -> Result<(), Error> {
    assert!(
        block.scores.is_empty()
            && block.critic.is_empty()
            && block.visits.is_empty()
            && block.eligible.is_empty()
    );
    for i in rows {
        for j in 0..33 {
            block.scores.push(((i + j) % 11) as f64);
            block.critic.push((33 * i + j) as f64);
            block.visits.push((i + j) as u32);
            block.eligible.push(j % 3 != 1);
        }
    }
    Ok(())
}

#[test]
fn owner_thread_reads_once_per_block_and_both_outputs_match_dense_rows() {
    let mut all = RootBlock::default();
    fill(0..67, &mut all).unwrap();
    for rule in [
        Rule::Visits,
        Rule::Argmax,
        Rule::GREEDY,
        Rule::Elite(6),
        Rule::Boltzmann(2.),
        Rule::EpsilonGreedy(0.2),
    ] {
        let expected = RootReadout {
            actions: 33,
            scores: &all.scores,
            critic: Some(&all.critic),
            eligible: Some(&all.eligible),
            visits: Some(&all.visits),
            rule,
            workers: 1,
        }
        .targets()
        .unwrap();
        for workers in [1, 2, 4, 100] {
            let stream = RootStream {
                rule,
                ..spec(workers)
            };
            let owner = Rc::new(thread::current().id());
            let mut next = 0;
            let actual = stream
                .targets(|range, block| {
                    assert_eq!(*owner, thread::current().id());
                    assert_eq!(range.start, next);
                    next = range.end;
                    fill(range, block)
                })
                .unwrap();
            assert_eq!(next, 67);
            assert_eq!(actual, expected);
            assert_eq!(stream.values(fill).unwrap(), expected.value);
        }
    }
}

#[test]
fn the_first_broken_row_has_precedence_over_a_later_capture_error() {
    for workers in [1, 2, 4, 8] {
        let stream = spec(workers);
        let bad = |rows: Range<usize>, block: &mut RootBlock| {
            if rows.start == 25 {
                return Err(Error::Root { row: 2 });
            }
            fill(rows.clone(), block)?;
            if rows.start == 20 {
                block.scores[66] = f64::NAN;
            }
            Ok(())
        };
        assert_eq!(stream.targets(bad), Err(Error::Numerical { row: 22 }));
        assert_eq!(
            stream.values(|rows, b| if rows.start == 25 {
                Err(Error::Root { row: 2 })
            } else {
                fill(rows, b)
            }),
            Err(Error::Root { row: 27 })
        );
        assert_eq!(
            stream.values(|rows, b| {
                fill(rows.clone(), b)?;
                if rows.start == 65 {
                    b.eligible.fill(false);
                }
                Ok(())
            }),
            Err(Error::Root { row: 65 })
        );
        for short in [true, false] {
            assert_eq!(
                stream.values(|rows, b| {
                    fill(rows.clone(), b)?;
                    if rows.start == 10 {
                        if short {
                            b.scores.pop();
                        } else {
                            b.critic.clear();
                        }
                    }
                    Ok(())
                }),
                Err(Error::Dimensions)
            );
        }
    }
}

#[test]
fn reject_invalid_geometry_before_calling_the_reader() {
    let read = |_: Range<usize>, _: &mut RootBlock| Err(Error::Device("unexpected read".into()));
    assert_eq!(spec(0).values(read), Err(Error::Config));
    for s in [
        RootStream {
            actions: 0,
            ..spec(3)
        },
        RootStream {
            block_rows: 0,
            ..spec(3)
        },
        RootStream { rows: 0, ..spec(3) },
        RootStream {
            rows: usize::MAX,
            ..spec(3)
        },
    ] {
        assert_eq!(s.values(read), Err(Error::Dimensions));
    }
}

#[test]
fn selected_slots_share_masks_ties_and_error_order_across_blocks() {
    assert_eq!(spec(1).argmax_slots(fill), Err(Error::Config));
    for workers in [1, 2, 4] {
        let stream = RootStream {
            rule: Rule::Argmax,
            ..spec(workers)
        };
        let slots = stream.argmax_slots(fill).unwrap();
        let values = stream.values(fill).unwrap();
        assert_eq!(slots.len(), stream.rows);
        for (i, (slot, payoff)) in slots.into_iter().zip(values).enumerate() {
            assert_eq!(payoff, (33 * i + slot) as f64);
            let best = (0..33).filter(|j| j % 3 != 1).find(|&j| (i + j) % 11 == 10);
            assert_eq!(Some(slot), best);
        }
        let result = stream.argmax_slots(|rows, block| {
            fill(rows.clone(), block)?;
            if rows.contains(&12) {
                // A live losing payoff is still required to be finite.
                *block.critic.get_mut((12 - rows.start) * 33).unwrap() = f64::NAN;
            } else if rows.contains(&17) {
                return Err(Error::Config);
            }
            Ok(())
        });
        assert_eq!(result, Err(Error::Numerical { row: 12 }));
        assert_eq!(
            stream.argmax_slots(|range, block| {
                fill(range, block)?;
                block.eligible.pop();
                Ok(())
            }),
            Err(Error::Dimensions)
        );
    }
}
