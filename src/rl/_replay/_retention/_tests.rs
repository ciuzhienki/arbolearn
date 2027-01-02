use super::*;
use crate::{
    rl::{End, Step, Transition},
    root::VisitSampler,
};

fn capacity(n: usize) -> NonZeroUsize {
    NonZeroUsize::new(n).unwrap()
}

#[test]
fn streamed_admissions_match_the_root_gumbel_ranking() {
    for size in [1, 2, 3, 17, 64, 193, usize::MAX] {
        for seed in 0..16 {
            let mut memory = Reservoir::new(capacity(size));
            let mut rng = Rng::new(seed);
            let mut reference = rng.clone();
            let mut ranking = Vec::new();
            for i in 0..193 {
                let count = [1, 2, 43, 1 << 54, u64::MAX][i % 5];
                let admission = if count == 1 {
                    memory.offer(i, &mut rng)
                } else {
                    memory.offer_weighted(i, NonZeroU64::new(count).unwrap(), &mut rng)
                };
                match admission {
                    Admission::Kept { slot, evicted } => {
                        assert_eq!(memory.get(slot), Some(&i));
                        assert_eq!(evicted.is_some(), i >= size);
                    }
                    Admission::Rejected(x) => {
                        assert_eq!(x, i);
                        assert!(i >= size);
                    }
                }
                ranking.push((reference.gumbel() + (count as f64).ln(), i));
            }
            assert_eq!(rng, reference);
            ranking.sort_by(|(a, _), (b, _)| b.total_cmp(a));
            let mut expected: Vec<_> = ranking.into_iter().take(size).map(|(_, i)| i).collect();
            let mut actual: Vec<_> = memory.iter().copied().collect();
            expected.sort_unstable();
            actual.sort_unstable();
            assert_eq!(actual, expected);
        }
    }
}

#[test]
fn tied_arrivals_return_ownership_and_keep_existing_slots() {
    let mut memory = Reservoir::new(capacity(3));
    for i in 0..3 {
        assert_eq!(
            memory.admit(Box::new(i), 1.),
            Admission::Kept {
                slot: i,
                evicted: None
            }
        );
    }
    assert_eq!(
        memory.admit(Box::new(3), 1.),
        Admission::Rejected(Box::new(3))
    );
    assert_eq!(
        memory.admit(Box::new(4), 0.5),
        Admission::Kept {
            slot: 0,
            evicted: Some(Box::new(0))
        }
    );
    assert_eq!(
        memory.admit(Box::new(5), 0.5),
        Admission::Kept {
            slot: 1,
            evicted: Some(Box::new(1))
        }
    );
    assert!(memory.iter().map(|x| **x).eq([4, 5, 2]));
}

#[test]
fn subset_frequencies_follow_successive_draws_without_replacement() {
    let mut rng = Rng::new(73);
    let trials = 24_000;
    for weights in [[1, 1, 1], [1, 2, 4]] {
        let mut excluded = [0; 3];
        for _ in 0..trials {
            let mut memory = Reservoir::new(capacity(2));
            for (i, mass) in weights.into_iter().enumerate() {
                memory.offer_weighted(i, NonZeroU64::new(mass).unwrap(), &mut rng);
            }
            excluded[3 - memory.iter().sum::<usize>()] += 1;
        }
        let total = weights.into_iter().sum::<u64>() as f64;
        for (i, count) in excluded.into_iter().enumerate() {
            let a = weights[(i + 1) % 3] as f64;
            let b = weights[(i + 2) % 3] as f64;
            let p = a / total * b / (total - a) + b / total * a / (total - b);
            let se = (p * (1. - p) / f64::from(trials)).sqrt();
            assert!((f64::from(count) / f64::from(trials) - p).abs() < 5. * se);
        }
    }
}

#[test]
fn sampling_and_priority_updates_do_not_move_or_redraw_retained_slots() {
    let mut memory = Reservoir::new(capacity(11));
    let mut sampling = Rng::new(19);
    let mut retention = sampling.fork();
    let mut copy = memory.clone();
    let mut coupled = retention.clone();
    let mut priorities = VisitSampler::default();
    assert!(memory.is_empty());
    assert!(memory.sample(&mut sampling, 1).is_none());
    assert_eq!(memory.sample_distinct(&mut sampling, 0), Some(vec![]));
    for row in 1..=128u64 {
        let result = memory.offer(row, &mut retention);
        assert_eq!(result, copy.offer(row, &mut coupled));
        if let Admission::Kept { slot, evicted } = result {
            if let Some(old) = evicted {
                assert_eq!(priorities.set(slot, row), Some(old));
            } else {
                assert_eq!(priorities.len(), slot);
                priorities.push(row);
            }
        }
        let i = priorities.draw(&mut sampling).unwrap();
        assert_eq!(memory.get(i).copied(), priorities.count(i));
        assert_eq!(memory.sample(&mut sampling, 15).unwrap().len(), 15);
    }
    let mut batch = memory.sample_distinct(&mut sampling, 11).unwrap();
    batch.sort();
    batch.dedup();
    assert_eq!(batch.len(), 11);
    assert!(memory.iter().eq(copy.iter()));
    assert_eq!(retention, coupled);
    let saved = memory.entries().map(|(&row, time)| (row, time));
    assert_eq!(memory.offered(), 128);
    let mut resumed = Reservoir::from_entries(capacity(11), memory.offered(), saved).unwrap();
    let mut restored = Rng::from_state(retention.state()).unwrap();
    for row in 129..=256 {
        assert_eq!(
            memory.offer(row, &mut retention),
            resumed.offer(row, &mut restored)
        );
        assert_eq!(resumed.offered(), row);
    }
}

#[test]
fn regression_restore_cannot_reopen_slots_after_an_eviction() {
    let mut memory = Reservoir::new(capacity(1));
    let mut rng = Rng::new(7);
    memory.offer(1, &mut rng);
    memory.offer(2, &mut rng);
    let saved = memory.entries().map(|(&row, time)| (row, time));
    assert_eq!(memory.offered(), 2);
    assert!(Reservoir::from_entries(capacity(2), memory.offered(), saved).is_none());
    assert!(Reservoir::from_entries(capacity(2), 0, [(1, 0.5)]).is_none());
    assert!(Reservoir::from_entries(capacity(2), 1, [] as [(u8, f64); 0]).is_none());
    let mut full = Reservoir::from_entries(capacity(1), u64::MAX, [(1, 1.)]).unwrap();
    full.offer(2, &mut rng);
    assert_eq!(full.offered(), u64::MAX);
}

#[test]
fn checkpoints_keep_arrival_order_and_reject_invalid_or_excess_keys() {
    for invalid in [0., -f64::MIN_POSITIVE, f64::NAN, f64::INFINITY] {
        assert!(Reservoir::from_entries(capacity(2), 1, [(1, invalid)]).is_none());
    }
    assert!(Reservoir::from_entries(capacity(1), 2, [(1, 2.), (2, 3.)]).is_none());
    let mut partial = Reservoir::from_entries(capacity(3), 2, [(1, 1.), (2, 3.)]).unwrap();
    assert_eq!(
        partial.admit(3, 2.),
        Admission::Kept {
            slot: 2,
            evicted: None
        }
    );
    assert_eq!(
        partial.admit(4, 0.5),
        Admission::Kept {
            slot: 1,
            evicted: Some(2)
        }
    );
    assert!(partial.iter().copied().eq([1, 4, 3]));
}

#[test]
fn complete_blocks_keep_recurrent_context_separate_after_replacement() {
    let mut blocks = Reservoir::new(capacity(5));
    let mut rng = Rng::new(45);
    for episode in 0usize..80 {
        let mut block = Replay::new(capacity(4));
        block.extend((0..4).map(|i| {
            let mut next = Step::new((episode, i + 1), 1.);
            if i == 3 {
                next.end = if episode.is_multiple_of(2) {
                    End::Terminated
                } else {
                    End::Truncated
                };
            }
            Transition {
                observation: (episode, i),
                action: (),
                next,
                info: (),
            }
        }));
        blocks.offer(block, &mut rng);
    }
    for block in blocks.iter() {
        let sequence = block.sequence(2, 99, capacity(99)).unwrap();
        let episode = sequence.first_step().observation.0;
        assert_eq!(sequence.history().len(), 2);
        assert_eq!(sequence.steps().len(), 2);
        for (i, row) in sequence.history().chain(sequence.steps()).enumerate() {
            assert_eq!(row.observation, (episode, i));
        }
    }
}

#[test]
fn screening_matches_full_log_comparisons_at_the_floating_point_boundary() {
    let extremes = [0, u64::MAX].map(|word| Rng::from_state([0, 1, 0, word]).unwrap());
    for rng in extremes.into_iter().chain((0..128).map(Rng::new)) {
        let u = rng.clone().open01();
        for count in [1, 3, 1 << 53, u64::MAX] {
            let time = -u.ln() / count as f64;
            let bound = (1. - u) / count as f64;
            for stored in [
                time.next_down(),
                time,
                time.next_up(),
                bound,
                bound.next_up(),
            ] {
                let mut memory = Reservoir::from_entries(capacity(1), 1, [(0, stored)]).unwrap();
                let admission =
                    memory.offer_weighted(1, NonZeroU64::new(count).unwrap(), &mut rng.clone());
                assert_eq!(matches!(admission, Admission::Kept { .. }), time < stored);
            }
        }
    }
}
