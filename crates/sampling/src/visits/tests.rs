use super::*;
use crate::{index, tests::Words};

fn compare(counts: &VisitSampler, expected: &[u64]) {
    assert_eq!(counts.len(), expected.len());
    assert_eq!(counts.is_empty(), expected.is_empty());
    assert_eq!(counts, &expected.iter().copied().collect::<VisitSampler>());
    let mut rank = 0u128;
    for (slot, &n) in expected.iter().enumerate() {
        assert_eq!(counts.prefix(slot), Some(rank));
        assert_eq!(counts.count(slot), Some(n));
        if n > 0 {
            assert_eq!(counts.select(rank), Some(slot));
            rank += u128::from(n);
            assert_eq!(counts.select(rank - 1), Some(slot));
        }
    }
    assert_eq!(counts.total(), rank);
    assert_eq!(counts.prefix(counts.len()), Some(rank));
    assert_eq!(counts.prefix(counts.len() + 1), None);
    assert_eq!(counts.prefix(usize::MAX), None);
    if rank <= u128::from(u64::MAX) {
        assert_eq!(
            counts.squares,
            expected.iter().map(|&p| u128::from(p).pow(2)).sum::<u128>()
        );
    }
    assert_eq!(counts.select(rank), None);
    assert_eq!(counts.select(u128::MAX), None);
    assert_eq!(counts.count(expected.len()), None);
    assert_eq!(counts.probability(usize::MAX), None);
}

#[test]
fn a_single_count_can_change_the_rank_width() {
    for n in [2, 3, 31, 32, 33, 255, 256, 257] {
        let mut p = vec![0; n];
        p[0] = u64::MAX - 1;
        let mut counts = p.iter().copied().collect::<VisitSampler>();
        for value in [1, 2, u64::MAX, 2, 1, 0] {
            assert_eq!(counts.set(n - 1, value), Some(p[n - 1]));
            p[n - 1] = value;
            compare(&counts, &p);
        }
    }
}

#[test]
fn every_prefix_survives_appends_and_replacements() {
    let mut rng = Words(260412);
    let mut reference = vec![];
    let mut counts = VisitSampler::default();
    compare(&counts, &reference);
    for i in 0..258 {
        let n = match i % 4 {
            0 => 0,
            1 => 1,
            2 => u64::MAX,
            _ => rng.next_u64(),
        };
        counts.push(n);
        reference.push(n);
        compare(&counts, &reference);
        for m in [u64::MAX, 0, rng.next_u64()] {
            let j = index(&mut rng, i + 1).unwrap();
            assert_eq!(counts.set(j, m), Some(reference[j]));
            reference[j] = m;
            compare(&counts, &reference);
        }
        assert_eq!(counts.set(i + 1, 1), None);
    }
}

#[test]
fn rare_intervals_contribute_even_after_a_very_large_first_count() {
    let n = 1_u64 << 54;
    let masses = [n, 1, 0, 1, 2, 1, 1, 1, 1];
    let row = masses.into_iter().collect::<VisitSampler>();

    for (i, &mass) in masses.iter().enumerate() {
        assert_eq!(row.probability(i), Some(mass as f64 / (n + 8) as f64));
    }
    assert!(row.probability(0).unwrap() < 1.);
    compare(&row, &masses);
}

#[test]
fn visit_frequencies_round_the_integer_ratio_only_once() {
    let n = 1_u64 << 53;
    let half = (1_u64 << 63) + 1024;
    for (masses, expected) in [
        ([n - 1, 1], 1_f64.next_down()),
        ([n, 1], 1_f64.next_down()),
        // One less than 2^64 in the denominator breaks a midpoint tie.
        ([half, u64::MAX - half], 0.5_f64.next_up()),
        // Both casts round to 2^64 if performed before division.
        ([u64::MAX, 2049], 1_f64.next_down()),
    ] {
        let row = masses.into_iter().collect::<VisitSampler>();
        assert_eq!(row.probability(0), Some(expected));
        compare(&row, &masses);
    }
}

#[test]
fn total_above_a_machine_word_and_zero_rows_preserve_support() {
    let mut rng = Words(240812);
    let mut row: VisitSampler = [0, 0, 0].into_iter().collect();
    let initial = rng.clone();
    assert_eq!(row.probability(0), None);
    assert_eq!(row.draw(&mut rng), None);
    assert_eq!(initial, rng);
    row.set(0, u64::MAX);
    row.set(2, 1);
    assert_eq!(row.select(u128::from(u64::MAX)), Some(2));
    row.set(2, u64::MAX);
    row.push(u64::MAX);
    row.push(0);
    let mut hits = [0; 5];
    for _ in 0..60_000 {
        hits[row.draw(&mut rng).unwrap()] += 1;
    }
    assert_eq!(hits[1], 0);
    assert_eq!(hits[4], 0);
    for k in [0, 2, 3] {
        assert!((19_000..21_000).contains(&hits[k]));
    }
}

#[test]
fn rotations_use_visit_ranks_and_leave_invalid_requests_untouched() {
    let row: VisitSampler = [3, 0, 1, 0, 4].into_iter().collect();
    let slots = [0, 0, 0, 2, 4, 4, 4, 4];
    for offset in 0..8 {
        for rank in 0..8 {
            let slot = slots[(rank + offset) % 8];
            let mut word = || (rank as u64) << 61;
            assert_eq!(row.draw_after(offset as u128, &mut word), Some(slot));
        }
    }
    let mut stream = Words(42);
    assert_eq!(row.draw_after(row.total(), &mut stream), None);
    assert_eq!(row.draw_after(u128::MAX, &mut stream), None);
    assert_eq!(VisitSampler::default().draw_after(0, &mut stream), None);
    assert_eq!(stream, Words(42));
}

#[test]
fn rotations_preserve_the_last_visit_above_a_machine_word() {
    let row: VisitSampler = [u64::MAX, 0, 2].into_iter().collect();
    let offset = row.prefix(2).unwrap();
    let mut tape = [0, 0, 0, 1, 0, 2, 1, 0].into_iter();
    let mut bits = || tape.next().unwrap();
    for slot in [2, 2, 0, 0] {
        assert_eq!(row.draw_after(offset, &mut bits), Some(slot));
    }
    assert_eq!(tape.next(), None);
}
