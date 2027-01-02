//! Rebuild all suffixes and verify the complete observations and their primitive histories.

use super::{Model, Outcome, Row, empty, merge};

fn add(row: &mut Row, event: Outcome) {
    if let Some((_, n)) = row.iter_mut().find(|item| item.0 == event) {
        *n += 1;
    } else {
        row.push((event, 1));
    }
}

pub fn fixed(mode: &str, order: &str, prefix: &str, s: usize, ledger: &[usize], direct: &Model) {
    let target = match mode {
        "0" | "p" => 0,
        "25" => 24,
        "50" => 48,
        "75" => 72,
        _ => unreachable!(),
    };
    let (mut probes, mut paid, mut visits, mut full, mut falls) = (0, 0, 0, 0, 0);
    let mut primitive = [(0, 0); 3];
    for entries in order.as_bytes().chunks(4) {
        let [a, first, length, hits] = <[u8; 4]>::try_from(entries)
            .unwrap()
            .map(|x| char::from(x).to_digit(36).unwrap() as usize);
        let remaining = 96 - paid - full;
        assert!(remaining >= 24 && length <= 24 && hits <= length);
        let duration = 1 + first % 18;
        let fell = first / 18;
        assert!(duration <= length && fell <= hits && hits - fell <= length - duration);
        if a % 5 == 3 {
            assert!(duration <= 18 - s);
        } else {
            assert!(a % 5 < 3 && duration == 1);
            primitive[a % 5].0 += 1;
            primitive[a % 5].1 += fell;
        }
        let slot = probes % 4;
        let bound = if slot == 3 { 18 - s } else { 1 };
        let next = if probes < prefix.len() {
            assert_eq!(entries[1], prefix.as_bytes()[probes]);
            Some(3)
        } else if paid < target && remaining >= 24 + bound {
            Some(slot)
        } else {
            None
        };
        if let Some(choice) = next {
            assert_eq!((a, first % 18 + 1, first / 18), (choice + 5, length, hits));
            probes += 1;
            paid += length;
        } else {
            assert!(a < 4);
            visits += 1;
            full += length;
        }
        falls += hits;
    }
    let waste = 96 - paid - full;
    assert!(waste < 24 && waste == ledger[4]);
    for (action, pair) in primitive.iter().enumerate() {
        assert_eq!(*pair, super::counts(&direct[s * 5 + action]));
    }
    assert_eq!(ledger[..4], [probes, paid, visits, full]);
    assert_eq!(ledger[15], falls);
}

pub fn extend(hist: &[Model], text: &str, orders: &[String]) -> Model {
    let mut primitives = empty(18);
    let mut direct = empty(18);
    let mut enlarged = merge(hist, &[1, 2]);
    let mut executions = orders.iter().enumerate().flat_map(|(s, order)| {
        order
            .as_bytes()
            .chunks(4)
            .filter(|code| matches!(code[0], b'3' | b'8'))
            .map(move |code| (s, char::from(code[1]).to_digit(36).unwrap() as usize))
    });
    for path in text.split_terminator('/') {
        assert!(!path.is_empty() && path.len().is_multiple_of(4));
        let steps: Vec<_> = path
            .as_bytes()
            .chunks(4)
            .map(|token| {
                let [s, a, to, fell] = <[u8; 4]>::try_from(token)
                    .unwrap()
                    .map(|x| char::from(x).to_digit(36).unwrap() as usize);
                assert!(s < 18 && a == 1 && to <= 18 && fell <= 1);
                let event = Outcome {
                    to,
                    length: 1,
                    fall: fell == 1,
                };
                add(&mut primitives[5 * s + a], event);
                (s, event)
            })
            .collect();
        let last = steps.last().unwrap().1;
        assert!(last.fall && last.to == 0 || !last.fall && last.to == 18);
        assert_eq!(
            executions.next(),
            Some((steps[0].0, steps.len() - 1 + 18 * usize::from(last.fall)))
        );
        for pair in steps.windows(2) {
            assert!(!pair[0].1.fall && pair[0].1.to == pair[1].0);
        }
        for i in (0..steps.len()).rev() {
            let slot = steps[i].0;
            let outcome = Outcome {
                length: steps.len() - i,
                ..last
            };
            if i == 0 {
                add(&mut direct[5 * slot + 3], outcome);
            } else if !steps[..i].iter().any(|earlier| earlier.0 == slot) {
                add(&mut enlarged[5 * slot + 3], outcome);
            }
        }
    }
    assert!(executions.next().is_none());
    assert_eq!(primitives, hist[1]);
    for s in 0..18 {
        assert_eq!(direct[5 * s + 3], hist[0][5 * s + 3]);
    }
    enlarged
}
