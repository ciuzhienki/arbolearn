//! Explore every integer choice of the actual two passes on small inputs.
//! Count paths by denominator so the Python check can use exact fractions.

use super::{Menu, product, winner};
use std::collections::{BTreeMap, BTreeSet};

fn paths<T: Ord>(
    digits: &mut Vec<u128>,
    denominator: u128,
    run: &mut impl FnMut(&mut dyn FnMut(u128) -> u128) -> T,
    counts: &mut BTreeMap<(T, u128), u64>,
) {
    let mut next = None;
    let mut script = digits.iter();
    let result = run(&mut |limit| {
        if let Some(&digit) = script.next() {
            assert!(digit < limit);
            digit
        } else {
            next.get_or_insert(limit);
            0
        }
    });
    assert!(script.next().is_none());
    if let Some(limit) = next {
        assert!((1..=12).contains(&limit) && digits.len() < 16);
        for digit in 0..limit {
            digits.push(digit);
            paths(digits, denominator * limit, run, counts);
            digits.pop();
        }
    } else {
        *counts.entry((result, denominator)).or_default() += 1;
    }
}

#[test]
fn enumerate() {
    println!();
    for (case, (p, l, h, m)) in [
        (&[1][..], 1, 3, &[2][..]),
        (&[1, 1], 1, 3, &[2, 1]),
        (&[2, 1], 2, 4, &[3, 4]),
        (&[1, 1, 1], 1, 3, &[1, 2, 3]),
        (&[1, 2, 1], 1, 3, &[2, 2, 2]),
        (&[2, 1], 2, 4, &[3, 4]),
        (&[1, 2], 2, 3, &[3, 2]),
    ]
    .into_iter()
    .enumerate()
    {
        let upper = product(p.iter().sum(), h);
        let mut menu = Menu::new(p, l, h).unwrap();
        let mut words = BTreeMap::new();
        paths(
            &mut vec![],
            1,
            &mut |mut pick| {
                if case < 5 {
                    menu.row(l, &mut pick).unwrap()
                } else {
                    let mut slots = vec![usize::MAX; p.len()];
                    menu.prefix(l, &mut slots, &mut pick).unwrap()
                }
            },
            &mut words,
        );
        let mut seen = BTreeSet::new();
        for ((word, denom), count) in words {
            let key = word.iter().map(ToString::to_string).collect::<String>();
            println!("LAW {case} {key} - {count} {denom}");
            if !seen.insert(word.clone()) {
                continue;
            }
            let mut wins = BTreeMap::new();
            paths(
                &mut vec![],
                1,
                &mut |mut pick| winner(&word, p, m, l, h, upper, &mut pick).unwrap(),
                &mut wins,
            );
            for ((i, denom), count) in wins {
                println!("LAW {case} {key} {i} {count} {denom}");
            }
        }
        assert_eq!(seen.len(), [2, 18, 270][p.len() - 1]);
    }
}
