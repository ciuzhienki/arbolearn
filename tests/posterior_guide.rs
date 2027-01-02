//! Cross-check the integer posterior against a linear scan of the same ranks.

#![cfg(any(feature = "learning", feature = "search"))]

use arbolearn::{rng::Rng, root::VisitSampler};

fn digit(n: u128, rng: &mut Rng) -> u128 {
    if let Ok(n) = usize::try_from(n) {
        return rng.index(n).unwrap() as u128;
    }
    let mask = u128::MAX >> (n - 1).leading_zeros();
    loop {
        let r = (u128::from(rng.next_u64()) << 64 | u128::from(rng.next_u64())) & mask;
        if r < n {
            return r;
        }
    }
}

fn compare(counts: &[u64], k: usize, high: u64, scores: &[u64], seed: u64) -> (usize, usize) {
    let mut prior: VisitSampler = counts.iter().copied().collect();
    let original = prior.clone();
    let mut rng = Rng::new(seed);
    let mut reference = rng.clone();
    let request = prior.posterior(k, 1..=high, &mut rng).unwrap();
    assert_eq!(prior, original);

    let total = prior.total();
    let width = u128::from(high - 1);
    let mut remaining = counts.to_vec();
    let mut slots = Vec::new();
    let mut lists = Vec::new();
    for _ in 0..k {
        let terminal = prior.draw(&mut reference).unwrap();
        if std::mem::take(&mut remaining[terminal]) != 0 {
            slots.push(terminal);
        }
        lists.push((terminal, 0));
    }
    let initial = slots.len();
    for (_, end) in &mut lists {
        loop {
            let extra: u128 = remaining.iter().map(|&n| u128::from(n) * width).sum();
            if extra == 0 {
                break;
            }
            let Some(mut r) = digit(total + extra, &mut reference).checked_sub(total) else {
                break;
            };
            for (i, n) in remaining.iter_mut().enumerate() {
                let mass = u128::from(*n) * width;
                if r < mass {
                    slots.push(i);
                    *n = 0;
                    break;
                }
                r -= mass;
            }
        }
        *end = slots.len();
    }
    assert_eq!(request.slots(), slots);
    assert_eq!(rng, reference);

    let hidden = |n: usize, source: &mut Rng| {
        let paid = &slots[..n];
        let mass = |i: usize| u128::from(counts[i]) * u128::from(scores[i] - 1);
        let accepted: u128 = paid.iter().map(|&i| mass(i)).sum();
        if accepted == 0 {
            return None;
        }
        let unseen = total - paid.iter().map(|&i| u128::from(counts[i])).sum::<u128>();
        let mut r = digit(total + unseen * width + accepted, source);
        for &i in paid {
            if r < mass(i) {
                return Some(i);
            }
            r -= mass(i);
        }
        None
    };
    let mut seen = initial;
    let mut winners = Vec::new();
    for (terminal, end) in lists {
        let mut win = None;
        while seen < end && win.is_none() {
            let i = slots[seen];
            win = hidden(seen, &mut reference).or_else(|| {
                (digit(width, &mut reference) < u128::from(scores[i] - 1)).then_some(i)
            });
            seen += 1;
        }
        seen = end;
        winners.push(
            win.or_else(|| hidden(end, &mut reference))
                .unwrap_or(terminal),
        );
    }
    let reply: Vec<_> = slots.iter().map(|&i| scores[i]).collect();
    assert_eq!(request.finish(&reply, &mut rng).unwrap(), winners);
    assert_eq!(rng, reference);
    (initial, slots.len())
}

#[test]
fn visible_discoveries_leave_future_replies_ineligible() {
    let mut counts = [1; 128];
    counts[4] = 500;
    let high = 1_000_003;
    let scores: Vec<_> = (0..counts.len())
        .map(|i| if i % 3 == 0 { high } else { 1 })
        .collect();
    let (initial, all) = compare(&counts, 512, high, &scores, 9001);
    assert!(16 <= initial && initial < all);
    compare(&counts, 512, high, &[1; 128], 9001);
}

#[test]
fn cutovers_plateaus_and_full_width_products_keep_every_random_word() {
    for n in [15, 16, 17, 31, 32, 33, 65] {
        let counts: Vec<_> = (0..n)
            .map(|i| if i % 5 == 0 { 0 } else { u64::MAX - i as u64 })
            .collect();
        let total: u128 = counts.iter().copied().map(u128::from).sum();
        let high = (u128::MAX / total) as u64;
        let scores: Vec<_> = (0..n).map(|i| if i % 2 == 0 { high } else { 1 }).collect();
        for k in [2 * n - 1, 2 * n, 2 * n + 1, 16 * n] {
            compare(&counts, k, high, &scores, 65537 + k as u64);
            compare(&counts, k, 1, &vec![1; n], 131 + k as u64);
        }
    }
}
