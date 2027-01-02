use super::*;
use crate::tests::Words;
use std::collections::BTreeMap;

#[test]
fn no_partial_requests_or_invalid_replies() {
    let mut rng = Words(703);
    let before = rng.clone();
    let mut prior: VisitSampler = [2, 0, 1].into_iter().collect();
    assert!(prior.posterior(0, 1..=3, &mut rng).is_none());
    assert!(prior.posterior(1, 0..=1, &mut rng).is_none());
    assert!(
        prior
            .posterior(1, RangeInclusive::new(2, 1), &mut rng)
            .is_none()
    );
    assert!(prior.posterior(usize::MAX, 1..=1, &mut rng).is_none());
    let mut zeros: VisitSampler = [0, 0].into_iter().collect();
    assert!(zeros.posterior(2, 1..=2, &mut rng).is_none());
    let mut large: VisitSampler = [u64::MAX, u64::MAX].into_iter().collect();
    assert!(large.posterior(2, 1..=u64::MAX, &mut rng).is_none());
    assert_eq!(rng, before);
    let source = prior.clone();
    for bad in [vec![], vec![1, 2, 3], vec![0], vec![4]] {
        let mut tape = Words(9);
        let plan = prior.posterior(1, 1..=3, &mut tape).unwrap();
        let size = plan.slots().len();
        let before = tape.clone();
        let mut replies = bad;
        if replies.len() == 1 {
            replies.resize(size, replies[0]);
        }
        assert!(plan.finish(&replies, &mut tape).is_none());
        assert_eq!(tape, before);
    }
    assert_eq!(source, prior);
}

#[test]
fn restore_counts_on_early_exit_and_unwind() {
    let mut prior: VisitSampler = [3, 2, 0, 1].into_iter().collect();
    let source = prior.clone();
    let mut call = 0;
    let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _plan = Posterior::prepare(&mut prior, 2, 1, 3, |n| {
            call += 1;
            assert!(call < 4, "after a discovery");
            n - 1
        });
    }));
    assert!(caught.is_err());
    assert_eq!(prior, source);
    let plan = Posterior::prepare(&mut prior, 1, 1, 3, |n| if n == 6 { 0 } else { n });
    assert!(plan.is_none());
    assert_eq!(prior, source);
}

#[test]
fn equal_bounds_reuse_the_original_ranks() {
    let mut prior: VisitSampler = [u64::MAX, 0, 1, u64::MAX].into_iter().collect();
    let mut rng = Words(1);
    let mut reference = rng.clone();
    let expected: Vec<_> = (0..32)
        .map(|_| prior.draw(&mut reference).unwrap())
        .collect();
    let plan = prior.posterior(32, 2..=2, &mut rng).unwrap();
    let replies = vec![2; plan.slots().len()];
    assert_eq!(plan.finish(&replies, &mut rng), Some(expected));
    assert_eq!(rng, reference);
}

#[test]
fn large_batches_resolve_every_rank_across_zero_mass_gaps() {
    let mut prior: VisitSampler = [1; 16].into_iter().collect();
    let replies = [1, 1, 65, 1, 2, 1, 1, 1, 3, 1, 1, 1, 1, 1, 257, 1];
    let draws = replies.iter().sum::<u64>() as usize;
    let mut terminals = (0..16).cycle();
    let plan = Posterior::prepare(&mut prior, draws, 1, 257, |n| {
        assert_eq!(n, 16);
        terminals.next().unwrap()
    })
    .unwrap();
    assert_eq!(plan.slots(), (0..16).collect::<Vec<_>>());
    assert!(Prefix::new(&plan, &replies).guide.is_some());
    let mut ranks = 0..draws as u128;
    let winners = plan
        .resolve(&replies, |n| {
            assert_eq!(n, draws as u128);
            ranks.next().unwrap()
        })
        .unwrap();
    assert_eq!(ranks.next(), None);
    let mut expected = Vec::new();
    for (i, m) in replies.into_iter().enumerate() {
        expected.extend(std::iter::repeat_n(i, (m - 1) as usize));
    }
    expected.extend((expected.len()..draws).map(|i| i % 16));
    assert_eq!(winners, expected);
}

#[test]
fn guides_find_the_first_strictly_greater_endpoint() {
    let half = 1_u128 << 127;
    for ends in [
        vec![],
        vec![0; 16],
        vec![u128::MAX],
        vec![0, 1, 1, 2, 3, 3, 3, 4],
        vec![0, 0, half - 1, half, half, half + 1, u128::MAX],
    ] {
        let guide = Guide::new(&ends);
        for &end in ends.iter().chain([0, u128::MAX].iter()) {
            for rank in [end.saturating_sub(1), end, end.saturating_add(1)] {
                let slot = ends.iter().position(|&value| value > rank);
                assert_eq!(guide.select(&ends, rank), slot);
            }
        }
    }
}

#[test]
fn every_visible_event_has_a_cost_bound_even_at_extreme_ratios() {
    let mut prior: VisitSampler = [1, 0, u64::MAX - 3, 2].into_iter().collect();
    let limit = u64::MAX;
    let mut calls = 0;
    // The last available rank forces a discovery whenever one is possible.
    let plan = Posterior::prepare(&mut prior, 1024, 1, limit, |n| {
        calls += 1;
        n - 1
    })
    .unwrap();
    assert_eq!(calls, 1026);
    assert_eq!(plan.slots(), [3, 2, 0]);
    let mut count = 0;
    let actions = plan
        .resolve(&[1, limit, 1], |n| {
            count += 1;
            if count == 1 { n - 1 } else { 0 }
        })
        .unwrap();
    assert_eq!(actions, vec![2; 1024]);
    assert_eq!(count, 1024);
}

#[test]
fn the_last_rank_can_belong_to_a_single_count() {
    let mut prior: VisitSampler = [u64::MAX, 0, 1].into_iter().collect();
    let plan = Posterior::prepare(&mut prior, 1, 1, u64::MAX, |n| n - 1).unwrap();
    assert_eq!(plan.slots(), [2, 0]);
    assert_eq!(plan.resolve(&[1, 1], |n| n - 1), Some(vec![2]));
}

// Explore the actual integer rank branches. The least common multiple raised to the largest possible number of ranks gives a common exact denominator for every leaf.
#[derive(Default)]
struct Laws {
    winners: BTreeMap<Vec<usize>, u128>,
    hits: BTreeMap<usize, u128>,
}

fn branches(
    p: &mut VisitSampler,
    m: &[u64],
    bounds: (u64, u64),
    k: usize,
    tape: &mut Vec<u128>,
    weight: u128,
    laws: &mut Laws,
) {
    let mut digits = tape.iter().copied();
    let mut pending = None;
    let mut pick = |limit: u128| {
        assert!(limit > 0);
        if limit == 1 {
            return 0;
        }
        if let Some(x) = digits.next() {
            assert!(x < limit);
            return x;
        }
        if pending.is_none() {
            pending = Some(limit);
        }
        0
    };
    let plan = Posterior::prepare(p, k, bounds.0, bounds.1, &mut pick).unwrap();
    let mut paid = 0;
    let mut replies = Vec::new();
    for &i in plan.slots() {
        assert_ne!(p.count(i), Some(0));
        assert_eq!(paid & (1 << i), 0);
        paid |= 1 << i;
        replies.push(m[i]);
    }
    let winners = plan.resolve(&replies, &mut pick).unwrap();
    if let Some(limit) = pending {
        assert_eq!(weight % limit, 0);
        for i in 0..limit {
            tape.push(i);
            branches(p, m, bounds, k, tape, weight / limit, laws);
            tape.pop();
        }
    } else {
        assert!(winners.iter().all(|&i| paid & (1 << i) != 0));
        *laws.winners.entry(winners).or_default() += weight;
        for subset in 1..1_usize << m.len() {
            if subset & paid != 0 {
                *laws.hits.entry(subset).or_default() += weight;
            }
        }
    }
}

fn exact(prior: &[u64], m: &[u64], lo: u64, hi: u64, k: u32) {
    let mut visits: VisitSampler = prior.iter().copied().collect();
    let hi_mass = visits.total() * u128::from(hi);
    assert!(hi_mass <= 6);
    let support = prior.iter().filter(|&&p| p > 0).count() as u32;
    let unit = 60_u128.pow(3 * (k + support - 1));
    let mut laws = Laws::default();
    branches(
        &mut visits,
        m,
        (lo, hi),
        k as usize,
        &mut vec![],
        unit,
        &mut laws,
    );
    let z: u128 = prior.iter().zip(m).map(|(p, x)| u128::from(p * x)).sum();
    assert_eq!(laws.winners.len(), support.pow(k) as usize);
    assert_eq!(laws.winners.values().sum::<u128>(), unit);
    for (winners, weight) in laws.winners {
        let top = winners
            .iter()
            .map(|&i| u128::from(prior[i] * m[i]))
            .product::<u128>();
        assert_eq!(weight, unit / z.pow(k) * top);
    }
    for group in 1..1_usize << m.len() {
        let b: u128 = prior
            .iter()
            .enumerate()
            .filter(|(i, _)| group & (1 << i) != 0)
            .map(|(_, &n)| u128::from(n))
            .sum();
        let other = (visits.total() - b) * u128::from(lo);
        let missed = unit / (other + b * u128::from(hi)).pow(k) * other.pow(k);
        assert_eq!(laws.hits.get(&group).copied().unwrap_or(0), unit - missed);
    }
}

#[test]
fn exact_joint_draws_and_all_group_costs() {
    for x in 1..=3 {
        for y in 1..=3 {
            exact(&[1, 0, 1], &[x, 1, y], 1, 3, 3);
        }
    }
    for corner in 0_u64..8 {
        let m = [0, 1, 2].map(|i| 1 + ((corner >> i) & 1));
        exact(&[1, 1, 1], &m, 1, 2, 2);
    }
    exact(&[2, 0, 1], &[1, 1, 2], 1, 2, 3);
    exact(&[1, 1], &[2, 3], 2, 3, 2);
}
