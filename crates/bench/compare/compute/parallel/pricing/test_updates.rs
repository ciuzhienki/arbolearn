//! Dynamic checks independent of the order used to repair the tree.
use super::*;
use std::collections::BTreeSet;

pub fn ancestors(width: usize, changes: &[u32]) -> usize {
    let mut distinct = BTreeSet::new();
    for &code in changes {
        let i = code as usize / 16;
        let mut j = width + i % width;
        while j > 1 {
            j /= 2;
            distinct.insert((i / width, j));
        }
    }
    distinct.len()
}

fn flat(priors: &[u8]) -> Network {
    let lanes = priors
        .iter()
        .map(|&p| Lane {
            hubs: [0, 0],
            prior: p,
        })
        .collect();
    Network::new(priors.len(), catalog(), lanes).unwrap()
}

#[test]
fn sparse_adversary() {
    let net = flat(&[1; 5]);
    let decision = |old: u8, list: &[u32]| {
        let mut s = Service::<Together>::new(&net, &[old; 5], Strategy::Update).unwrap();
        let mut out = [[Decision::default(); 3]];
        s.request(Feed::Changes(list), &mut out).unwrap();
        out[0]
    };
    assert_eq!(decision(0, &[2])[1], decision(0, &[1])[1]);
    for len in 1..=5 {
        let entries: Vec<_> = (0..len).map(|i| 16 * i + 2).collect();
        let base = decision(15, &entries);
        for i in 0..len as usize {
            let mut changed = entries.clone();
            changed[i] -= 1;
            let actual = decision(15, &changed);
            assert_eq!(actual[0].numerator - base[0].numerator, 1);
            assert_eq!(actual[1].numerator - base[1].numerator, 1);
            assert_eq!(actual[1].best, i as u16);
        }
    }
}

#[test]
fn four_champions() {
    let net = flat(&[1; 3]);
    let mut service = Service::<Together>::new(&net, &[2; 3], Strategy::Update).unwrap();
    let mut out = [[Decision::default(); 3]];
    let mut apply = |list: &[u32], prices: &[u8], failures| {
        let w = service.request(Feed::Changes(list), &mut out).unwrap();
        assert_eq!(w.fallback_rows, failures);
        assert_eq!(w.rebuilt_rows, failures);
        assert_eq!(out[..], oracle::solve(&net, prices));
    };
    apply(&[17], &[2, 1, 2], 0);
    apply(&[1], &[1, 1, 2], 0);
    apply(&[3, 16], &[3, 0, 2], 0);
    apply(&[20], &[3, 4, 2], 1);
    apply(&[32], &[3, 4, 0], 0);
    let net = flat(&[8, 1, 1]);
    let mut initial = Service::<Together>::new(&net, &[2, 0, 1], Strategy::Update).unwrap();
    let old = restored(&mut initial, 1);
    assert_eq!((old[0][2].best, old[0][2].mode), (1, 0));
    let work = initial.request(Feed::Changes(&[4]), &mut out).unwrap();
    assert_eq!(work.fallback_rows, 1);
    assert_eq!((out[0][2].best, out[0][2].mode), (1, 1));
    assert_eq!(out[..], oracle::solve(&net, &[4, 0, 1]));
}

#[test]
fn batch_ancestors() {
    for width in [2, 3, 4, 7, 65, 257] {
        let net = flat(&vec![1; width]);
        for n in 1..=width {
            let changes: Vec<_> = (0..n).map(|i| 16 * i as u32 + 1).collect();
            let mut s =
                Service::<Together>::new(&net, &vec![0; width], Strategy::Tournament).unwrap();
            let mut out = [[Decision::default(); 3]];
            let w = s.request(Feed::Changes(&changes), &mut out).unwrap();
            assert_eq!(w.parent_merges, ancestors(width, &changes));
            assert!(w.parent_merges < width);
            assert_eq!(w.evaluated_slots, n);
            let mut current = vec![0; width];
            current[..n].fill(1);
            assert_eq!(out[..], oracle::solve(&net, &current));
        }
    }
}

#[test]
fn falling_winner() {
    let n = 9;
    for w in [2, 3, 65, 257] {
        let mut feed = Stream::prepared(7, n, w, Pattern::Raise);
        let mut x =
            Service::<Together>::new(&feed.network, feed.prices(), Strategy::Update).unwrap();
        let mut y =
            Service::<Maximum>::new(&feed.network, feed.prices(), Strategy::Update).unwrap();
        let mut a = vec![[Decision::default(); 3]; n];
        let mut b = vec![Decision::default(); n];
        for _ in 0..10 {
            let msg = feed.advance(Pattern::Raise);
            assert_eq!(x.request(msg, &mut a).unwrap().fallback_rows, n);
            assert_eq!(y.request(msg, &mut b).unwrap().fallback_rows, n);
            assert_eq!(a, oracle::solve(&feed.network, feed.prices()));
            assert!(a.iter().zip(&b).all(|(aa, bb)| aa[1] == *bb));
        }
    }
}

#[test]
fn network_bounds() {
    let lane = Lane {
        hubs: [0, 0],
        prior: 1,
    };
    for (width, rows) in [(1, 1), (258, 1), (2, 4097), (65, 0)] {
        assert!(Network::new(width, catalog(), vec![lane; width * rows]).is_err());
    }
    let net = flat(&[1; 257]);
    let mut service = Service::<Together>::new(&net, &[0; 257], Strategy::Tournament).unwrap();
    let mut out = [[Decision::default(); 3]];
    let updates = [(255 << 4) | 1, (256 << 4) | 1];
    let work = service.request(Feed::Changes(&updates), &mut out).unwrap();
    assert_eq!(work.parent_merges, 9);
    assert_eq!(work.parent_merges, ancestors(257, &updates));
}
