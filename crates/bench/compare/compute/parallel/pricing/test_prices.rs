//! Test the specialized solver against a direct expansion of both delivery stages.
pub mod market;
pub mod oracle;
pub mod reduce;
pub mod service;
pub mod stream;
#[cfg(test)]
mod test_updates;

use market::{Feed, Hub, Lane, Network};
use reduce::{Decision, Maximum, Separate, Summary, Together};
use service::{Service, Strategy, Work};
use stream::{Pattern, Stream};

fn catalog() -> Vec<Hub> {
    (0..8)
        .map(|i| Hub {
            base: 2 * (i % 4),
            express: i >= 4,
        })
        .collect()
}

fn check(hubs: Vec<Hub>, lanes: Vec<Lane>, prices: &[u8]) -> [Decision; 3] {
    let expected = oracle::direct(&hubs, &lanes, prices);
    let network = Network::new(prices.len(), hubs, lanes).unwrap();
    for mode in [
        Strategy::Scan,
        Strategy::Compare,
        Strategy::Tournament,
        Strategy::Update,
    ] {
        let mut service = Service::<Together>::new(&network, prices, mode).unwrap();
        let mut out = [[Decision::default(); 3]];
        assert_eq!(
            service.request(Feed::Unchanged, &mut out),
            Ok(Work::default())
        );
        assert_eq!(out[0], expected);
        let mut best = [Decision::default()];
        let mut max = Service::<Maximum>::new(&network, prices, mode).unwrap();
        max.request(Feed::Unchanged, &mut best).unwrap();
        assert_eq!(best[0], expected[1]);
    }
    expected
}

#[test]
fn posterior_mode_tie() {
    let r = check(
        catalog(),
        vec![
            Lane {
                hubs: [3, 3],
                prior: 2,
            },
            Lane {
                hubs: [4, 4],
                prior: 1,
            },
        ],
        &[0, 1],
    );
    assert_eq!(
        (r[0].numerator, r[0].denominator, r[0].best, r[0].mode),
        (17, 3, 0, 0)
    );
    assert_eq!((r[1].numerator, r[1].best), (11, 1));
    assert_eq!((r[2].best, r[2].mode), (1, 0));
    assert_eq!(2 * r[2].numerator, 13 * r[2].denominator as i64);
}

#[test]
fn full_domain() {
    for a in 0..8 {
        for b in 0..8 {
            for p in 1..=8 {
                for x in 0..=15 {
                    check(
                        catalog(),
                        vec![
                            Lane {
                                hubs: [a, b],
                                prior: p,
                            },
                            Lane {
                                hubs: [7 - a, 7 - b],
                                prior: 9 - p,
                            },
                        ],
                        &[x, 15 - x],
                    );
                }
            }
        }
    }
}

#[test]
fn wide_and_extreme() {
    let lanes = vec![
        Lane {
            hubs: [7, 7],
            prior: 8
        };
        257
    ];
    let r = check(catalog(), lanes.clone(), &[0; 257]);
    assert_eq!(r[2].denominator, 257_u64 << 32);
    assert_eq!(r[2].numerator, (14 * 257_i64) << 32);
    let mut prices = [15; 257];
    prices[256] = 0;
    assert!(
        check(catalog(), lanes, &prices)
            .iter()
            .all(|x| x.best == 256)
    );
    let r = check(
        catalog(),
        vec![
            Lane {
                hubs: [0, 0],
                prior: 1
            };
            257
        ],
        &[15; 257],
    );
    assert_eq!(r[2].denominator, 257);
    assert!(
        r.iter()
            .all(|x| x.numerator < 0 && x.best == 0 && x.mode == 0)
    );
}

#[test]
fn every_quote_can_matter() {
    let lanes = vec![
        Lane {
            hubs: [0, 0],
            prior: 1
        };
        65
    ];
    let first = check(catalog(), lanes.clone(), &[2; 65]);
    for k in 0..65 {
        let mut changed = [2; 65];
        changed[k] = 1;
        let r = check(catalog(), lanes.clone(), &changed);
        assert_eq!(r[0].numerator - first[0].numerator, 1);
        assert_eq!(r[1].numerator - first[1].numerator, 1);
        assert_eq!(r[1].best, k as u16);
    }
}

fn restored<S: Summary>(s: &mut Service<S>, n: usize) -> Vec<S::Reply> {
    let mut out = vec![S::Reply::default(); n];
    assert_eq!(s.request(Feed::Unchanged, &mut out), Ok(Work::default()));
    out
}

#[test]
fn no_partial_update() {
    let s = Stream::new(17, 2, 3);
    assert!(Service::<Separate>::new(&s.network, &[0; 6], Strategy::Tournament).is_err());
    for strategy in [
        Strategy::Scan,
        Strategy::Compare,
        Strategy::Tournament,
        Strategy::Update,
    ] {
        let mut solver = Service::<Together>::new(&s.network, &[0; 6], strategy).unwrap();
        let before = restored(&mut solver, 2);
        let mut out = [[Decision::default(); 3]; 2];
        for bad in [
            Feed::Dense(&[1; 5]),
            Feed::Dense(&[1, 2, 3, 4, 5, 16]),
            Feed::Changes(&[3, 4]),
            Feed::Changes(&[17, 1]),
            Feed::Changes(&[2, 32]),
            Feed::Changes(&[3, 97]),
            Feed::Changes(&[u32::MAX]),
        ] {
            assert!(solver.request(bad, &mut out).is_err());
            assert_eq!(restored(&mut solver, 2), before);
        }
        assert!(solver.request(Feed::Changes(&[3]), &mut out[..1]).is_err());
        assert_eq!(out, [[Decision::default(); 3]; 2]);
        solver.request(Feed::Changes(&[3]), &mut out).unwrap();
        assert_ne!(out, before[..]);
    }
    assert!(
        Network::new(
            3,
            catalog(),
            vec![
                Lane {
                    hubs: [0, 1],
                    prior: 0
                };
                3
            ]
        )
        .is_err()
    );
}

#[test]
fn replay_mixed_requests() {
    for (n, w) in [(1, 2), (5, 3), (4, 32), (13, 65), (64, 257)] {
        let mut src = Stream::new(0x6549_2249_73be_afa0, n, w);
        let network = &src.network;
        let modes = [
            Strategy::Scan,
            Strategy::Compare,
            Strategy::Tournament,
            Strategy::Update,
        ];
        let mut services =
            modes.map(|m| Service::<Together>::new(network, src.prices(), m).unwrap());
        let mut max = modes.map(|m| Service::<Maximum>::new(network, src.prices(), m).unwrap());
        let mut compare =
            Service::<Separate>::new(network, src.prices(), Strategy::Compare).unwrap();
        let mut passage = Service::<Separate>::new(network, src.prices(), Strategy::Scan).unwrap();
        let mut out = vec![[Decision::default(); 3]; n];
        let mut best = vec![Decision::default(); n];
        let mut baseline = out.clone();
        for pattern in [
            Pattern::Refresh,
            Pattern::Repeat,
            Pattern::Spread,
            Pattern::Cluster,
            Pattern::Hold,
            Pattern::Hidden,
            Pattern::Spread,
            Pattern::Refresh,
            Pattern::Hold,
        ] {
            let feed = src.advance(pattern);
            let counts = passage.request(feed, &mut baseline).unwrap();
            let checked = compare.request(feed, &mut out).unwrap();
            assert_eq!(out, baseline);
            for (i, (solver, one)) in services.iter_mut().zip(&mut max).enumerate() {
                let work = solver.request(feed, &mut out).unwrap();
                let max_work = one.request(feed, &mut best).unwrap();
                if i < 3 {
                    assert_eq!(work, max_work);
                } else {
                    assert!(work.fallback_rows >= max_work.fallback_rows);
                }
                if i == 1 {
                    assert_eq!(checked.rebuilt_rows, work.rebuilt_rows);
                    assert_eq!(checked.evaluated_slots, 3 * work.evaluated_slots);
                }
                assert_eq!(out, baseline);
                assert!(out.iter().zip(&best).all(|(t, m)| t[1] == *m));
                if i == 0 {
                    assert_eq!(counts.evaluated_slots, 3 * work.evaluated_slots);
                }
                if i == 2 && matches!(pattern, Pattern::Spread | Pattern::Cluster) {
                    assert_eq!(work.evaluated_slots, n);
                    let Feed::Changes(changes) = feed else {
                        panic!()
                    };
                    assert_eq!(work.parent_merges, test_updates::ancestors(w, changes));
                }
                if i > 0 && matches!(pattern, Pattern::Repeat | Pattern::Hold) {
                    assert_eq!(work.evaluated_slots, 0);
                }
            }
            let mut fresh =
                Service::<Together>::new(&src.network, src.prices(), Strategy::Scan).unwrap();
            assert_eq!(restored(&mut fresh, n), baseline);
            assert_eq!(oracle::solve(&src.network, src.prices()), baseline);
        }
    }
}

#[test]
fn same_feed_different_information() {
    let (n, w) = (64, 33);
    let mut sparse = Stream::new(51, n, w);
    let mut hidden = Stream::new(51, n, w);
    let mut clustered = Stream::new(51, n, w);
    let mut a =
        Service::<Together>::new(&sparse.network, sparse.prices(), Strategy::Tournament).unwrap();
    let mut b =
        Service::<Together>::new(&hidden.network, hidden.prices(), Strategy::Compare).unwrap();
    let mut c = Service::<Together>::new(&clustered.network, clustered.prices(), Strategy::Compare)
        .unwrap();
    let mut x = vec![[Decision::default(); 3]; n];
    let mut y = x.clone();
    for _ in 0..5 {
        let updates = a.request(sparse.advance(Pattern::Spread), &mut x).unwrap();
        let full = b.request(hidden.advance(Pattern::Hidden), &mut y).unwrap();
        assert_eq!(x, y);
        assert_eq!(sparse.prices(), hidden.prices());
        assert_eq!((updates.incoming, updates.evaluated_slots), (4 * n, n));
        assert_eq!((full.incoming, full.evaluated_slots), (n * w, n * w));
        let concentrated = c
            .request(clustered.advance(Pattern::Cluster), &mut y)
            .unwrap();
        assert_eq!(concentrated.rebuilt_rows, n.div_ceil(w));
        assert_eq!(concentrated.evaluated_slots, n.div_ceil(w) * w);
    }
    let got = b.request(hidden.advance(Pattern::Repeat), &mut y).unwrap();
    assert_eq!(x, y);
    assert_eq!(
        got,
        Work {
            incoming: n * w,
            compared_rows: n,
            ..Work::default()
        }
    );
    assert_eq!(
        b.request(hidden.advance(Pattern::Hold), &mut y),
        Ok(Work::default())
    );
    assert_eq!(x, y);
}

#[test]
fn missing_update_has_no_certificate() {
    let lanes = vec![
        Lane {
            hubs: [0, 0],
            prior: 1
        };
        2
    ];
    let network = Network::new(2, catalog(), lanes).unwrap();
    let mut book = Service::<Together>::new(&network, &[0, 0], Strategy::Tournament).unwrap();
    let mut received = [[Decision::default(); 3]];
    book.request(Feed::Changes(&[2]), &mut received).unwrap();
    let mut actual = Service::<Together>::new(&network, &[2, 3], Strategy::Scan).unwrap();
    let desired = restored(&mut actual, 1);
    assert_ne!(received[0][1].best, desired[0][1].best);
    book.request(Feed::Dense(&[2, 3]), &mut received).unwrap();
    assert_eq!(received, desired[..]);
}
