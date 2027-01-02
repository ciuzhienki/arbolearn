//! Time and compare complete games played by the two implementations.

use std::time::Instant;

type Match = fn(u32, u64, &mut Vec<u8>) -> (u64, u64);

fn mix(value: u64) -> u64 {
    let value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    let value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    value ^ (value >> 31)
}

fn play(
    engine: Match,
    case: u32,
    first: u64,
    runs: &mut [Vec<u8>],
    results: &mut [(u64, u64)],
) -> u128 {
    let start = Instant::now();
    for (i, (moves, score)) in runs.iter_mut().zip(results.iter_mut()).enumerate() {
        *score = engine(case, mix(first + i as u64), moves);
    }
    start.elapsed().as_nanos()
}

fn main() {
    let mut args = std::env::args().skip(1);
    let base: u64 = args.next().unwrap().parse().unwrap();
    let games: usize = args.next().unwrap().parse().unwrap();
    let blocks: u64 = args.next().unwrap().parse().unwrap();
    assert!(games > 0 && blocks > 0 && args.next().is_none());
    let reference = reference_games::run as Match;
    let changed = new_games::run as Match;
    let mut moves = vec![Vec::<u8>::new(); games];
    for block in 0..blocks {
        let mut cases: Vec<u32> = (0..10).collect();
        cases.sort_by_key(|&c| mix(base ^ (block << 16) ^ u64::from(c)));
        for case in cases {
            let offset = base + (block * 10 + u64::from(case)) * games as u64;
            let order = mix(offset ^ 0x2019_1247_9713_1213) & 1;
            let (a, b) = if order == 0 {
                (reference, changed)
            } else {
                (changed, reference)
            };
            let mut outcomes = vec![(0, 0); games];
            for engine in [a, b] {
                moves[0].clear();
                play(engine, case, offset, &mut moves[..1], &mut outcomes[..1]);
            }
            let mut expected = None;
            let [x, y, z, w] = [a, b, b, a].map(|engine| {
                moves.iter_mut().for_each(Vec::clear);
                let elapsed = play(engine, case, offset, &mut moves, &mut outcomes);
                if let Some((old_moves, old_outcomes)) = &expected {
                    assert_eq!(old_moves, &moves, "action sequences at {case}, {block}");
                    assert_eq!(
                        old_outcomes, &outcomes,
                        "outcomes and requests at {case}, {block}"
                    );
                } else {
                    expected = Some((moves.clone(), outcomes.clone()));
                }
                elapsed
            });
            let plies: usize = moves.iter().map(Vec::len).sum();
            let calls: u64 = outcomes.iter().map(|x| x.1).sum();
            let sum = moves
                .iter()
                .flatten()
                .fold(0, |n, &m| mix(n ^ u64::from(m)));
            println!(
                "{case}\t{block}\t{offset}\t{games}\t{order}\t{x}\t{y}\t{z}\t{w}\t{sum}\t{plies}\t{calls}"
            );
        }
    }
}
