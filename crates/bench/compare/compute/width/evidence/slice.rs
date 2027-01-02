//! Replay the original search and verification. Change only the independent audits.
#[allow(dead_code, reason = "The game exports unrelated experiments.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
#[path = "../verify/model.rs"]
mod model;
include!(env!("SHARED"));

const BORDER: u64 = 0xff81_8181_8181_81ff;

fn choose(board: Othello, word: u64, preferred: u64) -> Move {
    let mut options = board.move_mask() & preferred;
    if options == 0 {
        return board.pick(word);
    }
    for _ in 0..(word % u64::from(options.count_ones())) {
        options &= options - 1;
    }
    options.trailing_zeros() as Move
}

fn shifted(mut board: Othello, mv: Move, tape: u64, preferred: u64, steps: &mut u64) -> usize {
    let player = board.to_move;
    let mut rng = Rng::new(tape);
    board.play(mv);
    *steps += 1;
    while !board.is_over() {
        let x = choose(board, rng.next_u64(), preferred);
        board.play(x);
        *steps += 1;
    }
    (1 + board.result_for(player)) as usize
}

// Historical labels take only the first uniform batch. Longer audits use fresh streams.
fn audit(
    log: &mut String,
    board: Othello,
    actions: [Move; 2],
    seed: u64,
    kind: usize,
) -> Result<()> {
    let mut start = Instant::now();
    let mut rng = Rng::new(seed);
    let mut count = 0_i64;
    let mut net = 0_i64;
    for stop in [1024, 4096, 16384, 65536] {
        let mut moves = 0;
        let mut outcomes = [0; 9];
        while count < stop {
            let word = rng.next_u64();
            let [a, b] = actions.map(|mv| {
                if kind == 1 {
                    finish(board, mv, word, false, &mut moves)
                } else {
                    let mask = if kind == 2 { BORDER } else { !BORDER };
                    shifted(board, mv, word, mask, &mut moves)
                }
            });
            outcomes[3 * a + b] += 1;
            net += b as i64 - a as i64;
            count += 1;
        }
        let ns = start.elapsed().as_nanos();
        write!(log, "V {kind} {stop} {moves} {ns}")?;
        for x in outcomes {
            write!(log, " {x}")?;
        }
        log.push('\n');
        if kind == 1 || (4 * net + count).pow(2) > 16 * 176 * count {
            break;
        }
        start = Instant::now();
    }
    Ok(())
}

fn collect(job: &str, weights: &model::Row, out: &mut impl Write) -> Result<()> {
    let seeds = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if !matches!(seeds.len(), 4 | 6) {
        return Err("expected historical or blind row".into());
    }
    let timer = Instant::now();
    let (board, path, steps) = draw(24, seeds[0]);
    let ns = timer.elapsed().as_nanos();
    let mut log = format!(
        "G {} {steps} {ns} {} {} {}",
        seeds[0],
        board.own,
        board.opp,
        board.move_mask()
    );
    for mv in path {
        write!(log, " {mv}")?;
    }
    log.push('\n');
    let pair = search(&mut log, board, weights, seeds[1], 32)?;
    if pair[0] != pair[1] {
        games(&mut log, board, pair, seeds[2], 0)?;
        if seeds.len() == 4 {
            audit(&mut log, board, pair, seeds[3], 1)?;
        } else {
            games(&mut log, board, pair, seeds[3], 1)?;
            audit(&mut log, board, pair, seeds[4], 2)?;
            audit(&mut log, board, pair, seeds[5], 3)?;
        }
    }
    Ok(out.write_all(log.as_bytes())?)
}

#[test]
fn border_and_interior_use_the_same_fallback() {
    assert_eq!(BORDER.count_ones(), 28);
    for i in 0..64 {
        assert_eq!(
            BORDER & (1 << i) != 0,
            matches!(i / 8, 0 | 7) || matches!(i % 8, 0 | 7)
        );
    }
    for seed in 0..24 {
        let board = draw(24, seed).0;
        for mask in [BORDER, !BORDER] {
            let bits = board.move_mask() & mask;
            for word in 0..32 {
                let mv = choose(board, word, mask);
                if bits == 0 {
                    assert_eq!(mv, board.pick(word));
                } else {
                    assert_ne!(bits & (1 << mv), 0);
                }
            }
        }
    }
}

#[test]
fn turning_off_bias_matches_the_original_finish() {
    for seed in 0..24 {
        let board = draw(24, seed).0;
        let mv = board.pick(seed);
        let (mut a, mut b) = (0, 0);
        assert_eq!(
            finish(board, mv, seed, false, &mut a),
            shifted(board, mv, seed, 0, &mut b)
        );
        assert_eq!(a, b);
    }
}
