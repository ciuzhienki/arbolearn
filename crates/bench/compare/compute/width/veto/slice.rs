//! Draw the same search roots locally. Send only reproducible synthetic jobs.
#[allow(dead_code, reason = "Only the board and policy modules are used.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
#[path = "../verify/model.rs"]
mod model;
include!(env!("SHARED"));

const BORDER: u64 = 0xff81_8181_8181_81ff;

fn pick(board: Othello, word: u64, edge: bool) -> Move {
    let mut bits = board.move_mask() & BORDER;
    if !edge || bits == 0 {
        return board.pick(word);
    }
    for _ in 0..word % u64::from(bits.count_ones()) {
        bits &= bits - 1;
    }
    bits.trailing_zeros() as Move
}

fn history(log: &mut String, seed: u64, law: usize) -> Result<()> {
    let start = Instant::now();
    let mut rng = Rng::new(seed);
    let mut board = Othello::new();
    let mut route = Vec::new();
    let mut mixed = 0;
    let mut count = 0;
    for _ in 0..24 {
        if board.is_over() {
            break;
        }
        let mask = board.move_mask();
        let action = pick(board, rng.next_u64(), law == 1);
        if mixed < 2 && mask & BORDER != 0 && mask & !BORDER != 0 {
            mixed += 1;
            count += i32::from(BORDER & (1 << action) != 0);
        }
        route.push(action);
        board.play(action);
    }
    let ns = start.elapsed().as_nanos();
    write!(log, "H {law} {seed} {mixed} {count} {ns}")?;
    for m in route {
        write!(log, " {m}")?;
    }
    log.push('\n');
    Ok(())
}

fn outcome(mut board: Othello, mut mv: Move, tape: u64, edge: bool, left: &mut u32) -> Option<i64> {
    let mut rng = Rng::new(tape);
    let player = board.to_move;
    while *left > 0 {
        *left -= 1;
        board.play(mv);
        if board.is_over() {
            return Some(i64::from(board.result_for(player)));
        }
        if *left > 0 {
            mv = pick(board, rng.next_u64(), edge);
        }
    }
    None
}

fn block(board: Othello, pair: [Move; 2], seed: u64, edge: bool) -> (u32, i64, u32) {
    let mut rng = Rng::new(seed);
    let mut remaining = 1024;
    let mut n = 0;
    let mut net = 0;
    while remaining > 0 {
        let saved = remaining;
        let tape = rng.next_u64();
        let Some(a) = outcome(board, pair[0], tape, edge, &mut remaining) else {
            return (n, net, saved);
        };
        let Some(b) = outcome(board, pair[1], tape, edge, &mut remaining) else {
            return (n, net, saved);
        };
        n += 1;
        net += b - a;
    }
    (n, net, 0)
}

fn audit(log: &mut String, board: Othello, pair: [Move; 2], seed: u64, law: usize) -> Result<()> {
    let mut start = Instant::now();
    let mut rng = Rng::new(seed);
    let mut n = 0_i64;
    let mut net = 0_i64;
    for limit in [1024, 4096, 16384, 65536, 262144, 1048576] {
        let mut counts = [0; 9];
        let mut remaining = u32::MAX;
        while n < limit {
            let tape = rng.next_u64();
            let [a, b] = pair.map(|mv| {
                outcome(board, mv, tape, law == 1, &mut remaining).expect("audit budget")
            });
            counts[(3 * (1 + a) + 1 + b) as usize] += 1;
            n += 1;
            net += b - a;
        }
        let steps = u32::MAX - remaining;
        let ns = start.elapsed().as_nanos();
        write!(log, "D {law} {seed} {limit} {steps} {ns}")?;
        for x in counts {
            write!(log, " {x}")?;
        }
        log.push('\n');
        if (4 * net + n).pow(2) > 16 * 200 * n {
            break;
        }
        start = Instant::now();
    }
    Ok(())
}

fn recheck(log: &mut String, seeds: &[u64]) -> Result<()> {
    let start = Instant::now();
    let (board, _, steps) = draw(24, seeds[0]);
    let pair = [Move::try_from(seeds[1])?, Move::try_from(seeds[2])?];
    if pair[0] == pair[1]
        || pair
            .iter()
            .any(|&m| m >= 64 || board.move_mask() & (1 << m) == 0)
    {
        return Err("illegal pair".into());
    }
    let ns = start.elapsed().as_nanos();
    writeln!(log, "N {} {} {} {steps} {ns}", seeds[0], pair[0], pair[1])?;
    for law in 0..2 {
        for k in 0..4 {
            let seed = seeds[3 + 4 * law + k];
            let timer = Instant::now();
            let (n, net, partial) = block(board, pair, seed, law == 1);
            let ns = timer.elapsed().as_nanos();
            writeln!(log, "B {law} {k} {seed} {n} {net} {partial} {ns}")?;
        }
    }
    for law in 0..2 {
        audit(log, board, pair, seeds[11 + law], law)?;
    }
    Ok(())
}

fn position(log: &mut String, seeds: &[u64], weights: &model::Row) -> Result<()> {
    let start = Instant::now();
    let (board, path, steps) = draw(24, seeds[0]);
    let ns = start.elapsed().as_nanos();
    write!(
        log,
        "G {} {steps} {ns} {} {} {}",
        seeds[0],
        board.own,
        board.opp,
        board.move_mask()
    )?;
    for x in path {
        write!(log, " {x}")?;
    }
    log.push('\n');
    let pair = search(log, board, weights, seeds[1], 32)?;
    if pair[0] != pair[1] {
        games(log, board, pair, seeds[2], 0)?;
    }
    Ok(())
}

fn collect(job: &str, weights: &model::Row, out: &mut impl Write) -> Result<()> {
    let seeds = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut log = String::new();
    match seeds.len() {
        2 => {
            history(&mut log, seeds[0], 0)?;
            history(&mut log, seeds[1], 1)?;
        }
        3 => position(&mut log, &seeds, weights)?,
        13 => recheck(&mut log, &seeds)?,
        _ => return Err("job length".into()),
    }
    Ok(out.write_all(log.as_bytes())?)
}

#[test]
fn partial_pairs_and_passes() {
    for seed in 1..20 {
        let b = draw(24, seed).0;
        let mv = b.pick(seed);
        let mut n = 0;
        let y = finish(b, mv, seed, false, &mut n);
        let mut limit = n as u32;
        assert_eq!(outcome(b, mv, seed, false, &mut limit), Some(y as i64 - 1));
        assert_eq!(limit, 0);
        let mut shorter = n as u32 - 1;
        assert_eq!(outcome(b, mv, seed, false, &mut shorter), None);
        assert_eq!(shorter, 0);
        for edge in [false, true] {
            let (count, diff, left) = block(b, [mv, mv], seed, edge);
            assert!(count >= 10 && diff == 0 && left < 100);
        }
    }
}

#[test]
fn mixed_and_forced_choices() {
    assert_eq!(BORDER.count_ones(), 28);
    for i in 0..32 {
        let board = draw(24, i).0;
        let mask = board.move_mask();
        assert_eq!(pick(board, i, false), board.pick(i));
        if mask & BORDER != 0 {
            assert_ne!(BORDER & (1 << pick(board, i, true)), 0);
        } else {
            assert_eq!(pick(board, i, true), board.pick(i));
        }
    }
}
