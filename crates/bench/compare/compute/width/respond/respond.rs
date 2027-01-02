//! At one decision, compare two legal moves sampled from an actual search.

#[allow(dead_code, reason = "The shared harness also supports other studies.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
#[allow(dead_code, reason = "The pilot uses only the individual detector.")]
#[path = "../alarm/detector.rs"]
mod detector;
#[path = "../verify/model.rs"]
mod model;
mod rules;
include!(env!("SHARED"));

const LIMIT: u32 = 4096;
const PAIRS: u32 = 1024;
const ABSENT: u8 = 65;

struct Opening {
    board: Othello,
    path: Vec<Move>,
    public: Vec<detector::Turn>,
    prepare_ns: u128,
}

fn opening(opponent: u8, delay: usize, policy: usize, seed: u64) -> Opening {
    let mut rng = Rng::new(seed);
    let mut board = Othello::new();
    let mut path = Vec::new();
    let mut public = Vec::new();
    let mut last = None;
    let mut prepare_ns = 0;
    for _ in 0..39 + opponent {
        if board.is_over() {
            break;
        }
        let who = board.to_move;
        let mode = if who == opponent && public.len() >= delay {
            policy
        } else {
            0
        };
        let mv = rules::action(board, mode, last, &mut rng);
        if who == opponent {
            let t = Instant::now();
            let mut moves = Vec::new();
            board.legal_moves(&mut moves);
            if moves.len() > 1 {
                public.push(detector::Turn {
                    moves,
                    us: board.own,
                    them: board.opp,
                    last,
                    action: mv,
                });
            }
            prepare_ns += t.elapsed().as_nanos();
        }
        if mv < 64 {
            last = Some(mv);
        }
        board.play(mv);
        path.push(mv);
    }
    assert!(board.is_over() || board.to_move != opponent);
    Opening {
        board,
        path,
        public,
        prepare_ns,
    }
}

fn candidates(
    log: &mut String,
    board: Othello,
    weights: &model::Row,
    seed: u64,
) -> Result<Option<[Move; 2]>> {
    let start = Instant::now();
    let legal = board.move_mask();
    if board.is_over() || legal.count_ones() < 2 {
        let code = usize::from(!board.is_over());
        writeln!(log, "S {code} 0 0 0 0 {ABSENT} {ABSENT}")?;
        return Ok(None);
    }
    let mut tree = Search::new(
        board,
        Config {
            seed,
            interior: Interior::Tracking,
            transform: Transform::Standardized,
            ..Config::default()
        },
    );
    tree.begin(policy::policy(32, Interior::Tracking))?;
    let mut leaves = Leaves {
        weights,
        rows: 0,
        model_ns: 0,
    };
    driver::single(&mut tree, &mut leaves, 1, || false)?;
    let result = tree.outcome();
    let (visits, placed) = result.visits();
    assert_eq!(visits, placed);
    assert_eq!(tree.in_flight(), 0);
    let solved = match result.stop_reason() {
        Some(StopReason::Solved) if visits <= 32 => true,
        Some(StopReason::Budget) if visits == 32 => false,
        other => return Err(format!("unexpected search stop {other:?}").into()),
    };
    let base = result.played_action().ok_or("missing move")?;
    let mut rival = ABSENT;
    let mut high = f64::NEG_INFINITY;
    let mut details = String::new();
    for edge in result.allowed_edges() {
        if edge.visits == 0 {
            continue;
        }
        let q = edge.value().ok_or("missing value")?.of(board.to_move);
        let mv = edge.action;
        write!(details, " {mv}:{}:{q}", edge.visits)?;
        if !solved && mv != base && (q > high || q == high && mv < rival) {
            high = q;
            rival = mv;
        }
    }
    let code = if solved {
        2
    } else if rival == ABSENT {
        3
    } else {
        4
    };
    let elapsed = start.elapsed().as_nanos();
    writeln!(
        log,
        "S {code} {visits} {} {} {elapsed} {base} {rival}{details}",
        leaves.rows, leaves.model_ns
    )?;
    Ok((code == 4).then_some([base, rival]))
}

fn finish(mut board: Othello, mut mv: Move, seed: u64, rule: usize, left: &mut u32) -> Option<i32> {
    let mover = board.to_move;
    let mut rng = Rng::new(seed);
    let mut last = None;
    while *left > 0 {
        *left -= 1;
        board.play(mv);
        if board.is_over() {
            return Some(board.result_for(mover));
        }
        if mv < 64 {
            last = Some(mv);
        }
        if *left > 0 {
            let mode = if board.to_move == mover { 0 } else { rule };
            mv = rules::action(board, mode, last, &mut rng);
        }
    }
    None
}

fn compare(
    log: &mut String,
    board: Othello,
    pair: [Move; 2],
    seed: u64,
    forecast: rules::Forecast,
    budget: u32,
) -> Result<()> {
    let t = Instant::now();
    let mut rng = Rng::new(seed);
    let mut left = budget;
    let mut count = [0u32; 8];
    let mut tail = 0;
    let mut net = 0;
    let mut sample = [0; 4];
    while left > 0 {
        let law = rules::draw(&forecast, rng.next_u64());
        let tape = rng.next_u64();
        let before = left;
        let [a, b] = pair.map(|m| finish(board, m, tape, law, &mut left));
        if let (Some(x), Some(y)) = (a, b) {
            if before == budget {
                sample = [law as i32, x, y, (budget - left) as i32];
            }
            net += y - x;
            count[law] += 1;
        } else {
            assert_eq!(left, 0);
            tail = before;
        }
    }
    let switch = usize::from(net > 0);
    let ns = t.elapsed().as_nanos();
    write!(log, "B {} {tail} {net} {switch} {ns}", budget - left)?;
    for x in sample {
        write!(log, " {x}")?;
    }
    for n in count {
        write!(log, " {n}")?;
    }
    writeln!(log)?;
    Ok(())
}

fn audit(log: &mut String, board: Othello, pair: [Move; 2], seed: u64, law: usize) -> Result<()> {
    let t = Instant::now();
    let mut left = u32::MAX;
    let mut rng = Rng::new(seed);
    let mut counts = [0; 9];
    let mut sample = [0; 3];
    for i in 0..PAIRS {
        let tape = rng.next_u64();
        let [a, b] = pair.map(|m| finish(board, m, tape, law, &mut left).expect("audit overflow"));
        if i == 0 {
            sample = [a, b, (u32::MAX - left) as i32];
        }
        counts[(3 * (a + 1) + (b + 1)) as usize] += 1;
    }
    let ns = t.elapsed().as_nanos();
    write!(log, "A {} {ns}", u32::MAX - left)?;
    for x in sample {
        write!(log, " {x}")?;
    }
    for n in counts {
        write!(log, " {n}")?;
    }
    writeln!(log)?;
    Ok(())
}

fn collect(job: &str, weights: &model::Row, out: &mut impl Write) -> Result<()> {
    let [index, scenario, seat, c, history, search, simulation, proof]: [u64; 8] = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "job size")?;
    if scenario > 8 {
        return Err("scenario".into());
    }
    let (past, future) = if scenario == 8 {
        (4, 0)
    } else {
        (scenario as usize, scenario as usize)
    };
    let t = Instant::now();
    let Opening {
        board,
        path,
        public,
        prepare_ns,
    } = opening((seat % 2) as u8, (c % 9) as usize, past, history);
    let history_ns = t.elapsed().as_nanos() - prepare_ns;
    let t = Instant::now();
    let cue = rules::cue(&public);
    let cue_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    let alarm = detector::replay(&public, detector::STARTS);
    let alarm_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    let direct = rules::direct(&public);
    let direct_ns = t.elapsed().as_nanos();
    let t = Instant::now();
    let half = direct[1..].iter().sum::<f64>() > direct[0];
    let half_ns = t.elapsed().as_nanos();
    let mut log = format!(
        "H {job} {history_ns} {prepare_ns} {cue_ns} {alarm_ns} {direct_ns} {} {alarm} {} {} {} {} ",
        usize::from(cue),
        public.len(),
        board.own,
        board.opp,
        board.move_mask()
    );
    for &mv in &path {
        write!(log, "{mv:02x}")?;
    }
    for weight in direct {
        write!(log, " {weight}")?;
    }
    writeln!(log, " {} {half_ns}", usize::from(half))?;
    if let Some(pair) = candidates(&mut log, board, weights, search)? {
        let uniform = rules::only(0);
        let forecasts = [
            uniform,
            rules::CHANGED,
            rules::PRIOR,
            rules::only(usize::from(cue)),
            direct,
            if alarm > 0 { direct } else { uniform },
            rules::only(future),
            if half { direct } else { uniform },
        ];
        let allowance = LIMIT - path.len() as u32;
        let mut reports: [String; 8] = std::array::from_fn(|_| String::new());
        for k in 0..forecasts.len() {
            let j = (index as usize + k) % forecasts.len();
            compare(
                &mut reports[j],
                board,
                pair,
                simulation,
                forecasts[j],
                allowance,
            )?;
        }
        for report in reports {
            log.push_str(&report);
        }
        audit(&mut log, board, pair, proof, future)?;
    }
    Ok(out.write_all(log.as_bytes())?)
}

#[cfg(test)]
mod checks {
    use super::*;

    #[test]
    fn paired_prefixes() {
        for side in 0..=1 {
            let uniform = opening(side, 8, 0, 47);
            let biased = opening(side, 8, 3, 47);
            assert_eq!(&uniform.path[..15], &biased.path[..15]);
            assert_eq!(uniform.board.to_move, 1 - side);
        }
    }

    #[test]
    fn cost_includes_the_last_incomplete_pair() {
        let board = Othello::new();
        let mut log = String::new();
        compare(&mut log, board, [19, 26], 13, rules::PRIOR, 9).unwrap();
        assert!(log.starts_with("B 9 9 0 0 "));
    }

    #[test]
    fn no_move_after_a_terminal_or_exhausted_budget() {
        let b = Othello {
            own: !0,
            opp: 0,
            to_move: 0,
            passes: 0,
        };
        let mut left = 1;
        assert_eq!(finish(b, 64, 1, 0, &mut left), None);
        left = 2;
        assert_eq!(finish(b, 64, 1, 0, &mut left), Some(1));
        assert_eq!(left, 0);
    }
}
