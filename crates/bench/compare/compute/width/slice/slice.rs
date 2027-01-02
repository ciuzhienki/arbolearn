//! Keep one search graph per root. Reuse paired games when both proposals agree.

#[allow(dead_code, reason = "The board module exports several other studies.")]
#[path = "../../../src"]
mod shared {
    pub mod othello;
}
#[path = "../verify/model.rs"]
mod model;
include!(env!("SHARED"));

// Read only the first, paid 32 visit prefix to choose the direct rival.
fn rival(prefix: &str, a: Move) -> Result<Option<Move>> {
    let mut best = None;
    for edge in prefix.split_whitespace().skip(9) {
        let mut fields = edge.split(':');
        let mv: Move = fields.next().ok_or("move")?.parse()?;
        let visits: u64 = fields.next().ok_or("visits")?.parse()?;
        let value: i32 = fields.next().ok_or("payoff")?.parse()?;
        if visits != 0 && mv != a {
            let order = (-value, mv);
            if best.is_none_or(|key| order < key) {
                best = Some(order);
            }
        }
    }
    Ok(best.map(|(_, mv)| mv))
}

fn collect(job: &str, weights: &model::Row, out: &mut impl Write) -> Result<()> {
    let seeds = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<std::result::Result<Vec<_>, _>>()?;
    if seeds.len() != 7 || seeds[6] > 1 {
        return Err("bad job".into());
    }
    let start = Instant::now();
    let (board, path, steps) = draw(24, seeds[0]);
    let ns = start.elapsed().as_nanos();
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
    let start = log.len();
    let [a, c] = search(&mut log, board, weights, seeds[1], 32)?;
    let timer = Instant::now();
    let other = if seeds[6] == 1 {
        rival(log[start..].lines().next().ok_or("missing prefix")?, a)?
    } else {
        None
    };
    let ns = timer.elapsed().as_nanos();
    writeln!(log, "R {} {ns}", other.unwrap_or(65))?;
    for (k, mv) in [Some(c), other].into_iter().enumerate() {
        if let Some(x) = mv
            && x != a
            && (k == 0 || x != c)
        {
            for kind in 0..=1 {
                games(&mut log, board, [a, x], seeds[2 + 2 * k + kind], kind)?;
            }
        }
    }
    Ok(out.write_all(log.as_bytes())?)
}

#[test]
fn ignore_winner_and_unvisited_moves() {
    let row = "P 32 32 32 33 7 0 123 34 7:16:800 2:0:-2000000 9:8:600 1:8:600";
    assert_eq!(rival(row, 7).unwrap(), Some(1));
    assert_eq!(rival(row, 1).unwrap(), Some(7));
}
