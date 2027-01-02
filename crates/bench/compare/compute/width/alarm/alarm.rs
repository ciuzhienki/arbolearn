//! Stream full paths and alarm times, with separate clocks for prediction and updates.

#[allow(dead_code, reason = "Only the public board rules are needed.")]
#[path = "../../../src/othello/board.rs"]
mod board;
mod detector;
#[allow(dead_code, reason = "Only the public board rules are needed.")]
#[path = "../../../../../../src/_testing/hex.rs"]
mod hex;
pub use arbolearn::game;
use arbolearn::{game::Game, rng::Rng};
use detector::{BORDER, Detector, Frame, LIMIT, neighbors, point};
use std::{
    io::{self, BufRead, BufWriter, Write},
    time::Instant,
};

#[derive(Clone, Copy)]
enum Position {
    Othello(board::Othello),
    Hex(hex::Hex),
}

fn hex_contacts(mv: u8) -> u64 {
    let (r, c) = point(mv);
    let mut set = 0;
    for (dr, dc) in [(-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0)] {
        let i = r + dr;
        let j = c + dc;
        if (0..8).contains(&i) && (0..8).contains(&j) {
            set |= 1 << (8 * i + j);
        }
    }
    set
}

fn components(mut stones: u64) -> Vec<u64> {
    let mut result = Vec::new();
    while stones != 0 {
        let mut frontier = 1u64 << stones.trailing_zeros();
        let mut chain = 0;
        while frontier != 0 {
            let sq = frontier.trailing_zeros() as u8;
            frontier &= frontier - 1;
            stones &= !(1 << sq);
            chain |= 1 << sq;
            frontier |= stones & hex_contacts(sq);
        }
        result.push(chain);
    }
    result
}

impl Position {
    fn view(self) -> (u8, u64, u64) {
        match self {
            Self::Othello(g) => (g.to_move, g.own, g.opp),
            Self::Hex(g) => {
                let (mut us, mut them) = (0u64, 0u64);
                for (i, cell) in g.cells.into_iter().enumerate() {
                    if cell == 1 + g.to_move {
                        us |= 1 << i;
                    } else if cell != 0 {
                        them |= 1 << i;
                    }
                }
                (g.to_move, us, them)
            }
        }
    }

    fn legal(self, moves: &mut Vec<u8>) {
        moves.clear();
        match self {
            Self::Othello(g) => g.legal_actions(moves),
            Self::Hex(g) => g.legal_actions(moves),
        }
    }

    fn play(&mut self, mv: u8) {
        match self {
            Self::Othello(g) => g.play(mv),
            Self::Hex(g) => g.play(mv),
        }
    }

    fn local(self, mv: u8, us: u64) -> i16 {
        match self {
            Self::Othello(g) => g.flips(mv).count_ones() as i16,
            Self::Hex(g) => {
                let (r, c) = point(mv);
                let side = if g.to_move == 0 { r } else { c };
                (hex_contacts(mv) & us).count_ones() as i16 + i16::from(side == 0 || side == 7)
            }
        }
    }

    fn pressure(self, mv: u8, chains: &[u64]) -> i16 {
        match self {
            Self::Othello(mut g) => {
                g.play(mv);
                -(g.move_mask().count_ones() as i16)
            }
            Self::Hex(_) => {
                let mask = hex_contacts(mv);
                chains.iter().filter(|&&c| c & mask != 0).count() as i16
            }
        }
    }

    fn choose(self, moves: &[u8], law: u8, last: Option<u8>, word: u64) -> u8 {
        if law == 0 || moves.len() == 1 {
            return moves[(word % moves.len() as u64) as usize];
        }
        let (_, us, them) = self.view();
        let chains = if law == 9 && matches!(self, Self::Hex(_)) {
            components(them)
        } else {
            vec![]
        };
        let mut high = i16::MIN;
        let mut options = [0; 64];
        let mut n = 0;
        for &mv in moves {
            let (r, c) = point(mv);
            let rim = i16::from(BORDER & (1 << mv) != 0);
            let score = match law {
                1 | 2 => rim,
                3 | 6 => {
                    let adj = neighbors(mv);
                    (adj & us).count_ones() as i16 - (adj & them).count_ones() as i16
                }
                4 => last.map_or(0, |a| {
                    let (i, j) = point(a);
                    -(i - r).abs() - (j - c).abs()
                }),
                5 => self.local(mv, us),
                7 => -rim,
                8 => i16::from((r - c).abs() <= 1),
                9 => self.pressure(mv, &chains),
                _ => unreachable!(),
            };
            if score > high {
                high = score;
                n = 0;
            }
            if score == high {
                options[n] = mv;
                n += 1;
            }
        }
        options[(word % n as u64) as usize]
    }
}

fn policy(law: u8, monitored: bool, opportunities: usize, after: usize, coin: u64) -> u8 {
    if opportunities < after || monitored == (law == 1) || (law == 6 && coin % 2 != 0) {
        0
    } else {
        law
    }
}

fn play(job: &str, writer: &mut impl Write) -> Result<(), Box<dyn std::error::Error>> {
    let [task, index, law, seat, after, seed]: [u64; 6] = job
        .split_whitespace()
        .map(str::parse::<u64>)
        .collect::<Result<Vec<_>, _>>()?
        .try_into()
        .map_err(|_| "job size")?;
    if task > 1 || law > 9 || seat > 1 || after > 8 || seed < 1 << 32 {
        return Err("job field".into());
    }
    let start = Instant::now();
    let mut state = if task == 0 {
        Position::Othello(board::Othello::new())
    } else {
        Position::Hex(hex::Hex::new(8))
    };
    let mut rng = Rng::new(seed);
    let mut monitor = Detector::new();
    let mut last = None;
    let mut path = Vec::with_capacity(64);
    let mut opportunities = Vec::with_capacity(LIMIT);
    let mut history = Vec::with_capacity(LIMIT);
    let mut moves = Vec::with_capacity(64);
    let (mut preparation, mut updates) = (0, 0);
    while opportunities.len() < LIMIT {
        state.legal(&mut moves);
        if moves.is_empty() {
            break;
        }
        let (who, us, them) = state.view();
        let monitored = u64::from(who) == seat;
        let frame = (monitored && moves.len() > 1).then(|| {
            let begin = Instant::now();
            let prediction = Frame::prepare(&moves, us, them, last);
            preparation += begin.elapsed().as_nanos();
            prediction
        });
        let mode = policy(
            law as u8,
            monitored,
            opportunities.len(),
            after as usize,
            rng.next_u64(),
        );
        let action = state.choose(&moves, mode, last, rng.next_u64());
        if let Some(signal) = frame {
            opportunities.push((path.len(), moves.len()));
            history.push(detector::Turn {
                moves: moves.clone(),
                us,
                them,
                last,
                action,
            });
            let begin = Instant::now();
            monitor.update(signal, action, opportunities.len());
            updates += begin.elapsed().as_nanos();
        }
        path.push(action);
        if action < 64 {
            last = Some(action);
        }
        state.play(action);
    }
    let elapsed = start.elapsed().as_nanos();
    let mut costs = [0; detector::TOTAL];
    for j in 0..detector::TOTAL {
        let k = (j + index as usize % detector::TOTAL) % detector::TOTAL;
        let begin = Instant::now();
        let result = detector::replay(&history, k);
        costs[k] = begin.elapsed().as_nanos();
        assert_eq!(result, monitor.first[k]);
    }
    write!(writer, "{job} {elapsed} {preparation} {updates} ")?;
    for mv in path {
        write!(writer, "{mv:02x}")?;
    }
    write!(writer, " ")?;
    if opportunities.is_empty() {
        write!(writer, "-")?;
    }
    for (i, n) in opportunities {
        write!(writer, "{i:02x}{n:02x}")?;
    }
    write!(writer, " ")?;
    for t in monitor.first {
        write!(writer, "{t:02x}")?;
    }
    for cost in costs {
        write!(writer, " {cost}")?;
    }
    writeln!(writer)?;
    Ok(())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut writer = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        play(&line?, &mut writer)?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn changed_side_and_hidden_start() {
        for k in 0..=9 {
            for side in [false, true] {
                assert_eq!(policy(k, side, 7, 8, 0), 0);
                assert_eq!(
                    policy(k, side, 8, 8, 0),
                    if side == (k != 1) { k } else { 0 }
                );
            }
        }
        assert_eq!(policy(6, true, 0, 0, 1), 0);
    }

    #[test]
    fn no_foreknowledge() {
        for game in 0..2 {
            let mut lines = vec![];
            for law in 0..8 {
                let mut out = vec![];
                play(&format!("{game} 0 {law} 1 8 4295611878"), &mut out).unwrap();
                let data = String::from_utf8(out).unwrap();
                let fields: Vec<_> = data.split_whitespace().collect();
                let cut = usize::from_str_radix(&fields[10][28..30], 16).unwrap() + 1;
                lines.push(fields[9][..2 * cut].to_string());
            }
            assert!(lines.iter().all(|x| x == &lines[0]));
        }
    }

    #[test]
    fn invalid_fields() {
        for job in [
            "0 0 0 2 0 4294967296",
            "0 0 0 0 9 4294967296",
            "0 0 0 0 0 4294967295",
            "0 0 0 0 0 18446744073709551616",
        ] {
            assert!(play(job, &mut vec![]).is_err());
        }
    }

    #[test]
    fn local_applies_the_goal_of_the_mover() {
        let mut g = Position::Hex(hex::Hex::new(8));
        assert_eq!(g.local(1, 0), 1);
        assert_eq!(g.local(8, 0), 0);
        g.play(27);
        assert_eq!(g.local(1, 0), 0);
        assert_eq!(g.local(8, 0), 1);
    }

    #[test]
    fn distinct_enemy_chains() {
        assert_eq!(hex_contacts(0), 0x102);
        let mut groups = components(0x0000_0000_0001_0103);
        assert_eq!(groups, vec![0x10103]);
        groups = components(0x0000_0000_0004_0100);
        assert_eq!(groups.len(), 2);
    }
}
