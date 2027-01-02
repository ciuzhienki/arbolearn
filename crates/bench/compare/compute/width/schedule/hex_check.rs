//! Replay 16 turns of five by five Hex, then check every move by perfect play.
//! Input has an ID and a comma-separated path. Output has the ID, mover and opponent masks in hex, path length, and square:payoff pairs.

use std::io::{self, BufRead, Write};

const ALL: u32 = (1 << 25) - 1;
const TOP: u32 = 31;
const BOTTOM: u32 = TOP << 20;
const LEFT: u32 = ALL / TOP;
const RIGHT: u32 = LEFT << 4;

fn connects(stones: u32, start: u32, end: u32) -> bool {
    let mut reached = stones & start;
    while reached & end == 0 {
        let west = reached & !LEFT;
        let east = reached & !RIGHT;
        // Diagonals run from the upper right to the lower left.
        let neighbors =
            (west >> 1) | (east << 1) | (west << 4) | (east >> 4) | (reached << 5) | (reached >> 5);
        let next = reached | (neighbors & stones);
        if next == reached {
            return false;
        }
        reached = next;
    }
    true
}

// A connection survives all later placements. Filling the board cannot change a win, so we can defer winner checks until the last square.
fn wins(vertical: u32, empty: u32, vertical_turn: bool) -> bool {
    if empty == 0 {
        return connects(vertical, TOP, BOTTOM) == vertical_turn;
    }
    let mut choices = empty;
    while choices != 0 {
        let bit = 1 << choices.trailing_zeros();
        choices ^= bit;
        let next = if vertical_turn {
            vertical | bit
        } else {
            vertical
        };
        if !wins(next, empty ^ bit, !vertical_turn) {
            return true;
        }
    }
    false
}

fn replay(path: &str) -> Result<[u32; 2], &'static str> {
    let mut stones = [0; 2];
    for (ply, code) in path.split(',').enumerate() {
        if !code.bytes().all(|b| b.is_ascii_digit()) {
            return Err("nondecimal square");
        }
        let square = code.parse::<u32>().map_err(|_| "invalid square")?;
        if square >= 25 || (stones[0] | stones[1]) & (1 << square) != 0 {
            return Err("illegal placement");
        }
        let turn = ply % 2;
        stones[turn] |= 1 << square;
        let (start, end) = [(TOP, BOTTOM), (LEFT, RIGHT)][turn];
        if connects(stones[turn], start, end) {
            return Err("finished game");
        }
    }
    if (stones[0] | stones[1]).count_ones() != 16 {
        return Err("root outside study");
    }
    Ok(stones)
}

fn evaluate(line: &str, out: &mut impl Write) -> io::Result<()> {
    let invalid = |msg| io::Error::new(io::ErrorKind::InvalidData, msg);
    let (id, path) = line
        .split_once('\t')
        .ok_or_else(|| invalid("missing path"))?;
    if id.is_empty() || id.contains(char::is_whitespace) {
        return Err(invalid("invalid ID"));
    }
    // The first player always moves after 16 placements.
    let [own, opp] = replay(path).map_err(invalid)?;
    write!(out, "{id}\t{own:016x}\t{opp:016x}\t16\t")?;
    let empty = ALL ^ (own | opp);
    let mut choices = empty;
    while choices != 0 {
        let square = choices.trailing_zeros();
        let bit = 1 << square;
        choices ^= bit;
        let value = if wins(own | bit, empty ^ bit, false) {
            -1
        } else {
            1
        };
        write!(out, "{square}:{value}")?;
        if choices != 0 {
            write!(out, ",")?;
        }
    }
    writeln!(out)
}

fn main() -> io::Result<()> {
    let mut out = io::stdout().lock();
    for (i, row) in io::stdin().lock().lines().enumerate() {
        evaluate(&row?, &mut out)
            .map_err(|e| io::Error::new(e.kind(), format!("row {}: {e}", i + 1)))?;
    }
    out.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mask(squares: &[u32]) -> u32 {
        squares.iter().fold(0, |m, i| m | (1 << i))
    }

    #[test]
    fn edges_and_diagonal_direction() {
        assert!(connects(LEFT, TOP, BOTTOM));
        assert!(connects(BOTTOM, LEFT, RIGHT));
        let valid = mask(&[4, 8, 12, 16, 20]);
        let invalid = mask(&[0, 6, 12, 18, 24]);
        for (start, end) in [(TOP, BOTTOM), (LEFT, RIGHT)] {
            assert!(connects(valid, start, end));
            assert!(!connects(invalid, start, end));
        }
        assert!(!connects(mask(&[4, 5, 10, 15, 20]), TOP, BOTTOM));
    }

    #[test]
    fn reject_bad_paths_and_early_connections() {
        for path in ["0,1", "0,0", "25", "-1", "0,", "1,+2"] {
            assert!(replay(path).is_err());
        }
        for path in ["0,1,5,2,10,3,15,4,20", "5,0,6,1,7,2,8,3,9,4,10"] {
            assert_eq!(replay(path), Err("finished game"));
        }
    }

    #[test]
    fn forced_wins_survive_extra_moves() {
        let rest = mask(&[7, 16, 23]);
        assert!(wins(LEFT, rest, true));
        assert!(!wins(ALL ^ (TOP | rest), rest, true));
    }

    #[test]
    fn all_labels_agree_with_the_grid_solver() -> io::Result<()> {
        let line = "sample\t18,9,17,23,22,14,15,4,1,20,16,2,3,5,19,12";
        let mut out = Vec::new();
        evaluate(line, &mut out)?;
        assert_eq!(
            out,
            b"sample\t00000000004f800a\t0000000000905234\t16\t0:-1,6:1,7:-1,8:1,10:-1,11:1,13:1,21:-1,24:-1\n"
        );
        Ok(())
    }
}
