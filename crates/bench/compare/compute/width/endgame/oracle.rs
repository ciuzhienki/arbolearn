//! Independent Othello check for positions with 8 to 10 empty squares.
//! Input lines contain an ID and a comma-separated path, separated by a tab.
//! Output gives the ID, mover and opponent bitmaps in hex, ply count, and square:payoff pairs.

use std::io::{self, BufRead, Write};

const DIRECTIONS: [i32; 8] = [-9, -8, -7, -1, 1, 7, 8, 9];
const CORNERS: u64 = 0x8100_0000_0000_0081;

// Bit 0 is the top left. Clear the departing file before each sideways step.
#[inline(always)]
fn step(bits: u64, d: i32) -> u64 {
    let source = match d {
        -9 | -1 | 7 => bits & 0xfefe_fefe_fefe_fefe,
        -7 | 1 | 9 => bits & 0x7f7f_7f7f_7f7f_7f7f,
        _ => bits,
    };
    if d < 0 { source >> -d } else { source << d }
}

#[derive(Clone, Copy)]
struct Board {
    us: u64,
    them: u64,
}

const START: Board = Board {
    us: (1 << 28) | (1 << 35),
    them: (1 << 27) | (1 << 36),
};

impl Board {
    fn swapped(self) -> Self {
        Self {
            us: self.them,
            them: self.us,
        }
    }

    fn moves(self) -> u64 {
        let mut destinations = 0;
        for d in DIRECTIONS {
            // At most six opposing discs fit between a pair of endpoints.
            let mut run = step(self.us, d) & self.them;
            for _ in 1..6 {
                run |= step(run, d) & self.them;
            }
            destinations |= step(run, d);
        }
        destinations & !(self.us | self.them)
    }

    // Work backwards from a single legal destination to find the bracketed lines.
    fn place(self, bit: u64) -> Self {
        let mut take = 0;
        for d in DIRECTIONS {
            let mut here = step(bit, d);
            let mut line = 0;
            while here & self.them != 0 {
                line |= here;
                here = step(here, d);
            }
            if here & self.us != 0 {
                take |= line;
            }
        }
        debug_assert!(take != 0 && bit & (self.us | self.them) == 0);
        Self {
            us: self.them ^ take,
            them: self.us | bit | take,
        }
    }

    fn play(self, square: u32) -> Result<Self, &'static str> {
        let moves = self.moves();
        match square {
            0..64 if moves & (1 << square) != 0 => Ok(self.place(1 << square)),
            64 if moves == 0 && self.swapped().moves() != 0 => Ok(self.swapped()),
            _ => Err("illegal placement or pass"),
        }
    }

    fn payoff(self) -> i8 {
        self.us.count_ones().cmp(&self.them.count_ones()) as i8
    }

    // Search with alpha-beta pruning. Two blocked players end the game.
    fn solve(self, mut alpha: i8, beta: i8, passed: bool) -> i8 {
        let mut choices = self.moves();
        if choices == 0 {
            return if passed || self.us | self.them == u64::MAX {
                self.payoff()
            } else {
                -self.swapped().solve(-beta, -alpha, true)
            };
        }
        while choices != 0 {
            let corners = choices & CORNERS;
            let candidates = if corners != 0 { corners } else { choices };
            let bit = 1_u64 << candidates.trailing_zeros();
            choices ^= bit;
            let child = self.place(bit);
            let value = if child.us | child.them == u64::MAX {
                -child.payoff()
            } else {
                -child.solve(-beta, -alpha, false)
            };
            alpha = alpha.max(value);
            if alpha >= beta {
                break;
            }
        }
        alpha
    }
}

fn replay(path: &str) -> Result<(Board, usize), &'static str> {
    let mut board = START;
    let mut ply = 0;
    for code in path.split(',') {
        if !code.bytes().all(|b| b.is_ascii_digit()) {
            return Err("nondecimal square");
        }
        board = board.play(code.parse().map_err(|_| "invalid square")?)?;
        ply += 1;
    }
    let empty = (!(board.us | board.them)).count_ones();
    if !(8..=10).contains(&empty) || board.moves().count_ones() < 2 {
        return Err("root outside study");
    }
    Ok((board, ply))
}

fn evaluate(line: &str, out: &mut impl Write) -> io::Result<()> {
    let invalid = |msg| io::Error::new(io::ErrorKind::InvalidData, msg);
    let (id, path) = line
        .split_once('\t')
        .ok_or_else(|| invalid("missing path"))?;
    if id.is_empty() || id.contains(char::is_whitespace) {
        return Err(invalid("invalid ID"));
    }
    let (board, ply) = replay(path).map_err(invalid)?;
    write!(out, "{id}\t{:016x}\t{:016x}\t{ply}\t", board.us, board.them)?;
    let mut moves = board.moves();
    while moves != 0 {
        let square = moves.trailing_zeros();
        moves &= moves - 1;
        // Each legal placement gets a fresh full outcome window.
        let value = -board.place(1 << square).solve(-1, 1, false);
        write!(out, "{square}:{value}")?;
        if moves != 0 {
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

    #[test]
    fn start_and_invalid_paths() {
        assert_eq!(START.moves(), (1 << 19) | (1 << 26) | (1 << 37) | (1 << 44));
        for square in [0, 27, 64, 65, u32::MAX] {
            assert!(START.play(square).is_err());
        }
        for bad in ["", "19", "19,19", "64", "65", "-1", "27", "19,,26"] {
            assert!(replay(bad).is_err());
        }
        assert!(START.play(19).is_ok());
    }

    #[test]
    fn no_wrapping_in_either_direction() {
        for square in 0..64 {
            for dy in -1..=1 {
                for dx in -1..=1 {
                    if dy == 0 && dx == 0 {
                        continue;
                    }
                    let y = square / 8 + dy;
                    let x = square % 8 + dx;
                    let expected = if (0..8).contains(&x) && (0..8).contains(&y) {
                        1 << (8 * y + x)
                    } else {
                        0
                    };
                    assert_eq!(step(1 << square, 8 * dy + dx), expected);
                }
            }
        }
        let board = Board { us: 1, them: 126 };
        assert_eq!(board.moves(), 128);
        assert_eq!(board.place(128).them, 255);
    }

    #[test]
    fn simultaneous_capture_from_a_corner() {
        let board = Board {
            us: (1 << 2) | (1 << 16) | (1 << 18),
            them: (1 << 1) | (1 << 8) | (1 << 9),
        };
        let after = board.play(0).unwrap();
        assert_eq!(after.us, 0);
        assert_eq!(after.them, 1 | board.us | board.them);
    }

    #[test]
    fn pass_and_early_terminal() {
        let board = Board { us: 2, them: !3 };
        assert_eq!(board.moves(), 0);
        assert_eq!(board.swapped().moves(), 1);
        assert_eq!(board.solve(-1, 1, false), -1);
        let tied = Board {
            us: 1,
            them: 1 << 63,
        };
        assert!(tied.play(64).is_err());
        assert_eq!(tied.solve(-1, 1, false), 0);
    }

    #[test]
    fn exhaustive_grid_reference_with_a_forced_pass() -> io::Result<()> {
        // Obtained with separate coordinate scans and a full minimax search.
        let path = concat!(
            "44,45,19,52,60,59,46,61,64,38,54,47,63,62,58,43,50,26,31,42,34,20,53,30,25,41,",
            "49,11,18,16,4,33,48,17,10,40,8,37,24,56,22,3,2,1,51,5,32,55,39,23,15,0,29",
        );
        let mut out = Vec::new();
        evaluate(&format!("sample\t{path}"), &mut out)?;
        assert_eq!(
            out,
            b"sample\t015f010501190d3f\tfca0fefafec68000\t53\t9:1,14:0,21:-1\n"
        );
        assert!(replay(&path.replace("64,", "")).is_err());
        Ok(())
    }
}
