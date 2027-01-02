//! Tic-tac-toe, small enough to solve exhaustively in tests.

const LINES: [[usize; 3]; 8] = [
    [0, 1, 2],
    [3, 4, 5],
    [6, 7, 8],
    [0, 3, 6],
    [1, 4, 7],
    [2, 5, 8],
    [0, 4, 8],
    [2, 4, 6],
];

/// A position: each cell empty (0), taken by the first player (1), or by the second (2).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct TicTacToe {
    pub cells: [u8; 9],
    /// 0 when the first player is to move, 1 otherwise.
    pub to_move: u8,
}

impl TicTacToe {
    /// The player, 1 or 2, who owns a full line, if any.
    pub fn winner(&self) -> Option<u8> {
        LINES.iter().find_map(|&[a, b, c]| {
            let v = self.cells[a];
            (v != 0 && v == self.cells[b] && v == self.cells[c]).then_some(v)
        })
    }

    /// Whether the game has ended by a line or a full board.
    pub fn is_over(&self) -> bool {
        self.winner().is_some() || self.cells.iter().all(|&c| c != 0)
    }

    /// Appends the empty cells in increasing order, or nothing when the game is over.
    pub fn legal_moves(&self, out: &mut Vec<u8>) {
        if self.is_over() {
            return;
        }
        out.extend((0..9).filter(|&i| self.cells[i as usize] == 0));
    }

    /// Plays a legal move.
    pub fn play(&mut self, cell: u8) {
        self.cells[cell as usize] = self.to_move + 1;
        self.to_move ^= 1;
    }

    /// The utility for the first player once the game is over: 1, 0, or -1.
    pub fn first_player_utility(&self) -> i32 {
        match self.winner() {
            Some(1) => 1,
            Some(_) => -1,
            None => 0,
        }
    }

    /// The exact value for the first player under perfect play, by exhaustive minimax.
    pub fn minimax(&self) -> i32 {
        if self.is_over() {
            return self.first_player_utility();
        }
        let mut moves = Vec::new();
        self.legal_moves(&mut moves);
        let values = moves.iter().map(|&m| {
            let mut next = *self;
            next.play(m);
            next.minimax()
        });
        if self.to_move == 0 {
            values.max().unwrap_or(0)
        } else {
            values.min().unwrap_or(0)
        }
    }
}

impl crate::game::Game for TicTacToe {
    type Action = u8;
    type Utility = crate::game::ZeroSum;

    fn to_move(&self) -> crate::game::Player {
        self.to_move
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        self.legal_moves(out);
    }

    fn play(&mut self, action: u8) {
        TicTacToe::play(self, action);
    }

    fn key(&self) -> Option<u128> {
        // Exact: three states per cell in base 3, then the player to move.
        let cells = self
            .cells
            .iter()
            .fold(0_u128, |acc, &c| acc * 3 + u128::from(c));
        Some(cells * 2 + u128::from(self.to_move))
    }

    fn outcome(&self) -> Option<crate::game::ZeroSum> {
        self.is_over()
            .then(|| crate::game::ZeroSum(f64::from(self.first_player_utility())))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn perfect_play_is_a_draw() {
        assert_eq!(TicTacToe::default().minimax(), 0);
    }

    #[test]
    fn a_completed_line_wins() {
        let mut t = TicTacToe::default();
        for cell in [0, 3, 1, 4, 2] {
            t.play(cell);
        }
        assert_eq!(t.winner(), Some(1));
        assert!(t.is_over());
        assert_eq!(t.first_player_utility(), 1);
    }
}
