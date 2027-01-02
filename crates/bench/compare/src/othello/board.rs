//! Rules shared by the comparison harness and the endgame viewer. Bit `8 * row + column` has column zero on the A file.

#[path = "select.rs"]
mod select;
#[path = "state.rs"]
mod state;

// A horizontal or diagonal capture can start or end on the A or H file. A disc between those endpoints cannot. Mask that file pair once before extending any rays.
const MIDDLE_FILES: u64 = 0x7e7e_7e7e_7e7e_7e7e;

/// Contiguous rival discs in opposite directions from one or more origins. A successful ray can capture at most six. Reach the first two squares individually and the next four in adjacent pairs.
#[inline]
fn runs<const D: u32>(origin: u64, other: u64) -> (u64, u64) {
    let mut high = (origin << D) & other;
    let mut low = (origin >> D) & other;
    high |= (high << D) & other;
    low |= (low >> D) & other;
    let ahead = other & (other << D);
    let behind = other & (other >> D);
    for _ in 0..2 {
        high |= (high << (2 * D)) & ahead;
        low |= (low >> (2 * D)) & behind;
    }
    (high, low)
}

#[inline]
fn ends<const D: u32>(own: u64, other: u64) -> u64 {
    let (high, low) = runs::<D>(own, other);
    (high << D) | (low >> D)
}

// Four increasing directions and their four opposites, excluding the starting square. Each square uses 64 bytes for all eight rays.
static RAYS: [[u64; 8]; 64] = {
    let mut table = [[0; 8]; 64];
    let directions = [
        (1, 0),
        (-1, 1),
        (0, 1),
        (1, 1),
        (-1, 0),
        (1, -1),
        (0, -1),
        (-1, -1),
    ];
    let mut origin = 0;
    while origin < 64 {
        let mut i = 0;
        while i < directions.len() {
            let (dx, dy) = directions[i];
            let mut x = origin as i32 % 8 + dx;
            let mut y = origin as i32 / 8 + dy;
            while x >= 0 && x < 8 && y >= 0 && y < 8 {
                table[origin][i] |= 1 << (8 * y + x);
                x += dx;
                y += dy;
            }
            i += 1;
        }
        origin += 1;
    }
    table
};

/// A position: the discs of the player to move, those of the opponent, whose turn it is, and the count of consecutive passes.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Othello {
    pub own: u64,
    pub opp: u64,
    /// 0 when Black is to move, 1 when White is.
    pub to_move: u8,
    pub passes: u8,
}

/// A move: a square from 0 to 63, or 64 for a pass.
pub type Move = u8;
pub const PASS: Move = 64;

impl Othello {
    /// The standard starting position, Black to move.
    pub fn new() -> Self {
        Self {
            own: (1 << 28) | (1 << 35),
            opp: (1 << 27) | (1 << 36),
            to_move: 0,
            passes: 0,
        }
    }

    /// The squares where the player to move can place a disc.
    pub fn move_mask(&self) -> u64 {
        let sides = self.opp & MIDDLE_FILES;
        let destinations = ends::<1>(self.own, sides)
            | ends::<7>(self.own, sides)
            | ends::<8>(self.own, self.opp)
            | ends::<9>(self.own, sides);
        destinations & !(self.own | self.opp)
    }

    /// Discs turned over by a placement. A pass or an illegal square captures nothing.
    pub fn flips(&self, mv: Move) -> u64 {
        if mv >= PASS || self.is_over() || (self.own | self.opp) & (1 << mv) != 0 {
            return 0;
        }
        let rays = &RAYS[mv as usize];
        let mut flips = 0;
        // The first square past a run of opposing discs must be ours. Keep just the squares between it and the origin.
        for &ray in &rays[..4] {
            let stops = ray & !self.opp;
            let end = (stops & stops.wrapping_neg()) & self.own;
            flips |= ray & end.saturating_sub(1);
        }
        for &ray in &rays[4..] {
            let stops = ray & !self.opp;
            let end = stops.checked_ilog2().map_or(0, |i| 1_u64 << i) & self.own;
            flips |= ray & (end.wrapping_neg() << 1);
        }
        flips
    }

    /// The disc difference from the view of Black, once the game is over.
    pub fn black_lead(&self) -> i32 {
        let own = self.own.count_ones() as i32;
        let opp = self.opp.count_ones() as i32;
        if self.to_move == 0 {
            own - opp
        } else {
            opp - own
        }
    }

    /// Whether the game has ended: two passes in a row.
    pub fn is_over(&self) -> bool {
        self.passes >= 2
    }

    /// Appends the legal moves: placements in increasing square order, or a single pass when there is none.
    pub fn legal_moves(&self, out: &mut Vec<Move>) {
        if self.is_over() {
            return;
        }
        let mut mask = self.move_mask();
        if mask == 0 {
            out.push(PASS);
            return;
        }
        out.reserve(mask.count_ones() as usize);
        while mask != 0 {
            out.push(mask.trailing_zeros() as Move);
            mask &= mask - 1;
        }
    }

    /// Plays a legal move.
    pub fn play(&mut self, mv: Move) {
        if mv == PASS {
            self.passes += 1;
        } else {
            let square = 1_u64 << mv;
            let flips = self.flips(mv);
            self.own |= square | flips;
            self.opp &= !flips;
            self.passes = 0;
        }
        std::mem::swap(&mut self.own, &mut self.opp);
        self.to_move ^= 1;
    }
}

#[cfg(test)]
#[path = "checks.rs"]
mod checks;
