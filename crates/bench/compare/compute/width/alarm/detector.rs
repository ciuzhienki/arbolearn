//! Prepare every preferred set before the action and round all capital down.

pub const STARTS: usize = 9;
pub const WIDTH: usize = 16;
pub const TOTAL: usize = STARTS + 2;
pub const LIMIT: usize = 24;
pub const BORDER: u64 = 0xff81_8181_8181_81ff;
const UNIT: u64 = 1 << 32;
const THRESHOLD: u64 = 40 * UNIT;
const MAXIMUM: u64 = THRESHOLD * (WIDTH * STARTS) as u64;

pub fn point(square: u8) -> (i16, i16) {
    (i16::from(square / 8), i16::from(square % 8))
}

pub fn neighbors(square: u8) -> u64 {
    let (r, c) = point(square);
    let mut mask = 0;
    for i in (r - 1).max(0)..=(r + 1).min(7) {
        for j in (c - 1).max(0)..=(c + 1).min(7) {
            mask |= 1 << (8 * i + j);
        }
    }
    mask & !(1 << square)
}

pub struct Frame {
    legal: u64,
    sets: [u64; WIDTH],
}

impl Frame {
    pub fn prepare(moves: &[u8], us: u64, them: u64, last: Option<u8>) -> Self {
        let n = moves.len();
        assert!((2..=64).contains(&n));
        let mut features = [[0; 4]; 64];
        let mut legal = 0;
        for (i, &action) in moves.iter().enumerate() {
            let (r, c) = point(action);
            let nearby = neighbors(action);
            let distance = last.map_or(0, |p| {
                let (x, y) = point(p);
                (r - x).pow(2) + (c - y).pow(2)
            });
            features[i] = [
                (2 * r - 7).pow(2) + (2 * c - 7).pow(2),
                distance,
                (nearby & us).count_ones() as i16,
                (nearby & them).count_ones() as i16,
            ];
            legal |= 1 << action;
        }
        let mut sets = [0; WIDTH];
        for (j, mask) in sets.iter_mut().enumerate() {
            let mut ordered = [0; 64];
            let sign = if j % 2 == 0 { 1 } else { -1 };
            for (value, row) in ordered.iter_mut().zip(&features[..n]) {
                *value = sign * row[j / 4];
            }
            let index = n - if j % 4 < 2 { 1 } else { n.div_ceil(4) };
            let cutoff = *ordered[..n].select_nth_unstable(index).1;
            for (&action, row) in moves.iter().zip(&features) {
                if sign * row[j / 4] >= cutoff {
                    *mask |= 1 << action;
                }
            }
        }
        Self { legal, sets }
    }
}

#[derive(Clone, Copy)]
struct Factor {
    numerator: u128,
    denominator: u128,
}

impl Factor {
    fn new(legal: u64, preferred: u64, action: u8) -> Self {
        let chosen = 1u64 << action;
        let m = u128::from(legal.count_ones());
        let r = u128::from((legal & (chosen - 1)).count_ones());
        let mass = (1u128 << 64) / m + u128::from(r < (1u128 << 64) % m);
        let set = if preferred == 0 { legal } else { preferred };
        let k = u128::from(set.count_ones());
        Self {
            numerator: (k + 3 * m * u128::from(set & chosen != 0)) << 64,
            denominator: 4 * m * k * mass,
        }
    }

    fn apply(self, w: u64) -> u64 {
        // Even the largest component times the largest numerator fits in 118 bits.
        (u128::from(w) * self.numerator / self.denominator).min(u128::from(MAXIMUM)) as u64
    }
}

pub struct Detector {
    single: [[u64; WIDTH]; STARTS],
    mixture: [u64; WIDTH],
    rim: u64,
    pub first: [u8; TOTAL],
}

impl Detector {
    pub fn new() -> Self {
        Self {
            single: [[UNIT; WIDTH]; STARTS],
            mixture: [0; WIDTH],
            rim: 0,
            first: [0; TOTAL],
        }
    }

    pub fn update(&mut self, frame: Frame, action: u8, t: usize) {
        assert!(frame.legal & (1 << action) != 0 && (1..=LIMIT).contains(&t));
        let cash = if t <= STARTS { UNIT } else { 0 };
        let reserve = STARTS.saturating_sub(t) as u64 * UNIT;
        let factors = frame.sets.map(|set| Factor::new(frame.legal, set, action));
        for i in 0..STARTS.min(t) {
            if self.first[i] == 0 {
                for (w, f) in self.single[i].iter_mut().zip(factors) {
                    *w = f.apply(*w);
                }
                if self.single[i].iter().sum::<u64>() >= THRESHOLD * WIDTH as u64 {
                    self.first[i] = t as u8;
                }
            }
        }
        if self.first[STARTS] == 0 {
            for (w, f) in self.mixture.iter_mut().zip(factors) {
                *w = f.apply(*w + cash);
            }
            if self.mixture.iter().sum::<u64>() + reserve * WIDTH as u64 >= MAXIMUM {
                self.first[STARTS] = t as u8;
            }
        }
        if self.first[STARTS + 1] == 0 {
            let f = Factor::new(frame.legal, frame.legal & BORDER, action);
            self.rim = f.apply(self.rim + cash);
            if self.rim + reserve >= THRESHOLD * STARTS as u64 {
                self.first[STARTS + 1] = t as u8;
            }
        }
    }
}

/// Recorded public inputs for timing an individual detector to its first stop.
pub struct Turn {
    pub moves: Vec<u8>,
    pub us: u64,
    pub them: u64,
    pub last: Option<u8>,
    pub action: u8,
}

pub fn replay(turns: &[Turn], index: usize) -> u8 {
    let mixture = index >= STARTS;
    let mut wealth = if mixture { [0; WIDTH] } else { [UNIT; WIDTH] };
    let delay = if mixture { 0 } else { index };
    for (j, event) in turns.iter().enumerate().skip(delay) {
        let cash = if mixture && j < STARTS { UNIT } else { 0 };
        let reserve = if mixture {
            STARTS.saturating_sub(j + 1) as u64 * UNIT
        } else {
            0
        };
        if index == STARTS + 1 {
            let legal = event.moves.iter().fold(0u64, |mask, &a| mask | (1 << a));
            let factor = Factor::new(legal, legal & BORDER, event.action);
            wealth[0] = factor.apply(wealth[0] + cash);
            if wealth[0] + reserve >= THRESHOLD * STARTS as u64 {
                return (j + 1) as u8;
            }
        } else {
            let frame = Frame::prepare(&event.moves, event.us, event.them, event.last);
            for (w, set) in wealth.iter_mut().zip(frame.sets) {
                let factor = Factor::new(frame.legal, set, event.action);
                *w = factor.apply(*w + cash);
            }
            let threshold = if mixture {
                MAXIMUM
            } else {
                THRESHOLD * WIDTH as u64
            };
            if wealth.iter().sum::<u64>() + reserve * WIDTH as u64 >= threshold {
                return (j + 1) as u8;
            }
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_null_mass_and_rounding() {
        let set = 0b10011;
        let a = Factor::new(set, set, 0);
        let b = Factor::new(set, set, 4);
        assert_eq!(a.denominator, b.denominator + 36);
        assert_eq!(a.apply(UNIT), UNIT - 1);
        assert_eq!(b.apply(UNIT), UNIT);
        assert_eq!(Factor::new(u64::MAX, 1, 0).apply(MAXIMUM + UNIT), MAXIMUM);
        assert_eq!(Factor::new(u64::MAX, 1, 3).apply(UNIT), UNIT / 4);
    }

    #[test]
    fn preferred_set_includes_ties() {
        let frame = Frame::prepare(&[0, 7, 27, 28, 35, 36, 56, 63], 0, 0, None);
        assert_eq!(frame.sets[0], 0x8100_0000_0000_0081);
        assert_eq!(frame.sets[1], 0x0000_0018_1800_0000);
        assert_eq!(frame.sets[2], frame.sets[0]);
        assert!(frame.sets[4..].iter().all(|&s| s == frame.legal));
    }

    #[test]
    fn first_crossing_is_final_and_resets_are_paid() {
        let mut state = Detector::new();
        for t in 1..=LIMIT {
            state.update(
                Frame {
                    legal: u64::MAX,
                    sets: [1; WIDTH],
                },
                if t <= 2 { 0 } else { 2 },
                t,
            );
        }
        assert_eq!(state.first[0], 1);
        assert_eq!(state.first[1], 2);
        assert_eq!(state.first[STARTS], 2);
        assert!(state.first[2..STARTS].iter().all(|&t| t == 0));
    }
}
