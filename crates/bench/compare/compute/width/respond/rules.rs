//! Public evidence and simulated moves use the same legal preference sets.

use super::{
    Move, Othello, Rng,
    detector::{self, BORDER, Turn, neighbors, point},
};

pub type Forecast = [f64; 8];
pub const CHANGED: Forecast = [0., 1., 1., 1., 1., 1., 1., 0.];
pub const PRIOR: Forecast = [6., 1., 1., 1., 1., 1., 1., 0.];

pub fn only(rule: usize) -> Forecast {
    let mut f = [0.; 8];
    f[rule] = 1.;
    f
}

pub fn draw(forecast: &Forecast, word: u64) -> usize {
    let mut left = (word >> 11) as f64 * 2f64.powi(-53) * forecast.iter().sum::<f64>();
    let mut last = 0;
    for (i, &mass) in forecast.iter().enumerate() {
        if mass > 0. {
            last = i;
            left -= mass;
            if left < 0. {
                return i;
            }
        }
    }
    last
}

fn preferred(board: Othello, legal: u64, rule: usize, last: Option<Move>) -> u64 {
    match rule {
        0 => legal,
        1 | 2 => {
            let available = legal & if rule == 1 { BORDER } else { !BORDER };
            if available == 0 { legal } else { available }
        }
        _ => {
            let mut best = i16::MIN;
            let mut selected = 0;
            let mut left = legal;
            while left != 0 {
                let mv = left.trailing_zeros() as u8;
                left &= left - 1;
                let (r, c) = point(mv);
                let score = match rule {
                    3 | 6 => {
                        let near = neighbors(mv);
                        (near & board.own).count_ones() as i16
                            - (near & board.opp).count_ones() as i16
                    }
                    4 => last.map_or(0, |prev| {
                        let (i, j) = point(prev);
                        -(i - r).abs() - (j - c).abs()
                    }),
                    5 => board.flips(mv).count_ones() as i16,
                    7 => i16::from((r - c).abs() <= 1),
                    _ => unreachable!(),
                };
                if score > best {
                    selected = 0;
                    best = score;
                }
                if score == best {
                    selected |= 1 << mv;
                }
            }
            selected
        }
    }
}

pub fn action(board: Othello, rule: usize, last: Option<Move>, rng: &mut Rng) -> Move {
    let coin = rng.next_u64();
    let word = rng.next_u64();
    if rule == 0 || (rule == 6 && coin % 2 != 0) {
        return board.pick(word);
    }
    let legal = board.move_mask();
    if legal.count_ones() < 2 {
        return legal.trailing_zeros() as Move;
    }
    let mut bits = preferred(board, legal, rule, last);
    for _ in 0..word % u64::from(bits.count_ones()) {
        bits &= bits - 1;
    }
    bits.trailing_zeros() as Move
}

fn mask(choices: &[Move]) -> u64 {
    choices.iter().fold(0, |m, &a| m | (1 << a))
}

fn mass(set: u64, choice: u8) -> u128 {
    let bit = 1 << choice;
    if set & bit == 0 {
        return 0;
    }
    let n = u128::from(set.count_ones());
    let rank = u128::from((set & (bit - 1)).count_ones());
    (1u128 << 64) / n + u128::from(rank < (1u128 << 64) % n)
}

pub fn cue(history: &[Turn]) -> bool {
    let mut count = 0;
    for turn in history {
        let legal = mask(&turn.moves);
        if legal & BORDER != 0 && legal & !BORDER != 0 {
            if (1 << turn.action) & BORDER == 0 {
                return false;
            }
            count += 1;
            if count == 2 {
                return true;
            }
        }
    }
    false
}

/// Integrate the unknown start before normalizing. With at most 20 observations, even a factor of 64 per observation fits comfortably.
pub fn direct(history: &[Turn]) -> Forecast {
    let mut weight = [0.; 8];
    for (t, turn) in history.iter().enumerate() {
        let legal = mask(&turn.moves);
        let base = mass(legal, turn.action);
        let board = Othello {
            own: turn.us,
            opp: turn.them,
            to_move: 0,
            passes: 0,
        };
        for (rule, w) in weight.iter_mut().enumerate().take(7).skip(1) {
            let p = mass(preferred(board, legal, rule, turn.last), turn.action);
            let (n, d) = if rule == 6 {
                (p + base, 2 * base)
            } else {
                (p, base)
            };
            *w = (*w + f64::from(t < detector::STARTS)) * n as f64 / d as f64;
        }
    }
    for value in &mut weight[1..7] {
        *value = (*value + detector::STARTS.saturating_sub(history.len()) as f64)
            / detector::STARTS as f64;
    }
    weight[0] = 6.;
    weight
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn posterior_integrates_the_unseen_starts() {
        assert_eq!(direct(&[]), PRIOR);
        let turn = Turn {
            moves: vec![0, 10],
            us: 0,
            them: 0,
            last: None,
            action: 0,
        };
        let odds = direct(&[turn]);
        assert_eq!(odds[0], 6.);
        assert_eq!(odds[1], 10. / 9.);
        assert_eq!(odds[2], 8. / 9.);
        assert_eq!(odds[4], 1.);
    }

    #[test]
    fn cue_needs_two_real_choices() {
        let turn = |action| Turn {
            moves: vec![0, 10],
            us: 0,
            them: 0,
            last: None,
            action,
        };
        assert!(!cue(&[turn(0)]));
        assert!(cue(&[turn(0), turn(0), turn(10)]));
        assert!(!cue(&[turn(10), turn(0), turn(0)]));
    }

    #[test]
    fn support_and_remainders() {
        let s = 0b110001;
        assert_eq!(mass(s, 0), mass(s, 4) + 1);
        assert_eq!(mass(s, 1), 0);
        for rule in 0..8 {
            assert_eq!(draw(&only(rule), u64::MAX), rule);
        }
        assert_eq!(draw(&PRIOR, 0), 0);
        assert_eq!(draw(&PRIOR, (1u64 << 63) - 1), 0);
        assert_eq!(draw(&PRIOR, 1u64 << 63), 1);
        assert_eq!(draw(&PRIOR, u64::MAX), 6);
    }
}
