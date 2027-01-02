//! Board invariants for the two value heads and reply features for the root prior. Only the prior needs successor states.

use super::*;

const LEFT: u64 = 0x0101_0101_0101_0101;
const RIGHT: u64 = LEFT << 7;
const ENDS: u64 = 0xff00_0000_0000_00ff;

fn neighbors<const STEP: u32>(x: u64) -> u64 {
    match STEP {
        1 | 9 => (x << STEP) & !LEFT | (x >> STEP) & !RIGHT,
        7 => (x << STEP) & !RIGHT | (x >> STEP) & !LEFT,
        8 => (x << STEP) | (x >> STEP),
        _ => unreachable!(),
    }
}

// An empty square cannot enter a full line. At either end of an axis the disc cannot be bracketed along that axis either.
fn closed<const STEP: u32>(mut empty: u64, ends: u64) -> u64 {
    for _ in 0..7 {
        empty |= neighbors::<STEP>(empty);
    }
    ends | !empty
}

struct Lines([u64; 4]);

impl Lines {
    fn new(empty: u64) -> Self {
        Self([
            closed::<1>(empty, LEFT | RIGHT),
            closed::<8>(empty, ENDS),
            closed::<7>(empty, EDGES),
            closed::<9>(empty, EDGES),
        ])
    }

    // Sufficient condition. A same-color neighbor known to remain in place protects this disc along their common axis. Add a disc only after all four axes are protected.
    fn stable(&self, bits: u64) -> u64 {
        let [rows, cols, diag, anti] = self.0;
        let mut safe = rows & cols & diag & anti & bits;
        loop {
            let next = bits
                & (rows | neighbors::<1>(safe))
                & (cols | neighbors::<8>(safe))
                & (diag | neighbors::<7>(safe))
                & (anti | neighbors::<9>(safe));
            if next == safe {
                return safe;
            }
            safe = next;
        }
    }
}

// Partition the empty squares by side adjacency. Diagonally touching regions have separate parities.
fn odd_regions(mut empty: u64) -> u64 {
    let mut odd = 0;
    while empty != 0 {
        let mut region = empty & empty.wrapping_neg();
        loop {
            let next = region | (horizontal(region) | neighbors::<8>(region)) & empty;
            if region == next {
                break;
            }
            region = next;
        }
        if region.count_ones() % 2 == 1 {
            odd |= region;
        }
        empty &= !region;
    }
    odd
}

fn other(state: &Othello) -> u64 {
    state.opponent_moves()
}

pub(in super::super) const WIDTH: usize = super::WIDTH + 14;
pub(in super::super) type Inputs = [f64; WIDTH];

pub(in super::super) fn inputs(state: &Othello, context: Features) -> Inputs {
    let mut x = [0.; WIDTH];
    x[..super::WIDTH].copy_from_slice(&super::inputs(state, context));
    let empty = !(state.own() | state.opp());
    let odd = odd_regions(empty);
    let lines = Lines::new(empty);
    let own = lines.stable(state.own());
    let opp = lines.stable(state.opp());
    let my = state.move_mask();
    let their = other(state);
    let diff = count(own) - count(opp);
    let mobility = count(my) - count(their);
    let isolated = empty & !(horizontal(empty) | neighbors::<8>(empty));
    x[super::WIDTH..].copy_from_slice(&[
        diff,
        count(own & !EDGES) - count(opp & !EDGES),
        count(their & !my & CORNERS),
        count(my & odd),
        count(their & odd),
        count(my & odd & !their),
        count(their & odd & !my),
        count(my & isolated),
        count(their & isolated),
        count(my & EDGES),
        count(their & EDGES),
        count(my & !their & CORNERS),
        diff * context[0].abs(),
        mobility * context[0].abs(),
    ]);
    x
}

const N: usize = ACTIONS + 12;
pub(in super::super) type Policy = Linear<N, 1>;
pub(in super::super) type Moves = Row<N>;

impl Moves {
    pub(in super::super) fn record_replies(
        &mut self,
        state: &Othello,
        row: &Evaluation,
    ) -> Result<()> {
        let odd = odd_regions(!(state.own() | state.opp()));
        let opponent = other(state);
        self.record_with(state, row, |s, a, log_p, v| {
            let mut x = [0.; N];
            if a >= PASS {
                return x;
            }
            x[..ACTIONS].copy_from_slice(&describe(s, a, log_p, v));
            let mut child = *s;
            child.play(a);
            let replies = child.move_mask();
            let follow = other(&child);
            let empty = !(child.own() | child.opp());
            let lines = Lines::new(empty);
            let placement = 1_u64 << a;
            x[ACTIONS..].copy_from_slice(&[
                f64::from(odd & placement != 0),
                f64::from(opponent & placement != 0),
                count(replies),
                count(follow),
                count(replies & CORNERS),
                count(follow & CORNERS),
                count(replies & EDGES),
                count(replies & !follow),
                count(replies & odd_regions(empty)),
                f64::from(replies == 0),
                count(lines.stable(child.opp())),
                count(lines.stable(child.own())),
            ]);
            x
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::Symmetry;

    #[test]
    fn regions_respect_diagonals_file_boundaries_and_long_paths() {
        assert_eq!(odd_regions(1 | 1 << 9), 1 | 1 << 9);
        assert_eq!(odd_regions(1 << 7 | 1 << 8), 1 << 7 | 1 << 8);
        assert_eq!(odd_regions(0x307), 0x307);
        assert_eq!(odd_regions(0x307 | 3 << 48), 0x307);
        assert_eq!(odd_regions(u64::MAX), 0);
        assert_eq!(odd_regions(!1), !1);
    }

    #[test]
    fn a_stable_disc_survives_every_reply_and_stays_protected() -> Result<()> {
        let mut states = dataset(30, 615728)?
            .into_iter()
            .map(|c| c.root.state)
            .collect::<Vec<_>>();
        states.push(Othello::new());
        let mut played = 0;
        let mut certified = 0;
        for mut state in states {
            let mut actions = Vec::new();
            while !state.is_over() {
                let lines = Lines::new(!(state.own() | state.opp()));
                let my = lines.stable(state.own());
                let their = lines.stable(state.opp());
                assert_eq!(anchors(state.own()) & !my, 0);
                assert_eq!(anchors(state.opp()) & !their, 0);
                actions.clear();
                state.legal_moves(&mut actions);
                for &a in &actions {
                    let mut child = state;
                    child.play(a);
                    let new = Lines::new(!(child.own() | child.opp()));
                    assert_eq!(my & !new.stable(child.opp()), 0);
                    assert_eq!(their & !new.stable(child.own()), 0);
                    certified += (their & !EDGES).count_ones();
                }
                state.play(actions[played % actions.len()]);
                played += 1;
            }
        }
        assert!(certified > 0);
        Ok(())
    }

    #[test]
    fn parity_and_reply_features_commute_with_all_orientations() -> Result<()> {
        let context = features(-0.5, &[0.2, 0.8])?;
        for case in dataset(16, 14569)? {
            let root = case.root;
            let state = root.state;
            let x = inputs(&state, context);
            let row = Evaluation {
                priors: vec![1.; root.actions.len()],
                actions: root.actions,
                value: ZeroSum(0.5),
            };
            let mut reference = Moves::default();
            reference.record_replies(&state, &row)?;
            for i in 0..8 {
                let symmetry = Symmetry::at(i, 0);
                let rotated = symmetry.apply(state);
                assert_eq!(inputs(&rotated, context), x);
                let mut transformed = row.clone();
                transformed
                    .actions
                    .iter_mut()
                    .for_each(|a| *a = symmetry.action(*a));
                let mut actual = Moves::default();
                actual.record_replies(&rotated, &transformed)?;
                assert_eq!(actual.scores, reference.scores);
            }
        }
        Ok(())
    }
}
