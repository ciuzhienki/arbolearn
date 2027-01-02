//! Optional features derived from the same two bit planes as the network.
//! The additional replies adapter uses one move of the rules at the root. Neither adapter calls a solver at inference.
use super::*;
use arbolearn::root::PriorExample;

#[path = "board/replies.rs"]
pub(super) mod replies;

const CORNERS: u64 = 0x8100_0000_0000_0081;
const EDGES: u64 = 0xff81_8181_8181_81ff;
const C: u64 = 0x4281_0000_0000_8142;
const X: u64 = 0x0042_0000_0000_4200;

fn horizontal(x: u64) -> u64 {
    ((x & 0x7f7f_7f7f_7f7f_7f7f) << 1) | ((x & 0xfefe_fefe_fefe_fefe) >> 1)
}

fn adjacent(x: u64) -> u64 {
    let sides = horizontal(x);
    let rows = x | sides;
    sides | (rows << 8) | (rows >> 8)
}

fn count(x: u64) -> f64 {
    f64::from(x.count_ones())
}

// Discs on an unbroken edge segment of the same color as the occupied corner can no longer be flipped.
fn anchors(bits: u64) -> u64 {
    let corners = bits & CORNERS;
    let mut rows = corners;
    let mut cols = corners;
    for _ in 0..7 {
        rows |= horizontal(rows) & bits;
        cols |= ((cols << 8) | (cols >> 8)) & bits;
    }
    rows | cols
}

pub(super) const WIDTH: usize = 23;
pub(super) type Inputs = [f64; WIDTH];

pub(super) fn inputs(state: &Othello, context: Features) -> Inputs {
    let [v, bias, width, c, vw, vc] = context;
    let (own, opp) = (state.own(), state.opp());
    let empty = !(own | opp);
    let next = adjacent(empty);
    let open = adjacent(empty & CORNERS);
    let available = state.move_mask();
    let other = state.opponent_moves();
    let balance = |mask| count(own & mask) - count(opp & mask);
    let border = count(anchors(own)) - count(anchors(opp));
    [
        v,
        bias,
        width,
        c,
        vw,
        vc,
        v * v,
        v * v * v,
        count(own) - count(opp),
        balance(CORNERS),
        balance(EDGES),
        border,
        balance(open & C),
        balance(open & X),
        balance(next),
        count(adjacent(opp) & empty) - count(adjacent(own) & empty),
        count(available),
        count(other),
        count(available & CORNERS),
        count(other & CORNERS),
        count(available & !next),
        count(other & !next),
        count(available & other),
    ]
}

const ACTIONS: usize = 13;
type Action = [f64; ACTIONS];
pub(super) type Model = Linear<ACTIONS, 1>;

// A single multiplier on the log prior would give temperature scaling.
// Add position and local occupancy, with the prior as the reference.
fn describe(state: &Othello, mv: Move, log_prior: f64, v: f64) -> Action {
    if mv >= PASS {
        return [0.; ACTIONS];
    }
    let bit = 1_u64 << mv;
    let surrounding = adjacent(bit);
    let empty = !(state.own() | state.opp());
    let risky = surrounding & CORNERS & empty != 0;
    [
        log_prior,
        log_prior * v,
        log_prior * log_prior,
        count(bit & CORNERS),
        count(bit & EDGES),
        count(bit & X),
        count(bit & C),
        f64::from(risky) * count(bit & X),
        f64::from(risky) * count(bit & C),
        count(surrounding & state.own()),
        count(surrounding & state.opp()),
        f64::from(surrounding & empty == 0),
        count(state.flips(mv)),
    ]
}

#[derive(Default)]
pub(super) struct Row<const N: usize = ACTIONS> {
    scores: Vec<[f64; N]>,
    prior: Vec<f64>,
}

impl Row {
    pub(super) fn record(&mut self, state: &Othello, row: &Evaluation) -> Result<()> {
        self.record_with(state, row, describe)
    }
}

impl<const N: usize> Row<N> {
    fn record_with(
        &mut self,
        state: &Othello,
        row: &Evaluation,
        mut encode: impl FnMut(&Othello, Move, f64, f64) -> [f64; N],
    ) -> Result<()> {
        if row.priors.len() != row.actions.len() {
            return Err("mismatched policy width".into());
        }
        self.scores.clear();
        self.prior.clear();
        let peak = f64::from(row.priors.iter().copied().fold(0., f32::max));
        for (&a, &prior) in row.actions.iter().zip(&row.priors) {
            let p = f64::from(prior);
            self.prior.push(p);
            let centered = if p > 0. { (p / peak).ln() } else { 0. };
            self.scores
                .push(encode(state, a, centered, row.value.of(state.to_move())));
        }
        Ok(())
    }

    pub(super) fn write(
        &self,
        model: &Linear<N, 1>,
        step: PriorUpdate,
        probabilities: &mut [f64],
    ) -> Result<()> {
        Ok(model.write_policy_with(&self.scores, &self.prior, step, probabilities)?)
    }
}

pub(super) fn train<const N: usize>(data: &[(Row<N>, Vec<f64>)]) -> Result<Linear<N, 1>> {
    let rows = data
        .iter()
        .map(|(row, y)| PriorExample {
            scores: &row.scores,
            prior: &row.prior,
            target: y,
        })
        .collect::<Vec<_>>();
    Ok(Linear::fit_policy(&rows, 2.)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::symmetry::Symmetry;

    #[test]
    fn no_row_wrap_or_turn_at_an_edge() {
        assert_eq!(adjacent(1), 0x302);
        assert_eq!(adjacent(0x80), 0xc040);
        assert_eq!(anchors(0x0707), 0x0107);
        assert_eq!(anchors(u64::MAX), EDGES);
        assert_eq!(anchors(0xff00), 0);
        assert_eq!(anchors(0xef), 0xef);
    }

    #[test]
    fn inputs_commute_with_all_eight_orientations() -> Result<()> {
        for case in dataset(28, 13537)? {
            let root = case.root;
            let board = root.state;
            let x = features(0.23, &[0.1, 0.9])?;
            for i in 0..8 {
                let symmetry = Symmetry::at(i, 0);
                let other = symmetry.apply(board);
                assert_eq!(inputs(&board, x), inputs(&other, x));
                for &a in &root.actions {
                    assert_eq!(
                        describe(&board, a, -0.4, 0.23),
                        describe(&other, symmetry.action(a), -0.4, 0.23)
                    );
                }
            }
        }
        Ok(())
    }
}
