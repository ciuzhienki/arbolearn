//! Fit the frozen heads on separate solved positions. Adjust the root policy before allocation and the mover value before any backups.

use super::*;
#[path = "calibration/board.rs"]
mod board;
use board::replies;
#[path = "calibration/signed.rs"]
mod signed;
use arbolearn::{
    driver::Evaluated,
    game::{Game, Utility},
    rl::linear::Linear,
    root::{LogPolicy, PriorUpdate},
};
use signed::Signed;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum DrawLimit {
    Relative(f64),
    Rms(f64),
}

#[path = "calibration/folds.rs"]
mod folds;
pub(super) use folds::{CrossFit, Labels};

#[path = "calibration/policy.rs"]
mod policy;

pub(super) struct Heads {
    policy: Option<Policy>,
    interior_policy: Option<(Policy, f64)>,
    value: ValueMap,
    interior: ValueMap,
}

#[derive(Clone)]
enum Policy {
    Temperature(PriorUpdate),
    Moves(board::Model),
    Replies(replies::Policy),
}

type Evaluation = Evaluated<Move, ZeroSum>;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) enum Fit {
    Affine,
    Context,
    GuardDraws(f64),
    Board { ratio: Option<f64>, moves: bool },
    WinLoss(Option<DrawLimit>),
    Replies(Option<DrawLimit>),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Settings {
    fit: Fit,
    interior_prior: f64,
}

impl From<Fit> for Settings {
    fn from(fit: Fit) -> Self {
        Self {
            fit,
            interior_prior: 0.,
        }
    }
}

impl Settings {
    pub(super) fn parse(args: &[String]) -> Result<(Option<Self>, &[String])> {
        let (fit, args) = Fit::parse(args)?;
        if args.first().is_some_and(|f| f == "--interior-prior") {
            let (Some(fit), [_, scale, more @ ..]) = (fit, args) else {
                return Err("specify a calibration fit followed by --interior-prior SCALE".into());
            };
            let interior_prior: f64 = scale.parse()?;
            if !(0. ..=1.).contains(&interior_prior) {
                return Err("expected interior prior scale in [0, 1]".into());
            }
            Ok((
                Some(Self {
                    fit,
                    interior_prior,
                }),
                more,
            ))
        } else {
            Ok((fit.map(Self::from), args))
        }
    }
}

enum ValueMap {
    Affine([f64; 2]),
    Context(f64, Features),
    Board(f64, board::Inputs),
    WinLoss(Signed<{ board::WIDTH }, { board::WIDTH + 4 }>),
    Replies(Signed<{ replies::WIDTH }, { replies::WIDTH + 4 }>),
}

type Features = [f64; 6];
type Sample<const N: usize> = ([f64; N], [f64; 1], bool);

// The effective number of moves is 1/sum(p²). A uniform policy has concentration zero at every width. Fitting and prediction both use the original policy before any temperature correction.
fn features(v: f64, policy: &[f32]) -> Result<Features> {
    let mut mass = 0.;
    let mut squares = 0.;
    for &x in policy {
        let p = f64::from(x);
        if p < 0. || !p.is_finite() {
            return Err("invalid network prior".into());
        }
        mass += p;
        squares += p * p;
    }
    if mass == 0. || !v.is_finite() {
        return Err("missing value or policy support".into());
    }
    let n = policy.len() as f64;
    let c = (1. - mass * mass / (n * squares)).clamp(0., 1.);
    let width = n.ln();
    Ok([v, 1., width, c, v * width, v * c])
}

impl Fit {
    pub(super) fn parse(args: &[String]) -> Result<(Option<Self>, &[String])> {
        Ok(match args {
            [flag, rest @ ..] if flag == "--fit-heads" => (Some(Self::Affine), rest),
            [flag, rest @ ..] if flag == "--fit-context" => (Some(Self::Context), rest),
            [flag, rest @ ..]
                if matches!(
                    flag.as_str(),
                    "--guard-draws"
                        | "--fit-board"
                        | "--fit-moves"
                        | "--fit-win-loss"
                        | "--fit-replies"
                ) =>
            {
                if let [option, more @ ..] = rest
                    && option == "--draw-rms"
                {
                    let [s, remaining @ ..] = more else {
                        return Err("expected --draw-rms LIMIT".into());
                    };
                    let r = s.parse()?;
                    if !(0. ..=1.).contains(&r) {
                        return Err("expected an absolute draw RMS in [0, 1]".into());
                    }
                    let limit = Some(DrawLimit::Rms(r));
                    let fit = match flag.as_str() {
                        "--fit-win-loss" => Self::WinLoss(limit),
                        "--fit-replies" => Self::Replies(limit),
                        _ => return Err("--draw-rms needs a signed fit".into()),
                    };
                    return Ok((Some(fit), remaining));
                }
                let (ratio, rest) = match rest {
                    [s, more @ ..] if !s.starts_with("--") => (Some(s.parse()?), more),
                    _ => (None, rest),
                };
                if ratio.is_some_and(|r| !(0. ..=1.).contains(&r)) {
                    return Err("expected a draw RMSE ratio in [0, 1]".into());
                }
                let fit = if flag == "--guard-draws" {
                    Self::GuardDraws(ratio.unwrap_or(1.))
                } else if flag == "--fit-win-loss" {
                    Self::WinLoss(ratio.map(DrawLimit::Relative))
                } else if flag == "--fit-replies" {
                    Self::Replies(ratio.map(DrawLimit::Relative))
                } else {
                    Self::Board {
                        ratio,
                        moves: flag == "--fit-moves",
                    }
                };
                (Some(fit), rest)
            }
            _ => (None, args),
        })
    }

    // On a draw, the target is zero. Guarding a residual fitted around r*v bounds the training draw SSE by r² times the uncorrected SSE.
    // Use the same baseline on every row, also when labels are unknown.
    fn baseline(self) -> f64 {
        match self {
            Self::Affine | Self::WinLoss(_) | Self::Replies(_) => 0.,
            Self::Context => 1.,
            Self::GuardDraws(r) => r,
            Self::Board { ratio, .. } => ratio.unwrap_or(1.),
        }
    }

    fn values(self, len: usize) -> Values {
        match self {
            Self::Affine => Values::Affine(Vec::with_capacity(len)),
            Self::Context => Values::Context(Vec::with_capacity(len), None),
            Self::GuardDraws(r) => Values::Context(Vec::with_capacity(len), Some(r)),
            Self::Board { ratio, .. } => Values::Board(Vec::with_capacity(len), ratio),
            Self::WinLoss(ratio) => Values::WinLoss(Vec::with_capacity(len), ratio),
            Self::Replies(ratio) => Values::Replies(Vec::with_capacity(len), ratio),
        }
    }
}

enum Values {
    Affine(Vec<([f64; 2], [f64; 1])>),
    Context(Vec<Sample<6>>, Option<f64>),
    Board(Vec<Sample<{ board::WIDTH }>>, Option<f64>),
    WinLoss(Vec<(board::Inputs, f64)>, Option<DrawLimit>),
    Replies(Vec<(replies::Inputs, f64)>, Option<DrawLimit>),
}

fn residual<const N: usize>(rows: Vec<Sample<N>>, guard: Option<f64>) -> Result<[f64; N]> {
    let fit = if guard.is_some() {
        Linear::fit_guarded(&rows, 0.25)?
    } else {
        Linear::fit(rows.into_iter().map(|(x, y, _)| (x, y)), 0.25)?
    };
    Ok(fit.weights().map(|[x]| x))
}

impl Values {
    fn record(&mut self, board: &Othello, v: f64, prior: &[f32], target: f64) -> Result<()> {
        let y = |r: Option<f64>| [target - r.unwrap_or(1.) * v];
        match self {
            Self::Affine(rows) => rows.push(([v, 1.], [target])),
            Self::Context(rows, r) => rows.push((features(v, prior)?, y(*r), target == 0.)),
            Self::Replies(rows, _) => {
                rows.push((replies::inputs(board, features(v, prior)?), target))
            }
            Self::WinLoss(rows, _) => {
                rows.push((board::inputs(board, features(v, prior)?), target))
            }
            Self::Board(rows, r) => rows.push((
                board::inputs(board, features(v, prior)?),
                y(*r),
                target == 0.,
            )),
        }
        Ok(())
    }

    fn fit(self, scope: &str) -> Result<ValueMap> {
        Ok(match self {
            Self::Affine(rows) if !rows.is_empty() => {
                ValueMap::Affine(Linear::fit(rows, 0.25)?.weights().map(|[x]| x))
            }
            Self::Context(rows, r) if !rows.is_empty() => {
                ValueMap::Context(r.unwrap_or(1.), residual(rows, r)?)
            }
            Self::Board(rows, r) if !rows.is_empty() => {
                ValueMap::Board(r.unwrap_or(1.), residual(rows, r)?)
            }
            Self::WinLoss(rows, guard) if !rows.is_empty() => {
                ValueMap::WinLoss(Signed::fit(&rows, guard, scope)?)
            }
            Self::Replies(rows, guard) if !rows.is_empty() => {
                ValueMap::Replies(Signed::fit(&rows, guard, scope)?)
            }
            // A panel can have no nonterminal children.
            _ => ValueMap::Affine([1., 0.]),
        })
    }
}

impl ValueMap {
    fn weights(&self) -> Vec<f64> {
        match self {
            Self::Affine(w) => w.to_vec(),
            Self::Context(_, w) => w.to_vec(),
            Self::Board(_, w) => w.to_vec(),
            Self::WinLoss(map) => map.weights(),
            Self::Replies(map) => map.weights(),
        }
    }

    fn predict(&self, state: &Othello, v: f64, priors: &[f32]) -> Result<f64> {
        Ok(match self {
            Self::Affine([scale, offset]) => scale * v + offset,
            Self::Context(r, w) => {
                let x = features(v, priors)?;
                r * v + x.into_iter().zip(w).map(|(x, a)| a * x).sum::<f64>()
            }
            Self::Replies(map) => map.predict(replies::inputs(state, features(v, priors)?)),
            Self::WinLoss(map) => map.predict(board::inputs(state, features(v, priors)?)),
            Self::Board(r, w) => {
                let x = board::inputs(state, features(v, priors)?);
                r * v + x.into_iter().zip(w).map(|(x, a)| a * x).sum::<f64>()
            }
        })
    }
}

impl Heads {
    pub(super) fn fit<M>(
        net: &Prediction<M, Planes>,
        cases: &[Case],
        views: Views,
        settings: impl Into<Settings>,
    ) -> Result<Self> {
        let Settings {
            fit,
            interior_prior,
        } = settings.into();
        let mut roots = fit.values(cases.len());
        let (update, decisions) = policy::train(net, cases, views, fit, Some(&mut roots))?;
        let below = views.below_root();
        let interior_policy = if interior_prior == 0. {
            None
        } else {
            // Child labels describe returns, not the optimal action in the child. Transfer only the policy fitted on separate labelled roots. Re-evaluate them if the views change.
            let model = if below.count() == views.count() {
                update.clone()
            } else {
                policy::train(net, cases, below, fit, None)?.0
            };
            println!("interior_prior={interior_prior} views={}", below.count());
            model.map(|m| (m, interior_prior))
        };

        // Only roots have policy labels. Use all nonterminal children for a separate value fit with the actual interior view count.
        let next = diagnosis::children(cases)?;
        let mut values = fit.values(next.len());
        for chunk in next.chunks(128) {
            let mut inputs = Vec::new();
            let mut labels = Vec::new();
            for (state, y) in chunk {
                if state.outcome().is_none() {
                    inputs.push(state);
                    labels.push(y.of(state.to_move()));
                }
            }
            if inputs.is_empty() {
                continue;
            }
            let rows = views.below_root().predict(net, &inputs)?;
            if inputs.len() != rows.len() {
                return Err("missing child calibration predictions".into());
            }
            for ((state, y), row) in inputs.into_iter().zip(labels).zip(rows) {
                values.record(state, row.value.of(state.to_move()), &row.priors, y)?;
            }
        }
        let value = roots.fit("root")?;
        let interior = values.fit("interior")?;
        let beta = match &update {
            Some(Policy::Temperature(u)) => u.inverse_temperature,
            Some(Policy::Replies(model)) => {
                println!("reply_weights={:?}", model.weights());
                1.
            }
            Some(Policy::Moves(model)) => {
                println!("move_weights={:?}", model.weights());
                1.
            }
            None => 1.,
        };
        println!(
            "calibration roots={} beta={:.8} value={:?} interior={:?} decisions={} baseline={}",
            cases.len(),
            beta,
            value.weights(),
            interior.weights(),
            decisions,
            fit.baseline()
        );
        Ok(Self {
            policy: update,
            interior_policy,
            value,
            interior,
        })
    }

    pub(super) fn apply(
        &self,
        interior: bool,
        states: &[&Othello],
        rows: &mut [Evaluation],
    ) -> Result<()> {
        if rows.len() != states.len() {
            return Err("missing head predictions".into());
        }
        let mut logits = LogPolicy::default();
        let mut probabilities = Vec::new();
        let mut inputs = board::Row::default();
        let mut replies = replies::Moves::default();
        let value = if interior {
            &self.interior
        } else {
            &self.value
        };
        let policy = if interior {
            self.interior_policy.as_ref().map(|(p, step)| (p, *step))
        } else {
            self.policy.as_ref().map(|p| (p, 1.))
        };
        for (state, row) in states.iter().zip(rows) {
            let actor = state.to_move();
            let z = value.predict(state, row.value.of(actor), &row.priors)?;
            if let Some((update, step)) = policy {
                probabilities.resize(row.priors.len(), 0.);
                match update {
                    Policy::Temperature(u) => {
                        logits.record(&row.priors)?;
                        // Interpolate from the original policy in log space.
                        let beta = if step == 1. {
                            u.inverse_temperature
                        } else {
                            1. + step * (u.inverse_temperature - 1.)
                        };
                        logits.write(PriorUpdate::new(beta), &mut probabilities)?;
                    }
                    Policy::Replies(model) => {
                        replies.record_replies(state, row)?;
                        replies.write(model, PriorUpdate::new(step), &mut probabilities)?;
                    }
                    Policy::Moves(model) => {
                        inputs.record(state, row)?;
                        inputs.write(model, PriorUpdate::new(step), &mut probabilities)?;
                    }
                }
                for (slot, &p) in row.priors.iter_mut().zip(&probabilities) {
                    *slot = p as f32;
                }
            }
            if !z.is_finite() {
                return Err("invalid calibrated value".into());
            }
            let bounded = z.clamp(-1., 1.);
            row.value = ZeroSum(if actor == 0 { bounded } else { -bounded });
        }
        Ok(())
    }
}

#[cfg(test)]
#[path = "calibration/tests.rs"]
mod tests;
