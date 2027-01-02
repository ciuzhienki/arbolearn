//! Intervene on the dynamics, the data distribution, and the leaf policy separately.
//! No controller selection. Every row plays on the same starts in the real task.

use super::*;
use arbolearn::rl::{
    control::Boltzmann,
    evaluate_with,
    planning::{Guided, LambdaModel, Model, PriorScope},
};

#[path = "diagnosis.rs"]
pub(super) mod diagnosis;
use std::num::NonZeroU32;

#[derive(Debug, Clone, Copy)]
enum Treatment {
    Original,
    Physics,
    Average,
    Translated,
    Both,
    BothPhysics,
    BothDepth(u32),
    OriginalDepth(u32),
    PositionOnly,
    RestOnly,
    Gumbel,
    Uct,
    Puct,
    Regularized,
    Boundary,
    BoundaryPosition,
    Prior(PriorScope, f64),
    SplitPrior(f64, f64, Option<NonZeroU32>),
    Trace(f64),
    OriginalTrace(f64),
    Penalty(f64),
    Baseline,
}

use Treatment::{
    Average, Baseline, Both, BothDepth, BothPhysics, Boundary, BoundaryPosition, Gumbel, Original,
    OriginalDepth, OriginalTrace, Penalty, Physics, PositionOnly, Prior, Puct, Regularized,
    RestOnly, SplitPrior, Trace, Translated, Uct,
};

fn mean_value(model: &Forecast, state: State) -> f64 {
    0.5 * (model.q(state, 0) + model.q(state, 1))
}

impl Treatment {
    fn leaf(self, model: &Forecast, obs: &View) -> f64 {
        match self {
            Original | OriginalDepth(_) | OriginalTrace(_) | Physics | PositionOnly | RestOnly
            | Translated => model.value(obs),
            Penalty(weight) => {
                // Change the leaf estimate only. Every real or simulated step still pays one.
                mean_value(model, obs.state) - weight * f64::from(obs.state[0]).powi(2)
            }
            Baseline => {
                // Remove the automatic gain from extending a path at the balanced state.
                let ceiling = 1.0 / (1.0 - GAMMA);
                let offset = ceiling - mean_value(model, [0.; 4]);
                (mean_value(model, obs.state) + offset).min(ceiling)
            }
            Average
            | Both
            | BothPhysics
            | BothDepth(_)
            | Gumbel
            | Uct
            | Puct
            | Regularized
            | Prior(_, _)
            | SplitPrior(..)
            | Trace(_)
            | Boundary
            | BoundaryPosition => mean_value(model, obs.state),
        }
    }
}

const PAIRS: [Treatment; 5] = [Original, Physics, Average, Translated, Both];
use cart_model::{augment, shifted_fit};
#[cfg(test)]
use cart_model::{quadratic, translated_samples};

// In quadratic(), the five terms containing x are contiguous after the intercept.
// Swap just these coefficients, keeping the entire rest of the fit unchanged.
fn position(base: &Forecast, donor: &Forecast) -> Result<Forecast> {
    let mut weights = *base.returns.weights();
    for (out, fitted) in weights
        .iter_mut()
        .zip(donor.returns.weights())
        .skip(1)
        .take(5)
    {
        *out = *fitted;
    }
    Ok(Forecast {
        delta: base.delta.clone(),
        returns: Linear::from_weights(weights)?,
    })
}

fn physics(state: &State, action: usize) -> std::result::Result<Step<View>, &'static str> {
    // The same visible coordinates and rounding at each prediction as the learned model.
    let edge = CartPole::simulate(state.map(f64::from), action).map_err(|_| "invalid push")?;
    let actions = if edge.end.done() { vec![] } else { vec![0, 1] };
    Ok(edge.map_observation(|s| Discrete::new(s.map(|x| x as f32), actions)))
}

#[derive(Default, Debug, Clone, Copy, PartialEq)]
struct Metrics {
    score: f64,
    rail: usize,
    pole: usize,
    outside: usize,
    predictions: usize,
}

fn play(
    model: &Forecast,
    treatment: Treatment,
    visits: u32,
    start: u64,
    trials: usize,
    radius: f32,
) -> Result<Metrics> {
    let mut predictions = 0;
    let mut outside = 0;
    let step = |s: &State, a: usize| {
        if matches!(treatment, Physics | BothPhysics) {
            physics(s, a)
        } else {
            model.step(s, a)
        }
    };
    let value = |obs: &View| {
        predictions += 1;
        outside += usize::from(obs.state[0].abs() > radius);
        treatment.leaf(model, obs)
    };
    let dynamics = Deterministic::new(GAMMA, step, value)?;
    let rules = match treatment {
        Prior(scope, t) => Some((scope, t, t)),
        SplitPrior(root, interior, _) => Some((PriorScope::All, root, interior)),
        _ => None,
    };
    let mut stats = if let Some((scope, root, interior)) = rules {
        let mut guided = Guided::new(dynamics, Boltzmann::new(root)?, |s, _, a| model.q(*s, a))
            .with_interior_rule(Boltzmann::new(interior)?);
        guided.scope = scope;
        measure(guided, treatment, visits, start, trials)?
    } else if let Trace(lambda) | OriginalTrace(lambda) = treatment {
        measure(
            LambdaModel::new(dynamics, lambda)?,
            treatment,
            visits,
            start,
            trials,
        )?
    } else {
        measure(dynamics, treatment, visits, start, trials)?
    };
    stats.predictions = predictions;
    stats.outside = outside;
    Ok(stats)
}

fn measure(
    model: impl Model<State, usize, Utility = f64>,
    treatment: Treatment,
    visits: u32,
    start: u64,
    trials: usize,
) -> Result<Metrics> {
    let mut planner = Planner::new(model, visits);
    planner.spec.noise = Noise::Zero;
    use arbolearn::search::{Interior, Transform};
    match treatment {
        Gumbel => planner.config.transform = Transform::Gumbel,
        Uct => planner.config.interior = Interior::Uct { c: 2.0 },
        Puct => {
            planner.config.interior = Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            }
        }
        Regularized => planner.config.interior = Interior::Regularized,
        _ => {}
    }
    let mut policy = planner.recurrent();
    let horizon = match treatment {
        OriginalDepth(n) | BothDepth(n) => Some(NonZeroU32::new(n).ok_or("empty search horizon")?),
        SplitPrior(_, _, depth) => depth,
        _ => None,
    };
    if let Some(depth) = horizon {
        policy = policy.with_horizon(depth);
    }
    score_policy(&mut policy, start, trials)
}

fn score_policy<P: arbolearn::rl::Policy<View, Action = usize>>(
    policy: &mut P,
    start: u64,
    trials: usize,
) -> Result<Metrics>
where
    P::Error: std::fmt::Debug + 'static,
{
    Start::Standard.score(policy, start, trials)
}

#[derive(Clone, Copy, PartialEq)]
enum Start {
    Standard,
    Recovery,
}

type ResetCart = fn(&mut CartPole, &mut Rng) -> std::result::Result<View, arbolearn_envs::Error>;

impl Start {
    fn environment(self) -> arbolearn::rl::wrappers::ResetWith<CartPole, ResetCart> {
        use arbolearn::rl::EnvExt;
        let reset: ResetCart = match self {
            Self::Standard => CartPole::reset,
            Self::Recovery => |cart, rng| {
                let half_widths = [2.4, 1.5, 12_f64.to_radians(), 2.];
                cart.reset_to(half_widths.map(|x| x * (2. * rng.open01() - 1.)))
            },
        };
        CartPole::default().reset_with(reset)
    }

    fn score<P: arbolearn::rl::Policy<View, Action = usize>>(
        self,
        policy: &mut P,
        start: u64,
        trials: usize,
    ) -> Result<Metrics>
    where
        P::Error: std::fmt::Debug + 'static,
    {
        self.score_with_reset(policy, start, trials, || {})
    }

    fn score_with_reset<P: arbolearn::rl::Policy<View, Action = usize>>(
        self,
        policy: &mut P,
        start: u64,
        trials: usize,
        mut reset: impl FnMut(),
    ) -> Result<Metrics>
    where
        P::Error: std::fmt::Debug + 'static,
    {
        let mut stats = Metrics::default();
        let report = evaluate_with(
            self.environment(),
            policy,
            start,
            trials,
            CartPole::LIMIT,
            |_, episode, row| {
                reset();
                if episode.end == End::Terminated {
                    if row.next.observation.state[0].abs() > 2.4 {
                        stats.rail += 1;
                    } else {
                        stats.pole += 1;
                    }
                }
            },
        )?;
        stats.score = report.mean_reward();
        Ok(stats)
    }
}

fn study(seed: u64, start: u64, trials: usize, cases: &[(Treatment, u32)]) -> Result<Vec<Metrics>> {
    let rows = collect(seed, 8192)?;
    let mut radii = rows
        .iter()
        .map(|r| r.observation.state[0].abs())
        .collect::<Vec<_>>();
    radii.sort_unstable_by(f32::total_cmp);
    let radius = *radii
        .get((radii.len() * 99).div_ceil(100) - 1)
        .ok_or("missing quantile")?;
    let original = Forecast::fit(&rows)?;
    let augmented = augment(&original, &rows)?;
    let position_only = position(&original, &augmented)?;
    let rest_only = position(&augmented, &original)?;
    // Use the same number of translated starts. Move the outer pair near the rails.
    let boundary = if cases
        .iter()
        .any(|c| matches!(c.0, Boundary | BoundaryPosition))
    {
        shifted_fit(&original, &rows, [0., -2.3, -1., 1., 2.3])?
    } else {
        augmented.clone()
    };
    let boundary_position = position(&augmented, &boundary)?;
    let mut scores = Vec::new();
    for &(treatment, visits) in cases {
        let model = match treatment {
            Translated
            | Both
            | BothPhysics
            | BothDepth(_)
            | Gumbel
            | Uct
            | Puct
            | Regularized
            | Prior(_, _)
            | SplitPrior(..)
            | Trace(_)
            | Penalty(_)
            | Baseline => &augmented,
            Boundary => &boundary,
            BoundaryPosition => &boundary_position,
            PositionOnly => &position_only,
            RestOnly => &rest_only,
            _ => &original,
        };
        scores.push(play(model, treatment, visits, start, trials, radius)?);
    }
    println!(
        "Training seed {seed}, |x| p99 {radius:.4}, scores in case order {:.4?}",
        scores.iter().map(|row| row.score).collect::<Vec<_>>()
    );
    Ok(scores)
}

fn report(treatment: Treatment, visits: u32, rows: &[Metrics]) {
    let scores = rows.iter().map(|s| s.score).collect::<Vec<_>>();
    let (mean, sd) = mean_sd(&scores);
    let rail = rows.iter().map(|s| s.rail).sum::<usize>();
    let pole = rows.iter().map(|s| s.pole).sum::<usize>();
    let outside = rows.iter().map(|s| s.outside).sum::<usize>();
    let n = rows.iter().map(|s| s.predictions).sum::<usize>();
    println!(
        "{treatment:?} {visits}, mean {mean:.2}, SD {sd:.2}, rail {rail}, pole {pole}, predictions {n}, outside {:.3}%",
        100.0 * outside as f64 / n as f64
    );
}

fn paired(small: &[Metrics], large: &[Metrics]) {
    let delta = large
        .iter()
        .zip(small)
        .map(|(b, a)| b.score - a.score)
        .collect::<Vec<_>>();
    let (gain, sd) = mean_sd(&delta);
    let se = sd / (delta.len() as f64).sqrt();
    let worse = delta.iter().filter(|&&x| x < 0.).count();
    let better = delta.iter().filter(|&&x| x > 0.).count();
    println!("Paired change, mean {gain:+.3}, SE {se:.3}, {worse} lower, {better} higher");
}

fn experiment(
    first: u64,
    start: u64,
    cases: &[(Treatment, u32)],
    contrasts: &[(usize, usize)],
) -> Result<()> {
    let trials = 64;
    println!("Cases {cases:?}");
    println!("32 training seeds from {first}, {trials} evaluation starts from {start}");
    let mut results = Vec::new();
    for group in 0..8 {
        std::thread::scope(|scope| -> Result<()> {
            let jobs = (0..4)
                .map(|i| {
                    let seed = first + group * 4 + i;
                    scope
                        .spawn(move || study(seed, start, trials, cases).map_err(|e| e.to_string()))
                })
                .collect::<Vec<_>>();
            for job in jobs {
                results.push(job.join().map_err(|_| "worker panic")??);
            }
            Ok(())
        })?;
    }
    let column = |i: usize| {
        results
            .iter()
            .map(|r| r.get(i).copied().ok_or("missing score"))
            .collect::<std::result::Result<Vec<_>, _>>()
    };
    for (index, &(treatment, visits)) in cases.iter().enumerate() {
        let scores = column(index)?;
        report(treatment, visits, &scores);
        for &(before, after) in contrasts {
            if after == index {
                println!("{} minus {}", after + 1, before + 1);
                paired(&column(before)?, &scores);
            }
        }
    }
    Ok(())
}

#[path = "experiments.rs"]
mod experiments;
pub(super) use experiments::{
    boundaries, curve, depth, positions, priors, rules, run, sensitivity, split_priors,
    tail_confirm, traces,
};

#[cfg(test)]
#[path = "budget_tests.rs"]
mod tests;
