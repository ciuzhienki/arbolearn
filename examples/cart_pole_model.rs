//! Fit a continuous dynamics model and a return predictor from the same random CartPole trajectories.
//! The learned planner only knows the reward and failure thresholds. The budget study includes a separate physics control.

#[path = "cart_pole_model/budget.rs"]
mod budget;
#[path = "cart_pole_model/cli.rs"]
mod cli;
#[path = "cart_pole_model/hidden.rs"]
mod hidden;
#[path = "cart_pole_model/validation.rs"]
mod validation;

use arbolearn::rl::{
    Decision, Discrete, End, Env, Report, Simulator, Step, evaluate,
    linear::Linear,
    planning::{Deterministic, Planner},
    select_by_return,
};
use arbolearn::rng::Rng;
use arbolearn::search::Noise;
use arbolearn_envs::{CartPole, Task};
use std::convert::Infallible;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
#[path = "common/cart_model.rs"]
mod cart_model;
use cart_model::{Forecast, GAMMA, Row, State, View};

const SEEDS: [u64; 10] = [311, 313, 317, 331, 337, 347, 349, 353, 359, 367];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Controller {
    Greedy,
    ZeroLeaves,
    Guided(u32),
}

use Controller::{Greedy, Guided, ZeroLeaves};
const CANDIDATES: [Controller; 4] = [Greedy, Guided(2), Guided(8), Guided(32)];

fn collect(seed: u64, steps: usize) -> Result<Vec<Row>> {
    let mut runner = CartPole::default().runner(seed);
    let mut random = |_: &View, rng: &mut Rng| {
        Ok::<_, Infallible>(Decision::new(usize::from(rng.open01() > 0.5)))
    };
    let mut rows = Vec::new();
    rows.try_reserve_exact(steps)?;
    while rows.len() < steps {
        rows.push(runner.step(&mut random)?);
    }
    Ok(rows)
}

impl Forecast {
    fn value(&self, obs: &View) -> f64 {
        obs.actions
            .iter()
            .map(|&a| self.q(obs.state, a))
            .fold(0.0, f64::max)
    }

    fn errors(&self, holdout: &[Row]) -> Result<(f64, f64, usize)> {
        Self::motion_errors(holdout, |s, a| self.step(s, a))
    }

    // Root mean squared error of predicting velocity, relative to just keeping the previous velocity.
    fn motion_errors(
        holdout: &[Row],
        step: impl Fn(&State, usize) -> std::result::Result<Step<View>, &'static str>,
    ) -> Result<(f64, f64, usize)> {
        let mut v = Residuals::default();
        let mut w = Residuals::default();
        let mut boundaries = 0;
        for row in holdout {
            let state = row.observation.state;
            let predicted = step(&state, row.action)?;
            let [_, old_v, _, old_w] = state;
            let [_, actual_v, _, actual_w] = row.next.observation.state;
            let [_, new_v, _, new_w] = predicted.observation.state;
            v.add(old_v, actual_v, new_v);
            w.add(old_w, actual_w, new_w);
            boundaries += usize::from(
                (predicted.end == End::Terminated) != (row.next.end == End::Terminated),
            );
        }
        Ok((v.relative()?, w.relative()?, boundaries))
    }

    fn score<E>(&self, env: E, controller: Controller, seed: u64, trials: usize) -> Result<Report>
    where
        E: Env<Observation = View, Action = usize, Reward = f64>,
        E::Error: std::fmt::Debug + 'static,
    {
        let budget = match controller {
            Greedy => {
                let mut greedy = |obs: &View, _: &mut Rng| {
                    let action = usize::from(self.q(obs.state, 1) > self.q(obs.state, 0));
                    Ok::<_, Infallible>(Decision::new(action))
                };
                return Ok(evaluate(env, &mut greedy, seed, trials, CartPole::LIMIT)?);
            }
            ZeroLeaves => 32,
            Guided(visits) => visits,
        };
        let model = Deterministic::new(
            GAMMA,
            |s, a| self.step(s, a),
            |obs| {
                if controller == ZeroLeaves {
                    0.0
                } else {
                    self.value(obs)
                }
            },
        )?;
        let mut planner = Planner::new(model, budget);
        planner.spec.noise = Noise::Zero;
        Ok(evaluate(
            env,
            &mut planner.recurrent(),
            seed,
            trials,
            CartPole::LIMIT,
        )?)
    }

    // Compare controllers in the fitted model from identical recorded starts. Ties favor less planning.
    fn select(&self, rows: &[Row]) -> Result<Controller> {
        let mut first = true;
        let starts: Vec<_> = rows
            .iter()
            .filter_map(|row| {
                let state = first.then_some(&row.observation);
                first = row.next.end.done();
                state
            })
            .take(8)
            .collect();
        let best = select_by_return(CANDIDATES, |&candidate| {
            let mut initial = starts.iter().copied();
            let simulation = Simulator::new(
                |_| initial.next().cloned().ok_or("missing start"),
                |obs, &action, _| self.step(&obs.state, action),
            );
            self.score(simulation, candidate, 0, starts.len())
        })?;
        Ok(best.choice)
    }

    // Fix the choice before testing. Evaluate each controller just once on the same real starts. The zero-leaf control is never a candidate.
    fn held_out(
        &self,
        chosen: Controller,
        seed: u64,
        trials: usize,
    ) -> Result<([f64; 6], arbolearn::rl::Comparison)> {
        let [baseline, a, b, c] = CANDIDATES;
        let score = |controller| self.score(CartPole::default(), controller, seed, trials);
        let base = score(baseline)?;
        let zero = score(ZeroLeaves)?.mean_reward();
        let guided = [(a, score(a)?), (b, score(b)?), (c, score(c)?)];
        let selected = if chosen == baseline {
            &base
        } else {
            guided
                .iter()
                .find_map(|(k, report)| (*k == chosen).then_some(report))
                .ok_or("missing evaluation")?
        };
        let [low, middle, high] = guided.each_ref().map(|(_, report)| report.mean_reward());
        Ok((
            [
                base.mean_reward(),
                zero,
                low,
                middle,
                high,
                selected.mean_reward(),
            ],
            selected.paired_rewards(&base)?,
        ))
    }
}

#[derive(Default)]
struct Residuals {
    model: f64,
    persistence: f64,
}

impl Residuals {
    fn add(&mut self, old: f32, actual: f32, predicted: f32) {
        self.model += (f64::from(predicted) - f64::from(actual)).powi(2);
        self.persistence += (f64::from(old) - f64::from(actual)).powi(2);
    }

    fn relative(&self) -> Result<f64> {
        if self.persistence <= 0.0 {
            return Err("expected changing velocities".into());
        }
        Ok((self.model / self.persistence).sqrt())
    }
}

// Each fitted model contributes one observation, regardless of the number of test starts.
fn mean_sd(samples: &[f64]) -> (f64, f64) {
    let n = samples.len() as f64;
    let mean = samples.iter().sum::<f64>() / n;
    let variance = samples.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0);
    (mean, variance.sqrt())
}

fn compare(seeds: &[u64], evaluation: u64, trials: usize, check: u64) -> Result<()> {
    if seeds.len() < 2 {
        return Err("sample deviation requires at least two training seeds".into());
    }
    let holdout = collect(check, 2048)?;
    let mut returns = [const { Vec::new() }; 6];
    let mut choices = [0; CANDIDATES.len()];
    let mut gains = Vec::with_capacity(seeds.len());
    for &seed in seeds {
        let rows = collect(seed, 8192)?;
        let model = Forecast::fit(&rows)?;
        let chosen = model.select(&rows)?;
        for (candidate, count) in CANDIDATES.iter().zip(&mut choices) {
            *count += usize::from(*candidate == chosen);
        }
        let (v, w, missed) = model.errors(&holdout)?;
        let (scores, diff) = model.held_out(chosen, evaluation, trials)?;
        gains.push(diff.mean_delta);
        for (samples, &score) in returns.iter_mut().zip(&scores) {
            samples.push(score);
        }
        println!(
            "Seed {seed}, relative velocity errors {v:.5}, {w:.5}, boundary errors {missed}/2048"
        );
        println!(
            "Returns {scores:.6?}, picked {chosen:?}, paired gain {:+.2} (SE {:.2})",
            diff.mean_delta,
            diff.standard_error.ok_or("missing paired error")?
        );
    }
    let stats = returns.map(|samples| mean_sd(&samples));
    let (gain, sd) = mean_sd(&gains);
    let se = sd / (seeds.len() as f64).sqrt();
    let wins = gains.iter().filter(|x| **x > 0.0).count();
    let losses = gains.iter().filter(|x| **x < 0.0).count();
    println!(
        "Returns across training seeds (greedy, zero leaves at 32, guided at 2, 8, 32, selected)"
    );
    println!("Means {:.2?}", stats.map(|(mean, _)| mean));
    println!("Sample deviations {:.2?}", stats.map(|(_, sd)| sd));
    println!("Selection counts for {CANDIDATES:?} {choices:?}");
    println!(
        "Selected vs greedy, mean gain {gain:+.2} (SE {se:.2} over {} training seeds), {wins} higher and {losses} lower",
        seeds.len()
    );
    Ok(())
}

fn main() -> Result<()> {
    cli::run(std::env::args().skip(1))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seed_spread_uses_the_sample_denominator() {
        assert_eq!(mean_sd(&[5.0, 7.0, 9.0]), (7.0, 2.0));
        assert!(compare(&[42], 7, 16, 1).is_err());
    }

    #[test]
    fn the_forecast_uses_only_observations_and_tracks_held_out_steps() -> Result<()> {
        let rows = collect(505, 2048)?;
        let model = Forecast::fit(&rows)?;
        let (v, w, missed) = model.errors(&collect(707, 1024)?)?;
        assert!(v < 0.01 && w < 0.02 && missed < 4);
        assert!(model.step(&[0.0; 4], 2).is_err());
        for row in rows.iter().take(100) {
            let state = row.observation.state;
            let reflected = state.map(|x| -x);
            let action = row.action;
            assert_eq!(model.q(state, action), model.q(reflected, 1 - action));
            let next = model.step(&state, action)?;
            let mirror = model.step(&reflected, 1 - action)?;
            assert_eq!(mirror.observation.state, next.observation.state.map(|x| -x));
            assert_eq!(mirror.end, next.end);
        }
        Ok(())
    }

    #[test]
    fn held_out_scores_use_the_preselected_controller_and_matched_resets() -> Result<()> {
        let model = Forecast::fit(&collect(811, 256)?)?;
        for choice in [Greedy, Guided(8)] {
            let ([first, _, _, middle, _, chosen], paired) = model.held_out(choice, 557, 2)?;
            assert_eq!(chosen, if choice == Greedy { first } else { middle });
            assert_eq!(paired.mean_delta, chosen - first);
            assert_eq!(paired.higher + paired.equal + paired.lower, 2);
        }
        Ok(())
    }

    #[test]
    fn an_unfinished_tail_can_train_dynamics_but_has_no_monte_carlo_target() -> Result<()> {
        let mut rows = collect(567, 512)?;
        let end = rows.iter().rposition(|row| row.next.end.done()).unwrap();
        rows.truncate(end + 1);
        let fit = Forecast::fit(&rows)?;
        let mut partial = rows[0].clone();
        partial.next.reward = 1024.0;
        assert_eq!(partial.next.end, End::Continuing);
        assert!(Forecast::fit(std::slice::from_ref(&partial)).is_err());
        rows.push(partial);
        let full = Forecast::fit(&rows)?;
        assert_eq!(fit.returns, full.returns);
        assert_ne!(fit.delta, full.delta);
        Ok(())
    }

    #[test]
    fn model_selection_respects_ties_and_never_changes_evaluation_starts() -> Result<()> {
        let mut rows = collect(621, 512)?;
        let model = Forecast::fit(&rows)?;
        // All controllers fail on the first transition from this synthetic start.
        rows[0].observation.state = [2.399, 2.0, 0.0, 0.0];
        assert_eq!(model.select(&rows[..1])?, Greedy);
        let real = |mode| model.score(CartPole::default(), mode, 3571, 2);
        let direct = real(Greedy)?;
        let search = real(Guided(2))?;
        let paired = search.paired_rewards(&direct)?;
        assert_eq!(paired.higher + paired.equal + paired.lower, 2);
        assert_eq!(search, real(Guided(2))?);
        Ok(())
    }
}
