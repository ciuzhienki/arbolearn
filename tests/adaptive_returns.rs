//! Hold out entire resets. Compare independent rollout labels, exact expectations, and a deliberately stale model.
#![cfg(feature = "rl")]

use arbolearn::{
    rl::{
        Discrete, End, Env, Transition,
        mdp::{Branch, Empirical, Mdp},
        returns::{Forecast, ReturnFit, ReturnPlan},
    },
    rng::Rng,
    utility::Backup,
};
use arbolearn_envs::{CartPole, CliffWalking, FrozenLake, MountainCarContinuous, Pendulum};
use arbolearn_validation::PairedGate;
use std::num::NonZeroUsize;

const HORIZON: usize = 32;
const SAMPLES: usize = 2048;
const GAMMA: f64 = 0.97;

#[derive(Clone, Copy, Debug)]
enum Model {
    Cold,
    Mean,
    Reversed,
}

struct Task<E: Env> {
    start: E,
    act: fn(&mut Rng) -> E::Action,
}

impl<E: Env<Reward = f64> + Clone> Task<E>
where
    E::Error: std::fmt::Debug,
{
    fn reset(&self, rng: &mut Rng) -> E {
        let mut env = self.start.clone();
        env.reset(&mut Rng::new(rng.next_u64())).unwrap();
        env
    }

    fn rollout(&self, mut env: E, rng: &mut Rng) -> Vec<Backup<f64>> {
        let mut path = Vec::with_capacity(HORIZON);
        let mut actions = Rng::new(rng.next_u64());
        let mut dynamics = Rng::new(rng.next_u64());
        for t in 1..=HORIZON {
            let step = env.step(&(self.act)(&mut actions), &mut dynamics).unwrap();
            // The objective is the finite return over exactly this many decisions, with no additional payoff at the end.
            let mut edge = step.backup(GAMMA);
            if t == HORIZON {
                edge.discount = 0.;
            }
            path.push(edge);
            if step.end.done() {
                break;
            }
        }
        path
    }

    // A deliberately weak critic. Predict the mean remaining return at each depth from independent pilot episodes, without conditioning on the state.
    fn pilot(&self) -> [f64; HORIZON] {
        let mut means = [0.; HORIZON];
        let mut counts = [0.; HORIZON];
        let mut rng = Rng::new(0);
        for _ in 0..SAMPLES {
            let env = self.reset(&mut rng);
            let path = self.rollout(env, &mut rng);
            let mut tail = 0.;
            for (i, edge) in path.into_iter().enumerate().rev() {
                if edge.discount > 0. {
                    counts[i] += 1.;
                    means[i] += (tail - means[i]) / counts[i];
                }
                tail = edge.apply(tail);
            }
        }
        means
    }

    fn pair(
        &self,
        rng: &mut Rng,
        plan: &ReturnPlan,
        leaves: &[f64],
        model: Model,
    ) -> (Forecast, f64) {
        let env = self.reset(rng);
        let path = self.rollout(env.clone(), rng);
        let sample = plan
            .edges(
                path.into_iter()
                    .zip(leaves)
                    .enumerate()
                    .map(|(i, (mut edge, &value))| {
                        // Keep the first observed step intact. Reverse the sign of all simulated rewards after that observation in the adverse condition.
                        if i > 0 && matches!(model, Model::Reversed) {
                            edge.reward *= -1.;
                        }
                        (edge, value)
                    }),
            )
            .unwrap();
        let reference = self
            .rollout(env, rng)
            .into_iter()
            .rev()
            .fold(0., |tail, edge| edge.apply(tail));
        (sample, reference)
    }

    fn verify(&self, name: &str) {
        let means = self.pilot();
        for model in [Model::Cold, Model::Mean, Model::Reversed] {
            let leaves = if matches!(model, Model::Cold) {
                [0.; HORIZON]
            } else {
                means
            };
            let mut fit = ReturnFit::new(NonZeroUsize::new(HORIZON).unwrap());
            let cold = fit.freeze();
            let mut calibration = Rng::new(1);
            for _ in 0..SAMPLES {
                let (sample, reference) = self.pair(&mut calibration, &cold, &leaves, model);
                fit.observe(sample, reference).unwrap();
            }
            let plan = fit.freeze();
            let mut held_out = Rng::new(2);
            let mut mixed = 0.;
            let mut bootstrap = 0.;
            let mut endpoints = [0.; 2];
            let mut squared = [0.; 2];
            for _ in 0..SAMPLES {
                let (sample, reference) = self.pair(&mut held_out, &plan, &leaves, model);
                let loss = |x: f64| (x - reference).powi(2);
                let error = loss(sample.target());
                mixed += error;
                bootstrap += sample.bootstrap();
                let first = sample.estimates().next().unwrap().1;
                let last = sample.estimates().last().unwrap().1;
                for (j, x) in [first, last].into_iter().enumerate() {
                    endpoints[j] += loss(x);
                    squared[j] += (error - loss(x)).powi(2);
                }
            }
            let n = SAMPLES as f64;
            let deployed = mixed / n;
            let [short, long] = endpoints.map(|loss| loss / n);
            // Regression screen on paired differences. The independent target contributes noise to every reported MSE.
            let mut errors = [0.; 2];
            for ((total, sum_sq), error) in endpoints.into_iter().zip(squared).zip(&mut errors) {
                let difference = (mixed - total) / n;
                let se = ((sum_sq / n - difference * difference).max(0.) / (n - 1.)).sqrt();
                *error = se;
                assert!(
                    difference <= 4. * se + 1e-12,
                    "{name} {model:?}, excess {difference}, SE {se}"
                );
            }
            let [vs_one, vs_full] = errors;
            println!(
                "{name:12} {model:8?} N={:2} leaf={:.4} MSE one={short:.7} full={long:.7} mixed={deployed:.7} paired SE one={vs_one:.7} full={vs_full:.7}",
                plan.n_step(),
                bootstrap / n
            );
        }
    }
}

#[test]
fn frozen_weights_on_disjoint_resets() {
    Task {
        start: CartPole::default(),
        act: |rng| rng.index(2).unwrap(),
    }
    .verify("CartPole");
    Task {
        start: Pendulum::default(),
        act: |rng| [(4. * rng.open01() - 2.) as f32],
    }
    .verify("Pendulum");
    Task {
        start: CliffWalking::slippery(),
        act: |rng| rng.index(4).unwrap(),
    }
    .verify("CliffWalking");
    Task {
        start: FrozenLake::default(),
        act: |rng| rng.index(4).unwrap(),
    }
    .verify("FrozenLake");
    Task {
        start: MountainCarContinuous::default(),
        act: |rng| [(2. * rng.open01() - 1.) as f32],
    }
    .verify("MountainCarContinuous");
}

// Independent fair signs with zero leaf predictions. The exact expected return is zero. Each future reward enters the mixture with its discount times the total weight reaching it. Square and sum these coefficients to obtain the exact test risk on unseen trajectories.
fn fair_risk(plan: &ReturnPlan) -> f64 {
    let mut discount = 1.;
    let mut risk = 0.;
    for depth in 1..=HORIZON {
        let mass = plan
            .weights()
            .filter(|(n, _)| *n >= depth)
            .map(|(_, w)| w)
            .sum::<f64>();
        risk += (mass * discount).powi(2);
        discount *= GAMMA;
    }
    risk
}

// Confirm a frozen candidate against one step on new observations. Each reward is bounded by one and the critic is zero, so both predictions and references lie in [-H, H]. Never reuse these validation rows to fit the candidate.
fn confirmed(samples: impl Iterator<Item = (Forecast, f64)>) -> bool {
    let rows: Vec<_> = samples
        .map(|(sample, y)| {
            let short = sample.estimates().next().unwrap().1;
            [short, sample.target()].map(|x| -(x - y).powi(2))
        })
        .collect();
    let gate = PairedGate::new(-(2. * HORIZON as f64).powi(2)..=0., 0.05).unwrap();
    let race = gate
        .race_on([0, 1], &rows, |&i, row| Ok::<_, ()>(row[i]))
        .unwrap();
    race.index == 1
}

#[test]
fn independent_reference_noise_still_hurts_small_calibrations() {
    const SIZES: [usize; 4] = [1, 8, 64, SAMPLES];
    const RUNS: usize = 64;
    let mut risks = [[0.; 2]; SIZES.len()];
    let mut approved = [0; SIZES.len()];
    for seed in 30_000..30_000 + RUNS as u64 {
        let mut forecast = Rng::new(seed);
        let mut labels = forecast.fork();
        let mut validation = Rng::new(seed + 1000);
        let path = |rng: &mut Rng| {
            std::array::from_fn::<_, HORIZON, _>(|t| Backup {
                reward: if rng.open01() < 0.5 { -1. } else { 1. },
                discount: if t + 1 == HORIZON { 0. } else { GAMMA },
            })
        };
        let label = |rng: &mut Rng| path(rng).into_iter().rev().fold(0., |v, e| e.apply(v));
        let predict =
            |plan: &ReturnPlan, rng: &mut Rng| plan.edges(path(rng).map(|e| (e, 0.))).unwrap();
        let mut exact = ReturnFit::new(NonZeroUsize::new(HORIZON).unwrap());
        let mut noisy = exact.clone();
        let cold = exact.freeze();
        assert_eq!(fair_risk(&cold), 1.);
        for ((n, errors), accepts) in SIZES.into_iter().zip(&mut risks).zip(&mut approved) {
            while exact.count() < n as u64 {
                let sample = predict(&cold, &mut forecast);
                exact.observe(sample.clone(), 0.).unwrap();
                noisy.observe(sample, label(&mut labels)).unwrap();
            }
            for (loss, fit) in errors.iter_mut().zip([&exact, &noisy]) {
                let risk = fair_risk(&fit.freeze());
                assert!(risk >= 1. - 1e-12);
                *loss += risk / RUNS as f64;
            }
            let candidate = noisy.freeze();
            if confirmed(
                (0..n).map(|_| (predict(&candidate, &mut validation), label(&mut validation))),
            ) {
                *accepts += 1;
            }
        }
    }
    for (n, [exact, noisy]) in SIZES.into_iter().zip(risks) {
        println!("fair signs {n:4} exact={exact:.6} independent rollout={noisy:.6}");
    }
    let [first, _, _, last] = risks;
    assert!(first[1] > first[0] && first[0] > last[0]);
    assert!(last[1] < first[1] && last[1] < 1.05);
    assert_eq!(approved, [0; SIZES.len()]);
}

type Row = Transition<Discrete<usize, usize>, usize>;

fn coin(p: f64) -> Mdp {
    Mdp::new(
        0,
        vec![vec![vec![
            Branch::new(p, 0, 1.),
            Branch::new(1. - p, 0, -1.),
        ]]],
    )
    .unwrap()
}

fn draw(env: &Mdp, rng: &mut Rng) -> Row {
    Row {
        observation: Discrete::new(0, [0]),
        action: 0,
        info: (),
        next: env.sample(0, 0, rng).unwrap(),
    }
}

fn truth(env: &Mdp) -> f64 {
    env.evaluate_policy(&[Some(0)], GAMMA, HORIZON).unwrap()[0]
}

fn calibrate(env: &Mdp, path: &mut [Row], reference: f64, seed: u64) -> ReturnPlan {
    let mut fit = ReturnFit::new(NonZeroUsize::new(HORIZON).unwrap());
    let cold = fit.freeze();
    let mut rng = Rng::new(seed);
    for _ in 0..SAMPLES {
        path[0] = draw(env, &mut rng);
        let forecast = cold.forecast(path, GAMMA, |_| 0.).unwrap();
        fit.observe(forecast, reference).unwrap();
    }
    fit.freeze()
}

// The observed edge is random. The fitted model returns a deterministic mean. Enumerate the full law of the observed edge for an independent test without sampling error.
fn hybrid_risk(env: &Mdp, path: &mut [Row], plan: &ReturnPlan, cut_value: f64) -> f64 {
    let reference = truth(env);
    let mut loss = 0.;
    for b in env.outcomes(0, 0).unwrap() {
        path[0].next.reward = b.reward;
        let mut edges = Vec::new();
        for row in path.iter() {
            let value = if row.next.end == End::Truncated {
                cut_value
            } else {
                0.
            };
            edges.push((row.next.backup(GAMMA), value));
            if row.next.end.done() {
                break;
            }
        }
        let simulated = plan.edges(edges).unwrap();
        if cut_value == 0. {
            let estimate = plan.forecast(path, GAMMA, |_| 0.).unwrap();
            assert_eq!(estimate.target(), simulated.target());
            assert_eq!(estimate.bootstrap(), simulated.bootstrap());
        }
        loss += b.probability * (simulated.target() - reference).powi(2);
    }
    loss
}

#[test]
fn a_reward_shift_can_invalidate_a_plan_and_the_model_used_to_label_it() {
    let old = coin(0.75);
    let new = coin(0.5);
    let mut rng = Rng::new(40_000);
    let mut model = Empirical::new(1, 1).unwrap();
    for _ in 0..64 {
        model.observe(&draw(&old, &mut rng)).unwrap();
    }
    let model = model.snapshot(0).unwrap();
    assert_eq!(model.outcomes(0, 0).unwrap().len(), 1);
    let mut path: Vec<_> = (0..HORIZON).map(|_| draw(&model, &mut rng)).collect();
    path[HORIZON - 1].next.end = End::Terminated;
    let trained = calibrate(&old, &mut path, truth(&old), 40_001);
    let refit = calibrate(&new, &mut path, truth(&new), 40_002);
    let biased = calibrate(&new, &mut path, truth(&model), 40_002);
    let before = hybrid_risk(&old, &mut path, &trained, 0.);
    let stale = hybrid_risk(&new, &mut path, &trained, 0.);
    let fresh = hybrid_risk(&new, &mut path, &refit, 0.);
    let wrong = hybrid_risk(&new, &mut path, &biased, 0.);
    let expected = truth(&old);
    let mut audit = Rng::new(40_003);
    let checks = [64, SAMPLES].map(|n| {
        confirmed((0..n).map(|_| {
            path[0] = draw(&old, &mut audit);
            (trained.forecast(&path, GAMMA, |_| 0.).unwrap(), expected)
        }))
    });
    assert_eq!(checks, [false, true]);
    path[2].next.end = End::Truncated;
    path[3].next.reward = f64::NAN;
    let remaining = old.evaluate_policy(&[Some(0)], GAMMA, HORIZON - 3).unwrap()[0];
    let cut = hybrid_risk(&old, &mut path, &trained, 0.);
    let corrected = hybrid_risk(&old, &mut path, &trained, remaining);
    println!(
        "model mean={:.4} MSE before={before:.6} cut={cut:.6} corrected={corrected:.6} stale={stale:.6} refit={fresh:.6} model label={wrong:.6}",
        model.outcomes(0, 0).unwrap()[0].reward
    );
    assert!(cut > before && stale > before);
    assert!((corrected - before).abs() < 1e-12);
    assert!(wrong > fresh && stale > fresh);
    assert!((1. - 1e-12..1.05).contains(&fresh));
}
