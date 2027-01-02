//! One round of policy distillation with no optimizer or tuning set.
//! Labels come only from search. Minimax scores are reserved for evaluation.

use super::{
    Config, Endgame, Noise, Othello, Rng, Rollouts, Search, Spec, Transform, drive, positions,
};
use std::collections::BTreeMap;

// A move is described by whether it takes a corner and how many replies it allows.
type Features = (bool, u32);

fn features(p: Othello, action: u8) -> Features {
    let mut child = p;
    child.play(action);
    let added = (child.own | child.opp) & !(p.own | p.opp);
    (
        added & 0x8100_0000_0000_0081 != 0,
        child.move_mask().count_ones(),
    )
}

// Least-squares fit of target mass relative to a uniform move. Equal weight per position, independent of branching factor. An unseen class stays neutral.
#[derive(Default)]
struct Student(BTreeMap<Features, (f64, f64)>);

impl Student {
    fn observe(&mut self, x: Features, mass: f64, uniform: f64) {
        let (sum, exposure) = self.0.entry(x).or_default();
        *sum += mass;
        *exposure += uniform;
    }

    fn weight(&self, x: Features) -> f64 {
        self.0.get(&x).map_or(1., |&(sum, exposure)| sum / exposure)
    }

    /// Exact expected regret when sampling the fitted weights.
    fn regret(&self, game: &Endgame) -> f64 {
        let best = game.moves.iter().map(|&(_, v)| v).max().unwrap();
        let mut loss = 0.;
        let mut mass = 0.;
        for &(a, v) in &game.moves {
            let w = self.weight(features(game.position, a));
            mass += w;
            loss += w * f64::from(best - v);
        }
        if mass > 0. {
            loss / mass
        } else {
            game.moves
                .iter()
                .map(|&(_, v)| f64::from(best - v))
                .sum::<f64>()
                / game.moves.len() as f64
        }
    }
}

fn train(train: &[Endgame], budget: u32, transform: Transform) -> [Student; 2] {
    let mut improved = Student::default();
    let mut visits = Student::default();
    for (i, game) in train.iter().enumerate() {
        let seed = i as u64;
        let mut search = Search::new(
            game.position,
            Config {
                seed,
                transform,
                ..Config::default()
            },
        );
        search
            .begin(Spec {
                noise: Noise::Drawn,
                ..Spec::halving(budget)
            })
            .unwrap();
        drive(
            &mut search,
            &mut Rollouts {
                rng: Rng::new(seed ^ 0xf17),
                playouts: 1,
            },
            1,
        );
        let counts = search.outcome().actions();
        let uniform = 1. / counts.len() as f64;
        assert_eq!(counts.iter().map(|a| a.new_visits).sum::<u32>(), budget);
        assert!((counts.iter().map(|a| a.improved).sum::<f64>() - 1.).abs() < 1e-10);
        for stats in counts {
            let x = features(game.position, stats.action);
            improved.observe(x, stats.improved, uniform);
            visits.observe(x, f64::from(stats.new_visits) / f64::from(budget), uniform);
        }
    }
    [improved, visits]
}

#[test]
fn fitted_weights_account_for_legal_opportunities() {
    let mut model = Student::default();
    let x = (false, 2);
    assert_eq!(model.weight(x), 1.);
    model.observe(x, 0.5, 0.25);
    model.observe(x, 0.25, 0.25);
    assert_eq!(model.weight(x), 1.5);
    let games = positions(3, 5, 401);
    for model in train(&games[..2], 8, Transform::Standardized) {
        assert!((0.0..=2.0).contains(&model.regret(&games[2])));
    }
}

#[test]
#[ignore = "one round of Othello policy distillation"]
fn experiment_policy_distillation() {
    let training = positions(1600, 8, 401);
    let test = positions(800, 8, 402);
    assert!(
        training
            .iter()
            .all(|p| test.iter().all(|q| q.position != p.position))
    );
    let losses = |model: &Student| test.iter().map(|e| model.regret(e)).collect::<Vec<_>>();
    let mean = |xs: &[f64]| xs.iter().sum::<f64>() / xs.len() as f64;
    println!("uniform regret {:.6}", mean(&losses(&Student::default())));
    for budget in [16, 128] {
        let [standard, visits] = train(&training, budget, Transform::Standardized);
        let [gumbel, gumbel_visits] = train(&training, budget, Transform::Gumbel);
        let base = losses(&standard);
        println!("{budget} standardized regret {:.6}", mean(&base));
        for (name, model) in [
            ("visits", visits),
            ("gumbel", gumbel),
            ("gumbel-visits", gumbel_visits),
        ] {
            let ys = losses(&model);
            let diff: Vec<_> = ys.iter().zip(&base).map(|(x, y)| x - y).collect();
            let delta = mean(&diff);
            let n = diff.len() as f64;
            let se =
                (diff.iter().map(|x| (x - delta).powi(2)).sum::<f64>() / (n * (n - 1.))).sqrt();
            println!(
                "{budget} {name} regret {:.6} delta {delta:.6} paired_se {se:.6}",
                mean(&ys)
            );
        }
    }
}
