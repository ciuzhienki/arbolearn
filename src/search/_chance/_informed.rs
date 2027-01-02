//! The test of `Inclusion` under informed priors (`docs/open-questions.md`, deficit tracking at chance nodes): the squared error of values at chance states and the regret of the played move at decision states, under uniform and informed priors, on the dice game and on Solitaire Yahtzee. Run it in release mode:
//!
//! `cargo test --release -- --ignored --nocapture experiment_inclusion`

use super::_experiments::{
    BUDGETS, Exact, Noisy, ROUNDS, STATES, measure, move_value, paired_sign_test, states,
};
use super::_yahtzee::Points;
use super::ChanceRule;
use crate::_testing::dice::Dice;
use crate::_testing::legal;
use crate::_testing::yahtzee::{Rules, Solver, Yahtzee};
use crate::search::*;

/// The seed of the states of this test, which no earlier run has seen.
const SEED: u64 = 4;

/// The seed of the states of the last test, with [`ChanceRule::Ordered`].
const LAST: u64 = 5;

/// The rules that the test compares, the candidate first.
const RULES: [ChanceRule; 3] = [
    ChanceRule::Inclusion,
    ChanceRule::Library,
    ChanceRule::Sampled,
];

/// The rules of the last test, the candidate first.
const LAST_RULES: [ChanceRule; 3] = [
    ChanceRule::Ordered,
    ChanceRule::Library,
    ChanceRule::Sampled,
];

/// Searches the decision state `root` by the default root without noise for `budget` visits under `rule`, and returns the regret of the played move: the exact value of the best move for the player to move less that of the played one.
fn regret<G: Game, E: Exact<G>>(
    root: &G,
    budget: u32,
    rule: ChanceRule,
    evaluator: &mut E,
    seed: u64,
) -> f64 {
    let mut search = Search::new(
        root.clone(),
        Config {
            seed,
            ..Config::default()
        },
    );
    search.chance_rule = rule;
    search
        .begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    crate::search::_tests::run(&mut search, 1, evaluator);
    let played = search.outcome().played_action().unwrap();
    let best = legal(root)
        .into_iter()
        .map(|a| move_value(evaluator, root, a))
        .fold(f64::NEG_INFINITY, f64::max);
    best - move_value(evaluator, root, played)
}

/// The regrets of `rule` on every state, on every core, each thread with its own evaluator.
fn regrets<G: Game + Sync, E: Exact<G>>(
    roots: &[G],
    budget: u32,
    rule: ChanceRule,
    evaluator: &(impl Fn() -> E + Sync),
) -> Vec<f64> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut all: Vec<(usize, f64)> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut evaluator = evaluator();
                    roots
                        .iter()
                        .enumerate()
                        .skip(t)
                        .step_by(threads)
                        .map(|(i, root)| (i, regret(root, budget, rule, &mut evaluator, i as u64)))
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        handles
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    all.sort_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, r)| r).collect()
}

#[test]
fn informed_priors_and_regret_use_the_last_rollers_payoff() {
    use crate::_testing::dice::{HOLD, PUSH, RISKY, SAFE};
    use crate::driver::Evaluator;

    // Player one trails by three. Their payoffs are -1, -1, -0.3 and -2/3.
    let root = Dice {
        scores: [3, 0],
        plies: 1,
        ..Dice::new(1)
    };
    let evaluator = || {
        let mut e = Noisy::new(0.0);
        e.scale = Some(1.0);
        e
    };
    let mut e = evaluator();
    let mut batch = Vec::new();
    e.evaluate(&[&root], &mut batch);
    assert_eq!(batch[0].actions, [HOLD, SAFE, RISKY, PUSH]);
    for (&prior, payoff) in batch[0]
        .priors
        .iter()
        .zip([-1.0_f64, -1.0, -0.3, -2.0 / 3.0])
    {
        assert!((f64::from(prior) - (payoff + 0.3).exp()).abs() < 1e-7);
    }
    // With a single visit the strongest prior selects the optimal die.
    for rule in LAST_RULES {
        assert_eq!(regret(&root, 1, rule, &mut e, 7), 0.0);
    }
    let decisions = states(&Dice::new(1), 3, 8, SEED, false);
    let scores = regrets(&decisions, 32, ChanceRule::Library, &evaluator);
    assert_eq!(scores.len(), decisions.len());
    for (i, (state, &score)) in decisions.iter().zip(&scores).enumerate() {
        assert_eq!(state.to_move(), 1);
        assert_eq!(
            score,
            regret(state, 32, ChanceRule::Library, &mut e, i as u64)
        );
        assert!((0.0..=2.0).contains(&score));
    }
}

/// Prints the cells of one game under one kind of priors: at every budget, the mean squared error at chance states and the mean regret at decision states of every rule, and how the candidate fares against the others.
fn cells<G: Game + Sync, E: Exact<G>>(
    rules: [ChanceRule; 3],
    name: &str,
    (chance, decisions): (&[G], &[G]),
    evaluator: impl Fn() -> E + Sync,
) {
    for budget in BUDGETS {
        for (metric, scores) in [
            (
                "squared error",
                rules.map(|rule| {
                    let errors = measure(chance, budget, rule, false, &evaluator);
                    errors.iter().map(|e| e * e).collect::<Vec<f64>>()
                }),
            ),
            (
                "regret",
                rules.map(|rule| regrets(decisions, budget, rule, &evaluator)),
            ),
        ] {
            let means: Vec<String> = rules
                .iter()
                .zip(&scores)
                .map(|(rule, s)| format!("{rule:?} {:.4}", s.iter().sum::<f64>() / s.len() as f64))
                .collect();
            let against: Vec<String> = rules[1..]
                .iter()
                .zip(&scores[1..])
                .map(|(rule, s)| {
                    let (wins, losses, p) = paired_sign_test(&scores[0], s);
                    format!("against {rule:?} {wins}:{losses} p {p:.4}")
                })
                .collect();
            println!(
                "{name} N {budget:>3} {metric:<13} | {} | {}",
                means.join(", "),
                against.join(", ")
            );
        }
    }
}

/// Runs the protocol of the test under informed priors with `rules` on states drawn with `seed`.
fn protocol(rules: [ChanceRule; 3], seed: u64) {
    let plies = 4 * usize::from(ROUNDS) - 1;
    let dice = (
        states(&Dice::new(ROUNDS), plies, STATES, seed, true),
        states(&Dice::new(ROUNDS), plies, STATES, seed, false),
    );
    let solver = Solver::new(Rules::Official, 0x1fff);
    let start = Yahtzee::new(Rules::Official);
    let yahtzee = (
        states(&start, 65, STATES, seed, true),
        states(&start, 65, STATES, seed, false),
    );
    for (priors, dice_scale, points_scale) in
        [("informed", Some(0.06), Some(1.0)), ("uniform", None, None)]
    {
        cells(
            rules,
            &format!("dice, {priors}"),
            (&dice.0, &dice.1),
            || {
                let mut noisy = Noisy::new(0.0);
                noisy.scale = dice_scale;
                noisy
            },
        );
        cells(
            rules,
            &format!("yahtzee, {priors}"),
            (&yahtzee.0, &yahtzee.1),
            || Points::new(&solver, points_scale),
        );
    }
}

/// The test of `Inclusion` under informed priors, by the protocol of `docs/open-questions.md`.
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_inclusion_under_informed_priors() {
    protocol(RULES, SEED);
}

/// The last test of the stage on chance nodes, `Ordered` by the same protocol on new states.
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_ordered_under_informed_priors() {
    protocol(LAST_RULES, LAST);
}
