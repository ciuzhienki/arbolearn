//! The experiments on chance nodes from `docs/open-questions.md`, deficit tracking and control variate at chance nodes: the mean squared error of root values at chance states against exact values, and paired sign tests between the rules of [`ChanceRule`], on the four-round [`Dice`] game and on Solitaire [`Yahtzee`]. Run them in release mode:
//!
//! `cargo test --release -- --ignored --nocapture experiment_`

mod _tests;

use std::collections::HashMap;
use std::hash::{DefaultHasher, Hash, Hasher};

use super::_yahtzee::Points;
use super::ChanceRule;
use crate::_testing::dice::Dice;
use crate::_testing::yahtzee::{Rules, Solver, Yahtzee};
use crate::driver::{Evaluated, Evaluator};
use crate::game::{Utility, ZeroSum};
use crate::search::_experiments::sign_test;
use crate::search::*;

/// Number of chance states in the protocol of `docs/open-questions.md`.
pub(super) const STATES: usize = 1000;

/// Number of rounds of the dice game in the protocol.
pub(super) const ROUNDS: u8 = 4;

/// Seed of the chance states of the first two experiments.
const SEED: u64 = 1;

/// Visit budgets compared by both experiments.
pub(super) const BUDGETS: [u32; 3] = [16, 64, 256];

/// Collects `count` non-terminal chance states reached by seeded random play from `start`.
///
/// Each trial plays a uniformly chosen number of steps in `1..=plies`, picking uniformly among legal actions at decision states and sampling outcomes by their probabilities at chance states, and keeps the resulting state when it is a non-terminal chance state. Duplicates are kept as drawn.
fn chance_states<G: Game>(start: &G, plies: usize, count: usize, seed: u64) -> Vec<G> {
    states(start, plies, count, seed, true)
}

/// Collects `count` non-terminal states reached by seeded random play from `start` as [`chance_states`] does, chance states if `chance` holds and decision states otherwise.
pub(super) fn states<G: Game>(
    start: &G,
    plies: usize,
    count: usize,
    seed: u64,
    chance: bool,
) -> Vec<G> {
    let mut rng = Rng::new(seed);
    let mut found = Vec::with_capacity(count);
    let mut actions = Vec::new();
    let mut outcomes = Vec::new();
    while found.len() < count {
        let mut state = start.clone();
        let steps = 1 + (rng.next_u64() as usize % plies);
        for _ in 0..steps {
            if state.outcome().is_some() {
                break;
            }
            outcomes.clear();
            if state.chance_outcomes(&mut outcomes) {
                let mass: f64 = outcomes.iter().map(|&(_, p)| p).sum();
                let mut u = rng.open01() * mass;
                let mut pick = outcomes.last().unwrap().0;
                for &(action, p) in &outcomes {
                    if u < p {
                        pick = action;
                        break;
                    }
                    u -= p;
                }
                state.play(pick);
            } else {
                actions.clear();
                state.legal_actions(&mut actions);
                state.play(actions[rng.next_u64() as usize % actions.len()]);
            }
        }
        outcomes.clear();
        if state.outcome().is_none() && state.chance_outcomes(&mut outcomes) == chance {
            found.push(state);
        }
    }
    found
}

/// The chance states of the dice game of [`ROUNDS`] rounds drawn from `seed`.
pub(super) fn dice_states(seed: u64) -> Vec<Dice> {
    chance_states(
        &Dice::new(ROUNDS),
        4 * usize::from(ROUNDS) - 1,
        STATES,
        seed,
    )
}

/// Deterministic noise for `state`, uniform in `[-width, width]`, hashed with [`DefaultHasher`].
pub(super) fn state_noise<G: Hash>(state: &G, width: f64) -> f64 {
    let mut hasher = DefaultHasher::new();
    state.hash(&mut hasher);
    let unit = ((hasher.finish() >> 11) as f64 + 0.5) / (1_u64 << 53) as f64;
    width * (2.0 * unit - 1.0)
}

/// An evaluator that knows the exact value of every state for player 0.
pub(super) trait Exact<G: Game>: Evaluator<G> {
    /// The exact value of `state` for player 0.
    fn exact_value(&mut self, state: G) -> f64;
}

/// Evaluator for [`Dice`] that returns `ZeroSum(exact + noise + bias)`, memoizing [`Dice::expectimax`], with uniform priors or the softmax of the exact values of the moves.
#[derive(Clone, Debug, Default)]
pub(super) struct Noisy {
    /// The scale of informed priors, or `None` for uniform priors.
    pub(super) scale: Option<f64>,
    /// Constant shift added to the value of every state for player 0.
    bias: f64,
    /// Memoized [`Dice::expectimax`] values by state.
    exact: HashMap<Dice, f64>,
}

impl Noisy {
    /// Creates an evaluator with the given `bias` for player 0 and an empty expectimax cache.
    pub(super) fn new(bias: f64) -> Self {
        Self {
            scale: None,
            bias,
            exact: HashMap::new(),
        }
    }
}

impl Exact<Dice> for Noisy {
    fn exact_value(&mut self, state: Dice) -> f64 {
        *self
            .exact
            .entry(state)
            .or_insert_with(|| state.expectimax())
    }
}

impl Evaluator<Dice> for Noisy {
    fn evaluate(&mut self, batch: &[&Dice], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        for &state in batch {
            let mut actions = Vec::new();
            state.legal_actions(&mut actions);
            let priors = informed(self, state, &actions, self.scale);
            let value = self.exact_value(*state) + state_noise(state, 0.3) + self.bias;
            out.push(Evaluated {
                value: ZeroSum(value),
                actions,
                priors,
            });
        }
    }
}

/// Uniform priors for `actions` of `state`, or with a `scale` the softmax of their exact values for the player to move divided by it.
pub(super) fn informed<G: Game, E: Exact<G>>(
    evaluator: &mut E,
    state: &G,
    actions: &[G::Action],
    scale: Option<f64>,
) -> Vec<f32> {
    let Some(scale) = scale else {
        return vec![1.0; actions.len()];
    };
    let values: Vec<f64> = actions
        .iter()
        .map(|&a| move_value(evaluator, state, a))
        .collect();
    let best = values.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    values
        .iter()
        .map(|v| ((v - best) / scale).exp() as f32)
        .collect()
}

/// The exact value of playing `action` in `state` for the player to move, its reward included, in a game of one player or of two with a zero sum.
pub(super) fn move_value<G: Game, E: Exact<G>>(
    evaluator: &mut E,
    state: &G,
    action: G::Action,
) -> f64 {
    let mut next = state.clone();
    next.play(action);
    let value = state.reward(action).0.of(0) + evaluator.exact_value(next);
    if state.to_move() == 0 { value } else { -value }
}

/// Searches `root` with packets of one for `budget` visits under `rule` and returns the value of the root for player 0 less its exact value.
pub(super) fn run<G: Game, E: Exact<G>>(
    root: &G,
    budget: u32,
    rule: ChanceRule,
    afterstates: bool,
    evaluator: &mut E,
    seed: u64,
) -> f64 {
    let mut search = Search::new(
        root.clone(),
        Config {
            seed,
            afterstates,
            ..Config::default()
        },
    );
    search.chance_rule = rule;
    search
        .begin(Spec {
            budget: Some(budget),
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            exclude: vec![],
            statistics: Statistics::Reset,
        })
        .unwrap();
    let mut requests = Vec::new();
    let mut evaluated = Vec::new();
    loop {
        requests.clear();
        let report = search.step(1, &mut requests);
        if !requests.is_empty() {
            let batch: Vec<&G> = requests.iter().map(|r| &r.state).collect();
            evaluated.clear();
            evaluator.evaluate(&batch, &mut evaluated);
            for (request, result) in requests.iter().zip(&evaluated) {
                search
                    .resolve(request.token, result.as_evaluation())
                    .unwrap();
            }
        }
        if matches!(report.status, Status::Finished(_)) || search.outcome().stop_reason().is_some()
        {
            break;
        }
    }
    search.outcome().value().of(0) - evaluator.exact_value(root.clone())
}

/// Counts the positions where the error `a` is smaller in size than `b` (wins of `a`) and where it is larger (losses of `a`), dropping ties, and returns `(wins, losses, p)` using [`sign_test`].
pub(super) fn paired_sign_test(a: &[f64], b: &[f64]) -> (usize, usize, f64) {
    let mut wins = 0;
    let mut losses = 0;
    for (&x, &y) in a.iter().zip(b) {
        if x.abs() < y.abs() {
            wins += 1;
        } else if x.abs() > y.abs() {
            losses += 1;
        }
    }
    (wins, losses, sign_test(wins, losses))
}

/// Runs `rule` across all `states` on every available core, each thread with its own evaluator from `evaluator` and the position index as the search seed, and returns the error per position.
pub(super) fn measure<G: Game + Sync, E: Exact<G>>(
    states: &[G],
    budget: u32,
    rule: ChanceRule,
    afterstates: bool,
    evaluator: impl Fn() -> E + Sync,
) -> Vec<f64> {
    let threads = std::thread::available_parallelism().map_or(4, |n| n.get());
    let evaluator = &evaluator;
    let parts: Vec<Vec<(usize, f64)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..threads)
            .map(|t| {
                scope.spawn(move || {
                    let mut evaluator = evaluator();
                    states
                        .iter()
                        .enumerate()
                        .filter(|(i, _)| i % threads == t)
                        .map(|(i, root)| {
                            let error =
                                run(root, budget, rule, afterstates, &mut evaluator, i as u64);
                            (i, error)
                        })
                        .collect()
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    let mut all: Vec<(usize, f64)> = parts.into_iter().flatten().collect();
    all.sort_by_key(|&(i, _)| i);
    all.into_iter().map(|(_, err)| err).collect()
}

/// The mean of the squared errors.
fn mean_square(errors: &[f64]) -> f64 {
    errors.iter().map(|e| e * e).sum::<f64>() / errors.len() as f64
}

/// Compares deficit tracking at chance nodes against outcome sampling with probability-weighted and visit-weighted means (`docs/open-questions.md`, "Deficit Tracking at Chance Nodes").
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_deficit_against_sampling() {
    let states = dice_states(SEED);
    println!(
        "{} chance states of {ROUNDS} rounds, bias +0.00, afterstates off (Library wins/losses vs rule)",
        states.len()
    );
    for budget in BUDGETS {
        let library = measure(&states, budget, ChanceRule::Library, false, || {
            Noisy::new(0.0)
        });
        println!(
            "N {budget:>3} {:<14} | mse {:.6}",
            "Library",
            mean_square(&library),
        );
        for rule in [ChanceRule::Sampled, ChanceRule::SampledMean] {
            let errors = measure(&states, budget, rule, false, || Noisy::new(0.0));
            let (wins, losses, p) = paired_sign_test(&library, &errors);
            println!(
                "N {budget:>3} {:<14} | mse {:.6} | wins {wins:>4} losses {losses:>4} p {p:.4}",
                format!("{rule:?}"),
                mean_square(&errors),
            );
        }
    }
}

/// Compares the control-variate afterstate estimator against the pseudo-count blend of the library under an unbiased noisy evaluator and a biased one (`docs/open-questions.md`, "Control Variate at Chance Nodes").
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_control_variate() {
    let states = dice_states(SEED);
    println!(
        "{} chance states of {ROUNDS} rounds, afterstates on (ControlVariate wins/losses vs Library)",
        states.len()
    );
    for bias in [0.0, 0.25] {
        for budget in BUDGETS {
            let library = measure(&states, budget, ChanceRule::Library, true, || {
                Noisy::new(bias)
            });
            println!(
                "bias {bias:+.2} N {budget:>3} {:<14} | mse {:.6}",
                "Library",
                mean_square(&library),
            );
            let cv = measure(&states, budget, ChanceRule::ControlVariate, true, || {
                Noisy::new(bias)
            });
            let (wins, losses, p) = paired_sign_test(&cv, &library);
            println!(
                "bias {bias:+.2} N {budget:>3} {:<14} | mse {:.6} | wins {wins:>4} losses {losses:>4} p {p:.4}",
                "ControlVariate",
                mean_square(&cv),
            );
        }
    }
}

/// The rules that the test of the repairs compares: the library, the repairs from the simplest, and the two sampling rules.
const REPAIRS: [ChanceRule; 6] = [
    ChanceRule::Library,
    ChanceRule::Tied,
    ChanceRule::Phased,
    ChanceRule::Inclusion,
    ChanceRule::Sampled,
    ChanceRule::SampledMean,
];

/// Prints the mean error and the mean squared error of every rule of `rules` on `states` at every budget, and for every pair of rules the positions where the first has the lower error, those where the second does, and the P value of the sign test.
fn compare<G: Game + Sync, E: Exact<G>>(
    name: &str,
    states: &[G],
    budgets: &[u32],
    rules: &[ChanceRule],
    afterstates: bool,
    evaluator: impl Fn() -> E + Sync,
) {
    for &budget in budgets {
        let errors: Vec<Vec<f64>> = rules
            .iter()
            .map(|&rule| measure(states, budget, rule, afterstates, &evaluator))
            .collect();
        for (i, rule) in rules.iter().enumerate() {
            let against: Vec<String> = rules
                .iter()
                .enumerate()
                .filter(|&(j, _)| j != i)
                .map(|(j, other)| {
                    let (wins, losses, p) = paired_sign_test(&errors[i], &errors[j]);
                    format!("{other:?} {wins}:{losses} {p:.4}")
                })
                .collect();
            println!(
                "{name} N {budget:>4} {:<11} | bias {:>8.4} mse {:>8.4} | {}",
                format!("{rule:?}"),
                errors[i].iter().sum::<f64>() / errors[i].len() as f64,
                mean_square(&errors[i]),
                against.join(", ")
            );
        }
    }
}

/// Tests the repairs of deficit tracking at chance nodes on fresh states of the dice game and on Solitaire Yahtzee, and on the dice game with afterstate values (`docs/open-questions.md`, "Deficit Tracking at Chance Nodes").
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_repairs_of_deficit_tracking() {
    let dice = dice_states(2);
    compare("dice", &dice, &BUDGETS, &REPAIRS, false, || Noisy::new(0.0));
    let solver = Solver::new(Rules::Official, 0x1fff);
    let yahtzee = chance_states(&Yahtzee::new(Rules::Official), 65, STATES, 2);
    compare("yahtzee", &yahtzee, &BUDGETS, &REPAIRS, false, || {
        Points::new(&solver, None)
    });
    compare(
        "dice, afterstates",
        &dice,
        &BUDGETS,
        &REPAIRS[..4],
        true,
        || Noisy::new(0.0),
    );
}

/// Splits the error of Yahtzee values from the priors: under uniform priors the values of decision nodes average over poor moves, which hides the error of chance nodes, and under priors that know the values of the moves within about a point they do not (`archives/research/experiments-stage-7.md`, repairs of deficit tracking).
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_priors_and_yahtzee_values() {
    let solver = Solver::new(Rules::Official, 0x1fff);
    let states = chance_states(&Yahtzee::new(Rules::Official), 65, 300, 3);
    let rules = [
        ChanceRule::Library,
        ChanceRule::Inclusion,
        ChanceRule::Sampled,
    ];
    for (name, scale) in [("uniform priors", None), ("informed priors", Some(1.0))] {
        compare(
            name,
            &states,
            &[16, 64, 256, 1024, 4096],
            &rules,
            false,
            || Points::new(&solver, scale),
        );
    }
}

/// Compares the standard error that the variance statistics report with the error of the values, on the states and under the informed priors of [`experiment_priors_and_yahtzee_values`]: the root mean square of the error over that of the report, with noise alone and with the luck counted as error too. A report that fits gives 1.
#[test]
#[ignore = "an experiment, not a check; run in release mode"]
fn experiment_standard_errors_of_yahtzee_values() {
    let solver = Solver::new(Rules::Official, 0x1fff);
    let states = chance_states(&Yahtzee::new(Rules::Official), 65, 300, 3);
    for budget in [16, 64, 256, 1024] {
        let mut sums = [0.0; 3];
        for (i, root) in states.iter().enumerate() {
            let mut evaluator = Points::new(&solver, Some(1.0));
            let config = Config {
                seed: i as u64,
                variance: true,
                ..Config::default()
            };
            let mut search = Search::new(*root, config);
            search
                .begin(Spec {
                    root: RootPolicy::Interior,
                    noise: Noise::Zero,
                    ..Spec::halving(budget)
                })
                .unwrap();
            crate::search::_tests::run(&mut search, 1, &mut evaluator);
            let outcome = search.outcome();
            let error = outcome.value().of(0) - evaluator.exact_value(*root);
            let spread = outcome.spread(0).unwrap();
            let visits = f64::from(budget - 1);
            sums[0] += error * error;
            sums[1] += spread.noise / visits;
            sums[2] += (spread.noise + spread.luck) / visits;
        }
        let root = |x: f64| (x / states.len() as f64).sqrt();
        println!(
            "N {budget:>4} | error {:.3} reported {:.3}, ratio {:.2} | with luck {:.3}, ratio {:.2}",
            root(sums[0]),
            root(sums[1]),
            (sums[0] / sums[1]).sqrt(),
            root(sums[2]),
            (sums[0] / sums[2]).sqrt()
        );
    }
}
