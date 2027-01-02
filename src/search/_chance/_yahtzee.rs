//! Tests of rewards, chance, and bounds together on endgames of Solitaire Yahtzee, whose exact values the solver of [`crate::_testing::yahtzee`] gives.

use std::collections::HashMap;

use super::_experiments::{Exact, informed, move_value, state_noise};
use crate::_testing::legal;
use crate::_testing::yahtzee::{Moments, Move, Rules, Solver, Table, Turn, Yahtzee};
use crate::driver::{Evaluated, Evaluator};
use crate::game::GeneralSum;
use crate::search::_reward_tests::assert_values_bounded;
use crate::search::_tests::run;
use crate::search::*;

/// Evaluator for [`Yahtzee`] that returns the exact value plus a fixed noise per state, uniform in `[-5, 5]` points.
pub(super) struct Points<'a> {
    /// The solution of every turn that the searches reach.
    solver: &'a Solver,
    /// The scale in points of informed priors, the softmax of the exact values of the moves divided by it, or `None` for uniform priors.
    scale: Option<f64>,
    /// Solved turns, by open categories, upper total, and the fifty of the Yahtzee box.
    turns: HashMap<(u16, u8, bool), Turn>,
}

impl<'a> Points<'a> {
    /// Creates an evaluator that reads `solver`, with informed priors of the given `scale` or uniform ones.
    pub(super) fn new(solver: &'a Solver, scale: Option<f64>) -> Self {
        Self {
            solver,
            scale,
            turns: HashMap::new(),
        }
    }
}

impl Exact<Yahtzee> for Points<'_> {
    fn exact_value(&mut self, state: Yahtzee) -> f64 {
        // A bound on memory; a turn takes some 17 KB.
        if self.turns.len() > 4096 {
            self.turns.clear();
        }
        self.turns
            .entry((state.open, state.upper, state.fifty))
            .or_insert_with(|| self.solver.turn(state.open, state.upper, state.fifty))
            .value(&state)
    }
}

impl Evaluator<Yahtzee> for Points<'_> {
    fn evaluate(&mut self, batch: &[&Yahtzee], out: &mut Vec<Evaluated<Move, GeneralSum<1>>>) {
        for &state in batch {
            let actions = legal(state);
            let priors = informed(self, state, &actions, self.scale);
            let value = GeneralSum([self.exact_value(*state) + state_noise(state, 5.0)]);
            out.push(Evaluated {
                value,
                actions,
                priors,
            });
        }
    }
}

/// Searches `root` for `budget` visits with packets of `k`, checks every box and every exact node against the solver, when the root is exact, that its luck is a variance of optimal play, and when the search solved its root, that the played action has the best exact value; returns whether it did.
fn check(
    root: Yahtzee,
    solver: &Solver,
    moments: Moments,
    policy: RootPolicy,
    budget: u32,
    k: u32,
) -> bool {
    let label = format!("{root:?}, {policy:?}, budget {budget}, k {k}");
    let mut points = Points::new(solver, None);
    let config = Config {
        variance: true,
        ..Config::default()
    };
    let mut search = Search::new(root, config);
    search
        .begin(Spec {
            root: policy,
            noise: Noise::Zero,
            ..Spec::halving(budget)
        })
        .unwrap();
    run(&mut search, k, &mut points);
    assert_values_bounded(
        &search,
        |state| GeneralSum([points.exact_value(*state)]),
        &label,
    );
    let outcome = search.outcome();
    if search.store.exact(search.root) {
        let (low, high) = moments.variances();
        let spread = outcome.spread(0).unwrap();
        assert_eq!((spread.noise, spread.error), (0.0, Some(0.0)), "{label}");
        assert!(
            low - 1e-6 < spread.luck && spread.luck < high + 1e-6,
            "{label}: luck {} outside [{low}, {high}]",
            spread.luck
        );
    }
    if outcome.stop_reason() != Some(StopReason::Solved) {
        return false;
    }
    if let Some(action) = outcome.played_action() {
        let (got, best) = (
            move_value(&mut points, &root, action),
            points.exact_value(root),
        );
        assert!(
            (got - best).abs() < 1e-9,
            "{label}: played {action:?} worth {got}, best {best}"
        );
    }
    true
}

/// The roots of the endgames: for each set of open categories, with upper totals and a fifty that keep the upper bonus, the extra Yahtzee bonus, and the joker within reach, the start of a turn, which is a chance node, and decisions with rolls left.
fn endgames(open: u16) -> Vec<Yahtzee> {
    let mut roots = Vec::new();
    for rules in [Rules::Official, Rules::UpperFirst, Rules::Plain] {
        for (upper, fifty) in [(40, true), (58, false)] {
            let start = Yahtzee::turn(rules, open, upper, fifty && open & 1 << 11 == 0);
            roots.push(start);
            for (dice, rolls) in [
                ([0, 0, 0, 0, 4, 1], 1),
                ([1, 1, 1, 0, 0, 2], 1),
                ([0, 1, 1, 1, 0, 2], 2),
            ] {
                roots.push(Yahtzee {
                    dice,
                    rolls,
                    rolling: false,
                    ..start
                });
            }
        }
    }
    roots
}

/// Runs [`check`] on the endgames of `open` from position `first` on in steps of `stride`, at every budget, with both roots and packets of 1 and 4, and returns the number of solved searches and of all.
fn check_endgames(open: u16, (first, stride): (usize, usize), budgets: &[u32]) -> (usize, usize) {
    let (mut solved, mut all) = (0, 0);
    for root in endgames(open).into_iter().skip(first).step_by(stride) {
        let solver = Solver::new(root.rules, open);
        let moments = Table::<Moments>::new(root.rules, open).value(&root);
        for &budget in budgets {
            for policy in [RootPolicy::Halving { candidates: 16 }, RootPolicy::Interior] {
                for k in [1, 4] {
                    solved += usize::from(check(root, &solver, moments, policy, budget, k));
                    all += 1;
                }
            }
        }
    }
    (solved, all)
}

/// A seventh of the endgames at a small budget, which keeps the test fast and still meets every set of rules, both starts of turns and decisions, and every kind of bonus.
#[test]
fn boxes_hold_the_exact_values_of_yahtzee_endgames() {
    for (i, open) in [1 << 10, 1 << 4 | 1 << 9, 1 << 5 | 1 << 11 | 1 << 12]
        .into_iter()
        .enumerate()
    {
        check_endgames(open, (i, 7), &[128]);
    }
}

/// Every endgame of the sets of the fast test at larger budgets, and every last turn, which has few enough states to prove.
#[test]
#[ignore = "takes half a minute in release mode, on every core"]
fn yahtzee_endgames_are_solved_correctly() {
    let mut sets: Vec<u16> = (0..13).map(|category| 1 << category).collect();
    sets.extend([1 << 4 | 1 << 9, 1 << 5 | 1 << 11 | 1 << 12]);
    let counts: Vec<(usize, usize)> = std::thread::scope(|scope| {
        let handles: Vec<_> = sets
            .iter()
            .map(|&open| scope.spawn(move || check_endgames(open, (0, 1), &[256, 2048, 50_000])))
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });
    for (open, (solved, all)) in sets.iter().zip(&counts) {
        println!("open {open:#015b}: {solved} of {all} searches solved");
    }
    assert!(counts.iter().take(13).all(|&(solved, _)| solved > 0));
}
