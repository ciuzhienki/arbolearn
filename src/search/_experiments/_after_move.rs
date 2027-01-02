//! Test halving after an actual move. Vary quota credit independently of the final ranking.
//! Run with `cargo test --release --lib experiment_after_move -- --ignored --nocapture`.

use super::{Counting, Endgame, Eval, Heuristic, Othello, Rng, Rollouts, sign_test};
use crate::_testing::endgame::{labelled, sampled_position};
use crate::search::_tests::run;
use crate::search::{Config, Noise, Search, Spec, Statistics, StopReason};

const FIRST: u32 = 256;
const SETTINGS: [(u32, Noise); 4] = [
    (64, Noise::Zero),
    (64, Noise::Drawn),
    (256, Noise::Zero),
    (256, Noise::Drawn),
];

/// Use independent streams for the two moves, identical streams for paired continuations.
fn finish(tree: &mut Search<Othello>, eval: Eval, seed: u64) -> u64 {
    let (mut states, mut batches) = (0, 0);
    let mut evaluator = Counting {
        inner: Heuristic,
        states: &mut states,
        batches: &mut batches,
    };
    match eval {
        Eval::Heuristic => run(tree, 1, &mut evaluator),
        Eval::Rollouts => run(
            tree,
            1,
            &mut Counting {
                inner: Rollouts {
                    rng: Rng::new(seed),
                    playouts: 1,
                },
                states: &mut states,
                batches: &mut batches,
            },
        ),
    }
    assert_eq!(tree.outcome().stop_reason(), Some(StopReason::Budget));
    states
}

#[derive(Clone, Copy, Debug)]
struct Decision {
    chosen: u8,
    loss: i32,
}

fn decision(tree: &Search<Othello>, game: &Endgame) -> Decision {
    let chosen = tree.outcome().played_action().unwrap();
    let best = game.moves.iter().map(|m| m.1).max().unwrap();
    let value = game.moves.iter().find(|m| m.0 == chosen).unwrap().1;
    Decision {
        chosen,
        loss: best - value,
    }
}

#[derive(Clone, Copy, Debug)]
struct Continuation {
    states: u64,
    new_counts: Decision,
    total: Decision,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Start {
    Keep,
    Credit,
    Reset,
    Fresh,
}

struct Position {
    tree: Search<Othello>,
    game: Endgame,
    eval: Eval,
    seed: u64,
    kept: Vec<u64>,
}

impl Position {
    fn new(index: u64, eval: Eval, panel: u64) -> Option<Self> {
        let parent = sampled_position(index, 11, panel)?;
        let seed = panel << 32 | index;
        let mut tree = Search::new(
            parent,
            Config {
                seed,
                ..Config::default()
            },
        );
        tree.begin(Spec {
            noise: Noise::Zero,
            ..Spec::halving(FIRST)
        })
        .unwrap();
        finish(&mut tree, eval, seed ^ 0x5eed);
        let chosen = tree.outcome().played_action().unwrap();
        tree.advance(chosen).unwrap();
        // The solver never supplies a search input. Only score replies where some moves have a different win/draw/loss value.
        let game = labelled::<false>(*tree.root_state())?;
        let kept: Vec<_> = tree.outcome().visit_counts().map(|(_, n, _)| n).collect();
        assert_eq!(kept.iter().sum::<u64>(), tree.outcome().visits().0);
        Some(Self {
            tree,
            game,
            eval,
            seed,
            kept,
        })
    }

    fn play(&self, budget: u32, noise: Noise, start: Start) -> Continuation {
        let mut tree = if start == Start::Fresh {
            Search::new(self.game.position, self.tree.config)
        } else {
            self.tree.clone()
        };
        // The first move used no Gumbel draws.
        assert_eq!(tree.rng, self.tree.rng);
        let credit = start == Start::Credit;
        let keep = matches!(start, Start::Keep | Start::Credit);
        let old = if keep {
            self.kept.iter().sum::<u64>()
        } else {
            0
        };
        let credit_count = if credit { old } else { 0 };
        tree.begin(Spec {
            statistics: if keep {
                Statistics::Keep
            } else {
                Statistics::Reset
            },
            noise,
            ..Spec::halving(budget + u32::try_from(credit_count).unwrap())
        })
        .unwrap();
        // Every move is a candidate at both budgets. The experimental schedule treats old visits as already placed against a larger budget.
        assert!(self.kept.len() <= 10);
        if credit {
            tree.root_new.clone_from(&self.kept);
            tree.total_new = old;
        }
        let states = finish(&mut tree, self.eval, self.seed ^ 0xa57e);
        let out = tree.outcome();
        let new = u64::from(budget);
        assert_eq!(out.visits(), (old + new, credit_count + new));
        assert!(out.halving().unwrap().candidates().count() == self.kept.len());
        if !keep {
            let choice = decision(&tree, &self.game);
            return Continuation {
                states,
                new_counts: choice,
                total: choice,
            };
        }
        let total_counts: Vec<_> = out.visit_counts().map(|(_, n, _)| n).collect();
        for ((&n, &kept), &placed) in total_counts.iter().zip(&self.kept).zip(&tree.root_new) {
            assert_eq!(n, placed + if credit { 0 } else { kept });
        }
        // With no requests in flight, change just the visits seen by the live ranking. Both decisions use identical values, Gumbel draws, and priors.
        tree.root_new = total_counts;
        tree.total_new = old + new;
        let total = decision(&tree, &self.game);
        for (n, &kept) in tree.root_new.iter_mut().zip(&self.kept) {
            *n -= kept;
        }
        tree.total_new = new;
        let new_counts = decision(&tree, &self.game);
        Continuation {
            states,
            new_counts,
            total,
        }
    }
}

struct Trial {
    key: Othello,
    old: u64,
    settings: [[Continuation; 4]; 4],
}

fn trial(index: u64, eval: Eval, panel: u64) -> Option<Trial> {
    let p = Position::new(index, eval, panel)?;
    let settings = SETTINGS.map(|(n, noise)| {
        [Start::Keep, Start::Credit, Start::Reset, Start::Fresh]
            .map(|start| p.play(n, noise, start))
    });
    Some(Trial {
        key: p.game.position,
        old: p.kept.iter().sum(),
        settings,
    })
}

#[test]
fn credit_does_not_change_the_number_of_additional_visits() {
    for eval in [Eval::Heuristic, Eval::Rollouts] {
        let test = (0..48).find_map(|i| trial(i, eval, 37)).unwrap();
        assert!(test.old > 0 && test.old < u64::from(FIRST));
        for (variants, (budget, _)) in test.settings.into_iter().zip(SETTINGS) {
            for (i, result) in variants.into_iter().enumerate() {
                let root_evaluation = u64::from(i == 3);
                assert!(result.states <= u64::from(budget) + root_evaluation);
                assert!((0..=2).contains(&result.total.loss));
                assert!((0..=2).contains(&result.new_counts.loss));
            }
        }
    }
}

fn report(rows: &[Trial], setting: usize) {
    let (budget, noise) = SETTINGS[setting];
    for (i, label) in ["control", "rank", "quota", "both", "reset", "fresh"]
        .into_iter()
        .enumerate()
    {
        let (mut hit, mut win, mut lose, mut changed, mut loss, mut states) = (0, 0, 0, 0, 0, 0);
        for row in rows {
            let [a, b, reset, fresh] = row.settings[setting];
            let choice = [
                a.new_counts,
                a.total,
                b.new_counts,
                b.total,
                reset.new_counts,
                fresh.new_counts,
            ][i];
            hit += usize::from(choice.loss == 0);
            changed += usize::from(choice.chosen != a.new_counts.chosen);
            win += usize::from(choice.loss == 0 && a.new_counts.loss > 0);
            lose += usize::from(choice.loss > 0 && a.new_counts.loss == 0);
            loss += choice.loss;
            states += [a, a, b, b, reset, fresh][i].states;
        }
        let p = sign_test(win, lose);
        println!(
            "new={budget} noise={noise:?} variant={label} hits={hit} loss={loss} states={states} changed={changed} wins={win} losses={lose} p={p:.6}"
        );
    }
}

#[test]
#[ignore = "paired quotas and rankings at the next Othello move"]
fn experiment_after_move() {
    for panel in [73, 89] {
        experiment(panel);
    }
}

fn experiment(panel: u64) {
    let candidates = 4096;
    let threads = std::thread::available_parallelism().unwrap().get().min(12) as u64;
    for eval in [Eval::Heuristic, Eval::Rollouts] {
        let rows: Vec<_> = std::thread::scope(|scope| {
            let jobs: Vec<_> = (0..threads)
                .map(|worker| {
                    scope.spawn(move || {
                        (worker..candidates)
                            .step_by(threads as usize)
                            .filter_map(|i| trial(i, eval, panel))
                            .collect::<Vec<_>>()
                    })
                })
                .collect();
            jobs.into_iter()
                .flat_map(|job| job.join().unwrap())
                .collect()
        });
        let unique: std::collections::HashSet<_> = rows.iter().map(|r| r.key).collect();
        assert_eq!(unique.len(), rows.len());
        let mut kept: Vec<_> = rows.iter().map(|row| row.old).collect();
        kept.sort_unstable();
        println!(
            "panel={panel} candidates={candidates} eval={eval:?} size={} min={} median={} max={} kept={}",
            rows.len(),
            kept[0],
            kept[kept.len() / 2],
            kept[kept.len() - 1],
            kept.iter().sum::<u64>()
        );
        for setting in 0..SETTINGS.len() {
            report(&rows, setting);
        }
    }
}
