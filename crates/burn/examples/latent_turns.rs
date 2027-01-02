//! Train from two-player MCTS targets, then search with learned dynamics.
//! Enumerating the tiny game also gives an exact check on every winning move.

#[path = "../../../examples/common/mod.rs"]
mod common;
use arbolearn::{
    game::Game,
    rl::{
        Discrete, Policy, Step, Transition,
        latent::{Greedy, Turn, Weights},
        planning::{Planner, Position, Uniform},
        training::{ReplayConfig, ReplayTrainer},
    },
    rng::Rng,
    root::Rule,
    search::Noise,
    utility::ZeroSum,
};
use arbolearn_burn::{
    default_device,
    latent::{Shape, Target, Trainer, TurnSample},
};
use arbolearn_device::{Config, nn::LatentNetwork};
use common::Pile;
use std::num::{NonZeroU32, NonZeroUsize};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const STONES: usize = 6;
type Features = [f32; STONES];
type Row<I = Target<ZeroSum>> = TurnSample<Features, ZeroSum, I>;

fn positions() -> impl Iterator<Item = Pile> {
    (1..=STONES as u8).flat_map(|stones| [0, 1].map(|player| Pile { stones, player }))
}

fn view(pile: &Pile) -> Discrete<Turn<Features>, usize> {
    let n = usize::from(pile.stones);
    Discrete::new(
        Turn {
            player: pile.player,
            features: std::array::from_fn(|j| f32::from(j + 1 == n)),
        },
        (0..n.min(2)).collect::<Vec<_>>(),
    )
}

fn teacher() -> Planner<Uniform, u8> {
    let mut teacher = Planner::new(Uniform, 96).with_rule(Rule::Argmax);
    teacher.spec.noise = Noise::Zero;
    // Back up values on forced moves and keep searching if a proof
    // settles the move before it settles the payoff.
    teacher.config.search_single_action = true;
    teacher
}

// Explore both legal slots for both actors. Keep either the original
// search targets or a position for later reanalysis. A terminal pays once.
fn record<I>(mut save: impl FnMut(Position<Pile>) -> Result<I>) -> Result<Vec<Row<I>>> {
    let mut rows = Vec::new();
    for start in positions() {
        for mut moves in 0..8 {
            let mut pile = start.clone();
            while pile.stones != 0 {
                let mut legal = Vec::new();
                pile.legal_actions(&mut legal);
                let info = save(Discrete::new(pile.clone(), legal))?;
                let observation = view(&pile);
                let action = moves % observation.actions.len();
                moves /= 2;
                pile.play(action as u8 + 1);
                let next = if let Some(payoff) = pile.outcome() {
                    Step::terminal(view(&pile), payoff)
                } else {
                    Step::new(view(&pile), ZeroSum(0.))
                };
                rows.push(Transition {
                    observation,
                    action,
                    next,
                    info,
                });
            }
        }
    }
    Ok(rows)
}

fn collect() -> Result<Vec<Row>> {
    let mut teacher = teacher();
    let mut rng = Rng::new(195);
    record(|position| {
        let searched = teacher.act(&position, &mut rng)?;
        let labels = searched.info.map_actions(|n| usize::from(n - 1));
        Ok(Target::from_search(2, &labels)?)
    })
}

fn buffer<I>(rows: Vec<Row<I>>, seed: u64, updates: usize) -> Result<ReplayTrainer<Row<I>>> {
    let mut replay = ReplayTrainer::new(
        ReplayConfig::offline(rows.len(), updates, 48)?,
        seed.wrapping_add(1),
    )?;
    replay.extend(rows);
    Ok(replay)
}

fn train(seed: u64, updates: usize, reanalyze: bool) -> Result<Weights<ZeroSum>> {
    let shape = Shape::new(STONES, 32, 2)?.with_utility::<ZeroSum>()?;
    let mut trainer = Trainer::new(shape, &default_device(), 0.02, seed)?;
    let length = NonZeroUsize::new(3).ok_or("invalid horizon")?;
    let mut loss = 0.;
    let mut searches = 0;
    let mut requested = 0;
    let n;
    if reanalyze {
        let mut teacher = teacher();
        let mut rng = Rng::new(seed);
        let rows = record(|position| Ok((rng.next_u64(), position)))?;
        let mut replay = buffer(rows, seed, updates)?;
        n = replay.replay().len();
        loop {
            let step = replay.completed();
            let report = replay.update_reanalyzed_sequences(
                STONES,
                length,
                &mut teacher,
                |row| (row.info.0.wrapping_add(step), &row.info.1),
                |batch, decisions| {
                    requested += batch
                        .iter()
                        .map(|window| window.steps().len())
                        .sum::<usize>();
                    searches += decisions.unique().len();
                    let labels = decisions.try_map(|d| {
                        Target::from_search(2, &d.info.map_actions(|a| usize::from(a - 1)))
                    })?;
                    trainer.update_reanalyzed_turns(batch, &labels, None)
                },
            )?;
            let Some(value) = report else { break };
            loss = value;
        }
    } else {
        let mut replay = buffer(collect()?, seed, updates)?;
        n = replay.replay().len();
        requested = n;
        searches = n;
        let mut learner = trainer.turn_learner();
        while let Some(report) = replay.update_sequences(&mut learner, STONES, length)? {
            loss = report;
        }
    }
    println!(
        "seed {seed} transitions {n} updates {updates} final loss {loss:.6} searches {searches} requested {requested}"
    );
    Ok(trainer.snapshot()?)
}

#[derive(Default, Debug)]
struct Check {
    forced: usize,
    greedy: usize,
    core: usize,
    packed: usize,
    children: usize,
    actors: usize,
    masks: usize,
    continuations: usize,
    outcomes: usize,
    payoff_error: f64,
    value_error: f64,
}

fn check(w: &Weights<ZeroSum>) -> Result<[Check; 2]> {
    let mut rng = Rng::new(715);
    let mut planner = Planner::new(w.model(1.)?, 32);
    planner.spec.noise = Noise::Zero;
    let mut core = planner
        .recurrent()
        .with_horizon(NonZeroU32::new(2).ok_or("invalid depth")?);
    let network = LatentNetwork::new(w, 1.)?;
    let mut packed = network.planner(Config {
        budget: 32,
        max_depth: Some(2),
        ..Config::default()
    });
    // Check every legal history. The training set only branched over
    // both choices for the first three steps of each game.
    let mut reset = Check::default();
    let mut carried = Check::default();
    let mut work = Vec::new();
    for pile in positions() {
        let state = w.encode_turn(view(&pile).state.view(), None)?;
        work.push((pile, state, 0));
    }
    while let Some((pile, state, depth)) = work.pop() {
        let root = Discrete::new(state, view(&pile).actions);
        let counts = if depth == 0 { &mut reset } else { &mut carried };
        // All remaining moves lose on multiples of three. Count only
        // positions with a unique winning move in the policy comparison.
        let take = usize::from(pile.stones % 3);
        let payoff = if (pile.player == 0) == (take != 0) {
            1.
        } else {
            -1.
        };
        counts.value_error = counts
            .value_error
            .max((root.state.value().0 - payoff).abs());
        if take != 0 {
            counts.forced += 1;
            counts.greedy += usize::from(Greedy.act(&root, &mut rng)?.action + 1 == take);
            counts.core += usize::from(core.act(&root, &mut rng)?.action + 1 == take);
            counts.packed += usize::from(packed.act(&root, &mut rng)?.action + 1 == take);
        }
        for &a in &root.actions {
            let mut child = pile.clone();
            child.play(a as u8 + 1);
            let (r, continuation) = root.state.outcome(a)?;
            let actual = child.outcome().unwrap_or(ZeroSum(0.));
            counts.payoff_error = counts.payoff_error.max((r.0 - actual.0).abs());
            counts.outcomes += 1;
            counts.continuations += usize::from((continuation >= 0.5) == child.outcome().is_none());
            if child.outcome().is_none() {
                let expected = view(&child);
                let imagined = w.imagine(&root.state, a)?;
                counts.children += 1;
                counts.actors += usize::from(imagined.player() == child.player);
                counts.masks += usize::from(imagined.predicted_actions() == expected.actions);
                let next = w.encode_turn(expected.state.view(), Some((&root.state, a, actual)))?;
                work.push((child, next, depth + 1));
            }
            if !r.0.is_finite() {
                return Err("nonfinite payoff".into());
            }
        }
    }
    Ok([reset, carried])
}

fn main() -> Result<()> {
    let seed = std::env::args()
        .nth(1)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(71);
    let updates = std::env::args()
        .nth(2)
        .map(|s| s.parse())
        .transpose()?
        .unwrap_or(224);
    let fresh = match std::env::args().nth(3).as_deref() {
        None => false,
        Some("--reanalyze") => true,
        Some(_) => return Err("usage latent_turns SEED UPDATES [--reanalyze]".into()),
    };
    let results = check(&train(seed, updates, fresh)?)?;
    for (kind, counts) in ["reset", "carried"].into_iter().zip(results) {
        println!(
            "{kind} winning moves out of {} with direct policy {}, core search {}, packed search {}",
            counts.forced, counts.greedy, counts.core, counts.packed
        );
        println!(
            "{kind} imagined turns out of {} with correct actor {}, correct mask {}, continuations {}/{}",
            counts.children, counts.actors, counts.masks, counts.continuations, counts.outcomes
        );
        println!(
            "{kind} maximum absolute error for rewards {:.5}, for solved values {:.5}",
            counts.payoff_error, counts.value_error
        );
    }
    Ok(())
}

#[test]
fn explore_all_legal_slots_and_keep_the_search_labels() -> Result<()> {
    let rows = collect()?;
    let mut covered = std::collections::HashSet::new();
    for row in &rows {
        let state = &row.observation.state;
        let n = 1 + state
            .features
            .iter()
            .position(|&x| x == 1.)
            .ok_or("missing count")?;
        assert!(row.observation.actions.contains(&row.action));
        let won = (state.player == 0) == (n % 3 != 0);
        assert_eq!(row.info.value.0, if won { 1. } else { -1. }, "stones {n}");
        if n % 3 != 0 {
            assert_eq!(row.info.policy.get(n % 3 - 1), Some(&1.));
        }
        covered.insert((state.player, n, row.action));
        if n == row.action + 1 {
            assert!(row.next.end.done());
            assert_eq!(row.next.reward.0, if state.player == 0 { 1. } else { -1. });
        }
    }
    assert_eq!(covered.len(), 2 * (2 * STONES - 1));
    Ok(())
}

#[test]
fn train_and_plan_from_replay() -> Result<()> {
    let [reset, carried] = check(&train(71, 2, false)?)?;
    assert_eq!((reset.forced, reset.outcomes, reset.children), (8, 22, 18));
    assert!(carried.children > reset.children);
    assert!(carried.value_error.is_finite());
    Ok(())
}

#[test]
fn train_and_plan_from_reanalyzed_sequences() -> Result<()> {
    let [reset, carried] = check(&train(71, 2, true)?)?;
    assert_eq!((reset.forced, reset.outcomes, reset.children), (8, 22, 18));
    assert!(carried.children > reset.children && carried.value_error.is_finite());
    Ok(())
}
