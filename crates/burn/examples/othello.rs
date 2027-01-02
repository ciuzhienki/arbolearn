//! Fit a convolutional policy and a value for the mover on short endgames. Test the same frozen weights directly and through batched tree search.

use arbolearn::game::ZeroSum;
use arbolearn::rl::planning::{Planner, Position, SearchDecision};
use arbolearn::rl::{Decision, Discrete, reanalyze};
use arbolearn::rng::Rng;
use arbolearn::root::Selection;
use arbolearn::search::{Noise, TrainingTargets};
use arbolearn_burn::planning::{Encoding, Prediction};
use arbolearn_burn::{PolicyValue, ResidualConfig, ResidualNet, default_device};
use std::collections::HashSet;

// Use the same rules adapter as the CPU benchmark and the device example.
#[allow(dead_code)]
#[path = "../../bench/compare/src/othello/adapter.rs"]
mod board;
use ::othello::PASS;
use board::{Move, Othello};
#[path = "othello/bench.rs"]
mod bench;
#[cfg(all(feature = "cuda-fast", feature = "resident"))]
#[path = "../../bench/compare/src/othello/bitboard.rs"]
mod bitboard;
#[path = "othello/calibration.rs"]
mod calibration;
#[path = "othello/decisions.rs"]
mod decisions;
#[path = "othello/diagnosis.rs"]
mod diagnosis;
use ::othello as solver;
#[path = "othello/symmetry.rs"]
mod symmetry;
use symmetry::Views;
#[path = "othello/training.rs"]
mod training;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Agent = PolicyValue<ResidualNet, Planes>;
type Frozen = Prediction<ResidualNet, Planes>;
const SLOTS: usize = PASS as usize + 1;

#[derive(Clone, Copy)]
struct Planes;

impl Encoding for Planes {
    type State = Othello;
    fn features(&self, state: &Othello) -> Vec<f32> {
        (0..64)
            .flat_map(|i| {
                let bit = 1_u64 << i;
                [
                    f32::from(state.own() & bit != 0),
                    f32::from(state.opp() & bit != 0),
                ]
            })
            .collect()
    }

    fn slot(&self, _: &Othello, action: Move) -> usize {
        usize::from(action)
    }
}

fn config(width: usize, blocks: usize) -> ResidualConfig {
    ResidualConfig {
        image: [8, 8, 2],
        width,
        blocks,
        actions: SLOTS,
        values: 1,
    }
}

#[derive(Clone)]
struct Case {
    history: Vec<Move>,
    root: Position<Othello>,
    target: SearchDecision<Othello>,
    outcomes: Vec<(Move, i32)>,
    best: i32,
}

impl Case {
    // Solver scores belong to the player at the parent. Convert once to fixed coordinates. The mover head reads the correct coordinate at the child, even after a pass.
    fn child(&self, index: usize) -> Result<(Othello, ZeroSum)> {
        let &(action, score) = self.outcomes.get(index).ok_or("unknown move")?;
        let mut state = self.root.state;
        let sign = if state.to_move() == 0 { 1. } else { -1. };
        state.play(action);
        Ok((state, ZeroSum(sign * f64::from(score))))
    }

    fn new(state: Othello, history: Vec<Move>) -> Option<Self> {
        Self::from_scores(state, history, solver::Solver::new().values(&state))
    }

    // Solver scores use the mover's coordinates. Give the same root rule these labels and the Q estimates obtained from a live search.
    fn policy_for(
        outcomes: &[(Move, i32)],
        rule: arbolearn::root::Rule,
    ) -> Result<Vec<(Move, f64)>> {
        let branches = outcomes
            .iter()
            .map(|&(a, v)| arbolearn::root::Branch::new(a, f64::from(v)));
        let mut policy = rule.targets(0, branches)?.policy;
        policy.retain(|&(_, p)| p > 0.);
        Ok(policy)
    }

    fn informative(&self) -> bool {
        self.outcomes.iter().any(|&(_, score)| score != self.best)
    }

    fn from_scores(state: Othello, history: Vec<Move>, outcomes: Vec<(Move, i32)>) -> Option<Self> {
        Self::solved(state, history, outcomes).filter(Self::informative)
    }

    // A value prediction is still meaningful when every action loses.
    fn solved(state: Othello, history: Vec<Move>, outcomes: Vec<(Move, i32)>) -> Option<Self> {
        if outcomes.len() < 2 {
            return None;
        }
        let best = outcomes.iter().map(|(_, v)| *v).max()?;
        let policy = Self::policy_for(&outcomes, arbolearn::root::Rule::GREEDY).ok()?;
        let sign = if state.to_move() == 0 { 1. } else { -1. };
        let target = Decision {
            action: policy.first()?.0,
            info: TrainingTargets {
                policy,
                value: Some(ZeroSum(sign * f64::from(best))),
            },
        };
        let root = Discrete::new(state, outcomes.iter().map(|(a, _)| *a).collect::<Vec<_>>());
        Some(Self {
            history,
            root,
            target,
            outcomes,
            best,
        })
    }
}

fn dataset(n: usize, seed: u64) -> Result<Vec<Case>> {
    let mut rng = Rng::new(seed);
    let mut seen = HashSet::new();
    let mut cases = Vec::new();
    let mut actions = Vec::new();
    for _ in 0..100 * n {
        let mut game = Othello::new();
        let mut history = Vec::with_capacity(64);
        let empty = 6 + (cases.len() % 2) as u32;
        while (game.own() | game.opp()).count_zeros() > empty && !game.is_over() {
            actions.clear();
            game.legal_moves(&mut actions);
            let i = rng.index(actions.len()).ok_or("no legal move")?;
            let action = *actions.get(i).ok_or("invalid sample")?;
            history.push(action);
            game.play(action);
        }
        if game.move_mask().count_ones() >= 2
            && seen.insert(game)
            && let Some(case) = Case::new(game, history)
        {
            cases.push(case);
            if cases.len() == n {
                return Ok(cases);
            }
        }
    }
    Err("insufficient distinct endgames".into())
}

fn train(agent: &mut Agent, cases: &[Case], epochs: usize, children: bool) -> Result<()> {
    let order = cases.iter().map(|case| (case, &case.target.info)).collect();
    fit_labels(agent, order, epochs, children)
}

type Label = TrainingTargets<Move, ZeroSum>;

fn fit_labels(
    agent: &mut Agent,
    mut order: Vec<(&Case, &Label)>,
    epochs: usize,
    children: bool,
) -> Result<()> {
    let mut rng = Rng::new(731);
    let mut values = Rng::new(1231);
    for epoch in 0..epochs {
        rng.shuffle(&mut order);
        let mut loss = 0.;
        for batch in order.chunks(32) {
            let samples = batch
                .iter()
                .map(|(case, label)| (&case.root, *label))
                .collect::<Vec<_>>();
            let mean = if children {
                let states = batch
                    .iter()
                    .map(|(case, _)| {
                        let i = values.index(case.outcomes.len()).ok_or("no outcomes")?;
                        case.child(i)
                    })
                    .collect::<Result<Vec<_>>>()?;
                let pairs = states
                    .iter()
                    .map(|(child, v)| (child, *v))
                    .collect::<Vec<_>>();
                agent.update_targets(&samples, Some(&pairs))?
            } else {
                agent.update_targets(&samples, None)?
            };
            loss += f64::from(mean) * batch.len() as f64;
        }
        eprintln!(
            "Epoch {}, mean loss {:.5}",
            epoch + 1,
            loss / order.len() as f64
        );
    }
    Ok(())
}

fn score(cases: &[Case], moves: impl IntoIterator<Item = Move>, label: &str) -> Result<()> {
    let mut exact = 0;
    let mut regret = 0;
    let mut count = 0;
    for (case, action) in cases.iter().zip(moves) {
        let (_, value) = case
            .outcomes
            .iter()
            .find(|(a, _)| *a == action)
            .ok_or("illegal choice")?;
        exact += usize::from(*value == case.best);
        regret += case.best - *value;
        count += 1;
    }
    if count != cases.len() {
        return Err("short predictions".into());
    }
    eprintln!(
        "{label}, {exact}/{count} optimal, mean regret {:.5}",
        f64::from(regret) / count as f64
    );
    Ok(())
}

fn direct_actions<M>(snapshot: &Prediction<M, Planes>, cases: &[Case]) -> Result<Vec<Move>> {
    direct_views(snapshot, cases, Views::default())
}

fn direct_views<M>(
    snapshot: &Prediction<M, Planes>,
    cases: &[Case],
    views: Views,
) -> Result<Vec<Move>> {
    let refs = cases
        .iter()
        .map(|case| &case.root.state)
        .collect::<Vec<_>>();
    let estimates = views.predict(snapshot, &refs)?;
    estimates
        .into_iter()
        .map(|row| {
            Selection::mode(row.priors.into_iter().map(f64::from))
                .and_then(|i| row.actions.get(i).copied())
                .ok_or_else(|| "missing estimate".into())
        })
        .collect()
}

fn direct<M>(snapshot: &Prediction<M, Planes>, cases: &[Case], label: &str) -> Result<()> {
    score(cases, direct_actions(snapshot, cases)?, label)
}

fn search<M: Clone>(
    snapshot: &Prediction<M, Planes>,
    cases: &[Case],
    visits: u32,
) -> Result<Vec<Move>> {
    let mut teacher = Planner::new(snapshot.clone(), visits);
    teacher.spec.noise = Noise::Zero;
    let roots = cases.iter().enumerate().map(|(i, c)| (i as u64, &c.root));
    Ok(reanalyze(&mut teacher, roots)?
        .into_iter()
        .map(|d| d.action)
        .collect())
}

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let (measure, width, blocks) = match args.as_slice() {
        [] => (false, 16, 1),
        [flag] if matches!(flag.as_str(), "--benchmark-search" | "--benchmark-recurrent" | "--explain") => (false, 16, 1),
        [flag] if flag == "--compare" && cfg!(any(feature = "cpu-fast", feature="cuda-fast")) => (false, 16, 1),
        [flag] if flag == "--compare" => return Err("--compare requires cpu-fast or cuda-fast".into()),
        [flag, rest @ ..] if matches!(flag.as_str(), "--benchmark-training" | "--profile-training" | "--benchmark-packed") => return training::run(rest, flag),
        [flag, rest @ ..] if flag == "--paired-quality" => return training::paired_quality(rest),
        [flag, rest @ ..] if flag == "--sweep-training" => return training::sweep(rest),
        #[cfg(all(feature = "cuda-fast", feature = "resident"))]
        [flag, rest @ ..] if flag == "--resident-search" => return training::resident_search(rest),
        [flag, rest @ ..] if flag == "--fit-search" => return training::train_search(rest),
        [flag, rest @ ..] if flag == "--distill-training" => return training::distill(rest),
        [flag, rest @ ..] if flag == "--audit-gradient" => return training::audit_gradient(rest),
        [flag, file] if flag == "--audit-training" => return training::audit(file),
        [flag, rest @ ..] if flag == "--trace-training" => return training::trace(rest),
        [flag, rest @ ..] if flag == "--refit-training" => return training::refit(rest),
        #[cfg(feature = "profile-rolling")]
        [flag, rest @ ..] if flag == "--student-training" => return training::student_training(rest),
        #[cfg(not(feature = "profile-rolling"))]
        [flag, ..] if flag == "--student-training" => return Err("--student-training requires profile-rolling with eager CUDA".into()),
        [flag, rest @ ..] if flag == "--replay-training" => return training::replay(rest),
        [flag] if flag == "--distill" => return decisions::distill(&[128]),
        [flag] if flag == "--distill-audit" => return decisions::audit_distillation(),
        [flag] if flag == "--distill-swap" => return decisions::swap(2718, 2026),
        [flag] if flag == "--distill-swap-confirm" => {
            for i in 0..8 {
                decisions::swap(9200 + i, 7220 + i)?;
            }
            return Ok(());
        }
        [flag] if flag == "--distill-grid" => return decisions::distill(&[8, 32, 128]),
        [flag, visits] if flag == "--distill" => return decisions::distill(&[visits.parse()?]),
        [flag] if flag == "--audit" => return diagnosis::run(2718, 2026, true),
        [flag] if flag == "--explain-confirm" => {
            let device = default_device();
            for i in 0..8 {
                let seed = 9200 + i;
                let cases=dataset(640,seed)?;
                let (training,held_out)=cases.split_at(512);
                diagnosis::check_split(training,held_out)?;
                let model=ResidualNet::new(config(16,1), &device,7220+i)?;
                let mut agent=PolicyValue::for_mover(model,Planes,&device,0.002)?;
                train(&mut agent,training,4,true)?;
                println!("confirmation dataset={seed}");
                decisions::explain(&agent,held_out,false)?;
            }
            return Ok(());
        }
        [flag] if flag == "--confirm" => {
            for i in 0..8 {
                diagnosis::run(9200 + i, 7220 + i, false)?;
            }
            return Ok(());
        }
        [flag, w, b] | [flag, w, b, _] if matches!(flag.as_str(), "--benchmark" | "--benchmark-reduce") => (true, w.parse()?, b.parse()?),
        _ => return Err("usage: othello [--benchmark WIDTH BLOCKS [REPEATS]|--benchmark-reduce WIDTH BLOCKS [REPEATS]|--benchmark-search|--benchmark-recurrent|(--benchmark-training|--benchmark-packed|--profile-training) PATH HOLDOUT WIDTH BLOCKS EPOCHS roots|children|tree|rounds|stratified|siblings REPEATS [fma|tf32|fma-auto|tf32-auto|winograd|winograd-rows|winograd-tiles|fma-board] [--value-roots PATH] [--d4 | --d4-cycle | --d4-balanced] [--init-seed N] [--shuffle-seed N]|--refit-training RECORD [--backend burn|packed] [--repeat N] [--math MODE] [--require-exact | [--target-epsilon E | --target-temperature T [--target-optimality A]] [--root-value-weight W [--root-value-balance B]] [--root-value-target optimal|uniform|policy | --root-value-temperature T | --root-value-epsilon E] [--average COUNT INTERVAL] [--peak-rate RATE] [--policy-decay COEFFICIENT] [--policy-locality RADIUS NEAR FAR] [--value-symmetry BLEND GAIN] [--warmup UPDATES] [--cosine UPDATES FINAL_RATE]]|--replay-training RECORD [WEIGHTS]|--audit-training RECORD|--audit-gradient RECORD [--first WEIGHTS] [--gradient DERIVATIVES] [--packed [--math MODE]] [--flip SAMPLE LAYER CELL CHANNEL] [TARGET OPTIONS]|--trace-training RECORD BATCH BUDGET PACKET ROWS|--paired-quality MANIFEST [--require-no-worse]|--sweep-training RECORD [WEIGHTS | --checkpoints WEIGHTS ...] [--calibrate PATH] [--positions PATH] [--views N | --root-views N] [--fit-heads | --fit-context | --guard-draws [RMSE_RATIO] | --fit-board [RMSE_RATIO] | --fit-moves [RMSE_RATIO] | --fit-win-loss [RMSE_RATIO] | --fit-replies [RMSE_RATIO]] [--interior-prior SCALE] [--sharing LIST | --value-errors | --readouts [--value-errors] | --fit-readout [--value-errors]] [--budgets LIST | --row-budgets LIST] [--depths LIST] [--batches LIST] [--repeat N]|--fit-search cpu|gpu PATH HOLDOUT WIDTH BLOCKS EPOCHS roots|children|tree|rounds|stratified|siblings [--d4 | --d4-cycle | --d4-balanced] [--value-roots PATH] [--init-seed N] [--shuffle-seed N] [--distill] [SWEEP OPTIONS]|--distill-training RECORD VISITS [WEIGHTS] [--max-depth N]|--distill [VISITS]|--distill-grid|--distill-audit|--distill-swap|--distill-swap-confirm|--explain|--explain-confirm|--audit|--confirm|--compare]".into()),
    };
    let device = default_device();
    let model = ResidualNet::new(config(width, blocks), &device, 2026)?;
    if measure {
        let reduce = args.first().is_some_and(|a| a == "--benchmark-reduce");
        let repeats = args
            .get(3)
            .map(|s| s.parse::<usize>())
            .transpose()?
            .unwrap_or(7);
        if repeats == 0 {
            return Err("expected a positive number of warm repetitions".into());
        }
        return bench::measure(model, &dataset(128, 2718)?, &device, reduce, repeats);
    }
    let cases = dataset(640, 2718)?;
    let (train_set, held_out) = cases.split_at(512);
    let mut agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    direct(&agent.evaluator(), held_out, "Before training")?;
    train(&mut agent, train_set, 4, true)?;
    if args
        .first()
        .is_some_and(|flag| flag == "--benchmark-search")
    {
        return decisions::run(&agent, held_out);
    }
    if args.first().is_some_and(|flag| flag == "--explain") {
        diagnosis::check_split(train_set, held_out)?;
        return decisions::explain(&agent, held_out, true);
    }
    let snapshot = agent.evaluator();
    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    let snapshot = {
        #[cfg(feature = "cpu-fast")]
        let packed = snapshot.clone().prepare_cpu()?;
        #[cfg(not(feature = "cpu-fast"))]
        let packed = snapshot.clone().prepare_cuda(0)?;
        if args.first().is_some_and(|flag| flag == "--compare") {
            bench::compare(&snapshot, &packed, held_out)?;
            #[cfg(not(feature = "cpu-fast"))]
            {
                eprintln!("Use explicit sums for the Burn heads");
                let frozen = ResidualNet::from_weights(
                    agent.model().config(),
                    &agent.model().export()?,
                    &device,
                )?;
                let strict =
                    PolicyValue::for_mover(frozen.with_reduction_heads(), Planes, &device, 0.002)?;
                bench::compare(&strict.evaluator(), &packed, held_out)?;
            }
            return Ok(());
        }
        packed
    };
    if args
        .first()
        .is_some_and(|flag| flag == "--benchmark-recurrent")
    {
        diagnosis::check_split(train_set, held_out)?;
        return decisions::benchmark_recurrent(&snapshot, held_out);
    }
    direct(&snapshot, held_out, "Direct")?;
    for budget in [8, 32, 128] {
        score(
            held_out,
            search(&snapshot, held_out, budget)?,
            &format!("{budget} visits"),
        )?;
    }
    Ok(())
}
