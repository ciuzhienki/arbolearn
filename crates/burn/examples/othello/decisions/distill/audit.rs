//! Separate errors in the teacher's predictions from later choices below its root.

use super::*;
use arbolearn::rl::planning::{GameModel, LambdaModel};
use arbolearn::root::Branch;
use arbolearn::search::Outcome;

pub(super) fn replay<E: Evaluator<Board>>(
    model: E,
    roots: &[Position<Board>],
    mode: Mode,
    budget: u32,
    lambda: f64,
) -> Result<Vec<Label>> {
    let mut plan = planner(
        LambdaModel::new(GameModel::new(model), lambda)?,
        mode,
        budget,
    );
    plan.spec.noise = Noise::Drawn;
    let mut rows = Vec::with_capacity(roots.len());
    for (chunk, batch) in roots.chunks(128).enumerate() {
        rows.extend(
            plan.recurrent()
                .inspect(inputs(batch, chunk), |_, out| out.training_targets())?,
        );
    }
    Ok(rows)
}

struct Comparison {
    learned: Label,
    greedy: Label,
    remove_prediction: Label,
    remove_owner: Label,
    remove_opponent: Label,
}

// Hold the tree fixed. Keep the same greedy rule across all ablations, including fractional ties.
fn decompose(
    oracle: &mut explain::Oracle,
    obs: &Position<Board>,
    out: Outcome<'_, Board>,
) -> Result<Comparison> {
    let player = obs.state.to_move();
    let mut branches = Vec::new();
    for a in out.actions().into_iter().filter(|e| e.visits > 0) {
        let q = out
            .value_breakdown(a.action, player, |s| Some(oracle.solve(s)?.of(player)))
            .ok_or("incomplete teacher explanation")?;
        if q.residual().abs() > 1e-11 || q.boundary != 0. || q.chance != 0. {
            return Err("unexplained contribution to teacher Q".into());
        }
        let owner = *q.decisions.get(player as usize).ok_or("missing owner")?;
        let opponent = *q
            .decisions
            .get((1 - player) as usize)
            .ok_or("missing opponent")?;
        branches.push((a.action, q, owner, opponent));
    }
    let rank = |f: fn(f64, f64, f64, f64) -> f64| -> Result<Label> {
        let scores = branches.iter().map(|(a, q, own, opponent)| {
            let v = f(q.reference, q.prediction, *own, *opponent);
            Branch::new(*a, ZeroSum(if player == 0 { v } else { -v }))
        });
        Ok(Rule::GREEDY.targets(player, scores)?)
    };
    Ok(Comparison {
        learned: out.training_targets(),
        greedy: out.targets_with(Rule::GREEDY)?,
        remove_prediction: rank(|r, _, own, opp| r + own + opp)?,
        remove_owner: rank(|r, p, _, opp| r + p + opp)?,
        remove_opponent: rank(|r, p, own, _| r + p + own)?,
    })
}

fn analyze<M>(
    model: &Prediction<M, Planes>,
    cases: &[Case],
    split: &str,
    mode: Mode,
    oracle: &mut explain::Oracle,
) -> Result<()> {
    let roots = positions(mode, cases);
    for budget in [8, 32, 128] {
        let mut direct = planner(Model::new(model), mode, budget);
        direct.spec.noise = Noise::Drawn;
        let mut learned = Vec::new();
        let mut greedy = Vec::new();
        let mut prediction = Vec::new();
        let mut owner = Vec::new();
        let mut opponent = Vec::new();
        for (chunk, batch) in roots.chunks(128).enumerate() {
            for row in
                direct.inspect(inputs(batch, chunk), |obs, out| decompose(oracle, obs, out))?
            {
                let row = row?;
                learned.push(row.learned);
                greedy.push(row.greedy);
                prediction.push(row.remove_prediction);
                owner.push(row.remove_owner);
                opponent.push(row.remove_opponent);
            }
        }
        let full = replay(Model::new(model), &roots, mode, budget, 1.)?;
        if full != learned {
            return Err("the recurrent control changed the reference teacher".into());
        }
        let report = |name: &str, labels: &[Label]| -> Result<()> {
            let (mass, loss) = check_policy(cases, labels)?;
            println!(
                "{split} mode={mode:?} visits={budget} control={name} mass={mass:.6} regret={loss:.6}"
            );
            Ok(())
        };
        report("full", &learned)?;
        report("greedy", &greedy)?;
        report("remove-prediction", &prediction)?;
        report("remove-owner", &owner)?;
        report("remove-opponent", &opponent)?;
        report(
            "lambda-half",
            &replay(Model::new(model), &roots, mode, budget, 0.5)?,
        )?;
        report(
            "lambda-zero",
            &replay(Model::new(model), &roots, mode, budget, 0.)?,
        )?;
        report(
            "exact",
            &replay(explain::solved(model, oracle), &roots, mode, budget, 1.)?,
        )?;
    }
    Ok(())
}

pub(in super::super::super) fn audit() -> Result<()> {
    let cases = dataset(640, 2718)?;
    let (training, test) = cases.split_at(512);
    diagnosis::check_split(training, test)?;
    let teacher = train_teacher(training)?;
    let network = frozen(&teacher)?;
    let mut oracle = explain::Oracle::default();
    for (split, data) in [("train", training), ("test", test)] {
        for mode in [Mode::Pgx, Mode::Gumbel] {
            analyze(&network, data, split, mode, &mut oracle)?;
        }
    }
    Ok(())
}
