//! Compare the same residual network on host callbacks and a resident tree.
//! Keep predictions at the roots fixed for all repeated searches.

use super::{Case, Instant, Move, Othello, Planes, Record, Result, SLOTS, corpus, input};
use arbolearn_burn::{CudaResidual, planning::Encoding};
use arbolearn_device::{
    BatchedModel, Columns, Config, Expansion, Prediction, Root, Transition, TransitionBatch,
    cuda::CudaMatrix,
};
use serde_json::json;

#[path = "resident/kernel.rs"]
mod kernel;
#[path = "resident/paired.rs"]
mod paired;

fn state(s: Othello) -> [u64; 3] {
    [
        s.own(),
        s.opp(),
        u64::from(s.to_move()) + 2 * u64::from(s.passes()),
    ]
}

fn predict(net: &CudaResidual, boards: &[Othello]) -> Result<Vec<Prediction<Othello>>> {
    let features = boards
        .iter()
        .flat_map(|b| Planes.features(b))
        .collect::<Vec<_>>();
    let output = net.predict(&features)?;
    let mut predictions = Vec::with_capacity(boards.len());
    for (&board, row) in boards.iter().zip(output.as_chunks::<{ SLOTS + 1 }>().0) {
        let done = board.is_over()
            || board.own() == 0
            || board.opp() == 0
            || (board.own() | board.opp()) == u64::MAX;
        let (logits, value) = row.split_at(SLOTS);
        let mover = f64::from(*value.first().ok_or("missing value")?);
        let black = if done {
            f64::from(board.black_lead().signum())
        } else if board.to_move() == 0 {
            mover
        } else {
            -mover
        };
        let mut legal = [false; SLOTS];
        if !done {
            let mut moves = Vec::new();
            board.legal_moves(&mut moves);
            for mv in moves {
                *legal.get_mut(usize::from(mv)).ok_or("invalid move")? = true;
            }
        }
        predictions.push(Prediction::from_logits(
            board,
            usize::from(board.to_move()),
            vec![black, -black],
            &legal,
            logits.iter().copied().map(f64::from).collect(),
        )?);
    }
    if predictions.len() != boards.len() {
        return Err("incomplete prediction batch".into());
    }
    Ok(predictions)
}

fn expand(
    network: &CudaResidual,
    requests: &[Expansion<'_, Othello>],
    replies: &mut TransitionBatch<Othello>,
) -> Result<()> {
    let mut boards = Vec::with_capacity(requests.len());
    for request in requests {
        let mut board = *request.state;
        board.play(Move::try_from(request.action)?);
        boards.push(board);
    }
    for child in predict(network, &boards)? {
        replies.push(Transition {
            child,
            reward: vec![0.; 2],
            discount: 1.,
        });
    }
    Ok(())
}

fn distance(a: &[f64], b: &[f64]) -> Result<f64> {
    if a.len() != b.len() || !a.iter().chain(b).all(|v| v.is_finite()) {
        return Err("nonfinite or incomplete search output".into());
    }
    Ok(a.iter()
        .zip(b)
        .map(|(x, y)| (x - y).abs())
        .fold(0., f64::max))
}

fn audit(a: &Columns, b: &Columns) -> Result<serde_json::Value> {
    if a.actions != b.actions
        || a.players != b.players
        || a.action.len() != b.action.len()
        || a.visits.len() != b.visits.len()
        || a.visits.len() != a.action.len() * SLOTS
    {
        return Err("unaligned trees".into());
    }
    let moves = a
        .action
        .iter()
        .zip(&b.action)
        .filter(|(x, y)| x != y)
        .count();
    let visits = a
        .visits
        .as_chunks::<SLOTS>()
        .0
        .iter()
        .zip(b.visits.as_chunks::<SLOTS>().0)
        .filter(|(x, y)| x != y)
        .count();
    Ok(json!({
        "different_actions": moves, "different_visits": visits,
        "value_error": distance(&a.value,&b.value)?,
        "q_error": distance(&a.qvalues,&b.qvalues)?,
        "policy_error": distance(&a.improved,&b.improved)?,
        "policy_value_error": distance(&a.policy_value,&b.policy_value)?,
    }))
}

fn score(cases: &[Case], actions: &[i64]) -> Result<(usize, i32)> {
    if cases.len() != actions.len() {
        return Err("missing search actions".into());
    }
    let mut count = 0;
    let mut regret = 0;
    for (case, &action) in cases.iter().zip(actions) {
        let (_, value) = case
            .outcomes
            .iter()
            .find(|(a, _)| i64::from(*a) == action)
            .ok_or("illegal search action")?;
        count += usize::from(*value == case.best);
        regret += case.best - value;
    }
    Ok((count, regret))
}

fn measure(
    net: &CudaResidual,
    cases: &[Case],
    budget: u32,
    repeats: Option<usize>,
) -> Result<serde_json::Value> {
    let start = Instant::now();
    let n = cases.len();
    let boards = cases.iter().map(|c| c.root.state).collect::<Vec<_>>();
    let initial = predict(net, &boards)?;
    let packed = initial
        .clone()
        .into_iter()
        .map(|p| p.map_state(state))
        .collect();
    let cpu = BatchedModel::new(initial)?.into_f32()?;
    let batch = BatchedModel::new(packed)?.into_f32()?;
    let device = batch.cuda_typed::<u64>(0)?;
    let roots: Vec<_> = (0..n).map(Root::new).collect();
    let config = Config {
        budget,
        ..Config::default()
    };
    let workspace_bytes = device.workspace_bytes(&roots, config)?;
    let mut search = device.prepare(&roots, config)?;
    let prepare = || -> Result<_> {
        Ok(net.prepare_resident(CudaMatrix::from_rows(128, vec![0.; n * 128], 0)?)?)
    };
    let mut model = prepare()?;
    model.capture()?;
    let prepared_ms = start.elapsed().as_secs_f64() * 1e3;
    let warm = Instant::now();
    let actual = search.run_columns(|b| kernel::apply(&mut model, b))?;
    let initial_ms = warm.elapsed().as_secs_f64() * 1e3;
    let queued = model.with_queue(|q| search.run_columns(|b| kernel::apply(q, b)))??;
    if actual != queued {
        return Err("queued and synchronous graph searches differ".into());
    }
    let host = cpu.search_columns(&roots, config, |r, out| expand(net, r, out))?;
    let comparison = audit(&actual, &host)?;
    let (optimal, regret) = score(cases, &actual.action)?;
    let (host_optimal, host_regret) = score(cases, &host.action)?;
    let mut result = json!({
        "tree_bytes":search.tree_bytes(), "workspace_bytes":workspace_bytes,
        "inference_bytes":model.workspace_bytes(),
        "budget":budget, "batch":n, "rounds":search.rounds(), "precision":"f32",
        "setup_ms": prepared_ms, "first_columns_ms":initial_ms,
        "host_audit":comparison,
        "host_optimal":host_optimal, "host_regret":host_regret,
        "optimal":optimal, "regret":regret, "actions":actual.action,
        "visits":actual.visits, "improved":actual.improved,
        "value":actual.value, "qvalues":actual.qvalues, "policy_value":actual.policy_value,
    });
    let Some(repeats) = repeats else {
        paired::serve(&result, &actual.action, || {
            Ok(model.with_queue(|q| search.run_actions(|b| kernel::apply(q, b)))??)
        })?;
        return Ok(result);
    };
    let mut eager = prepare()?;
    let direct = search.run_columns(|b| kernel::apply(&mut eager, b))?;
    if actual != direct {
        return Err("eager and graph searches differ".into());
    }
    let mut elapsed = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    for i in 0..=repeats {
        for order in 0..4 {
            let slot = if i % 8 < 4 { order } else { 3 - order };
            let k = (slot + i) % 4;
            let now = Instant::now();
            let (got, expected) = if k == 0 {
                (
                    search.run_actions(|b| kernel::apply(&mut model, b))?,
                    &actual.action,
                )
            } else if k == 3 {
                (
                    model.with_queue(|q| search.run_actions(|b| kernel::apply(q, b)))??,
                    &actual.action,
                )
            } else if k == 2 {
                (
                    search.run_actions(|b| kernel::apply(&mut eager, b))?,
                    &direct.action,
                )
            } else {
                (
                    cpu.search_actions(&roots, config, |r, out| expand(net, r, out))?,
                    &host.action,
                )
            };
            let t = now.elapsed().as_secs_f64() * 1e3;
            if &got != expected {
                return Err("recommendations changed during timing".into());
            }
            if i > 0 {
                elapsed.get_mut(k).ok_or("invalid engine")?.push(t);
            }
        }
    }
    let [device_ms, host_ms, eager_ms, queued_ms] = elapsed;
    let object = result.as_object_mut().ok_or("invalid resident report")?;
    for (name, samples) in [
        ("device_ms", device_ms),
        ("queued_ms", queued_ms),
        ("eager_ms", eager_ms),
        ("host_ms", host_ms),
    ] {
        object.insert(name.to_owned(), json!(samples));
    }
    Ok(result)
}

pub(in super::super::super) fn resident_search(args: &[String]) -> Result<()> {
    if let [flag, path] = args
        && flag == "--paired"
    {
        return paired::replay(path);
    }
    let [record, batch, budget, repeats, rest @ ..] = args else {
        return Err(
            "expected --resident-search RECORD BATCH BUDGET REPEATS [WEIGHTS] [--positions PATH] [--math fma|winograd]"
                .into(),
        );
    };
    let batch = batch.parse::<usize>()?;
    let budget = budget.parse::<u32>()?;
    let repeats = repeats.parse::<usize>()?;
    if batch == 0 || budget == 0 || repeats == 0 {
        return Err("batch, budget and repeats must be positive".into());
    }
    let mut record = Record::load(record)?;
    let rest = match rest {
        [path, more @ ..] if !path.starts_with("--") => {
            record.weights = serde_json::from_reader(input(path)?)?;
            more
        }
        other => other,
    };
    let mut positions = None;
    let mut math = None;
    for args in rest.chunks(2) {
        match args {
            [flag, path] if flag == "--positions" && positions.is_none() => positions = Some(path),
            [flag, mode]
                if flag == "--math"
                    && math.is_none()
                    && matches!(mode.as_str(), "fma" | "winograd") =>
            {
                math = Some(mode.as_str())
            }
            _ => return Err("expected [WEIGHTS] [--positions PATH] [--math fma|winograd]".into()),
        }
    }
    if let Some(path) = positions {
        let cases = corpus(serde_json::from_reader(input(path)?)?)?;
        record.independent(&cases)?;
        record.test = cases;
    }
    let math = math.unwrap_or("fma");
    let cases = record
        .test
        .get(..batch)
        .ok_or("batch exceeds test positions")?;
    let c = record.config;
    let net = if math == "winograd" {
        CudaResidual::from_weights_winograd(c, &record.weights, 0)?
    } else {
        CudaResidual::from_weights(c, &record.weights, 0)?
    };
    let result = measure(&net, cases, budget, Some(repeats))?;
    let positions = cases
        .iter()
        .map(|case| {
            json!({
                "moves":case.history, "values":case.outcomes,
                "features":Planes.features(&case.root.state),
                "player":case.root.state.to_move()
            })
        })
        .collect::<Vec<_>>();
    let data = json!({
        "width": c.width, "blocks": c.blocks, "weights":record.weights,
        "positions": positions, "result": result, "math": math,
    });
    println!("{data}");
    Ok(())
}

#[cfg(test)]
#[test]
fn resident_search_handles_passes_elimination_a_full_board_and_inactive_rows() -> Result<()> {
    let position = Othello::from_parts;
    let high = 1u64 << 63;
    let boards = [
        position(1, high, 0, 0),
        position(3, high, 1, 1),
        position(!(high | (high >> 1) | 1), (high >> 1) | 1, 0, 0),
        position(1, 2, 1, 0),
        position(0, 2, 0, 0),
        Othello::new(),
        position(1, high, 0, 2),
    ];
    let c = crate::config(8, 1);
    let weights = (0..c.parameters()?)
        .map(|i| ((i * 37 % 29) as f32 - 14.) / 128.)
        .collect::<Vec<_>>();
    let net = CudaResidual::from_weights(c, &weights, 0)?;
    let initial = predict(&net, &boards)?;
    let rows = initial
        .iter()
        .cloned()
        .map(|v| v.map_state(state))
        .collect();
    let cpu = BatchedModel::new(initial)?.into_f32()?;
    let model = BatchedModel::new(rows)?.into_f32()?;
    let gpu = model.cuda_typed::<u64>(0)?;
    let roots = (0..boards.len()).map(Root::new).collect::<Vec<_>>();
    let cfg = Config {
        budget: 16,
        search_single_action: true,
        ..Config::default()
    };
    let want = cpu.search_columns(&roots, cfg, |r, out| expand(&net, r, out))?;
    assert!(matches!(
        want.action.as_slice(),
        [64, 64, 63, 2, -1, 0..=63, -1]
    ));
    let mut search = gpu.prepare(&roots, cfg)?;
    let mut network =
        net.prepare_resident(CudaMatrix::from_rows(128, vec![1.; 128 * boards.len()], 0)?)?;
    for i in 0..5 {
        if i > 0 {
            network.capture()?;
        }
        let got = if i < 3 {
            search.run_columns(|b| kernel::apply(&mut network, b))?
        } else {
            network.with_queue(|q| search.run_columns(|b| kernel::apply(q, b)))??
        };
        assert_eq!(want.action, got.action);
        assert_eq!(want.visits, got.visits);
        assert!(distance(&want.qvalues, &got.qvalues)? < 2e-6);
        assert!(distance(&want.policy_value, &got.policy_value)? < 2e-6);
        assert!(distance(&want.improved, &got.improved)? < 2e-6);
    }
    Ok(())
}

#[test]
fn resident_search_handles_overflow_even_when_the_child_is_terminal() -> Result<()> {
    use arbolearn_device::{CallbackError, Error};

    // Only row one requests a prediction. Its one legal move eliminates the opponent, so the result is known independently of the network.
    let live = Othello::from_parts(1, 2, 1, 0);
    let inactive = Othello::from_parts(0, 2, 1, 0);
    let c = crate::config(8, 1);
    let healthy = CudaResidual::from_weights(c, &vec![0.; c.parameters()?], 0)?;
    let rows = predict(&healthy, &[inactive, live])?
        .into_iter()
        .map(|v| v.map_state(state))
        .collect();
    let model = BatchedModel::new(rows)?.into_f32()?;
    let gpu = model.cuda_typed::<u64>(0)?;
    let cfg = Config {
        budget: 1,
        search_single_action: true,
        ..Config::default()
    };
    let mut search = gpu.prepare(&[Root::new(0), Root::new(1)], cfg)?;
    assert_eq!(search.rounds(), 1);
    let input = || CudaMatrix::from_rows(128, vec![0.; 256], 0);
    let mut ok = healthy.prepare_resident(input()?)?;
    assert_eq!(search.run_actions(|b| kernel::apply(&mut ok, b))?, [-1, 2]);
    let huge = CudaResidual::from_weights(c, &vec![1e19; c.parameters()?], 0)?;
    let mut bad = huge.prepare_resident(input()?)?;
    let failure = Err(CallbackError::Search(Error::Transition { row: 1 }));
    assert_eq!(search.run_actions(|b| kernel::apply(&mut bad, b)), failure);
    bad.capture()?;
    assert_eq!(
        bad.with_queue(|q| search.run_actions(|b| kernel::apply(q, b)))?,
        failure
    );
    assert_eq!(search.run_actions(|b| kernel::apply(&mut ok, b))?, [-1, 2]);
    Ok(())
}
