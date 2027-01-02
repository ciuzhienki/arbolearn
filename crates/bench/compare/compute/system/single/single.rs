//! Compare the first update after a checkpoint on exactly the same model and observations.

use super::*;
use crate::_matrix::product;

const AT: usize = 31;

fn bits(values: &[f32]) -> Vec<u32> {
    assert!(values.iter().all(|v| v.is_finite()));
    values.iter().map(|v| v.to_bits()).collect()
}

fn witness(x: &[f32], weights: &[f32]) -> Value {
    for j in 0..127 {
        let w = (0..13).map(|i| weights[i * 127 + j]).collect::<Vec<_>>();
        let mut fused = 0.;
        let mut separate = 0f32;
        for (&a, &b) in x.iter().zip(&w) {
            fused = a.mul_add(b, fused);
            separate += a * b;
        }
        if fused.to_bits() != separate.to_bits() {
            return json!({"column":j, "matrix":bits(&w), "fused":fused.to_bits(),
                          "split":separate.to_bits(), "bias":weights[13*127+j].to_bits()});
        }
    }
    Value::Null
}

fn projection(run: &CpuRun<'_>, x: &[f32], weights: &[f32]) -> Value {
    let shape = run.state.shape;
    assert_eq!(
        (x.len(), shape.input, shape.width, shape.output),
        (13, 13, 127, 5)
    );
    let mut results = Vec::new();
    for count in [1, 2, 4, 9, 10, 12, 13] {
        let inputs = x.repeat(count);
        let mut product_out = vec![0.; count * 127];
        let mut hidden = vec![0.; count * 127];
        product::<false, false, false>(
            &inputs,
            &weights[..13 * 127],
            &mut product_out,
            count,
            13,
            127,
        );
        shape.hidden(weights, &inputs, &mut hidden);
        results.push(
            json!({"rows":count,"raw":bits(&product_out[..127]), "hidden":bits(&hidden[..127])}),
        );
    }
    json!({"witness":witness(x,weights),"results":results})
}

fn changes(before: &[f32], after: &[f32]) -> usize {
    assert_eq!(before.len(), after.len());
    bits(before)
        .iter()
        .zip(bits(after))
        .filter(|(a, b)| **a != *b)
        .count()
}

fn step(run: &mut CpuRun<'_>, table: Option<&Index>) -> Result<u32> {
    let mut cache = table.map(|t| t.attach(run));
    let loss = cache::step(run, &mut cache)?.ok_or("no update")?;
    assert!(loss.huber.is_finite());
    assert_eq!(loss.huber.to_bits(), loss.objective.to_bits());
    assert_eq!(run.completed(), AT + 1);
    Ok(loss.huber.to_bits())
}

fn table(replay: &MlpSchedule, name: &str) -> Result<(Option<Index>, usize)> {
    if name == "restart" {
        return Ok((None, 0));
    }
    let begin = if name == "whole" { 0 } else { AT };
    let mut index = index::table(replay, begin, AT + 1, &mut index::Work::default())?;
    let built = index.count;
    if built == 1 {
        if name == "guard" {
            return Ok((None, built));
        }
        if name == "pad" {
            index.inputs.extend_from_within(..);
            index.count = 2;
        }
    }
    Ok((Some(index), built))
}

fn readout(data: &Problem, evidence: &Evidence) -> Result<Value> {
    Ok(json!([
        actions(data, &evidence.models.0)?,
        actions(data, &evidence.models.1)?
    ]))
}

fn case(seed: u64) -> Result<Value> {
    let data = Case {
        task: Task::Inventory,
        seed,
        steps: 12,
    }
    .data()?;
    let rows = stream(&data, "mix")?;
    let replay = packed(&data, &rows)?;
    let plan = replay.decisions()?;
    let mut run = plan.start(&initial(&data, 0)?, DecisionLoss::Huber)?;
    for _ in 0..AT {
        let loss = run.advance()?.ok_or("short prefix")?;
        assert!(loss.huber.is_finite());
        if run.completed().is_multiple_of(PERIOD) {
            run.sync();
        }
    }
    assert_eq!(replay.batches[AT].base.len(), 4);
    let x = &replay.batches[AT].actions.current[..13];
    let online = projection(&run, x, &run.state.online.weights);
    let target = projection(&run, x, &run.state.target);
    let checkpoint = run.checkpoint();
    let before = save(&run, vec![])?;
    let loss = step(&mut run, None)?;
    let after = save(&run, vec![])?;
    let mut branches = Vec::new();
    for name in ["restart", "suffix", "guard", "pad", "whole"] {
        let mut branch = checkpoint.clone().resume()?;
        assert!(save(&branch, vec![])? == before);
        let (index, built) = table(&replay, name)?;
        let active = index.as_ref().map_or(0, |t| t.count);
        let objective = step(&mut branch, index.as_ref())?;
        let out = save(&branch, vec![])?;
        let a = &run.state.online;
        let b = &branch.state.online;
        assert_eq!(bits(&branch.state.target), bits(&run.state.target));
        let delta = json!({
            "hidden":changes(&run.work.activations[..4*127], &branch.work.activations[..4*127]),
            "predictions":changes(&run.predictions[..4], &branch.predictions[..4]),
            "targets":changes(&run.work.targets,&branch.work.targets),
            "gradient":changes(&run.grad,&branch.grad),
            "first":changes(&a.first,&b.first),
            "second":changes(&a.second,&b.second),
            "weights":changes(&a.weights,&b.weights),
        });
        branches.push(json!({
            "name":name,"built":built,"active":active,"loss":objective,
            "changes":delta, "greedy":readout(&data,&out)?, "state":digest(&out.state)?
        }));
    }
    Ok(json!({
        "seed":seed,"completed":AT,"replay":checkpoint::replay_digest(&replay)?,
        "input":bits(x),"online":online,"target":target,
        "before":digest(&before.state)?, "state":digest(&after.state)?, "loss":loss,
        "greedy":readout(&data,&after)?, "branches":branches
    }))
}

#[test]
fn one_step_and_projection_have_the_expected_dimensions() -> Result<()> {
    let output = case(1_233_820)?;
    assert_eq!(output["branches"].as_array().ok_or("branches")?.len(), 5);
    assert_eq!(output["branches"][0]["state"], output["state"]);
    Ok(())
}

#[test]
#[ignore = "one registered diagnosis on each processor"]
fn observe() -> Result<()> {
    let mut file = fs::File::create_new("diagnosis.jsonl")?;
    for line in include_str!("single.txt").lines() {
        let result = case(line.parse()?)?;
        serde_json::to_writer(&mut file, &result)?;
        writeln!(file)?;
    }
    file.sync_all()?;
    Ok(())
}
