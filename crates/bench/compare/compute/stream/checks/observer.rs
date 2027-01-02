//! Additional tests on a private copy, independent of the frozen study.

use super::*;

#[test]
fn reject_inconsistent_restoration() -> Result<()> {
    let stable = Weighting::Stable;
    let mut avg = Average::new(stable, READS);
    for value in [1., 2., -1.] {
        avg.push(&[value, 1.], &[vec![value, 0.], vec![2.]])?;
    }
    assert_eq!(avg.mass(), 1.);
    let mut serialized = Vec::new();
    avg.write(&mut serialized)?;
    let restored = Average::read(&mut serialized.as_slice())?;
    assert_eq!(restored, avg);
    restored.validate_for(stable, READS, 3, 2, &[2, 1])?;
    for (rule, total, seen, params, menus) in [
        (Weighting::Uniform, READS, 3, 2, [2, 1]),
        (stable, READS + 1, 3, 2, [2, 1]),
        (stable, READS, 2, 2, [2, 1]),
        (stable, READS, 3, 3, [2, 1]),
        (stable, READS, 3, 2, [1, 2]),
    ] {
        assert!(
            restored
                .validate_for(rule, total, seen, params, &menus)
                .is_err()
        );
    }
    // The four-byte tag precedes the fixed-width words. Two menu widths precede model data.
    for (offset, word) in [
        (28, (READS + 1) as u64),
        (36, f64::NAN.to_bits()),
        (36, (-1_f64).to_bits()),
        (36, 0),
        (84, f64::INFINITY.to_bits()),
        (84, f64::NAN.to_bits()),
    ] {
        let mut damaged = serialized.clone();
        damaged
            .get_mut(offset..offset + 8)
            .ok_or("missing field")?
            .copy_from_slice(&word.to_le_bytes());
        assert!(Average::read(&mut damaged.as_slice()).is_err());
    }
    serialized.pop();
    assert!(Average::read(&mut serialized.as_slice()).is_err());
    Ok(())
}

fn layer(input: &[f64], model: &[f64], width: usize) -> Vec<f64> {
    let (matrix, bias) = model.split_at(input.len() * width);
    let mut output = bias.to_vec();
    assert_eq!(bias.len(), width);
    for (x, row) in input.iter().zip(matrix.chunks_exact(width)) {
        for (y, weight) in output.iter_mut().zip(row) {
            *y += x * weight;
        }
    }
    output
}

// Use the exported row-major layout, without the packed schedule, blocked matrix product or eight-way reduction.
fn predict(source: &Source, parameters: &[f64]) -> Vec<f64> {
    let model = &source.model;
    let rounded: Vec<_> = parameters.iter().map(|&x| f64::from(x as f32)).collect();
    let (first, second) = rounded.split_at((model.inputs + 1) * model.hidden);
    let mut values = Vec::new();
    let menus = source.data.legal.iter().filter(|m| !m.is_empty());
    for (row, legal) in source.inputs.chunks_exact(model.inputs).zip(menus) {
        let features: Vec<_> = row.iter().copied().map(f64::from).collect();
        let mut hidden = layer(&features, first, model.hidden);
        for x in &mut hidden {
            *x = x.max(0.);
        }
        let scores = layer(&hidden, second, model.outputs);
        for slot in legal {
            values.extend(scores.get(*slot));
        }
    }
    assert_eq!(values.len(), source.data.spec.batch);
    values
}

fn check_mean(data: &[f64], history: &[Vec<f64>], coefficients: &[f64]) {
    assert_eq!(history.len(), coefficients.len());
    let mut expected = vec![0.; data.len()];
    for (frame, weight) in history.iter().zip(coefficients) {
        assert_eq!(frame.len(), expected.len());
        for (value, param) in expected.iter_mut().zip(frame) {
            *value += weight * param;
        }
    }
    for (&value, reference) in data.iter().zip(expected) {
        assert!((value - reference).abs() < 1e-12 * (1. + reference.abs()));
    }
}

type Predictions = Vec<(&'static str, Vec<f64>)>;

fn reference(input: &Source, window: &Window, history: &[Vec<f64>]) -> Result<Predictions> {
    assert_eq!(history.len(), READS);
    let mut predictions = Vec::new();
    for ((mean, trace), (name, _, _)) in window.means.iter().zip(METHODS) {
        let model = mean.weights().ok_or("empty model")?;
        let mut retained = 1.;
        let mut coefficients = Vec::new();
        for &[incoming, mass] in trace.iter().rev() {
            let fraction = if mass > 0. { incoming / mass } else { 0. };
            coefficients.push(retained * fraction);
            retained *= 1. - fraction;
        }
        coefficients.reverse();
        check_mean(model, history, &coefficients);
        predictions.push((name, predict(input, model)));
    }
    let tables = window.tables.ok_or("missing fixed weights")?;
    for ((model, weights), name) in window
        .frozen
        .iter()
        .zip(tables)
        .zip(["fixed_stable", "fixed_confidence"])
    {
        check_mean(model, history, &weights);
        predictions.push((name, predict(input, model)));
    }
    let direct = window
        .sum
        .iter()
        .map(|x| x / READS as f64)
        .collect::<Vec<_>>();
    check_mean(&direct, history, &[1. / READS as f64; READS]);
    predictions.push(("direct", predict(input, &direct)));
    Ok(predictions)
}

fn verify(output: &Value, predictions: Predictions) -> Result<()> {
    assert_eq!(predictions.len(), 17);
    let mut max_absolute: f64 = 0.;
    let mut max_scaled: f64 = 0.;
    for (name, expected) in predictions {
        let collection = if name == "direct" {
            output
        } else {
            output.get("averages").ok_or("missing averages")?
        };
        let bits = collection
            .get(name)
            .and_then(|row| row.get("q"))
            .ok_or("missing scores")?;
        let scores = serde_json::from_value::<Vec<u32>>(bits.clone())?;
        assert_eq!(scores.len(), expected.len());
        for (actual, target) in scores.into_iter().zip(expected) {
            let value = f64::from(f32::from_bits(actual));
            let absolute = (value - target).abs();
            let scaled = absolute / (1. + target.abs());
            max_absolute = max_absolute.max(absolute);
            max_scaled = max_scaled.max(scaled);
            assert!(scaled < 2e-5, "{name} got {value}, expected {target}");
        }
    }
    println!("absolute {max_absolute:e} scaled {max_scaled:e}");
    Ok(())
}

type Resets = [[usize; 2]; 2];

fn compare(restored: &Window, uninterrupted: &Window) {
    assert_eq!(restored.points, uninterrupted.points);
    assert_eq!(restored.extra, uninterrupted.extra);
    assert_eq!(restored.means, uninterrupted.means);
    assert_eq!(restored.frozen, uninterrupted.frozen);
    assert_eq!(restored.sum, uninterrupted.sum);
    assert_eq!(restored.tail, uninterrupted.tail);
}

fn exercise(input: &Source, other: &Source, loss: DecisionLoss, resets: &mut Resets) -> Result<()> {
    let plan = input.schedule.decisions()?;
    let partner = other.schedule.decisions()?;
    let table = [
        [1. / 9.; READS],
        std::array::from_fn(|i| (i + 1) as f64 / 45.),
    ];
    let mut fit = Fit::new(input, &plan, loss, [Some(table); 2])?;
    let mut plain = plan.start(&input.model, loss)?;
    let mut peer = partner.start(&other.model, loss)?;
    let mut shadow = BUDGETS.map(|end| Window::new(end, Some(table)));
    let mut history = [Vec::new(), Vec::new()];
    for step in 1..=END {
        let update = plain.advance()?.ok_or("short replay")?;
        peer.advance()?.ok_or("short partner")?;
        if step.is_multiple_of(28) {
            plain.sync();
            peer.sync();
        }
        for window in &mut shadow {
            if step <= window.end && step > window.end - TAIL {
                window.tail += f64::from(update.huber);
            }
        }
        let result = fit.step(step)?;
        if let Some(point) = &result {
            let probe = other.probe(&mut peer)?;
            for (((window, retained), reference), counters) in fit
                .windows
                .iter_mut()
                .zip(&mut history)
                .zip(&mut shadow)
                .zip(resets.iter_mut())
            {
                if window.needed(step) {
                    window.update(step, point, &probe)?;
                    reference.update(step, point, &probe)?;
                    if window.scheduled(step) {
                        retained.push(point.model.data.clone());
                        for (count, label) in counters.iter_mut().zip(["stable", "exchange_stable"])
                        {
                            let (average, _) = window
                                .means
                                .iter()
                                .zip(METHODS)
                                .find(|(_, (name, _, _))| *name == label)
                                .ok_or("stable schedule")?
                                .0;
                            *count += usize::from(
                                retained.len() > 1 && step < window.end && average.mass() == 1.,
                            );
                        }
                    }
                }
            }
        }
        if result.is_some() || step.is_multiple_of(28) {
            fit.resume()?;
            let models = fit.run.models()?;
            assert_eq!(models, plain.models()?);
            if step.is_multiple_of(28) {
                assert_eq!(models.0, models.1);
            }
            for (restored, reference) in fit.windows.iter().zip(&shadow) {
                compare(restored, reference);
            }
        }
    }
    let predictions = fit
        .windows
        .iter()
        .zip(history)
        .map(|(window, frames)| reference(input, window, &frames))
        .collect::<Result<Vec<_>>>()?;
    let results = fit.finish()?;
    assert_eq!(results.len(), 2);
    for (row, expected) in results.iter().zip(predictions) {
        verify(row, expected)?;
    }
    Ok(())
}

#[test]
fn recovery_and_scalar_predictions_across_tasks() -> Result<()> {
    for loss in [
        DecisionLoss::Huber,
        DecisionLoss::Centered,
        DecisionLoss::Ranking,
    ] {
        let mut resets = [[0; 2]; 2];
        for task in [Task::Cliff, Task::Lake, Task::Inventory] {
            let input = Source::new(task, END, 9_900_001, 9_901_001)?;
            let other = Source::new(task, END, 9_900_002, 9_901_002)?;
            exercise(&input, &other, loss, &mut resets)?;
        }
        assert!(
            resets.iter().flatten().all(|&count| count > 0),
            "missing intermediate resets in {loss:?} {resets:?}"
        );
    }
    Ok(())
}
