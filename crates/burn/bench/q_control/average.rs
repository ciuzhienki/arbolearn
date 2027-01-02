//! Can one exported network retain the greedy policy of a checkpoint ensemble?
//! Only the logged observations, masks, and trained models enter the refit.
use super::*;
use arbolearn::learning::linear::Linear;
use arbolearn_burn::{MlpWeights, dqn::plan::DecisionLoss};
use problem::Task;

const H: usize = 127;
const END: usize = 1536;
const SAVED: usize = 9;
const STRIDES: [usize; 2] = [128, 140];

struct Snapshot {
    step: usize,
    model: MlpWeights,
    q: Vec<f32>,
}

fn average(points: &[&Snapshot]) -> (MlpWeights, Vec<f64>) {
    assert_eq!(points.len(), SAVED);
    let mut mean = points[0].model.clone();
    let mut teacher = vec![0.; points[0].q.len()];
    mean.data.fill(0.);
    for p in points {
        assert_eq!(p.model.data.len(), mean.data.len());
        assert_eq!(p.q.len(), teacher.len());
        for (s, w) in mean.data.iter_mut().zip(&p.model.data) {
            *s += w;
        }
        for (s, &q) in teacher.iter_mut().zip(&p.q) {
            *s += f64::from(q);
        }
    }
    for w in &mut mean.data {
        *w = f64::from((*w / SAVED as f64) as f32);
    }
    for q in &mut teacher {
        *q /= SAVED as f64;
    }
    (mean, teacher)
}

// Widen the rounded encoder for the offline ridge solve. Both the residual
// and the reported student prediction use the normal f32 inference path.
fn encode(model: &MlpWeights, x: &[f32]) -> [f64; H + 1] {
    assert_eq!((model.inputs, model.hidden), (x.len(), H));
    let mut features = [0.; H + 1];
    for (a, &v) in x.iter().enumerate() {
        for (j, y) in features[..H].iter_mut().enumerate() {
            *y += f64::from(v) * model.data[a * H + j];
        }
    }
    for (j, y) in features[..H].iter_mut().enumerate() {
        *y = (*y + model.data[model.inputs * H + j]).max(0.);
    }
    features[H] = 1.;
    features
}

fn correct(
    model: &MlpWeights,
    features: &[f32],
    menus: &[&[usize]],
    teacher: &[f64],
    prediction: &[f32],
    omit: Option<usize>,
) -> Result<MlpWeights> {
    let mut student = model.clone();
    let head = (model.inputs + 1) * H;
    let hidden: Vec<_> = features
        .chunks_exact(model.inputs)
        .map(|x| encode(model, x))
        .collect();
    let width = model.outputs;
    assert_eq!(hidden.len(), menus.len());
    assert_eq!(teacher.len(), menus.len() * width);
    assert_eq!(prediction.len(), teacher.len());
    for a in 0..width {
        let rows = menus
            .iter()
            .enumerate()
            .filter(|(i, legal)| Some(i % 3) != omit && legal.contains(&a))
            .map(|(i, _)| {
                let slot = i * width + a;
                (hidden[i], [teacher[slot] - f64::from(prediction[slot])])
            });
        let fit = Linear::<{ H + 1 }, 1>::fit(rows, 1e-6)?;
        for (j, [delta]) in fit.weights().iter().enumerate() {
            let w = &mut student.data[head + j * width + a];
            *w = f64::from((*w + delta) as f32);
        }
    }
    Ok(student)
}

fn case(task: Task, batch: usize, seed: u64, model_seed: u64) -> Result<Value> {
    let data = Problem::new(Spec {
        task,
        batch,
        seed,
        engine: Engine::Schedule,
        steps: END,
        sync: 28,
        hidden: H,
        ..Spec::default()
    })?;
    let Prepared::Schedule(plan, initial) = Student::with_seed(&data, model_seed)?.prepared else {
        return Err("missing CPU replay".into());
    };
    let plan = plan.decisions()?;
    let rows = data.observations()?;
    let features: Vec<_> = rows
        .iter()
        .flat_map(|row| row.state.iter().copied())
        .collect();
    let menus: Vec<_> = rows.iter().map(|row| row.actions.as_slice()).collect();
    let legal = |dense: &[f32]| {
        assert_eq!(dense.len(), rows.len() * data.output_width());
        let mut result = Vec::with_capacity(batch);
        for (actions, values) in menus.iter().zip(dense.chunks_exact(data.output_width())) {
            result.extend(actions.iter().map(|&a| f64::from(values[a])));
        }
        assert_eq!(result.len(), batch);
        result
    };
    let mut trials = Vec::new();
    for (name, loss) in [
        ("huber", DecisionLoss::Huber),
        ("ranking", DecisionLoss::Ranking),
    ] {
        let mut run = plan.start(&initial, loss)?;
        let mut snapshots = Vec::new();
        while run.advance()?.is_some() {
            let step = run.completed();
            if step.is_multiple_of(28) {
                run.sync();
            }
            if STRIDES.iter().any(|&d| retained(END - step, d)) {
                snapshots.push(Snapshot {
                    step,
                    model: run.models()?.0,
                    q: run.predict(&features)?,
                });
            }
        }
        assert_eq!(run.completed(), END);
        let predict = |model: &MlpWeights| -> Result<Vec<f32>> {
            Ok(plan.start(model, loss)?.predict(&features)?)
        };
        let scores: Vec<_> = snapshots.iter().map(|p| (p.step, legal(&p.q))).collect();
        let mut students = Vec::new();
        for stride in STRIDES {
            let selected = snapshots
                .iter()
                .filter(|p| retained(END - p.step, stride))
                .collect::<Vec<_>>();
            let (mean, teacher) = average(&selected);
            let q = predict(&mean)?;
            let refit = |omit| -> Result<Vec<f64>> {
                let student = correct(&mean, &features, &menus, &teacher, &q, omit)?;
                Ok(legal(&predict(&student)?))
            };
            students.push((
                stride,
                legal(&q),
                refit(None)?,
                refit(Some((seed % 3) as usize))?,
            ));
        }
        trials.push((name, scores, students));
    }
    Ok(json!({"spec":data.spec, "model_seed":model_seed, "legal":data.legal, "trials":trials}))
}

fn retained(age: usize, stride: usize) -> bool {
    age.is_multiple_of(stride) && age / stride < SAVED
}

#[test]
fn refit_ignores_unobserved_states_and_illegal_actions() -> Result<()> {
    let mut weights = MlpWeights {
        inputs: 2,
        hidden: H,
        outputs: 2,
        data: vec![0.; 3 * H + (H + 1) * 2],
    };
    weights.data[0] = 1.;
    weights.data[H + 1] = 1.;
    let features = [1., 0., 0., 1., -1., -2.];
    let menus: &[&[usize]] = &[&[1, 0], &[0], &[0, 1]];
    let target = [2., 3., -4., f64::NAN, f64::NAN, f64::NAN];
    let result = correct(&weights, &features, menus, &target, &[0.; 6], Some(2))?;
    let offset = 3 * H;
    assert_eq!(result.data[..offset], weights.data[..offset]);
    for (i, x) in features.chunks_exact(2).take(2).enumerate() {
        for &a in menus[i] {
            let q = encode(&result, x)
                .iter()
                .enumerate()
                .map(|(j, v)| v * result.data[offset + j * 2 + a])
                .sum::<f64>();
            assert!((q - target[i * 2 + a]).abs() < 1e-5);
        }
    }
    assert!(correct(&weights, &features, menus, &target, &[0.; 6], None).is_err());
    Ok(())
}

#[test]
fn schedules_overlap_only_at_the_endpoint() {
    let steps = STRIDES.map(|d| {
        (1..=END)
            .filter(|t| retained(END - t, d))
            .collect::<Vec<_>>()
    });
    assert!(steps.iter().all(|s| s.len() == SAVED));
    assert!(steps[1].iter().all(|s| s % 28 == END % 28));
    assert_eq!(
        steps[0]
            .iter()
            .filter(|s| steps[1].contains(s))
            .copied()
            .collect::<Vec<_>>(),
        [END]
    );
}

#[test]
#[ignore = "export a single network from each of two nine-checkpoint panels"]
fn collect() -> Result<()> {
    let read = |key, value: u64| -> Result<u64> {
        Ok(std::env::var(key)
            .unwrap_or_else(|_| value.to_string())
            .parse()?)
    };
    let replay = read("ARBOLEARN_REPLAY", 3_577_001)?;
    let initial = read("ARBOLEARN_INITIAL", 3_687_001)?;
    println!();
    for (task, batch) in [(Task::Cliff, 148), (Task::Lake, 44), (Task::Inventory, 55)] {
        println!("single,{}", case(task, batch, replay, initial)?);
    }
    Ok(())
}
