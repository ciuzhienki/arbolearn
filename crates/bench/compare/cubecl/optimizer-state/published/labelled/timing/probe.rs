//! One process, one trained learner, one recording, no resets between intervals.
use super::{DType, Device, Mlp, Objective, Reader, Session, Supervised};
use serde_json::{Value, json};
use std::{
    env, fs,
    process::{self, Command},
    time::Instant,
};

mod fixture;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Student = Supervised<Mlp>;

fn rss() -> Result<usize> {
    let data = fs::read_to_string("/proc/self/status")?;
    let peak = data
        .lines()
        .find_map(|s| s.strip_prefix("VmHWM:"))
        .ok_or("no peak RSS")?;
    let mut fields = peak.split_whitespace();
    let size = fields.next().ok_or("invalid VmHWM")?.parse()?;
    assert_eq!(fields.next(), Some("kB"));
    Ok(size)
}

fn device_memory() -> Option<usize> {
    let output = Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_gpu_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let data = String::from_utf8(output.stdout).ok()?;
    data.lines().find_map(|s| {
        let (pid, size) = s.split_once(',')?;
        if pid.trim().parse::<u32>().ok()? != process::id() {
            return None;
        }
        size.trim().parse().ok()
    })
}

// Parameter IDs need not survive a new process. All four parameter shapes
// in these fixtures are distinct. Within a shape the two slots share an ID.
fn moments(student: &Student) -> Result<Vec<f32>> {
    let mut rows = Vec::new();
    let reader = Reader::from_bytes(student.optimizer.into_bytes()?)?;
    for tensor in reader.into_tensors()? {
        let (name, dtype, shape, _, data) = tensor.into_parts()?;
        assert!(matches!(dtype, DType::F32 | DType::Flex32));
        if env::var_os("MCTS_WINDOW_LAYOUT").is_some() {
            let slot = name.rsplit('.').next().ok_or("unnamed moment")?;
            eprintln!("record {shape:?} {slot}");
        }
        rows.push((shape, name, data));
    }
    assert_eq!(rows.len(), 8);
    rows.sort_by(|a, b| (&a.0, &a.1).cmp(&(&b.0, &b.1)));
    let mut result = Vec::new();
    let mut prev = None;
    for [a, b] in rows.as_chunks::<2>().0 {
        assert_eq!(a.0, b.0);
        assert_ne!(prev, Some(&a.0));
        prev = Some(&a.0);
        for (_, _, data) in [a, b] {
            let (words, rest) = data.as_chunks::<4>();
            assert!(rest.is_empty());
            result.extend(words.iter().copied().map(f32::from_le_bytes));
        }
    }
    Ok(result)
}

fn best(x: &[f32]) -> Result<usize> {
    x.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1).then(b.0.cmp(&a.0)))
        .map(|v| v.0)
        .ok_or_else(|| "no scores".into())
}

fn snapshot(
    student: &Student,
    spec: &fixture::Spec,
    step: usize,
    clock: Option<usize>,
) -> Result<Value> {
    let (x, y): (Vec<_>, Vec<_>) = fixture::rows(spec, spec.seed ^ 0x5445_5354, 512)
        .into_iter()
        .unzip();
    let scores = student.predictor().predict(&x)?;
    assert_eq!(scores.len(), y.len());
    let mut total = 0.;
    for (row, target) in scores.iter().zip(&y) {
        assert_eq!(row.len(), target.len());
        assert!(row.iter().all(|v| v.is_finite()));
        if spec.objective == "mse" {
            total += row
                .iter()
                .zip(target)
                .map(|(x, y)| (f64::from(*x) - f64::from(*y)).abs())
                .sum::<f64>()
                / row.len() as f64;
        } else if best(row)? == best(target)? {
            total += 1.;
        }
    }
    Ok(json!({
        "step":step,"clock":clock,"weights":student.model().export()?.data,
        "moments":moments(student)?,"scores":scores.into_iter().flatten().collect::<Vec<_>>(),"quality":total / y.len() as f64,
    }))
}

#[test]
#[ignore = "measure with the paired controller on an isolated A16"]
fn publication() -> Result<()> {
    let case = env::var("MCTS_CASE")?;
    let mode = env::var("MCTS_MODE")?;
    let seed = env::var("MCTS_SEED")?.parse()?;
    let (objective, shape) = match case.as_str() {
        "ce-odd" => ("ce", [17, 12, 31, 3]),
        "mse-wide" => ("mse", [128, 32, 128, 8]),
        "soft-tiny" => ("soft", [1, 12, 7, 3]),
        _ => return Err("unknown case".into()),
    };
    let spec = fixture::Spec {
        objective: objective.into(),
        seed,
        shape,
        rate: 0.004,
        group: true,
    };
    let once = match mode.as_str() {
        "once" => true,
        "each" | "window" | "ordinary" | "bound" => false,
        _ => return Err("unknown treatment".into()),
    };
    let [batch, d, h, c] = shape;
    let device = Device::cuda(0);
    let model = Mlp::new(d, h, c, &device, seed)?;
    let mut student = Student::with_heads(model, &device, &spec.heads()?, spec.rate)?;
    let train = fixture::rows(&spec, seed ^ 0x0054_5241_494e, 16 * batch);
    if let Some(path) = env::var_os("MCTS_EXPORT") {
        // Export in a separate process. No serialization enters setup or
        // the timed windows of either framework.
        let (x, y): (Vec<_>, Vec<_>) = fixture::rows(&spec, seed ^ 0x5445_5354, 512)
            .into_iter()
            .unzip();
        let dump = json!({
            "spec":spec, "weights":student.model().export()?.data,
            "train":train, "eval_x":x, "eval_y":y,
        });
        return Ok(serde_json::to_writer(fs::File::create_new(path)?, &dump)?);
    }
    let batches = train
        .chunks_exact(batch)
        .cycle()
        .take(33)
        .map(|chunk| student.prepare(&chunk.iter().collect::<Vec<_>>()))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let (prefix, data) = batches.split_first().ok_or("missing prefix")?;
    let mut losses = vec![student.update_prepared(prefix)?];
    device.sync()?;
    if mode == "ordinary" {
        // The numerical control bypasses the graph and the optimizer bridge.
        // Its per-step completion boundary is deliberately untimed.
        let mut checks = Vec::new();
        for i in 1..=34 {
            for batch in data {
                losses.push(student.update_prepared(batch)?);
            }
            if matches!(i, 1 | 4 | 34) {
                checks.push(snapshot(&student, &spec, losses.len(), None)?);
            }
        }
        losses.push(student.update_prepared(prefix)?);
        checks.push(snapshot(&student, &spec, losses.len(), None)?);
        let file = fs::File::create_new(env::var_os("MCTS_REPORT").ok_or("missing report path")?)?;
        return Ok(serde_json::to_writer(
            file,
            &json!({
                "case":case, "seed":seed, "mode":mode, "shape":shape, "rate":spec.rate,
                "checks":checks,"losses":losses,
            }),
        )?);
    }
    let width = if mode == "bound" { data.len() } else { 8 };
    let start = Instant::now();
    let mut session = Session::new(&mut student, data, width)?;
    device.sync()?;
    let setup_ns = start.elapsed().as_nanos();
    let adoption_ns = session.adoption.as_nanos();
    let mut times = Vec::with_capacity(34);
    let mut publication = Vec::with_capacity(34);
    let mut checks = Vec::new();
    let profiling = env::var_os("MCTS_WINDOW_PROFILE").is_some();
    for i in 1..=34 {
        let before = session.publication;
        device.sync()?;
        let range = if profiling && i == 7 {
            let context = cudarc::driver::CudaContext::new(0)?;
            context.bind_to_thread()?;
            cudarc::driver::profiler_start()?;
            Some(context)
        } else {
            None
        };
        let start = Instant::now();
        let observed = if mode == "window" {
            session.window(&[0, 1, 2, 3], &[spec.rate; 32])?
        } else if mode == "bound" {
            session.advance(0, &[spec.rate; 32])?
        } else if once {
            session.transaction(&[0, 1, 2, 3], &[spec.rate; 32])?
        } else {
            let mut block = Vec::with_capacity(32);
            for group in 0..4 {
                block.extend(session.advance(group, &[spec.rate; 8])?);
            }
            block
        };
        device.sync()?;
        times.push(start.elapsed().as_nanos());
        if let Some(context) = range {
            context.bind_to_thread()?;
            cudarc::driver::profiler_stop()?;
        }
        publication.push((session.publication - before).as_nanos());
        losses.extend(observed);
        assert_eq!(session.clock(), i * 32 + 1);
        assert_eq!(session.clock(), losses.len());
        if matches!(i, 1 | 4 | 34) {
            checks.push(snapshot(
                session.learner(),
                &spec,
                losses.len(),
                Some(session.clock()),
            )?);
        }
    }
    let gpu_mib = device_memory();
    drop(session);
    losses.push(student.update_prepared(prefix)?);
    checks.push(snapshot(&student, &spec, losses.len(), None)?);
    let result = json!({
        "case":case, "seed":seed, "mode":mode, "shape":shape, "rate":spec.rate,
        "setup_ns":setup_ns,"adoption_ns":adoption_ns,"times_ns":times,
        "publication_ns":publication,"checks":checks,"losses":losses,
        "gpu_mib":gpu_mib,"peak_kib":rss()?,
    });
    let file = fs::File::create_new(env::var_os("MCTS_REPORT").ok_or("missing report path")?)?;
    serde_json::to_writer(file, &result)?;
    Ok(())
}
