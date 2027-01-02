//! Persist the optimizer, target, and the inference histories. Recreate all projection buffers on restart.

use super::average::{Average, Rule};
use super::{
    Case, CpuRun, DecisionPlan, Index, MlpWeights, PERIOD, Problem, Result, Shape, cache, digest,
    initial, objective, schedule,
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{env, fs, io::Read, process::Command};

const READS: usize = 9;
const RULES: [Rule; 5] = [
    Rule::Uniform,
    Rule::Ema(0.25),
    Rule::Swa(5),
    Rule::Stable,
    Rule::Confidence,
];

// Bind the actual packed transitions, including legal order and all floating-point bits.
fn replay_digest(replay: &super::MlpSchedule) -> Result<String> {
    let cfg = replay.config;
    let mut bytes = Vec::new();
    let append = |bytes: &mut Vec<u8>, n: usize| bytes.extend_from_slice(&(n as u64).to_le_bytes());
    for n in [replay.inputs, replay.outputs, replay.batches.len()] {
        append(&mut bytes, n);
    }
    bytes.push(u8::from(cfg.rule == super::Rule::Double));
    bytes.extend_from_slice(&cfg.gamma.to_le_bytes());
    bytes.extend_from_slice(&cfg.learning_rate.to_le_bytes());
    bytes.extend_from_slice(&cfg.sync_every.to_le_bytes());
    for batch in &replay.batches {
        append(&mut bytes, batch.base.len());
        for x in batch.base.iter().chain(&batch.actions.current) {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        for a in &batch.actions.taken {
            bytes.extend_from_slice(&a.to_le_bytes());
        }
        bytes.push(u8::from(batch.successors.is_some()));
        if let Some(live) = &batch.successors {
            let roots = &live.roots;
            append(&mut bytes, roots.next.len());
            append(&mut bytes, roots.slots.len());
            for x in roots.next.iter().chain(&roots.discounts) {
                bytes.extend_from_slice(&x.to_le_bytes());
            }
            for &i in &roots.offsets {
                append(&mut bytes, i);
            }
            for a in &roots.slots {
                bytes.extend_from_slice(&a.to_le_bytes());
            }
        }
    }
    digest(&bytes)
}

pub(super) struct Verified<'a> {
    plan: &'a DecisionPlan<'a>,
    replay: String,
}

impl<'a> Verified<'a> {
    pub fn new(plan: &'a DecisionPlan<'a>) -> Result<Self> {
        Ok(Self {
            plan,
            replay: replay_digest(plan.replay)?,
        })
    }
}

pub(super) struct Job<'a> {
    pub data: &'a Problem,
    initial: &'a MlpWeights,
    pub k: usize,
    identity: String,
    replay: String,
    features: Vec<f32>,
}

impl<'a> Job<'a> {
    pub fn new(data: &'a Problem, initial: &'a MlpWeights, k: usize) -> Result<Self> {
        if k > 1 || data.spec.steps == 0 || !data.spec.steps.is_multiple_of(12) {
            return Err("invalid objective or snapshot schedule".into());
        }
        let replay = replay_digest(&schedule(data)?)?;
        let mut bytes = serde_json::to_vec(&(
            data.spec.task,
            data.spec.seed,
            data.spec.steps,
            k,
            &data.live,
            &data.legal,
        ))?;
        bytes.extend_from_slice(replay.as_bytes());
        bytes.extend_from_slice(&data.spec.gamma.to_le_bytes());
        for size in [initial.hidden, initial.inputs, initial.outputs] {
            bytes.extend_from_slice(&(size as u64).to_le_bytes());
        }
        for v in &initial.data {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
        for x in data.features.iter().flatten() {
            bytes.extend_from_slice(&x.to_le_bytes());
        }
        let identity = digest(&bytes)?;
        let features = data
            .live
            .iter()
            .flat_map(|&s| data.features[s].iter().copied())
            .collect();
        Ok(Self {
            data,
            initial,
            k,
            identity,
            replay,
            features,
        })
    }

    pub fn shape(&self) -> Shape {
        Shape {
            input: self.initial.inputs,
            width: self.initial.hidden,
            output: self.initial.outputs,
        }
    }

    fn actions(&self, model: &MlpWeights) -> Result<Vec<usize>> {
        let shape = self.shape();
        model.validate()?;
        let weights = shape.pack(model);
        let mut hidden = vec![0.; shape.width * self.data.live.len()];
        shape.hidden(&weights, &self.features, &mut hidden);
        let mut actions = Vec::new();
        for (&s, row) in self.data.live.iter().zip(hidden.chunks_exact(shape.width)) {
            let mut best = None;
            for &slot in &self.data.legal[s] {
                let value = shape.value(&weights, row, slot);
                if !value.is_finite() {
                    return Err("non-finite readout".into());
                }
                if best.is_none_or(|(score, _)| value > score) {
                    best = Some((value, slot));
                }
            }
            actions.push(best.ok_or("empty menu")?.1);
        }
        Ok(actions)
    }
}

pub(super) struct Actor<'a> {
    run: CpuRun<'a>,
    means: [Average; 5],
    pub(super) refreshes: usize,
}

impl<'a> Actor<'a> {
    pub fn new(job: &Job<'_>, plan: &'a DecisionPlan<'a>) -> Result<Self> {
        Ok(Self {
            run: plan.start(job.initial, objective(job.k))?,
            means: RULES.map(|r| Average::new(r, READS)),
            refreshes: 0,
        })
    }

    pub fn advance_to(
        &mut self,
        job: &Job<'_>,
        index: Option<&Index>,
        until: usize,
    ) -> Result<Vec<u8>> {
        let mut cache = index.map(|table| table.attach(&self.run));
        let horizon = job.data.spec.steps;
        let mut trace = Vec::new();
        while self.run.completed() < until {
            let loss = cache::step(&mut self.run, &mut cache)?.ok_or("incomplete replay")?;
            trace.extend_from_slice(&loss.huber.to_le_bytes());
            trace.extend_from_slice(&loss.objective.to_le_bytes());
            let done = self.run.completed();
            if done.is_multiple_of(PERIOD) {
                self.run.sync();
            }
            if done >= horizon / 3 && done.is_multiple_of(horizon / 12) {
                let weights = self
                    .run
                    .state
                    .shape
                    .export(&self.run.state.online.weights)?;
                let q = self.run.predict(&job.features)?;
                let mut probe = Vec::new();
                for (&s, row) in job.data.live.iter().zip(q.chunks_exact(weights.outputs)) {
                    let slots = &job.data.legal[s];
                    if slots.len() > 1 {
                        probe.push(slots.iter().map(|&a| f64::from(row[a])).collect());
                    }
                }
                for mean in &mut self.means {
                    mean.push(&weights.data, &probe)?;
                }
            }
        }
        self.refreshes += cache.map_or(0, |cache| cache.refreshes);
        Ok(trace)
    }

    pub fn save(&self, job: &Job<'_>) -> Result<Vec<u8>> {
        let state = &self.run.state;
        let adam = &state.online;
        if adam.second.iter().any(|&x| x < 0.) {
            return Err("negative second moment".into());
        }
        let mut bytes = Vec::from(b"CPU\x01");
        bytes.extend_from_slice(job.identity.as_bytes());
        for value in [state.position, adam.updates, adam.weights.len()] {
            bytes.extend_from_slice(&(value as u64).to_le_bytes());
        }
        for part in [&adam.weights, &adam.first, &adam.second, &state.target] {
            for &x in part {
                if !x.is_finite() {
                    return Err("non-finite checkpoint".into());
                }
                bytes.extend_from_slice(&x.to_le_bytes());
            }
        }
        for mean in &self.means {
            mean.write(&mut bytes)?;
        }
        Ok(bytes)
    }

    pub fn load(
        job: &Job<'_>,
        bound: &Verified<'a>,
        position: usize,
        saved: &[u8],
        hash: &str,
    ) -> Result<Self> {
        if bound.replay != job.replay {
            return Err("different packed replay".into());
        }
        let plan = bound.plan;
        if digest(saved)? != hash || position > job.data.spec.steps {
            return Err("bad digest or position".into());
        }
        let mut bytes = saved
            .strip_prefix(b"CPU\x01")
            .ok_or("unsupported version")?
            .strip_prefix(job.identity.as_bytes())
            .ok_or("different training problem")?;
        let mut actor = Self::new(job, plan)?;
        let state = &mut actor.run.state;
        let adam = &mut state.online;
        for expected in [position, position, adam.weights.len()] {
            let mut raw = [0; 8];
            bytes.read_exact(&mut raw)?;
            if u64::from_le_bytes(raw) != expected as u64 {
                return Err("clock or dimension mismatch".into());
            }
        }
        state.position = position;
        adam.updates = position;
        for part in [
            &mut adam.weights,
            &mut adam.first,
            &mut adam.second,
            &mut state.target,
        ] {
            for value in part {
                let mut raw = [0; 4];
                bytes.read_exact(&mut raw)?;
                *value = f32::from_le_bytes(raw);
                if !value.is_finite() {
                    return Err("invalid checkpoint value".into());
                }
            }
        }
        if adam.second.iter().any(|&x| x < 0.) {
            return Err("negative second moment".into());
        }
        let steps = job.data.spec.steps;
        let reads = if position < steps / 3 {
            0
        } else {
            1 + (position - steps / 3) / (steps / 12)
        };
        let menus = job
            .data
            .live
            .iter()
            .map(|&s| job.data.legal[s].len())
            .filter(|&n| n > 1)
            .collect::<Vec<_>>();
        for (mean, rule) in actor.means.iter_mut().zip(RULES) {
            *mean = Average::read(&mut bytes)?;
            mean.validate_for(rule, READS, reads, adam.weights.len(), &menus)?;
        }
        if !bytes.is_empty() {
            return Err("unexpected checkpoint tail".into());
        }
        Ok(actor)
    }

    pub fn export(&self) -> Result<Vec<Option<MlpWeights>>> {
        let (online, target) = self.run.models()?;
        let mut models = vec![Some(online), Some(target)];
        for mean in &self.means {
            models.push(mean.weights().map(|data| MlpWeights {
                inputs: self.run.state.shape.input,
                hidden: self.run.state.shape.width,
                outputs: self.run.state.shape.output,
                data: data.to_vec(),
            }));
        }
        Ok(models)
    }
}

fn actions(job: &Job<'_>, models: &[Option<MlpWeights>]) -> Result<Vec<Option<Vec<usize>>>> {
    models
        .iter()
        .map(|m| m.as_ref().map(|m| job.actions(m)).transpose())
        .collect()
}

#[derive(Debug, PartialEq)]
pub(super) struct Outcome {
    pub trace: Vec<u8>,
    pub state: Vec<u8>,
    pub models: Vec<Option<MlpWeights>>,
}

impl Outcome {
    pub fn record(&self, job: &Job<'_>) -> Result<Value> {
        let policies = actions(job, &self.models)?;
        if policies.iter().any(Option::is_none) {
            return Err("missing final average".into());
        }
        Ok(
            json!({"identity":job.identity,"steps":self.trace.len()/8,"loss":digest(&self.trace)?,
            "state":digest(&self.state)?,"bytes":self.state.len(),"actions":policies}),
        )
    }
}

#[derive(Serialize, Deserialize)]
struct Request {
    case: Case,
    k: usize,
    start: usize,
    end: usize,
    hash: String,
}

#[test]
#[ignore = "a child process uses a checkpoint supplied by the parent test"]
fn fresh() -> Result<()> {
    let request: Request = serde_json::from_slice(&fs::read("job.json")?)?;
    let data = request.case.data()?;
    let initial = initial(&data, request.k)?;
    let job = Job::new(&data, &initial, request.k)?;
    let replay = schedule(&data)?;
    let plan = replay.decisions()?;
    let index = Index::new(&plan).ok_or("missing repeated features")?;
    let mut actor = Actor::load(
        &job,
        &Verified::new(&plan)?,
        request.start,
        &fs::read("input.bin")?,
        &request.hash,
    )?;
    let trace = actor.advance_to(&job, Some(&index), request.end)?;
    fs::write("trace.bin", trace)?;
    fs::write("output.bin", actor.save(&job)?)?;
    fs::write(
        "actions.json",
        serde_json::to_vec(&actions(&job, &actor.export()?)?)?,
    )?;
    Ok(())
}

fn subprocess(
    request: &Request,
    input: &[u8],
    trace: &[u8],
    state: &[u8],
    decisions: &[u8],
) -> Result<()> {
    let directory = format!(
        "restart-{:?}-{}-{}-{}-{}",
        request.case.task, request.case.steps, request.case.seed, request.k, request.start
    );
    let dir = std::path::Path::new(&directory);
    fs::create_dir(dir)?;
    fs::write(dir.join("job.json"), serde_json::to_vec(request)?)?;
    fs::write(dir.join("input.bin"), input)?;
    let module = module_path!().split_once("::").ok_or("unknown module")?.1;
    let result = Command::new(env::current_exe()?)
        .current_dir(dir)
        .args([
            "--ignored",
            "--exact",
            &format!("{module}::fresh"),
            "--test-threads=1",
        ])
        .output()?;
    if !result.status.success()
        || fs::read(dir.join("trace.bin"))? != trace
        || fs::read(dir.join("output.bin"))? != state
        || fs::read(dir.join("actions.json"))? != decisions
    {
        fs::write(dir.join("stdout.log"), result.stdout)?;
        fs::write(dir.join("stderr.log"), result.stderr)?;
        return Err("checkpoint subprocess mismatch".into());
    }
    Ok(())
}

pub(super) fn verify(
    job: &Job<'_>,
    plan: &DecisionPlan<'_>,
    index: &Index,
    expected: &Outcome,
    fresh: bool,
) -> Result<Value> {
    let spec = job.data.spec;
    let case = Case {
        task: spec.task,
        steps: spec.steps,
        seed: spec.seed,
    };
    let center = 7 * spec.steps / 12;
    let bound = Verified::new(plan)?;
    let mut actor = Actor::new(job, plan)?;
    let mut cuts = Vec::new();
    let mut start = 0;
    let mut previous = Vec::new();
    let mut previous_hash = String::new();
    for end in [
        spec.steps / 3 - 1,
        center - 1,
        center,
        center + 1,
        3 * spec.steps / 4,
        spec.steps,
    ] {
        let trace = actor.advance_to(job, Some(index), end)?;
        let state = actor.save(job)?;
        let hash = digest(&state)?;
        if trace != expected.trace[start * 8..end * 8] {
            return Err("restored loss mismatch".into());
        }
        let policies = actions(job, &actor.export()?)?;
        if fresh && start > 0 {
            let request = Request {
                case,
                k: job.k,
                start,
                end,
                hash: previous_hash,
            };
            subprocess(
                &request,
                &previous,
                &trace,
                &state,
                &serde_json::to_vec(&policies)?,
            )?;
        }
        if end == spec.steps {
            if state != expected.state || actor.export()? != expected.models {
                return Err("restored model mismatch".into());
            }
        } else {
            actor = Actor::load(job, &bound, end, &state, &hash)?;
            if actor.save(job)? != state || actions(job, &actor.export()?)? != policies {
                return Err("readout changed on restart".into());
            }
        }
        let boundary = (end == center).then_some(policies);
        cuts.push(json!({"position":end,"bytes":state.len(),"hash":hash,"boundary":boundary}));
        previous = state;
        previous_hash = hash;
        start = end;
    }
    Ok(json!({"processes":if fresh {5}else{0},"cuts":cuts}))
}
