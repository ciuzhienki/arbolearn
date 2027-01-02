//! Trace only in dedicated invocations. Timing uses the same binary with all tracing off.
use arbolearn::rl::{Discrete, Transition, state::RunnerState};
use arbolearn_burn::planning::{Estimate, Target};
use arbolearn_device::Outcome;
use serde_json::{Value, json};
use std::{fs::OpenOptions, io::Write, time::Instant};

#[path = "a/distill.rs"]
mod a;
#[path = "b/distill.rs"]
mod b;
#[path = "r/distill.rs"]
mod r;
type View = Discrete<usize, usize>;

struct Cost {
    last: Instant,
    ns: Vec<(&'static str, u64)>,
}
impl Cost {
    fn start() -> Self {
        let ns = Vec::with_capacity(10);
        Self {
            last: Instant::now(),
            ns,
        }
    }
    fn mark(&mut self, key: &'static str) {
        let now = Instant::now();
        self.ns
            .push((key, now.duration_since(self.last).as_nanos() as u64));
        self.last = now;
    }
    fn report(&self) {
        eprintln!("PHASE {}", serde_json::to_string(&self.ns).unwrap());
    }
}
fn trace_on() -> bool {
    std::env::var_os("TRACE").is_some()
}
fn trace(record: Value) {
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(std::env::var_os("TRACE").unwrap())
        .unwrap();
    writeln!(file, "{record}").unwrap();
}
fn values(x: &[f64]) -> Vec<u64> {
    x.iter()
        .map(|&v| {
            assert!(v.is_finite());
            v.to_bits()
        })
        .collect()
}
fn view(x: &View) -> Value {
    json!([x.state, x.actions])
}
fn state(x: &RunnerState<View>) {
    trace(
        json!({"runner":[x.observation.as_ref().map(view),x.elapsed,x.time_limit.map(|n|n.get()),
        x.reset_policy,x.resets,x.dynamics,x.actions]}),
    )
}
fn transition<T>(wave: usize, lane: usize, row: &Transition<View, usize, f64, T>, out: &Outcome) {
    let next = &row.next;
    assert_eq!(out.action, Some(row.action));
    assert_eq!(out.visits.iter().sum::<u32>(), 32);
    let q: Vec<_> = out.qvalues.iter().flat_map(|x| values(x)).collect();
    let report = json!([
        out.visits,
        values(&out.value),
        values(&out.improved),
        values(&out.policy_value),
        q
    ]);
    trace(
        json!({"step":[wave,lane,view(&row.observation),row.action,next.end as u8,
        next.reward.to_bits(),next.discount.to_bits(),view(&next.observation),report]}),
    );
}
fn fit(targets: &[&Target<'_>], losses: &[u32], params: &[f64], outputs: &[Estimate]) {
    let batch = targets
        .iter()
        .map(|r| {
            let features: Vec<_> = r.position.features.iter().map(|x| x.to_bits()).collect();
            json!([
                features,
                r.position.legal,
                values(r.policy),
                values(r.value)
            ])
        })
        .collect::<Vec<_>>();
    let predictions = outputs
        .iter()
        .map(|p| (values(&p.policy), values(&p.value)))
        .collect::<Vec<_>>();
    trace(json!({"fit":[batch,losses,values(params),predictions]}));
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    if trace_on() && std::env::args().nth(1).as_deref() == Some("--worker") {
        let mut file = OpenOptions::new()
            .create(true)
            .append(true)
            .open(std::env::var_os("SPAWNS").unwrap())?;
        file.write_all(b"W")?;
    }
    match std::env::var("ARM")?.as_str() {
        "A" => a::main(),
        "B" => b::main(),
        "R" => r::main(),
        _ => Err("arm".into()),
    }
}
