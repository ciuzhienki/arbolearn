//! Time one complete search or model fit. Use one process per input so that each memory peak belongs to one workload.
use arbolearn::{
    rl::{Discrete, Step, Transition, mdp::Empirical},
    root::Branch,
    sampled::{Finalists, HalvingBudget, HalvingRoot},
};
use std::{hint::black_box, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

const USAGE: &str = "sample_totals --halving fixed|variable|extreme ACTIONS (at least 8) or --empirical fixed|counts|variable|cancellation STATES (positive)";

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or(USAGE)?;
    let name = args.next().ok_or(USAGE)?;
    let size = args.next().ok_or(USAGE)?.parse::<u32>()?;
    if args.next().is_some() {
        return Err(USAGE.into());
    }
    match (mode.as_str(), name.as_str()) {
        ("--halving", "fixed" | "variable" | "extreme") if size >= 8 => halving(&name, size)?,
        ("--empirical", "fixed" | "counts" | "variable" | "cancellation") if size > 0 => {
            empirical(&name, size as usize)?
        }
        _ => return Err(USAGE.into()),
    }
    #[cfg(target_os = "linux")]
    if let Ok(status) = std::fs::read_to_string("/proc/self/status")
        && let Some(peak) = status.lines().find(|line| line.starts_with("VmHWM:"))
    {
        eprintln!("{peak}");
    }
    Ok(())
}

fn summary(v: &mut [u128]) -> Result<(u128, u128)> {
    v.sort_unstable();
    Ok((*v.get(10).ok_or("median")?, *v.get(19).ok_or("P95")?))
}

// Share short, immutable tapes across slots. The first five observations in the extreme case force a third scale before both large terms cancel.
fn tapes(case: &str, budget: HalvingBudget) -> Vec<Vec<f64>> {
    let limit = budget.episodes.div_ceil(budget.finalists);
    (0..17u32)
        .map(|i| {
            let base = f64::from(i) - 8.;
            let large = 2_f64.powi(54);
            let tiny = f64::from(2 * i + 1) * 2_f64.powi(-54);
            let cycle = match case {
                "fixed" => [base; 5],
                "variable" => [base, 0.1, -base, 0.2, base],
                _ => [large, 1., tiny, -large, -1.],
            };
            cycle.into_iter().cycle().take(limit as usize).collect()
        })
        .collect()
}

fn run(width: u32, budget: HalvingBudget, inputs: &[Vec<f64>]) -> Result<Finalists<u32>> {
    let mut root = HalvingRoot::new((0..width).collect(), 421, budget)?;
    while let Some(r) = root.next_request() {
        let first = r.first as usize;
        let values = inputs.get(r.slot % inputs.len()).ok_or("slot")?;
        root.submit(r, values.get(first..first + r.episodes).ok_or("tape")?)?;
    }
    assert_eq!(root.completed(), budget.episodes);
    root.finish().ok_or("incomplete root".into())
}

// Check every mean independently against the existing exact batch primitive.
// Include all slots, visits, probabilities and last-round estimates in the digest.
fn check(width: u32, b: HalvingBudget, inputs: &[Vec<f64>]) -> Result<u64> {
    let result = run(width, b, inputs)?;
    let policy = &result.root().policy;
    assert_eq!(policy.len(), width as usize);
    assert_eq!(result.slots().len(), b.finalists as usize);
    assert_eq!(policy.iter().map(|m| m.visits).sum::<u32>(), b.episodes);
    for (i, m) in policy.iter().enumerate() {
        assert_eq!(m.action as usize, i);
        let returns = inputs
            .get(i % inputs.len())
            .and_then(|v| v.get(..m.visits as usize))
            .ok_or("draws")?;
        let mean = Branch::from_returns((), returns)?.value;
        assert_eq!(m.mean.to_bits(), mean.to_bits(), "slot {i}");
    }
    let paired = result.paired_estimates()?;
    let mut digest = 0u64;
    for m in policy.iter().chain(&paired.policy) {
        for word in [
            u64::from(m.action),
            u64::from(m.visits),
            m.mean.to_bits(),
            m.probability.to_bits(),
        ] {
            digest = digest.rotate_left(19).wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ word;
        }
    }
    Ok(digest)
}

fn halving(name: &str, width: u32) -> Result<()> {
    // Three phases on powers of two with one extra unpaired return.
    let budget = HalvingBudget {
        episodes: width
            .checked_mul(15)
            .and_then(|x| x.checked_add(1))
            .ok_or("width")?,
        initial_rounds: 5,
        finalists: width.div_ceil(4),
    };
    let repeats = (1024 / width).max(1);
    println!("case,actions,episodes,finalists,repeats,fingerprint,median_ns,p95_ns");
    let inputs = tapes(name, budget);
    let fingerprint = check(width, budget, &inputs)?;
    let mut times = Vec::new();
    for trial in 0..24 {
        let start = Instant::now();
        for _ in 0..repeats {
            drop(black_box(run(width, budget, black_box(&inputs))?));
        }
        let ns = start.elapsed().as_nanos() / u128::from(repeats);
        if trial >= 3 {
            times.push(ns);
        }
    }
    assert_eq!(fingerprint, check(width, budget, &inputs)?);
    let (median, p95) = summary(&mut times)?;
    println!(
        "{name},{width},{},{},{repeats},{fingerprint:016x},{},{}",
        budget.episodes, budget.finalists, median, p95
    );
    Ok(())
}

fn empirical(name: &str, n: usize) -> Result<()> {
    println!(
        "case,states,rows,reward_mismatches,discount_mismatches,fit_us,freeze_us,total_us,p95_us"
    );
    let values = (0..24)
        .map(|i| {
            let x = f64::from(i);
            let m = 2_f64.powi(54);
            match name {
                "fixed" => (-1., 0.97),
                "counts" => (x, if i % 2 == 0 { 0.5 } else { 1. }),
                "variable" => (x / 24. - 0.5, 0.97_f64.powi(i)),
                _ => (
                    match i % 3 {
                        0 => m,
                        1 => 1.,
                        _ => -m,
                    },
                    0.97,
                ),
            }
        })
        .collect::<Vec<_>>();
    let rewards = values.iter().map(|p| p.0).collect::<Vec<f64>>();
    let discounts = values.iter().map(|p| p.1).collect::<Vec<f64>>();
    let reward = Branch::from_returns((), &rewards)?.value;
    let discount = Branch::from_returns((), &discounts)?.value;
    let mut rows = (0..n)
        .map(|s| Transition {
            observation: Discrete::new(s, [0]),
            action: 0,
            next: Step::new(Discrete::new(s, [0]), 0.),
            info: (),
        })
        .collect::<Vec<_>>();
    let (mut fit, mut freeze, mut total) = (Vec::new(), Vec::new(), Vec::new());
    let mut mismatch = None;
    for trial in 0..24 {
        let mut model = Empirical::new(n, 1)?;
        let start = Instant::now();
        for row in &mut rows {
            for &(r, d) in values
                .iter()
                .cycle()
                .skip(row.observation.state % values.len())
                .take(values.len())
            {
                row.next.reward = r;
                row.next.discount = d;
                model.observe(row)?;
            }
        }
        let read = Instant::now();
        let snapshot = model.snapshot(0)?;
        let end = Instant::now();
        assert_eq!(model.outcome_count(), n);
        let mut bad_reward = 0;
        let mut bad_discount = 0;
        for s in 0..n {
            let Some([edge]) = snapshot.outcomes(s, 0) else {
                return Err("missing conditional".into());
            };
            bad_reward += usize::from(edge.reward.to_bits() != reward.to_bits());
            bad_discount += usize::from(edge.discount.to_bits() != discount.to_bits());
        }
        let actual = (bad_reward, bad_discount);
        assert_eq!(*mismatch.get_or_insert(actual), actual);
        if trial >= 3 {
            fit.push((read - start).as_micros());
            freeze.push((end - read).as_micros());
            total.push((end - start).as_micros());
        }
    }
    let (fit, _) = summary(&mut fit)?;
    let (freeze, _) = summary(&mut freeze)?;
    let (median, p95) = summary(&mut total)?;
    let (r, d) = mismatch.ok_or("no trials")?;
    println!(
        "{name},{n},{},{r},{d},{},{},{},{}",
        (n as u64) * values.len() as u64,
        fit,
        freeze,
        median,
        p95
    );
    Ok(())
}
