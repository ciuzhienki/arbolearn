//! Replay the two schedulers with a record of their actual purchases.

use super::{Bill, Result, Rng, Rule, State, TEST, evaluate, labelled, train};

#[derive(Debug, Default, PartialEq)]
pub(super) struct Trace {
    pub(super) upper: usize,
    pub(super) purchases: Vec<(State, f64)>,
}

pub(super) fn run() -> Result<()> {
    println!("seed,rule,scale,upper,review_loss,test_loss,accuracy,work,regressions,purchases");
    let mut initial = Vec::new();
    for seed in (0..8).chain(40_000..40_032).chain(41_000..41_032) {
        let mut rules = vec![("Zero", Rule::Zero), ("Adaptive", Rule::Adaptive)];
        if seed >= 41_000 {
            // Each development run visits both halves before comparing gains.
            let scale = initial.iter().sum::<f64>() / initial.len() as f64;
            if !scale.is_finite() || scale <= 0. {
                return Err("missing development scale".into());
            }
            rules.push(("Calibrated", Rule::Calibrated(scale)));
        }
        let mut frozen = Vec::new();
        for (name, rule) in rules {
            let mut bill = Bill {
                trace: Some(Trace::default()),
                ..Bill::default()
            };
            let (model, review) = train(seed, rule, &mut bill)?;
            let trace = bill.trace.take().ok_or("missing purchases")?;
            if seed < 8 && rule == Rule::Adaptive {
                initial.extend(trace.purchases.iter().take(2).map(|(_, g)| g.abs()));
            }
            let scale = if let Rule::Calibrated(s) = rule {
                s
            } else {
                0.
            };
            frozen.push((name, scale, model, review, bill, trace));
        }
        // Generate one shared test only after every model for this seed freezes.
        let test = labelled(Rng::new((1 << 40) + seed), TEST)?;
        for (name, scale, model, review, bill, trace) in frozen {
            let (loss, accuracy) = evaluate(&model, &test)?;
            let purchases = trace
                .purchases
                .iter()
                .map(|(state, gain)| {
                    // Use the public observation bits to identify repeats across rules.
                    let [x, y, z] = state.map(f32::to_bits);
                    format!("{x:08x}{y:08x}{z:08x}:{gain}")
                })
                .collect::<Vec<_>>()
                .join("|");
            println!(
                "{seed},{name},{scale},{},{review},{loss},{accuracy},{},{},{purchases}",
                trace.upper,
                bill.cost(),
                bill.regressions
            );
        }
    }
    Ok(())
}
