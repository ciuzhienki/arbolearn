//! Separate adaptive path selection from repeated error in a value model.
//! A third data set fits the dynamics shared by both directions of a pair.
use super::*;

const BUDGETS: [u32; 3] = [8, 32, 128];

#[derive(Default, Debug, Clone, Copy)]
struct Measurement {
    scores: [f64; 3],
    rails: [usize; 3],
    excess: f64,
    margin: f64,
    disagreement: f64,
}

#[derive(Clone, Copy, Debug)]
enum Readout {
    Own,
    Other,
    Mean,
}
const RULES: [Readout; 3] = [Readout::Own, Readout::Other, Readout::Mean];
impl Readout {
    fn select<T>(self, [own, other, mean]: [T; 3]) -> T {
        match self {
            Self::Own => own,
            Self::Other => other,
            Self::Mean => mean,
        }
    }
}

fn evaluate_rule(
    replay: Replay<'_>,
    budget: u32,
    rule: Readout,
    start: u64,
    trials: usize,
) -> Result<Metrics> {
    let mut policy = |obs: &View, _: &mut Rng| -> Result<_> {
        let actions = replay.trace(obs.state, budget, &mut Stats::default())?;
        Ok(Decision::new(rule.select(actions)))
    };
    score_policy(&mut policy, start, trials)
}

fn measure_pair(
    fits: &[Forecast; 2],
    average_actions: bool,
    states: &[State],
    start: u64,
    trials: usize,
) -> Result<[Measurement; 3]> {
    let mut out = [Measurement::default(); 3];
    let [a, b] = fits;
    for (result, budget) in out.iter_mut().zip(BUDGETS) {
        let mut fixed = Stats::default();
        for (fit, alternative) in [(a, b), (b, a)] {
            let replay = Replay {
                fit,
                alternative,
                average_actions,
            };
            // Compare both directions at identical states. The action
            // average isolates the effect of selecting deeper paths.
            for &state in states {
                replay.trace(state, budget, &mut fixed)?;
            }
            for (rule, (score, rail)) in RULES
                .into_iter()
                .zip(result.scores.iter_mut().zip(&mut result.rails))
            {
                let metrics = evaluate_rule(replay, budget, rule, start, trials)?;
                *score += 0.5 * metrics.score;
                *rail += metrics.rail;
            }
        }
        let n = fixed.roots as f64;
        result.excess = fixed.excess / n;
        result.margin = fixed.margin_change / n;
        result.disagreement = fixed.reversed as f64 / n;
    }
    Ok(out)
}

fn estimates<T>(panel: &[T], f: impl Fn(&T) -> f64) -> String {
    let (mean, sd) = mean_sd(&panel.iter().map(f).collect::<Vec<_>>());
    format!("{mean:.5} se={:.5}", sd / (panel.len() as f64).sqrt())
}

fn report(name: &str, panel: &[[Measurement; 3]]) {
    let mut columns = [const { Vec::new() }; 3];
    for row in panel {
        for (column, &result) in columns.iter_mut().zip(row) {
            column.push(result);
        }
    }
    for (budget, column) in BUDGETS.into_iter().zip(&columns) {
        println!(
            "{name} n={budget} excess={} margin={} changed={}",
            estimates(column, |r| r.excess),
            estimates(column, |r| r.margin),
            estimates(column, |r| r.disagreement)
        );
    }
    for rule in RULES {
        let score = |m: &Measurement| rule.select(m.scores);
        for (budget, column) in BUDGETS.into_iter().zip(&columns) {
            let mean = estimates(column, score);
            let delta = estimates(column, |m| score(m) - m.scores[0]);
            let rails: usize = column.iter().map(|m| rule.select(m.rails)).sum();
            println!("{name} {rule:?} n={budget} score={mean} vs_own={delta} rail={rails}");
        }
        println!(
            "{name} {rule:?} 32-8={} 128-32={}",
            estimates(panel, |[a, b, _]| score(b) - score(a)),
            estimates(panel, |[_, a, b]| score(b) - score(a))
        );
    }
}

fn pair(seed: u64, start: u64, states: &[State], trials: usize) -> Result<[[Measurement; 3]; 2]> {
    let common = Forecast::fit(&collect(seed + 2, 8192)?)?;
    let fit = |s| -> Result<_> {
        let rows = collect(s, 8192)?;
        let mut original = Forecast::fit(&rows)?;
        original.delta.clone_from(&common.delta);
        let translated = augment(&original, &rows)?;
        Ok((original, translated))
    };
    let (a, c) = fit(seed)?;
    let (b, d) = fit(seed + 1)?;
    Ok([
        measure_pair(&[a, b], false, states, start, trials)?,
        measure_pair(&[c, d], true, states, start, trials)?,
    ])
}

pub(crate) fn run(confirm: bool) -> Result<()> {
    let (first, start, panel) = if confirm {
        (73000, 890173, 890179)
    } else {
        (62000, 871241, 871249)
    };
    let states: Vec<_> = collect(panel, 512)?
        .iter()
        .step_by(4)
        .flat_map(|r| [0., -1.6, 1.6, -2.2, 2.2].map(|x| at(r.observation.state, x)))
        .collect();
    let mut base = Vec::new();
    let mut improved = Vec::new();
    let trials = 16;
    for i in 0..16 {
        let seed = first + 3 * i;
        let [raw, translated] = pair(seed, start, &states, trials)?;
        base.push(raw);
        improved.push(translated);
        println!(
            "pair={} seeds={seed}..={} starts={start} trials={trials} states={}",
            i + 1,
            seed + 2,
            states.len()
        );
    }
    report("original", &base);
    report("translated", &improved);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_heads_reproduce_the_original_policy_even_with_different_dynamics() -> Result<()> {
        let rows = collect(43018, 2048)?;
        let f = Forecast::fit(&rows)?;
        let mut other = Forecast::fit(&collect(43019, 2048)?)?;
        assert_ne!(other.delta, f.delta);
        other.returns.clone_from(&f.returns);
        for (fit, treatment, average_actions) in [(&f, Original, false), (&f, Average, true)] {
            let replay = Replay {
                fit,
                alternative: &other,
                average_actions,
            };
            let mut stats = Stats::default();
            for row in rows.iter().step_by(109) {
                for budget in BUDGETS {
                    let [a, b, c] = replay.trace(row.observation.state, budget, &mut stats)?;
                    assert_eq!([b, c], [a, a]);
                }
            }
            assert_eq!(stats.reversed, 0);
            assert!(stats.excess.abs() < 1e-9 && stats.margin_change.abs() < 1e-9);
            let baseline = play(fit, treatment, 8, 83757, 1, 1.)?;
            for rule in RULES {
                let metrics = evaluate_rule(replay, 8, rule, 83757, 1)?;
                assert_eq!(
                    (baseline.score, baseline.rail, baseline.pole),
                    (metrics.score, metrics.rail, metrics.pole)
                );
            }
        }
        Ok(())
    }
}
