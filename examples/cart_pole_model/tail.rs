//! Inspect two complete budgets at the same real states. Separate the final prior weight from changes to Q and the estimated scale of noise.

use super::*;

#[path = "motion.rs"]
pub(crate) mod motion;
use motion::Motion;

#[path = "tail/prefix.rs"]
mod prefix;
#[path = "votes.rs"]
pub(crate) mod votes;
pub(crate) use prefix::prefix;

const START: u64 = 991027;
const TRIALS: usize = 64;

#[derive(Debug, Clone, Copy)]
struct DecisionScores {
    action: usize,
    odds: f64,
    gap: f64,
    scale: f64,
}

impl DecisionScores {
    fn choose(&self, scale: f64) -> usize {
        let margin = self.odds + self.gap * scale;
        if margin == 0. {
            self.action
        } else {
            usize::from(margin > 0.)
        }
    }
}

fn search_tree(
    model: &Forecast,
    obs: &View,
    budget: u32,
    depth: Option<NonZeroU32>,
) -> Result<ModelSearch<State, usize, f64>> {
    run_tree(model, obs, budget, depth, None)
}

fn run_tree(
    model: &Forecast,
    obs: &View,
    budget: u32,
    depth: Option<NonZeroU32>,
    first: Option<NonZeroU32>,
) -> Result<ModelSearch<State, usize, f64>> {
    let predictor = Controller::new(model).guide()?;
    guided_tree(predictor, obs, budget, depth, first)
}

fn guided_tree(
    mut predictor: impl Model<State, usize, Utility = f64, Handle = State>,
    obs: &View,
    budget: u32,
    depth: Option<NonZeroU32>,
    first: Option<NonZeroU32>,
) -> Result<ModelSearch<State, usize, f64>> {
    let mut roots = Vec::new();
    predictor.initial(&[obs], &mut roots);
    let initial = roots.first().ok_or("missing guided root")?;
    let mut tree = match depth {
        Some(limit) => ModelSearch::new_with_horizon(initial, Default::default(), limit),
        None => ModelSearch::new(initial, Default::default()),
    }
    .map_err(PlanError::Search)?;
    let mut spec = Spec::halving(budget);
    spec.noise = Noise::Zero;
    match first {
        Some(k) => tree.begin_with_checkpoints(spec, k),
        None => tree.begin(spec),
    }
    .map_err(PlanError::Search)?;
    model::single(&mut tree, &mut predictor, 1, || false).map_err(PlanError::Search)?;
    Ok(tree)
}

fn scores(model: &Forecast, obs: &View, budget: u32) -> Result<DecisionScores> {
    let tree = search_tree(model, obs, budget, None)?;
    read_scores(&tree, budget)
}

fn read_scores(tree: &ModelSearch<State, usize, f64>, budget: u32) -> Result<DecisionScores> {
    let out = tree.outcome();
    let actions = out.actions();
    let item = |id| {
        actions
            .iter()
            .find(|x| x.action == id)
            .ok_or("missing action")
    };
    let (a, b) = (item(0)?, item(1)?);
    if a.visits != b.visits || a.visits + b.visits != budget {
        return Err("expected equal, completed allocation".into());
    }
    let result = DecisionScores {
        action: out.played_action().ok_or("no recommendation")?,
        odds: b.prior.ln() - a.prior.ln(),
        gap: b.value.ok_or("missing right value")? - a.value.ok_or("missing left value")?,
        scale: out.standardized_scale(u64::from(b.visits)),
    };
    if result.choose(result.scale) != result.action {
        return Err("could not reconstruct the final decision".into());
    }
    Ok(result)
}

#[derive(Default)]
struct Matched {
    count: usize,
    changed: usize,
    scale: usize,
    noise: usize,
    q: usize,
    cap: usize,
    rescue: usize,
}

impl Matched {
    fn observe(&mut self, low: DecisionScores, high: DecisionScores) {
        self.count += 1;
        let changed = low.action != high.action;
        self.changed += usize::from(changed);
        // Keep both sets of Q fixed. First undo only the count multiplier at the higher budget, then undo the noise change.
        let same_count = high.choose(high.scale * 0.5f64.sqrt());
        let same_scale = high.choose(low.scale);
        self.scale += usize::from(same_count != high.action);
        self.noise += usize::from(same_scale != same_count);
        self.q += usize::from(low.action != same_scale);
        let capped = high.choose(high.scale * 0.5);
        self.cap += usize::from(capped != high.action);
        self.rescue += usize::from(changed && capped == low.action);
    }
}

fn matched(model: &Forecast, budget: u32, start: u64, trials: usize) -> Result<(Matched, Metrics)> {
    // The decomposition holds the visit ratio at two.
    if budget < 2 || !budget.is_multiple_of(2) {
        return Err("matched budgets need a positive even upper limit".into());
    }
    let mut tally = Matched::default();
    let mut policy = |obs: &View, _: &mut Rng| -> Result<Decision<usize>> {
        let low = scores(model, obs, budget / 2)?;
        let high = scores(model, obs, budget)?;
        let action = high.action;
        tally.observe(low, high);
        Ok(Decision::new(action))
    };
    let measured = score_policy(&mut policy, start, trials)?;
    Ok((tally, measured))
}

// Change one condition on the actual controller. Re-run complete episodes.
#[derive(Clone, Copy)]
struct Controller<'a> {
    start: Start,
    motion: Motion<'a>,
    leaf: &'a Forecast,
    prior: &'a Forecast,
    cap: Option<NonZeroU32>,
    horizon: Option<NonZeroU32>,
    lambda: f64,
}

impl<'a> Controller<'a> {
    fn new(model: &'a Forecast) -> Self {
        Self {
            start: Start::Standard,
            motion: Motion::Fitted(model),
            leaf: model,
            prior: model,
            cap: None,
            horizon: None,
            lambda: 1.,
        }
    }

    fn guide(self) -> Result<impl Model<State, usize, Utility = f64, Handle = State> + 'a> {
        let dynamics = Deterministic::new(
            GAMMA,
            move |s, a| self.motion.step(s, a),
            move |obs| mean_value(self.leaf, obs.state),
        )?;
        Ok(Guided::new(dynamics, Boltzmann::new(1.)?, move |s, _, a| {
            self.prior.q(*s, a)
        })
        .with_interior_rule(Boltzmann::new(4.)?))
    }

    fn evaluate(self, budget: u32, start: u64, trials: usize) -> Result<Metrics> {
        let guided = self.guide()?;
        if self.lambda == 1. {
            self.play(guided, budget, start, trials)
        } else {
            self.play(
                LambdaModel::new(guided, self.lambda)?,
                budget,
                start,
                trials,
            )
        }
    }

    fn play(
        self,
        guided: impl Model<State, usize, Utility = f64>,
        budget: u32,
        start: u64,
        trials: usize,
    ) -> Result<Metrics> {
        let mut planner = Planner::new(guided, budget);
        planner.spec.noise = Noise::Zero;
        planner.config.root_scale_limit = self.cap;
        let mut policy = planner.recurrent();
        if let Some(depth) = self.horizon {
            policy = policy.with_horizon(depth);
        }
        self.start.score(&mut policy, start, trials)
    }
}

fn rollout(
    model: &Forecast,
    budget: u32,
    cap: Option<NonZeroU32>,
    horizon: Option<NonZeroU32>,
    exact: bool,
    start: u64,
    trials: usize,
) -> Result<Metrics> {
    Controller {
        cap,
        horizon,
        motion: if exact {
            Motion::Exact
        } else {
            Motion::Fitted(model)
        },
        ..Controller::new(model)
    }
    .evaluate(budget, start, trials)
}

// Change one source of prediction or one search setting at a time. The longer training stream starts with the same recorded transitions.
pub(crate) fn components(
    train: u64,
    start: u64,
    budget: u32,
    trials: usize,
    steps: usize,
) -> Result<()> {
    let small = votes::fit(train, budget, trials, steps)?;
    let second = (steps != 8192)
        .then(|| votes::fit(train, budget, trials, 8192))
        .transpose()?;
    let reference = second.as_ref().unwrap_or(&small);
    let base = Controller::new(&small);
    for (name, controller) in [
        ("base", base),
        (
            "physics",
            Controller {
                motion: Motion::Exact,
                ..base
            },
        ),
        (
            "leaf",
            Controller {
                leaf: reference,
                ..base
            },
        ),
        (
            "prior",
            Controller {
                prior: reference,
                ..base
            },
        ),
        (
            "leaf-prior",
            Controller {
                leaf: reference,
                prior: reference,
                ..base
            },
        ),
        (
            "scale",
            Controller {
                cap: NonZeroU32::new(budget / 8),
                ..base
            },
        ),
        (
            "depth",
            Controller {
                horizon: NonZeroU32::new(8),
                ..base
            },
        ),
        (
            "trace",
            Controller {
                lambda: 0.75,
                ..base
            },
        ),
    ] {
        let m = controller.evaluate(budget, start, trials)?;
        println!(
            "component {name} train {train} start {start} budget {budget} trials {trials} rows {steps} score {:.6} rail {} pole {}",
            m.score, m.rail, m.pole,
        );
    }
    Ok(())
}

pub(crate) fn run() -> Result<()> {
    let seed = 95007;
    let rows = collect(seed, 8192)?;
    let model = augment(&Forecast::fit(&rows)?, &rows)?;
    let (counts, high) = matched(&model, 512, START, TRIALS)?;
    println!(
        "seed {seed} score {:.6} rail {} pole {} roots {} changed {} count {} noise {} Q {} cap64 {} restored {}",
        high.score,
        high.rail,
        high.pole,
        counts.count,
        counts.changed,
        counts.scale,
        counts.noise,
        counts.q,
        counts.cap,
        counts.rescue
    );
    for (budget, cap, depth, exact) in [
        (256, 0, 0, false),
        (512, 128, 0, false),
        (512, 64, 0, false),
        (512, 0, 0, true),
        (512, 0, 16, false),
        (512, 0, 32, false),
    ] {
        let stats = rollout(
            &model,
            budget,
            NonZeroU32::new(cap),
            NonZeroU32::new(depth),
            exact,
            START,
            TRIALS,
        )?;
        println!(
            "budget {budget} cap {cap} depth {depth} exact {exact} score {:.6} rail {} pole {}",
            stats.score, stats.rail, stats.pole
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // Use an unchanged sample at each budget so differences in how long the pole stays up cannot affect throughput. Include model inference, search construction, and the final readout.
    #[test]
    #[ignore = "timing panel, run in release mode"]
    fn time_decisions() -> Result<()> {
        let rows = collect(95007, 8192)?;
        let model = augment(&Forecast::fit(&rows)?, &rows)?;
        for budget in [32, 128, 512] {
            let start = std::time::Instant::now();
            let mut checksum = 0u64;
            let mut count = 0;
            for row in rows.iter().step_by(64) {
                let s = scores(&model, &row.observation, budget)?;
                for x in [
                    s.action as u64,
                    s.odds.to_bits(),
                    s.gap.to_bits(),
                    s.scale.to_bits(),
                ] {
                    checksum = checksum.rotate_left(13) ^ x;
                }
                count += 1;
            }
            let seconds = start.elapsed().as_secs_f64();
            assert_eq!(count, 128);
            println!(
                "budget={budget} roots={count} checksum={checksum:016x} us_per_root={:.4}",
                seconds * 1e6 / f64::from(count)
            );
        }
        Ok(())
    }
}
