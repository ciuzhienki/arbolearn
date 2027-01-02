//! Fit an existing sequence of labels from specified initial parameters.

use super::*;

/// The cuDNN math modes in training records and on the command line.
pub(super) const MATH: &[&str] = &[
    "fma",
    "tf32",
    "fma-auto",
    "tf32-auto",
    "winograd",
    "winograd-rows",
    "winograd-tiles",
    "fma-board",
];

/// Describe the first entry with different bits, so signed zeros count as a mismatch.
pub(super) fn mismatch(name: &str, expected: &[f32], actual: &[f32]) -> Option<String> {
    if expected.len() != actual.len() {
        return Some(format!(
            "expected {} entries in {name}, got {}",
            expected.len(),
            actual.len()
        ));
    }
    expected
        .iter()
        .zip(actual)
        .enumerate()
        .find(|(_, (a, b))| a.to_bits() != b.to_bits())
        .map(|(i, (a, b))| format!("first difference at {name}[{i}], expected {a:?}, got {b:?}"))
}

/// Require every trial before the last to repeat a recorded fit. The caller compares the last trial, which it receives in full.
pub(super) struct Exact<'a> {
    losses: &'a [f32],
    weights: &'a [f32],
    failure: Option<String>,
}

impl<'a> Exact<'a> {
    pub fn new(losses: &'a [f32], weights: &'a [f32]) -> Self {
        Self {
            losses,
            weights,
            failure: None,
        }
    }

    pub fn check(&mut self, trial: usize, losses: &[f32], weights: &[f32]) {
        if self.failure.is_none() {
            self.failure = mismatch("losses", self.losses, losses)
                .or_else(|| mismatch("final", self.weights, weights))
                .map(|e| format!("trial {trial}: {e}"));
        }
    }

    pub fn finish(self) -> Result<()> {
        self.failure.map_or(Ok(()), |e| Err(e.into()))
    }
}

/// The same one-time export transforms can be charged to a refit or
/// applied to both groups of a frozen quality comparison.
#[derive(Default, Debug, Clone, Copy, PartialEq)]
pub(super) struct Heads {
    pub locality: Option<arbolearn_burn::PolicyLocality>,
    pub symmetry: Option<arbolearn_burn::ValueSymmetry>,
}

impl Heads {
    pub(super) fn apply(
        self,
        config: ResidualConfig,
        weights: &[f32],
    ) -> Result<std::borrow::Cow<'_, [f32]>> {
        let mut out = std::borrow::Cow::Borrowed(weights);
        if let Some(rule) = self.locality {
            out = std::borrow::Cow::Owned(rule.apply(config, &out)?);
        }
        if let Some(rule) = self.symmetry {
            out = std::borrow::Cow::Owned(rule.apply(config, &out)?);
        }
        Ok(out)
    }
}

#[derive(Default, Clone, Copy, PartialEq)]
pub(super) struct Adjustment {
    pub average: Option<(usize, usize)>,
    pub tie_square: bool,
    pub cosine: Option<(usize, f64)>,
    pub peak: Option<f64>,
    pub policy_decay: Option<f64>,
    pub heads: Heads,
    pub warmup: Option<usize>,
    pub root_weight: Option<f32>,
}

impl Adjustment {
    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast", test))]
    fn rates(self, total: usize) -> Result<Option<Vec<f64>>> {
        if self.cosine.is_none() && self.warmup.is_none() && self.peak.is_none() {
            return Ok(None);
        }
        let peak = self.peak.unwrap_or(RATE);
        let warm = self.warmup.unwrap_or(0);
        let keep = total
            .checked_sub(self.cosine.map_or(0, |(count, _)| count))
            .filter(|&n| n >= warm)
            .ok_or("warmup and decay exceed the number of updates")?;
        let mut rates = Vec::with_capacity(total);
        if warm > 0 {
            rates.extend(
                arbolearn::rl::training::linear_warmup(warm, peak).ok_or("invalid warmup")?,
            );
        }
        rates.resize(keep, peak);
        if let Some((count, end)) = self.cosine {
            rates.extend(
                arbolearn::rl::training::cosine_decay(count, peak, end)
                    .ok_or("invalid cosine schedule")?,
            );
        }
        Ok(Some(rates))
    }
}

pub(super) struct Fit<'a> {
    pub config: ResidualConfig,
    pub weights: &'a [f32],
    pub schedule: &'a Schedule,
    pub cases: &'a [Case],
}

impl Fit<'_> {
    pub fn initialize(&self, device: &Device) -> Result<Agent> {
        let model = ResidualNet::from_weights(self.config, self.weights, device)?;
        Ok(PolicyValue::for_mover(model, Planes, device, RATE)?)
    }

    pub fn measure(
        &self,
        device: &Device,
        repeats: usize,
        fast: bool,
        math: Option<&str>,
    ) -> Result<Measured> {
        self.measure_against(device, repeats, fast, math, Adjustment::default(), None)
    }

    /// A supplied check reads the weights after each timed fit.
    pub fn measure_against(
        &self,
        device: &Device,
        repeats: usize,
        fast: bool,
        math: Option<&str>,
        adjustment: Adjustment,
        exact: Option<&mut Exact<'_>>,
    ) -> Result<Measured> {
        if repeats == 0 {
            return Err("include at least one warm run".into());
        }
        if !fast {
            if math.is_some() || adjustment != Adjustment::default() {
                return Err("convolution and student options require packed training".into());
            }
            return ordinary(
                || self.initialize(device),
                device,
                self.schedule,
                self.cases,
                repeats,
                exact,
            );
        }
        #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
        {
            packed(
                math,
                &self.initialize(device)?,
                self,
                adjustment,
                repeats,
                exact,
            )
        }
        #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast")))]
        Err("enable cpu-fast or cuda-fast for packed training".into())
    }
}

fn ordinary(
    initialize: impl Fn() -> Result<Agent>,
    device: &Device,
    schedule: &Schedule,
    cases: &[Case],
    repeats: usize,
    mut exact: Option<&mut Exact<'_>>,
) -> Result<Measured> {
    let mut times = Vec::new();
    let mut losses = Vec::with_capacity(schedule.policy.len());
    let mut fitted = None;
    for run in 0..=repeats {
        let mut agent = initialize()?;
        losses.clear();
        sync(device)?;
        let start = Instant::now();
        for i in 0..schedule.policy.len() {
            losses.push(schedule.step(&mut agent, cases, i)?);
        }
        sync(device)?;
        let ms = start.elapsed().as_secs_f64() * 1000.;
        eprintln!("Burn trial={run} steps={} ms={ms:.4}", losses.len());
        times.push(ms);
        if run == repeats {
            fitted = Some(agent);
        } else if let Some(exact) = exact.as_deref_mut() {
            exact.check(run, &losses, &agent.model().export()?);
        }
    }
    let mut once = initialize()?;
    schedule.step(&mut once, cases, 0)?;
    let agent = fitted.ok_or("missing fit")?;
    Ok(Measured {
        trainer: "Burn",
        first: once.model().export()?,
        weights: agent.model().export()?,
        losses,
        times,
        preparation: 0.,
        spread: None,
        filter: None,
    })
}

#[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
fn prepare(
    schedule: &arbolearn_burn::planning::Distillation<'_, Planes>,
    math: Option<&str>,
) -> Result<arbolearn_burn::CudaDistillation> {
    use arbolearn_burn::{CudaFitOptions, CudaFitPlan};
    let plan = match math.unwrap_or("fma") {
        "fma-board" => CudaFitPlan::Board,
        "winograd-rows" => CudaFitPlan::WinogradRows,
        "winograd-tiles" => CudaFitPlan::WinogradTiles,
        "winograd" => CudaFitPlan::Winograd,
        mode @ ("fma" | "tf32" | "fma-auto" | "tf32-auto") => CudaFitPlan::Direct(CudaFitOptions {
            allow_tf32: mode.starts_with("tf32"),
            deterministic: !mode.ends_with("-auto"),
        }),
        _ => {
            return Err(
                "expected fma, fma-board, tf32, fma-auto, tf32-auto, winograd, winograd-rows or winograd-tiles"
                    .into(),
            );
        }
    };
    Ok(schedule.prepare_cuda_plan(0, plan)?)
}

// A single update with fresh Adam moments at the recorded rate isolates
// changes in the loss from warmup, iterate averaging and decay.
#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
impl Fit<'_> {
    pub fn first(
        &self,
        template: &Agent,
        weight: Option<f32>,
        math: Option<&str>,
    ) -> Result<arbolearn_burn::planning::ResidualFit> {
        let one = self.schedule.pack(template, self.cases, 1, weight)?;
        #[cfg(feature = "cpu-fast")]
        {
            if math.is_some() {
                return Err("convolution settings require a CUDA fit".into());
            }
            Ok(one.fit_cpu(self.weights)?)
        }
        #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
        Ok(prepare(&one, math)?.fit(self.weights)?)
    }
}

#[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
fn packed(
    math: Option<&str>,
    template: &Agent,
    job: &Fit<'_>,
    adjustment: Adjustment,
    repeats: usize,
    mut exact: Option<&mut Exact<'_>>,
) -> Result<Measured> {
    use arbolearn_burn::planning::TailAverage;
    let (schedule, cases, weights) = (job.schedule, job.cases, job.weights);
    let plan = if let Some((count, interval)) = adjustment.average {
        let plan = TailAverage::new(count, interval)?;
        let steps = plan.steps(schedule.policy.len())?;
        eprintln!("averaged_updates={} interval={interval}", steps.len());
        plan
    } else {
        TailAverage::default()
    };
    let start = Instant::now();
    #[cfg(feature = "cpu-fast")]
    if math.is_some() {
        return Err("convolution settings require a CUDA fit".into());
    }
    let rates = adjustment.rates(schedule.policy.len())?;
    let mut batches = schedule.pack(
        template,
        cases,
        schedule.policy.len(),
        adjustment.root_weight,
    )?;
    if adjustment.tie_square {
        batches.tie_square()?;
        eprintln!("tie_square=true");
    }
    if let Some(rates) = rates {
        batches.set_learning_rates(&rates)?;
    }
    if let Some(decay) = adjustment.policy_decay {
        batches.set_policy_decay(decay)?;
        eprintln!("policy_decay={decay}");
    }
    #[cfg(feature = "cpu-fast")]
    let (trainer, fit, filter) = (
        "Winograd",
        || {
            batches
                .fit_cpu_averaged(weights, plan)
                .map(|fit| (fit, None::<f64>))
        },
        None,
    );
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
    let (trainer, mut fit, filter) = {
        let mut cuda = prepare(&batches, math)?;
        cuda.capture()?;
        let filter = if matches!(
            cuda.plan(),
            arbolearn_burn::CudaFitPlan::WinogradRows | arbolearn_burn::CudaFitPlan::WinogradTiles
        ) {
            "rows"
        } else if cuda.uses_tiled_gradients() {
            "tiled"
        } else {
            "cuDNN"
        };
        eprintln!("filter_gradient={filter}");
        (
            "cuDNN",
            move || -> Result<_> {
                let ready = cuda.prepare_run(weights, plan)?;
                let start = Instant::now();
                let resident = ready.run()?;
                let device_ms = start.elapsed().as_secs_f64() * 1000.;
                Ok((resident.export()?, Some(device_ms)))
            },
            Some(filter),
        )
    };
    let preparation = start.elapsed().as_secs_f64() * 1000.;
    eprintln!("{trainer} preparation_ms={preparation:.4}");
    if let Some(rule) = adjustment.heads.locality {
        eprintln!("policy_locality={rule:?}");
    }
    if let Some(rule) = adjustment.heads.symmetry {
        eprintln!("value_symmetry={rule:?}");
    }
    let mut times = Vec::new();
    let mut result = None;
    let mut baseline = None;
    let mut spread = 0f32;
    for trial in 0..=repeats {
        let start = Instant::now();
        let (mut fitted, device_ms) = fit()?;
        // Charge the export transform to every end-to-end measurement.
        // The recorded losses still correspond to the training trajectory.
        if let std::borrow::Cow::Owned(weights) =
            adjustment.heads.apply(job.config, &fitted.weights)?
        {
            fitted.weights = weights;
        }
        let ms = start.elapsed().as_secs_f64() * 1000.;
        if let Some(elapsed) = device_ms {
            eprintln!("{trainer} device_trial={trial} device_ms={elapsed:.4}");
        }
        eprintln!(
            "{trainer} trial={trial} steps={} ms={ms:.4}",
            batches.steps()
        );
        times.push(ms);
        let first = baseline.get_or_insert_with(|| fitted.weights.clone());
        spread = spread.max(profile::difference(first, &fitted.weights)?);
        if trial < repeats
            && let Some(exact) = exact.as_deref_mut()
        {
            exact.check(trial, &fitted.losses, &fitted.weights);
        }
        result = Some(fitted);
    }
    #[cfg(all(feature = "cuda-fast", not(feature = "cpu-fast")))]
    drop(fit);
    eprintln!("{trainer} repeat_weights_max_spread={spread:e}");
    let fitted = result.ok_or("missing fit")?;
    let first = job.first(template, adjustment.root_weight, math)?.weights;
    Ok(Measured {
        trainer,
        first,
        weights: fitted.weights,
        losses: fitted.losses,
        times,
        preparation,
        spread: Some(spread),
        filter,
    })
}

#[cfg(test)]
#[test]
fn a_mismatch_in_any_trial_survives_later_matches() -> Result<()> {
    let losses = [1., 2.];
    let weights = [0.; 6];
    let mut changed = weights;
    *changed.last_mut().ok_or("no weights")? = -0.;
    let run = |trials: &[(&[f32], &[f32])]| {
        let mut exact = Exact::new(&losses, &weights);
        for (i, (a, b)) in trials.iter().enumerate() {
            exact.check(i, a, b);
        }
        exact.finish().err().map(|e| e.to_string())
    };
    let good: (&[f32], &[f32]) = (&losses, &weights);
    assert_eq!(run(&[good, good]), None);
    for (bad, message) in [
        (
            (&losses[..], &changed[..]),
            "first difference at final[5], expected 0.0, got -0.0",
        ),
        (
            (&[1., 3.][..], &weights[..]),
            "first difference at losses[1], expected 2.0, got 3.0",
        ),
        (
            (&[1.][..], &weights[..]),
            "expected 2 entries in losses, got 1",
        ),
    ] {
        assert_eq!(run(&[bad, good]), Some(format!("trial 0: {message}")));
        assert_eq!(run(&[good, bad, good]), Some(format!("trial 1: {message}")));
    }
    Ok(())
}

#[test]
fn only_the_requested_updates_follow_the_cosine() -> Result<()> {
    let plan = Adjustment {
        cosine: Some((3, RATE * 0.1)),
        ..Default::default()
    };
    assert!(plan.rates(2).is_err());
    let r = plan.rates(5)?.unwrap();
    assert_eq!(&r[..3], &[RATE; 3]);
    assert!((r[3] - RATE * 0.55).abs() < 1e-16);
    assert_eq!(r[4], RATE * 0.1);
    assert!(Adjustment::default().rates(1)?.is_none());
    Ok(())
}

#[test]
fn rates_line_up_with_the_first_and_last_updates() -> Result<()> {
    let plan = Adjustment {
        peak: Some(0.002),
        warmup: Some(4),
        cosine: Some((2, 0.0003)),
        ..Default::default()
    };
    assert!(plan.rates(5).is_err());
    assert_eq!(
        plan.rates(7)?.unwrap(),
        [0.0005, 0.001, 0.0015, 0.002, 0.002, 0.002, 0.0003]
    );
    let constant = Adjustment {
        peak: Some(0.00075),
        ..Default::default()
    };
    assert_eq!(constant.rates(3)?.unwrap(), [0.00075; 3]);
    Ok(())
}
