//! Reproduce a complete training run from the recorded arrays, before evaluating either policy through search.

use super::*;
use arbolearn::root::Rule;

#[path = "refit/balance.rs"]
mod balance;
#[path = "gradient.rs"]
mod gradient;
#[path = "refit/inputs.rs"]
mod inputs;
#[cfg(feature = "profile-rolling")]
#[path = "refit/student.rs"]
mod student;
#[path = "refit/targets.rs"]
mod targets;
pub(in super::super::super) use gradient::audit_gradient;
use inputs::FitArchive;
#[cfg(feature = "profile-rolling")]
pub(in super::super::super) use student::student_training;
use targets::PolicyLabel;
#[cfg(test)]
use targets::RootLabel;

/// The packed trainers in this binary. The CPU trainer takes precedence when both are enabled.
#[derive(Clone, Copy)]
struct Build {
    packed: bool,
    cuda: bool,
}

const BUILD: Build = Build {
    packed: cfg!(any(feature = "cpu-fast", feature = "cuda-fast")),
    cuda: cfg!(all(feature = "cuda-fast", not(feature = "cpu-fast"))),
};

struct Options<'a> {
    file: &'a str,
    packed: Option<bool>,
    math: Option<&'a str>,
    repeats: usize,
    exact: bool,
    curve: bool,
    objective: targets::Objective,
    adjustment: fit::Adjustment,
}

struct Plan<'a> {
    adjustment: fit::Adjustment,
    fast: bool,
    math: Option<&'a str>,
}

impl<'a> Options<'a> {
    fn parse(args: &'a [String], build: Build) -> Result<Self> {
        let (file, mut rest) = args.split_first().ok_or("expected a training record")?;
        let mut backend = None;
        let mut math = None;
        let mut repeats = None;
        let mut exact = false;
        let mut curve = false;
        let mut targets = targets::Arguments::default();
        let mut adjustment = fit::Adjustment::default();
        while let [key, remaining @ ..] = rest {
            rest = remaining;
            if key == "--tie-square" && !adjustment.tie_square {
                adjustment.tie_square = true;
                continue;
            }
            if key == "--loss-curve" {
                if curve {
                    return Err("duplicate --loss-curve".into());
                }
                curve = true;
                continue;
            }
            if key == "--require-exact" && !exact {
                exact = true;
                continue;
            }
            let (arg, remaining) = rest.split_first().ok_or("missing option value")?;
            rest = remaining;
            match key.as_str() {
                "--backend" if backend.is_none() => {
                    backend = Some(match arg.as_str() {
                        "packed" => true,
                        "burn" => false,
                        _ => return Err("expected burn or packed".into()),
                    })
                }
                "--repeat" if repeats.is_none() => {
                    repeats = Some(arg.parse::<std::num::NonZeroUsize>()?.get())
                }
                "--value-symmetry" if adjustment.heads.symmetry.is_none() => {
                    let (gain, remaining) =
                        rest.split_first().ok_or("expected value blend and gain")?;
                    rest = remaining;
                    adjustment.heads.symmetry = Some(arbolearn_burn::ValueSymmetry::new(
                        arg.parse()?,
                        gain.parse()?,
                    )?);
                }
                "--policy-locality" if adjustment.heads.locality.is_none() => {
                    let [near, far, remaining @ ..] = rest else {
                        return Err("expected radius and two policy gains".into());
                    };
                    rest = remaining;
                    adjustment.heads.locality = Some(arbolearn_burn::PolicyLocality::new(
                        arg.parse()?,
                        near.parse()?,
                        far.parse()?,
                    )?);
                }
                "--policy-decay" if adjustment.policy_decay.is_none() => {
                    adjustment.policy_decay = Some(arg.parse::<f64>()?);
                }
                "--peak-rate" if adjustment.peak.is_none() => {
                    let rate = arg.parse::<f64>()?;
                    if !((rate as f32).is_finite() && rate as f32 > 0.) {
                        return Err("expected a positive finite peak rate in float32".into());
                    }
                    adjustment.peak = Some(rate);
                }
                "--warmup" if adjustment.warmup.is_none() => {
                    adjustment.warmup = Some(arg.parse::<std::num::NonZeroUsize>()?.get());
                }
                "--cosine" if adjustment.cosine.is_none() => {
                    let (end, remaining) = rest.split_first().ok_or("missing final rate")?;
                    rest = remaining;
                    let steps = arg.parse::<usize>()?;
                    let end = end.parse::<f64>()?;
                    if steps < 2 || !end.is_finite() || end as f32 <= 0. {
                        return Err(
                            "expected at least two updates and a positive final rate".into()
                        );
                    }
                    adjustment.cosine = Some((steps, end));
                }
                "--average" if adjustment.average.is_none() => {
                    let (interval, remaining) =
                        rest.split_first().ok_or("missing sample interval")?;
                    rest = remaining;
                    adjustment.average = Some((
                        arg.parse::<std::num::NonZeroUsize>()?.get(),
                        interval.parse::<std::num::NonZeroUsize>()?.get(),
                    ));
                }
                "--math" if math.is_none() => math = Some(arg.as_str()),
                _ => targets.set(key, arg)?,
            }
        }
        let peak = adjustment.peak.unwrap_or(RATE);
        if let Some(d) = adjustment.policy_decay {
            let x = d as f32;
            if !x.is_finite() || d < 0. || (d > 0. && x == 0.) || (peak as f32) * x > 1. {
                return Err(
                    "expected finite nonnegative policy decay with peak times decay at most one"
                        .into(),
                );
            }
        }
        if adjustment.cosine.is_some_and(|(_, end)| end > peak)
            || adjustment
                .warmup
                .is_some_and(|n| (peak / n as f64) as f32 == 0.)
        {
            return Err("final rate exceeds peak or first rate rounds to zero".into());
        }
        let objective = targets.finish()?;
        if exact && (objective.policy.is_some() || objective.root_label.is_some()) {
            return Err("cannot change training targets in an exact replay".into());
        }
        adjustment.root_weight = objective.weight;
        let adjusted = adjustment != fit::Adjustment::default();
        if adjusted && (exact || backend == Some(false)) {
            return Err("student options require packed training without --require-exact".into());
        }
        if (backend == Some(true) || adjusted) && !build.packed {
            return Err("enable cpu-fast or cuda-fast for packed training".into());
        }
        if math.is_some_and(|mode| !fit::MATH.contains(&mode)) {
            return Err(
                "expected fma, fma-board, tf32, fma-auto, tf32-auto, winograd, winograd-rows or winograd-tiles"
                    .into(),
            );
        }
        if math.is_some() && (backend == Some(false) || !build.cuda) {
            return Err("math settings require a packed CUDA fit".into());
        }
        Ok(Self {
            file,
            packed: backend,
            math,
            repeats: repeats.unwrap_or(1),
            exact,
            curve,
            objective,
            adjustment,
        })
    }

    /// Follow the recorded trainer when available. Earlier records without a trainer used Burn. Explicit overrides allow cross-backend comparisons.
    fn plan(&self, row: &Value, build: Build) -> Result<Plan<'a>> {
        let trainer = match row.get("trainer") {
            None => "Burn",
            Some(v) => v
                .as_str()
                .filter(|x| matches!(*x, "Burn" | "Winograd" | "cuDNN"))
                .ok_or("invalid recorded trainer")?,
        };
        let optional = |key: &str| row.get(key).filter(|v| !v.is_null());
        let recorded = optional("math")
            .map(|v| {
                fit::MATH
                    .iter()
                    .copied()
                    .find(|&x| trainer == "cuDNN" && v.as_str() == Some(x))
                    .ok_or("invalid recorded convolution math mode")
            })
            .transpose()?;
        if let Some(gradient) = optional("filter_gradient") {
            let valid = match recorded {
                Some("winograd-rows" | "winograd-tiles") => gradient.as_str() == Some("rows"),
                Some("fma-board") => gradient.as_str() == Some("tiled"),
                Some("fma") => matches!(gradient.as_str(), Some("cuDNN" | "tiled")),
                _ => gradient.as_str() == Some("cuDNN"),
            };
            if trainer != "cuDNN" || !valid {
                return Err("invalid recorded filter gradient".into());
            }
        }
        let fast = self.packed.unwrap_or(
            self.adjustment != fit::Adjustment::default()
                || self.math.is_some()
                || (build.packed && trainer != "Burn"),
        );
        let math = (fast && build.cuda).then_some(self.math.or(recorded).unwrap_or("fma"));
        Ok(Plan {
            fast,
            math,
            adjustment: self.adjustment,
        })
    }
}

struct Inputs {
    record: Record,
    schedule: Schedule,
    initial: Vec<f32>,
    first: Vec<f32>,
    losses: Vec<f32>,
}

fn check(key: &str, values: &[f32], n: usize) -> Result<()> {
    if values.len() != n || values.iter().any(|x| !x.is_finite()) {
        return Err(format!("expected {n} finite entries in {key}").into());
    }
    Ok(())
}

enum Audit {
    Exact,
    Compare,
    ChangedObjective,
}

impl Inputs {
    fn job(&self) -> fit::Fit<'_> {
        fit::Fit {
            config: self.record.config,
            weights: &self.initial,
            cases: &self.record.training,
            schedule: &self.schedule,
        }
    }

    fn measure(
        &self,
        plan: &Plan<'_>,
        repeats: usize,
        exact: Option<&mut fit::Exact<'_>>,
    ) -> Result<Measured> {
        let fit = self.job();
        fit.measure_against(
            &default_device(),
            repeats,
            plan.fast,
            plan.math,
            plan.adjustment,
            exact,
        )
    }

    fn compare(&self, other: &Measured, audit: Audit) -> Result<()> {
        let mut mismatch = None;
        for (name, expected, actual) in [
            ("first", &self.first, &other.first),
            ("losses", &self.losses, &other.losses),
            ("final", &self.record.weights, &other.weights),
        ] {
            check(name, actual, expected.len())?;
            // The recorded loss and weights belong to a different objective.
            if matches!(audit, Audit::ChangedObjective) {
                continue;
            }
            let mut maximum = 0f64;
            let mut different = 0;
            for (&a, &b) in expected.iter().zip(actual) {
                if a.to_bits() != b.to_bits() {
                    different += 1;
                    maximum = maximum.max((f64::from(a) - f64::from(b)).abs());
                }
            }
            eprintln!(
                "{name}_max_abs_error={maximum:e} {name}_different={different}/{}",
                actual.len()
            );
            mismatch = mismatch.or_else(|| fit::mismatch(name, expected, actual));
        }
        if let Some(difference) = mismatch {
            if matches!(audit, Audit::Exact) {
                return Err(difference.into());
            }
            eprintln!("{difference}");
        }
        Ok(())
    }
}

// The last single batch can contain an unusual mix of wins and losses.
// Also report a fixed number of recent updates based on the training set.
fn loss_window(losses: &[f32], training: usize) -> Option<(usize, f64)> {
    let count = (training / BATCH).min(losses.len());
    if count == 0 {
        return None;
    }
    let recent = losses.get(losses.len() - count..)?;
    Some((
        count,
        recent.iter().copied().map(f64::from).sum::<f64>() / count as f64,
    ))
}

pub(in super::super::super) fn refit(args: &[String]) -> Result<()> {
    let options = Options::parse(args, BUILD)?;
    let row: FitArchive = serde_json::from_reader(input(options.file)?)?;
    let plan = options.plan(&row.metadata, BUILD)?;
    eprintln!(
        "recorded_trainer={} refit_math={} strict={}",
        row.metadata
            .get("trainer")
            .and_then(Value::as_str)
            .unwrap_or("Burn"),
        plan.math.unwrap_or("default"),
        options.exact
    );
    let peak = plan.adjustment.peak.unwrap_or(RATE);
    if plan.adjustment.peak.is_some() || plan.adjustment.warmup.is_some() {
        eprintln!(
            "peak_rate={peak} warmup_updates={}",
            plan.adjustment.warmup.unwrap_or(0)
        );
    }
    if let Some((steps, end)) = plan.adjustment.cosine {
        eprintln!("cosine_updates={steps} initial_rate={peak} final_rate={end}");
    }
    if let Some(w) = plan.adjustment.root_weight {
        eprintln!("root_value_weight={w}");
    }
    let mut inputs = Inputs::parse(row)?;
    inputs.relabel(options.objective)?;
    let mut exact = options
        .exact
        .then(|| fit::Exact::new(&inputs.losses, &inputs.record.weights));
    let run = inputs.measure(&plan, options.repeats, exact.as_mut())?;
    eprintln!(
        "refit={} preparation_ms={:.4} steps={}",
        run.trainer,
        run.preparation,
        run.losses.len()
    );
    let audit = if options.exact {
        Audit::Exact
    } else if options.objective != targets::Objective::default() {
        Audit::ChangedObjective
    } else {
        Audit::Compare
    };
    inputs.compare(&run, audit)?;
    if options.curve {
        // Serialize only after timing. The checkpoint still owns stdout.
        eprintln!("loss_curve={}", serde_json::to_string(&run.losses)?);
    }
    if let Some(loss) = run.losses.first() {
        eprintln!("first_loss={loss}");
    }
    if let Some(loss) = run.losses.last() {
        eprintln!("last_loss={loss}");
    }
    if let Some((count, mean)) = loss_window(&run.losses, inputs.record.training.len()) {
        let entropy = inputs.policy_entropy(count)?;
        eprintln!("loss_window={count} recent_loss={mean}");
        eprintln!(
            "target_entropy={entropy} recent_kl_plus_mse={}",
            mean - entropy
        );
    }
    if let Some(exact) = exact {
        exact.finish()?;
    }
    write_json(&export::parameters(&run.weights))
}

#[cfg(test)]
#[path = "refit_tests.rs"]
mod tests;
