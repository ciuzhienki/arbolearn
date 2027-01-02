//! Audit the objective actually fitted, including any replacement
//! targets. Recorded weights refer to the original objective only.
use super::*;

#[derive(Default)]
struct Options<'a> {
    flips: Vec<Gate>,
    near: usize,
    first: Option<&'a str>,
    gradient: Option<&'a str>,
    packed: bool,
    math: Option<&'a str>,
    objective: targets::Objective,
}

impl<'a> Options<'a> {
    fn parse(mut rest: &'a [String]) -> Result<Self> {
        let mut options = Self::default();
        let mut labels = targets::Arguments::default();
        while let Some((key, tail)) = rest.split_first() {
            rest = tail;
            match (key.as_str(), tail) {
                ("--packed", _) if !options.packed => options.packed = true,
                ("--flip", [sample, layer, cell, channel, tail @ ..]) => {
                    let gate = Gate {
                        sample: sample.parse()?,
                        layer: layer.parse()?,
                        cell: cell.parse()?,
                        channel: channel.parse()?,
                    };
                    if options.flips.contains(&gate) {
                        return Err("repeated ReLU gate".into());
                    }
                    options.flips.push(gate);
                    rest = tail;
                }
                (key, [arg, tail @ ..]) => {
                    match key {
                        "--near-gates" if options.near == 0 => {
                            options.near = arg.parse()?;
                            if options.near == 0 {
                                return Err("expected a positive number of gates".into());
                            }
                        }
                        "--first" if options.first.is_none() => options.first = Some(arg),
                        "--gradient" if options.gradient.is_none() => options.gradient = Some(arg),
                        "--math" if options.math.is_none() => options.math = Some(arg),
                        _ => labels.set(key, arg)?,
                    }
                    rest = tail;
                }
                _ => return Err(format!("missing or repeated gradient argument {key}").into()),
            }
        }
        options.objective = labels.finish()?;
        if options.math.is_some() && !options.packed {
            return Err("--math requires --packed in a gradient audit".into());
        }
        Ok(options)
    }
}

impl Reference {
    pub(super) fn compare_derivatives(&self, observed: &[f32]) -> Result<()> {
        check("gradient", observed, self.gradient().count())?;
        let mut worst = 0.;
        let mut at = 0;
        let mut sum = 0.;
        let mut norm = 0.;
        for (i, (g, &x)) in self.gradient().zip(observed).enumerate() {
            let g = g / BATCH as f64;
            let diff = (g - f64::from(x)).abs();
            if !diff.is_finite() {
                return Err("non-finite gradient".into());
            }
            norm += g * g;
            sum += diff * diff;
            if diff > worst {
                worst = diff;
                at = i;
            }
        }
        let l2 = sum.sqrt();
        let reference = norm.sqrt();
        let count = observed.len();
        println!("derivatives={count} max={worst:e} at={at} l2={l2:e} reference_l2={reference:e}");
        Ok(())
    }

    #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
    fn packed(&self, data: &Inputs, options: &Options<'_>) -> Result<()> {
        let job = data.job();
        let agent = job.initialize(&default_device())?;
        let fit = job.first(&agent, options.objective.weight, options.math)?;
        check("packed loss", &fit.losses, 1)?;
        let loss = fit.losses.first().ok_or("missing packed loss")?;
        let delta = (f64::from(*loss) - self.loss / BATCH as f64).abs();
        println!("packed_loss={loss} abs_error={delta:e}");
        self.compare("packed", &data.initial, &fit.weights)
    }
}

pub(in super::super::super::super::super) fn audit_gradient(args: &[String]) -> Result<()> {
    let (file, rest) = args.split_first().ok_or("expected a training record")?;
    let options = Options::parse(rest)?;
    let mut data = Inputs::parse(serde_json::from_reader(input(file)?)?)?;
    data.relabel(options.objective)?;
    let mut reference = Reference::new(
        data.record.config,
        &data.initial,
        options.flips.iter().copied(),
    )?;
    reference.probe.limit = options.near;
    data.schedule
        .with_labels(&data.record.training, 0, |labels| {
            reference.batch(labels, options.objective.weight)
        })?;
    let loss = reference.loss / BATCH as f64;
    if !loss.is_finite() {
        return Err("non-finite loss".into());
    }
    if options.objective == targets::Objective::default() {
        let expected = data.losses.first().ok_or("missing first loss")?;
        println!("reference_loss={loss} recorded_loss={expected}");
        reference.compare("record", &data.initial, &data.first)?;
    } else {
        println!("reference_loss={loss} changed_objective=true");
    }
    if let Some((g, x)) = reference.probe.nearest {
        println!(
            "nearest={x:e} sample={} layer={} cell={} channel={}",
            g.sample, g.layer, g.cell, g.channel
        );
    }
    for (gate, x, upstream) in &reference.probe.candidates {
        println!(
            "candidate={x:e} sample={} layer={} cell={} channel={} upstream={upstream:e}",
            gate.sample, gate.layer, gate.cell, gate.channel
        );
    }
    for (g, x) in &reference.probe.flips {
        let x = x.ok_or("missing requested gate")?;
        println!(
            "flipped={x:e} sample={} layer={} cell={} channel={}",
            g.sample, g.layer, g.cell, g.channel
        );
    }
    if options.packed {
        #[cfg(any(feature = "cpu-fast", feature = "cuda-fast"))]
        reference.packed(&data, &options)?;
        #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast")))]
        return Err("enable cpu-fast or cuda-fast to audit a packed update".into());
    }
    if let Some(path) = options.first {
        let weights: Vec<f32> = serde_json::from_reader(input(path)?)?;
        reference.compare("alternate", &data.initial, &weights)?;
    }
    if let Some(path) = options.gradient {
        let values: Vec<f32> = serde_json::from_reader(input(path)?)?;
        reference.compare_derivatives(&values)?;
    }
    Ok(())
}

#[test]
fn only_accept_compatible_single_update_options() -> Result<()> {
    let args = |s: &str| s.split_whitespace().map(str::to_owned).collect::<Vec<_>>();
    for bad in [
        "--math fma",
        "--packed --packed",
        "--first a --first b",
        "--target-temperature nan",
        "--root-value-epsilon 1.2",
        "--target-optimality 0.5",
        "--gradient",
        "--near-gates 0",
        "--flip 0 1 2 3 --flip 0 1 2 3",
        "--near-gates 2 --near-gates 3",
        "--cosine 20 0.0001",
        "--warmup 1",
    ] {
        assert!(Options::parse(&args(bad)).is_err(), "{bad}");
    }
    let argv = args(
        "--first a --packed --target-temperature 0.55 --gradient g --root-value-weight 0.25 --root-value-epsilon 0.6 --target-optimality 0.25",
    );
    let options = Options::parse(&argv)?;
    let single = args("--root-value-epsilon 0.2");
    let objective = Options::parse(&single)?.objective;
    assert_eq!(objective.weight, None);
    assert!(objective.root_label.is_some());
    assert_eq!(options.objective.weight, Some(0.25));
    assert_eq!(options.gradient, Some("g"));
    assert!(options.packed);
    Ok(())
}

#[test]
fn nearest_influential_gates_keep_their_order_across_ties() {
    let mut probe = Probe {
        limit: 3,
        ..Probe::default()
    };
    let gate = |sample| Gate {
        sample,
        layer: 0,
        cell: 0,
        channel: 0,
    };
    for (i, (x, upstream)) in [
        (0., 1.),
        (0.1, 0.),
        (-0.5, 2.),
        (0.3, 3.),
        (-0.2, 4.),
        (-0.3, 5.),
        (0.3, 6.),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(probe.derivative(gate(i), x, upstream), x > 0.);
    }
    assert_eq!(probe.nearest, Some((gate(1), 0.1)));
    assert_eq!(
        probe.candidates,
        [(gate(4), -0.2, 4.), (gate(3), 0.3, 3.), (gate(5), -0.3, 5.)]
    );
}

#[test]
fn several_switches_do_not_change_an_unrelated_gate() -> Result<()> {
    let args = "--flip 0 1 2 3 --flip 1 1 2 3"
        .split_whitespace()
        .map(str::to_owned)
        .collect::<Vec<_>>();
    let opts = Options::parse(&args)?;
    let mut probe = Probe {
        flips: opts.flips.into_iter().map(|g| (g, None)).collect(),
        ..Probe::default()
    };
    let gate = |sample| Gate {
        sample,
        layer: 1,
        cell: 2,
        channel: 3,
    };
    assert!(probe.derivative(gate(1), -0.2, 1.));
    assert!(probe.derivative(gate(2), 0.9, 1.));
    assert!(!probe.derivative(gate(0), 0.3, 1.));
    assert_eq!(probe.flips, [(gate(0), Some(0.3)), (gate(1), Some(-0.2))]);
    Ok(())
}
