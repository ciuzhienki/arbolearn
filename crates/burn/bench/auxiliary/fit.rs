//! One label set, one shuffle stream, and matched initial policy weights.

use super::{teacher::Labels, *};
use arbolearn::rl::{BatchPolicy, wrappers::MappedPolicy};
#[path = "collection.rs"]
mod collection;
use arbolearn::{
    learning::{self, EpochOrder, Learner, Standardizer, log_loss},
    root::{Rule, masked_argmax},
    utility::GeneralSum,
};
use arbolearn_burn::{
    Mlp, MlpWeights,
    supervised::{
        Objective::{CrossEntropy, MeanSquaredError},
        Supervised,
    },
};

const HIDDEN: usize = 32;
const EPOCHS: usize = 12;
const RATE: f64 = 0.001;
type Input = [f32; 4];
type Target = (Input, Vec<f32>);

#[derive(Clone, Copy, PartialEq, Debug)]
enum Arm {
    Policy,
    Motion,
    Shuffled,
    Position,
}

fn motion(row: &Row) -> [f64; 2] {
    let [x, y] = row.observation.position;
    let [u, v] = row.next.observation.position;
    [u - x, v - y]
}

struct Example {
    input: Input,
    movement: [f32; 2],
    action: usize,
}

#[derive(Clone, Copy)]
struct Encoder {
    view: View,
    visible: Standardizer<4>,
    changes: Standardizer<2>,
}

impl Encoder {
    fn fit(view: View, train: &[Row]) -> Result<Self> {
        let inputs = train
            .iter()
            .map(|r| view.project(r.observation))
            .collect::<Vec<_>>();
        let deltas = train.iter().map(motion).collect::<Vec<_>>();
        Ok(Self {
            view,
            visible: Standardizer::fit(&inputs)?,
            changes: Standardizer::fit(&deltas)?,
        })
    }

    fn encode(&self, f: Frame) -> Result<Input> {
        Ok(self
            .visible
            .transform(self.view.project(f))?
            .map(|x| x as f32))
    }

    fn examples(&self, data: &[Row], labels: &[usize]) -> Result<Vec<Example>> {
        if data.is_empty() || data.len() != labels.len() {
            return Err("unpaired labels".into());
        }
        data.iter()
            .zip(labels)
            .map(|(row, &action)| {
                Ok(Example {
                    input: self.encode(row.observation)?,
                    movement: self.changes.transform(motion(row))?.map(|x| x as f32),
                    action,
                })
            })
            .collect()
    }
}

impl Arm {
    fn width(self, classes: usize) -> usize {
        classes + if self == Self::Policy { 0 } else { 2 }
    }

    fn targets(self, rows: &[Example], classes: usize, seed: u64) -> Result<Vec<Target>> {
        let mut control = EpochOrder::flat(rows.len())?;
        if self == Self::Shuffled {
            control.shuffle(&mut Rng::new(seed));
        }
        rows.iter()
            .zip(control.order())
            .map(|(ex, &idx)| {
                let mut y = vec![0.; classes];
                *y.get_mut(ex.action).ok_or("invalid class")? = 1.;
                let [x, z, _, _] = ex.input;
                match self {
                    Self::Policy => {}
                    Self::Motion | Self::Shuffled => {
                        y.extend(rows.get(idx).ok_or("invalid row")?.movement)
                    }
                    Self::Position => y.extend([x, z]),
                }
                Ok((ex.input, y))
            })
            .collect()
    }

    fn learner(self, device: &Device, classes: usize, all: &MlpWeights) -> Result<Supervised<Mlp>> {
        let compact;
        let heads = [(classes, CrossEntropy), (2, MeanSquaredError)];
        let (weights, layout) = if self == Self::Policy {
            compact = all.select_outputs(0..classes)?;
            (
                &compact,
                std::slice::from_ref(heads.first().ok_or("missing head")?),
            )
        } else {
            (all, heads.as_slice())
        };
        Ok(Supervised::with_heads(
            Mlp::from_weights(weights, device)?,
            device,
            layout,
            RATE,
        )?)
    }

    fn check(self, learner: &Supervised<Mlp>, classes: usize, rows: &[Example]) -> Result<Value> {
        // Keep the original full prediction batch and score its borrowed rows.
        let model = learner.predictor();
        let predictions = model.predict_batch(rows.iter().map(|r| &r.input))?;
        if predictions.iter().len() != rows.len() {
            return Err("missing prediction".into());
        }
        let mut hits = 0usize;
        let mut logits = Vec::with_capacity(classes);
        let scores = learning::evaluate(
            &model,
            rows.iter().zip(&predictions),
            |_, (ex, scores)| -> Result<_> {
                let (policy, target) = scores.split_at_checked(classes).ok_or("short output")?;
                logits.clear();
                logits.extend(policy.iter().copied().map(f64::from));
                let loss = log_loss(&logits, ex.action)?;
                hits += usize::from(masked_argmax(&logits, None, None)?.0 == ex.action);
                let mse = match (self, target) {
                    (Self::Policy, []) => 0.,
                    (Self::Policy, _) => return Err("unexpected auxiliary head".into()),
                    (_, [a, b]) => {
                        let [x, y] = if self == Self::Position {
                            let [u, v, _, _] = ex.input;
                            [u, v]
                        } else {
                            ex.movement
                        };
                        let dx = f64::from(*a) - f64::from(x);
                        let dy = f64::from(*b) - f64::from(y);
                        (dx * dx + dy * dy) / 2.
                    }
                    _ => return Err("wrong output width".into()),
                };
                Ok(GeneralSum([loss, mse]))
            },
        )?;
        let GeneralSum([ce, mse]) = scores.value;
        Ok(json!({"ce":ce,"correct":hits,"mse":(self!=Self::Policy).then_some(mse)}))
    }
}

struct Fit<'a> {
    device: &'a Device,
    initial: &'a MlpWeights,
    encode: Encoder,
    rows: Vec<Example>,
    diagnostic: Vec<Example>,
}

// Freeze the view with the decision model. Runners retain the observations used by the teacher, including the information hidden from the student.
fn actor(
    net: &Supervised<Mlp>,
    encode: Encoder,
    task: Task,
) -> Result<impl BatchPolicy<Frame, Action = usize, Error: std::fmt::Debug> + use<>> {
    let policy = net.policy(0, Rule::Argmax)?;
    Ok(MappedPolicy::new(policy, move |f: &Frame| {
        encode.encode(*f).map(|x| task.menu(x))
    }))
}

fn optimize(
    net: &mut Supervised<Mlp>,
    data: &[Target],
    seed: u64,
    epochs: usize,
    mut observe: impl FnMut(&Supervised<Mlp>, usize, usize) -> Result<()>,
) -> Result<usize> {
    let mut cursor = EpochOrder::flat(data.len())?
        .cursor(Rng::new(seed))
        .ok_or("empty training set")?;
    let size = NonZeroUsize::new(BATCH).ok_or("empty batch")?;
    let mut rows = Vec::with_capacity(BATCH);
    for epoch in 1..=epochs {
        while cursor.epochs() < u64::try_from(epoch)? {
            cursor.try_step(size, |indices| -> Result<()> {
                rows.clear();
                for &i in indices {
                    rows.push(data.get(i).ok_or("missing row")?);
                }
                if !net.update(&rows)?.is_finite() {
                    return Err("non-finite loss".into());
                }
                Ok(())
            })?;
        }
        observe(net, epoch, usize::try_from(cursor.batches())?)?;
    }
    Ok(usize::try_from(cursor.batches())?)
}

impl<E: Control> Block<E> {
    fn deploy(&self, learner: &Supervised<Mlp>, encode: Encoder, seed: u64) -> Result<Value> {
        let mut policy = actor(learner, encode, self.task)?;
        let report = evaluate_batch(
            || self.env.clone(),
            &mut policy,
            seed,
            STARTS,
            self.task.limit(),
            BATCH,
        )?;
        Ok(score(&report))
    }

    fn train(&self, fit: &Fit<'_>, arm: Arm) -> Result<Vec<Value>> {
        let mut outcomes = Vec::new();
        let classes = self.task.width();
        let mut net = arm.learner(fit.device, classes, fit.initial)?;
        let data = arm.targets(&fit.rows, classes, self.seed + 8)?;
        let mut curve = Vec::new();
        let epochs = EPOCHS * (4 + classes + 2) / (4 + arm.width(classes));
        optimize(
            &mut net,
            &data,
            self.seed + 7,
            epochs,
            |net, epoch, updates| {
                if epoch.is_multiple_of(4) || epoch == epochs {
                    let check = arm.check(net, classes, &fit.diagnostic)?;
                    curve.push(json!({"epoch":epoch,"metrics":check}));
                }
                if epoch == EPOCHS || epoch == epochs {
                    let name = if epoch == EPOCHS {
                        format!("{arm:?}")
                    } else {
                        String::from("Longer")
                    };
                    let work = epoch * data.len() * (4 + arm.width(classes)) * HIDDEN;
                    outcomes.push(json!({"arm":name,"epochs":epoch,"updates":updates,
                    "training_macs":work,"curve":curve,
                    "score":self.deploy(net,fit.encode,self.seed+3)?}));
                }
                Ok(())
            },
        )?;
        Ok(outcomes)
    }

    pub(super) fn fit(
        &self,
        device: &Device,
        view: View,
        data: (&[Row], &[Row]),
        labels: &Labels,
    ) -> Result<Value> {
        let encode = Encoder::fit(view, data.0)?;
        let weights =
            Mlp::new(4, HIDDEN, self.task.width() + 2, device, self.seed + 6)?.export()?;
        let fit = Fit {
            device,
            initial: &weights,
            encode,
            rows: encode.examples(data.0, &labels.train)?,
            diagnostic: encode.examples(data.1, &labels.diagnostic)?,
        };
        let mut arms = Vec::new();
        for arm in [Arm::Policy, Arm::Motion, Arm::Shuffled, Arm::Position] {
            arms.extend(self.train(&fit, arm)?);
        }
        Ok(json!({"view":format!("{view:?}"),"arms":arms}))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn uneven_rows() -> Result<Vec<Example>> {
        let rows = Task::Pendulum.collect(swing(), 334, 33)?;
        let labels: Vec<_> = (0..rows.len()).map(|i| i % 3).collect();
        Encoder::fit(View::History, &rows)?.examples(&rows, &labels)
    }

    #[test]
    fn cursor_matches_full_epoch_shuffles_and_short_final_updates() -> Result<()> {
        let device = default_device();
        let weights = Mlp::new(4, HIDDEN, 5, &device, 67)?.export()?;
        let mut net = Arm::Motion.learner(&device, 3, &weights)?;
        let mut reference = Arm::Motion.learner(&device, 3, &weights)?;
        let data = Arm::Motion.targets(&uneven_rows()?, 3, 0)?;
        let mut order = EpochOrder::flat(data.len())?;
        let mut stream = Rng::new(50);
        let mut observed = Vec::new();
        let steps = optimize(&mut net, &data, 50, 3, |net, epoch, updates| {
            let rows = order
                .shuffle(&mut stream)
                .iter()
                .map(|&i| data.get(i))
                .collect::<Option<Vec<_>>>()
                .ok_or("missing row")?;
            for loss in learning::train_batches(&mut reference, rows, BATCH.try_into()?) {
                assert!(loss?.is_finite());
            }
            assert_eq!(net.model().export()?, reference.model().export()?);
            observed.push((epoch, updates));
            Ok(())
        })?;
        assert_eq!(steps, 6);
        assert_eq!(observed, [(1, 2), (2, 4), (3, 6)]);
        assert!(optimize(&mut net, &[], 50, 3, |_, _, _| Ok(())).is_err());
        assert_eq!(net.model().export()?, reference.model().export()?);
        Ok(())
    }

    #[test]
    fn full_batch_diagnostics_match_sequential_metrics_for_all_controls() -> Result<()> {
        let device = default_device();
        let weights = Mlp::new(4, HIDDEN, 5, &device, 68)?.export()?;
        let rows = uneven_rows()?;
        for arm in [Arm::Policy, Arm::Motion, Arm::Shuffled, Arm::Position] {
            let net = arm.learner(&device, 3, &weights)?;
            assert!(arm.check(&net, 3, &[]).is_err());
            let actual = arm.check(&net, 3, &rows)?;
            let output = net
                .predictor()
                .predict_batch(rows.iter().map(|row| &row.input))?;
            let (mut loss, mut hits, mut error) = (0., 0usize, 0.);
            for (row, scores) in rows.iter().zip(&output) {
                let (policy, tail) = scores.split_at_checked(3).ok_or("short output")?;
                let logits: Vec<_> = policy.iter().copied().map(f64::from).collect();
                loss += log_loss(&logits, row.action)?;
                hits += usize::from(masked_argmax(&logits, None, None)?.0 == row.action);
                let [x, y, _, _] = row.input;
                let truth = if arm == Arm::Position {
                    [x, y]
                } else {
                    row.movement
                };
                for (&value, target) in tail.iter().zip(truth) {
                    error += (f64::from(value) - f64::from(target)).powi(2);
                }
            }
            let n = rows.len() as f64;
            let close = |key: &str, mean: f64| -> Result<()> {
                let value = actual
                    .get(key)
                    .and_then(Value::as_f64)
                    .ok_or("missing metric")?;
                assert!((value - mean).abs() < 1e-12 * (1. + mean));
                Ok(())
            };
            assert_eq!(actual.get("correct"), Some(&json!(hits)));
            close("ce", loss / n)?;
            if arm == Arm::Policy {
                assert_eq!(actual.get("mse"), Some(&Value::Null));
            } else {
                close("mse", error / (2. * n))?;
            }
        }
        Ok(())
    }

    #[test]
    fn the_motion_loss_never_connects_a_final_observation_to_a_reset() -> Result<()> {
        let mut rows = Task::Cart.collect(cart(), 123, 1024)?;
        let (i, last) = rows
            .iter()
            .enumerate()
            .find(|(_, r)| r.next.end.done())
            .ok_or("missing terminal")?;
        let target = motion(last);
        let before = last.next.observation.delta;
        assert_eq!(target, before);
        let next = rows.get_mut(i + 1).ok_or("missing next episode")?;
        assert_eq!(next.observation.delta, [0., 0.]);
        next.observation.position = [f64::MAX; 2];
        assert_eq!(motion(rows.get(i).ok_or("missing terminal")?), target);
        Ok(())
    }

    #[test]
    fn observations_and_teacher_targets_are_fixed_across_controls() -> Result<()> {
        let rows = Task::Pendulum.collect(swing(), 333, 20)?;
        let scale = Encoder::fit(View::Position, &rows)?;
        let labels: Vec<_> = (0..rows.len()).map(|i| i % 3).collect();
        let encoded = scale.examples(&rows, &labels)?;
        let sample = encoded.first().ok_or("missing sample")?;
        let mut frame = rows.first().ok_or("missing observation")?.observation;
        frame.velocity = [2., 3.];
        frame.delta = [4., 5.];
        assert_eq!(sample.input, scale.encode(frame)?);
        let pure = Arm::Policy.targets(&encoded, 3, 4)?;
        let motion = Arm::Motion.targets(&encoded, 3, 4)?;
        let shuffled = Arm::Shuffled.targets(&encoded, 3, 4)?;
        let position = Arm::Position.targets(&encoded, 3, 4)?;
        for targets in [&motion, &shuffled, &position] {
            for ((x, y), (full, joined)) in pure.iter().zip(targets) {
                assert_eq!(x, full);
                assert_eq!(joined.get(..3), Some(y.as_slice()));
            }
        }
        assert_ne!(shuffled, motion);
        let vectors = |rows: &[Target]| -> Vec<Vec<u32>> {
            let mut all: Vec<_> = rows
                .iter()
                .map(|(_, y)| y.iter().skip(3).map(|x| x.to_bits()).collect::<Vec<_>>())
                .collect();
            all.sort_unstable();
            all
        };
        assert_eq!(vectors(&motion), vectors(&shuffled));
        for ((x, y), row) in motion.iter().zip(&encoded) {
            assert_eq!(x, &row.input);
            assert_eq!(y.get(3..), Some(row.movement.as_slice()));
        }
        assert!(scale.examples(&rows, &[]).is_err());
        Ok(())
    }

    #[test]
    fn the_policy_uses_the_same_trunk_and_class_weights() -> Result<()> {
        let device = default_device();
        let all = Mlp::new(4, HIDDEN, 5, &device, 61)?.export()?;
        let pure = Arm::Policy.learner(&device, 3, &all)?;
        let joint = Arm::Motion.learner(&device, 3, &all)?;
        assert_eq!(
            pure.model().export()?,
            joint.model().export()?.select_outputs(0..3)?
        );
        let obs = Discrete::new([0.1, -0.2, 0.4, 0.3], [2, 0, 1]);
        let first = pure.policy(0, Rule::Argmax)?.values(&[&obs])?;
        let second = joint.policy(0, Rule::Argmax)?.values(&[&obs])?;
        for (a, b) in first
            .into_iter()
            .flatten()
            .zip(second.into_iter().flatten())
        {
            assert!((a - b).abs() < 1e-5);
        }
        Ok(())
    }
}
