//! Restore is atomic even for older checkpoints with finite losses.
use super::*;
use crate::{Dqn, DqnConfig, Mlp, default_device};
use arbolearn::rl::{Discrete, Step, Transition};

#[test]
fn missing_checkpoint_returns_an_error_for_both_sources() {
    let path = std::env::temp_dir()
        .join(format!("arbolearn-missing-{}", std::process::id()))
        .join("checkpoint");
    assert!(!path.exists());
    assert!(matches!(Checkpoint::load(&path), Err(RecordError::Io(_))));
    let bytes = Bytes::from_file(path, 64, 0);
    assert!(matches!(
        Checkpoint::from_bytes(bytes),
        Err(RecordError::Io(_))
    ));
}

#[test]
fn version_one_learner_names_and_target_rules_round_trip() -> Result<(), RecordError> {
    // A version-one envelope can be read before loading its inner Burn records.
    // Keep these names independent of the writer so renames break this test.
    let read = |name: &str, target: bool, updates: u64| -> Result<Checkpoint, RecordError> {
        let bytes = Bytes::from_bytes_vec(vec![1]);
        let mut parts = vec![blob("weights", &bytes), blob("adam", &bytes)];
        if target {
            parts.push(blob("target", &bytes));
        }
        let data = Writer::new(parts)
            .with_metadata("format", "mcts-burn/1")
            .with_metadata("learner", name)
            .with_scalar("updates", updates.into())
            .into_bytes()?;
        Checkpoint::from_bytes(data)
    };
    for (name, kind) in [
        ("dqn", Kind::Dqn),
        ("ppo", Kind::Ppo),
        ("categorical_ppo", Kind::CategoricalPpo),
        ("policy_value", Kind::PolicyValue),
        ("policy_value_mover", Kind::PolicyValueMover),
        ("latent", Kind::Latent),
        ("supervised", Kind::Supervised),
    ] {
        let target = kind == Kind::Dqn;
        let updates = if target { 7 } else { 0 };
        let record = read(name, target, updates)?;
        assert_eq!(record.spec.kind, kind);
        let reader = Reader::from_bytes(record.to_bytes()?)?;
        assert_eq!(
            reader.metadata().get("learner").map(String::as_str),
            Some(name)
        );
        let loaded = Checkpoint::decode(reader)?;
        assert_eq!(loaded.spec, record.spec);
        assert_eq!(loaded.updates, updates);
        assert_eq!(loaded.target.is_some(), target);
        assert!(read(name, !target, 0).is_err());
        if !target {
            assert!(read(name, false, 1).is_err());
        }
    }
    assert!(read("policy_value_unknown", false, 0).is_err());
    Ok(())
}

fn row(input: f32, action: usize, reward: f64) -> crate::dqn::Row<[f32; 1], ()> {
    Transition {
        observation: Discrete::new([input], [0, 1]),
        action,
        info: (),
        next: Step::terminal(Discrete::new([0.], []), reward),
    }
}

fn trained(seed: u64) -> Result<Dqn<Mlp>, crate::Error> {
    let d = default_device();
    let mut learner = Dqn::new(Mlp::new(1, 3, 2, &d, seed)?, &d, DqnConfig::default())?;
    learner.update(&[&row(0.5, 0, 1.)])?;
    Ok(learner)
}

#[test]
fn nonfinite_online_or_frozen_target_cannot_replace_a_live_learner()
-> Result<(), Box<dyn std::error::Error>> {
    use burn::module::{ModuleMapper, Param};
    use burn::tensor::Tensor as Float;

    // Keep the original parameter IDs, shapes and training flags.
    struct BadBias(f32);
    impl ModuleMapper for BadBias {
        fn map_float<const D: usize>(&mut self, param: Param<Float<D>>) -> Param<Float<D>> {
            if D == 1 && param.val().shape().num_elements() == 2 {
                param.map(|bias| bias + self.0)
            } else {
                param
            }
        }
    }

    let d = default_device();
    let make = |seed| Dqn::new(Mlp::new(1, 3, 2, &d, seed)?, &d, DqnConfig::default());
    let source = make(17)?;
    let clean = source.checkpoint()?;
    let mut learner = trained(42)?;
    let online = learner.model().export()?;
    let target = learner.target().export()?;
    for section in ["online", "target"] {
        let mut bad = clean.clone();
        if section == "online" {
            bad.weights = weights(&source.model().clone().map(&mut BadBias(f32::INFINITY)))?;
        } else {
            bad.target = Some(weights(
                &source.target().clone().map(&mut BadBias(f32::NAN)),
            )?);
        }
        let loaded = Checkpoint::from_bytes(bad.to_bytes()?)?;
        assert!(matches!(
            learner.restore(&loaded),
            Err(RecordError::Validation(reason)) if reason.contains(section)
        ));
        assert_eq!(learner.updates(), 1);
        assert_eq!(learner.model().export()?, online);
        assert_eq!(learner.target().export()?, target);
    }
    learner.restore(&clean)?;
    assert_eq!(learner.updates(), 0);
    assert_eq!(learner.model().export()?, source.model().export()?);
    Ok(())
}

#[test]
fn duplicate_ids_in_the_target_cannot_replace_a_live_learner()
-> Result<(), Box<dyn std::error::Error>> {
    use burn::module::{ModuleMapper, Param, ParamId};
    use burn::tensor::Tensor as Float;

    #[derive(Default)]
    struct ReuseId(Option<ParamId>);
    impl ModuleMapper for ReuseId {
        fn map_float<const D: usize>(&mut self, mut param: Param<Float<D>>) -> Param<Float<D>> {
            param.id = *self.0.get_or_insert(param.id);
            param
        }
    }

    let source = trained(17)?;
    let mut bad = source.checkpoint()?;
    let aliased = source.target().clone().map(&mut ReuseId::default());
    bad.target = Some(weights(&aliased)?);
    let mut live = trained(42)?;
    let mut control = live.clone();
    assert!(matches!(
        live.restore(&bad),
        Err(RecordError::Validation(_))
    ));
    assert_eq!(live.target().export()?, control.target().export()?);
    assert_eq!(live.model().export()?, control.model().export()?);
    assert_eq!(live.updates(), control.updates());
    let next = row(0.2, 1, -1.);
    assert_eq!(live.update(&[&next])?, control.update(&[&next])?);
    assert_eq!(live.model().export()?, control.model().export()?);
    Ok(())
}

#[derive(Clone)]
struct AdamRecord {
    paths: BTreeMap<String, String>,
    scalars: BTreeMap<String, Scalar>,
    tensors: Vec<Tensor>,
}

impl AdamRecord {
    fn read(bytes: &Bytes) -> Result<Self, RecordError> {
        let reader = Reader::from_bytes(bytes.clone())?;
        Ok(Self {
            paths: reader.metadata().clone(),
            scalars: reader.scalars().clone(),
            tensors: reader.into_tensors()?,
        })
    }

    fn bytes(self) -> Result<Bytes, RecordError> {
        let mut writer = Writer::new(self.tensors);
        for (key, val) in self.paths {
            writer = writer.with_metadata(&key, &val);
        }
        for (key, val) in self.scalars {
            writer = writer.with_scalar(&key, val);
        }
        Ok(writer.into_bytes()?.shared())
    }
}

// A squared gradient could overflow before gradient checks were added.
// A positive infinite second moment leaves a finite weight stuck forever.
fn patch(optimizer: &Bytes, field: &str, value: f32) -> Result<Bytes, RecordError> {
    let mut record = AdamRecord::read(optimizer)?;
    let t = record
        .tensors
        .iter_mut()
        .find(|t| t.name.ends_with(field))
        .ok_or_else(|| invalid("missing moment in fixture"))?;
    assert_eq!(t.dtype, DType::F32);
    let mut bytes = t.to_bytes()?.to_vec();
    bytes[..4].copy_from_slice(&value.to_le_bytes());
    *t = Tensor::new(
        t.name.clone(),
        t.dtype,
        t.shape.clone(),
        t.param_id,
        Bytes::from_bytes_vec(bytes),
    );
    record.bytes()
}

#[test]
fn invalid_moments_do_not_freeze_or_replace_finite_weights()
-> Result<(), Box<dyn std::error::Error>> {
    let mut learner = trained(42)?;
    let clean = learner.checkpoint()?;
    let original = learner.model().export()?;
    for (field, bad) in [
        (".moment_1", f32::NAN),
        (".moment_1", f32::MAX),
        (".moment_2", f32::INFINITY),
        (".moment_2", -0.25),
    ] {
        let mut broken = clean.clone();
        broken.optimizer = patch(&clean.optimizer, field, bad)?;
        assert!(
            matches!(learner.restore(&broken), Err(RecordError::Validation(message)) if message.contains("Adam moment"))
        );
        assert_eq!(learner.updates(), 1);
        assert_eq!(learner.model().export()?, original);
    }
    let mut reference = trained(17)?;
    reference.restore(&clean)?;
    let row = row(3., 1, -1.);
    assert_eq!(learner.update(&[&row])?, reference.update(&[&row])?);
    assert_eq!(learner.model().export()?, reference.model().export()?);
    Ok(())
}

#[test]
fn malformed_adam_records_leave_the_next_update_intact() -> Result<(), Box<dyn std::error::Error>> {
    let row = row(3., 1, -1.);
    // Use a different seed and update count so a partial restore is observable.
    let mut source = trained(17)?;
    source.update(&[&row])?;
    let checkpoint = source.checkpoint()?;
    let record = AdamRecord::read(&checkpoint.optimizer)?;
    let id = record
        .tensors
        .iter()
        .find(|t| t.shape.to_vec() == [3, 2])
        .and_then(|t| t.param_id)
        .ok_or_else(|| invalid("missing output matrix"))?;
    let rank = format!("{id}.__rank");
    let time = format!("{id}.momentum.time");
    assert_eq!(record.scalars.get(&rank), Some(&Scalar::UInt(2)));
    assert_eq!(record.scalars.get(&time), Some(&Scalar::UInt(2)));

    let live = trained(42)?;
    let mut control = live.clone();
    let next = control.update(&[&row])?;
    let reject = |bad: AdamRecord| -> Result<(), Box<dyn std::error::Error>> {
        let mut corrupted = checkpoint.clone();
        corrupted.optimizer = bad.bytes()?;
        let mut learner = live.clone();
        assert!(matches!(
            learner.restore(&corrupted),
            Err(RecordError::Validation(_))
        ));
        assert_eq!(learner.updates(), live.updates());
        assert_eq!(learner.model().export()?, live.model().export()?);
        assert_eq!(learner.target().export()?, live.target().export()?);
        assert_eq!(learner.update(&[&row])?, next);
        assert_eq!(learner.model().export()?, control.model().export()?);
        Ok(())
    };

    // The two moments agree with each other but would broadcast to the parameter.
    let mut small = record.clone();
    for t in small.tensors.iter_mut().filter(|t| t.param_id == Some(id)) {
        assert_eq!(t.dtype, DType::F32);
        *t = Tensor::new(
            t.name.clone(),
            t.dtype,
            [1, 1],
            t.param_id,
            Bytes::from_bytes_vec(vec![0; 4]),
        );
    }
    reject(small)?;

    // Finite f64 values can turn into infinities in an f32 optimizer.
    // The tensors still agree in rank, shape, ID and type with each other.
    let mut wide = record.clone();
    for t in wide.tensors.iter_mut().filter(|t| t.param_id == Some(id)) {
        let bytes = 1e100_f64.to_le_bytes().repeat(t.shape.num_elements());
        *t = Tensor::new(
            t.name.clone(),
            DType::F64,
            t.shape.clone(),
            t.param_id,
            Bytes::from_bytes_vec(bytes),
        );
    }
    reject(wide)?;
    for (key, value) in [
        (&rank, None),
        (&rank, Some(Scalar::UInt(1))),
        (&rank, Some(Scalar::UInt(9))),
        (&time, None),
        (&time, Some(Scalar::UInt(0))),
        (&time, Some(Scalar::UInt(checkpoint.updates + 1))),
        (&time, Some(Scalar::Int(-1))),
        (&time, Some(Scalar::Float(1.5))),
    ] {
        let mut bad = record.clone();
        bad.scalars.remove(key);
        if let Some(value) = value {
            bad.scalars.insert(key.clone(), value);
        }
        reject(bad)?;
    }

    // An update needs at least one model gradient. A new optimizer cannot represent a trained DQN.
    let empty = crate::_adam::optimizer().into_bytes()?.shared();
    reject(AdamRecord::read(&empty)?)?;

    // A parameter that has never received a gradient has no state. A rank
    // alone would still reach Burn's rank dispatch, even without tensors.
    let mut partial = record;
    partial.paths.remove(&id.to_string());
    partial.tensors.retain(|t| t.param_id != Some(id));
    partial.scalars.remove(&time);
    partial.scalars.remove(&rank);
    let mut orphan = partial.clone();
    orphan.scalars.insert(rank, Scalar::UInt(9));
    reject(orphan)?;

    let mut saved = checkpoint;
    saved.optimizer = partial.bytes()?;
    let mut resumed = live;
    resumed.restore(&saved)?;
    assert_eq!(resumed.model().export()?, source.model().export()?);
    resumed.update(&[&row])?;
    let mixed = resumed.checkpoint()?;
    let after = AdamRecord::read(&mixed.optimizer)?;
    assert_eq!(after.scalars.get(&time), Some(&Scalar::UInt(1)));
    assert!(
        after
            .scalars
            .iter()
            .any(|(k, v)| k.ends_with(".time") && *v == Scalar::UInt(3))
    );
    resumed.restore(&mixed)?;
    Ok(())
}

#[test]
fn records_without_trainability_metadata_remain_readable() -> Result<(), Box<dyn std::error::Error>>
{
    let mut original = trained(77)?;
    let mut record = original.checkpoint()?;
    record.trainable = None;
    let mut resumed = trained(23)?;
    resumed.restore(&Checkpoint::from_bytes(record.to_bytes()?)?)?;
    let item = row(0.5, 0, 1.);
    assert_eq!(resumed.update(&[&item])?, original.update(&[&item])?);
    assert_eq!(resumed.model().export()?, original.model().export()?);
    Ok(())
}

#[test]
fn serialized_moments_respect_their_precision_and_sign() -> Result<(), RecordError> {
    use burn::tensor::{bf16, f16};
    let ok = |dtype, field: &str, values: &[u8]| {
        let t = Tensor::new(
            format!("1.momentum.{field}"),
            dtype,
            [1],
            Some(1),
            Bytes::from_bytes_vec(values.to_vec()),
        );
        valid_moment(&t)
    };
    for (dtype, raw) in [
        (DType::F16, f16::from_f32(-1.).to_le_bytes()),
        (DType::BF16, bf16::from_f32(-1.).to_le_bytes()),
    ] {
        assert!(ok(dtype, "moment_1", &raw)?);
        assert!(!ok(dtype, "moment_2", &raw)?);
    }
    assert!(!ok(DType::F16, "moment_1", &f16::NAN.to_le_bytes())?);
    assert!(!ok(DType::BF16, "moment_2", &bf16::INFINITY.to_le_bytes())?);
    let limit = 2f32.powi(65);
    for dtype in [DType::F32, DType::Flex32] {
        assert!(ok(dtype, "moment_1", &limit.next_down().to_le_bytes())?);
        assert!(!ok(dtype, "moment_1", &limit.to_le_bytes())?);
        assert!(ok(dtype, "moment_2", &limit.to_le_bytes())?);
    }
    assert!(ok(DType::F64, "moment_1", &(-1e50f64).to_le_bytes())?);
    assert!(!ok(DType::F64, "moment_2", &(-1e-200f64).to_le_bytes())?);
    Ok(())
}
