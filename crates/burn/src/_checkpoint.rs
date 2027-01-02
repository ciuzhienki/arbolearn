//! Learner state kept together as named records in a single `Burnpack` container.

use super::Network;
use burn::module::Module;
use burn::optim::ModuleOptimizer;
use burn::store::ModuleRecord;
pub use burn::store::RecordError;
use burn_pack::{Bytes, DType, Reader, Scalar, Tensor, Writer};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

const FORMAT: &str = "mcts-burn/1";

// Every writer and reader uses this one list of stable on-disk names.
// Recognize all kinds even in builds with no search support.
macro_rules! learner_kinds {
    ($($kind:ident => $name:literal),+ $(,)?) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub(crate) enum Kind { $($kind),+ }

        impl Kind {
            fn name(self) -> &'static str {
                match self { $(Self::$kind => $name),+ }
            }

            fn parse(name: &str) -> Result<Self, RecordError> {
                match name {
                    $($name => Ok(Self::$kind),)+
                    _ => Err(invalid("unknown learner")),
                }
            }
        }
    };
}

learner_kinds! {
    Dqn => "dqn",
    Ppo => "ppo",
    CategoricalPpo => "categorical_ppo",
    PolicyValue => "policy_value",
    PolicyValueMover => "policy_value_mover",
    Latent => "latent",
    Supervised => "supervised",
}

impl Kind {
    fn accepts(self, has_target: bool, updates: u64) -> bool {
        match self {
            Self::Dqn => has_target,
            _ => !has_target && updates == 0,
        }
    }
}

/// A snapshot of a learner at an update boundary. Contains the model, Adam state, and any target network and sync counter. The caller owns the environment, feature encoding, replay buffer, and random streams.
///
/// Use checkpoints from a trusted run with the same architecture, feature meanings, frozen parameters, and training configuration. Older records without a trainability mask rely on the restore template to choose which parameters train.
///
/// Burn reconstructs Adam on its default device. Checkpoint creation and restoration reject trained moments outside that device's default floating-point type. Use Burn's module records directly to transfer weights alone.
#[derive(Clone)]
pub struct Checkpoint {
    spec: Spec,
    trainable: Option<String>,
    updates: u64,
    weights: Bytes,
    optimizer: Bytes,
    target: Option<Bytes>,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    kind: Kind,
    settings: BTreeMap<String, Scalar>,
}

impl Spec {
    pub fn new(kind: Kind, model: &impl Network, config: &[(&str, Scalar)]) -> Self {
        let mut result = Self::named(kind, config);
        result
            .settings
            .insert("inputs".to_owned(), model.inputs().into());
        result
            .settings
            .insert("outputs".to_owned(), model.outputs().into());
        for (index, n) in model.layout().into_iter().enumerate() {
            result.setting(format!("layout_{index}"), n);
        }
        result
    }

    pub(crate) fn setting(&mut self, key: String, value: usize) {
        self.settings.insert(key, value.into());
    }

    pub fn named(kind: Kind, config: &[(&str, Scalar)]) -> Self {
        Self {
            kind,
            settings: config.iter().map(|&(k, v)| (k.to_owned(), v)).collect(),
        }
    }
}

pub(crate) struct Restored<M> {
    pub model: M,
    pub optimizer: ModuleOptimizer,
    pub target: Option<M>,
    pub updates: u64,
}

fn invalid(message: &str) -> RecordError {
    RecordError::Validation(message.to_owned())
}

fn blob(name: &str, bytes: &Bytes) -> Tensor {
    Tensor::new(
        name.to_owned(),
        DType::U8,
        [bytes.len()],
        None,
        bytes.clone(),
    )
}

fn weights(model: &impl Module) -> Result<Bytes, RecordError> {
    Ok(model.clone().into_record().into_bytes()?.shared())
}

// Burn restores the parameter IDs from the file but takes gradient flags from
// the template. Compare in module traversal order, independently of those IDs.
fn trainability(model: &impl Module) -> String {
    struct Mask(String);
    impl burn::module::ModuleVisitor for Mask {
        fn visit_float<const D: usize>(
            &mut self,
            param: &burn::module::Param<burn::tensor::Tensor<D>>,
        ) {
            self.0.push(if param.is_require_grad() { '1' } else { '0' });
        }
    }
    let mut mask = Mask(String::new());
    model.visit(&mut mask);
    mask.0
}

fn check_precision(moments: &[Tensor]) -> Result<(), RecordError> {
    if !moments.is_empty() {
        let dtype = DType::from(burn::tensor::Device::default().settings().float_dtype);
        if moments.iter().any(|m| m.dtype != dtype) {
            return Err(invalid("restoring Adam would change the stored precision"));
        }
    }
    Ok(())
}

// Validate the existing little-endian host record before creating device
// state. This works with unaligned slices and adds no copy of a tensor.
fn valid_moment(t: &Tensor) -> Result<bool, RecordError> {
    use burn::tensor::{bf16, f16};

    fn all<const N: usize>(data: &[u8], check: impl Fn([u8; N]) -> bool) -> bool {
        let (values, tail) = data.as_chunks::<N>();
        tail.is_empty() && values.iter().copied().all(check)
    }

    let first = t.name.ends_with(".moment_1");
    let valid = |x: f64| {
        x.is_finite()
            && if first {
                // Keep the bound used by _adam::parameters on resumed f32 steps.
                !matches!(t.dtype, DType::F32 | DType::Flex32) || x.abs() < 2_f64.powi(65)
            } else {
                x >= 0.
            }
    };
    let bytes = t.to_bytes()?;
    Ok(match t.dtype {
        DType::F32 | DType::Flex32 => all(&bytes, |b| valid(f64::from(f32::from_le_bytes(b)))),
        DType::F64 => all(&bytes, |b| valid(f64::from_le_bytes(b))),
        DType::F16 => all(&bytes, |b| valid(f16::from_le_bytes(b).to_f64())),
        DType::BF16 => all(&bytes, |b| valid(bf16::from_le_bytes(b).to_f64())),
        _ => false,
    })
}

// The v1 writer records one rank and clock per Adam pair. Burn dispatches
// on that rank before checking the tensor shapes and can silently skip an
// incomplete pair. Verify the schema against the restored floating-point
// parameters before constructing any optimizer tensors.
fn load_optimizer(
    model: &impl Module,
    bytes: &Bytes,
    dqn_updates: Option<u64>,
) -> Result<ModuleOptimizer, RecordError> {
    use burn::module::{ModuleVisitor, Param};

    struct Saved<'a> {
        tensors: HashMap<&'a str, &'a Tensor>,
        scalars: BTreeMap<String, Scalar>,
        max_time: u64,
        valid: bool,
    }

    impl ModuleVisitor for Saved<'_> {
        fn visit_float<const D: usize>(&mut self, param: &Param<burn::tensor::Tensor<D>>) {
            let id = param.id.val();
            let mut take = |n| {
                self.tensors
                    .remove(format!("{id}.momentum.moment_{n}").as_str())
            };
            let (first, second) = (take(1), take(2));
            if first.is_none() && second.is_none() {
                // An unused head may never have received a gradient.
                return;
            }
            let mut scalar = |field| {
                self.scalars
                    .remove(&format!("{id}.{field}"))
                    .and_then(|v| usize::try_from(v).ok())
            };
            self.valid &= D <= 8
                && scalar("__rank") == Some(D)
                && scalar("momentum.time")
                    .is_some_and(|time| time > 0 && time as u64 <= self.max_time);
            let value = param.val();
            let shape = value.shape();
            self.valid &= matches!((first, second), (Some(a), Some(b))
                if a.param_id == Some(id) && b.param_id == Some(id)
                    && a.shape == shape && b.shape == shape
                    && a.dtype == b.dtype && a.dtype == value.dtype());
        }
    }

    let reader = Reader::from_bytes(bytes.clone())?;
    let scalars = reader.scalars().clone();
    let moments = reader.into_tensors()?;
    // A DQN update requires a model gradient. Per-parameter clocks may lag if a head is unused.
    if moments.is_empty() && dqn_updates.is_some_and(|n| n > 0) {
        return Err(invalid("trained DQN has no Adam state"));
    }
    let mut tensors = HashMap::with_capacity(moments.len());
    for t in &moments {
        if !valid_moment(t)? || tensors.insert(t.name.as_str(), t).is_some() {
            return Err(invalid("invalid Adam moment"));
        }
    }
    let mut saved = Saved {
        tensors,
        scalars,
        max_time: dqn_updates.unwrap_or(u64::MAX),
        valid: true,
    };
    model.visit(&mut saved);
    if !saved.valid || !saved.tensors.is_empty() || !saved.scalars.is_empty() {
        return Err(invalid("Adam state does not match the saved model"));
    }
    let optimizer = crate::_adam::optimizer().from_bytes(bytes.clone())?;
    // Burn 0.22 loads moments on Device::default() with its default
    // precision. Check after materialization so settings are initialized.
    check_precision(&moments)?;
    if optimizer.to_record().len() != moments.len() {
        return Err(invalid("incomplete Adam state"));
    }
    Ok(optimizer)
}

impl Checkpoint {
    pub(crate) fn capture<M: Module>(
        spec: Spec,
        model: &M,
        optimizer: &ModuleOptimizer,
        target: Option<&M>,
        updates: u64,
    ) -> Result<Self, RecordError> {
        if !spec.kind.accepts(target.is_some(), updates) {
            return Err(invalid("inconsistent learner records"));
        }
        // Inspect the encoded tensor descriptors, including only parameters
        // with Adam state. The reader borrows views of the shared byte buffer.
        let optimizer = optimizer.into_bytes()?.shared();
        check_precision(&Reader::from_bytes(optimizer.clone())?.into_tensors()?)?;
        Ok(Self {
            spec,
            trainable: Some(trainability(model)),
            updates,
            weights: weights(model)?,
            optimizer,
            target: target.map(weights).transpose()?,
        })
    }

    fn writer(&self) -> Writer {
        let mut records = vec![
            blob("weights", &self.weights),
            blob("adam", &self.optimizer),
        ];
        if let Some(target) = &self.target {
            records.push(blob("target", target));
        }
        let mut writer = Writer::new(records)
            .with_metadata("format", FORMAT)
            .with_metadata("learner", self.spec.kind.name())
            .with_scalar("updates", self.updates.into());
        if let Some(mask) = &self.trainable {
            writer = writer.with_metadata("trainable", mask);
        }
        for (k, v) in &self.spec.settings {
            writer = writer.with_scalar(k, *v);
        }
        writer
    }

    /// Replace the exact destination after writing the complete checkpoint beside it.
    ///
    /// # Errors
    ///
    /// Reports format and file errors. The parent directory must already exist. If synchronizing the directory fails after replacement, the complete new file may already be visible.
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), RecordError> {
        Ok(self.writer().auto_extension(false).write_to_file(path)?)
    }

    /// Read a complete snapshot from the exact path supplied to [`Self::save`].
    /// The buffer holds the whole file in memory. Replacing or removing the
    /// path after loading leaves the checkpoint and its clones intact.
    ///
    /// # Errors
    ///
    /// Returns a record error for unreadable files or invalid containers. A learner checks compatibility on restore.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, RecordError> {
        use std::io::{self, Read};
        // A file-backed Burnpack view reopens its path when first accessed.
        // Read through one handle so every section belongs to the same save.
        let io = |e: io::Error| RecordError::Io(e.to_string());
        let mut file = std::fs::File::open(path).map_err(io)?;
        let size = file.metadata().map_err(io)?.len();
        if size > burn_pack::MAX_FILE_SIZE {
            return Err(invalid("checkpoint exceeds the Burnpack file size limit"));
        }
        let size = usize::try_from(size).map_err(|_| invalid("checkpoint too large"))?;
        let mut data = Vec::new();
        data.try_reserve_exact(size)
            .map_err(|e| RecordError::Io(e.to_string()))?;
        data.resize(size, 0);
        file.read_exact(&mut data).map_err(io)?;
        Self::from_bytes(Bytes::from_elems(data))
    }

    /// Serialize the same container to memory.
    ///
    /// # Errors
    ///
    /// Reports errors from `Burnpack`.
    pub fn to_bytes(&self) -> Result<Bytes, RecordError> {
        Ok(self.writer().into_bytes()?)
    }

    /// Read a checkpoint from a byte buffer, for instance from an object store.
    ///
    /// # Errors
    ///
    /// Rejects unreadable bytes, an invalid format or an incomplete set of records.
    pub fn from_bytes(bytes: Bytes) -> Result<Self, RecordError> {
        // Read lazy bytes before Burnpack dereferences them.
        bytes
            .read(Default::default())
            .map_err(|e| RecordError::Io(e.to_string()))?;
        Self::decode(Reader::from_bytes(bytes)?)
    }

    fn decode(reader: Reader) -> Result<Self, RecordError> {
        let metadata = reader.metadata();
        if metadata.get("format").map(String::as_str) != Some(FORMAT) {
            return Err(invalid("unknown checkpoint format"));
        }
        let kind = Kind::parse(
            metadata
                .get("learner")
                .ok_or_else(|| invalid("missing learner"))?,
        )?;
        let trainable = metadata.get("trainable").cloned();
        let mut settings = reader.scalars().clone();
        let updates = settings
            .remove("updates")
            .and_then(|n| u64::try_from(n).ok())
            .ok_or_else(|| invalid("missing update count"))?;
        let mut parts = BTreeMap::new();
        for tensor in reader.into_tensors()? {
            let (key, dtype, shape, _, bytes) = tensor.into_parts()?;
            if dtype != DType::U8 || shape.to_vec() != [bytes.len()] {
                return Err(invalid("invalid snapshot section"));
            }
            parts.insert(key, bytes);
        }
        let weights = parts
            .remove("weights")
            .ok_or_else(|| invalid("missing weights"))?;
        let optimizer = parts
            .remove("adam")
            .ok_or_else(|| invalid("missing optimizer"))?;
        let target = parts.remove("target");
        if !parts.is_empty() || !kind.accepts(target.is_some(), updates) {
            return Err(invalid("inconsistent learner records"));
        }
        Ok(Self {
            spec: Spec { kind, settings },
            trainable,
            updates,
            weights,
            optimizer,
            target,
        })
    }

    pub(crate) fn restore<M: Module>(
        &self,
        expected: Spec,
        model: &M,
    ) -> Result<Restored<M>, RecordError> {
        if self.spec != expected {
            return Err(invalid(
                "learner, network dimensions, or training settings differ",
            ));
        }
        if self
            .trainable
            .as_ref()
            .is_some_and(|mask| *mask != trainability(model))
        {
            return Err(invalid("frozen parameters differ from the checkpoint"));
        }
        let online = model
            .clone()
            .try_load_record(ModuleRecord::from_bytes(self.weights.clone())?)?
            .train();
        // Records restore parameter IDs too, independently of the template.
        crate::_network::check_parameters(&online)
            .map_err(|_| invalid("duplicate floating-point parameter ID"))?;
        let target = self
            .target
            .as_ref()
            .map(|bytes| {
                model
                    .valid()
                    .try_load_record(ModuleRecord::from_bytes(bytes.clone())?)
            })
            .transpose()?;
        if let Some(frozen) = &target {
            crate::_network::check_parameters(frozen)
                .map_err(|_| invalid("duplicate target parameter ID"))?;
        }
        let dqn_updates = (self.spec.kind == Kind::Dqn).then_some(self.updates);
        let optimizer = load_optimizer(&online, &self.optimizer, dqn_updates)?;
        // Older runs can have a finite selected-action loss and an overflowing
        // bias in another column. Check both snapshots before publishing either.
        crate::_adam::parameters::validate_all(&online)
            .map_err(|_| invalid("non-finite or unreadable online parameters"))?;
        if let Some(frozen) = &target {
            crate::_adam::parameters::validate_all(frozen)
                .map_err(|_| invalid("non-finite or unreadable target parameters"))?;
        }
        Ok(Restored {
            model: online,
            optimizer,
            target,
            updates: self.updates,
        })
    }
}

#[cfg(test)]
mod tests;
