//! Exercise the public API from outside burn-optim without adding production dependencies.
use burn_core::module::Param;
use burn_core::tensor::{Device, Tensor};
use burn_nn::LinearConfig;
use burn_optim::{
    GradientsParams, ModuleOptimizer, Optimizer, RecordState, StateSink, StateSource,
};

/// Both rank-one and rank-two parameters deliberately use the very same state type.
struct Value(u64);

impl Clone for Value {
    fn clone(&self) -> Self {
        panic!("unexpected concrete state clone")
    }
}

impl RecordState for Value {
    fn state_flatten(&self, _: &str, _: &mut StateSink) {
        panic!("unexpected serialization")
    }

    fn state_unflatten(_: &str, _: &mut StateSource, _: &Device) -> Option<Self> {
        panic!("unexpected deserialization")
    }
}

#[derive(Clone)]
struct Sentinel;

impl Optimizer for Sentinel {
    type State<const D: usize> = Value;

    fn step<const D: usize>(
        &self,
        _: f64,
        tensor: Tensor<D>,
        _: Tensor<D>,
        old: Option<Value>,
    ) -> (Tensor<D>, Option<Value>) {
        assert!(old.is_none());
        (tensor, Some(Value(D as u64)))
    }

    fn to_device<const D: usize>(_: Value, _: &Device) -> Value {
        panic!("unexpected device migration")
    }
}

#[test]
fn public_state_access_never_copies_a_concrete_state_or_calls_record_hooks() {
    let device = Device::default().autodiff();
    let layer = LinearConfig::new(2, 1).init(&device);
    let loss = layer.forward(Tensor::<2>::ones([1, 2], &device)).sum();
    let grads = GradientsParams::from_grads(loss.backward(), &layer);
    let mut optim = ModuleOptimizer::from(Sentinel);
    let layer = optim.step(0.01, layer, grads);
    let weight = &layer.weight;
    let bias = layer.bias.as_ref().unwrap();
    let mut staged = optim.clone();
    let original: &Value = optim.parameter_state(weight).unwrap();
    let shared: &Value = staged.parameter_state(weight).unwrap();
    assert!(std::ptr::eq(original, shared));

    let wrong_rank = Param::initialized(weight.id, Tensor::<1>::zeros([2], &device));
    assert!(staged.parameter_state::<Value, _>(&wrong_rank).is_none());
    assert!(matches!(
        staged.replace_parameter_state(&wrong_rank, Value(7)),
        Err(Value(7))
    ));
    assert!(staged.replace_parameter_state(weight, Value(9)).is_ok());
    assert_eq!(original.0, 2);
    assert_eq!(staged.parameter_state::<Value, _>(weight).unwrap().0, 9);
    assert_eq!(staged.parameter_state::<Value, _>(bias).unwrap().0, 1);
}
