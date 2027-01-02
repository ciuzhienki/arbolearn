//! Check all enqueues in one service call, without a second GPU reduction.
use super::{Error, Module, ModuleVisitor, Param, Tensor};
use burn_cubecl::tensor::CubeTensor;

#[derive(Default)]
struct Writes {
    values: Vec<CubeTensor>,
    fallback: bool,
}

impl ModuleVisitor for Writes {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        if self.fallback || !param.is_require_grad() {
            return;
        }
        let value = param.val().without_autodiff();
        if value.shape().num_elements() == 0 {
            return;
        }
        match crate::_cube::raw(&value) {
            Some(tensor) => self.values.push(tensor),
            None => self.fallback = true,
        }
    }
}

// A fused Adam invocation writes one parameter and both moments. Burn's
// ordinary Adam reads the new moments to construct the new parameter.
// In either case a failed input prevents publication of that parameter.
pub(super) fn check(model: &impl Module) -> Option<Result<(), Error>> {
    let mut writes = Writes::default();
    model.visit(&mut writes);
    let first = writes.values.first()?;
    if writes.fallback
        || writes
            .values
            .iter()
            .any(|x| x.handle.service != first.handle.service)
    {
        return None;
    }
    Some(
        first
            .client
            .check(writes.values.iter().map(|value| &value.handle))
            .map_err(|_| Error::Output),
    )
}
