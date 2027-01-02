//! Share the online projection between training and selection in a recorded fit.
use super::{
    Batch, BranchRule, Device, Error, Network, PreparedPrior, Readout, Rule, Target, Tensor, count,
    forward,
};

impl Batch {
    // Only fixed recordings own these inputs. Never join rows for a
    // score-independent rule, even if the learner uses Double DQN.
    pub(in crate::dqn) fn joint_rows(&self, device: &Device) -> Result<Option<Tensor<2>>, Error> {
        use crate::_cube::Import;
        use burn::backend::{Cuda, DType};
        let Some(live) = self.successors.as_ref() else {
            return Ok(None);
        };
        let rule = match &live.root {
            Readout::Weighted(rule) => BranchRule::from(*rule),
            Readout::Prior(PreparedPrior::Device(update, _)) => BranchRule::from(*update),
            Readout::Prior(PreparedPrior::Host(_)) => return Ok(None),
        };
        if live.selector != Rule::Double || !rule.uses_scores() || self.actions.current.is_tracked()
        {
            return Ok(None);
        }
        let current = self.actions.current.clone().inner();
        let [n, width] = current.dims();
        let [m, inputs] = live.next.dims();
        let Some(rows) = n.checked_add(m) else {
            return Ok(None);
        };
        if n == 0
            || m == 0
            || width == 0
            || width != inputs
            || !matches!(count::<f32>(rows, width), Ok(len) if len <= u32::MAX as usize / size_of::<f32>())
            || [&current, &live.next]
                .iter()
                .any(|t| t.device() != *device || t.is_autodiff() || t.dtype() != DType::F32)
        {
            return Ok(None);
        }
        // Burn cat uses two slice writes. Check each before the next
        // write-only binding can clear a failure on the whole allocation.
        let mut all = Tensor::<2>::empty([rows, width], (device, DType::F32));
        for (range, part) in [(0..n, current), (n..rows, live.next.clone())] {
            all = all.slice_assign([range, 0..width], part);
            let raw = all
                .clone()
                .try_into_primitive::<Cuda>()
                .map_err(|_| Error::Cuda("projecting the joint batch"))?;
            let raw = Cuda::eager(raw).ok_or(Error::Cuda("reading the joint batch"))?;
            raw.client
                .check([&raw.handle])
                .map_err(|_| Error::Cuda("preparing the joint batch"))?;
        }
        Ok(Some(all))
    }

    pub(in crate::dqn) fn joint_loss(
        &self,
        online: &crate::Mlp,
        target: Target<'_, crate::Mlp>,
        all: &Tensor<2>,
    ) -> Result<Tensor<1>, Error> {
        let [n, _] = self.actions.current.dims();
        if let Target::Independent(frozen) = &target
            && let Some(live) = &self.successors
        {
            // Once recording has used the joined buffer, never mask a
            // partial failure by silently submitting a second forward.
            let (scores, selector) = online.forward_block(all, n).ok_or(Error::Output)?;
            let [m, _] = live.next.dims();
            let width = online.outputs();
            if scores.dims() != [n, width]
                || selector.dims() != [n.checked_add(m).ok_or(Error::Dimensions)?, width]
                || scores.dtype() != burn::backend::DType::F32
                || selector.dtype() != burn::backend::DType::F32
                || !scores.is_tracked()
                || selector.is_autodiff()
            {
                return Err(Error::Output);
            }
            let values = forward(*frozen, live.next.clone())?;
            let targets = live.readout(&self.base, values, || {
                super::super::_root::Selection::suffix(selector, n)
            })?;
            return self.actions.score_loss(scores, targets, None);
        }
        self.loss(online, Some(target), None)
    }
}

#[cfg(all(test, not(feature = "cpu"), not(feature = "fusion")))]
#[test]
fn joint_rows_reject_either_failed_source_without_poisoning_the_next_batch()
-> Result<(), crate::Error> {
    use crate::{
        _cube::Import,
        Device, Error,
        dqn::{_batch::Batch, DqnConfig},
    };
    use arbolearn::{
        rl::{Discrete, Step, Transition},
        root::Rule::Argmax,
    };
    use burn::backend::Cuda;
    use cubecl::{cuda::CudaRuntime, server::ServerError};
    use cubecl_common::device_handle::DeviceHandle;
    use cubecl_environment::{backtrace::BackTrace, stream::StreamId};
    use cubecl_server::{runtime::Runtime, stream::ExecuteScope};

    type Server = <CudaRuntime as Runtime>::Server;
    let d = Device::cuda(0);
    let row = Transition {
        observation: Discrete::new([0.5f32], [0, 1]),
        action: 0,
        info: (),
        next: Step::new(Discrete::new([-0.25f32], [1, 0]), 1.),
    };
    StreamId::allocate().executes(|| {
        let fresh = || Batch::new(&[&row], 1, 2, DqnConfig::default(), Argmax, &d);
        for current in [true, false] {
            let batch = fresh()?;
            let source = if current {
                batch.actions.current.clone().inner()
            } else {
                batch
                    .successors
                    .as_ref()
                    .ok_or(Error::Dimensions)?
                    .next
                    .clone()
            };
            let primitive = source
                .try_into_primitive::<Cuda>()
                .map_err(|_| Error::Output)?;
            let raw = Cuda::eager(primitive).ok_or(Error::Output)?;
            assert!(raw.client.check([&raw.handle]).is_ok());
            let binding = raw.handle.clone().binding();
            DeviceHandle::<Server>::new(binding.service.device).submit(move |server| {
                let _ = ExecuteScope::over(server, binding.stream, vec![binding])
                    .execute(|_| {
                        Err::<(), _>(ServerError::Generic {
                            reason: "injected replay source failure".into(),
                            backtrace: BackTrace::capture(),
                        })
                    })
                    .into_result();
            });
            assert!(raw.client.check([&raw.handle]).is_err());
            assert!(
                matches!(
                    batch.joint_rows(&d),
                    Err(Error::Cuda("preparing the joint batch"))
                ),
                "current={current}"
            );
        }
        // Both failed batches have been dropped. Exercise reuse on the same stream.
        let good = fresh()?.joint_rows(&d)?.ok_or(Error::Output)?;
        assert_eq!(
            good.try_into_vec_as::<f32>().map_err(|_| Error::Output)?,
            [0.5, -0.25]
        );
        Ok(())
    })
}

#[cfg(all(
    test,
    feature = "cube-root",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
#[test]
fn suffix_scores_use_legal_order_and_skip_the_training_prefix() -> Result<(), Error> {
    use crate::_cube::root::first_maximum_at;
    use burn::tensor::{Int, TensorData};
    let d = Device::cuda(0);
    if !crate::_cube::eager_cuda(&d) {
        return Ok(());
    }
    let orders = Tensor::<2, Int>::from_data(TensorData::new(vec![1i32, 0, 0, 1], [2, 2]), &d);
    let online = Tensor::<2>::from_floats([[f32::NAN, 0.], [1., 1.], [2., 1.]], &d);
    let target = Tensor::<2>::from_floats([[3., 7.], [8., 9.]], &d);
    let scores = |start| first_maximum_at(&target, Some(&online), &orders, None, start);
    let y = scores(1).ok_or(Error::Dimensions)?;
    assert_eq!(crate::_network::read(y)?, [7., 8.]);
    for offset in [0, 2, usize::MAX] {
        assert!(scores(offset).is_none());
    }
    assert!(first_maximum_at(&target, None, &orders, None, 1).is_none());
    Ok(())
}
