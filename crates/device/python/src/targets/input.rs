//! Read Python buffer views while attached, then hand off owned snapshots.

use super::*;
use pyo3::buffer::ReadOnlyCell;

pub(super) struct Source<'a> {
    pub actions: usize,
    pub scores: &'a [ReadOnlyCell<f64>],
    pub counts: Option<&'a [ReadOnlyCell<u32>]>,
    pub pair: Option<(&'a [ReadOnlyCell<f64>], bool)>,
    pub flags: Option<&'a [ReadOnlyCell<u8>]>,
}

impl<'a> Source<'a> {
    // Keep Python attached while copying writable buffers through cells.
    // Only validated, owned snapshots may cross the detach boundary.
    pub(super) fn view(
        py: Python<'a>,
        actions: usize,
        scores: &'a PyBuffer<f64>,
        visits: Option<&'a PyBuffer<u32>>,
        mask: Option<&'a PyBuffer<u8>>,
        critic: Option<&'a PyBuffer<f64>>,
        keep_selector: bool,
    ) -> PyResult<Option<Self>> {
        let Some(scores) = scores.as_slice(py) else {
            return Ok(None);
        };
        let counts = visits.and_then(|v| v.as_slice(py));
        let pair = critic
            .and_then(|q| q.as_slice(py))
            .map(|q| (q, keep_selector));
        if counts.is_some() != visits.is_some() || pair.is_some() != critic.is_some() {
            return Ok(None);
        }
        let flags = mask
            .map(|m| {
                m.as_slice(py)
                    .ok_or_else(|| super::error(Error::Dimensions))
            })
            .transpose()?;
        let slots = scores.len();
        if actions == 0
            || slots == 0
            || !slots.is_multiple_of(actions)
            || counts.is_some_and(|n| n.len() != slots)
            || pair.is_some_and(|(q, _)| q.len() != slots)
            || flags.is_some_and(|m| m.len() != slots)
        {
            return Err(error(Error::Dimensions));
        }
        Ok(Some(Self {
            actions,
            scores,
            counts,
            pair,
            flags,
        }))
    }
}
pub(super) fn uses_selector(request: Option<Rule>) -> bool {
    !matches!(request, Some(Rule::Visits | Rule::EpsilonGreedy(1.)))
}

impl NativeRootBatch {
    pub(super) fn snapshot(
        py: Python<'_>,
        inputs: Inputs,
        request: Option<Rule>,
    ) -> PyResult<Self> {
        let (actions, scores, visits, mask, cuda, critic) = inputs;
        validate_backend(1, cuda)?;
        let keep_selector = uses_selector(request);
        let counted = visits.is_some();
        // Own one typed copy before releasing the interpreter. The original array may be writable, non-native or unaligned. The Python wrapper normalizes format and alignment before this call.
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda
            && let Some(source) = Source::view(
                py,
                actions,
                &scores,
                visits.as_ref(),
                mask.as_ref(),
                critic.as_ref(),
                keep_selector,
            )?
        {
            let batch = source
                .upload(py, device)
                .map_err(|cause| error(source.first_error(request, cause)))?;
            return Ok(Self::cuda(batch, counted));
        }
        let flags = mask
            .map(|m| {
                // A NumPy boolean can be a view over arbitrary nonzero bytes.
                let raw = m.as_slice(py).ok_or_else(|| error(Error::Dimensions))?;
                Ok::<_, PyErr>(raw.iter().map(|x| x.get() != 0).collect::<Vec<_>>())
            })
            .transpose()?;
        let (scores, critic) = if !keep_selector
            && let Some(x) = scores.as_slice(py)
            && let Some(y) = critic.as_ref().and_then(|q| q.as_slice(py))
        {
            let mut data = Vec::with_capacity(x.len());
            stream::copy_payoffs(&mut data, x, y).map_err(error)?;
            (data, None)
        } else {
            (
                scores.to_vec(py)?,
                critic.map(|c| c.to_vec(py)).transpose()?,
            )
        };
        let visits = visits.map(|v| v.to_vec(py)).transpose()?;
        #[cfg(feature = "cuda")]
        if let Some(device) = cuda {
            let batch = py
                .detach(move || match critic {
                    Some(q) => arbolearn_device::cuda::CudaRootBatch::from_owned_pair(
                        actions,
                        scores,
                        q,
                        visits,
                        flags.as_deref(),
                        device,
                    ),
                    None => arbolearn_device::cuda::CudaRootBatch::from_owned_scores(
                        actions,
                        scores,
                        visits,
                        flags.as_deref(),
                        device,
                    ),
                })
                .map_err(error)?;
            return Ok(Self::cuda(batch, counted));
        }
        // A single CPU read checks every column in RootReadout::calculate.
        // Reusable batches must reject corrupt rows at construction, even
        // before the first read and regardless of the eventual rule.
        if request.is_none() {
            py.detach(|| {
                TargetColumns::validate(actions, &scores, flags.as_deref())?;
                if let Some(q) = &critic {
                    if q.len() != scores.len() {
                        return Err(Error::Dimensions);
                    }
                    TargetColumns::validate(actions, q, flags.as_deref())?;
                }
                Ok(())
            })
            .map_err(error)?;
            if visits.as_ref().is_some_and(|ns| ns.len() != scores.len()) {
                return Err(error(Error::Dimensions));
            }
        }
        Ok(Self {
            backend: Backend::Cpu(Cpu {
                actions,
                scores: Arc::new(scores),
                selector_checked: request.is_none(),
                visits,
                mask: flags.map(Arc::new),
                critic: critic.map(Arc::new),
            }),
            counted,
        })
    }
}
