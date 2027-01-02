//! Freeze root policies while retaining a single copy of the scores.

use super::*;

impl Cpu {
    fn prepare(&self, rule: Rule, workers: usize) -> Result<DecisionBatch, Error> {
        let (scores, critic) = self.columns(rule);
        match critic {
            Some(q) => DecisionBatch::from_shared_pair(
                self.actions,
                scores,
                q.clone(),
                self.visits.as_deref(),
                self.mask.clone(),
                rule,
                workers,
            ),
            None => DecisionBatch::from_shared_scores(
                self.actions,
                scores.clone(),
                self.visits.as_deref(),
                self.mask.clone(),
                rule,
                workers,
            ),
        }
    }
}

impl NativeRootBatch {
    pub(super) fn single_policy(
        &self,
        py: Python<'_>,
        use_visits: bool,
        options: Options,
        workers: usize,
    ) -> PyResult<NativeDecisions> {
        let rule = rule(self.counted, use_visits, options)?;
        py.detach(|| match &self.backend {
            Backend::Cpu(cpu) => cpu
                .prepare(rule, workers)
                .map(|data| NativeDecisions::cpu(data, workers)),
            #[cfg(feature = "cuda")]
            Backend::Cuda(device) => {
                if workers != 1 {
                    return Err(Error::Config);
                }
                let mut batch = device
                    .lock()
                    .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
                batch.prepare(rule).map(NativeDecisions::cuda)
            }
        })
        .map_err(error)
    }

    pub(super) fn policies(
        &self,
        py: Python<'_>,
        options: Vec<(bool, Options, usize)>,
    ) -> PyResult<Vec<NativeDecisions>> {
        let &(_, _, workers) = options.first().ok_or_else(|| error(Error::Dimensions))?;
        let rules = options
            .into_iter()
            .map(|(use_visits, options, n)| {
                if n != workers {
                    return Err(error(Error::Config));
                }
                rule(self.counted, use_visits, options)
            })
            .collect::<PyResult<Vec<_>>>()?;
        py.detach(|| match &self.backend {
            Backend::Cpu(cpu) => rules
                .iter()
                .map(|&rule| {
                    cpu.prepare(rule, workers)
                        .map(|data| NativeDecisions::cpu(data, workers))
                })
                .collect::<Result<Vec<_>, Error>>(),
            #[cfg(feature = "cuda")]
            Backend::Cuda(device) => {
                if workers != 1 {
                    return Err(Error::Config);
                }
                let mut batch = device
                    .lock()
                    .map_err(|_| Error::Device("unavailable CUDA workspace".into()))?;
                let results = batch.prepare_many(&rules)?;
                Ok(results.into_iter().map(NativeDecisions::cuda).collect())
            }
        })
        .map_err(error)
    }
}
