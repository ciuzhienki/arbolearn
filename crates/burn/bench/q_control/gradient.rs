//! Prepare the public CUDA update once per worker. The closure owns the
//! opaque recording on its original thread across all timed requests.
use super::{Problem, Request, Result, Student, Value};

impl Student {
    pub(super) fn session<'a>(
        &'a self,
        data: &'a Problem,
    ) -> Result<impl FnMut(Request) -> Result<Value> + 'a> {
        #[cfg(all(
            feature = "profile-graph",
            feature = "cube-loss",
            feature = "cube-adam",
            not(feature = "cpu")
        ))]
        let mut recording = if data.spec.engine == super::Engine::Gradient {
            use arbolearn_burn::PrepareCudaUpdate;
            let super::Prepared::Burn { initial, batches } = &self.prepared else {
                return Err("gradient replay requires resident Burn batches".into());
            };
            let example = batches.first().ok_or(arbolearn_burn::Error::EmptyBatch)?;
            // Keep the immutable input schedule outside every timed request.
            // Step replay still submits and synchronizes each batch separately.
            let steps = if data.spec.boundary == super::Boundary::Fit {
                let rate = initial.config().learning_rate;
                batches
                    .iter()
                    .map(|batch| (batch, rate))
                    .collect::<Vec<_>>()
            } else {
                Vec::new()
            };
            Some((initial.prepare_cuda_update(example)?, steps))
        } else {
            None
        };
        Ok(move |request| {
            self.run(data, request, |agent, batches| {
                #[cfg(all(
                    feature = "profile-graph",
                    feature = "cube-loss",
                    feature = "cube-adam",
                    not(feature = "cpu")
                ))]
                if let Some((graph, steps)) = &mut recording {
                    use arbolearn_burn::CudaUpdate;
                    if let Some(width) = data.spec.group_steps {
                        return self.groups(
                            steps.len(),
                            steps.chunks(width.get()),
                            |group, reports| {
                                reports.extend(graph.fit(agent, group)?);
                                Ok(())
                            },
                        );
                    }
                    if data.spec.boundary == super::Boundary::Fit {
                        return Ok(graph.fit(agent, steps)?);
                    }
                    let rate = agent.config().learning_rate;
                    return self.groups(batches.len(), batches, |batch, reports| {
                        reports.push(graph.update(agent, batch, rate)?);
                        Ok(())
                    });
                }
                self.fit(data, agent, batches)
            })
        })
    }
}
