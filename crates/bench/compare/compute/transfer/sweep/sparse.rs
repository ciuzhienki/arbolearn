// Included in the private copy of the lookahead module.

#[derive(Default)]
pub(crate) struct Work {
    pub(crate) dense: usize,
    pub(crate) active: usize,
    pub(crate) parents: usize,
    pub(crate) scratch: usize,
    pub(crate) packed: usize,
}

impl Work {
    fn memory(&mut self, graph: Option<&Vec<Vec<usize>>>, slots: usize, flags: usize) {
        self.scratch = slots * size_of::<usize>() + flags * size_of::<bool>();
        let Some(graph) = graph else { return };
        self.parents = graph.capacity() * size_of::<Vec<usize>>()
            + graph
                .iter()
                .map(|v| v.capacity() * size_of::<usize>())
                .sum::<usize>();
        // Check an uncompressed, portable representation outside the measurement.
        let mut bytes = Vec::new();
        let mut offset = 0_u64;
        bytes.extend(offset.to_le_bytes());
        for list in graph {
            offset += list.len() as u64;
            bytes.extend(offset.to_le_bytes());
        }
        for &s in graph.iter().flatten() {
            bytes.extend((s as u64).to_le_bytes());
        }
        let read =
            |i: usize| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()) as usize;
        for (s, list) in graph.iter().enumerate() {
            assert!(
                (read(s)..read(s + 1))
                    .map(|j| read(graph.len() + 1 + j))
                    .eq(list.iter().copied())
            );
        }
        self.packed = bytes.len();
    }
}

impl Mdp {
    pub(crate) fn sparse<const COUNT: bool>(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<(Solution, Work), Error> {
        let mut sweep = Sweep::new(self, Rule::Argmax)?;
        sweep.choices.resize(self.states(), None);
        let (result, work) = sweep.screen::<COUNT>(gamma, tolerance, limit)?;
        Ok((
            Solution {
                values: result.policy.source.values,
                actions: sweep.choices,
                sweeps: result.sweeps,
                residual: result.residual,
            },
            work,
        ))
    }

    pub(crate) fn screen_rule<R: DecisionRule<View, usize> + Clone>(
        &self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
        rule: R,
    ) -> Result<Iteration<R>, Error> {
        Sweep::new(self, rule)?
            .screen::<false>(gamma, tolerance, limit)
            .map(|p| p.0)
    }
}

impl<R: DecisionRule<View, usize> + Clone> Sweep<'_, R> {
    fn screen<const COUNT: bool>(
        &mut self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<(Iteration<R>, Work), Error> {
        Self::validate(gamma, tolerance, limit)?;
        let mut values = vec![0.; self.model.states()];
        let mut next = values.clone();
        let mut work = Work::default();
        let mut graph = None;
        let mut active = Vec::<usize>::new();
        let mut marked = Vec::<bool>::new();
        let mut changed = Vec::new();
        let mut live = None;
        let mut dense = true;
        let mut sweeps = 0;
        loop {
            changed.clear();
            let residual = if dense {
                if COUNT {
                    work.dense += 1;
                }
                self.apply(&values, gamma, &mut next)?
            } else {
                if COUNT {
                    work.active += active.len();
                }
                let mut residual = 0_f64;
                for &s in &active {
                    marked[s] = false;
                    let q = self.backup(s, &values, gamma)?;
                    residual = residual.max((q - values[s]).abs());
                    if q.to_bits() != values[s].to_bits() {
                        next[s] = q;
                        changed.push(s);
                    }
                }
                residual
            };
            if sweeps == limit || residual <= tolerance {
                if COUNT {
                    work.memory(
                        graph.as_ref(),
                        active.capacity() + changed.capacity(),
                        marked.capacity(),
                    );
                }
                let policy = self.model.policy(gamma, self.readout.clone(), values);
                return Ok((
                    Iteration {
                        policy,
                        sweeps,
                        residual,
                    },
                    work,
                ));
            }
            sweeps += 1;
            if dense {
                std::mem::swap(&mut values, &mut next);
                if graph.is_none() && sweeps == limit {
                    continue;
                }
                for (s, (&new, &old)) in values.iter().zip(&next).enumerate() {
                    if new.to_bits() != old.to_bits() {
                        changed.push(s);
                    }
                }
            } else {
                // No row can observe a peer from this same sweep. Stale scratch entries are never read.
                for &s in &changed {
                    values[s] = next[s];
                }
            }
            let live = *live.get_or_insert_with(|| {
                self.model
                    .rows
                    .iter()
                    .filter(|r| !r.legal.is_empty())
                    .count()
            });
            dense = changed.len() == live;
            if dense {
                continue;
            }
            let incoming = graph.get_or_insert_with(|| self.model.predecessors(gamma));
            dense = changed.iter().map(|&s| incoming[s].len()).sum::<usize>() >= live;
            if dense {
                continue;
            }
            if marked.is_empty() {
                marked.resize(values.len(), false);
            }
            active.clear();
            for &s in &changed {
                for &parent in &incoming[s] {
                    if !std::mem::replace(&mut marked[parent], true) {
                        active.push(parent);
                    }
                }
            }
            active.sort_unstable();
        }
    }
}
