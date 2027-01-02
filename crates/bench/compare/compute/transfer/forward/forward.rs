// Inserted into the isolated lookahead module alongside the shared measurement adapters.

#[derive(Default)]
pub(crate) struct Work {
    pub(crate) dense: usize,
    pub(crate) active: usize,
    pub(crate) probes: usize,
    pub(crate) scratch: usize,
    pub(crate) checked: usize,
}

impl<R: DecisionRule<View, usize> + Clone> Sweep<'_, R> {
    fn screen<const COUNT: bool>(
        &mut self,
        gamma: f64,
        tolerance: f64,
        limit: usize,
    ) -> Result<(Iteration<R>, Work), Error> {
        let mut work = Work::default();
        if limit == 1 {
            let result = self.solve(gamma, tolerance, limit)?;
            work.dense = result.sweeps + 1;
            return Ok((result, work));
        }
        Self::validate(gamma, tolerance, limit)?;
        let mut values = vec![0.; self.model.states()];
        let mut next = values.clone();
        let mut changed = vec![false; values.len()];
        let live = self
            .model
            .rows
            .iter()
            .filter(|r| !r.legal.is_empty())
            .count();
        let mut dense = true;
        let mut sweeps = 0;
        loop {
            let residual = if dense {
                if COUNT {
                    work.dense += 1;
                }
                self.apply(&values, gamma, &mut next)?
            } else {
                if COUNT {
                    work.checked += values.len();
                }
                let mut residual = 0_f64;
                for (s, (v, &old)) in next.iter_mut().zip(&values).enumerate() {
                    let row = &self.model.rows[s];
                    // Follow losing actions too. A tie can change the winner at a fixed value.
                    let hit = row.legal.iter().any(|&a| {
                        row.actions[a].iter().any(|b| {
                            if COUNT {
                                work.probes += 1;
                            }
                            changed[b.next]
                        })
                    });
                    if hit {
                        if COUNT {
                            work.active += 1;
                        }
                        *v = self.backup(s, &values, gamma)?;
                        residual = residual.max((*v - old).abs());
                    } else {
                        *v = old;
                    }
                }
                residual
            };
            if sweeps == limit || residual <= tolerance {
                if COUNT {
                    work.scratch = changed.capacity() * size_of::<bool>();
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
            // Only accepted sweeps replace the flags. Every read above sees the same mask.
            let mut count = 0;
            for ((flag, x), y) in changed.iter_mut().zip(&values).zip(&next) {
                *flag = x.to_bits() != y.to_bits();
                count += usize::from(*flag);
            }
            dense = count == live;
            std::mem::swap(&mut values, &mut next);
            sweeps += 1;
        }
    }
}
