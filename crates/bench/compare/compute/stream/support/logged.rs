// Append only in the private copy of the training problem.
#[cfg(test)]
impl Problem {
    pub(crate) fn logged(spec: Spec) -> Result<Self> {
        let mut data = Self::new(Spec { steps: 0, ..spec })?;
        if data.live.len() != spec.batch || !data.samples.is_empty() {
            return Err("expected one logged action for each live state".into());
        }
        data.spec = spec;
        let mut behavior = Rng::new(spec.seed + 1_000_000_000_000_000);
        let mut draws = Rng::new(spec.seed + 2_000_000_000_000_000);
        let mut preferences = Rng::new(spec.seed + 3_000_000_000_000_000);
        let mut favorite = Vec::with_capacity(spec.batch);
        for &s in &data.live {
            favorite.push(
                preferences
                    .index(data.legal.get(s).ok_or("unknown live state")?.len())
                    .ok_or("empty state")?,
            );
        }
        data.samples.reserve(spec.steps * spec.batch);
        for _ in 0..spec.steps {
            for (&state, &preferred) in data.live.iter().zip(&favorite) {
                let menu = data.legal.get(state).ok_or("unknown state")?;
                let action = if behavior.index(128) == Some(0) {
                    behavior.index(menu.len()).ok_or("missing action")?
                } else {
                    preferred
                };
                let edges = data
                    .model
                    .outcomes(state, action)
                    .ok_or("missing transitions")?;
                let draw = draws
                    .weighted_index(edges.iter().map(|e| e.probability))
                    .ok_or("missing observation")?;
                let edge = edges.get(draw).ok_or("unknown transition")?;
                let next = edge.next;
                let discount = if data.legal.get(next).ok_or("unknown successor")?.is_empty() {
                    0.
                } else {
                    (spec.gamma * edge.discount) as f32
                };
                // Double DQN ignores the optional externally supplied targets.
                data.samples.push(Sample {
                    state,
                    action,
                    next,
                    reward: edge.reward as f32,
                    discount,
                    target: 0.,
                });
            }
        }
        Ok(data)
    }

    pub(crate) fn evidence(&self) -> impl Iterator<Item = (usize, usize, usize, f32, f32)> + '_ {
        self.samples
            .iter()
            .map(|t| (t.state, t.action, t.next, t.reward, t.discount))
    }
}
