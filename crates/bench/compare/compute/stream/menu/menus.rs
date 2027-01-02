// Appended to the private sampler. Only successor actions may change.
impl Problem {
    #[cfg(test)]
    pub(crate) fn explore(late: bool, t: usize, ticket: usize) -> bool {
        if late {
            t % 768 >= 384 && ticket < 2
        } else {
            ticket == 0
        }
    }

    pub fn rows(&self) -> Result<Vec<Row<&[f32], ()>>> {
        let mut rows = self.complete_rows()?;
        let Some(prefix) = self.prefix else {
            return Ok(rows);
        };
        let mut seen = vec![0_u8; self.legal.len()];
        let mut trace = Vec::with_capacity(rows.len() * 12);
        let mut trace_ns = 0;
        for (samples, batch) in self
            .samples
            .chunks(self.spec.batch)
            .zip(rows.chunks_mut(self.spec.batch))
        {
            if samples.len() != self.live.len() || samples.len() != batch.len() {
                return Err("incomplete training sweep".into());
            }
            for (t, &s) in samples.iter().zip(&self.live) {
                if s != t.state || t.action >= 8 {
                    return Err("invalid training order".into());
                }
                if prefix {
                    *seen.get_mut(s).ok_or("missing live state")? |= 1 << t.action;
                }
            }
            if prefix {
                for (t, row) in samples.iter().zip(batch.iter_mut()) {
                    let menu = &mut row.next.observation.actions;
                    let mask = *seen.get(t.next).ok_or("missing successor")?;
                    menu.retain(|a| mask & (1 << a) != 0);
                }
            }
            let clock = std::time::Instant::now();
            for (t, row) in samples.iter().zip(batch) {
                let actions = &row.next.observation.actions;
                let legal = self.legal.get(t.next).ok_or("missing legal menu")?;
                let used = actions.iter().fold(0_u8, |v, &a| v | (1 << a));
                if actions.is_empty() != legal.is_empty()
                    || !actions
                        .iter()
                        .eq(legal.iter().filter(|&&a| used & (1 << a) != 0))
                    || self.legal.get(t.state) != Some(&row.observation.actions)
                {
                    return Err("invalid replay menu".into());
                }
                trace.extend([t.state as u8, row.action as u8, t.next as u8, used]);
                trace.extend((row.next.reward as f32).to_le_bytes());
                trace.extend((row.next.discount as f32).to_le_bytes());
            }
            trace_ns += clock.elapsed().as_nanos() as u64;
        }
        self.trace.replace((trace, trace_ns));
        Ok(rows)
    }

    #[cfg(test)]
    pub(crate) fn take_trace(&self) -> (Vec<u8>, u64) {
        self.trace.take()
    }
}
