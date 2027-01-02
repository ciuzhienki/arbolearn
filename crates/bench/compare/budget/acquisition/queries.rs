//! A generative experiment. Keep the sampling law private to the oracle.

use super::{Counts, Mdp, Result, Rng, Scenario};

pub struct Queries<'a> {
    scenario: &'a Scenario,
    seed: u64,
    keys: Vec<(usize, usize)>,
}

impl Scenario {
    // The fourth observation stream. Allocation sees query IDs only.
    pub fn queries(&mut self) -> Result<Queries<'_>> {
        let mut keys = Vec::new();
        if let Some(rates) = &self.rates {
            keys.extend((1..=rates.len()).map(|s| (s, 0)));
        } else {
            for s in 0..self.task.states() {
                for &a in self.task.legal(s).ok_or("missing state")? {
                    keys.push((s, a));
                }
            }
        }
        let seed = self.rng.next_u64();
        Ok(Queries {
            scenario: self,
            seed,
            keys,
        })
    }
}

impl Queries<'_> {
    pub fn keys(&self) -> &[(usize, usize)] {
        &self.keys
    }

    // Every query owns a separate stream, including rows with zero draws.
    // The arms thus share one prefix of observations per query.
    pub fn augment(&self, pilot: &Counts, draws: &[u32]) -> Result<Mdp> {
        if self.keys.len() != draws.len() || self.keys.len() * pilot.per_row as usize != pilot.draws
        {
            return Err("invalid query plan".into());
        }
        let mut root = Rng::new(self.seed);
        let mut frequencies = Vec::with_capacity(pilot.slots.len());
        let mut slots = pilot.slots.clone();
        for (&(s, a), &n) in self.keys.iter().zip(draws) {
            let mut rng = root.fork();
            let total = f64::from(pilot.per_row.checked_add(n).ok_or("too many draws")?);
            let row = slots.get_mut(frequencies.len()..).ok_or("missing row")?;
            if let Some(rates) = &self.scenario.rates {
                let p = rates[s - 1];
                let successes = (0..n).map(|_| u32::from(rng.open01() < p)).sum::<u32>();
                let prior = row.first().ok_or("missing contract")?;
                frequencies.push(f64::from(prior + successes) / total);
                continue;
            }
            let outcomes = self.scenario.task.outcomes(s, a).ok_or("no outcome")?;
            let counts = row.get_mut(..outcomes.len()).ok_or("missing slots")?;
            for _ in 0..n {
                let i = rng
                    .weighted_index(outcomes.iter().map(|b| b.probability))
                    .ok_or("missing draw")?;
                counts[i] += 1;
            }
            frequencies.extend(counts.iter().map(|&value| f64::from(value) / total));
        }
        if frequencies.len() != pilot.slots.len() {
            return Err("unused pilot slots".into());
        }
        self.scenario
            .model_with_frequencies(frequencies.into_iter())
    }
}
