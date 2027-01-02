//! Separate the value of new evidence from realized changes in play.
//! The posterior conditions on the root being a win. A child loss
//! means a winning move for the current actor.
use super::*;

#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct Choice {
    pub action: u8,
    pub signals: [Message; N],
}

#[derive(Default)]
pub(super) struct Totals {
    switches: u32,
    expected: [f64; 3],
    realized: [u32; 3],
}

impl Choice {
    // P(evidence, all specified wins, all specified losses | root win).
    // Condition on one particular move or an ordered pair. The remaining
    // winning subset is uniform on the other moves given its size.
    fn event(self, model: &Readout, good: Option<u8>, bad: Option<u8>) -> f64 {
        let mut rest = [Message::UNSEEN; N];
        let mut slots = rest.iter_mut();
        let mut observed = 0.;
        for (i, x) in (0..WIDTH).zip(self.signals) {
            if Some(i) == good {
                observed += x.loss;
            } else if Some(i) == bad {
                observed += x.win;
            } else if let Some(slot) = slots.next() {
                *slot = x;
            }
        }
        let count = N - slots.len();
        let others = means(count, rest.into_iter().take(count));
        let mut total = NEG;
        let skip = usize::from(good.is_none());
        for ((k, mass), mean) in (1..=N)
            .zip(model.log_mass)
            .zip(others.into_iter().skip(skip))
        {
            let mut joint = observed + mass;
            // P(good | k) = k/N. Given that good is a win, the specific
            // other move is a loss with probability (N-k)/(N-1).
            if good.is_some() {
                joint += (k as f64 / N as f64).ln();
            }
            if bad.is_some() {
                joint += ((N - k) as f64 / (N - usize::from(good.is_some())) as f64).ln();
            }
            total = merge(total, joint + mean);
        }
        total
    }

    fn forecast(self, model: &Readout, last: Option<u8>) -> Result<[f64; 3]> {
        let normalizer = self.event(model, None, None);
        if !normalizer.is_finite() {
            return Err("no feasible root assignment".into());
        }
        let p = |good, bad| {
            (self.event(model, Some(good), bad) - normalizer)
                .exp()
                .min(1.)
        };
        let win = p(self.action, None);
        let Some(old) = last.filter(|&a| a != self.action) else {
            return Ok([win, 0., 0.]);
        };
        Ok([win, p(self.action, Some(old)), p(old, Some(self.action))])
    }
}

impl Totals {
    pub(super) fn record(
        &mut self,
        model: &Readout,
        choice: Choice,
        last: Option<u8>,
        root: Position,
    ) -> Result<bool> {
        let expected = choice.forecast(model, last)?;
        for (x, p) in self.expected.iter_mut().zip(expected) {
            *x += p;
        }
        // Only the final grading step can see the solution.
        let hit = preserves(root, choice.action);
        let previous = last.map(|a| preserves(root, a));
        let actual = [
            hit,
            hit && previous == Some(false),
            !hit && previous == Some(true),
        ];
        for (x, outcome) in self.realized.iter_mut().zip(actual) {
            *x += u32::from(outcome);
        }
        self.switches += u32::from(last.is_some_and(|a| a != choice.action));
        Ok(hit)
    }

    pub(super) fn report(&self, name: &str, budget: u32, method: &str) {
        let [hit, gain, loss] = self.expected;
        let [wins, saved, spoiled] = self.realized;
        let switched = self.switches;
        println!(
            "forecast {name} {budget} {method} {switched} {hit:.8} {gain:.8} {loss:.8} {wins} {saved} {spoiled}"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fixture(mixed: bool) -> Readout {
        Readout {
            positive: [0.2, 0.8],
            log_mass: if mixed {
                [0.05, 0.15, 0.3, 0.5].map(f64::ln)
            } else {
                [0., NEG, NEG, NEG]
            },
        }
    }

    #[test]
    fn swap_forecasts_match_enumerating_the_full_assignment() -> Result<()> {
        let signals = [0.07, 0.39, 0.99, 0.6].map(|p: f64| Message {
            loss: p.ln(),
            win: (-p).ln_1p(),
        });
        let choose = Choice { action: 2, signals };
        for model in [fixture(true), fixture(false)] {
            for last in 0..WIDTH {
                let mut z = 0.;
                let mut actual = [0.; 3];
                for subset in 1..1_u32 << N {
                    let k = subset.count_ones() as usize;
                    let mass = model.log_mass[k - 1].exp() / [4., 6., 4., 1.][k - 1];
                    let kept = |i: u8| subset & (1 << i) != 0;
                    let likelihood = (0..WIDTH).zip(signals).fold(mass, |v, (i, x)| {
                        v * if kept(i) { x.loss.exp() } else { x.win.exp() }
                    });
                    let new = kept(choose.action);
                    let old = kept(last);
                    z += likelihood;
                    for (x, include) in actual.iter_mut().zip([new, new && !old, old && !new]) {
                        *x += if include { likelihood } else { 0. };
                    }
                }
                let forecast = choose.forecast(&model, Some(last))?;
                assert!(forecast[1] >= forecast[2]);
                for (p, w) in forecast.into_iter().zip(actual) {
                    assert!((p - w / z).abs() < 1e-14);
                }
            }
        }
        Ok(())
    }

    #[test]
    fn ties_proofs_and_impossible_reports() -> Result<()> {
        let model = fixture(false);
        let mut choice = Choice {
            action: 0,
            signals: [Message::UNSEEN; N],
        };
        for p in choice.forecast(&model, Some(1))? {
            assert!((p - 0.25).abs() < 1e-15);
        }
        choice.signals[0] = Message::certain(false);
        assert_eq!(choice.forecast(&model, Some(1))?, [1., 1., 0.]);
        assert_eq!(choice.forecast(&model, Some(0))?, [1., 0., 0.]);
        choice.signals[1] = Message::certain(false);
        assert!(choice.forecast(&model, None).is_err());
        Ok(())
    }
}
