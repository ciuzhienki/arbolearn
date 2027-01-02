//! Match an action across proposal slots. A unique action needs no allocation.
use crate::root::{_binary::average::conditional_mean, _samples::Samples, _selection::SampleMass};
use crate::utility::{ActionEstimate, Utility};

pub(crate) struct Conditional<U> {
    mass: SampleMass,
    first: Option<(f64, u64, U)>,
    rest: Vec<(f64, u64, U)>,
}

impl<U> Default for Conditional<U> {
    fn default() -> Self {
        Self {
            mass: SampleMass::default(),
            first: None,
            rest: Vec::new(),
        }
    }
}

impl<U: Utility> Conditional<U> {
    // Read the complete row, retaining only the matching payoffs. The
    // denominator has to include even those slots whose actions differ.
    pub(crate) fn add(&mut self, p: f64, peak: f64, matched: Option<(u64, U)>) {
        self.mass.add(p, peak, matched.is_some());
        let Some((visits, q)) = matched else { return };
        let slot = (p, visits, q);
        if self.first.is_some() {
            self.rest.push(slot);
        } else {
            self.first = Some(slot);
        }
    }

    pub(crate) fn estimate(self, value: U) -> Option<ActionEstimate<U>> {
        let first = self.first?;
        let probability = self.mass.probability();
        if self.rest.is_empty() {
            return Some(ActionEstimate {
                value,
                probability,
                q: first.2,
            });
        }
        let slots = std::iter::once(first).chain(self.rest.iter().copied());
        let weighted = probability > 0.;
        let mut live = slots
            .clone()
            .filter(|&(p, n, _)| if weighted { p > 0. } else { n > 0 });
        let Some((_, _, baseline)) = live.next() else {
            // Search supplies one completion. Caller-supplied branches can disagree, in which case slot order cannot identify a Q.
            return self
                .rest
                .iter()
                .all(|&(_, _, q)| q == first.2)
                .then_some(ActionEstimate {
                    value,
                    probability,
                    q: first.2,
                });
        };
        let q = U::from_coordinates(|player| {
            let x = baseline.of(player);
            if live.clone().all(|(_, _, y)| y.of(player) == x) {
                return x;
            }
            if weighted {
                conditional_mean(slots.clone().map(|(p, _, q)| (p, q.of(player))))
            } else {
                Samples::counted(slots.clone().map(|(_, n, q)| (n, q.of(player))))
            }
        });
        Some(ActionEstimate {
            value,
            q,
            probability,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::utility::GeneralSum;

    #[test]
    fn probabilities_visits_and_completion_use_the_same_slots_for_every_player() {
        for p in [0., 0.25, f64::from_bits(1)] {
            let mut slots = Conditional::default();
            let peak = 1. - 3. * p;
            slots.add(peak, peak, None);
            for x in [f64::MAX, -f64::MAX, 5.] {
                slots.add(p, peak, Some((1, GeneralSum([x, -x]))));
            }
            let row = slots.estimate(GeneralSum([2., 3.])).unwrap();
            assert_eq!(row.value, GeneralSum([2., 3.]));
            assert_eq!(row.probability, 3. * p);
            assert_eq!(row.q, GeneralSum([5. / 3., -5. / 3.]));
        }
        let mut slots = Conditional::default();
        for _ in 0..3 {
            slots.add(0., 1., Some((0, 9.)));
        }
        assert_eq!(slots.estimate(-2.).unwrap().q, 9.);
    }

    #[test]
    fn nonuniform_weights_are_divided_only_once() {
        let mut slots = Conditional::default();
        for (p, x) in [
            (0.125, 3. * 2_f64.powi(1000)),
            (0.375, -2_f64.powi(1000)),
            (0.375, 7.),
        ] {
            slots.add(p, 0.375, Some((0, x)));
        }
        assert_eq!(slots.estimate(0.).unwrap().q, 3.);
        let tiny = f64::from_bits(1);
        for (x, y) in [
            (0., 0.),
            (tiny, 2. * tiny),
            (2. * tiny, 2. * tiny),
            (1., 1.),
            (1_f64.next_up(), 1_f64.next_up().next_up()),
        ] {
            for sign in [1., -1.] {
                let mut slots = Conditional::default();
                slots.add(0.25, 0.25, Some((1, sign * x)));
                slots.add(0.25, 0.25, Some((1, sign * x.next_up())));
                assert_eq!(slots.estimate(0.).unwrap().q, sign * y);
            }
        }
    }
}
