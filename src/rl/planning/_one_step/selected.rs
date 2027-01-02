//! A separate slot list for every observation. Keep the full root inputs.

use super::*;

impl<M, X> OneStep<'_, M, X> {
    /// Evaluate the requested action slots, in request order. Slots index
    /// `observation.actions` **before** exclusions. Each row can ask for a different subset. The model still receives each complete observation.
    ///
    /// Share initial and recurrent calls across rows up to the batch limit.
    /// As with [`Self::values`], use a model that gives the same reply regardless of the other rows when comparing two batches.
    ///
    /// # Errors
    ///
    /// Returns [`PlanError::NoAction`] for an empty row and
    /// [`PlanError::InvalidPolicy`] for an unknown, excluded, or repeated slot before calling the model. Also rejects malformed predictions, invalid observations, and non-finite returns as in [`Self::values`].
    ///
    /// ```
    /// use arbolearn::rl::{Discrete, planning::{ActionValues, OneStep}};
    /// use arbolearn::rng::Rng;
    /// use arbolearn::root::VisitSampler;
    ///
    /// let obs = Discrete::new(0, [2, 7, 5]);
    /// let mut model = ActionValues::new(|_: &i32, a: i32| f64::from(a));
    /// let mut prior: VisitSampler = [1, 3, 2].into_iter().collect();
    /// let mut rng = Rng::new(14);
    /// let plan = prior.posterior(4, 1..=7, &mut rng).unwrap();
    /// let rows = OneStep::new(&mut model).values_at(&[(&obs, plan.slots())])?;
    /// let m: Vec<_> = rows[0].iter().map(|&q| q as u64).collect();
    /// let draws = plan.finish(&m, &mut rng).unwrap();
    /// assert!(draws.iter().all(|&slot| slot < obs.actions.len()));
    /// # Ok::<(), arbolearn::rl::planning::PlanError>(())
    /// ```
    pub fn values_at<S, A: Copy + Ord>(
        &mut self,
        requests: &[(&Discrete<S, A>, &[usize])],
    ) -> Result<Vec<Vec<M::Utility>>, PlanError>
    where
        M: Model<S, A>,
        X: AsRef<[A]>,
    {
        if requests.is_empty() {
            return Ok(Vec::new());
        }
        let mut scratch = Vec::new();
        let mut observations = Vec::with_capacity(requests.len());
        let mut slots = 0_usize;
        let exclude = self.exclude.as_ref();
        for &(obs, indices) in requests {
            if indices.is_empty() {
                return Err(PlanError::NoAction);
            }
            if indices.len() > obs.actions.len()
                || indices
                    .iter()
                    .any(|&i| obs.actions.get(i).is_none_or(|a| exclude.contains(a)))
            {
                return Err(PlanError::InvalidPolicy);
            }
            // Check uniqueness without sorting the request or allocating a mask the size of a potentially much larger action space.
            if !indices.is_sorted_by(|x, y| x < y) {
                scratch.clear();
                scratch.extend_from_slice(indices);
                scratch.sort_unstable();
                if !scratch.is_sorted_by(|x, y| x < y) {
                    return Err(PlanError::InvalidPolicy);
                }
            }
            observations.push(obs);
            slots = slots.saturating_add(indices.len());
        }
        let mut batch = Inference::new(self.model, &observations, self.limit)?;
        for (obs, root) in observations.iter().zip(&batch.roots) {
            root.check_ordered().map_err(PlanError::Search)?;
            let Prediction::Decision { actions, .. } = root else {
                return Err(PlanError::NoAction);
            };
            check_observed(&obs.actions, actions)?;
        }
        let mut rows: Vec<_> = requests
            .iter()
            .map(|(_, indices)| vec![M::Utility::zero(); indices.len()])
            .collect();
        batch.write(
            self.limit,
            slots,
            requests.iter().map(|&(obs, indices)| {
                indices
                    .iter()
                    .filter_map(move |&i| obs.actions.get(i).copied())
            }),
            rows.iter_mut().flatten(),
            Transition::check_ordered,
        )?;
        Ok(rows)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::Evaluator;
    use crate::rl::planning::{ActionValues, InferenceCounts, Measured, Planner};
    use crate::root::VisitSampler;
    use crate::utility::GeneralSum;

    #[test]
    fn multiple_posteriors_use_full_inputs_and_only_requested_transitions() {
        let a = Discrete::new(30_u32, [4, 8, 0, 2, 7, 6]);
        let b = Discrete::new(10_u32, [8, 7, 1, 4]);
        let mut rng = Rng::new(79);
        let mut prior: VisitSampler = [3, 0, 2, 1, 4, 5].into_iter().collect();
        let first = prior.posterior(9, 1..=20, &mut rng).unwrap();
        let second = [3, 2];
        let expected = first
            .slots()
            .iter()
            .map(|&i| f64::from(a.state + a.actions[i]))
            .collect::<Vec<_>>();
        let size = first.slots().len() + second.len();
        let mut model = Measured::new(ActionValues::new(|s: &u32, a| f64::from(*s + a)));
        for limit in [1, 2, 3, 16] {
            let result = OneStep::new(&mut model)
                .with_batch_limit(limit)
                .values_at(&[(&a, first.slots()), (&b, &second)])
                .unwrap();
            assert_eq!(result[0], expected);
            assert_eq!(result[1], [14., 11.]);
            assert_eq!(
                model.take_counts(),
                InferenceCounts {
                    initial_batches: 2usize.div_ceil(limit),
                    initial_rows: 2,
                    recurrent_batches: size.div_ceil(limit),
                    recurrent_rows: size,
                }
            );
        }
        let replies: Vec<_> = expected.iter().map(|&q| q as u64 - 29).collect();
        let draws = first.finish(&replies, &mut rng).unwrap();
        assert_eq!(draws.len(), 9);
        assert!(draws.into_iter().all(|i| i < 6 && i != 1));
    }

    #[test]
    fn invalid_slot_lists_do_no_model_work() {
        let obs = Discrete::new((), [3, 7, 2, 4]);
        let model = Measured::new(ActionValues::new(|_: &(), _: i32| 1.));
        let mut planner = Planner::new(model, 8);
        planner.spec.exclude = vec![7];
        let mut one = planner.one_step();
        assert!(one.values_at::<(), i32>(&[]).unwrap().is_empty());
        assert_eq!(one.values_at(&[(&obs, &[])]), Err(PlanError::NoAction));
        for bad in [
            &[1][..],
            &[0, 4],
            &[2, 3, 2],
            &[usize::MAX],
            &[0, 2, 2, 3, 0],
        ] {
            assert_eq!(
                one.values_at(&[(&obs, &[0]), (&obs, bad)]),
                Err(PlanError::InvalidPolicy)
            );
        }
        assert_eq!(planner.evaluator.counts(), InferenceCounts::default());
        assert_eq!(
            planner.one_step().values_at(&[(&obs, &[3, 0])]),
            Ok(vec![vec![1., 1.]])
        );
        assert_eq!(planner.spec.exclude, [7]);
    }

    #[derive(Default)]
    struct Handles {
        released: Vec<u8>,
        fail: bool,
    }

    type Pair = GeneralSum<2>;

    impl Model<u8, u8> for Handles {
        type Handle = u8;
        type Utility = Pair;

        fn initial(&mut self, rows: &[&Discrete<u8, u8>], out: &mut Vec<Prediction<u8, u8, Pair>>) {
            for row in rows {
                assert_eq!(row.actions.len(), 3);
                out.push(Prediction::Decision {
                    handle: row.state,
                    player: 1,
                    value: Pair::zero(),
                    actions: vec![4, 3, 2, 1],
                    priors: vec![1.; 4],
                });
            }
        }

        fn release(&mut self, handle: u8) {
            self.released.push(handle);
        }
    }

    impl Evaluator<u8, u8, Pair> for Handles {
        fn evaluate(&mut self, input: &[&Input<u8, u8>], out: &mut Vec<Transition<u8, u8, Pair>>) {
            for i in input {
                let a = f64::from(i.action);
                out.push(Transition {
                    reward: GeneralSum([a, 2.]),
                    discount: 0.25,
                    child: Prediction::Decision {
                        handle: i.parent + i.action,
                        player: 0,
                        value: GeneralSum([-a, a]),
                        actions: vec![2, 1],
                        priors: vec![1., 1.],
                    },
                });
                assert!(!self.fail, "interrupt partial recurrent output");
            }
        }
    }

    #[test]
    fn unrequested_invalid_actions_still_invalidate_the_entire_batch() {
        let mut model = Handles::default();
        let obs = Discrete::new(10, [2, 3, 1]);
        for invalid in [[1, 3, 3], [2, 1, 5]] {
            let bad = Discrete::new(20, invalid);
            let result = OneStep::new(&mut model).values_at(&[(&obs, &[2]), (&bad, &[0])]);
            assert_eq!(result, Err(PlanError::Search(Error::InvalidActions)));
            assert_eq!(std::mem::take(&mut model.released), [10, 20]);
        }
        let result = OneStep::new(&mut model)
            .values_at(&[(&obs, &[1, 2])])
            .unwrap();
        assert_eq!(
            result[0],
            [GeneralSum([2.25, 2.75]), GeneralSum([0.75, 2.25])]
        );
        assert_eq!(std::mem::take(&mut model.released), [13, 11, 10]);

        model.fail = true;
        let caught = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let _result = OneStep::new(&mut model).values_at(&[(&obs, &[1, 2])]);
        }));
        assert!(caught.is_err());
        assert_eq!(model.released, [13, 10]);
    }
}
