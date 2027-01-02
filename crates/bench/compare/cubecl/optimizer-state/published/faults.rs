use super::*;

impl Bank {
    pub(crate) fn copy_from(&self, model: &impl Module, source: &Bank) -> Result<Bank, Error> {
        struct Copy<'a>(Bank, &'a Bank, Result<usize, Error>);
        impl ModuleMapper for Copy<'_> {
            fn map_float<const D: usize>(&mut self, p: Param<Tensor<D>>) -> Param<Tensor<D>> {
                self.2 = self.2.and_then(|i| {
                    let state = self.1.ordered(i, &p).ok_or(Error::Dimensions)?;
                    self.0.replace(&p, state.clone())?;
                    Ok(i + 1)
                });
                p
            }
        }
        let mut copy = Copy(self.clone(), source, Ok(0));
        let _ = model.clone().map(&mut copy);
        if copy.2? != source.order.len() {
            return Err(Error::Dimensions);
        }
        Ok(copy.0)
    }
}
// Deliberately malformed unpublished states. No gets or sets touch the source.
impl Template {
    pub(crate) fn round_trip_empty(&self) -> Result<ModuleOptimizer, crate::RecordError> {
        let bytes = self.empty.into_bytes()?;
        let (rebuilt, watch) = load(
            &self.order,
            &self.device,
            OptimizerRecord::from_bytes(bytes)?,
        );
        let observed = watch
            .0
            .lock()
            .map_err(|_| crate::RecordError::Validation("poisoned collector".into()))?;
        assert_eq!(observed.slots.len(), self.order.len());
        assert!(!observed.failed);
        assert!(rebuilt.to_record().is_empty());
        Ok(rebuilt)
    }

    pub(crate) fn reject_equal_shape_swap(
        &self,
        model: &impl Module,
        bank: &Bank,
    ) -> Result<(), Error> {
        let [first, second, ..] = bank.order.as_slice() else {
            return Err(Error::Dimensions);
        };
        if first.shape != second.shape || first.id == second.id {
            return Err(Error::Dimensions);
        }
        let mut swapped = bank.clone();
        swapped.states.insert(
            first.id,
            bank.states
                .get(&second.id)
                .ok_or(Error::Dimensions)?
                .clone(),
        );
        swapped.states.insert(
            second.id,
            bank.states.get(&first.id).ok_or(Error::Dimensions)?.clone(),
        );
        assert!(matches!(
            self.bind(model, &swapped, usize::MAX),
            Err(Error::Dimensions)
        ));
        Ok(())
    }

    pub(crate) fn check_faults(&self, model: &impl Module, bank: &Bank) -> Result<usize, Error> {
        let mut count = 0;
        let mut reject = |trial: &Bank| {
            assert!(self.bind(model, trial, usize::MAX).is_err());
            count += 1;
        };
        let id = bank
            .order
            .iter()
            .find(|s| s.shape.len() == 1)
            .ok_or(Error::Dimensions)?
            .id;
        let mut trial = bank.clone();
        trial.order.swap(1, 2);
        reject(&trial);
        assert!(matches!(
            bank.copy_from(model, &trial),
            Err(Error::Dimensions)
        ));
        let mut trial = bank.clone();
        trial.states.remove(&id);
        reject(&trial);
        let mut trial = bank.clone();
        trial.clock += 1;
        reject(&trial);
        let mut trial = bank.clone();
        let matrix = bank
            .order
            .iter()
            .find(|s| s.shape.len() == 2)
            .ok_or(Error::Dimensions)?
            .id;
        trial.states.insert(
            id,
            bank.states.get(&matrix).ok_or(Error::Dimensions)?.clone(),
        );
        reject(&trial);
        for variant in 0..5 {
            let mut trial = bank.clone();
            let mut bad = bank
                .states
                .get(&id)
                .ok_or(Error::Dimensions)?
                .downcast_ref::<Saved<1>>()
                .state
                .clone();
            let m = &mut bad.momentum;
            match variant {
                0 => m.time = 0,
                1 => m.time += 1,
                2 => m.moment_1 = Tensor::<1>::zeros([m.moment_1.dims()[0] + 1], &self.device),
                3 => m.max_moment_2 = Some(m.moment_2.clone()),
                _ => (),
            }
            let saved = Saved {
                id: if variant == 4 { matrix } else { id },
                state: bad,
            };
            trial.states.insert(id, DynState::create(saved, 1));
            reject(&trial);
        }
        let mut wrong = self.clone();
        wrong.device = self.device.clone().autodiff();
        assert!(matches!(
            wrong.bind(model, bank, usize::MAX),
            Err(Error::Dimensions)
        ));
        Ok(count + 2)
    }
}
