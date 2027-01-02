//! An adapter can reject a valid proposal after its policy has drawn actions.
//! Preserve the caller's action streams until every output has passed validation.

use crate::{rl::BatchInput, rng::Rng};
use std::collections::HashMap;

pub(super) fn scalar<T, E>(
    rng: &mut Rng,
    act: impl FnOnce(&mut Rng) -> Result<T, E>,
) -> Result<T, E> {
    let mut trial = rng.clone();
    let value = act(&mut trial)?;
    *rng = trial;
    Ok(value)
}

pub(super) struct Streams<'a>(&'a [(usize, Rng)]);

impl Streams<'_> {
    pub(super) fn order(&self) -> impl Iterator<Item = usize> {
        self.0.iter().map(|row| row.0)
    }

    #[cold]
    fn restore<O>(&self, inputs: &mut [BatchInput<O>]) {
        if !inputs.iter().map(BatchInput::lane).eq(self.order()) {
            // An invalid inner policy can also reorder the inputs before
            // reporting an error. The caller's lane order can be arbitrary.
            let original: HashMap<_, _> = self
                .order()
                .enumerate()
                .map(|(i, lane)| (lane, i))
                .collect();
            inputs.sort_unstable_by_key(|input| original.get(&input.lane()).copied());
        }
        for (input, (_, rng)) in inputs.iter_mut().zip(self.0) {
            *input.parts().1 = rng.clone();
        }
    }
}

pub(super) fn batch<O, T, E>(
    inputs: &mut [BatchInput<O>],
    act: impl FnOnce(&mut [BatchInput<O>], &Streams<'_>) -> Result<T, E>,
) -> Result<T, E> {
    let save = |input: &mut BatchInput<O>| (input.lane(), input.parts().1.clone());
    // A batch of one is also the ordinary fallback for scalar evaluation.
    let single;
    let many;
    let snapshots = if let [input] = inputs {
        single = [save(input)];
        Streams(&single)
    } else {
        many = inputs.iter_mut().map(save).collect::<Vec<_>>();
        Streams(&many)
    };
    let result = act(inputs, &snapshots);
    if result.is_err() {
        snapshots.restore(inputs);
    }
    result
}
