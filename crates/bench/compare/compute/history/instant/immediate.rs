//! Compute each greedy successor directly from the online model, once.

use super::{Error, Roots, Work};

impl Work {
    pub(super) fn immediate(&mut self, links: &Roots, weights: &[f32]) -> Result<(), Error> {
        let shape = self.shape;
        shape.hidden(weights, &links.next, &mut self.activations);
        self.lag_choices.clear();
        let mut successors = links
            .legal()
            .zip(self.activations.chunks_exact(shape.width));
        for (base, &discount) in self.targets.iter_mut().zip(&links.discounts) {
            if discount == 0. {
                continue;
            }
            let (legal, features) = successors.next().ok_or(Error::Dimensions)?;
            let entries = legal.iter().enumerate().map(|(rank, &slot)| {
                let score = f64::from(shape.value(weights, features, slot as usize));
                (rank, score, score)
            });
            let (index, score) =
                arbolearn::root::ranked_argmax(entries).map_err(|_| Error::NonFiniteLoss)?;
            self.lag_choices.push(legal[index] as usize);
            *base += discount * score as f32;
        }
        Ok(())
    }
}
