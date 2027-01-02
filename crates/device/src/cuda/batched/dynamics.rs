//! Run existing compiled dynamics as a separate prediction kernel.

use super::*;
use crate::Request;

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement, F: Precision + Float + CubeElement>
    CudaModel<'_, M, F, S>
{
    /// Use the same roots with a batched predictor, sharing all device buffers.
    /// This lets a caller compare an external predictor with [`Self::predict_batch`]
    /// on the same tree layout. The usual [`Self::prepare`] runs the dynamics
    /// directly inside the tree kernel and avoids the extra launches.
    pub fn batched(&self) -> CudaBatchedModel<'_, F, S> {
        let roots = &self.roots;
        CudaBatchedModel {
            state: PhantomData,
            roots: CudaTable {
                table: Cow::Borrowed(&roots.table),
                client: roots.client.clone(),
                index: roots.index.clone(),
                data: roots.data.clone(),
                weights: roots.weights.clone(),
                values: roots.values.clone(),
            },
            initial: self.initial.clone(),
            width: self.width,
            limit: None,
        }
    }

    /// Apply [`TypedDynamics::predict`] once per active request on this device.
    /// Use this as the predictor in [`CudaBatchSearch::run`] or as the
    /// first stage of a larger model. It uses the compiled scalar dynamics,
    /// independently of any [`LatentSchedule`] on the inline model.
    ///
    /// # Errors
    ///
    /// The state, player, and action counts must match this model and both
    /// models must use the same device. Invalid predictions are reported by
    /// the enclosing search.
    pub fn predict_batch(&self, b: &CudaExpansion<'_, S>) -> Result<(), Error> {
        let (n, h) = b.state.shape();
        let table = &self.roots.table;
        if h != self.width
            || b.reward.shape().1 != table.players
            || b.prior.shape().1 != table.actions
        {
            return Err(Error::Dimensions);
        }
        if b.client.service_id() != self.roots.client.service_id() {
            return Err(Error::Config);
        }
        // SAFETY: Search creates this borrowed, immutable descriptor.
        // It owns disjoint reply buffers matching the validated input
        // shapes and uses this same client for each inference round.
        unsafe {
            apply::launch::<M, S>(
                b.client,
                CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
                CubeDim::new(b.client, 64),
                b.offset as u32,
                b.rollout_seed,
                self.parameters.len as u32,
                self.parameters.arg(),
                b.state.arg(),
                b.action.arg(),
                b.visit.arg(),
                b.child.arg(),
                b.actor.arg(),
                b.discount.arg(),
                b.reward.arg(),
                b.value.arg(),
                b.prior.arg(),
            );
        }
        Ok(())
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn apply<M: TypedDynamics<S>, S: StateScalar + CubeElement>(
    offset: u32,
    seed: u32,
    count: u32,
    parameters: &[S],
    state: &[S],
    actions: &[u32],
    visits: &[u32],
    child: &mut [S],
    actor: &mut [u32],
    discount: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    let n = actions.len();
    if row < n {
        let a = prior.len() / n;
        let action = actions[row] as usize;
        if action < a {
            let h = state.len() / n;
            let p = value.len() / n;
            let request = Request {
                row: offset as usize + row,
                visit: visits[row],
                action,
                rollout_seed: seed,
            };
            let (player, d) = M::predict(
                request,
                &parameters[0..count as usize],
                &state[row * h..row * h + h],
                &mut child[row * h..row * h + h],
                &mut reward[row * p..row * p + p],
                &mut value[row * p..row * p + p],
                &mut prior[row * a..row * a + a],
            );
            actor[row] = if player <= p {
                player as u32
            } else {
                0xffff_ffffu32
            };
            discount[row] = d;
        }
    }
}
