//! State precision and tree precision independently determine memory.

use super::*;

pub(super) struct Layout {
    pub(super) states: usize,
    pub(super) pending: usize,
    pub(super) exchange: usize,
    pub(super) payoffs: usize,
    pub(super) priors: usize,
}

impl Layout {
    pub(super) fn bytes<S>(&self, n: usize) -> u64 {
        let n = n as u64;
        // States, parent requests and child responses.
        let states = self.states as u64 + 2 * self.exchange as u64;
        // Pending paths plus action, visit and actor.
        let keys = self.pending as u64 + 3 * n;
        // Reward, value, prior and discount.
        let scores = 2 * self.payoffs as u64 + self.priors as u64 + n;
        states * size_of::<S>() as u64
            + keys * size_of::<u32>() as u64
            + scores * size_of::<f64>() as u64
    }

    pub(super) fn new(
        plan: &Plan,
        n: usize,
        width: usize,
        players: usize,
        actions: usize,
    ) -> Result<Self, Error> {
        Ok(Layout {
            states: size(plan.parents(), width)?,
            pending: size(n, 3)?,
            exchange: size(n, width)?,
            payoffs: size(n, players)?,
            priors: size(n, actions)?,
        })
    }
}

impl<'a, F: Precision + CubeElement, S: Numeric + CubeElement> CudaBatchSearch<'a, F, S> {
    pub(super) fn new(
        batch: CudaSearch<'a, F>,
        initial: Cow<'a, Buffer>,
        offset: usize,
        layout: Layout,
    ) -> Result<Self, Error> {
        let client = &batch.model.client;
        let n = batch.rows;
        let rollout_seed = *batch
            .plan
            .params
            .get(plan::ROLLOUT_SEED)
            .ok_or(Error::Dimensions)?;
        Ok(CudaBatchSearch {
            state: PhantomData,
            initial,
            offset,
            rollout_seed,
            latent: Buffer::allocate::<S>(client, layout.states),
            pending: Buffer::allocate::<u32>(client, layout.pending),
            parents: Buffer::allocate::<S>(client, layout.exchange),
            actions: Buffer::allocate::<u32>(client, n),
            visits: Buffer::allocate::<u32>(client, n),
            children: Buffer::allocate::<S>(client, layout.exchange),
            reward: Buffer::allocate::<f64>(client, layout.payoffs),
            value: Buffer::allocate::<f64>(client, layout.payoffs),
            prior: Buffer::allocate::<f64>(client, layout.priors),
            actor: Buffer::allocate::<u32>(client, n),
            discount: Buffer::allocate::<f64>(client, n),
            batch,
        })
    }
}

impl<F: Precision + Float + CubeElement, S: Numeric + CubeElement> CudaBatchedModel<'_, F, S> {
    pub(super) fn layout(&self, plan: &Plan, n: usize) -> Result<Layout, Error> {
        Layout::new(
            plan,
            n,
            self.width,
            self.roots.table.players,
            self.roots.table.actions,
        )
    }

    /// Largest workspace in bytes across the blocks that [`Self::search`]
    /// will prepare with the current [`Self::batch_limit`]. Checks all
    /// roots and sizes on the host before allocating any search buffers.
    ///
    /// Includes the tree, state cache, root results, and both sides of
    /// the callback. Excludes the uploaded model, any extra storage in
    /// the callback, transfers, and allocator overhead. When reading only
    /// actions, allow another four bytes per row in the active block.
    ///
    /// # Errors
    ///
    /// Reports invalid roots, configuration, or excessive capacities.
    pub fn workspace_bytes(&self, roots: &[Root], config: Config) -> Result<usize, Error> {
        let limit = self.limit.map_or(usize::MAX, NonZeroUsize::get);
        plan::largest(&self.roots.table, roots, config, limit, |plan, n| {
            let x = self.layout(plan, n)?;
            workspace::bytes::<F>(plan, x.bytes::<S>(n))
        })
    }
}

impl<F: Precision + CubeElement, S> CudaBatchSearch<'_, F, S> {
    /// Tree planes alone. Use [`CudaBatchedModel::workspace_bytes`]
    /// to include the typed state cache and prediction grids.
    pub fn tree_bytes(&self) -> usize {
        self.batch.tree_bytes()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Prediction;

    fn allocated<F: Precision + CubeElement, S>(block: &CudaBatchSearch<'_, F, S>) -> usize {
        assert_eq!(
            block.tree_bytes(),
            block.batch.tree.len * 4 + block.batch.data.len * size_of::<F>()
        );
        crate::cuda::tests::table_bytes(&block.batch)
            + size_of::<S>() * (block.latent.len + block.parents.len + block.children.len)
            + size_of::<u32>()
                * (block.pending.len + block.actions.len + block.visits.len + block.actor.len)
            + size_of::<f64>()
                * (block.value.len + block.reward.len + block.prior.len + block.discount.len)
    }

    fn check<F: Precision + Float + CubeElement, S: Numeric + CubeElement>(
        model: CudaBatchedModel<'_, F, S>,
    ) -> usize {
        let mut roots = vec![Root::new(0); 13];
        for root in &mut roots[..12] {
            root.budget = Some(1);
        }
        let config = Config {
            budget: 90,
            ..Config::default()
        };
        let whole = allocated(&model.prepare(&roots, config).unwrap());
        assert_eq!(model.workspace_bytes(&roots, config), Ok(whole));
        let last = allocated(&model.prepare(&roots[12..], config).unwrap());
        let head = allocated(&model.prepare(&roots[..6], config).unwrap());
        assert!(whole > last && last > head);
        let bounded = model.with_batch_limit(NonZeroUsize::new(6).unwrap());
        assert_eq!(bounded.workspace_bytes(&roots, config), Ok(last));
        roots[12] = Root::new(33);
        assert!(bounded.workspace_bytes(&roots, config).is_err());
        whole
    }

    #[test]
    fn typed_horizon_retains_only_parent_states() {
        let config = Config {
            budget: 800,
            max_depth: Some(2),
            root: Some(crate::RootPolicy::Halving { candidates: 4 }),
            ..Config::default()
        };
        let shape = CudaLiveShape::new(16, 128, 1, 65);
        let bytes = CudaLiveSearch::<f32, u64>::workspace_bytes(shape, config).unwrap();
        let session = CudaLiveSearch::<f32, u64>::new(0, shape, config).unwrap();
        let search = &session.search;
        let input = &search.batch.model;
        let keys = input.index.len + session.exclude.len;
        let reals = input.data.len + input.weights.len + input.values.len;
        assert_eq!(search.latent.len, 16 * 128 * 5);
        assert_eq!(
            bytes,
            allocated(search) + keys * 4 + reals * 4 + search.initial.len * 8
        );
    }

    #[test]
    fn typed_workspace_matches_each_allocation_including_a_heavy_tail() {
        let row = Prediction {
            state: [1u64; 5],
            player: 1,
            chance: false,
            value: vec![1., -1.],
            priors: vec![Some(1.); 7],
        };
        let narrow = row.clone().map_state(|_| [1f32; 5]);
        let ints = BatchedModel::new(vec![row]).unwrap();
        let floats = BatchedModel::new(vec![narrow]).unwrap();
        let wide = check(ints.cuda_typed::<u64>(0).unwrap());
        let mixed = check(floats.cuda_typed::<f32>(0).unwrap());
        let low = check(floats.into_f32().unwrap().cuda_typed::<f32>(0).unwrap());
        assert!(wide > mixed && mixed > low);
    }
    #[test]
    fn live_workspace_includes_root_generation_and_reuses_the_reply_buffers() {
        let cfg = Config {
            budget: 31,
            ..Config::default()
        };
        let mut shape = CudaLiveShape::new(17, 5, 3, 23);
        shape.compensated = true;
        let session = CudaLiveSearch::<f32, u64>::new(0, shape, cfg).unwrap();
        let input = &session.search.batch.model;
        let keys = input.index.len + session.exclude.len;
        let reals = input.data.len + input.weights.len + input.values.len;
        let bytes =
            allocated(&session.search) + keys * 4 + reals * 4 + session.search.initial.len * 8;
        assert_eq!(
            CudaLiveSearch::<f32, u64>::workspace_bytes(shape, cfg),
            Ok(bytes)
        );
        for invalid in [
            CudaLiveShape::new(0, 3, 1, 1),
            CudaLiveShape::new(3, 0, 1, 1),
            CudaLiveShape::new(3, 3, 0, 1),
            CudaLiveShape::new(3, 3, 1, 0),
            CudaLiveShape::new(usize::MAX, 2, 1, 2),
            CudaLiveShape::new(2, usize::MAX, 1, 2),
            CudaLiveShape::new(2, 1, usize::MAX, 1),
            CudaLiveShape::new(2, 1, 1, usize::MAX),
        ] {
            assert_eq!(
                CudaLiveSearch::<f32, u64>::workspace_bytes(invalid, cfg),
                Err(Error::Dimensions)
            );
        }
    }
}
