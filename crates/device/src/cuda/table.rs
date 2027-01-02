//! Resident finite tables and independent snapshots of their predictions.

use super::*;

impl<F: Precision + CubeElement> PackedTable<F> {
    /// Upload this model. The CUDA runtime and a valid device index are prerequisites.
    pub fn cuda(&self, device: usize) -> CudaTable<'_, F> {
        CudaTable::upload(Cow::Borrowed(self), device)
    }

    /// Let a resident model outlive its caller without cloning the host table.
    pub fn into_cuda(self, device: usize) -> CudaTable<'static, F> {
        CudaTable::upload(Cow::Owned(self), device)
    }
}

impl<'t, F: CubeElement> CudaTable<'t, F> {
    fn upload(table: Cow<'t, PackedTable<F>>, device: usize) -> Self {
        let client = cubecl::Device::Cuda(CudaDevice { index: device }).client();
        Self::with_client(table, client)
    }

    pub(super) fn with_client(table: Cow<'t, PackedTable<F>>, client: Client) -> Self {
        let index = Buffer::upload(&client, &table.index);
        Self::with_index(table, client, index)
    }

    fn with_index(table: Cow<'t, PackedTable<F>>, client: Client, index: Buffer) -> Self {
        Self {
            index,
            data: Buffer::upload(&client, &table.data),
            weights: Buffer::upload(&client, &table.weights),
            values: Buffer::upload(&client, &table.values),
            table,
            client,
        }
    }
}

impl CudaTable<'_, f32> {
    /// As [`crate::F32Table::with_compensated_backups`]. Reuses the uploaded device buffers.
    #[must_use]
    pub fn with_compensated_backups(mut self) -> Self {
        self.table.to_mut().compensated = true;
        self
    }
}

impl CudaTable<'_> {
    /// Upload a [`crate::Table::to_f32`] snapshot on the same device, sharing the integer graph.
    /// Conversion uses the retained host copy without downloading GPU data.
    pub fn to_f32(&self) -> Result<CudaTable<'static, f32>, Error> {
        Ok(CudaTable::with_index(
            Cow::Owned(self.table.to_f32()?),
            self.client.clone(),
            self.index.clone(),
        ))
    }
}

impl<F: crate::table::Snapshot + CubeElement> CudaTable<'_, F> {
    /// Apply [`crate::Table::with_values`] and upload only the new value plane. The two tables independently own references to the immutable transition buffers. Searches on either snapshot start fresh trees.
    ///
    /// # Errors
    ///
    /// As [`crate::Table::with_values`].
    pub fn with_values(&self, values: &[f64]) -> Result<CudaTable<'static, F>, Error> {
        Ok(self.snapshot(self.table.with_values(values)?, self.weights.clone()))
    }

    /// Apply [`crate::Table::with_predictions`]. Upload just the priors and values. Existing workspaces and retained trees are unchanged.
    ///
    /// # Errors
    ///
    /// As [`crate::Table::with_predictions`].
    pub fn with_predictions(
        &self,
        values: &[f64],
        priors: &[f64],
    ) -> Result<CudaTable<'static, F>, Error> {
        Ok(self.actor(self.table.with_predictions(values, priors)?))
    }

    /// Apply [`crate::Table::with_logits`] and upload just the normalized priors and values.
    ///
    /// # Errors
    ///
    /// As [`crate::Table::with_logits`].
    pub fn with_logits(
        &self,
        values: &[f64],
        logits: &[f64],
    ) -> Result<CudaTable<'static, F>, Error> {
        Ok(self.actor(self.table.with_logits(values, logits)?))
    }

    /// Apply [`crate::Table::with_finite_predictions`]. Transfer only the two prediction buffers.
    ///
    /// # Errors
    ///
    /// As [`crate::Table::with_finite_predictions`].
    pub fn with_finite_predictions(
        &self,
        model: &arbolearn::rl::planning::FiniteModel,
    ) -> Result<CudaTable<'static, F>, Error> {
        Ok(self.actor(self.table.with_finite_predictions(model)?))
    }

    fn actor(&self, table: PackedTable<F>) -> CudaTable<'static, F> {
        let weights = Buffer::upload(&self.client, &table.weights);
        self.snapshot(table, weights)
    }

    fn snapshot(&self, table: PackedTable<F>, weights: Buffer) -> CudaTable<'static, F> {
        CudaTable {
            values: Buffer::upload(&self.client, &table.values),
            table: Cow::Owned(table),
            client: self.client.clone(),
            index: self.index.clone(),
            data: self.data.clone(),
            weights,
        }
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement> CudaModel<'_, M, f64, S> {
    /// Prepare single-precision search without uploading the model again.
    /// As in [`Recurrent::into_f32`], only tree inputs, workspace and results
    /// change precision. Both snapshots share immutable state and parameters.
    pub fn to_f32(&self) -> Result<CudaModel<'static, M, f32, S>, Error> {
        Ok(CudaModel {
            roots: self.roots.to_f32()?,
            parameters: self.parameters.clone(),
            initial: self.initial.clone(),
            schedule: self.schedule,
            user_warp: self.user_warp.map(|(_, single)| (single, single)),
            projection_limit: self.projection_limit,
            width: self.width,
            marker: std::marker::PhantomData,
        })
    }
}

impl<M: TypedDynamics<S>, S: StateScalar + CubeElement> CudaModel<'_, M, f32, S> {
    /// Carry the same edge residuals as [`crate::F32Table::with_compensated_backups`].
    #[must_use]
    pub fn with_compensated_backups(mut self) -> Self {
        self.roots = self.roots.with_compensated_backups();
        self
    }
}

// A prepared search may borrow its planes from an uploaded model or
// supply fresh allocations for predictions generated on the device.
pub(super) struct Bindings<'a> {
    pub client: Client,
    pub players: usize,
    pub actions: usize,
    pub index: Cow<'a, Buffer>,
    pub weights: Cow<'a, Buffer>,
    pub values: Cow<'a, Buffer>,
    pub data: Cow<'a, Buffer>,
}

impl<F: Precision + CubeElement> CudaTable<'_, F> {
    pub(super) fn allocate(&self, plan: Plan, rows: usize) -> CudaSearch<'_, F> {
        Bindings {
            client: self.client.clone(),
            players: self.table.players(),
            actions: self.table.actions(),
            index: Cow::Borrowed(&self.index),
            weights: Cow::Borrowed(&self.weights),
            values: Cow::Borrowed(&self.values),
            data: Cow::Borrowed(&self.data),
        }
        .allocate(plan, rows)
    }
}

impl<'a> Bindings<'a> {
    pub(super) fn allocate<F: Precision + CubeElement>(
        self,
        mut plan: Plan,
        rows: usize,
    ) -> CudaSearch<'a, F> {
        let client = &self.client;
        CudaSearch {
            precision: std::marker::PhantomData,
            rows,
            params: Buffer::upload(client, &plan.params),
            reals: Buffer::owned(client, F::parameters(std::mem::take(&mut plan.reals))),
            tree: Buffer::allocate::<u32>(client, plan.tree),
            data: Buffer::allocate::<F>(client, plan.data),
            result: Buffer::allocate::<u32>(client, plan.result),
            scores: Buffer::allocate::<F>(client, plan.scores),
            plan,
            model: self,
        }
    }
}
