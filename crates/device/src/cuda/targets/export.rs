//! Hand independent matrices to CUDA consumers without routing through host arrays.

use super::{
    Buffer, Client, CudaDecisionBatch, CudaForest, CudaRootBatch, CudaTrainingLabels, Error,
};
use arbolearn::root::{Rule, TreeRule};
use cubecl::{cuda::CudaRuntime, prelude::*, server::Handle};
use cubecl_runtime::runtime::Runtime;
use std::marker::PhantomData;

/// A contiguous, row-major CUDA matrix ready for use on any stream.
///
/// The matrix holds a reservation on its device allocation. Keep it alive
/// until the last consumer finishes using the address, including asynchronous
/// work. The allocation can share a page with other tensors. Never free the
/// pointer directly, change the reservation, or access data outside the matrix.
pub struct CudaMatrix<T> {
    client: Client,
    buffer: Buffer,
    shape: (usize, usize),
    address: u64,
    // The runtime pins the suballocation against reuse and relocation.
    // Erase the private CUDA storage type. No external consumer owns the page.
    _reservation: Box<dyn Send>,
    element: PhantomData<T>,
}

impl<T> CudaMatrix<T> {
    pub(super) fn new(
        client: &Client,
        handle: Handle,
        rows: usize,
        width: usize,
    ) -> Result<Self, Error> {
        let bytes = rows
            .checked_mul(width)
            .and_then(|n| n.checked_mul(size_of::<T>()))
            .filter(|&n| n > 0)
            .ok_or(Error::Dimensions)?;
        let owner = client
            .get_resource::<<CudaRuntime as Runtime>::Server>(handle.clone())
            .map_err(|e| Error::Device(e.to_string()))?;
        let allocation = owner.resource();
        if allocation.ptr == 0 || allocation.size < bytes as u64 {
            return Err(Error::Dimensions);
        }
        Ok(CudaMatrix {
            client: client.clone(),
            buffer: Buffer {
                handle,
                len: rows * width,
            },
            shape: (rows, width),
            address: allocation.ptr,
            _reservation: Box::new(owner),
            element: PhantomData,
        })
    }

    /// CUDA ordinal of the owning device.
    #[must_use]
    pub fn device(&self) -> usize {
        usize::from(self.client.service_id().device.index_id)
    }

    /// Rows and columns. The row stride in elements equals the column count.
    #[must_use]
    pub fn shape(&self) -> (usize, usize) {
        self.shape
    }

    /// Device address of the first element. Valid only while this matrix lives.
    #[must_use]
    pub fn device_ptr(&self) -> u64 {
        self.address
    }
}

type Matrices<T> = (CudaMatrix<T>, CudaMatrix<T>);

fn transfer<T>(
    client: &Client,
    (rows, actions, players): (usize, usize, usize),
    policy: Handle,
    value: Handle,
) -> Result<Matrices<T>, Error> {
    // Finish both writes before an external reader on an unrelated stream
    // can see either pointer. Leave unrelated buffers alone.
    cubecl::future::block_on(client.sync_buffers([&policy, &value]))
        .map_err(|e| Error::Device(e.to_string()))?;
    Ok((
        CudaMatrix::new(client, policy, rows, actions)?,
        CudaMatrix::new(client, value, rows, players)?,
    ))
}

impl CudaTrainingLabels {
    /// Transfer the policy and value allocations directly to an external consumer.
    /// The labels already own both buffers, so no copy is needed.
    ///
    /// # Errors
    ///
    /// Returns device or layout errors before exporting either address.
    pub fn into_matrices(self) -> Result<Matrices<f32>, Error> {
        let shape = self.shape();
        let (client, _, policy, value) = self.into_parts();
        transfer(&client, shape, policy, value)
    }
}

// Only call with a newly created policy and value pair. Each producer
// below already waits for both writes or checks their status. Keep this
// private because with_critic() can share a saved policy with other readers.
fn handoff(batch: CudaDecisionBatch) -> Result<Matrices<f64>, Error> {
    let (rows, actions, players) = batch.shape();
    let client = &batch.client;
    if !batch.policy.handle.can_mut() || !batch.value.handle.can_mut() {
        return batch.copy_matrices();
    }
    Ok((
        CudaMatrix::new(client, batch.policy.handle, rows, actions)?,
        CudaMatrix::new(client, batch.value.handle, rows, players)?,
    ))
}

impl CudaRootBatch {
    /// Evaluate a rule and hand both outputs directly to a CUDA consumer.
    /// Later evaluations have independent storage. Use [`Self::prepare`]
    /// when the same policy should remain available for trace lookups.
    ///
    /// # Errors
    ///
    /// As for [`Self::prepare`], plus errors reserving the output memory.
    pub fn target_matrices(&mut self, rule: Rule) -> Result<Matrices<f64>, Error> {
        let batch = self.prepare(rule)?;
        // Transfer both allocations to the external owner. A writable
        // address must never alias a future workspace output.
        self.policy = Buffer::owned::<f64>(&self.client, Vec::new());
        self.value = Buffer::allocate::<f64>(&self.client, self.value.len);
        self.shared_outputs = false;
        handoff(batch)
    }
}

impl CudaForest {
    /// Revalue the forest and hand the fresh policy and values to a CUDA consumer.
    ///
    /// # Errors
    ///
    /// As for [`Self::decisions`], plus errors reserving the output memory.
    pub fn target_matrices(
        &mut self,
        interior: impl Into<TreeRule>,
        root: Rule,
    ) -> Result<Matrices<f64>, Error> {
        handoff(self.decisions(interior, root)?)
    }

    /// Export the original improved policy, including unvisited moves.
    ///
    /// # Errors
    ///
    /// As for [`Self::improved_decisions`], plus errors reserving the output memory.
    pub fn improved_matrices(&self) -> Result<Matrices<f64>, Error> {
        handoff(self.improved_decisions()?)
    }
}

impl CudaDecisionBatch {
    /// Copy the policy and values into independent CUDA matrices. The original
    /// batch can share its policy with other critics or recorded trajectories.
    /// A downstream learner may overwrite either copy without changing them.
    ///
    /// # Errors
    ///
    /// Returns device or layout errors before exporting either address.
    pub fn copy_matrices(&self) -> Result<Matrices<f64>, Error> {
        let client = &self.client;
        transfer(
            client,
            self.shape(),
            copy::<f64>(client, &self.policy),
            copy::<f64>(client, &self.value),
        )
    }
}

impl<T: Numeric + CubeElement> CudaMatrix<T> {
    /// Initialize a reusable row-major matrix. The allocation stays at
    /// a fixed address between CubeCL kernels and external CUDA calls.
    ///
    /// # Errors
    ///
    /// Rejects empty or incomplete rows and excessive lengths. Requires
    /// a usable device and returns any allocation or transfer failure.
    pub fn from_rows(width: usize, data: Vec<T>, device: usize) -> Result<Self, Error> {
        if width == 0
            || data.is_empty()
            || !data.len().is_multiple_of(width)
            || data.len() > u32::MAX as usize
        {
            return Err(Error::Dimensions);
        }
        let rows = data.len() / width;
        let client = cubecl::Device::Cuda(super::CudaDevice { index: device }).client();
        let handle = Buffer::owned(&client, data).handle;
        super::fence::wait(&client, [handle.clone()])?;
        Self::new(&client, handle, rows, width)
    }

    /// Client for launching a kernel that accesses this matrix.
    pub fn client(&self) -> &Client {
        &self.client
    }

    /// Borrow this matrix as one contiguous kernel argument.
    ///
    /// # Safety
    ///
    /// Use this only on [the owning client](Self::client) with the
    /// correct element type. An output must be exclusively accessible.
    /// Finish external access before a launch, then wait on all affected
    /// matrices before using their addresses on another stream.
    pub unsafe fn arg(&self) -> BufferArg {
        self.buffer.arg()
    }

    /// Finish CubeCL work on two matrices before an external operation
    /// reads one and overwrites the other. This transfers no data.
    ///
    /// # Errors
    ///
    /// Requires a common client and successful execution on both buffers.
    pub fn wait_pair(&self, other: &Self) -> Result<(), Error> {
        if self.client.service_id() != other.client.service_id() {
            return Err(Error::Config);
        }
        super::fence::wait(
            &self.client,
            [self.buffer.handle.clone(), other.buffer.handle.clone()],
        )
    }

    /// Read a copy after the final external writer has finished.
    ///
    /// # Errors
    ///
    /// Reports transfer and shape errors.
    pub fn read(&self) -> Result<Vec<T>, Error> {
        let bytes = super::fence::read(&self.client, vec![self.buffer.handle.clone()])?
            .pop()
            .ok_or(Error::Dimensions)?;
        let values = bytemuck::try_cast_slice::<u8, T>(&bytes).map_err(|_| Error::Dimensions)?;
        if values.len() != self.buffer.len {
            return Err(Error::Dimensions);
        }
        Ok(values.to_vec())
    }

    /// Make an independent copy on the same device. Finish any external writes
    /// to the source before calling this method.
    ///
    /// # Errors
    ///
    /// Returns device or layout errors before exporting the new address.
    pub fn try_copy(&self) -> Result<Self, Error> {
        let handle = copy::<T>(&self.client, &self.buffer);
        cubecl::future::block_on(self.client.sync_buffers([&handle]))
            .map_err(|e| Error::Device(e.to_string()))?;
        Self::new(&self.client, handle, self.shape.0, self.shape.1)
    }
}

fn copy<T: Numeric + CubeElement>(client: &Client, src: &Buffer) -> Handle {
    let dst = Buffer::allocate::<T>(client, src.len);
    duplicate::launch::<T>(
        client,
        CubeCount::Static(src.len.div_ceil(256) as u32, 1, 1),
        CubeDim::new(client, 256),
        src.arg(),
        dst.arg(),
    );
    dst.handle
}

#[allow(clippy::indexing_slicing)]
#[cube(launch)]
fn duplicate<T: Numeric>(input: &[T], output: &mut [T]) {
    if ABSOLUTE_POS < output.len() {
        output[ABSOLUTE_POS] = input[ABSOLUTE_POS];
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cuda::{CudaRootBatch, CudaTrainingMask, CudaTrainingSource};
    use arbolearn::root::Rule;

    #[test]
    fn independently_owned_device_matrices_preserve_widths_and_copies() {
        let mut roots =
            CudaRootBatch::from_scores(3, &[2., -1., 2., 4., 3., 0.], None, None, 0).unwrap();
        let decisions = roots.prepare(Rule::GREEDY).unwrap();
        let mask = CudaTrainingMask::new(3, &[false; 6], 0).unwrap();
        let labels = decisions.training_labels(&mask, 1e-10).unwrap();
        let (policy, values) = labels.into_matrices().unwrap();
        drop((mask, decisions, roots));
        assert_eq!(policy.device(), 0);
        assert_eq!(policy.shape(), (2, 3));
        assert_eq!(values.shape(), (2, 1));
        let again = policy.try_copy().unwrap();
        assert_ne!(policy.device_ptr(), again.device_ptr());
        drop(policy);
        let read = |m: &CudaMatrix<f32>| {
            let bytes = m.client.read_one(m.buffer.handle.clone()).unwrap();
            f32::from_bytes(&bytes).to_vec()
        };
        assert_eq!(read(&again), [0.5, 0., 0.5, 1., 0., 0.]);
        assert_eq!(read(&values), [2., 4.]);
    }
}
