//! Borrow only the input and reply buffers for one inference round.

use super::{Buffer, Client, CudaBatchSearch, Handle};
use cubecl::prelude::BufferArg;
use std::marker::PhantomData;

/// A contiguous matrix of elements of type `T`. Its allocation belongs to
/// the search. The next inference round can overwrite the same memory.
#[derive(Clone, Copy)]
pub struct CudaRows<'a, T> {
    buffer: &'a Buffer,
    rows: usize,
    kind: PhantomData<T>,
}

impl<'a, T> CudaRows<'a, T> {
    pub(in crate::cuda) fn new(buffer: &'a Buffer, rows: usize) -> Self {
        Self {
            buffer,
            rows,
            kind: PhantomData,
        }
    }

    /// The number of roots in this block and elements per root.
    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.buffer.len / self.rows)
    }

    /// Use this matrix with another operation on the supplied CubeCL
    /// client. Schedule its last access before returning from the callback.
    pub fn handle(&self) -> Handle {
        self.buffer.handle.clone()
    }

    /// Bind one flat slice to a CubeCL kernel without a transfer.
    ///
    /// # Safety
    ///
    /// The kernel argument must have element type `T`. Launch it on the
    /// supplied client before returning. Bind each output exactly once
    /// per launch and keep input slices read-only.
    pub unsafe fn arg(&self) -> BufferArg {
        self.buffer.arg()
    }
}

/// A fixed batch of requests and replies on one CUDA stream. A row
/// needs a prediction if `action < prior.shape().1`. Other rows contain
/// a zero parent state and the action count as a sentinel. Their replies
/// are ignored. Never use a sentinel as a model index.
///
/// On each active row, set `actor` even for a terminal. The other output
/// planes start at zero except for `prior`, which starts at -1. Inputs,
/// outputs, and the tree can stay on the device between visits. Schedule
/// all writes on `client` before returning. The buffers are reused.
#[non_exhaustive]
pub struct CudaExpansion<'a, S = f64> {
    /// Client for the launch. Enqueue work on this stream.
    pub client: &'a Client,
    /// Add this to a local row to recover the original root index.
    pub offset: usize,
    /// From [`crate::Config::rollout_seed`]. Use with the global row and visit.
    pub rollout_seed: u32,
    /// Parent state vectors, one per root.
    pub state: CudaRows<'a, S>,
    /// Chosen action or the padding sentinel.
    pub action: CudaRows<'a, u32>,
    /// Zero-based visit within the original tree.
    pub visit: CudaRows<'a, u32>,
    /// Write the next state in the same encoding.
    pub child: CudaRows<'a, S>,
    /// Next player. The player count marks a chance node.
    pub actor: CudaRows<'a, u32>,
    /// Edge discount in the closed unit interval.
    pub discount: CudaRows<'a, f64>,
    /// Edge reward in fixed player order.
    pub reward: CudaRows<'a, f64>,
    /// Child value in fixed player order.
    pub value: CudaRows<'a, f64>,
    /// Nonnegative mass per action. -1 marks an unavailable action.
    pub prior: CudaRows<'a, f64>,
}

impl<F: Clone, S> CudaBatchSearch<'_, F, S> {
    pub(super) fn expansion(&self) -> CudaExpansion<'_, S> {
        let n = self.batch.rows;
        CudaExpansion {
            client: &self.batch.model.client,
            offset: self.offset,
            rollout_seed: self.rollout_seed,
            state: CudaRows::new(&self.parents, n),
            action: CudaRows::new(&self.actions, n),
            visit: CudaRows::new(&self.visits, n),
            child: CudaRows::new(&self.children, n),
            actor: CudaRows::new(&self.actor, n),
            discount: CudaRows::new(&self.discount, n),
            reward: CudaRows::new(&self.reward, n),
            value: CudaRows::new(&self.value, n),
            prior: CudaRows::new(&self.prior, n),
        }
    }
}
