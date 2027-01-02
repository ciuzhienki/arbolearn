//! One CUDA warp per root. Match `arbolearn::root::masked_argmax`, including
//! the first legal rank on a tie and validation of the unchosen critic.

use super::{Import, raw};
use crate::_backup::Edges;
use burn::{
    backend::{Cuda, DType, TensorMetadata},
    tensor::{Int, Tensor as BurnTensor},
};
use burn_cubecl::tensor::CubeTensor;
use cubecl::{calculate_cube_count_elemwise, prelude::*, std::tensor::layout::linear::LinearView};

#[cube(launch)]
#[allow(clippy::indexing_slicing, clippy::too_many_arguments)]
fn first_kernel(
    width: u32,
    roots: u32,
    selector_offset: u32,
    critic: LinearView<'_, f32>,
    selector: LinearView<'_, f32>,
    order: LinearView<'_, i32>,
    edge: Sequence<LinearView<'_, f32>>,
    restore: Sequence<LinearView<'_, i32>>,
    out: &mut [f32],
    #[comptime] separate: bool,
) {
    let row = ABSOLUTE_POS / 32;
    if row < out.len() {
        // A warp owns an edge, even when the child table omits closed
        // rows. This branch is uniform across the warp.
        let child = if comptime!(restore.len() == 1) {
            restore.index(0usize).read_checked(row) as usize
        } else {
            row
        };
        let mut reward = 0.0f32;
        let mut discount = 1.0f32;
        if comptime!(edge.len() == 2) {
            reward = edge.index(0usize).read_checked(row);
            discount = edge.index(1usize).read_checked(row);
            if discount == 0. {
                if UNIT_POS_PLANE == 0 {
                    out[row] = reward;
                }
                terminate!();
            }
        }
        if comptime!(restore.len() == 1) && child >= roots as usize {
            if UNIT_POS_PLANE == 0 {
                out[row] = f32::reinterpret(0x7fc00000u32);
            }
            terminate!();
        }
        let start = child * width as usize;
        let end = start + width as usize;
        let lane = UNIT_POS_PLANE;
        let mut i = start + lane as usize;
        let mut best = (-f32::MAX).runtime();
        let mut first = i32::MAX.runtime();
        let mut payoff = 0.0f32;
        let mut valid = true;
        while i < end {
            let rank = order.read_checked(i);
            if rank != i32::MAX {
                let y = critic.read_checked(i);
                let x = if comptime!(separate) {
                    selector.read_checked(i + selector_offset as usize)
                } else {
                    y
                };
                valid = valid && x.abs() <= f32::MAX && y.abs() <= f32::MAX;
                if x > best || (x == best && rank < first) {
                    best = x;
                    first = rank;
                    payoff = y;
                }
            }
            i += 32;
        }
        let high = plane_max(best);
        let rank = plane_min(if best == high { first } else { i32::MAX });
        // Shuffle the selected value rather than summing through zeros.
        // This also preserves the sign of a selected zero.
        let winner = plane_min(if first == rank { lane } else { 32u32 });
        let value = plane_shuffle(payoff, winner);
        let failures = plane_ballot(!valid);
        if lane == 0 {
            out[row] = if failures.extract(0usize) == 0 && rank != i32::MAX {
                if comptime!(edge.len() == 2) {
                    reward + discount * value
                } else {
                    value
                }
            } else {
                f32::reinterpret(0x7fc00000u32)
            };
        }
    }
}

/// Inputs are read-only. Each output is a fresh, detached value label.
#[cfg(test)]
pub(crate) fn first_maximum(
    target: &BurnTensor<2>,
    online: Option<&BurnTensor<2>>,
    order: &BurnTensor<2, Int>,
    edges: Option<Edges<'_>>,
) -> Option<BurnTensor<2>> {
    first_maximum_at(target, online, order, edges, 0)
}

pub(crate) fn first_maximum_at(
    target: &BurnTensor<2>,
    online: Option<&BurnTensor<2>>,
    order: &BurnTensor<2, Int>,
    edges: Option<Edges<'_>>,
    start: usize,
) -> Option<BurnTensor<2>> {
    let [roots, columns] = target.dims();
    let end = start.checked_add(roots)?;
    let offset = u32::try_from(start.checked_mul(columns)?).ok()?;
    if end.checked_mul(columns)? > i32::MAX as usize
        || online.map_or(start != 0, |q| q.dims() != [end, columns])
    {
        return None;
    }
    let rows = match edges {
        Some(edges) => edges.rows(roots)?,
        None => roots,
    };
    let work = rows.checked_mul(32)?;
    if rows == 0 || columns == 0 || work > u32::MAX as usize {
        return None;
    }
    let target = raw(target)?;
    let separate = online.is_some();
    let online = match online {
        None => target.clone(),
        Some(q) => raw(q)?,
    };
    let order = Cuda::indices(order.clone().try_into_primitive::<Cuda>().ok()?)?;
    if order.dtype != DType::I32
        || order.meta.is_tiled()
        || order.handle.size() > u64::from(u32::MAX)
        || online.device != target.device
        || order.device != target.device
        || order.shape() != target.shape()
    {
        return None;
    }
    let mut link = SequenceArg::new();
    let mut restore = SequenceArg::new();
    if let Some(edges) = edges {
        for tensor in [edges.reward, edges.discount] {
            let column = raw(tensor)?;
            if column.device != target.device {
                return None;
            }
            link.push(column.into_linear_view());
        }
        if let Some(ids) = edges.restore {
            let ids = Cuda::indices(ids.clone().try_into_primitive::<Cuda>().ok()?)?;
            if ids.dtype != DType::I32
                || ids.device != target.device
                || ids.meta.is_tiled()
                || ids.handle.size() > u64::from(u32::MAX)
            {
                return None;
            }
            restore.push(ids.into_linear_view());
        }
    }
    let client = target.client.clone();
    let out = CubeTensor::new_contiguous(
        client.clone(),
        target.device.clone(),
        [rows, 1].into(),
        client.empty(rows * size_of::<f32>()),
        DType::F32,
    );
    let dim = CubeDim::new_1d(128);
    let count = calculate_cube_count_elemwise(&client, work, dim);
    first_kernel::launch(
        &client,
        count,
        dim,
        columns as u32,
        roots as u32,
        offset,
        target.into_linear_view(),
        online.into_linear_view(),
        order.into_linear_view(),
        link,
        restore,
        out.clone().into_buffer_arg(),
        separate,
    );
    Some(BurnTensor::<2>::from_primitive::<Cuda>(Cuda::import(out)))
}
