//! Apply the move, encode the next mover and read both prediction heads.
//! A warp handles each row, including inactive rows in the final block.
#![allow(clippy::indexing_slicing, clippy::too_many_arguments)]

use crate::bitboard::{moves, play};
use arbolearn_burn::{CudaPredictor, Error};
use arbolearn_device::cuda::CudaExpansion;
use cubecl::prelude::*;

// Three exact u64 words per position. The low bit of the last word
// is the player and the upper bits count consecutive passes.
#[cube(launch)]
fn encode(parent: &[u64], action: &[u32], child: &mut [u64], features: &mut [f32]) {
    let row = ABSOLUTE_POS / 32;
    if row < action.len() {
        let lane = UNIT_POS_PLANE as usize;
        let a = action[row];
        let base = 3 * row;
        let mut own = 0u64;
        let mut opp = 0u64;
        if lane == 0 && a < 65 {
            let square = if a == 64 { 0u64 } else { 1u64 << (a as u64) };
            let (us, them) = play(square, parent[base], parent[base + 1]);
            let tag = parent[base + 2];
            let player = 1u64 - (tag & 1u64);
            let passes = if a == 64 { (tag >> 1u64) + 1u64 } else { 0u64 };
            child[base] = us;
            child[base + 1] = them;
            child[base + 2] = player + 2u64 * passes;
            own = us;
            opp = them;
        }
        own = plane_broadcast(own, 0u32);
        opp = plane_broadcast(opp, 0u32);
        let mut i = lane;
        while i < 64 {
            let j = 128 * row + 2 * i;
            features[j] = ((own >> (i as u64)) & 1u64) as f32;
            features[j + 1] = ((opp >> (i as u64)) & 1u64) as f32;
            i += 32;
        }
    }
}

#[cube(launch)]
fn decode(
    floor: f32,
    child: &[u64],
    action: &[u32],
    scores: &[f32],
    actor: &mut [u32],
    discount: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let row = ABSOLUTE_POS / 32;
    if row < action.len() && action[row] < 65 {
        let base = 3 * row;
        let own = child[base];
        let opp = child[base + 1];
        let tag = child[base + 2];
        let player = tag & 1u64;
        let lane = UNIT_POS_PLANE as usize;
        let raw = scores[66 * row + 65] as f64;
        // A full board or an elimination is terminal immediately in Pgx.
        let done = tag >= 4u64 || (own | opp) == u64::MAX || own == 0 || opp == 0;
        if lane == 0 {
            let mut v = raw;
            // A poisoned prediction must still reach the transition
            // checker. Only replace a valid tanh output with the result.
            if done && raw.abs() <= 1.0 {
                let me = own.count_ones();
                let them = opp.count_ones();
                v = if me > them {
                    1.
                } else if me < them {
                    -1.
                } else {
                    0.
                };
            }
            let black = if player == 0 { v } else { -v };
            actor[row] = player as u32;
            discount[row] = 1.;
            value[2 * row] = black;
            value[2 * row + 1] = -black;
        }
        if !done {
            let mut legal = 0u64;
            if lane == 0 {
                legal = moves(own, opp);
            }
            legal = plane_broadcast(legal, 0u32);
            if legal == 0 {
                if lane == 0 {
                    prior[65 * row + 64] = 1.;
                }
            } else {
                let mut high = floor;
                let mut i = lane;
                while i < 64 {
                    if legal & (1u64 << (i as u64)) != 0 {
                        high = high.max(scores[66 * row + i]);
                    }
                    i += 32;
                }
                high = plane_max(high);
                i = lane;
                while i < 64 {
                    if legal & (1u64 << (i as u64)) != 0 {
                        let weight = (scores[66 * row + i] as f64 - high as f64).exp();
                        prior[65 * row + i] = weight;
                    }
                    i += 32;
                }
            }
        }
    }
}

pub(super) fn apply(
    network: &mut impl CudaPredictor,
    b: &CudaExpansion<'_, u64>,
) -> Result<(), Error> {
    let n = b.action.shape().0;
    let input = network.input()?;
    if input.client().service_id() != b.client.service_id()
        || input.shape() != (n, 128)
        || b.state.shape() != (n, 3)
        || b.child.shape() != (n, 3)
        || b.value.shape() != (n, 2)
        || b.prior.shape() != (n, 65)
    {
        return Err(Error::Dimensions);
    }
    let blocks = n.div_ceil(4) as u32;
    // SAFETY: Each active warp owns one child, and every warp including
    // padding writes a complete input. All buffers belong to this client.
    unsafe {
        encode::launch(
            b.client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new(b.client, 128),
            b.state.arg(),
            b.action.arg(),
            b.child.arg(),
            input.arg(),
        );
    }
    let scores = network.predict()?;
    if scores.shape() != (n, 66) {
        return Err(Error::Dimensions);
    }
    // SAFETY: Prediction precedes this read. The reply buffers are
    // disjoint from the next states and the 66 f32 columns of scores.
    unsafe {
        decode::launch(
            b.client,
            CubeCount::Static(blocks, 1, 1),
            CubeDim::new(b.client, 128),
            -f32::MAX,
            b.child.arg(),
            b.action.arg(),
            scores.arg(),
            b.actor.arg(),
            b.discount.arg(),
            b.value.arg(),
            b.prior.arg(),
        );
    }
    Ok(())
}
