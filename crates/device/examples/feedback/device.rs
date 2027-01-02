//! Carry a separate environment state across searches. The example
//! uses the same dynamics for simulations and actual actions.

use super::*;
use arbolearn_device::cuda::{CudaLiveSearch, CudaLiveShape, CudaMatrix};

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn reset_or_play(
    reset: u32,
    initial: &[f64],
    previous: &[u32],
    world: &mut [f64],
    state: &mut [f64],
    actor: &mut [u32],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    if row < actor.len() {
        let i = 2 * row;
        let word = previous[row];
        // Every state needs an action. Leave the actor unset on a
        // missing or invalid word so the failure propagates.
        if reset != 0 || word == 1 || word == 2 {
            let mut x = initial[i];
            let mut t = initial[i + 1];
            if reset == 0 {
                let (y, u, _) = advance(world[i], world[i + 1], (word - 1) as usize);
                x = y;
                t = u;
            }
            world[i] = x;
            world[i + 1] = t;
            state[i] = x;
            state[i + 1] = t;
            actor[row] = 0;
            let (v, a, b) = predict(x, t);
            value[row] = v;
            prior[i] = a;
            prior[i + 1] = b;
        }
    }
}

pub(super) fn prepare(
    initial: Vec<[f64; 2]>,
    cfg: Config,
    turns: usize,
) -> Result<impl FnMut() -> Result<Vec<i64>>> {
    let rows = initial.len();
    let shape = CudaLiveShape::new(rows, 2, 1, 2);
    let mut plan =
        CudaLiveSearch::<f64>::new(0, shape, cfg)?.with_dynamics::<Control>(Vec::new())?;
    let initial = CudaMatrix::from_rows(2, initial.into_flattened(), 0)?;
    let world = initial.try_copy()?;
    let empty = CudaMatrix::from_rows(1, vec![0u32; rows], 0)?;
    Ok(move || {
        let history = plan.submit_sequence(turns, |turn, previous, root| {
            // SAFETY: All buffers belong to device zero and have the
            // declared element types. Only this closure accesses world
            // and every launch runs on the supplied search client.
            unsafe {
                let words = match previous {
                    Some(column) => column.arg(),
                    None => empty.arg(),
                };
                reset_or_play::launch(
                    root.client,
                    CubeCount::Static(rows.div_ceil(128) as u32, 1, 1),
                    CubeDim::new(root.client, 128),
                    u32::from(turn == 0),
                    initial.arg(),
                    words,
                    world.arg(),
                    root.state.arg(),
                    root.actor.arg(),
                    root.value.arg(),
                    root.prior.arg(),
                );
            }
            Ok::<_, std::convert::Infallible>(())
        })?;
        Ok(history.read()?)
    })
}
