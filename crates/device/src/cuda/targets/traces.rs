//! Read all three trace quantities from the same resident root distribution.

#![allow(clippy::indexing_slicing)]

use super::{Buffer, Client, CudaDecisionBatch, CudaRootBatch, Error};
use crate::returns::pair::td_error;
use crate::{TraceSteps, VTraceSteps, cuda::CudaTraceBatch};
use arbolearn::root::Rule;
use cubecl::prelude::*;

mod actions;
mod charges;
pub use actions::CudaActionSteps;
mod columns;
pub use columns::TraceUpload;
mod prepared;
mod recording;
pub use recording::{CudaVTraceSteps, VTraceUpload};

// Each decision supplies one action and one importance ratio. Only rewards, bootstraps, and outputs need a player axis. Validate the original indices before reading any resident label.
#[allow(clippy::too_many_arguments, clippy::manual_range_contains)]
#[cube]
fn state_edge(
    i: usize,
    n: usize,
    width: usize,
    players: usize,
    lanes: usize,
    indexed: u32,
    limit: f64,
    minimum: f64,
    scores: &[f64],
    policy: &[f64],
    values: &[f64],
    data: &[f64],
    keys: &[u32],
    edges: &mut [f64],
    gamma: f64,
    #[comptime] centered: bool,
    #[comptime] priced: bool,
) -> bool {
    let count = n / players;
    let row = i / players;
    let player = i % players;
    // One key holds a flat slot for indexed decisions or the action number when roots already follow the trajectory order.
    let key = keys[row];
    let rows = policy.len() / width;
    let root = if indexed != 0 {
        (key / width as u32) as usize
    } else {
        row
    };
    if root >= rows || (indexed == 0 && key as usize >= width) {
        false
    } else {
        let slot = if indexed != 0 {
            key as usize
        } else {
            root * width + key as usize
        };
        let value = values[root * players + player];
        let pi = policy[slot];
        let r = data[i];
        let task = data[n + row];
        let mu = data[n + count + row];
        let mut valid = scores[slot].abs() <= limit
            && value.abs() <= limit
            && pi >= 0.
            && pi <= 1.
            && mu > 0.
            && mu <= 1.
            && r.abs() <= limit
            && task >= 0.
            && task <= 1.;
        let ratio = if pi >= mu { 1. } else { pi / mu };
        let d = (ratio * task) * gamma;
        let mut reward = r;
        if !centered && ratio < 1. {
            reward = crate::kernel::interpolate(value, r, ratio, limit);
        }
        let mut unit = 0.0_f64;
        let mut doubled = false;
        if priced {
            let start = rows * players + 4 * root;
            if values[start] == player as f64 {
                unit = -values[start + 1];
            } else if values[start + 3] != 0. {
                unit = values[start + 1];
            }
            doubled = values[start + 2] != 0.;
            if !centered && unit != 0. && ratio > 0. {
                reward = charges::adjust(
                    r, value, unit, doubled, ratio, 0., 0., 0., limit, false, true,
                );
            }
        }
        let mut tag = 0u32;
        if keys.len() > count {
            tag = keys[count + row];
        }
        let follow = row + lanes < count && tag == 0;
        let mut child = 0.0_f64;
        if d > 0. {
            if follow {
                let next = if indexed != 0 {
                    (keys[row + lanes] / width as u32) as usize
                } else {
                    row + lanes
                };
                // An invalid successor reports its own row when it becomes current.
                if next < rows {
                    child = values[next * players + player];
                }
            } else if data.len() > n + 2 * count {
                // Without a tag plane only the last step in each lane bootstraps. Explicit cuts index the compact tail.
                let end = if tag == 0 {
                    row + lanes - count
                } else {
                    tag as usize - 1
                };
                child = data[n + 2 * count + end * players + player];
            } else if tag > 0 && tag != u32::MAX && tag as usize <= rows {
                child = values[(tag as usize - 1) * players + player];
            } else {
                valid = false;
            }
        }
        if !(child.abs() <= limit && reward.abs() <= limit) {
            valid = false;
        }
        if centered {
            let factor = if d > 0. { task * gamma } else { 0. };
            let sampled = if d > 0. && d < minimum {
                fma(d, child, ratio * (r - value))
            } else {
                ratio * td_error(r, value, factor, child)
            };
            // The zero-cost case uses the same low word and rescaling as the checked Rust edge when the ordinary sum overflows.
            let apply_cost = priced && unit != 0. && ratio > 0.;
            let delta = if sampled.abs() <= limit && !apply_cost {
                sampled
            } else {
                let subnormal = d > 0. && d < minimum;
                let scale = if subnormal { 0. } else { factor };
                let small = if subnormal { d } else { 0. };
                charges::adjust(
                    r, value, unit, doubled, ratio, child, scale, small, limit, true, priced,
                )
            };
            valid = valid && delta.abs() <= limit;
            edges[i] = delta;
            edges[n + i] = if follow { d } else { 0. };
        } else {
            edges[i] = reward;
            edges[n + i] = d;
            edges[2 * n + i] = child;
            edges[3 * n + i] = if follow && d > 0. { 1. } else { 0. };
        }
        valid
    }
}

#[allow(clippy::too_many_arguments, clippy::collapsible_if)]
#[cube(launch)]
fn lookup_states(
    n: usize,
    width: usize,
    players: usize,
    lanes: usize,
    indexed: u32,
    limit: f64,
    minimum: f64,
    scores: &[f64],
    policy: &[f64],
    values: &[f64],
    data: &[f64],
    keys: &[u32],
    edges: &mut [f64],
    status: &mut [u32],
    gamma: f64,
    #[comptime] centered: bool,
    #[comptime] priced: bool,
) {
    let i = ABSOLUTE_POS;
    let mut problem = n as u32;
    if i < n {
        if !state_edge(
            i, n, width, players, lanes, indexed, limit, minimum, scores, policy, values, data,
            keys, edges, gamma, centered, priced,
        ) {
            problem = i as u32;
            // A one-shot request can launch the scan before the host checks this status. Always leave a closed, fully initialized edge on failure.
            edges[i] = 0.;
            edges[n + i] = 0.;
            if !centered {
                edges[2 * n + i] = 0.;
                edges[3 * n + i] = 0.;
            }
        }
    }
    let first = plane_min(problem);
    if UNIT_POS_PLANE == 0 && i < n {
        status[i / 32] = first;
    }
}

// Resolve each edge independently. A masked recorded slot is an error even if a greedy policy would give it zero mass. Report only the earliest error in each warp.
// CubeCL needs explicit bounds before indexing and explicit scalar comparisons.
#[allow(
    clippy::collapsible_if,
    clippy::manual_range_contains,
    clippy::too_many_arguments
)]
#[cube(launch)]
fn lookup_actions(
    width: usize,
    limit: f64,
    scores: &[f64],
    policy: &[f64],
    values: &[f64],
    input: &mut [f64],
    status: &mut [u32],
    saved: ComptimeOption<&[f64]>,
) {
    let i = ABSOLUTE_POS;
    let n = input.len() / 5;
    let mut problem = n as u32;
    if i < n {
        // One lane owns the same element in every plane. A one-shot upload already holds the data and can be overwritten in place.
        #[comptime]
        if let ComptimeOption::Some(data) = saved {
            input[i] = data[i];
            input[n + i] = data[n + i];
            input[2 * n + i] = data[2 * n + i];
            input[3 * n + i] = data[3 * n + i];
            input[4 * n + i] = data[4 * n + i];
        }
        if input[n + i] < 0.0 {
            // Host validation failed. Report this row along with any illegal actions found here.
            problem = i as u32;
        } else if input[n + i] > 0.0 {
            let root = input[2 * n + i] as usize;
            let v = values[root];
            let finite = v.abs() <= limit;
            if !finite {
                problem = i as u32;
            }
            input[2 * n + i] = v;
            let behavior = input[4 * n + i];
            if behavior > 0.0 {
                let slot = root * width + input[3 * n + i] as usize;
                let q = scores[slot];
                let p = policy[slot];
                if !(q.abs() <= limit && p >= 0.0 && p <= 1.0) {
                    problem = i as u32;
                }
                let weight = if p >= behavior { 1.0 } else { p / behavior };
                input[3 * n + i] = if weight > 0.0 { q } else { 0.0 };
                input[4 * n + i] = weight;
            }
        }
    }
    let first = plane_min(problem);
    if UNIT_POS_PLANE == 0 && i < n {
        status[i / 32] = first;
    }
}

impl CudaRootBatch {
    /// Freeze [`TraceSteps`] against the selected root rule on this device. Upload only the transition data. The policy, Q matrix, and bootstrap values stay resident. The resulting batch can run several discounts and trace weights independently of this snapshot.
    ///
    /// # Errors
    ///
    /// Follows [`TraceSteps::from_scores`]. A live recorded action must be eligible. A device error or an invalid input leaves the score snapshot usable.
    pub fn traces(&mut self, steps: TraceSteps<'_>, rule: Rule) -> Result<CudaTraceBatch, Error> {
        let data = steps.inputs(self.value.len, self.actions)?;
        self.launch(rule, true)?;
        scored(self).actions(steps.lanes, data)
    }

    /// Prepare state targets from the same resident score snapshot as [`Self::traces`]. Only transition data and one status word per warp cross the device boundary during preparation.
    ///
    /// # Errors
    ///
    /// As for [`VTraceSteps::from_scores`], including eligibility at terminal decisions.
    pub fn vtrace(&mut self, steps: VTraceSteps<'_>, rule: Rule) -> Result<CudaTraceBatch, Error> {
        self.freeze(steps, rule, None)
    }

    /// Gather advantages directly from this snapshot. The lookup reads the current policy and both baselines on the device. Only the two edge planes survive the lookup. Run the batch with gamma one and the desired lambda.
    ///
    /// # Errors
    ///
    /// As for [`VTraceSteps::advantages_from_scores`]. A failed lookup leaves the root snapshot usable.
    pub fn advantages(
        &mut self,
        steps: VTraceSteps<'_>,
        rule: Rule,
        gamma: f64,
    ) -> Result<CudaTraceBatch, Error> {
        crate::returns::validate(gamma, 1.)?;
        self.freeze(steps, rule, Some(gamma))
    }

    fn freeze(
        &mut self,
        steps: VTraceSteps<'_>,
        rule: Rule,
        centered: Option<f64>,
    ) -> Result<CudaTraceBatch, Error> {
        steps.check_layout(self.value.len, 1)?;
        self.launch(rule, true)?;
        scored(self).freeze(steps.into(), centered)
    }
}

impl CudaDecisionBatch {
    /// As [`crate::VectorTargets::vtrace`]. Upload only the trajectory. One action and one likelihood apply to all players. Result lane `i * players + p` tracks player `p` in physical lane `i`.
    ///
    /// # Errors
    ///
    /// Rejects invalid trajectories and reports transfer failures. Supply legal recorded slots. A slot with zero probability uses the state baseline.
    pub fn vtrace<'a>(&self, steps: impl Into<VTraceUpload<'a>>) -> Result<CudaTraceBatch, Error> {
        self.attach(steps, None)
    }

    /// As [`crate::VectorTargets::advantages`]. Scan the resulting batch with gamma one and the desired lambda.
    ///
    /// # Errors
    ///
    /// As for [`Self::vtrace`]. Gamma must be finite and in `[0,1]`.
    pub fn advantages<'a>(
        &self,
        steps: impl Into<VTraceUpload<'a>>,
        gamma: f64,
    ) -> Result<CudaTraceBatch, Error> {
        crate::returns::validate(gamma, 1.)?;
        self.attach(steps, Some(gamma))
    }

    fn attach<'a>(
        &self,
        steps: impl Into<VTraceUpload<'a>>,
        centered: Option<f64>,
    ) -> Result<CudaTraceBatch, Error> {
        snapshot(self).freeze(steps.into(), centered)
    }
}

struct Snapshot<'a> {
    client: &'a Client,
    actions: usize,
    players: usize,
    scores: &'a Buffer,
    policy: &'a Buffer,
    value: &'a Buffer,
    priced: Option<&'a Buffer>,
}

impl Snapshot<'_> {
    fn actions(&self, lanes: usize, data: Vec<f64>) -> Result<CudaTraceBatch, Error> {
        let n = data.len() / 5;
        let (batch, status) = self.lookup_actions(lanes, data);
        checked(self.client, status, n, 1, batch)
    }

    fn lookup_actions(&self, lanes: usize, data: Vec<f64>) -> (CudaTraceBatch, Buffer) {
        let n = data.len() / 5;
        let c = self.client;
        let batch = CudaTraceBatch::with_client(c.clone(), lanes, n, data);
        self.gather_actions(n, batch, None)
    }

    fn gather_actions(
        &self,
        n: usize,
        batch: CudaTraceBatch,
        saved: Option<&Buffer>,
    ) -> (CudaTraceBatch, Buffer) {
        let c = self.client;
        let status = Buffer::allocate::<u32>(c, n.div_ceil(32));
        lookup_actions::launch(
            c,
            CubeCount::Static(n.div_ceil(128) as u32, 1, 1),
            CubeDim::new(c, 128),
            self.actions,
            f64::MAX,
            self.scores.arg(),
            self.policy.arg(),
            self.value.arg(),
            batch.inputs(),
            status.arg(),
            saved.map(Buffer::arg).into(),
        );
        (batch, status)
    }

    fn shape(&self) -> (usize, usize, usize) {
        (self.value.len / self.players, self.actions, self.players)
    }

    fn freeze(
        &self,
        steps: VTraceUpload<'_>,
        centered: Option<f64>,
    ) -> Result<CudaTraceBatch, Error> {
        steps.send(self)?.attach(self, centered)
    }
}

fn snapshot(batch: &CudaDecisionBatch) -> Snapshot<'_> {
    Snapshot {
        client: &batch.client,
        actions: batch.actions,
        players: batch.players,
        // Vector labels have no mask. Every finite slot, including zero, is accepted.
        priced: batch.priced.as_ref(),
        scores: batch.scores.as_ref().unwrap_or(&batch.policy),
        policy: &batch.policy,
        value: &batch.value,
    }
}

fn scored(batch: &CudaRootBatch) -> Snapshot<'_> {
    Snapshot {
        client: &batch.client,
        actions: batch.actions,
        players: 1,
        priced: None,
        scores: &batch.scores,
        policy: &batch.policy,
        value: &batch.value,
    }
}

fn checked(
    c: &Client,
    status: Buffer,
    n: usize,
    players: usize,
    batch: CudaTraceBatch,
) -> Result<CudaTraceBatch, Error> {
    let bytes = c
        .read_one(status.handle)
        .map_err(|e| Error::Device(e.to_string()))?;
    crate::cuda::returns::check_lookup(&bytes, n, players)?;
    Ok(batch)
}
