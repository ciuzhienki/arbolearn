//! Attach recorded decisions to a frozen table of scores without materializing per-step policies.

use super::{TraceBatch, dimensions};
use crate::{Error, RootScores, targets};

mod direct;
mod joint;
mod recorded;
use arbolearn::{
    rl::returns::{Error as TraceError, VTrace},
    root::{PolicyCost, Rule},
    utility::{Backup, GeneralSum},
};
pub use joint::{DecisionBatch, SharedColumn};
pub use recorded::DecisionSteps;

/// Build V-trace state targets or advantages from sampled trajectories and the **current** decisions of a search. Each decision uses one `[step, lane]` entry. With [`crate::VectorTargets::vtrace`] or vector advantages, rewards and bootstrap values also have a trailing player axis. One root can supply estimates for many decisions.
///
/// To convert typed transitions use [`DecisionSteps::from_transitions`]. For a continuing step the next decision in that lane supplies the baseline. End a trajectory with discount zero. At a time limit use a live discount and mark a cut. Supply either `bootstrap` values or `bootstrap_roots` pointing to the final observations before reset. The latter refreshes the predictions at each lookup. A live last step in the window always bootstraps. With independent estimates of both endpoints see [`super::VTraceColumns`].
///
/// ```
/// use arbolearn::root::Rule;
/// use arbolearn_device::VTraceSteps;
///
/// let steps = VTraceSteps {
///     lanes: 1, rewards: &[1., 8.], discounts: &[1., 0.],
///     roots: None, actions: &[0, 1], behavior: &[0.5, 1.],
///     cuts: None, bootstrap: None, bootstrap_roots: None,
/// };
/// // Uniform first-visit policy. V = [3, 2], rho = [1, 0.5].
/// let path=steps.from_scores(2, &[2., 4., 1., 3.], None, None, Rule::Visits, 1)?;
/// assert_eq!(path.run(0.5, 1.)?, [3.5, 5.]);
/// let edges=steps.advantages_from_scores(2, &[2., 4., 1., 3.], None, None, Rule::Visits, 0.5, 1)?;
/// assert_eq!(edges.run(1., 1.)?, [0.5, 3.]);
/// # Ok::<(),arbolearn_device::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct VTraceSteps<'a, Number = f64, Index = u32, Flag = bool> {
    pub lanes: usize,
    pub rewards: &'a [Number],
    /// Task discounts before gamma.
    pub discounts: &'a [Number],
    /// Current root indices, or one root per step and lane in time-major order.
    pub roots: Option<&'a [Index]>,
    /// Current action slot, including terminal transitions.
    pub actions: &'a [Index],
    /// Probability of the current slot at collection, in `(0,1]`.
    pub behavior: &'a [Number],
    /// Stop before the next decision in this lane. The last row always cuts.
    pub cuts: Option<&'a [Flag]>,
    /// Value just after this action, used only at cuts with positive effective discount. All other entries are ignored.
    pub bootstrap: Option<&'a [Number]>,
    /// Instead of fixed values, index the current search snapshot at live cuts and the last step. Shape `[steps, lanes]`. Point to the final observation before reset. Other indices are ignored.
    pub bootstrap_roots: Option<&'a [Index]>,
}

impl<N, I, F> VTraceSteps<'_, N, I, F> {
    pub(crate) fn check_layout(&self, rows: usize, players: usize) -> Result<(), Error> {
        let n = self.actions.len();
        dimensions(n, self.lanes)?;
        if rows == 0
            || players == 0
            || n.checked_mul(players) != Some(self.rewards.len())
            || self.discounts.len() != n
            || self.behavior.len() != n
            || self.roots.map_or(n != rows, |x| x.len() != n)
            || self.cuts.is_some_and(|x| x.len() != n)
            || self
                .bootstrap_roots
                .is_some_and(|x| self.bootstrap.is_some() || x.len() != n)
            || self
                .bootstrap
                .is_some_and(|x| x.len() != self.rewards.len())
        {
            return Err(Error::Dimensions);
        }
        dimensions(self.rewards.len(), self.lanes * players)
    }
}

enum Next<const W: usize> {
    Follow(usize),
    Bootstrap(usize),
    Cut(Option<[f64; W]>),
}

struct Decision<const W: usize> {
    // The baseline may include a player coordinate. The slot always uses the single shared policy.
    baseline: usize,
    slot: usize,
    step: Backup<GeneralSum<W>>,
    behavior: f64,
    next: Next<W>,
}

struct Branch<const W: usize> {
    current: VTrace<GeneralSum<W>>,
    cost: PolicyCost,
    step: Backup<GeneralSum<W>>,
    next: GeneralSum<W>,
    follow: bool,
}

#[inline(always)]
fn state_target<const W: usize>(row: Branch<W>) -> Result<[[f64; W]; 4], TraceError> {
    let edge = row.current.edge_with_cost(row.step, row.cost)?;
    let zero = [0.; W];
    if edge.discount == 0. {
        return Ok([edge.reward.0, zero, zero, zero]);
    }
    let next = row.next.0;
    if !next.iter().all(|v| v.is_finite()) {
        return Err(TraceError::NonFinite);
    }
    // The following decision uses this very same prediction as its baseline.
    let c = if row.follow { [1.; W] } else { zero };
    Ok([edge.reward.0, [edge.discount; W], next, c])
}

fn advantage<const W: usize>(
    gamma: f64,
) -> impl Fn(Branch<W>) -> Result<[[f64; W]; 2], TraceError> + Sync {
    move |row| {
        let edge = row
            .current
            .advantage_edge_with_cost(row.step, gamma, row.next, row.cost)?;
        Ok([
            edge.reward.0,
            [if row.follow { edge.discount } else { 0. }; W],
        ])
    }
}

impl<const W: usize> Decision<W> {
    #[inline(always)]
    fn evaluate<const P: usize>(
        self,
        row: usize,
        values: &[[f64; W]],
        target: f64,
        cost: PolicyCost,
        build: impl Fn(Branch<W>) -> Result<[[f64; W]; P], TraceError>,
    ) -> Result<[[f64; W]; P], Error> {
        let value = |id: usize| values.get(id).copied().ok_or(Error::Dimensions);
        let current = VTrace {
            value: GeneralSum(value(self.baseline)?),
            target,
            behavior: self.behavior,
        };
        let (next, follow) = match self.next {
            Next::Follow(id) => (value(id)?, true),
            Next::Bootstrap(id) => (values.get(id).copied().unwrap_or([f64::NAN; W]), false),
            Next::Cut(v) => (v.unwrap_or([f64::NAN; W]), false),
        };
        build(Branch {
            current,
            cost,
            step: self.step,
            next: GeneralSum(next),
            follow,
        })
        .map_err(|_| Error::Transition { row })
    }
}

impl VTraceSteps<'_> {
    /// Reuse a frozen search. Only visited slots are eligible, even if a target would put zero mass on the recorded action.
    pub fn from_search(
        self,
        roots: &RootScores,
        rule: Rule,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.from_scores(
            roots.actions,
            &roots.scores,
            Some(&roots.visits),
            Some(&roots.eligible),
            rule,
            workers,
        )
    }

    /// Freeze the baseline and likelihood of each current decision from one table. V-trace clips both importance weights at one.
    ///
    /// # Errors
    ///
    /// Checks the same scores and rules as [`crate::TargetColumns::from_scores_parallel`]. Requires a valid shape, root and eligible action at every decision, finite rewards, valid task discounts and behavior probabilities, and finite used bootstrap values.
    pub fn from_scores(
        self,
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.from_roots(targets::RootReadout {
            actions,
            scores,
            visits,
            eligible,
            rule,
            workers,
            critic: None,
        })
    }

    /// As [`Self::from_scores`] with an optional separate critic. Use its expectation for each bootstrap.
    pub fn from_roots(self, table: targets::RootReadout<'_>) -> Result<TraceBatch, Error> {
        self.resolve(table, state_target)
    }

    /// Center each sampled branch on the current and successor search values. Gamma is fixed here. Scan with `run(1., lambda)`. A cut keeps its bootstrap but ends the path.
    ///
    /// # Errors
    ///
    /// As for [`Self::advantages_from_scores`].
    pub fn advantages_from_search(
        self,
        roots: &RootScores,
        rule: Rule,
        gamma: f64,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.advantages_from_scores(
            roots.actions,
            &roots.scores,
            Some(&roots.visits),
            Some(&roots.eligible),
            rule,
            gamma,
            workers,
        )
    }

    /// Freeze ordinary [`VTrace::advantage_edge`] backups directly from the current score table. Use [`TraceBatch::run`] with gamma one and the desired lambda. Matching collection and target probabilities give generalized advantage estimates.
    ///
    /// # Errors
    ///
    /// Checks the same decisions as [`Self::from_scores`], plus gamma and the centered rewards. A zero effective discount after applying gamma ignores the bootstrap.
    #[allow(clippy::too_many_arguments)]
    pub fn advantages_from_scores(
        self,
        actions: usize,
        scores: &[f64],
        visits: Option<&[u32]>,
        eligible: Option<&[bool]>,
        rule: Rule,
        gamma: f64,
        workers: usize,
    ) -> Result<TraceBatch, Error> {
        self.advantages_from_roots(
            targets::RootReadout {
                actions,
                scores,
                visits,
                eligible,
                rule,
                workers,
                critic: None,
            },
            gamma,
        )
    }

    /// As [`Self::advantages_from_scores`] with a separate critic if supplied. Use the same expected values for centering and for bootstraps.
    pub fn advantages_from_roots(
        self,
        table: targets::RootReadout<'_>,
        gamma: f64,
    ) -> Result<TraceBatch, Error> {
        super::validate(gamma, 1.)?;
        self.resolve(table, advantage(gamma))
    }

    fn resolve<const P: usize>(
        self,
        table: targets::RootReadout<'_>,
        build: impl Fn(Branch<1>) -> Result<[[f64; 1]; P], TraceError> + Sync,
    ) -> Result<TraceBatch, Error> {
        let targets = self.select(table)?;
        self.resolve_selected(table, &targets, build)
    }

    fn select(self, table: targets::RootReadout<'_>) -> Result<targets::Selected, Error> {
        self.check_layout(table.rows()?, 1)?;
        table.select(self.rewards.len(), self.roots, |i| {
            self.actions.get(i).copied().unwrap_or_default() as usize
        })
    }

    fn resolve_selected<const P: usize>(
        self,
        table: targets::RootReadout<'_>,
        targets: &targets::Selected,
        build: impl Fn(Branch<1>) -> Result<[[f64; 1]; P], TraceError> + Sync,
    ) -> Result<TraceBatch, Error> {
        let workers = super::gather_workers(table.workers, table.scores.len(), self.rewards.len());
        let eligible = table.eligible;
        self.assemble::<P, 1>(
            targets.value.len(),
            table.actions,
            1,
            workers,
            |row, decision| {
                let slot = decision.slot;
                if eligible.is_some_and(|flags| flags.get(slot) != Some(&true)) {
                    return Err(Error::Transition { row });
                }
                decision.evaluate(
                    row,
                    targets.value.as_chunks::<1>().0,
                    targets.probability(row, slot)?,
                    PolicyCost::default(),
                    &build,
                )
            },
        )
    }

    // Every column length was checked. Search snapshots bound rows*actions and the trace dimension check bounds i+lanes.
    #[allow(clippy::indexing_slicing)]
    fn assemble<const P: usize, const W: usize>(
        self,
        rows: usize,
        actions: usize,
        players: usize,
        workers: usize,
        resolve: impl Fn(usize, Decision<W>) -> Result<[[f64; W]; P], Error> + Sync,
    ) -> Result<TraceBatch, Error> {
        if !players.is_multiple_of(W) {
            return Err(Error::Dimensions);
        }
        let groups = players / W;
        let rewards = self.rewards.as_chunks::<W>().0;
        let bootstrap = self.bootstrap.map(|x| x.as_chunks::<W>().0);
        let root = |i: usize| self.roots.map_or(i, |x| x[i] as usize);
        // One physical lane expands to adjacent scalar scan lanes. The likelihood, cuts, and actions are shared by all players.
        TraceBatch::gather_groups::<false, P, W>(rewards.len(), self.lanes * groups, workers, |i| {
            let row = i / groups;
            let group = i % groups;
            let id = root(row);
            let slot = self.actions[row] as usize;
            let behavior = self.behavior[row];
            let step = Backup {
                reward: GeneralSum(rewards[i]),
                discount: self.discounts[row],
            };
            // `VTrace` validates the reward, discount, and probabilities in the shared branch constructor.
            if id >= rows || slot >= actions {
                return Err(Error::Transition { row });
            }
            let next = if step.discount == 0.
                || row + self.lanes >= self.actions.len()
                || self.cuts.is_some_and(|x| x[row])
            {
                if let Some(ids) = self.bootstrap_roots {
                    // Lookup validates a missing value only if the clipped branch stays live.
                    let id = ids[row] as usize;
                    Next::Bootstrap(if id < rows {
                        id * groups + group
                    } else {
                        usize::MAX
                    })
                } else {
                    Next::Cut(bootstrap.map(|x| x[i]))
                }
            } else {
                // A future decision validates its own index, even after a reset. Until then a safe placeholder preserves the first error in flat time order. No invalid batch can reach a scan.
                Next::Follow(root(row + self.lanes).min(rows - 1) * groups + group)
            };
            resolve(
                row,
                Decision {
                    baseline: id * groups + group,
                    slot: id * actions + slot,
                    step,
                    behavior,
                    next,
                },
            )
        })
    }
}
