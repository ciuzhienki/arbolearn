//! A batch of fixed-width model trees, retained independently of the model.

pub(crate) mod estimates;
mod prior;
pub(crate) mod ranked;
pub use ranked::RevaluedRoot;

use std::sync::Arc;

use crate::{
    Columns, Error, RootScores,
    kernel::revalue,
    plan::{HEADER, Plan},
    results::{Output, Planes, Row},
    workers::Workers,
};
use arbolearn::{
    rl::{Discrete, control::Scores},
    root::Rule,
    utility::Utility,
};

/// One policy per root and its expected payoff in each player's fixed coordinate. The acting player can vary between rows.
#[derive(Debug, Clone, PartialEq)]
pub struct VectorTargets<Column = Vec<f64>> {
    pub actions: usize,
    pub players: usize,
    /// Row-major `[batch, actions]` with zero mass on unvisited actions.
    pub policy: Column,
    /// Row-major `[batch, players]` in the model's original player order.
    pub value: Column,
}

struct Block {
    header: [u32; HEADER],
    expanded: Vec<u32>,
    tree: Vec<u32>,
    data: Planes,
}

struct Pass<'a> {
    header: &'a [u32],
    tree: &'a [u32],
    frozen: &'a [f32],
    data: &'a mut [f64],
}

/// Re-evaluate the same visited edges without sampling, model calls, or changing the original report.
///
/// Construct with [`crate::Table::search_forest`], [`crate::F32Table::search_forest`], [`crate::Recurrent::search_forest`] or [`crate::BatchedModel::search_forest`]. The forest owns numeric tree storage. Drop it to release that storage. An ordinary search can release each block as soon as it reports its roots.
///
/// ```
/// use arbolearn_device::{Config, Edge, Root, State, Table};
/// use arbolearn::root::Rule;
/// let slot = |reward| Some(Edge {child:1, prior:1., reward:vec![reward], discount:0.});
/// let table = Table::new(&[
///     State{player:0,chance:false,value:vec![0.],actions:vec![slot(2.),slot(4.)]},
///     State{player:0,chance:false,value:vec![0.],actions:vec![None,None]},
/// ])?;
/// let mut forest = table.search_forest(&[Root::new(0)], Config::default(), 1)?;
/// let roots = forest.revalue(0,Rule::Visits)?;
/// assert_eq!(roots.values(Rule::GREEDY,1)?, [4.]);
/// assert_eq!(roots.values(Rule::EpsilonGreedy(1.),1)?, [3.]);
/// let labels = forest.targets(Rule::Visits, Rule::GREEDY)?;
/// assert_eq!(labels.policy, [0., 1.]);
/// assert_eq!(labels.value, [4.]);
/// # Ok::<(), arbolearn_device::Error>(())
/// ```
pub struct Forest {
    original: Arc<Columns>,
    blocks: Vec<Block>,
    pub(crate) single: bool,
    // For a one-step batch the report already contains every backed-up edge. Keep only the identity of each decision maker.
    actors: Vec<u32>,
}

impl Output for Forest {
    fn allocate(batch: usize, actions: usize, players: usize) -> Self {
        Self {
            original: Arc::new(Columns::allocate(batch, actions, players)),
            blocks: Vec::new(),
            single: false,
            actors: Vec::new(),
        }
    }
    fn write(&mut self, row: Row<'_, impl Copy + Into<f64>>) {
        Arc::make_mut(&mut self.original).write(row);
    }
    fn append_group(&mut self, group: Self) {
        Arc::make_mut(&mut self.original).append_group(Arc::unwrap_or_clone(group.original));
        self.single = group.single;
        self.blocks.extend(group.blocks);
        self.actors.extend(group.actors);
    }
    fn retain(
        &mut self,
        plan: &Plan,
        result: &[u32],
        tree: Vec<u32>,
        data: Planes,
    ) -> Result<(), Error> {
        self.single = matches!(data, Planes::Single(_));
        let rows = self.original.action.len();
        if plan.root_only {
            let start = (3 + self.original.actions) * rows;
            self.actors
                .extend_from_slice(result.get(start..start + rows).ok_or(Error::Dimensions)?);
            return Ok(());
        }
        self.blocks.push(Block {
            header: plan
                .params
                .first_chunk()
                .copied()
                .ok_or(Error::Dimensions)?,
            expanded: result
                .get(2 * rows..3 * rows)
                .ok_or(Error::Dimensions)?
                .to_vec(),
            tree,
            data,
        });
        Ok(())
    }
}

impl Forest {
    /// The original search report, including any completed estimates for unvisited actions.
    pub fn columns(&self) -> &Columns {
        &self.original
    }

    /// Share the immutable original report across revaluations, or keep it after dropping all tree storage. Every handle shares the same six columns.
    #[must_use]
    pub fn shared_columns(&self) -> Arc<Columns> {
        Arc::clone(&self.original)
    }

    /// Release the trees and keep the original decisions. This copies the report only if a [`Self::shared_columns`] handle is still live.
    pub fn into_columns(self) -> Columns {
        Arc::unwrap_or_clone(self.original)
    }

    /// Bytes retained beyond the root report, excluding block metadata. A horizon of one needs only four bytes per root for the actor. Single-precision trees use temporary double buffers for one Q per node and player, plus one weight per root action, for each active block.
    pub fn tree_bytes(&self) -> usize {
        self.actors.len() * size_of::<u32>()
            + self
                .blocks
                .iter()
                .map(|b| {
                    b.tree.len() * size_of::<u32>()
                        + match &b.data {
                            Planes::Single(v) => size_of_val(v.as_slice()),
                            Planes::Double(v) => size_of_val(v.as_slice()),
                        }
                })
                .sum::<usize>()
    }

    /// Back up the visited subtree again as in [`arbolearn::model::ModelOutcome::revalue`]. Each interior decision uses its own player's coordinate. By default, chance probabilities are conditional on covered outcomes. Supply a [`arbolearn::root::TreeRule`] to preserve afterstate predictions or let an actor keep the initial estimate at an incomplete interior decision. An unexpanded leaf keeps its value. The stored edge already includes any trace decay.
    ///
    /// The returned table contains `player`'s coordinate for each **visited** root action. Choose a separate outer rule with [`RootScores::targets`]. Repeated calls can change player or interior rule. The caller owns each result. Missing branches and optimistic leaves can bias these estimates.
    ///
    /// # Errors
    ///
    /// Every root must be a decision with a completed visit. Rejects out-of-range players, invalid rules, too few visited choices for an elite rule at an interior decision, and non-finite returns. A prior update with no positive mass on the visited moves of an interior decision returns `Error::Root { row }`.
    pub fn revalue(
        &mut self,
        player: usize,
        interior: impl Into<arbolearn::root::TreeRule>,
    ) -> Result<RootScores, Error> {
        self.revalue_parallel(player, interior, 1)
    }

    /// As [`Self::revalue`], using at most `workers` CPU threads.
    ///
    /// # Errors
    ///
    /// Also rejects zero workers.
    pub fn revalue_parallel(
        &mut self,
        player: usize,
        interior: impl Into<arbolearn::root::TreeRule>,
        workers: usize,
    ) -> Result<RootScores, Error> {
        let eligible = self.original.visited(player)?;
        let scores = self.pass(Some(player), interior, workers)?;
        Ok(RootScores {
            actions: self.original.actions,
            scores,
            eligible,
            visits: self.original.visits.clone(),
        })
    }

    /// Keep a fixed policy and all the baselines for repeated [`crate::VTraceSteps`] recordings. The snapshot is independent of the forest.
    ///
    /// # Errors
    ///
    /// As for [`Self::targets`]. Also checks each policy row and payoff.
    pub fn decisions(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
    ) -> Result<crate::DecisionBatch, Error> {
        self.decisions_parallel(interior, root, 1)
    }

    /// As [`Self::decisions`], with a limit on CPU workers during revaluation. A limit of zero is invalid.
    pub fn decisions_parallel(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
        workers: usize,
    ) -> Result<crate::DecisionBatch, Error> {
        self.targets_parallel(interior, root, workers)?.try_into()
    }

    /// Fit `root` to each acting player's visited actions after a pass with `interior`. All players share the resulting policy. Their expected returns stay in the original player order, even if the next decision has a different actor.
    ///
    /// Use [`Self::revalue`] to compare several root rules on a fixed coordinate. This method computes the whole value vector with a single tree pass.
    ///
    /// # Errors
    ///
    /// As for [`Self::revalue`]. Each root must also support the requested root rule.
    pub fn targets(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
    ) -> Result<VectorTargets, Error> {
        self.targets_parallel(interior, root, 1)
    }

    /// As [`Self::targets`], using at most `workers` CPU threads. Zero workers is an error.
    pub fn targets_parallel(
        &mut self,
        interior: impl Into<arbolearn::root::TreeRule>,
        root: Rule,
        workers: usize,
    ) -> Result<VectorTargets, Error> {
        let rules = arbolearn::root::TreePolicy::new(interior, root);
        self.read_labels(rules.into(), &[], workers)
    }

    pub(crate) fn read_labels(
        &mut self,
        rules: arbolearn::root::TreeReadout,
        priors: &[f64],
        workers: usize,
    ) -> Result<VectorTargets, Error> {
        let (policy, value) = self.project_rows(rules, priors, &[], workers, false)?;
        Ok(VectorTargets {
            actions: self.original.actions,
            players: self.original.players,
            policy,
            value,
        })
    }

    // The planner already checked each observation against its initial prediction. A Scorer must cover every observed slot in caller order.
    pub(crate) fn score<S, U: Utility>(
        &mut self,
        observations: &[&Discrete<S, usize>],
        interior: impl Into<arbolearn::root::TreeRule>,
        workers: usize,
    ) -> Result<Vec<Scores<usize, U>>, Error> {
        let players = self.original.players;
        let actions = self.original.actions;
        if usize::from(U::PLAYERS) != players || observations.len() != self.original.action.len() {
            return Err(Error::Dimensions);
        }
        for (row, (obs, visits)) in observations
            .iter()
            .zip(self.original.visits.chunks_exact(actions))
            .enumerate()
        {
            if obs
                .actions
                .iter()
                .any(|&a| visits.get(a).is_none_or(|&n| n == 0))
            {
                return Err(Error::Root { row });
            }
        }
        let interior = interior.into();
        interior.check_for::<U>().map_err(|_| Error::Config)?;
        let scores = self.pass(None, interior, workers)?;
        observations
            .iter()
            .zip(self.decision_actors())
            .zip(scores.chunks_exact(actions * players))
            .map(|((obs, actor), row)| {
                let player = actor.try_into().map_err(|_| Error::Dimensions)?;
                let values = obs
                    .actions
                    .iter()
                    .map(|&a| {
                        let range = a * players..(a + 1) * players;
                        let value = row
                            .get(range)
                            .and_then(crate::results::coordinates)
                            .ok_or(Error::Dimensions)?;
                        Ok((a, value))
                    })
                    .collect::<Result<_, Error>>()?;
                Ok(Scores { player, values })
            })
            .collect()
    }

    fn pass(
        &mut self,
        player: Option<usize>,
        interior: impl Into<arbolearn::root::TreeRule>,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        self.pass_profile(
            player,
            arbolearn::root::TreeProfile::from(interior.into()),
            workers,
        )
    }

    fn pass_profile(
        &mut self,
        player: Option<usize>,
        profile: arbolearn::root::TreeProfile,
        workers: usize,
    ) -> Result<Vec<f64>, Error> {
        let parameters = |rule| -> Result<_, Error> {
            let (mode, parameter, k, trace_decay, prior_limit) =
                crate::targets::tree_parameters(rule, self.original.players)?;
            Ok(revalue::settings(
                mode,
                parameter,
                k,
                trace_decay,
                prior_limit,
            ))
        };
        let own = parameters(profile.root_player)?;
        let others = parameters(profile.others)?;
        let stride = self.original.actions
            * if player.is_some() {
                1
            } else {
                self.original.players
            };
        let player = player.unwrap_or(self.original.players);
        let mut scores = vec![0.; self.original.action.len() * stride];
        if !self.actors.is_empty() {
            if workers == 0 {
                return Err(Error::Config);
            }
            let count = self.original.players;
            let width = if player == count { count } else { 1 };
            for ((&n, q), dst) in self
                .original
                .visits
                .iter()
                .zip(self.original.qvalues.chunks_exact(count))
                .zip(scores.chunks_exact_mut(width))
            {
                if n > 0 {
                    if player == count {
                        dst.copy_from_slice(q);
                    } else {
                        dst.fill(*q.get(player).ok_or(Error::Dimensions)?);
                    }
                }
            }
            return Ok(scores);
        }
        let mut rest = scores.as_mut_slice();
        self.evaluate(
            workers,
            |_, n| rest.split_off_mut(..n * stride).ok_or(Error::Dimensions),
            |block, row, n, dst| {
                revalue::row(
                    block.header,
                    row,
                    n,
                    block.tree,
                    block.frozen,
                    block.data,
                    player,
                    own,
                    others,
                    dst,
                )
            },
        )?;
        Ok(scores)
    }

    // A mixed-budget batch can split anywhere, even before its final block.
    // Derive all row offsets and output ranges from the retained trees.
    fn evaluate<T: Send>(
        &mut self,
        workers: usize,
        mut outputs: impl FnMut(usize, usize) -> Result<T, Error>,
        run: impl Fn(&mut Pass<'_>, usize, u32, &mut T) -> u32 + Sync,
    ) -> Result<(), Error> {
        if workers == 0 {
            return Err(Error::Config);
        }
        let rows = self.original.action.len();
        let mut status = vec![0; rows];
        let mut remaining = status.as_mut_slice();
        let mut jobs = Vec::with_capacity(self.blocks.len());
        for block in &mut self.blocks {
            let n = block.expanded.len();
            let dst = outputs(rows - remaining.len(), n)?;
            let codes = remaining.split_off_mut(..n).ok_or(Error::Dimensions)?;
            jobs.push((block, dst, codes));
        }
        if !remaining.is_empty() || jobs.is_empty() {
            return Err(Error::Dimensions);
        }
        Workers::new(workers.min(jobs.len())).each(jobs.into_iter(), |(block, mut dst, codes)| {
            let mut scratch;
            let (frozen, data) = match &mut block.data {
                Planes::Double(values) => (&[][..], values.as_mut_slice()),
                Planes::Single(values) => {
                    scratch = vec![0.; revalue::scratch_len(&block.header)];
                    (values.as_slice(), scratch.as_mut_slice())
                }
            };
            let mut pass = Pass {
                header: &block.header,
                tree: &block.tree,
                frozen,
                data,
            };
            for (row, code) in codes.iter_mut().enumerate() {
                *code = block
                    .expanded
                    .get(row)
                    .copied()
                    .map_or(1, |n| run(&mut pass, row, n, &mut dst));
            }
        });
        for (row, code) in status.into_iter().enumerate() {
            check_pass(row, code)?;
        }
        Ok(())
    }
}

pub(crate) fn check_pass(row: usize, code: u32) -> Result<(), Error> {
    match code {
        0 => Ok(()),
        1 => Err(Error::Config),
        3 => Err(Error::Root { row }),
        _ => Err(Error::Numerical { row }),
    }
}
