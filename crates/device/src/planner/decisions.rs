//! Shared interpretation of a dense row for a compiled table or a live model batch.
use super::*;
use arbolearn::root::Rule;
mod report;
pub(super) use report::Report;

// The planner borrows the layout, leaving both the tree precision and the
// choice of CPU or CUDA inside its search function. A whole mask is checked
// per dispatch so wide action sets do not pay an indirect call per slot.
pub(super) trait Topology: Sync {
    fn actions(&self) -> usize;
    fn players(&self) -> usize;
    fn single_precision(&self) -> bool;
    fn append_prior(&self, root: &Root, dst: &mut Vec<f64>);
    fn actor(&self, state: usize) -> Option<usize>;
    fn accepts(&self, state: usize, slots: &[usize]) -> bool;
    fn needs_mask(&self, state: usize, count: usize, config: &Config) -> bool;
}

impl<F: Precision> Topology for PackedTable<F> {
    fn actions(&self) -> usize {
        self.actions
    }
    fn players(&self) -> usize {
        self.players
    }
    fn append_prior(&self, root: &Root, dst: &mut Vec<f64>) {
        crate::plan::append_prior(self, root, false, dst);
    }
    fn single_precision(&self) -> bool {
        F::SINGLE
    }
    fn actor(&self, state: usize) -> Option<usize> {
        if state >= self.states {
            return None;
        }
        let start = state * (self.actions + 2);
        if self.index.get(start + 1) != Some(&0) {
            return None;
        }
        Some(*self.index.get(start)? as usize)
    }
    fn needs_mask(&self, state: usize, count: usize, config: &Config) -> bool {
        // Dropping the last mask can put distinct roots in one CPU block.
        // Preserve the layout for hidden states and unequal capacities.
        // Singletons can skip search. A depth limit can make storage depend
        // on the number of candidates even with equal visit budgets.
        let budget = config.budget;
        if self.state_bytes != 0
            || count == 1
            || config.max_depth.is_some_and(|depth| depth < budget)
        {
            return true;
        }
        // Every remaining row reserves its root and one node per visit.
        // Preserve the index checks even when the new batch is smaller.
        let rows = crate::plan::CPU_ROWS.max(crate::kernel::model::batch::BLOCK);
        let nodes = rows.saturating_mul((budget as usize).saturating_add(1));
        let fields = self.actions + 6.max(1 + 4 * self.players);
        crate::table::size(nodes, fields).is_err()
            || self.priors(state).filter(|&w| w >= 0.).nth(count).is_some()
    }
    fn accepts(&self, state: usize, slots: &[usize]) -> bool {
        self.actor(state).is_some()
            && slots.iter().all(|&a| {
                a < self.actions
                    && self
                        .weights
                        .get(state * self.actions + a)
                        .is_some_and(|&w| w.into() >= 0.)
            })
    }
}

#[derive(Clone, Copy)]
pub(super) struct Decisions {
    pub(super) config: Config,
    pub(super) target: Target,
    pub(super) play: Play,
}

impl Decisions {
    pub(super) fn label(
        &self,
        table: &dyn Topology,
        roots: &[Root],
        mut results: Vec<Outcome>,
    ) -> Result<arbolearn::rl::PolicyBatch<Outcome>, Error> {
        if results.len() != roots.len() {
            return Err(Error::Dimensions);
        }
        if self.target == Target::Improved && !table.single_precision() {
            return Ok(results.into());
        }
        let priced = matches!(self.target, Target::Prior(u) if u.charges());
        let mut costs = Vec::new();
        let mut mask = Vec::new();
        let mut priors = Vec::new();
        for (row, (out, root)) in results.iter_mut().zip(roots).enumerate() {
            if matches!(self.target, Target::Prior(_)) {
                priors.clear();
                table.append_prior(root, &mut priors);
            }
            let cost = Report {
                actor: table.actor(root.state).ok_or(Error::Root { row })?,
                recommendation: out.action,
                visits: &out.visits,
                scores: &out.qvalues,
                priors: &priors,
                policy: &mut out.improved,
                value: &mut out.policy_value,
            }
            .apply(self.target, &mut mask)
            .map_err(|e| crate::targets::row_error(row, e))?;
            if priced {
                costs.push(cost);
            }
        }
        if priced {
            Ok(results.into_iter().zip(costs).collect())
        } else {
            Ok(results.into())
        }
    }

    // The caller checks that actions form a nonempty set. A materialization has no search seed or root exclusions to build.
    pub(super) fn validate_slots<S>(
        table: &dyn Topology,
        row: usize,
        state: usize,
        observation: &Discrete<S, usize>,
    ) -> Result<(), Error> {
        if !table.accepts(state, &observation.actions) {
            return Err(Error::Root { row });
        }
        Ok(())
    }

    pub(super) fn root<S>(
        &self,
        table: &dyn Topology,
        row: usize,
        state: usize,
        observation: &Discrete<S, usize>,
        rng: &Rng,
    ) -> Result<Root, Error> {
        observation
            .check_actions()
            .map_err(|_| Error::Root { row })?;
        Self::validate_slots(table, row, state, observation)?;
        let mut root = Root::new(state);
        // The actions are distinct and legal. If there is no further legal
        // slot (including zero priors), the table supplies the exact mask.
        let width = table.actions();
        let count = observation.actions.len();
        if count < width && table.needs_mask(state, count, &self.config) {
            let mut blocked = vec![true; width];
            for &a in &observation.actions {
                *blocked.get_mut(a).ok_or(Error::Root { row })? = false;
            }
            root.exclude = blocked
                .into_iter()
                .enumerate()
                .filter_map(|(i, b)| b.then_some(i))
                .collect();
        }
        if self.config.gumbel_scale > 0.0 {
            root.seed = Some(rng.clone().next_u64() ^ self.config.seed);
        }
        Ok(root)
    }

    pub(super) fn live_roots<'a, S>(
        &self,
        table: &dyn Topology,
        observations: &[&Discrete<S, usize>],
        streams: impl Iterator<Item = &'a Rng>,
    ) -> Result<Vec<Root>, Error> {
        observations
            .iter()
            .zip(streams)
            .enumerate()
            .map(|(row, (obs, rng))| self.root(table, row, row, obs, rng))
            .collect()
    }

    pub(super) fn check_query<S>(
        row: usize,
        query: &ActionQuery<'_, Discrete<S, usize>, usize>,
    ) -> Result<(), Error> {
        if query
            .action
            .is_some_and(|a| !query.observation.actions.contains(a))
        {
            return Err(Error::Root { row });
        }
        Ok(())
    }

    pub(super) fn estimates<S, U: Utility>(
        &self,
        queries: &[ActionQuery<'_, Discrete<S, usize>, usize>],
        results: arbolearn::rl::PolicyBatch<Outcome>,
        read: impl Fn(&[f64]) -> Option<U>,
    ) -> Result<arbolearn::rl::PolicyBatch<ActionEstimate<U>>, Error> {
        if results.len() != queries.len() {
            return Err(Error::Dimensions);
        }
        if U::fixed_sum().is_some()
            && matches!(self.target, Target::Prior(u) if u.value == arbolearn::root::PriorValue::Soft)
        {
            return Err(Error::Config);
        }
        results
            .into_rows()
            .zip(queries)
            .enumerate()
            .map(|(row, ((out, cost), q))| {
                self.estimate(row, &out, q.action, &read).map(|v| (v, cost))
            })
            .collect()
    }

    fn estimate<U: Utility>(
        &self,
        row: usize,
        out: &Outcome,
        action: Option<&usize>,
        read: impl Fn(&[f64]) -> Option<U>,
    ) -> Result<ActionEstimate<U>, Error> {
        let invalid = || Error::Root { row };
        let value = read(&out.policy_value).ok_or_else(invalid)?;
        let Some(&a) = action else {
            return Ok(ActionEstimate::bootstrap(value));
        };
        if out.action.is_none()
            || (matches!(self.target, Target::Weighted(_) | Target::Prior(_))
                && out.visits.get(a).copied().unwrap_or_default() == 0)
        {
            return Err(invalid());
        }
        Ok(ActionEstimate {
            value,
            q: read(out.qvalues.get(a).ok_or_else(invalid)?).ok_or_else(invalid)?,
            probability: crate::results::sample_probability(&out.improved, a)
                .ok_or_else(invalid)?,
        })
    }

    // Count the final support lazily. A visited slot can have zero probability
    // precisely because the exploration share underflowed.
    pub(super) fn validate_sampling(
        &self,
        widths: impl Iterator<Item = usize>,
    ) -> Result<(), Error> {
        if self.play == Play::Improved
            && let Target::Weighted(rule @ Rule::EpsilonGreedy(epsilon)) = self.target
            && epsilon > 0.
        {
            for (row, width) in widths.enumerate() {
                rule.validate_sampling(width)
                    .map_err(|e| crate::targets::row_error(row, e))?;
            }
        }
        Ok(())
    }

    // Stage the actual post-draw streams. A probability boundary can require a second word, and one bad row must leave the entire batch untouched.
    pub(super) fn choose<'b>(
        &self,
        results: PolicyBatch<Outcome>,
        mut streams: impl ExactSizeIterator<Item = &'b mut Rng>,
    ) -> Result<PolicyBatch<Choice>, Error> {
        let n = results.len();
        if streams.len() != n {
            return Err(Error::Dimensions);
        }
        self.validate_sampling(
            results
                .estimates()
                .iter()
                .map(|out| out.visits.iter().filter(|&&n| n > 0).count()),
        )?;
        let noisy = self.config.gumbel_scale > 0.;
        let random = noisy || self.play == Play::Improved;
        let mut pending = Vec::with_capacity(if random && n > 1 { n } else { 0 });
        let choices = results.try_map(|row, info, _| {
            let rng = streams.next().ok_or(Error::Dimensions)?;
            let recommended = info.action.ok_or(Error::Root { row })?;
            let mut next = rng.clone();
            if noisy {
                next.next_u64();
            }
            let (action, _) = self
                .play
                .draw_slot(Some(recommended), &info.improved, &mut next)
                .ok_or(Error::Root { row })?;
            if random {
                if n == 1 {
                    *rng = next;
                } else {
                    pending.push((rng, next));
                }
            }
            Ok::<_, Error>(Decision { action, info })
        })?;
        for (rng, next) in pending {
            *rng = next;
        }
        Ok(choices)
    }
}

#[cfg(test)]
mod menus;

#[cfg(test)]
#[test]
fn quantiles_commit_the_actual_number_of_words_only_on_batch_success() {
    let decisions = Decisions {
        play: Play::Improved,
        config: Config::default(),
        target: Target::Improved,
    };
    let outcome = |improved: Vec<f64>| Outcome {
        action: Some(1),
        improved,
        visits: vec![1, 2],
        value: vec![0.],
        policy_value: vec![0.],
        qvalues: vec![vec![0.], vec![0.]],
    };
    let row = outcome(vec![2f64.powi(-80), 1.]);
    let mut streams = [Rng::from_state([0, 1, 0, 0]).unwrap(), Rng::new(8)];
    let mut expected = streams.clone();
    let sampling = Decisions {
        target: Rule::EpsilonGreedy(f64::from_bits(1)).into(),
        ..decisions
    };
    let pair = outcome(vec![0., 1.]);
    let mut single = pair.clone();
    single.visits[0] = 0;
    let mut borrowed = 0;
    assert_eq!(
        sampling.choose(
            vec![single, pair].into(),
            streams.iter_mut().inspect(|_| borrowed += 1)
        ),
        Err(Error::Config)
    );
    assert_eq!(borrowed, 0);
    assert_eq!(streams, expected);
    assert_eq!(
        decisions.choose(vec![row.clone()].into(), streams.iter_mut()),
        Err(Error::Dimensions)
    );
    assert_eq!(
        decisions.choose(
            vec![row.clone(), outcome(vec![0., 0.])].into(),
            streams.iter_mut()
        ),
        Err(Error::Root { row: 1 })
    );
    assert_eq!(streams, expected);
    let choices = decisions
        .choose(vec![row.clone(), row.clone()].into(), streams.iter_mut())
        .unwrap()
        .into_estimates();
    assert_eq!(choices[0].action, 0);
    assert_eq!(choices[1].action, 1);
    expected[0].next_u64();
    expected[0].next_u64();
    expected[1].next_u64();
    assert_eq!(streams, expected);
    let mut single = Rng::from_state([0, 1, 0, 0]).unwrap();
    assert_eq!(
        decisions
            .choose(vec![row].into(), std::iter::once(&mut single))
            .unwrap()
            .into_estimates()[0],
        choices[0]
    );
    assert_eq!(single, streams[0]);
}
