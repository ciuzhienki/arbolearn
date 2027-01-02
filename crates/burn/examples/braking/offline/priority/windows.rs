//! Refresh only the sampled paths. Keep the model, replay data and
//! optimizer schedule fixed when changing the successor evaluator.

use super::super::{View, simulator};

#[path = "windows/selection.rs"]
mod selection;
use super::{
    BATCH, Dqn, GAMMA, Mlp, PrioritizedTrainer, ReplayConfig, Result, Rule, Sample, Schedule,
    UPDATES, collect, mass, network, score,
};
use arbolearn::rl::{
    ActionEvaluator, ActionQuery, Sequence,
    control::ValuePolicy,
    planning::{OneStep, Planner, PriorScope, ScoreUse, Scored, Target},
    returns::{TraceConfig, reanalyze_starts},
};
use arbolearn::search::Noise;
pub(crate) use selection::select;
use std::num::NonZeroUsize;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Source {
    Double,
    TreeBackup,
    Retrace,
    Search,
    SearchRetrace,
    DelayedSearch,
    EarlySearch,
    EarlyRetrace,
    Staged,
    Root,
    RootRetrace,
    EarlyRoot,
    StagedRoot,
    GreedyDouble,
    GreedyRoot,
    SwitchRoot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Depth {
    Network,
    Children,
    Tree,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Teacher {
    depth: Depth,
    horizon: usize,
    tree_backup: bool,
}

impl Source {
    fn schedule(self) -> Schedule {
        Schedule {
            anneal: true,
            soften: !matches!(self, Self::GreedyDouble | Self::GreedyRoot),
        }
    }

    // Change the successor evaluator and trace horizon at target syncs.
    // All stages share the replay, priority counts, optimizer and RNG.
    fn teacher(self, step: u64) -> Teacher {
        use Depth::*;
        let early = if step < 256 { 4 } else { 1 };
        let (depth, horizon) = match self {
            Self::Double | Self::GreedyDouble => (Network, 1),
            Self::TreeBackup | Self::Retrace => (Network, 4),
            Self::Search => (Tree, 1),
            Self::SearchRetrace => (Tree, 4),
            Self::DelayedSearch => (if step >= 256 { Tree } else { Network }, 1),
            Self::EarlySearch => (if step < 64 { Tree } else { Network }, 1),
            Self::EarlyRetrace => (Network, early),
            Self::Staged => (if step < 64 { Tree } else { Network }, early),
            Self::Root | Self::GreedyRoot => (Children, 1),
            Self::RootRetrace => (Children, 4),
            Self::SwitchRoot => (if step < 256 { Children } else { Network }, 1),
            Self::EarlyRoot => (if step < 64 { Children } else { Network }, 1),
            Self::StagedRoot => (if step < 64 { Children } else { Network }, early),
        };
        Teacher {
            depth,
            horizon,
            tree_backup: self == Self::TreeBackup,
        }
    }
}

impl Teacher {
    fn labels(
        self,
        batch: &[&Sequence<'_, Sample>],
        agent: &Dqn<Mlp>,
        rule: Rule,
        config: TraceConfig,
        queries: &mut usize,
    ) -> Result<Vec<f64>> {
        let mut snapshot = agent.double_policy(rule);
        if self.depth == Depth::Children {
            // Expand every action once. All child evaluations go through
            // one batched call. An initial prediction is unnecessary.
            let mut model = Scored::new(simulator()?, snapshot, ScoreUse::Value);
            model.scope = PriorScope::Interior;
            let mut root = ValuePolicy::new(OneStep::new(&mut model), rule);
            return refresh(batch, &mut root, config, false, queries);
        }
        if self.depth == Depth::Tree {
            // Use this very same Double DQN snapshot to evaluate the
            // simulated leaves. Only the real path uses behavior data.
            let model = Scored::new(simulator()?, snapshot, ScoreUse::Value);
            let mut planner = Planner::new(model, 6);
            planner.spec.noise = Noise::Zero;
            planner.target = Target::Weighted(rule);
            return refresh(batch, &mut planner.recurrent(), config, false, queries);
        }
        refresh(batch, &mut snapshot, config, self.tree_backup, queries)
    }
}

fn refresh<P: ActionEvaluator<View, usize>>(
    batch: &[&Sequence<'_, Sample>],
    teacher: &mut P,
    config: TraceConfig,
    tree_backup: bool,
    queries: &mut usize,
) -> Result<Vec<f64>>
where
    P::Error: std::fmt::Debug + 'static,
{
    let mut counted = |input: &[ActionQuery<'_, View, usize>]| {
        *queries += input.len();
        teacher.evaluate_actions(input)
    };
    Ok(reanalyze_starts(batch, &mut counted, config, |info| {
        (!tree_backup).then_some(info.probability)
    })?)
}

fn train(
    rows: &[Sample],
    seed: u64,
    source: Source,
    updates: &[usize],
    mut checkpoint: impl FnMut(&Dqn<Mlp>, usize, Duration) -> Result<()>,
) -> Result<()> {
    let mut agent = network(seed)?;
    let mut replay = PrioritizedTrainer::new(
        ReplayConfig::offline(rows.len(), *updates.last().ok_or("missing updates")?, BATCH)?,
        seed.wrapping_add(2),
    )?;
    for row in rows {
        replay.push(row.clone(), mass(1., 1.));
    }
    let schedule = source.schedule();
    let mut elapsed = Duration::ZERO;
    let mut queries = 0;
    for &budget in updates {
        let start = Instant::now();
        while replay.completed() < budget as u64 {
            let step = agent.updates();
            let teacher = source.teacher(step);
            let length = NonZeroUsize::new(teacher.horizon).ok_or("empty horizon")?;
            let (rate, rule) = schedule.step(step);
            let config = TraceConfig {
                gamma: GAMMA,
                lambda: if length.get() == 1 { 0. } else { 0.8 },
                batch_limit: NonZeroUsize::new(BATCH * 4),
                seed: seed.wrapping_add(step.wrapping_mul(rows.len() as u64)),
            };
            replay
                .update_sequences(0, length, |draws, next| -> Result<()> {
                    let windows = draws.iter().map(|s| s.row).collect::<Vec<_>>();
                    let targets = teacher.labels(&windows, &agent, rule, config, &mut queries)?;
                    let batch = windows.iter().map(|w| w.first_step()).collect::<Vec<_>>();
                    let weights = draws.iter().map(|s| s.uniform_weight).collect::<Vec<_>>();
                    let report = agent
                        .at_rate(rate)
                        .weighted_returns(&batch, &targets, &weights)?;
                    for (slot, error) in next.iter_mut().zip(report.errors) {
                        *slot = mass(error, 1.);
                    }
                    Ok(())
                })?
                .ok_or("replay stopped early")?;
        }
        elapsed += start.elapsed();
        checkpoint(&agent, queries, elapsed)?;
    }
    Ok(())
}

pub(crate) fn compare(seeds: &[u64], evaluation: u64, depth: bool) -> Result<()> {
    let methods: &[_] = if depth {
        // Isolate the handoff after four target synchronizations. Keep
        // the optimizer annealing even in the two greedy controls.
        &[
            Source::Double,
            Source::GreedyDouble,
            Source::Root,
            Source::GreedyRoot,
            Source::SwitchRoot,
            Source::EarlyRoot,
            Source::Retrace,
            Source::Search,
        ]
    } else {
        &[
            Source::Double,
            Source::Retrace,
            Source::Search,
            Source::SearchRetrace,
            Source::TreeBackup,
            Source::DelayedSearch,
            Source::EarlySearch,
            Source::EarlyRetrace,
            Source::Staged,
            Source::Root,
            Source::RootRetrace,
            Source::EarlyRoot,
            Source::StagedRoot,
        ]
    };
    for &seed in seeds {
        let rows = collect(seed.wrapping_add(1))?;
        // Rotate even when each invocation uses its own evaluation seed.
        let (tail, head) = methods.split_at((seed % methods.len() as u64) as usize);
        for &source in head.iter().chain(tail) {
            train(&rows, seed, source, &UPDATES, |agent, queries, elapsed| {
                let budget = agent.updates();
                print!(
                    "seed {seed} source {source:?} updates {budget} queries {queries} train_ms {:.2}  ",
                    elapsed.as_secs_f64() * 1000.
                );
                score(agent, evaluation)?;
                Ok(())
            })?;
        }
    }
    Ok(())
}

#[test]
fn one_step_matches_double_dqn_and_search_produces_finite_retrace_labels() -> Result<()> {
    let rows = collect(17)?;
    let agent = network(361)?;
    let mut replay = arbolearn::rl::Replay::new(NonZeroUsize::new(64).ok_or("empty replay")?);
    replay.extend(rows.into_iter().take(64));
    let length = NonZeroUsize::new(4).ok_or("empty window")?;
    let windows = (0..64)
        .filter_map(|i| replay.sequence(i, 0, length))
        .collect::<Vec<_>>();
    let batch = windows.iter().collect::<Vec<_>>();
    let starts = batch.iter().map(|w| w.first_step()).collect::<Vec<_>>();
    let mut cfg = TraceConfig {
        gamma: GAMMA,
        lambda: 0.,
        ..Default::default()
    };
    let mut count = 0;
    let labels = Source::Double
        .teacher(0)
        .labels(&batch, &agent, Rule::Argmax, cfg, &mut count)?;
    let mut warm = 0;
    let delayed =
        Source::DelayedSearch
            .teacher(0)
            .labels(&batch, &agent, Rule::Argmax, cfg, &mut warm)?;
    assert_eq!(delayed, labels);
    assert_eq!(warm, count);
    let ordinary = agent.targets(&starts)?;
    assert_eq!(labels.len(), ordinary.len());
    for (actual, expected) in labels.iter().zip(ordinary) {
        assert!((actual - f64::from(expected)).abs() < 1e-5);
    }
    // Three legal moves, no artificial prior and one visit per
    // action. The one-step path should agree with complete expansion.
    for rule in [Rule::Argmax, Rule::EpsilonGreedy(0.1)] {
        let mut queries = 0;
        let front = Source::Root
            .teacher(0)
            .labels(&batch, &agent, rule, cfg, &mut queries)?;
        let model = Scored::new(simulator()?, agent.double_policy(rule), ScoreUse::Value);
        let mut planner = Planner::new(model, 3);
        planner.spec.noise = Noise::Zero;
        planner.target = Target::Weighted(rule);
        let mut tree = planner.recurrent().with_horizon(std::num::NonZeroU32::MIN);
        let full = refresh(&batch, &mut tree, cfg, false, &mut queries)?;
        assert_eq!(front.len(), full.len());
        for (i, (x, y)) in front.iter().zip(full).enumerate() {
            assert!((x - y).abs() < 1e-5, "different labels at {i} ({x} vs {y})");
        }
        assert_eq!(queries, 2 * count);
    }
    cfg.lambda = 0.8;
    let mut searches = 0;
    let labels = Source::SearchRetrace.teacher(0).labels(
        &batch,
        &agent,
        Rule::Argmax,
        cfg,
        &mut searches,
    )?;
    assert_eq!(count, searches);
    assert!(searches > 0 && searches <= 64);
    assert_eq!(labels.len(), 64);
    assert!(labels.iter().all(|v| v.is_finite()));
    Ok(())
}

#[test]
fn teacher_changes_only_at_the_requested_target_syncs() {
    use Source::*;
    for step in [0, 63, 64, 128, 255, 256, 257, 1023] {
        let early = if step < 64 { Search } else { Double };
        let real = if step < 256 { Retrace } else { Double };
        let staged = if step < 64 { SearchRetrace } else { real };
        let late = if step < 256 { Double } else { Search };
        for (source, expected) in [
            (EarlySearch, early),
            (EarlyRetrace, real),
            (Staged, staged),
            (DelayedSearch, late),
            (SwitchRoot, if step < 256 { Root } else { Double }),
            (GreedyDouble, Double),
            (GreedyRoot, Root),
            (EarlyRoot, if step < 64 { Root } else { Double }),
            (StagedRoot, if step < 64 { RootRetrace } else { real }),
        ] {
            assert_eq!(source.teacher(step), expected.teacher(step));
            let (rate, rule) = source.schedule().step(step);
            let (base, ordinary) = expected.schedule().step(step);
            assert_eq!(rate, base);
            assert_eq!(
                rule,
                if matches!(source, GreedyDouble | GreedyRoot) {
                    Rule::Argmax
                } else {
                    ordinary
                }
            );
        }
    }
}
