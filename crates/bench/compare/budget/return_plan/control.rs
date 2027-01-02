//! Keep the same explicit chance model and search schedule for every backup rule.

use super::{CAP, FiniteModel, Fit, Frozen, GAMMA, Mdp, Measured, Result, SMALL, audit};
use arbolearn::{
    model::ModelOutcome,
    rl::{
        Discrete,
        planning::{LambdaModel, Model, Planner},
        returns::{Lambda, ReturnPlan},
    },
    rng::Rng,
    search::{NodeKind, NodeView},
    utility::Backup,
};
use std::num::{NonZeroU32, NonZeroUsize};

#[derive(Clone, Copy)]
pub(super) enum BackupRule<'a> {
    Ordinary,
    Fixed(f64),
    Learned(&'a ReturnPlan),
}

impl BackupRule<'_> {
    // The fitted table numbers both decisions and chance outcomes contiguously.
    // A bootstrap belongs to the edge arriving at the next decision.
    pub(super) fn advance(
        self,
        model: &FiniteModel,
        (index, depth): (usize, usize),
        action: usize,
        kind: NodeKind,
    ) -> ((usize, usize), Backup<f64>) {
        let step = model.nodes()[index].edges[action];
        assert_eq!(step.action, action);
        let decision = matches!(kind, NodeKind::Decision(_));
        let next = depth + usize::from(decision);
        let mut backup = Backup {
            reward: step.reward,
            discount: step.discount,
        };
        if decision && !matches!(self, Self::Ordinary) {
            backup = self
                .trace(next)
                .edge(backup, model.nodes()[step.next].value);
        }
        ((step.next, next), backup)
    }

    fn trace(self, depth: usize) -> Lambda {
        match self {
            Self::Ordinary => Lambda::new(1.).unwrap(),
            Self::Fixed(x) => Lambda::new(x).unwrap(),
            Self::Learned(plan) => plan.lambda(NonZeroUsize::new(depth).unwrap()),
        }
    }
}

pub(super) struct Control {
    model: FiniteModel,
    roots: Vec<Discrete<usize, usize>>,
    forced: Vec<Option<usize>>,
}

#[derive(Default)]
pub(super) struct Interior {
    counts: Vec<Vec<u64>>,
    pub chance: u64,
    pub depth: usize,
    pub rows: usize,
    pub cuts: usize,
}

impl Interior {
    // Only decisions with a choice count toward policy mismatch. Pool by model state, then compare the resulting action frequencies with U and S in total variation.
    pub fn distance(&self, search: &Frozen) -> (u64, f64, f64) {
        let (mut visits, mut uniform, mut frozen) = (0, 0., 0.);
        for (row, &action) in self.counts.iter().zip(&search.policy) {
            let n = row.iter().sum::<u64>();
            if n == 0 {
                continue;
            }
            visits += n;
            for &x in row {
                uniform += (x as f64 - n as f64 / row.len() as f64).abs() / 2.;
            }
            frozen += (n - row[action.unwrap()]) as f64;
        }
        let total = visits.max(1) as f64;
        (visits, uniform / total, frozen / total)
    }

    pub(super) fn inspect(
        &mut self,
        node: NodeView<'_, usize, f64>,
        model: &FiniteModel,
        (state, depth): (usize, usize),
        rule: BackupRule<'_>,
        limit: Option<usize>,
    ) {
        let source = &model.nodes()[state];
        let live = !source.chance && !source.edges.is_empty();
        let cut = live && Some(depth) == limit;
        assert_eq!(node.bootstrapped(), cut);
        assert_eq!(node.kind() == NodeKind::Chance, source.chance);
        assert_eq!(
            node.kind() == NodeKind::Terminal,
            source.edges.is_empty() || cut
        );
        self.depth = self.depth.max(depth);
        if cut {
            assert_eq!(node.evaluation(), Some(source.value));
            assert_eq!(node.visits(), 0);
            self.cuts += 1;
        }
        for edge in node.edges().filter(|e| e.visits > 0) {
            let child = edge.child.unwrap();
            // The planner closes a live cutoff as a terminal after applying the decision backup.
            let kind = if child.bootstrapped() {
                NodeKind::Decision(0)
            } else {
                child.kind()
            };
            let (next, expected) = rule.advance(model, (state, depth), edge.action, kind);
            assert_eq!(edge.backup(), Some(expected));
            if child.bootstrapped() {
                assert_eq!(expected.discount, 0.);
            }
            self.rows += 1;
            if source.chance {
                self.chance += edge.visits;
            } else if depth > 0 && source.edges.len() > 1 && !self.counts.is_empty() {
                self.counts[state][edge.action] += edge.visits;
            }
            self.inspect(child, model, next, rule, limit);
        }
    }
}

impl Control {
    pub fn new(model: &Mdp, fit: &Fit) -> Result<Self> {
        let mut roots = Vec::new();
        let mut forced = vec![None; model.states()];
        for (s, slot) in forced.iter_mut().enumerate() {
            match model.legal(s).ok_or("missing state")? {
                [] => {}
                [a] => *slot = Some(*a),
                actions => roots.push(Discrete::new(s, actions)),
            }
        }
        Ok(Self {
            model: FiniteModel::with_policy(model, GAMMA, &fit.critic, &fit.priors)?,
            roots,
            forced,
        })
    }

    fn run<M: Model<usize, usize, Utility = f64>>(
        &self,
        model: M,
        rule: BackupRule<'_>,
        budget: u32,
        horizon: Option<NonZeroU32>,
        interior: &mut Interior,
        mut read: impl FnMut(usize, &FiniteModel, &ModelOutcome<'_, usize, f64>) -> Result<()>,
    ) -> Result<Frozen> {
        let mut planner = Planner::new(Measured::new(model), budget);
        planner.spec = audit::schedule(budget);
        planner.config.progressive_widening = true;
        // Cancel the lane word to reproduce audit::begin's default tree seed.
        planner.config.seed ^= Rng::new(0).next_u64();
        let mut search = planner.recurrent();
        if let BackupRule::Learned(plan) = rule {
            search = search.with_return_plan(plan);
        }
        if let Some(depth) = horizon {
            search = search.with_decision_horizon(depth);
        }
        let mut policy = self.forced.clone();
        let decisions = search.inspect(self.roots.iter().map(|x| (0, x)), |obs, out| {
            assert_eq!(out.visits(), (u64::from(budget), u64::from(budget)));
            if !interior.counts.is_empty() {
                interior.inspect(out.root_node(), &self.model, (obs.state, 0), rule, None);
            }
            read(obs.state, &self.model, &out).map(|()| out.played_action())
        })?;
        for (obs, action) in self.roots.iter().zip(decisions) {
            policy[obs.state] = Some(action?.ok_or("missing recommendation")?);
        }
        let work = planner.evaluator.take_counts();
        assert_eq!(work.initial_rows, self.roots.len());
        Ok(Frozen { policy, work })
    }

    pub(super) fn inspect(
        &self,
        plan: Option<&ReturnPlan>,
        read: impl FnMut(usize, &FiniteModel, &ModelOutcome<'_, usize, f64>) -> Result<()>,
    ) -> Result<Frozen> {
        self.inspect_until(plan, None, read)
    }

    pub(super) fn inspect_until(
        &self,
        plan: Option<&ReturnPlan>,
        horizon: Option<NonZeroU32>,
        read: impl FnMut(usize, &FiniteModel, &ModelOutcome<'_, usize, f64>) -> Result<()>,
    ) -> Result<Frozen> {
        self.run(
            &self.model,
            plan.map_or(BackupRule::Ordinary, BackupRule::Learned),
            CAP,
            horizon,
            &mut Interior::default(),
            read,
        )
    }

    pub fn search(&self, rule: BackupRule<'_>, inspect: bool) -> Result<([Frozen; 2], Interior)> {
        let mut stats = Interior::default();
        let mut run = |budget| {
            if inspect && budget == CAP {
                stats.counts = self
                    .model
                    .nodes()
                    .iter()
                    .take(self.forced.len())
                    .map(|n| vec![0; n.edges.len()])
                    .collect();
            }
            match rule {
                BackupRule::Fixed(x) => self.run(
                    LambdaModel::new(&self.model, x)?,
                    rule,
                    budget,
                    None,
                    &mut stats,
                    |_, _, _| Ok(()),
                ),
                _ => self.run(
                    &self.model,
                    rule,
                    budget,
                    None,
                    &mut stats,
                    |_, _, _| Ok(()),
                ),
            }
        };
        Ok(([run(SMALL)?, run(CAP)?], stats))
    }
}
