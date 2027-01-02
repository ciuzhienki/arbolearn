//! Compare complete decisions against the optional Pgx benchmarks. Change one rule at a time, retaining the same trained weights and starting boards.

use super::*;

#[path = "decisions/crossover.rs"]
mod crossover;
pub(super) use crossover::cross_heads;
#[path = "decisions/distill.rs"]
mod distill;
pub(super) use distill::{
    audit as audit_distillation, distill, frozen, regrets, replay, study, swap,
};
#[path = "decisions/explain.rs"]
mod explain;
pub(super) use explain::{audit_training, explain};
#[path = "decisions/recurrent.rs"]
mod recurrent;
#[path = "decisions/sweep.rs"]
mod sweep;
use arbolearn::driver::{Evaluated, Evaluator};
use arbolearn::game::{Game, Utility};
use arbolearn::search::Transform;
pub(super) use recurrent::{benchmark_recurrent, trace};
use serde_json::{Value, json};
use std::time::Instant;
pub(super) use sweep::{Grid, sweep};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Mode {
    Graph,
    Tree,
    Bounded,
    Pgx,
    Gumbel,
    Reconsider,
}

#[derive(Clone)]
struct Board(Othello, Mode);

impl Game for Board {
    type Action = Move;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        self.0.to_move()
    }
    fn play(&mut self, action: Move) {
        self.0.play(action);
    }
    fn legal_actions(&self, out: &mut Vec<Move>) {
        if self.outcome().is_none() {
            self.0.legal_moves(out);
        }
    }

    // All path information is already in the board. No child copy is needed.
    fn check_play(&self, _: Move) -> arbolearn::game::Step<ZeroSum> {
        arbolearn::game::Step::Legal
    }

    fn key(&self) -> Option<u128> {
        if self.1 == Mode::Graph {
            self.0.key()
        } else {
            None
        }
    }

    fn outcome(&self) -> Option<ZeroSum> {
        let s = self.0;
        let immediate = !matches!(self.1, Mode::Graph | Mode::Tree)
            && (s.own() == 0 || s.opp() == 0 || (s.own() | s.opp()) == u64::MAX);
        if immediate {
            Some(ZeroSum(f64::from(s.black_lead().signum())))
        } else {
            s.outcome()
        }
    }

    fn utility_range(&self) -> Option<(ZeroSum, ZeroSum)> {
        match self.1 {
            Mode::Graph | Mode::Tree | Mode::Bounded => self.0.utility_range(),
            Mode::Pgx | Mode::Gumbel | Mode::Reconsider => None,
        }
    }
}

struct Model<'a, M> {
    network: &'a Prediction<M, Planes>,
    rows: usize,
    calls: usize,
    elapsed: std::time::Duration,
    previous: usize,
    changes: usize,
    views: Views<'a>,
}

impl<'a, M> Model<'a, M> {
    fn new(network: &'a Prediction<M, Planes>) -> Self {
        Self {
            network,
            rows: 0,
            calls: 0,
            elapsed: std::time::Duration::ZERO,
            previous: 0,
            changes: 0,
            views: Views::default(),
        }
    }

    fn with_views(mut self, views: Views<'a>) -> Self {
        self.views = views;
        self
    }
}

fn planner<E>(model: E, mode: Mode, budget: u32) -> Planner<E, Move> {
    let mut planner = Planner::new(model, budget);
    planner.spec.noise = Noise::Zero;
    planner.config.reconsider = mode == Mode::Reconsider;
    if matches!(mode, Mode::Gumbel | Mode::Reconsider) {
        planner.config.transform = Transform::Gumbel;
    }
    planner
}

impl<M> Evaluator<Board> for Model<'_, M> {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<Move, ZeroSum>>) {
        let start = Instant::now();
        let inputs = batch.iter().map(|b| &b.0).collect::<Vec<_>>();
        self.changes += usize::from(self.calls > 0 && self.previous != inputs.len());
        self.previous = inputs.len();
        // Each sweep uses a new model per chunk. Its unbounded lockstep driver requests all fresh roots together in the first round.
        let views = if self.calls == 0 {
            self.views
        } else {
            self.views.below_root()
        };
        self.rows += inputs.len() * views.count();
        self.calls += 1;
        if let Ok(results) = views.predict(self.network, &inputs) {
            out.extend(results);
        }
        self.elapsed += start.elapsed();
    }
}

struct Trial {
    mode: Mode,
    positions: Vec<Position<Board>>,
    times: Vec<f64>,
    actions: Option<Vec<Move>>,
    work: (usize, usize, usize),
    inference: Vec<f64>,
    targets: Option<Vec<Value>>,
}

fn position(mode: Mode, case: &Case) -> Position<Board> {
    Discrete::new(Board(case.root.state, mode), case.root.actions.clone())
}

fn positions(mode: Mode, cases: &[Case]) -> Vec<Position<Board>> {
    cases.iter().map(|c| position(mode, c)).collect()
}

impl Trial {
    fn new(mode: Mode, cases: &[Case]) -> Self {
        Self {
            mode,
            positions: positions(mode, cases),
            times: vec![],
            actions: None,
            work: (0, 0, 0),
            inference: Vec::new(),
            targets: None,
        }
    }

    fn time<M>(&mut self, network: &Prediction<M, Planes>, budget: u32) -> Result<()> {
        let start = Instant::now();
        let mut planner = planner(Model::new(network), self.mode, budget);
        let inputs = self
            .positions
            .iter()
            .enumerate()
            .map(|(i, x)| (i as u64, x));
        let decisions = reanalyze(&mut planner, inputs)?;
        let elapsed = start.elapsed().as_secs_f64() * 1000.;
        let moves = decisions.iter().map(|d| d.action).collect::<Vec<_>>();
        let model = planner.evaluator;
        let work = (model.calls, model.rows, model.changes);
        self.inference.push(model.elapsed.as_secs_f64() * 1000.);
        if let Some(first) = &self.actions {
            if first != &moves || self.work != work {
                return Err("inconsistent decisions or work".into());
            }
        } else {
            if matches!(self.mode, Mode::Pgx | Mode::Gumbel | Mode::Reconsider) {
                let targets = decisions
                    .iter()
                    .zip(&self.positions)
                    .map(|(d, p)| {
                        let value = d.info.value.ok_or("missing target")?.of(p.state.to_move());
                        Ok(json!({"value":value,"policy":d.info.policy}))
                    })
                    .collect::<Result<Vec<_>>>()?;
                self.targets = Some(targets);
            }
            self.actions = Some(moves);
            self.work = work;
        }
        self.times.push(elapsed);
        Ok(())
    }
}

fn measure<M>(name: &str, network: &Prediction<M, Planes>, cases: &[Case]) -> Result<Value> {
    let roots = cases.iter().map(|x| &x.root.state).collect::<Vec<_>>();
    let predictions = network.predict(&roots)?;
    let direct = predictions
        .iter()
        .zip(cases)
        .map(|(p, c)| {
            if p.actions != c.root.actions {
                return Err("wrong legal moves");
            }
            Ok(json!({"priors":p.priors,"value":p.value.of(c.root.state.to_move())}))
        })
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let mut results = Vec::new();
    for budget in [8, 32, 128] {
        let mut trials = [
            Mode::Graph,
            Mode::Tree,
            Mode::Bounded,
            Mode::Pgx,
            Mode::Gumbel,
            Mode::Reconsider,
        ]
        .map(|mode| Trial::new(mode, cases));
        for _ in 0..=trials.len() * 2 {
            for trial in &mut trials {
                trial.time(network, budget)?;
            }
            trials.rotate_left(1);
        }
        for trial in trials {
            let mode = format!("{:?}", trial.mode);
            let actions = trial.actions.ok_or("no actions")?;
            score(
                cases,
                actions.iter().copied(),
                &format!("{name} {mode} {budget}"),
            )?;
            results.push(json!({
                "mode":mode,"budget":budget,"ms":trial.times,"actions":actions,
                "calls":trial.work.0,"rows":trial.work.1,"changes":trial.work.2,
                "inference":trial.inference,"targets":trial.targets
            }));
        }
    }
    Ok(json!({"name":name,"predictions":direct,"search":results}))
}

pub(super) fn run(agent: &Agent, cases: &[Case]) -> Result<()> {
    let c = agent.model().config();
    let positions = cases
        .iter()
        .map(|case| {
            json!({
                "moves":case.history,"values":case.outcomes,
                "features":Planes.features(&case.root.state)
            })
        })
        .collect::<Vec<_>>();
    #[cfg(feature = "cuda-fast")]
    let cuda = agent.evaluator().prepare_cuda(0)?;
    let implementations = vec![
        #[cfg(feature = "cpu-fast")]
        measure("Winograd", &agent.evaluator().prepare_cpu()?, cases)?,
        #[cfg(feature = "cuda-fast")]
        measure("cuDNN", &cuda, cases)?,
        #[cfg(feature = "cuda-fast")]
        measure("cuDNN fixed", &cuda.with_batch_size(cases.len())?, cases)?,
        #[cfg(not(any(feature = "cpu-fast", feature = "cuda-fast", feature = "cuda")))]
        measure("Burn", &agent.evaluator(), cases)?,
        #[cfg(all(
            feature = "cuda",
            not(any(feature = "cpu-fast", feature = "cuda-fast"))
        ))]
        {
            let device = default_device();
            let model = ResidualNet::from_weights(c, &agent.model().export()?, &device)?;
            let strict =
                PolicyValue::for_mover(model.with_reduction_heads(), Planes, &device, 0.002)?;
            measure("Burn explicit", &strict.evaluator(), cases)?
        },
    ];
    let data = json!({"width":c.width,"blocks":c.blocks,"weights":agent.model().export()?,"positions":positions,"implementations":implementations});
    println!("{data}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn align_terminal_and_transposition_conventions() {
        for state in [
            Othello::from_parts(1, !1, 0, 0),
            Othello::from_parts(0, 123, 1, 0),
        ] {
            assert!(Board(state, Mode::Graph).key().is_some());
            assert!(Board(state, Mode::Tree).key().is_none());
            let mut delayed = Board(state, Mode::Tree);
            let early = Board(state, Mode::Pgx);
            assert!(delayed.outcome().is_none());
            assert!(early.outcome().is_some());
            let bounded = Board(state, Mode::Bounded);
            assert_eq!(early.outcome(), bounded.outcome());
            assert!(early.utility_range().is_none());
            assert!(bounded.utility_range().is_some());
            for _ in 0..2 {
                delayed.play(PASS);
            }
            assert_eq!(delayed.outcome(), early.outcome());
        }
    }
}
