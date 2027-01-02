//! Diagnose finite-budget search reversals with known minimax values.
//! Inspired by Nguyen and Ramanujan's critical win-loss games (ICAPS 2024).

use arbolearn::driver::{self, Evaluated, Evaluator};
use arbolearn::game::{Game, Player, Utility, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::root::{
    Branch, PriorUpdate, PriorValue, Rule, TrainingTargets, TreePolicy, TreeRule,
};
use arbolearn::search::{Config, Interior, NodeKind, Noise, Outcome, RootPolicy, Search, Spec};

#[path = "critical_tree/evidence.rs"]
mod evidence;
#[cfg(feature = "rl")]
#[path = "critical_tree/fit.rs"]
mod fit;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const WIDTH: u8 = 4;
const GAMES: u32 = 500;
const DEPTH: u8 = 50;
const _: () = assert!(WIDTH > 1 && DEPTH > 0);

// A position with a known winning player. When that player is on move,
// one action preserves the win in the original game. The mixed game
// varies the number of winning moves. All moves lose at a losing state.
// The search only sees the rules and the estimate, never a proof.
#[derive(Clone, Copy)]
struct Position {
    seed: u64,
    winner: Player,
    depth: u8,
    mixed: bool,
}

impl Position {
    fn new(seed: u64) -> Self {
        Self {
            seed,
            winner: 0,
            depth: 0,
            mixed: false,
        }
    }

    fn value(self) -> ZeroSum {
        ZeroSum(if self.winner == 0 { 1. } else { -1. })
    }

    fn preserves(self, action: u8, winning: u8) -> bool {
        if !self.mixed {
            return action == winning;
        }
        // Independent of the stream generating the child seeds. Every
        // subset of the drawn size has equal probability.
        let mut rng = Rng::new(self.seed ^ 0x8a99_d462_33fc_1721);
        let mut order = std::array::from_fn::<_, { WIDTH as usize }, _>(|i| i as u8);
        let count = 1 + rng.index(usize::from(WIDTH - 1)).unwrap_or_default();
        rng.shuffle(&mut order);
        order.into_iter().take(count).any(|a| a == action)
    }

    fn draw(self) -> (u8, Rng) {
        let mut rng = Rng::new(self.seed);
        let chosen = rng.index(usize::from(WIDTH)).unwrap_or_default();
        (chosen as u8, rng)
    }
}

impl Game for Position {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.depth % 2
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        if self.depth < DEPTH {
            out.extend(0..WIDTH);
        }
    }

    fn play(&mut self, action: u8) {
        let (winning, mut rng) = self.draw();
        if self.winner == self.to_move() && !self.preserves(action, winning) {
            self.winner ^= 1;
        }
        // Generate children by path so visiting a different sibling first
        // never changes this subtree or its heuristic.
        for _ in 0..=action {
            self.seed = rng.next_u64();
        }
        self.depth += 1;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        (self.depth == DEPTH).then(|| self.value())
    }
}

struct Estimate {
    noise: f64,
}

impl Estimate {
    fn predict(&self, p: Position) -> ZeroSum {
        // One binary observation per position, fixed across budgets.
        let reverse = Rng::new(!p.seed).open01() < self.noise;
        let sign = if reverse { -1. } else { 1. };
        ZeroSum(p.value().0 * sign * (1. - 2. * self.noise))
    }
}

impl Evaluator<Position> for Estimate {
    fn evaluate(&mut self, batch: &[&Position], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        for p in batch {
            out.push(Evaluated {
                actions: (0..WIDTH).collect(),
                priors: vec![1.; usize::from(WIDTH)],
                value: self.predict(**p),
            });
        }
    }
}

// This likelihood model belongs to this game. Compute normalized evidence
// for the player to move losing, assuming equal prior odds. Each child's
// message is its own loss probability under the same equal odds.
fn loss_probability(h: f64, children: &[Branch<u8>]) -> Result<f64> {
    // Under loss all children win for the opponent. Under a win exactly
    // one child loses. Sum over the four possible locations, including
    // unobserved children, which have unit likelihood under either outcome.
    if !(-1.0..=1.).contains(&h) {
        return Err("invalid observation".into());
    }
    let mut all_win = 1.;
    let mut one_loss = 0.;
    for child in children {
        let p = child.value;
        if !(0.0..=1.).contains(&p) {
            return Err("invalid child evidence".into());
        }
        one_loss = one_loss * (1. - p) + all_win * p;
        all_win *= 1. - p;
    }
    let missing = usize::from(WIDTH)
        .checked_sub(children.len())
        .ok_or("too many moves")?;
    one_loss += missing as f64 * all_win;
    // A certain win needs at least one possible losing reply. Handle it
    // before division, even when that reply has only subnormal evidence.
    if h == 1. || all_win == 0. {
        return if one_loss > 0. && h > -1. {
            Ok(0.)
        } else {
            Err("inconsistent evidence".into())
        };
    }
    let win = (1. + h) * one_loss / f64::from(WIDTH);
    let loss = (1. - h) * all_win;
    Ok(loss / (win + loss))
}

fn chosen<U>(targets: TrainingTargets<u8, U>) -> Option<u8> {
    targets
        .policy
        .into_iter()
        .find_map(|(a, w)| (w > 0.).then_some(a))
}

// Keep exactly the same search and truncate only the backup. At depth
// one a move receives its original evaluation. Each additional level
// averages uniformly over visited replies (beta = 0 and equal priors).
const LEVELS: usize = 6;
#[derive(Default)]
struct Level {
    hits: u32,
    winner: f64,
    rival: f64,
}

#[derive(Default)]
struct Cutoffs {
    levels: [Level; LEVELS],
    visits: u64,
    reversals: u32,
}

impl Cutoffs {
    fn record(&mut self, winning: u8, moves: &[Branch<u8, [f64; LEVELS]>]) -> Result<()> {
        let best = moves
            .iter()
            .find(|e| e.action == winning)
            .ok_or("missing winner")?;
        self.visits += best.visits;
        let mut ahead = false;
        let mut rivals = [f64::NEG_INFINITY; LEVELS];
        for branch in moves.iter().filter(|e| e.action != winning) {
            for (v, x) in rivals.iter_mut().zip(branch.value) {
                *v = v.max(x);
            }
        }
        for (d, (level, (q, rival))) in self
            .levels
            .iter_mut()
            .zip(best.value.into_iter().zip(rivals))
            .enumerate()
        {
            level.winner += q;
            level.rival += rival;
            level.hits += u32::from(q > rival);
            if d == 2 {
                self.reversals += u32::from(ahead && q < rival);
            }
            ahead = q > rival;
        }
        Ok(())
    }

    fn report(&self) {
        let n = f64::from(GAMES);
        println!(
            "  mean winning visits {:.3}, strict reversals from 2 to 3: {}",
            self.visits as f64 / n,
            self.reversals
        );
        for (d, level) in self.levels.iter().enumerate() {
            println!(
                "  depth {} strict wins {} mean winning Q {:+.5} best rival {:+.5}",
                d + 1,
                level.hits,
                level.winner / n,
                level.rival / n
            );
        }
    }
}

#[derive(Default)]
struct Counts {
    correct: [u32; 12],
    cutoffs: Cutoffs,
    visit_ties: u32,
    gap: f64,
}

fn search(p: Position, c: f64, noise: f64, visits: u32) -> Result<Search<Position>> {
    let config = Config {
        interior: Interior::Uct { c },
        ..Config::default()
    };
    let mut tree = Search::new(p, config);
    tree.begin(Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        ..Spec::halving(visits)
    })?;
    driver::single(&mut tree, &mut Estimate { noise }, 1, || false)?;
    Ok(tree)
}

fn posterior(out: &Outcome<'_, Position>) -> Result<Vec<Branch<u8>>> {
    let evidence = out.try_fold_branches(|_, node, children| -> Result<f64> {
        match node.kind() {
            NodeKind::Decision(player) => {
                let h = node.evaluation().ok_or("prediction missing")?.of(player);
                loss_probability(h, children)
            }
            NodeKind::Terminal if !node.bootstrapped() => {
                let score = node.value().ok_or("payoff missing")?.of(DEPTH % 2);
                Ok((1. - score) / 2.)
            }
            _ => Err("expected a win-loss tree".into()),
        }
    })?;
    Ok(evidence)
}

fn policies() -> [arbolearn::root::TreeReadout; 9] {
    let keep = TreeRule {
        decision: Rule::GREEDY.into(),
        keep_prediction: true,
        ..TreeRule::default()
    };
    let limited = PriorUpdate::new(1.).with_max_kl(0.05);
    let anchored = TreeRule::from(limited).with_trace_decay(0.4);
    let soft = limited.with_value(PriorValue::Transfer);
    let blend = TreeRule::from(soft).with_trace_decay(0.4);
    [
        Rule::GREEDY.into(),
        keep,
        PriorUpdate::new(0.).into(),
        limited.into(),
        anchored,
        soft.into(),
        blend,
        TreeRule::from(limited).with_prior_coverage(),
        anchored.with_prior_coverage(),
    ]
    .map(|inner| TreePolicy::new(inner, Rule::Argmax).into())
}

fn trial(p: Position, c: f64, noise: f64, visits: u32, counts: &mut Counts) -> Result<()> {
    let tree = search(p, c, noise, visits)?;
    let out = tree.outcome();
    let (winning, _) = p.draw();
    let actions = out.actions();
    let max = actions.iter().map(|a| a.visits).max().ok_or("no visits")?;
    counts.visit_ties += u32::from(actions.iter().filter(|a| a.visits == max).count() > 1);
    let mut good = None;
    let mut bad = f64::NEG_INFINITY;
    for a in actions {
        let x = a.value.ok_or("budget must cover every root action")?.0;
        if a.action == winning {
            good = Some(x);
        } else {
            bad = bad.max(x);
        }
    }
    counts.gap += good.ok_or("winning action missing")? - bad;

    if visits == 50 && c == std::f64::consts::SQRT_2 {
        let curve = out.try_fold_branches(
            |_, node, children: &[Branch<u8, [f64; LEVELS]>]| -> Result<_> {
                let h = node
                    .evaluation()
                    .or_else(|| node.value())
                    .ok_or("missing evaluation")?
                    .0;
                let mut q = [0.; LEVELS];
                if children.is_empty() {
                    q.fill(h);
                } else {
                    q[0] = h;
                    for child in children {
                        for (out, x) in q.iter_mut().skip(1).zip(child.value) {
                            *out += x;
                        }
                    }
                    for out in q.iter_mut().skip(1) {
                        *out /= children.len() as f64;
                    }
                }
                Ok(q)
            },
        )?;
        counts.cutoffs.record(winning, &curve)?;
    }
    let evidence = posterior(&out)?;
    let policies = policies();
    // All nine rules share one traversal. The Bayesian readout above
    // uses the game's observation model in its own custom fold.
    let [greedy, kept, remaining @ ..]: [_; 9] = out
        .tree_targets_many(&policies)?
        .try_into()
        .map_err(|_| "incomplete tree readout")?;
    let choices = [
        out.played_action(),
        chosen(out.targets_with(Rule::Argmax)?),
        chosen(greedy),
        chosen(kept),
        chosen(Rule::Argmax.targets(0, evidence)?),
    ]
    .into_iter()
    .chain(remaining.map(chosen));
    for (wins, choice) in counts.correct.iter_mut().zip(choices) {
        *wins += u32::from(choice.ok_or("no recommendation")? == winning);
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let first = args.next();
    if first.as_deref() == Some("--screen") {
        return evidence::selection::run(args);
    }
    if first.as_deref() == Some("--evidence") {
        return evidence::run(args);
    }
    #[cfg(feature = "rl")]
    if first.as_deref() == Some("--fit") {
        return fit::run(args.next().as_deref(), args.next().as_deref());
    }
    let start = first.map(|v| v.parse::<u32>()).transpose()?.unwrap_or(0);
    let end = start.checked_add(GAMES).ok_or("seed range overflow")?;
    println!("Seeds {start}..{end}, {WIDTH} actions, depth {DEPTH}");
    println!(
        "flip c visits | played q greedy kept evidence prior limited anchored soft soft-blend covered scaled | visit ties | mean Q gap"
    );
    for noise in [0., 0.2] {
        for c in [std::f64::consts::SQRT_2, 4., 16.] {
            for visits in [10, 50, 100, 500, 1000] {
                let mut counts = Counts::default();
                for seed in start..end {
                    trial(
                        Position::new(u64::from(seed)),
                        c,
                        noise,
                        visits,
                        &mut counts,
                    )?;
                }
                println!(
                    "{noise:.1} {c:5.2} {visits:4} | {:?} | {:3} | {:+.5}",
                    counts.correct,
                    counts.visit_ties,
                    counts.gap / f64::from(GAMES)
                );
                if counts.cutoffs.visits > 0 {
                    counts.cutoffs.report();
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "critical_tree/tests.rs"]
mod tests;
