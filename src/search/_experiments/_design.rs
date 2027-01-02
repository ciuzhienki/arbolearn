//! Paired tests of the open design questions. Alternative rules exist only in test builds.
//! Run with `cargo test --release experiment_design -- --ignored --nocapture`.

use super::super::_route::{Completed, Scope};
use super::super::_tests::run;
use super::super::*;
use super::sign_test;
use crate::_testing::endgame::{Endgame, Heuristic, Rollouts, positions_for};
use crate::_testing::othello::Othello;
use crate::alloc::candidate_limit as candidates;
use crate::driver::{Evaluated, Evaluator};
use crate::game::ZeroSum;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(in crate::search) enum Probe {
    #[default]
    Control,
    NoCatch,
    Matched,
    Conditional,
    Mixed,
    Regularized,
    TrackRegularized,
    RangeRegularized,
    NoReduction,
    Puct,
    Candidates,
    Extend,
    Restart,
    Inherit,
    Gumbel,
    Packet,
    Draw,
}

impl Probe {
    pub(in crate::search) fn alternate_index(self) -> bool {
        matches!(
            self,
            Self::Conditional | Self::Mixed | Self::Regularized | Self::TrackRegularized
        )
    }
}

// Eq. 4 and 8 of Grill et al. (2020). The experiment has strictly positive priors.
fn regularize(edges: &mut [(f64, f64, u64)], n: f64, c: f64) {
    if n == 0.0 {
        return;
    }
    let lambda = c * n.sqrt() / (n + edges.len() as f64);
    let top = edges.iter().map(|e| e.1).fold(f64::NEG_INFINITY, f64::max);
    // Bisect alpha - max Q to avoid subtracting two nearby values.
    let (mut lo, mut hi) = (0.0, lambda);
    for _ in 0..48 {
        let x = (lo + hi) * 0.5;
        let mass: f64 = edges
            .iter()
            .map(|&(p, q, _)| lambda * p / (x + (top - q)))
            .sum();
        if mass > 1.0 {
            lo = x;
        } else {
            hi = x;
        }
    }
    for (p, q, _) in edges {
        *p *= lambda / (hi + (top - *q));
    }
}

impl<G: Environment> Search<G> {
    // Only for one-at-a-time Othello decisions below a halving root, with no masks or proofs.
    pub(in crate::search) fn probe_index(&mut self, node: u32, c: f64) -> u32 {
        assert_eq!(self.config.transform, Transform::Standardized);
        let info = self.store.node(node).unwrap();
        let mut values = Completed::default();
        self.completed_into(node, info.len, Scope::Interior, &[], &mut values);
        let mut fpu = values.q_unvisited;
        if self.probe == Probe::Conditional {
            // Shrink the conditional mean toward `v_mix` with weight equal to visited prior mass.
            let u = info.eval.of(info.player);
            let delta: f64 = values.touched.iter().map(|a| a.prior * (fpu - a.q)).sum();
            fpu = (u + delta).clamp(-1.0, 1.0);
        }
        let mut edges: Vec<_> = (0..info.len)
            .map(|i| (self.store.prior(node, i), fpu, 0))
            .collect();
        for a in values.touched {
            assert!(a.count > 0);
            edges[a.edge] = (a.prior, a.q, a.count);
        }
        let parent = info.count as f64;
        if matches!(self.probe, Probe::Regularized | Probe::TrackRegularized) {
            regularize(&mut edges, parent - 1.0, c);
        }
        if self.probe == Probe::Regularized {
            let mut ticket = self.rng.open01();
            for (i, &(p, _, _)) in edges.iter().enumerate() {
                ticket -= p;
                if ticket <= 0.0 {
                    return i as u32;
                }
            }
            return info.len - 1;
        }
        let score = |&(p, q, n): &(f64, f64, u64)| {
            if self.probe == Probe::TrackRegularized {
                p * parent - n as f64
            } else {
                q + c * parent.sqrt() * p / (1.0 + n as f64)
            }
        };
        (0..edges.len())
            .max_by(|&i, &j| {
                score(&edges[i])
                    .total_cmp(&score(&edges[j]))
                    .then(j.cmp(&i))
            })
            .unwrap() as u32
    }
}

#[test]
fn regularized_policy_has_unit_mass_and_equal_marginals() {
    for n in [0.0, 1.0, 32.0, 800.0] {
        let mut edges = [(0.3, -0.9, 0), (0.1, 0.8, 0), (0.6, -0.8, 0)];
        let old = edges;
        regularize(&mut edges, n, 1.25);
        assert!((edges.iter().map(|e| e.0).sum::<f64>() - 1.0).abs() < 1e-11);
        if n == 0.0 {
            assert_eq!(edges, old);
        } else {
            let marginal =
                |i: usize| edges[i].1 + 1.25 * n.sqrt() / (n + 3.0) * old[i].0 / edges[i].0;
            assert!((marginal(0) - marginal(1)).abs() < 1e-11);
            assert!((marginal(2) - marginal(1)).abs() < 1e-11);
        }
    }
}

#[derive(Clone)]
struct Board<const SCORE: bool>(Othello);

impl<const SCORE: bool> Game for Board<SCORE> {
    type Action = u8;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        self.0.to_move
    }
    fn legal_actions(&self, moves: &mut Vec<u8>) {
        self.0.legal_moves(moves);
    }
    fn play(&mut self, a: u8) {
        self.0.play(a);
    }
    fn key(&self) -> Option<u128> {
        self.0.key()
    }
    fn outcome(&self) -> Option<ZeroSum> {
        if SCORE {
            self.0
                .is_over()
                .then(|| ZeroSum(f64::from(self.0.black_lead())))
        } else {
            self.0.outcome()
        }
    }
}

struct Leaves {
    random: Rollouts,
    sharp: bool,
    evaluations: usize,
}

impl<const SCORE: bool> Evaluator<Board<SCORE>> for Leaves {
    fn evaluate(&mut self, batch: &[&Board<SCORE>], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        self.evaluations += batch.len();
        let states: Vec<_> = batch.iter().map(|s| &s.0).collect();
        if self.sharp {
            assert!(!SCORE);
            Heuristic.evaluate(&states, out);
        } else if SCORE {
            let mut moves = Vec::new();
            for state in states {
                let mut p = *state;
                while !p.is_over() {
                    moves.clear();
                    p.legal_moves(&mut moves);
                    p.play(moves[(self.random.rng.next_u64() % moves.len() as u64) as usize]);
                }
                let actions = crate::_testing::legal(state);
                out.push(Evaluated {
                    value: ZeroSum(f64::from(p.black_lead())),
                    priors: vec![1.0; actions.len()],
                    actions,
                });
            }
        } else {
            self.random.evaluate(&states, out);
        }
    }
}

#[derive(Clone, Copy)]
struct Record {
    hit: bool,
    evals: usize,
    // Exact regret of acting and of sampling either training target.
    regret: [f64; 3],
}

fn trial<const SCORE: bool>(
    game: &Endgame,
    seed: u64,
    sharp: bool,
    budget: u32,
    variant: Probe,
) -> Record {
    let mut config = Config {
        seed,
        ..Config::default()
    };
    let mut spec = Spec {
        noise: Noise::Zero,
        ..Spec::halving(budget)
    };
    if variant.alternate_index() || matches!(variant, Probe::Puct | Probe::NoReduction) {
        config.interior = Interior::Puct {
            c: 1.25,
            fpu: if variant == Probe::NoReduction {
                0.0
            } else {
                0.2
            },
            loss: None,
        };
    }
    match variant {
        // Post-hoc cost check on 11 empties using the savings ratio at 10 empties.
        Probe::Matched => {
            spec.budget = Some(if sharp { 233 } else { 247 });
            assert_eq!(budget, 256);
        }
        Probe::RangeRegularized => config.interior = Interior::Regularized,
        Probe::Candidates => spec.root = Spec::<u8>::adaptive(budget).root,
        Probe::Gumbel => config.transform = Transform::Gumbel,
        Probe::Draw => spec.noise = Noise::Drawn,
        Probe::Extend | Probe::Restart | Probe::Inherit => spec.budget = Some(budget / 2),
        _ => {}
    }
    if matches!(variant, Probe::NoCatch | Probe::Matched) {
        config.catch_up_limit = Some(0);
    }
    let mut search = Search::new(Board::<SCORE>(game.position), config);
    search.probe = variant;
    let mut leaves = Leaves {
        random: Rollouts {
            rng: Rng::new(seed ^ 0x5eed),
            playouts: 1,
        },
        sharp,
        evaluations: 0,
    };
    search.begin(spec.clone()).unwrap();
    let k = if variant == Probe::Packet {
        search.packet_limit()
    } else {
        1
    };
    run(&mut search, k, &mut leaves);
    if matches!(variant, Probe::Extend | Probe::Restart | Probe::Inherit) {
        if variant == Probe::Extend {
            spec.root = RootPolicy::Interior;
        }
        // Test only. Reopen all candidates with the larger schedule and credit exactly the initial visits on this same root. No new draws.
        let inherited = if variant == Probe::Inherit {
            spec.budget = Some(budget);
            Some((search.root_new.clone(), search.total_new))
        } else {
            None
        };
        spec.statistics = Statistics::Keep;
        search.begin(spec).unwrap();
        if let Some((counts, visits)) = inherited {
            search.root_new = counts;
            search.total_new = visits;
        }
        run(&mut search, 1, &mut leaves);
    }
    let result = search.outcome();
    let budget = if variant == Probe::Matched {
        search.spec.budget.unwrap()
    } else {
        budget
    };
    assert_eq!(result.visits().0, u64::from(budget));
    let best = game.moves.iter().map(|m| m.1).max().unwrap();
    let regret = |action| f64::from(best - game.moves.iter().find(|m| m.0 == action).unwrap().1);
    let played = regret(result.played_action().unwrap());
    let mut record = Record {
        hit: played == 0.0,
        evals: leaves.evaluations,
        regret: [played, 0.0, 0.0],
    };
    for a in result.actions() {
        let r = regret(a.action);
        record.regret[1] += r * f64::from(a.visits) / f64::from(budget);
        record.regret[2] += r * a.improved;
    }
    record
}

fn summarize(a: &[Record], b: &[Record], variant: Probe) {
    let n = a.len() as f64;
    let only =
        |x: &[Record], y: &[Record]| x.iter().zip(y).filter(|(i, j)| i.hit && !j.hit).count();
    let (lost, won) = (only(a, b), only(b, a));
    let delta = (won as f64 - lost as f64) / n;
    let radius = 1.96
        * (((won + lost) as f64 / n - delta * delta) / (n - 1.0))
            .max(0.0)
            .sqrt();
    let mean = |i: usize| b.iter().map(|x| x.regret[i]).sum::<f64>() / n;
    let evals = b.iter().map(|x| x.evals).sum::<usize>() as f64 / n;
    println!(
        "{variant:?} {} -{lost} +{won} p={:.5e} delta={:+.2}±{:.2} evals={evals:.2} regret={:.4}/{:.4}/{:.4}",
        b.iter().filter(|r| r.hit).count(),
        sign_test(lost, won),
        delta * 100.0,
        radius * 100.0,
        mean(0),
        mean(1),
        mean(2)
    );
}

fn paired<const SCORE: bool>(games: &[Endgame], sharp: bool, budget: u32, variants: &[Probe]) {
    let unique: std::collections::HashSet<_> = games.iter().map(|g| g.position).collect();
    assert_eq!(unique.len(), games.len());
    println!(
        "score={SCORE} sharp={sharp} budget={budget} n={} m={} affected={}",
        games.len(),
        candidates(budget),
        games
            .iter()
            .filter(|g| g.moves.len() > candidates(budget).min(16) as usize)
            .count()
    );
    let threads = std::thread::available_parallelism().unwrap().get().min(12);
    let size = games.len().div_ceil(threads);
    let rows: Vec<_> = std::thread::scope(|scope| {
        games
            .chunks(size)
            .enumerate()
            .map(|(chunk, games)| {
                let offset = chunk * size;
                scope.spawn(move || {
                    games
                        .iter()
                        .enumerate()
                        .map(|(i, game)| {
                            variants
                                .iter()
                                .map(|&v| {
                                    trial::<SCORE>(game, (offset + i) as u64, sharp, budget, v)
                                })
                                .collect::<Vec<_>>()
                        })
                        .collect::<Vec<_>>()
                })
            })
            .collect::<Vec<_>>()
            .into_iter()
            .flat_map(|h| h.join().unwrap())
            .collect()
    });
    let column = |j: usize| rows.iter().map(|r| r[j]).collect::<Vec<_>>();
    let control = column(0);
    for (j, &variant) in variants.iter().enumerate() {
        summarize(&control, &column(j), variant);
    }
}

#[test]
fn policy_regret_stays_within_the_exact_payoff_range() {
    use Probe::*;
    let rules = [Control, Conditional, Regularized, TrackRegularized, Puct];
    let schedules = [Candidates, Extend, Restart, Inherit, Gumbel, Packet];
    for game in positions_for::<false>(3, 5, 7) {
        let best = game.moves.iter().map(|m| m.1).max().unwrap();
        let worst = game.moves.iter().map(|m| m.1).min().unwrap();
        for variant in rules.into_iter().chain(schedules) {
            let record = trial::<false>(&game, 7, true, 32, variant);
            assert!((1..=33).contains(&record.evals));
            let [played, visits, _] = record.regret;
            assert!(game.moves.iter().any(|m| f64::from(best - m.1) == played));
            assert_eq!((visits * 32.0).fract(), 0.0);
            for regret in record.regret {
                assert!((0.0..=f64::from(best - worst) + 1e-12).contains(&regret));
            }
        }
    }
}

#[test]
#[ignore = "compare regularized tracking, sampling and no FPU reduction"]
fn experiment_interior_targets() {
    use Probe::*;
    for (empties, seed) in [(10, 9301), (11, 9302)] {
        let games = positions_for::<false>(1600, empties, seed);
        for sharp in [true, false] {
            println!("empties={empties} seed={seed}");
            paired::<false>(
                &games,
                sharp,
                256,
                &[Puct, NoReduction, Control, Regularized, TrackRegularized],
            );
        }
    }
}

#[test]
#[ignore = "production regularized allocator and value scaling on independent endgames"]
fn experiment_algorithms() {
    use Probe::*;
    let games = positions_for::<false>(1600, 10, 12601);
    for sharp in [false, true] {
        for budget in [64, 256] {
            paired::<false>(
                &games,
                sharp,
                budget,
                &[Control, RangeRegularized, Gumbel, Puct],
            );
        }
    }
    let margins = positions_for::<true>(1200, 9, 12602);
    paired::<true>(&margins, false, 256, &[Control, RangeRegularized, Gumbel]);
}

#[test]
#[ignore = "halving quotas with and without credit for earlier visits"]
fn experiment_inherited_quotas() {
    use Probe::*;
    for (empty, seed) in [(10, 11301), (11, 11302)] {
        let games = positions_for::<false>(1600, empty, seed);
        println!("empties={empty} seed={seed}");
        for sharp in [false, true] {
            paired::<false>(&games, sharp, 16, &[Control, Candidates]);
            for budget in [64, 256] {
                paired::<false>(&games, sharp, budget, &[Control, Inherit, Restart, Extend]);
            }
        }
    }
}

#[test]
#[ignore = "paired design probes on fresh exact endgames"]
fn experiment_design() {
    use Probe::*;
    let games = positions_for::<false>(1600, 10, 7301);
    for sharp in [true, false] {
        paired::<false>(&games, sharp, 16, &[Control, Candidates, Draw]);
        paired::<false>(
            &games,
            sharp,
            256,
            &[
                Control, NoCatch, Gumbel, Packet, Extend, Restart, Draw, Puct,
            ],
        );
    }
    paired::<false>(&games, true, 256, &[Puct, Conditional, Mixed, Regularized]);
    // New seed and depth. Check the two largest rollout gains and the evaluation savings independently of the screening set.
    let fresh = positions_for::<false>(1600, 11, 8301);
    paired::<false>(
        &fresh,
        true,
        256,
        &[Control, NoCatch, Matched, Puct, Regularized],
    );
    paired::<false>(
        &fresh,
        false,
        256,
        &[Control, NoCatch, Matched, Extend, Puct, Gumbel],
    );
    paired::<false>(&fresh, true, 256, &[Puct, Conditional, Mixed, Regularized]);
    let scores = positions_for::<true>(1200, 9, 7302);
    for budget in [64, 256] {
        paired::<true>(&scores, false, budget, &[Control, Gumbel, NoCatch]);
    }
}
