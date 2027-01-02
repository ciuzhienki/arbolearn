//! The CPU time of the search per request on 19 by 19 Go, with an evaluator of zero cost, within one tree and across trees, and the share of copying states and path checks in it (`docs/verification.md`, Go measurements).

#[cfg(test)]
#[path = "profile/_root_checks.rs"]
mod _root_checks;

use std::cell::Cell;
use std::time::{Duration, Instant};

use arbolearn::driver::{Evaluated, Evaluator, lockstep, single};
use arbolearn::game::{Game, Player, Step, ZeroSum};
use arbolearn::rng::Rng;
use arbolearn::search::{Config, Interior, Noise, RootPolicy, Search, Spec, Transform};
use arbolearn_go::go::{Free, Go, PASS, mix};

thread_local! {
    static CLONES: Cell<u64> = const { Cell::new(0) };
    static CHECKS: Cell<u64> = const { Cell::new(0) };
}

/// Go that counts its copies and path checks.
#[derive(Debug)]
struct Counted {
    game: Go,
    root_ply: u32,
}

impl Counted {
    fn root(game: Go) -> Self {
        Self {
            root_ply: game.ply(),
            game,
        }
    }
}

impl Clone for Counted {
    fn clone(&self) -> Self {
        CLONES.with(|c| c.set(c.get() + 1));
        Self {
            game: self.game.clone(),
            root_ply: self.root_ply,
        }
    }
}

impl Game for Counted {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> Player {
        self.game.to_move()
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        self.game.legal_actions(out);
    }

    fn play(&mut self, mv: u16) {
        self.game.play(mv);
    }

    fn try_play(&mut self, mv: u16) -> Step<ZeroSum> {
        CHECKS.with(|c| c.set(c.get() + 1));
        self.game.try_play(mv)
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.game.outcome()
    }

    fn key(&self) -> Option<u128> {
        self.game.key()
    }
}

/// An evaluator of near zero cost, timed, so that its own time can be subtracted. Flat gives uniform priors and zero values, which make broad and shallow trees; sharp gives priors from a steep softmax of hashes and hashed values, which make deep trees, as a network does.
struct Timed {
    sharp: bool,
    time: Duration,
    requests: u64,
    /// The sum over requests of the plies between the root and the requested state.
    depth: u64,
}

impl Timed {
    fn new(sharp: bool) -> Self {
        Self {
            sharp,
            time: Duration::ZERO,
            requests: 0,
            depth: 0,
        }
    }
}

impl Evaluator<Counted> for Timed {
    fn evaluate(
        &mut self,
        batch: &[&Counted],
        out: &mut Vec<Evaluated<<Counted as Game>::Action, ZeroSum>>,
    ) {
        let start = Instant::now();
        for g in batch {
            self.depth += u64::from(g.game.ply() - g.root_ply);
        }
        let inner: Vec<&Go> = batch.iter().map(|g| &g.game).collect();
        if self.sharp {
            let mut moves = Vec::new();
            for state in inner {
                moves.clear();
                state.legal_actions(&mut moves);
                let key = state.key().unwrap_or(0) as u64;
                let logits: Vec<f64> = moves
                    .iter()
                    .map(|&m| 8.0 * (mix(key ^ u64::from(m)) >> 11) as f64 / (1_u64 << 53) as f64)
                    .collect();
                let top = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let w: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
                let z: f64 = w.iter().sum();
                out.push(Evaluated {
                    value: ZeroSum(2.0 * (mix(key) >> 11) as f64 / (1_u64 << 53) as f64 - 1.0),
                    actions: moves.clone(),
                    priors: w.iter().map(|x| (x / z) as f32).collect(),
                });
            }
        } else {
            Free.evaluate(&inner, out);
        }
        self.time += start.elapsed();
        self.requests += batch.len() as u64;
    }
}

/// A position after `plies` random legal moves on 19 by 19, never passing.
fn position(plies: u32, rng: &mut Rng) -> Go {
    #[expect(
        clippy::expect_used,
        reason = "The benchmark uses a fixed valid board size and finite komi."
    )]
    let mut go = Go::new(19, 7.5).expect("valid fixed Go configuration");
    let mut moves = Vec::new();
    for _ in 0..plies {
        moves.clear();
        go.legal_actions(&mut moves);
        moves.retain(|&m| m != PASS && go.is_legal(m) && !go.board().is_eye(go.color_to_move(), m));
        let Some(&mv) = moves.get((rng.next_u64() % moves.len().max(1) as u64) as usize) else {
            break;
        };
        go.play(mv);
    }
    go
}

/// The time of one copy and of one path check of a legal move at `go`, averaged.
fn unit_costs(go: &Go, rng: &mut Rng) -> (f64, f64) {
    let n = 200_000;
    let start = Instant::now();
    let mut keep = 0_u32;
    for _ in 0..n {
        let c = std::hint::black_box(go.clone());
        keep = keep.wrapping_add(c.ply());
    }
    let clone = start.elapsed().as_secs_f64() / f64::from(n);
    let mut moves = Vec::new();
    go.legal_actions(&mut moves);
    let picks: Vec<u16> = (0..1024)
        .map(|_| {
            moves
                .get((rng.next_u64() % moves.len() as u64) as usize)
                .copied()
                .unwrap_or(PASS)
        })
        .collect();
    let copies: Vec<Go> = picks.iter().map(|_| go.clone()).collect();
    let start = Instant::now();
    for (mut c, &mv) in copies.into_iter().zip(&picks) {
        std::hint::black_box(c.try_play(mv));
    }
    let check = start.elapsed().as_secs_f64() / picks.len() as f64;
    std::hint::black_box(keep);
    (clone, check)
}

fn report(label: &str, wall: Duration, eval: &Timed, unit: (f64, f64)) {
    let (clones, checks) = (CLONES.with(Cell::get), CHECKS.with(Cell::get));
    let cpu = (wall - eval.time).as_secs_f64();
    let per = 1e6 * cpu / eval.requests.max(1) as f64;
    let copy_share = clones as f64 * unit.0 / cpu;
    let check_share = checks as f64 * unit.1 / cpu;
    println!(
        "{label}: {} requests at mean depth {:.1}, {per:.1} us of search per request; per request {:.1} copies and {:.1} path checks, about {:.0} % and {:.0} % of the search time",
        eval.requests,
        eval.depth as f64 / eval.requests.max(1) as f64,
        clones as f64 / eval.requests.max(1) as f64,
        checks as f64 / eval.requests.max(1) as f64,
        100.0 * copy_share,
        100.0 * check_share,
    );
    CLONES.with(|c| c.set(0));
    CHECKS.with(|c| c.set(0));
}

const INDEX_RULES: [(&str, Interior); 2] = [
    (
        "PUCT",
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
    ),
    ("UCT", Interior::Uct { c: 1.0 }),
];

const TRACKERS: [(&str, Interior); 2] = [
    ("Tracking", Interior::Tracking),
    ("Regularized", Interior::Regularized),
];

fn single_run(
    go: &Go,
    sharp: bool,
    interior: Interior,
    root: RootPolicy,
    progressive_widening: bool,
    budget: u32,
) -> Result<(Search<Counted>, Timed, Duration), arbolearn::search::Error> {
    let mut search = Search::new(
        Counted::root(go.clone()),
        Config {
            interior,
            progressive_widening,
            ..Config::default()
        },
    );
    let mut eval = Timed::new(sharp);
    CLONES.with(|c| c.set(0));
    CHECKS.with(|c| c.set(0));
    let start = Instant::now();
    search.begin(Spec {
        root,
        noise: Noise::Zero,
        ..Spec::halving(budget)
    })?;
    single(&mut search, &mut eval, 1, || false)?;
    Ok((search, eval, start.elapsed()))
}

/// Compare the two runs with the same compiler. Exclude elapsed time and the number of copies from this fingerprint.
fn single_fingerprint(search: &Search<Counted>, eval: &Timed) -> u64 {
    use std::hash::{DefaultHasher, Hash, Hasher};
    let out = search.outcome();
    let mut hash = DefaultHasher::new();
    (
        eval.requests,
        eval.depth,
        out.node_count(),
        out.value().0.to_bits(),
    )
        .hash(&mut hash);
    out.principal_variation().hash(&mut hash);
    for row in out.actions() {
        (
            row.action,
            row.visits,
            row.value.map(|q| q.0.to_bits()),
            row.improved.to_bits(),
        )
            .hash(&mut hash);
    }
    hash.finish()
}

fn main() -> Result<(), arbolearn::search::Error> {
    let progressive_widening = std::env::args().any(|arg| arg == "--widening");
    let profile = std::env::args().find_map(|arg| match arg.as_str() {
        "--single-index" => Some((INDEX_RULES, RootPolicy::Interior)),
        "--single-halving" => Some((TRACKERS, Spec::<u16>::halving(4096).root)),
        _ => None,
    });
    println!("Progressive widening enabled: {progressive_widening}");
    let mut rng = Rng::new(7);
    for plies in [0, 120, 250] {
        let go = position(plies, &mut rng);
        let unit = unit_costs(&go, &mut rng);
        println!(
            "19 by 19 after {} plies: one copy {:.0} ns, one path check {:.0} ns",
            go.ply(),
            1e9 * unit.0,
            1e9 * unit.1
        );
        for sharp in [false, true] {
            let kind = if sharp { "sharp" } else { "flat" };
            CLONES.with(|c| c.set(0));
            CHECKS.with(|c| c.set(0));
            if let Some((rules, root)) = profile {
                for (rule, interior) in rules {
                    let (search, eval, elapsed) =
                        single_run(&go, sharp, interior, root, progressive_widening, 4096)?;
                    let fingerprint = single_fingerprint(&search, &eval);
                    report(
                        &format!("  {plies} plies, {kind}, {rule}, {fingerprint:016x}"),
                        elapsed,
                        &eval,
                        unit,
                    );
                }
                continue;
            }
            // Within one tree: a large budget at the packet limit of the driver.
            // The transform of the recorded runs, which predate the standardized default.
            let gumbel = Config {
                transform: Transform::Gumbel,
                progressive_widening,
                ..Config::default()
            };
            let mut search = Search::new(Counted::root(go.clone()), gumbel);
            let mut eval = Timed::new(sharp);
            let start = Instant::now();
            search.begin(Spec::halving(20_000))?;
            single(&mut search, &mut eval, u32::MAX, || false)?;
            report(
                &format!("  {kind}, one tree, budget 20000"),
                start.elapsed(),
                &eval,
                unit,
            );
            // Across trees: 256 searches from varied positions, one visit per round.
            let roots: Vec<Go> = (0..256_u32)
                .map(|i| position(plies + (i % 7) * 2, &mut rng))
                .collect();
            let mut searches: Vec<Search<Counted>> = roots
                .iter()
                .enumerate()
                .map(|(i, g)| {
                    let mut s = Search::new(
                        Counted::root(g.clone()),
                        Config {
                            seed: i as u64,
                            ..gumbel
                        },
                    );
                    s.begin(Spec::halving(200)).map(|()| s)
                })
                .collect::<Result<_, _>>()?;
            CLONES.with(|c| c.set(0));
            CHECKS.with(|c| c.set(0));
            let mut eval = Timed::new(sharp);
            let start = Instant::now();
            lockstep(&mut searches, &mut eval, 1, || false)?;
            report(
                &format!("  {kind}, 256 trees, budget 200 each"),
                start.elapsed(),
                &eval,
                unit,
            );
        }
    }
    Ok(())
}

#[test]
fn lockstep_preserves_the_work_measured_for_each_tree() -> Result<(), arbolearn::search::Error> {
    let mut rng = Rng::new(7);
    let roots = [position(0, &mut rng), position(12, &mut rng)];
    let searches = || {
        roots
            .clone()
            .map(|g| Search::new(Counted::root(g), Config::default()))
    };
    let mut separate = searches();
    let mut serial = Timed::new(true);
    for search in &mut separate {
        search.begin(Spec::halving(32))?;
        single(search, &mut serial, 1, || false)?;
    }

    let mut together = searches();
    for search in &mut together {
        search.begin(Spec::halving(32))?;
    }
    CLONES.with(|c| c.set(0));
    CHECKS.with(|c| c.set(0));
    let mut batch = Timed::new(true);
    let start = Instant::now();
    lockstep(&mut together, &mut batch, 1, || false)?;
    let wall = start.elapsed();
    assert_eq!(
        (batch.requests, batch.depth),
        (serial.requests, serial.depth)
    );
    assert!(batch.requests > 2 && batch.depth > 0);
    for (a, b) in separate.iter().zip(&together) {
        assert_eq!(a.outcome().actions(), b.outcome().actions());
    }
    assert!(CLONES.with(Cell::get) > 0 && CHECKS.with(Cell::get) > 0);
    report("two trees", wall, &batch, (0.0, 0.0));
    assert_eq!((CLONES.with(Cell::get), CHECKS.with(Cell::get)), (0, 0));
    Ok(())
}

#[test]
fn request_depth_starts_at_each_games_own_root() {
    let mut rng = Rng::new(7);
    let opening = Counted::root(position(0, &mut rng));
    let later = Counted::root(position(12, &mut rng));
    let mut child = later.clone();
    child.play(PASS);
    let batch = [&opening, &later, &child];
    for sharp in [false, true] {
        let mut eval = Timed::new(sharp);
        let mut out = Vec::new();
        eval.evaluate(&batch, &mut out);
        assert_eq!((eval.requests, eval.depth), (3, 1));
        assert_eq!(out.len(), batch.len());
        for (state, result) in batch.iter().zip(out) {
            let mut legal = Vec::new();
            state.game.legal_actions(&mut legal);
            assert_eq!(result.actions, legal);
            assert_eq!(result.priors.len(), legal.len());
            assert!(result.priors.iter().all(|&p| p > 0.0));
            assert!((result.priors.iter().map(|&p| f64::from(p)).sum::<f64>() - 1.0).abs() < 1e-6);
            assert_eq!(
                result.priors.windows(2).any(|w| w.first() != w.last()),
                sharp
            );
            assert!((-1.0..=1.0).contains(&result.value.0));
            if !sharp {
                assert_eq!(result.value, ZeroSum(0.0));
            }
        }
    }
}

#[test]
fn single_profiles_repeat_the_visit_counts_and_root_outputs() -> Result<(), arbolearn::search::Error>
{
    let root = position(28, &mut Rng::new(17));
    for sharp in [false, true] {
        for (_, interior) in INDEX_RULES.into_iter().chain(TRACKERS) {
            let policy = if TRACKERS.iter().any(|&(_, rule)| rule == interior) {
                Spec::<u16>::halving(128).root
            } else {
                RootPolicy::Interior
            };
            let run = || single_run(&root, sharp, interior, policy, false, 128);
            let (a, one, _) = run()?;
            let (b, two, _) = run()?;
            assert!(one.depth > 0 && one.requests > 1);
            assert_eq!(a.outcome().visits(), (128, 128));
            assert_eq!(single_fingerprint(&a, &one), single_fingerprint(&b, &two));
        }
    }
    Ok(())
}
