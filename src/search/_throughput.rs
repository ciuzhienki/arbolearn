//! Measurements of the throughput of the search, ignored by default: `cargo test --release -- --ignored --nocapture throughput`.

use super::*;
use crate::_testing::Uniform;
use crate::_testing::othello::Othello;
use crate::driver::lockstep;
use crate::game::ZeroSum;

/// A single decision with many actions and cheap terminals isolates the cost of the root schedule.
#[derive(Clone, Hash)]
pub(super) struct Wide(pub(super) Option<u16>);

impl Game for Wide {
    type Action = u16;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u16>) {
        if self.0.is_none() {
            out.extend(0..4096);
        }
    }

    fn play(&mut self, action: u16) {
        self.0 = Some(action);
    }

    fn outcome(&self) -> Option<ZeroSum> {
        self.0.map(|a| ZeroSum(f64::from(a) / 4096.0))
    }
}

#[test]
fn adaptive_halving_limits_a_wide_root_to_the_budgeted_candidates() {
    for (budget, expected) in [(1, 1), (16, 5), (64, 16), (256, 42)] {
        let mut search = Search::new(Wide(None), Config::default());
        search.begin(Spec::adaptive(budget)).unwrap();
        crate::driver::single(&mut search, &mut Uniform, 4, || false).unwrap();
        let result = search.outcome();
        let actions = result.actions();
        assert_eq!(actions.iter().filter(|a| a.visits > 0).count(), expected);
        assert_eq!(actions.iter().map(|a| a.visits).sum::<u32>(), budget);
        let played = result.played_action().unwrap();
        assert!(actions.iter().any(|a| a.action == played && a.visits > 0));
    }
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_wide_halving() {
    measure_wide(Config::default(), Spec::halving(1024), 128);
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_wide_halving_with_live_reports() {
    let start = std::time::Instant::now();
    let mut visits = 0;
    for seed in 0..128 {
        let mut search = Search::new(
            Wide(None),
            Config {
                seed,
                ..Config::default()
            },
        );
        search.begin(Spec::halving(1024)).unwrap();
        let mut requests = Vec::new();
        search.step(1, &mut requests);
        let actions: Vec<_> = (0..4096).collect();
        search
            .resolve(
                requests[0].token,
                Evaluation {
                    actions: &actions,
                    priors: &[1.0; 4096],
                    value: ZeroSum(0.0),
                },
            )
            .unwrap();
        loop {
            let report = search.step(1, &mut requests);
            std::hint::black_box(search.outcome().played_action());
            if let Status::Finished(reason) = report.status {
                assert_eq!(reason, StopReason::Budget);
                break;
            }
            assert_eq!(report.placed, 1);
        }
        visits += search.total_new;
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{visits} visits in {seconds:.3} s: {:.0} visits per second",
        visits as f64 / seconds
    );
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_wide_puct_with_early_stopping() {
    measure_wide(
        Config {
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            stop_when_decided: true,
            ..Config::default()
        },
        Spec {
            root: RootPolicy::Interior,
            noise: Noise::Zero,
            ..Spec::halving(512)
        },
        512,
    );
}

fn measure_wide(config: Config, spec: Spec<u16>, rounds: u64) {
    let start = std::time::Instant::now();
    let mut visits = 0;
    for seed in 0..rounds {
        let mut search = Search::new(Wide(None), Config { seed, ..config });
        search.begin(spec.clone()).unwrap();
        crate::driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
        assert!(matches!(
            search.outcome().stop_reason(),
            Some(StopReason::Budget | StopReason::Decided)
        ));
        visits += search.total_new;
        std::hint::black_box(search.outcome().played_action());
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{visits} visits in {seconds:.3} s: {:.0} visits per second",
        visits as f64 / seconds
    );
}

/// Measures visits per second of one thread on Othello self-play with a uniform evaluator: `cargo test --release -- --ignored --nocapture throughput`.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_othello_self_play() {
    let games = 64;
    let budget = 64;
    let start = std::time::Instant::now();
    let mut visits = 0_u64;
    let mut positions: Vec<Othello> = vec![Othello::new(); games];
    for ply in 0..20 {
        let mut searches: Vec<Search<Othello>> = positions
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let mut s = Search::new(
                    p,
                    Config {
                        seed: (ply * games + i) as u64,
                        ..Config::default()
                    },
                );
                s.begin(Spec::halving(budget)).unwrap();
                s
            })
            .collect();
        lockstep(&mut searches, &mut Uniform, 1, || false).unwrap();
        for (p, s) in positions.iter_mut().zip(&searches) {
            visits += u64::from(s.outcome().actions().iter().map(|a| a.visits).sum::<u32>());
            if let Some(a) = s.outcome().played_action() {
                p.play(a);
            }
        }
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{visits} visits in {seconds:.3} s: {:.0} visits per second",
        visits as f64 / seconds
    );
}

/// Measures visits per second of one PUCT search on Othello with a uniform evaluator and one visit per batch, as the comparison with other libraries runs it: `cargo test --release -- --ignored --nocapture throughput_of_puct`.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_puct_search() {
    let rounds = 20;
    let budget = 20_000;
    let start = std::time::Instant::now();
    let mut visits = 0_u64;
    for round in 0..rounds {
        let config = Config {
            seed: round,
            interior: Interior::Puct {
                c: 1.25,
                fpu: 0.2,
                loss: None,
            },
            ..Config::default()
        };
        let mut search = Search::new(Othello::new(), config);
        search
            .begin(Spec {
                root: RootPolicy::Interior,
                noise: Noise::Zero,
                ..Spec::halving(budget)
            })
            .unwrap();
        crate::driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
        visits += u64::from(
            search
                .outcome()
                .actions()
                .iter()
                .map(|a| a.visits)
                .sum::<u32>(),
        );
    }
    let seconds = start.elapsed().as_secs_f64();
    println!(
        "{visits} visits in {seconds:.3} s: {:.0} visits per second",
        visits as f64 / seconds
    );
}

/// Reading a live recommendation should scale with the number of candidates, even when most candidates await independent responses.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_pending_reports() {
    for width in [64, 256, 1024] {
        let mut s = model::ModelSearch::new(
            &model::Prediction::Decision {
                handle: (),
                player: 0,
                value: ZeroSum(0.0),
                actions: (0..width).collect(),
                priors: vec![1.0; width as usize],
            },
            Config::default(),
        )
        .unwrap();
        s.begin(Spec {
            root: RootPolicy::Halving { candidates: width },
            ..Spec::halving(width * PACKET_DIVISOR)
        })
        .unwrap();
        let mut requests = Vec::new();
        assert_eq!(s.step(width, &mut requests).placed, width);
        assert_eq!(s.in_flight(), width);
        // Mix completed and pending visits, as on a device returning its first partial batch.
        for r in requests.iter().skip(3).step_by(4) {
            s.resolve(
                r.token,
                &model::Transition {
                    reward: ZeroSum(0.0),
                    discount: 1.0,
                    child: model::Prediction::Terminal(ZeroSum(f64::from(r.state.action % 10))),
                },
            )
            .unwrap();
        }
        let pending = s.in_flight();
        assert_eq!(pending, width - width / 4);
        let reports = 262_144 / width;
        let start = std::time::Instant::now();
        for _ in 0..reports {
            std::hint::black_box(s.outcome().played_action());
        }
        let seconds = start.elapsed().as_secs_f64();
        println!(
            "{width} candidates, {pending} outstanding requests, {reports} reports in {seconds:.6} s, {:.0} ns per report",
            seconds * 1e9 / f64::from(reports)
        );
    }
}

/// One long analysis among many positions that stop after the root evaluation.
#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_uneven_lockstep() {
    let start = std::time::Instant::now();
    let mut visits = 0;
    for seed in 0..8 {
        let mut searches: Vec<_> = (0..512)
            .map(|i| {
                let mut s = Search::new(
                    Othello::new(),
                    Config {
                        seed,
                        ..Config::default()
                    },
                );
                s.begin(Spec::halving(if i == 255 { 4096 } else { 0 }))
                    .unwrap();
                s
            })
            .collect();
        lockstep(&mut searches, &mut Uniform, 1, || false).unwrap();
        visits += searches.iter().map(|s| s.outcome().visits().1).sum::<u64>();
    }
    let seconds = start.elapsed().as_secs_f64();
    assert_eq!(visits, 8 * 4096);
    println!(
        "{visits} visits in {seconds:.3} s: {:.0} visits per second",
        visits as f64 / seconds
    );
}

/// Prepare sparse and fully visited roots outside the timer.
pub(super) fn measure_targets(label: &str, read: impl Fn(&Outcome<'_, Wide>, u16)) {
    const READS: u32 = 32;
    for (candidates, budget) in [(16, 1024), (4096, 4096)] {
        let mut search = Search::new(Wide(None), Config::default());
        search
            .begin(Spec {
                root: RootPolicy::Halving { candidates },
                ..Spec::halving(budget)
            })
            .unwrap();
        crate::driver::single(&mut search, &mut Uniform, 1, || false).unwrap();
        let out = search.outcome();
        let action = out.played_action().unwrap();
        assert_eq!(out.root_node().touched_count(), candidates as usize);
        read(&out, action);
        let mut blocks = [0.; 32];
        for block in &mut blocks {
            let start = std::time::Instant::now();
            for _ in 0..READS {
                read(std::hint::black_box(&out), action);
            }
            *block = start.elapsed().as_secs_f64() * 1e9 / f64::from(READS);
        }
        blocks.sort_unstable_by(f64::total_cmp);
        let mid = blocks.len() / 2;
        let median = (blocks[mid - 1] + blocks[mid]) / 2.;
        let p95 = blocks[(95 * blocks.len()).div_ceil(100) - 1];
        println!("{label} {candidates}/4096 median {median:.1} p95 {p95:.1} ns/read");
    }
}

#[test]
#[ignore = "a measurement, not a check; run in release mode"]
fn throughput_of_separate_training_targets() {
    measure_targets("separate", |out, _| {
        std::hint::black_box((out.improved_policy(), out.policy_value()));
    });
}
