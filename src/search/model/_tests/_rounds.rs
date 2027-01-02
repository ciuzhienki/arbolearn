//! Compare a model at the horizon with single-visit halving, including
//! turn-by-turn admission, changing value scales and a partial last round.

use super::*;

type Session = ModelSearch<u32, u8, Score>;

fn begin(width: u8, depth: u32, budget: u32, config: Config, mask: bool) -> Session {
    let prediction = Prediction::Decision {
        handle: 100 + (config.seed % 1000) as u32,
        player: 0,
        value: score(-0.7),
        actions: (0..width).collect(),
        priors: (0..width).map(|i| f32::from(i % 4 + 1)).collect(),
    };
    let mut tree =
        Session::new_with_horizon(&prediction, config, NonZeroU32::new(depth).unwrap()).unwrap();
    let mut spec = Spec::halving(budget);
    if mask {
        spec.noise = Noise::Zero;
        spec.exclude = (3..width).step_by(4).collect();
    }
    tree.begin(spec).unwrap();
    tree
}

#[derive(Default)]
struct Run {
    inputs: Vec<(u32, u8)>,
    widest: u32,
    packets: usize,
}

fn play(tree: &mut Session, fast: bool) -> Run {
    let mut run = Run::default();
    let mut requests = Vec::new();
    loop {
        let k = if fast { tree.serial_packet() } else { 1 };
        let report = tree.step(k, &mut requests);
        run.widest = run.widest.max(k);
        run.packets += 1;
        if k > 1 {
            assert_eq!(report.placed, k);
            assert!(requests.is_empty());
        }
        for r in requests.drain(..) {
            assert_eq!(tree.serial_packet(), 1);
            let a = r.state.action;
            run.inputs.push((r.state.parent, a));
            let v = score(f64::from(a % 3) * 0.25 - 0.3);
            let child = if a.is_multiple_of(4) {
                Prediction::Terminal(v)
            } else {
                Prediction::Decision {
                    handle: u32::from(a) + 101,
                    player: 0,
                    value: v,
                    actions: vec![0, 1],
                    priors: vec![2., 1.],
                }
            };
            tree.resolve(
                r.token,
                &Transition {
                    reward: score(f64::from((a * 7) % 11) / 13.),
                    discount: 0.85,
                    child,
                },
            )
            .unwrap();
        }
        if matches!(report.status, Status::Finished(_)) {
            assert_eq!(tree.serial_packet(), 1);
            return run;
        }
    }
}

fn compare(width: u8, depth: u32, budget: u32, config: Config, mask: bool) -> Run {
    let new = || begin(width, depth, budget, config, mask);
    let (mut a, mut b) = (new(), new());
    let slow = play(&mut a, false);
    let fast = play(&mut b, true);
    assert_eq!(slow.inputs, fast.inputs);
    assert_same(&mut a, &mut b);
    assert_eq!(a.into_handles(), b.into_handles());
    fast
}

fn assert_same(a: &mut Session, b: &mut Session) {
    assert_eq!(a.core.finished, b.core.finished);
    assert_eq!(a.outcome().actions(), b.outcome().actions());
    assert_eq!(a.outcome().value(), b.outcome().value());
    assert_eq!(a.outcome().visits(), b.outcome().visits());
    assert_eq!(a.outcome().played_action(), b.outcome().played_action());
    assert_eq!(
        a.outcome().training_targets(),
        b.outcome().training_targets()
    );
    assert_eq!(a.take_released(), b.take_released());
}

#[test]
fn fill_rounds_only_between_eliminations() {
    for width in [2, 3, 7, 16, 21] {
        for transform in [Transform::Gumbel, Transform::Standardized] {
            for reconsider in [true, false] {
                for budget in [1, 8, 37, 99, 513] {
                    let config = Config {
                        seed: u64::from(budget),
                        transform,
                        reconsider,
                        ..Default::default()
                    };
                    let run = compare(width, 1, budget, config, !budget.is_multiple_of(3));
                    if budget == 513 {
                        assert!(run.widest > 1);
                        assert!(run.packets < 180);
                    }
                }
            }
        }
    }
}

#[test]
fn one_decision_merges_only_complete_rounds_with_fixed_children() {
    for width in [2, 7, 21] {
        for reconsider in [false, true] {
            let config = Config {
                reconsider,
                variance: true,
                ..Default::default()
            };
            let mut a = begin(width, 1, 513, config, true);
            let mut b = begin(width, 9, 513, config, true);
            b.horizon.decisions = Some(1);
            let slow = play(&mut a, false);
            let fast = play(&mut b, true);
            assert!(fast.widest > 1);
            assert_eq!(slow.inputs, fast.inputs);
            assert_same(&mut a, &mut b);
        }
    }

    // Even with new visits on both survivors, the chance prediction
    // leaves outcomes to draw. Root visits are not fixed yet.
    let mut tree = begin(2, 9, 257, Config::default(), false);
    tree.horizon.decisions = Some(1);
    let mut requests = Vec::new();
    for chance in [false, true] {
        assert_eq!(tree.step(1, &mut requests).placed, 1);
        let child = if chance {
            Prediction::Chance {
                handle: 9000,
                value: score(0.),
                outcomes: vec![(1, 0.5), (4, 0.5)],
            }
        } else {
            Prediction::Terminal(score(0.))
        };
        tree.resolve(
            requests.pop().unwrap().token,
            &Transition {
                reward: score(0.),
                discount: 1.,
                child,
            },
        )
        .unwrap();
    }
    assert!(tree.core.fixed_rounds(|_| true).unwrap() > 1);
    assert_eq!(tree.serial_packet(), 1);
    let run = play(&mut tree, true);
    assert!(run.inputs.contains(&(9000, 1)) && run.inputs.contains(&(9000, 4)));
}

#[test]
fn early_stopping_and_deeper_rollouts_keep_their_exact_steps() {
    let stop = Config {
        stop_when_decided: true,
        ..Default::default()
    };
    assert_eq!(compare(7, 1, 401, stop, false).widest, 1);
    assert_eq!(compare(7, 2, 401, Config::default(), true).widest, 1);
}

#[test]
#[ignore = "compare one-transition model search at fixed visit budgets"]
fn time_fixed_rounds() {
    use std::{hint::black_box, time::Instant};
    for (width, budget) in [(7, 64), (16, 256), (16, 2048), (32, 8191)] {
        let config = Config {
            seed: 42,
            ..Default::default()
        };
        let check = compare(width, 1, budget, config, false);
        let mut times: [Vec<f64>; 2] = Default::default();
        for i in 0..=48 {
            for j in [i % 2, 1 - i % 2] {
                let mut tree = begin(width, 1, budget, config, false);
                let start = Instant::now();
                black_box(play(&mut tree, j == 1));
                let us = start.elapsed().as_secs_f64() * 1e6;
                if i != 0 {
                    times.get_mut(j).unwrap().push(us);
                }
            }
        }
        for (fast, mut samples) in times.into_iter().enumerate() {
            samples.sort_unstable_by(f64::total_cmp);
            eprintln!(
                "width={width} visits={budget} merged_packets={} fast={fast} median_us={:.2} p95_us={:.2}",
                check.packets,
                samples.get(23).unwrap().midpoint(*samples.get(24).unwrap()),
                samples.get(45).unwrap()
            );
        }
    }
}

#[test]
fn reuse_mask_changes_and_cancellation_restore_the_same_rounds() {
    let config = Config {
        seed: 5,
        variance: true,
        reconsider: true,
        ..Default::default()
    };
    let new = || begin(13, 1, 99, config, false);
    let (mut a, mut b) = (new(), new());
    let mut requests = vec![];
    for tree in [&mut a, &mut b] {
        assert_eq!(tree.step(1, &mut requests).placed, 1);
        assert_eq!(tree.serial_packet(), 1);
        tree.cancel_request(requests.pop().unwrap().token).unwrap();
        assert_eq!(tree.serial_packet(), 1);
    }
    let run = |a: &mut Session, b: &mut Session| {
        assert_eq!(play(a, false).inputs, play(b, true).inputs);
        assert_same(a, b);
    };
    run(&mut a, &mut b);
    for (budget, statistics, exclude) in [
        (301, Statistics::Keep, vec![2, 5]),
        (111, Statistics::Extend, vec![]),
        (1023, Statistics::Extend, vec![1, 4, 9, 10]),
        (503, Statistics::Reset, vec![2]),
    ] {
        for tree in [&mut a, &mut b] {
            tree.begin(Spec {
                statistics,
                exclude: exclude.clone(),
                ..Spec::halving(budget)
            })
            .unwrap();
            assert_eq!(tree.serial_packet(), 1);
        }
        run(&mut a, &mut b);
    }
}

#[derive(Default)]
struct Batches(Vec<Vec<(u32, u8)>>);

impl Evaluator<u32, u8, Score> for Batches {
    fn evaluate(&mut self, inputs: &[&Input<u32, u8>], out: &mut Vec<Transition<u32, u8, Score>>) {
        self.0
            .push(inputs.iter().map(|r| (r.parent, r.action)).collect());
        for input in inputs {
            out.push(Transition {
                reward: score(f64::from(input.action % 5)),
                discount: 0.75,
                child: Prediction::Decision {
                    handle: input.parent * 1000 + u32::from(input.action),
                    value: score(f64::from(input.action) * 0.7),
                    player: 0,
                    actions: vec![0, 1],
                    priors: vec![2., 1.],
                },
            });
        }
    }
}

#[test]
fn a_complete_plan_preserves_bounded_inference_order_and_handle_retirement() {
    let make = || {
        [(7, 331), (2, 75), (16, 131), (4, 96), (12, 3)]
            .into_iter()
            .enumerate()
            .map(|(i, (width, budget))| {
                begin(
                    width,
                    1,
                    budget,
                    Config {
                        seed: i as u64,
                        reconsider: i % 2 == 0,
                        variance: true,
                        ..Default::default()
                    },
                    true,
                )
            })
            .collect::<Vec<_>>()
    };
    for k in [1, 4] {
        for limit in [1, 2, 8, usize::MAX] {
            let (mut a, mut b) = (make(), make());
            let (mut slow, mut fast) = (Batches::default(), Batches::default());
            lockstep_bounded(&mut a, &mut slow, k, limit, || false).unwrap();
            plan(&mut b, &mut fast, k, limit, None).unwrap();
            assert_eq!(slow.0, fast.0);
            assert!(fast.0.iter().all(|x| x.len() <= limit));
            for (a, b) in a.iter_mut().zip(&mut b) {
                assert_same(a, b);
            }
        }
    }
}

#[test]
fn serial_checkpoints_include_recommendations_from_inside_cached_rounds() {
    let mut tree = begin(7, 1, 257, Config::default(), false);
    tree.begin_with_checkpoints(Spec::halving(257), NonZeroU32::new(5).unwrap())
        .unwrap();
    let run = play(&mut tree, true);
    assert_eq!(run.widest, 1);
    let out = tree.outcome();
    let samples = out.checkpoints().unwrap().observations();
    assert_eq!(
        samples.iter().map(|x| x.0).collect::<Vec<_>>(),
        [5, 10, 20, 40, 80, 160]
    );
}

#[test]
fn overlapping_requests_report_a_missed_checkpoint_without_counting_a_pending_result() {
    let run = |overlap| {
        let mut tree = Session::new(&root(), Config::default()).unwrap();
        tree.begin_with_checkpoints(
            Spec {
                noise: Noise::Zero,
                ..Spec::halving(2)
            },
            NonZeroU32::MIN,
        )
        .unwrap();
        let mut pending = Vec::new();
        for slot in 0..2 {
            assert_eq!(tree.step(1, &mut pending).placed, 1);
            assert_eq!(tree.outcome().missed_checkpoints(), None);
            if slot == 0 && overlap {
                continue;
            }
            for request in pending.drain(..) {
                tree.resolve(
                    request.token,
                    &Transition {
                        reward: score(f64::from(request.state.action + 1)),
                        discount: 1.,
                        child: Prediction::Terminal(score(0.)),
                    },
                )
                .unwrap();
            }
        }
        let out = tree.outcome();
        assert_eq!(out.missed_checkpoints(), Some(u32::from(overlap)));
        let target = out.checkpoint_targets(out.checkpoints().unwrap()).unwrap();
        let expected = if overlap { 0. } else { 0.5 };
        assert_eq!(target.policy, [(0, expected), (1, 1. - expected)]);
        out.actions()
    };
    assert_eq!(run(false), run(true));
}

#[test]
fn cancelling_a_pending_visit_reopens_one_admission_without_crossing_the_cut() {
    for spill in [Spill::Root, Spill::Lateral] {
        let config = Config {
            reconsider: true,
            spill,
            ..Default::default()
        };
        // Two visits per edge, then two of the four compete for four more.
        let mut tree = begin(4, 4, 16, config, false);
        let mut pending = Vec::new();
        for (round, count) in [4, 4, 2].into_iter().enumerate() {
            assert_eq!(tree.step(8, &mut pending).placed, count);
            if round == 0 {
                assert_eq!(tree.core.held, if spill == Spill::Root { 4 } else { 0 });
            }
            let cut = (round == 2).then_some(2);
            if round != 1 {
                let view = tree.outcome().halving().unwrap();
                assert_eq!(view.survivor_count(), 4);
                assert_eq!(view.pending_cut(), cut);
                let visits = tree.outcome().visits();
                assert_eq!(tree.step(8, &mut pending).status, Status::Waiting);
                let cancelled = pending.pop().unwrap();
                tree.cancel_request(cancelled.token).unwrap();
                assert_eq!(tree.outcome().visits(), (visits.0, visits.1 - 1));
                assert_eq!(tree.step(8, &mut pending).placed, 1);
                assert_eq!(pending.last().unwrap().state, cancelled.state);
                assert_eq!(tree.outcome().visits(), visits);
                assert_eq!(tree.outcome().halving().unwrap().pending_cut(), cut);
            }
            for r in pending.drain(..) {
                tree.resolve(
                    r.token,
                    &Transition {
                        reward: score(0.),
                        discount: 1.,
                        child: Prediction::Decision {
                            handle: 10 * r.state.parent + u32::from(r.state.action),
                            player: 0,
                            value: score(0.),
                            actions: vec![0],
                            priors: vec![1.],
                        },
                    },
                )
                .unwrap();
            }
        }
        assert_eq!(tree.outcome().visits(), (10, 10));
        assert_eq!(tree.step(8, &mut pending).placed, 2);
        let view = tree.outcome().halving().unwrap();
        assert_eq!(view.survivor_count(), 2);
        assert_eq!(view.pending_cut(), None);
        tree.cancel();
        assert_eq!(tree.outcome().visits(), (10, 10));
    }
}
