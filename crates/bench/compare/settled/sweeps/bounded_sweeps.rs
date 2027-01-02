//! Compare complete repeated sweeps to the same fresh visits stopped by a fixed-sample proof.
#![cfg(all(feature = "search", feature = "rl"))]

use arbolearn::{
    rl::{
        Step,
        evolution::{CemConfig, CrossEntropy},
        planning::{Generator, Proposal, SampledPlanner},
    },
    rng::Rng,
    root::BoundedReturns,
    sampled::{self, RootSchedule, Scenarios, Tree},
};
use std::{convert::Infallible, fmt::Debug, ops::Range};

type Limits = (f64, f64);

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/crates/bench/compare/settled/sweeps/episodes.rs"
));

#[derive(Clone, Debug, PartialEq)]
struct Draw<A> {
    action: A,
    stream: Rng,
    bits: u64,
    steps: usize,
}

impl<A: Copy> Draw<A> {
    fn new(a: &A, r: &mut Rng, episode: fn(&A, &mut Rng) -> Trial) -> Self {
        let stream = r.clone();
        let (score, steps) = episode(a, r);
        Self {
            action: *a,
            stream,
            bits: score.to_bits(),
            steps,
        }
    }
}

// Compare retaining the original rows, filtering stale rows, and the exact full-draw reference at each barrier. Only the first list drives scheduling.
fn survivors(bounds: &[BoundedReturns<'_>], active: &[usize]) -> Vec<usize> {
    let now = BoundedReturns::contenders(bounds).collect::<Vec<_>>();
    let (mut leader, mut floor) = (active[0], f64::NEG_INFINITY);
    for &slot in active {
        let low = bounds[slot].mean_bounds().0;
        if low > floor {
            leader = slot;
            floor = low;
        }
    }
    let restricted = active
        .iter()
        .copied()
        .filter(|&slot| {
            let hi = bounds[slot].mean_bounds().1;
            hi > floor || (hi == floor && slot <= leader)
        })
        .collect::<Vec<_>>();
    assert_eq!(now, restricted);
    assert_eq!(
        BoundedReturns::settled_slot(bounds),
        (now.len() == 1).then_some(now[0])
    );
    now
}

// Deliberately incorrect Sequential schedule. Dropping a seed shifts every subsequent simulation. This diagnostic never feeds a real decision.
fn compressed<A>(
    width: usize,
    rounds: u32,
    trace: &[Draw<A>],
    episode: fn(&A, &mut Rng) -> Trial,
    limits: fn(&A) -> Limits,
) -> usize {
    let mut bounds = trace
        .iter()
        .take(width)
        .map(|t| BoundedReturns::uniform(u64::from(rounds), limits(&t.action)).unwrap())
        .collect::<Vec<_>>();
    let mut active = (0..width).collect::<Vec<_>>();
    let mut index = 0;
    for round in trace.chunks_exact(width) {
        for &i in &active {
            let (value, _) = episode(&round[i].action, &mut trace[index].stream.clone());
            index += 1;
            bounds[i].observe(value).unwrap();
        }
        active = BoundedReturns::contenders(&bounds).collect();
        if active.len() == 1 {
            break;
        }
    }
    assert_eq!(active.len(), 1);
    active[0]
}

#[test]
fn later_equal_slots_are_removed_but_earlier_ties_are_still_live() {
    for (last, expected) in [(0., 1), (1., 0)] {
        let wide = BoundedReturns::uniform(2, (0., 1.)).unwrap();
        let fixed = BoundedReturns::uniform(2, (0.5, 0.5)).unwrap();
        let mut rows = [wide.clone(), fixed.clone(), wide, fixed];
        for (q, x) in rows.iter_mut().zip([0., 0.5, 0., 0.5]) {
            q.observe(x).unwrap();
        }
        let active = survivors(&rows, &[0, 1, 2, 3]);
        assert_eq!(active, [0, 1]);
        rows[0].observe(last).unwrap();
        rows[1].observe(0.5).unwrap();
        assert_eq!(survivors(&rows, &active), [expected]);
        assert_eq!(rows[2].remaining(), 1);
        assert_eq!(rows[3].remaining(), 1);
    }
}

#[test]
fn stale_ceiling_stays_out_when_another_slot_overtakes_the_best_floor() {
    let mut rows = [
        BoundedReturns::uniform(2, (0., 0.25)).unwrap(),
        BoundedReturns::uniform(2, (0.5, 0.5)).unwrap(),
        BoundedReturns::uniform(2, (0., 1.)).unwrap(),
    ];
    for (q, x) in rows.iter_mut().zip([0.25, 0.5, 0.75]) {
        q.observe(x).unwrap();
    }
    let active = survivors(&rows, &[0, 1, 2]);
    assert_eq!(active, [1, 2]);
    rows[1].observe(0.5).unwrap();
    rows[2].observe(1.).unwrap();
    assert_eq!(survivors(&rows, &active), [2]);
    assert_eq!(rows[0].remaining(), 1);
}

#[derive(Clone, Copy)]
struct Cell {
    width: usize,
    rounds: u32,
    extra: usize,
    scenarios: Scenarios,
}

impl Cell {
    fn check<A, M>(
        self,
        task: &str,
        seeds: Range<u64>,
        model: M,
        episode: fn(&A, &mut Rng) -> Trial,
        limits: fn(&A) -> Limits,
    ) where
        A: Copy + PartialEq + Debug,
        M: Proposal<usize, Action = A, Candidate = A, Parameters = ()>,
        M::Error: Debug,
    {
        let Self {
            width,
            rounds,
            extra,
            scenarios,
        } = self;
        assert!(extra < width);
        let budget = width * rounds as usize + extra;
        let target = |slot| rounds + u32::from(slot < extra);
        let ids = (0..seeds.clone().count()).collect::<Vec<_>>();
        let roots = seeds.zip(&ids).collect::<Vec<_>>();
        let mut tape = vec![Vec::new(); roots.len()];
        let mut filtered = vec![Vec::new(); roots.len()];
        let checking = std::cell::Cell::new(false);
        let (reference, choices, config, mut proposal) = {
            let step = |&i: &usize, a: &A, r: &mut Rng| {
                let d = Draw::new(a, r, episode);
                let reward = f64::from_bits(d.bits);
                let (lo, hi) = limits(a);
                assert!((lo..=hi).contains(&reward));
                if checking.get() {
                    filtered[i].push(d);
                } else {
                    tape[i].push(d);
                }
                Ok::<_, Infallible>(Step::terminal(i, reward))
            };
            let schedule = RootSchedule {
                initial_rounds: rounds + u32::from(extra != 0),
                scenarios,
            };
            let mut planner = SampledPlanner::repeated_sweep(step, model, width as u32, schedule)
                .unwrap()
                .with_batch_limit(roots.len());
            planner.config.simulations = budget as u32;
            let full = planner.search(&roots).unwrap();
            checking.set(true);
            let choices = planner.recommend_bounded(&roots, |_, a| limits(a)).unwrap();
            (full, choices, planner.config, planner.model)
        };
        let mut guidance = Vec::new();
        proposal
            .predict_root(&ids.iter().collect::<Vec<_>>(), &mut guidance)
            .unwrap();
        assert_eq!(guidance.len(), roots.len());
        assert_eq!(reference.len(), roots.len());
        assert_eq!(choices.len(), roots.len());
        for ((seed, &id), row) in roots.into_iter().zip(reference) {
            let trace = &tape[id];
            assert_eq!(trace.len(), budget);
            for (i, arm) in row.policy.iter().enumerate() {
                assert_eq!(arm.visits, target(i));
            }
            let expected = row.best_mean_slot().unwrap();
            if extra == 0 {
                assert_eq!(row.best_slot(), Some(expected));
            }
            assert_eq!(choices[id], row.policy[expected].action);
            let full: usize = trace.iter().map(|d| d.steps).sum();
            let mut partial = Tree::new(id, config, seed).unwrap();
            let later_alias = row
                .policy
                .iter()
                .take(expected)
                .any(|m| m.action == row.policy[expected].action);
            let tied = expected > 0
                && row
                    .policy
                    .iter()
                    .enumerate()
                    .any(|(i, m)| i != expected && m.mean == row.policy[expected].mean);
            if extra == 0 && scenarios == Scenarios::Shared {
                assert!(!later_alias)
            }
            let mut proofs = Vec::new();
            let mut full_proofs = Vec::new();
            let mut active = (0..width).collect::<Vec<_>>();
            let (mut paid, mut steps, mut after_skip, mut round_steps) =
                (0usize, 0usize, 0usize, 0usize);
            let mut done = None;
            for (k, original) in trace.iter().enumerate() {
                let q = partial
                    .try_request(|s, slot, r| {
                        Ok::<_, sampled::Error>(
                            proposal.draw(s, &guidance[id].policy, slot, r).unwrap(),
                        )
                    })
                    .unwrap()
                    .unwrap();
                assert_eq!(q.depth, 1);
                assert_eq!(q.action, original.action);
                let mut rng = Rng::new(q.seed);
                assert_eq!(rng, original.stream);
                let i = k % width;
                if k < width {
                    let start =
                        BoundedReturns::uniform(u64::from(target(i)), limits(&q.action)).unwrap();
                    full_proofs.push(start.clone());
                    proofs.push(start);
                }
                let marker = if active.binary_search(&i).is_ok() {
                    if k > paid {
                        after_skip += 1;
                        if scenarios == Scenarios::Sequential {
                            assert_ne!(rng, trace[paid].stream);
                        }
                    }
                    let d = Draw::new(&q.action, &mut rng, episode);
                    assert_eq!(&d, original);
                    assert_eq!(filtered[id][paid], d);
                    steps += d.steps;
                    paid += 1;
                    let score = f64::from_bits(d.bits);
                    proofs[i].observe(score).unwrap();
                    score
                } else {
                    // Advance the predetermined schedule with an admissible endpoint.
                    // Do not observe it. The auxiliary tree is never read for evidence.
                    limits(&q.action).0
                };
                partial
                    .resolve(Step::terminal(id, marker).backup(1.), 0., None)
                    .unwrap();
                // Full-tape values are used only for retrospective assertions and costs.
                full_proofs[i]
                    .observe(f64::from_bits(original.bits))
                    .unwrap();
                round_steps += original.steps;
                if i + 1 == width || k + 1 == budget {
                    active = survivors(&proofs, &active);
                    assert!(BoundedReturns::contenders(&full_proofs).eq(active.iter().copied()));
                    if let [winner] = active.as_slice() {
                        assert_eq!(*winner, expected);
                        done = Some(k + 1);
                        break;
                    }
                }
            }
            let requested = done.unwrap();
            assert_eq!(filtered[id].len(), paid);
            if extra != 0 {
                let leader = row.best_slot().unwrap();
                assert!(leader < extra);
                let changed = row.policy[leader].action != row.policy[expected].action;
                println!(
                    "{task},{seed},{scenarios:?},{width},{rounds},{extra},{expected},{leader},{},{budget},{paid},{full},{steps},{after_skip}",
                    usize::from(changed)
                );
                continue;
            }
            let (wrong, different) =
                if scenarios == Scenarios::Sequential && task.starts_with("binary") {
                    let wrong = compressed(width, rounds, trace, episode, limits);
                    (wrong as i32, trace[wrong].action != trace[expected].action)
                } else {
                    (-1, false)
                };
            println!(
                "{task},{seed},{scenarios:?},{width},{rounds},{expected},{},{full},{requested},{round_steps},{paid},{steps},{},{},{after_skip},{wrong},{}",
                trace.len(),
                usize::from(later_alias),
                usize::from(tied),
                usize::from(different)
            );
        }
    }
}

fn model<const N: usize>() -> CrossEntropy {
    CrossEntropy::new(
        [0.; N],
        1.,
        CemConfig {
            population: 48,
            elite: 6,
            floor: 0.04,
        },
        0,
    )
    .unwrap()
}

fn panel(seeds: Range<u64>) {
    println!(
        "\ntask,seed,scenario,width,rounds,winner,visits,full_steps,requested,round_steps,paid,steps,later_alias,nonfirst_tie,after_skip,compressed,changed_action"
    );
    for scenarios in [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared] {
        let c = Cell {
            width: 8,
            rounds: 16,
            extra: 0,
            scenarios,
        };
        let coin = || Generator::new(|_: &usize, rng| rng.open01() < 0.5, |_| 0.);
        c.check("binary", seeds.clone(), coin(), binary, |_| (0., 10.));
        c.check("binary-safe", seeds.clone(), coin(), binary, |&risk| {
            if risk { (0., 10.) } else { (6., 6.) }
        });
        c.check(
            "cart",
            seeds.clone(),
            model::<4>().proposal::<4, _>(|_: &usize| 0.).unwrap(),
            cart,
            |_| (1., 500.),
        );
        for p in [
            c,
            Cell {
                width: 48,
                rounds: 4,
                extra: 0,
                scenarios,
            },
        ] {
            p.check(
                "pendulum",
                seeds.clone(),
                model::<5>().proposal::<5, _>(|_: &usize| 0.).unwrap(),
                pendulum,
                |_| (-3400., 0.),
            );
        }
    }
}

#[test]
#[ignore]
fn partial() {
    println!(
        "\ntask,seed,scenario,width,rounds,extra,winner,leader,changed,visits,paid,full_steps,steps,after_skip"
    );
    for scenarios in [Scenarios::Sequential, Scenarios::BySlot, Scenarios::Shared] {
        for rounds in [4, 16] {
            for extra in [1, 4, 7] {
                let c = Cell {
                    width: 8,
                    rounds,
                    extra,
                    scenarios,
                };
                for first in [28_503_000, 28_504_000] {
                    let seeds = first..first + 64;
                    c.check(
                        "binary",
                        seeds.clone(),
                        Generator::new(|_: &usize, rng| rng.open01() < 0.5, |_| 0.),
                        binary,
                        |_| (0., 10.),
                    );
                    c.check(
                        "cart",
                        seeds.clone(),
                        model::<4>().proposal::<4, _>(|_: &usize| 0.).unwrap(),
                        cart,
                        |_| (1., 500.),
                    );
                    c.check(
                        "pendulum",
                        seeds,
                        model::<5>().proposal::<5, _>(|_: &usize| 0.).unwrap(),
                        pendulum,
                        |_| (-3400., 0.),
                    );
                }
            }
        }
    }
}

#[test]
fn controls() {
    for (scores, first, winner) in [([1., 0.], 4, 0), ([0., 1.], 5, 1), ([0.5, 0.5], 8, 0)] {
        let mut bounds = [
            BoundedReturns::uniform(8, (0., 1.)).unwrap(),
            BoundedReturns::uniform(8, (0., 1.)).unwrap(),
        ];
        for t in 1..=8 {
            for (q, x) in bounds.iter_mut().zip(scores) {
                q.observe(x).unwrap();
            }
            assert_eq!(
                BoundedReturns::settled_slot(&bounds),
                (t >= first).then_some(winner)
            );
        }
    }
}

#[test]
#[ignore]
fn smoke() {
    panel(8841..8843)
}

#[test]
#[ignore]
fn first() {
    panel(28_491_000..28_491_032)
}

#[test]
#[ignore]
fn second() {
    panel(28_492_000..28_492_032)
}

#[test]
#[ignore]
fn third() {
    panel(28_493_000..28_493_032)
}
#[test]
#[ignore]
fn fourth() {
    panel(28_494_000..28_494_032)
}
