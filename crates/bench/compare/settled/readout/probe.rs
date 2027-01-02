//! Public-API comparison. No project-private fixtures or external dependencies.
use arbolearn::driver::{self, Evaluated, Evaluator};
use arbolearn::game::{Game, ZeroSum};
use arbolearn::root::{BranchRule, PolicyCost, PriorUpdate, PriorValue, Rule, Target, TrainingTargets};
use arbolearn::search::{Config, RootPolicy, Search, Spec, Statistics};
use std::hint::black_box;
use std::io::{BufWriter, Write};
use std::time::Instant;

#[derive(Clone)]
struct Board {
    width: u32,
    choice: Option<u32>,
    tail: bool,
}
impl Game for Board {
    type Action = u32;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u32>) {
        if self.choice.is_none() {
            out.extend(0..self.width);
        }
    }
    fn play(&mut self, action: u32) {
        self.choice = Some(action);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.choice
            .map(|i| ZeroSum((f64::from(i % 13) - 6.0) * 0.125))
    }
}
struct Net;
impl Evaluator<Board> for Net {
    fn evaluate(&mut self, batch: &[&Board], out: &mut Vec<Evaluated<u32, ZeroSum>>) {
        for b in batch {
            let mut actions = vec![];
            b.legal_actions(&mut actions);
            let priors = actions
                .iter()
                .map(|&i| match (b.tail, i) {
                    (false, _) => 1. + ((i * 13 + 3) % 7) as f32,
                    (true, 0) => 1.,
                    (true, _) if i % 5 == 0 => f32::from_bits(1),
                    (true, _) => f32::from_bits((127 - 60) << 23),
                })
                .collect();
            out.push(Evaluated {
                value: ZeroSum(0.),
                actions,
                priors,
            });
        }
    }
}

// Label order, signed zero, fixed-player value and the complete cost must all agree.
fn record(w: &mut impl Write, labels: TrainingTargets<u32, ZeroSum>, cost: PolicyCost) {
    let (x, doubled) = cost.units();
    writeln!(
        w,
        "{:?} {:?} {} {:016x} {} {}",
        labels.value.map(|v| v.0.to_bits()),
        cost.actor(),
        cost.is_transfer(),
        x.to_bits(),
        doubled,
        labels.policy.len()
    )
    .unwrap();
    for (a, p) in labels.policy {
        writeln!(w, "{a} {:016x}", p.to_bits()).unwrap();
    }
}

fn measure(n: u32, mut run: impl FnMut()) {
    const BLOCKS: usize = 31;
    let mut samples = [0.0; BLOCKS];
    for _ in 0..3 * n {
        run();
    }
    for sample in &mut samples {
        let start = Instant::now();
        for _ in 0..n {
            run();
        }
        *sample = start.elapsed().as_nanos() as f64 / f64::from(n);
    }
    samples.sort_unstable_by(f64::total_cmp);
    // Nearest rank over equal-sized block averages, not individual latency.
    println!(
        "{n},{BLOCKS},{:.4},{:.4}",
        samples[BLOCKS / 2],
        samples[(95 * BLOCKS).div_ceil(100) - 1]
    );
}

fn main() {
    let check = match std::env::args().nth(1).as_deref() {
        Some("check") => true,
        Some("bench") => false,
        _ => panic!("expected check or bench"),
    };
    let mut w = BufWriter::new(std::io::stdout());
    let pair = if check {
        0
    } else {
        std::env::args().nth(2).unwrap().parse::<usize>().unwrap()
    };
    let phase = pair % 3;
    let mut controls = vec![
        ("dense8", 8, 8, 24),
        ("dense63", 63, 63, 189),
        ("dense129", 129, 129, 387),
        ("dense512", 512, 512, 1536),
        ("sparse", 4096, 16, 1024),
        ("reuse", 8192, 65, 257),
        ("tail", 65536, 7, 75),
        ("masked", 64, 32, 64),
        ("reset", 64, 32, 64),
    ];
    if !check {
        controls.retain(|(name, _, _, _)| matches!(*name, "dense8" | "dense512" | "sparse"));
        controls.rotate_left((pair / 3 + phase) % 3);
    }
    for (name, width, candidates, budget) in controls {
        let mut s = Search::new(
            Board {
                width,
                choice: None,
                tail: name == "tail",
            },
            Config::default(),
        );
        s.begin(Spec {
            root: RootPolicy::Halving { candidates },
            ..Spec::halving(budget)
        })
        .unwrap();
        driver::single(&mut s, &mut Net, 8, || false).unwrap();
        if matches!(name, "reuse" | "masked" | "reset") {
            let mut exclude = vec![];
            if name == "reuse" {
                exclude.push(
                    s.outcome()
                        .root_node()
                        .touched_edges()
                        .next()
                        .unwrap()
                        .action,
                );
            } else if name == "masked" {
                exclude.extend(0..width);
            }
            let statistics = if name == "reset" {
                Statistics::Reset
            } else {
                Statistics::Keep
            };
            s.begin(Spec {
                statistics,
                exclude,
                ..Spec::halving(0)
            })
            .unwrap();
            driver::single(&mut s, &mut Net, 8, || false).unwrap();
        }
        let out = s.outcome();
        let node = out.root_node();
        let touched = node.touched_edges().count();
        let visited = node.edges().filter(|e| e.visits > 0).count();
        let prior: BranchRule = PriorUpdate::new(0.7)
            .with_value(PriorValue::Transfer)
            .into();
        let visits = BranchRule::from(Rule::Visits);
        let choice = out
            .targets_with_cost(visits)
            .ok()
            .and_then(|(labels, _)| labels.policy.into_iter().find(|&(_, p)| p > 0.))
            .map_or(u32::MAX, |(a, _)| a);
        let judge = |a: &u32| Some(a % 3 == 0);
        if check {
            writeln!(w, "{name} {width} {touched} {visited}").unwrap();
            for edge in node.edges().filter(|e| e.value().is_some()) {
                writeln!(
                    w,
                    "{} {} {:016x}",
                    edge.action,
                    edge.visits,
                    edge.value().unwrap().0.to_bits()
                )
                .unwrap();
            }
            for (kind, rule) in [
                ("visits", visits),
                ("argmax", Rule::Argmax.into()),
                ("elite", Rule::Elite(3).into()),
                ("boltzmann", Rule::Boltzmann(0.25).into()),
                ("prior", prior),
                (
                    "reverse",
                    PriorUpdate::reverse_kl(1.5)
                        .with_max_kl(0.03)
                        .with_value(PriorValue::Transfer)
                        .into(),
                ),
            ] {
                let labels = out.targets_with_cost(rule);
                let report = out.evaluate_tree(Target::from(rule));
                if let Ok(row) = &report {
                    writeln!(w, "report {kind} {:016x}", row.value().0.to_bits()).unwrap();
                    for (b, p) in row.slots() {
                        writeln!(
                            w,
                            "{} {} {:016x} {:016x}",
                            b.action,
                            b.visits,
                            b.value.0.to_bits(),
                            p.to_bits()
                        )
                        .unwrap();
                    }
                }
                let reference = report.map(|r| (r.targets(), r.cost()));
                assert_eq!(labels, reference, "{name} {kind}");
                write!(w, "{kind} ").unwrap();
                match labels {
                    Ok((label, cost)) => record(&mut w, label, cost),
                    Err(e) => writeln!(w, "error {e:?}").unwrap(),
                }
            }
            write!(w, "combined ").unwrap();
            record(&mut w, out.training_targets(), PolicyCost::default());
            for (selected, stop) in [(choice, 0), (choice, 2), (u32::MAX, 0)] {
                let mut calls = Vec::new();
                let audit = out.audit_action(selected, |a| {
                    calls.push(*a);
                    if calls.len() == stop { None } else { judge(a) }
                });
                writeln!(w, "audit {selected} {stop} {calls:?} {audit:?}").unwrap();
            }
            for rule in [
                BranchRule::from(Rule::Boltzmann(0.)),
                PriorUpdate::new(-1.).into(),
            ] {
                writeln!(
                    w,
                    "invalid {:?} {:?}",
                    out.targets_with_cost(rule).err(),
                    out.evaluate_tree(Target::from(rule)).err()
                )
                .unwrap();
            }
        } else {
            let n = (32768 / (touched as u32).max(1)).clamp(8, 1024);
            let mut rules = [
                ("visits", visits),
                ("argmax", Rule::Argmax.into()),
                ("prior", prior),
            ];
            rules.rotate_left(phase);
            for (kind, rule) in rules {
                let target = Target::from(rule);
                print!("{name},{width},{touched},{visited},report_{kind},");
                measure(n, || {
                    black_box(black_box(&out).evaluate_tree(black_box(target)).unwrap());
                });
            }
        }
    }
    let mut widths = if check {
        vec![3u32, 8, 63, 129, 512, 2053, 8192, 0, 65, 7689, 10000]
    } else {
        vec![3u32, 7689, 63, 8192, 512, 10000, 129, 2053]
    };
    // Over 24 pairs each timed width visits each of the eight positions in all three rule orders.
    if !check {
        widths.rotate_left((pair / 3 + 2 * phase) % 8);
    }
    for width in widths {
        let out = arbolearn::sampled::Outcome {
            information_sets: 1,
            edges: width as usize,
            policy: (0..width)
                .map(|i| arbolearn::sampled::Move {
                    action: i % 7,
                    visits: 1 + i % 5,
                    mean: match i % 13 {
                        0 => -0.,
                        1 => 0.,
                        k => -f64::from(k),
                    },
                    probability: if width == 65 {
                        f64::NAN
                    } else {
                        f64::from((i + 1) % 11)
                    },
                })
                .collect(),
        };
        let mut rules = [
            ("visits", BranchRule::from(Rule::Visits)),
            ("argmax", Rule::Argmax.into()),
            (
                "prior",
                PriorUpdate::new(0.7).with_value(PriorValue::Soft).into(),
            ),
            ("greedy", Rule::GREEDY.into()),
            ("elite", Rule::Elite(3).into()),
            ("boltzmann", Rule::Boltzmann(0.25).into()),
            (
                "reverse",
                PriorUpdate::reverse_kl(1.5)
                    .with_max_kl(0.03)
                    .with_value(PriorValue::Soft)
                    .into(),
            ),
        ];
        if !check {
            rules[..3].rotate_left(phase);
        }
        for (kind, rule) in rules {
            if check {
                let mut weights = vec![0.; width as usize];
                let reference = out.write_targets_with_cost(rule, &mut weights);
                let report = out.evaluate_target(rule);
                assert_eq!(
                    report
                        .as_ref()
                        .map(|r| (r.value(), r.cost()))
                        .map_err(|e| *e),
                    reference
                );
                write!(w, "sampled {kind} {width} ").unwrap();
                match report {
                    Ok(row) => {
                        let cost = row.cost();
                        let (x, doubled) = cost.units();
                        writeln!(
                            w,
                            "{:016x} {:?} {} {:016x} {}",
                            row.value().to_bits(),
                            cost.actor(),
                            cost.is_transfer(),
                            x.to_bits(),
                            doubled
                        )
                        .unwrap();
                        assert_eq!(row.slots().len(), weights.len());
                        for ((b, p), (slot, expected)) in
                            row.slots().zip(out.policy.iter().zip(weights))
                        {
                            assert!(std::ptr::eq(b.action, &slot.action));
                            assert_eq!(b.value.to_bits(), slot.mean.to_bits());
                            assert_eq!(b.visits, u64::from(slot.visits));
                            assert_eq!(p.to_bits(), expected.to_bits());
                            writeln!(
                                w,
                                "{} {} {:016x} {:016x}",
                                b.action,
                                b.visits,
                                b.value.to_bits(),
                                p.to_bits()
                            )
                            .unwrap();
                        }
                    }
                    Err(e) => writeln!(w, "{e:?}").unwrap(),
                }
            } else if matches!(kind, "visits" | "argmax" | "prior") {
                print!("sampled,{width},{width},{width},report_{kind},");
                let target = Target::from(rule);
                measure((49152 / width).clamp(6, 4096), || {
                    black_box(black_box(&out).evaluate_target(black_box(target)).unwrap());
                });
            }
        }
    }
    w.flush().unwrap();
}
