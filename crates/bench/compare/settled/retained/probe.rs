// Temporary isolated test only. No allocator hooks in the candidate patch.
use super::_tests::run;
use super::_throughput::Wide;
use super::{Config, Evaluation, RootPolicy, Search, Spec, Statistics};
use crate::_testing::dice::{Dice, RISKY};
use crate::_testing::othello::Othello;
use crate::_testing::{Bounded, Hashed, Uniform, legal};
use crate::root::{
    self, Branch, BranchRule, PriorUpdate, PriorValue, Rule, Target, TreeEvaluation,
};
use crate::sampled;
use crate::utility::{GeneralSum, Utility, ZeroSum};
use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Debug;
use std::fs::File;
use std::io::{BufWriter, Write};

struct Meter;
#[global_allocator]
static ALLOC: Meter = Meter;
thread_local! {static CURRENT: Cell<Option<(usize,usize)>>=const {Cell::new(None)};}
fn charge(n: usize) {
    let _ = CURRENT.try_with(|c| {
        if let Some((count, bytes)) = c.get() {
            c.set(Some((count + 1, bytes + n)));
        }
    });
}
// SAFETY: Pass every argument unchanged to System. The thread-local counter cannot allocate and never reads, stores, or replaces a pointer.
unsafe impl GlobalAlloc for Meter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        charge(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        charge(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        charge(n);
        unsafe { System.realloc(p, l, n) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
}

struct Output {
    bits: BufWriter<File>,
    alloc: BufWriter<File>,
}
impl Output {
    fn row<A: Debug, U: Utility>(
        &mut self,
        tag: &str,
        n: usize,
        f: impl FnOnce() -> Result<TreeEvaluation<A, U>, root::Error>,
    ) {
        CURRENT.with(|x| x.set(Some((0, 0))));
        let got = f();
        let (count, bytes) = CURRENT.with(|x| x.replace(None).unwrap());
        writeln!(self.alloc, "{tag} {n} {count} {bytes}").unwrap();
        let record = &mut self.bits;
        let row = match got {
            Err(e) => {
                writeln!(record, "err {tag} {n} {e:?}").unwrap();
                return;
            }
            Ok(row) => row,
        };
        let charge = row.cost();
        let (unit, doubled) = charge.units();
        writeln!(
            record,
            "ok {tag} {n} {} {:?} {} {:016x} {doubled}",
            row.slots().len(),
            charge.actor(),
            charge.is_transfer(),
            unit.to_bits()
        )
        .unwrap();
        for p in 0..U::PLAYERS {
            record
                .write_all(&row.value().of(p).to_bits().to_le_bytes())
                .unwrap();
        }
        for (b, p) in row.slots() {
            write!(record, "{:?}:", b.action).unwrap();
            record.write_all(&b.visits.to_le_bytes()).unwrap();
            record.write_all(&p.to_bits().to_le_bytes()).unwrap();
            for j in 0..U::PLAYERS {
                record
                    .write_all(&b.value.of(j).to_bits().to_le_bytes())
                    .unwrap();
            }
        }
        writeln!(record).unwrap();
    }
}

fn rules() -> [(&'static str, BranchRule); 12] {
    [
        ("forward", PriorUpdate::new(1.25).into()),
        ("frozen", PriorUpdate::new(f64::MAX).with_max_kl(0.).into()),
        (
            "soft",
            PriorUpdate::new(0.375).with_value(PriorValue::Soft).into(),
        ),
        (
            "transfer",
            PriorUpdate::new(1.125)
                .with_value(PriorValue::Transfer)
                .into(),
        ),
        ("cap", PriorUpdate::new(0.65).with_max_kl(0.03125).into()),
        ("reverse", PriorUpdate::reverse_kl(1.5).into()),
        (
            "reverse_cap",
            PriorUpdate::reverse_kl(2.)
                .with_max_kl(0.125)
                .with_value(PriorValue::Soft)
                .into(),
        ),
        ("invalid", PriorUpdate::new(-1.).into()),
        ("argmax", Rule::Argmax.into()),
        ("visits", Rule::Visits.into()),
        ("elite", Rule::Elite(0).into()),
        ("boltzmann", Rule::Boltzmann(0.625).into()),
    ]
}

fn direct(out: &mut Output) {
    for n in [0, 1, 2, 7, 16, 33, 63, 64, 65, 97, 129, 257, 513] {
        for mode in 0..=9 {
            let mut row = sampled::Outcome {
                edges: n,
                information_sets: 1,
                policy: (0..n)
                    .map(|i| sampled::Move {
                        action: (i % 7) as u16,
                        mean: match i % 17 {
                            0 => -0.,
                            1 => 0.,
                            _ => ((i * 37) % 41) as f64 - 21.,
                        },
                        visits: if i % 5 == 0 { 0 } else { u32::MAX - i as u32 },
                        probability: if i % 6 == 1 {
                            -0.
                        } else {
                            ((i * 43) % 17 + 1) as f64 / 128.
                        },
                    })
                    .collect(),
            };
            if mode == 1 || mode == 2 {
                for x in &mut row.policy {
                    x.probability = 0.;
                }
            }
            if let Some(x) = row.policy.last_mut() {
                match mode {
                    2 => x.mean = f64::NAN,
                    3 => {
                        x.mean = f64::NAN;
                        x.probability = -1.;
                    }
                    4 => x.probability = f64::from_bits(1),
                    5 => x.probability = f64::MAX,
                    6 => {
                        x.probability = f64::from(f32::from_bits(1));
                        x.mean = -747.;
                    }
                    7 => {
                        x.probability = f64::from(f32::MAX);
                        x.mean = 1156.;
                    }
                    8 => {
                        x.probability = -0.;
                        x.mean = f64::INFINITY;
                    }
                    9 => {
                        x.mean = -f64::MAX;
                    }
                    _ => {}
                }
            }
            for (label, rule) in rules() {
                let tag = format!("sampled/{mode}/{label}");
                out.row(&tag, n, || row.evaluate_target(Target::from(rule)));
                let branches = row
                    .policy
                    .iter()
                    .map(|x| Branch {
                        action: x.action,
                        visits: u64::from(x.visits),
                        value: GeneralSum([x.mean, if x.action == 2 { f64::MAX } else { -x.mean }]),
                    })
                    .collect();
                let priors = Some(row.policy.iter().map(|x| x.probability).collect());
                let tag = format!("owned/{mode}/{label}");
                out.row(&tag, n, || rule.evaluate_root(1, branches, priors));
            }
        }
        for (label, rule) in rules() {
            for (player, priors) in [
                (0, None),
                (0, Some(vec![0.; n + 1])),
                (1, Some(vec![0.; n + 1])),
            ] {
                let slots = (0..n)
                    .map(|i| Branch::new(i, if i % 2 == 0 { -0. } else { 1. }))
                    .collect();
                let tag = format!("implicit/{player}/{label}");
                out.row(&tag, n, || rule.evaluate_root(player, slots, priors));
            }
        }
    }
}

fn discrete(out: &mut Output) {
    for n in [33, 64, 65, 129, 512] {
        let mut search = Search::new(Wide(None), Config::default());
        search
            .begin(Spec {
                root: RootPolicy::Halving { candidates: n },
                exclude: vec![77],
                ..Spec::halving(n)
            })
            .unwrap();
        let mut jobs = Vec::new();
        search.step(1, &mut jobs);
        let mut priors = vec![0.; 4096];
        priors[77] = 1.;
        let moves: Vec<_> = (0..4096).collect();
        search
            .resolve(
                jobs[0].token,
                Evaluation {
                    actions: &moves,
                    priors: &priors,
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
        run(&mut search, 8, &mut Uniform);
        let view = search.outcome();
        for (label, rule) in rules() {
            let tag = format!("discrete/{label}");
            out.row(&tag, n as usize, || view.evaluate_tree(Target::from(rule)));
        }
    }
    let game = Othello::new();
    let moves = legal(&game);
    let mut tree = Search::new(game, Config::default());
    for n in [0, 1, 32, 127] {
        tree.begin(Spec {
            statistics: Statistics::Keep,
            exclude: if n == 32 {
                moves.to_vec()
            } else {
                vec![moves[1]]
            },
            ..Spec::halving(n)
        })
        .unwrap();
        run(&mut tree, 4, &mut Hashed);
        let report = tree.outcome();
        for (label, rule) in rules() {
            let tag = format!("reused/{label}");
            out.row(&tag, n as usize, || {
                report.evaluate_tree(Target::from(rule))
            });
        }
    }
    let mut dice = Search::new(Bounded(Dice::new(3)), Config::default());
    dice.begin(Spec::halving(256)).unwrap();
    run(&mut dice, 2, &mut Uniform);
    dice.advance(RISKY).unwrap();
    for (label, rule) in rules() {
        let tag = format!("chance/{label}");
        out.row(&tag, 0, || dice.outcome().evaluate_tree(Target::from(rule)));
    }
}

#[test]
fn compare_roots() {
    let prefix = std::env::var("ROOT_PROBE").unwrap();
    let mut result = Output {
        bits: BufWriter::new(File::create(format!("{prefix}.bits")).unwrap()),
        alloc: BufWriter::new(File::create(format!("{prefix}.alloc")).unwrap()),
    };
    direct(&mut result);
    discrete(&mut result);
    reciprocal_extremes(&mut result);
    result.bits.flush().unwrap();
    result.alloc.flush().unwrap();
}

// Cross the two reverse-KL readout forms with saturation and underflow.
fn reciprocal_extremes(out: &mut Output) {
    let tiny = f64::from_bits(1);
    let big = f64::MAX;
    for n in [2, 3, 17, 65] {
        for profile in 0..8 {
            let (priors, values): (Vec<_>, Vec<_>) = (0..n)
                .map(|i| {
                    let varied = ((i * 89 + 13) % 103) as f64 / 37. - 1.;
                    let p = match profile {
                        0 => {
                            if i == 0 {
                                big
                            } else {
                                tiny
                            }
                        }
                        1 => {
                            if i == 0 {
                                tiny
                            } else if i % 2 == 1 {
                                big
                            } else {
                                -0.
                            }
                        }
                        2 => {
                            if i % 2 == 0 {
                                f64::MIN_POSITIVE
                            } else {
                                2.
                            }
                        }
                        3 => 1. + (i % 3) as f64,
                        4 => 0.,
                        5 => {
                            if i == 0 {
                                -0.
                            } else {
                                tiny
                            }
                        }
                        6 => f64::from_bits((((i * 397 + 23) % 2046 + 1) as u64) << 52),
                        _ => {
                            if i % 2 == 0 {
                                big
                            } else {
                                tiny
                            }
                        }
                    };
                    let q = match profile {
                        0 => {
                            if i == 0 {
                                0.
                            } else {
                                1.
                            }
                        }
                        1 => {
                            if i == 0 {
                                1.
                            } else {
                                0.
                            }
                        }
                        3 | 7 => {
                            if i % 2 == 0 {
                                -big
                            } else {
                                big
                            }
                        }
                        5 => -0.,
                        _ => varied,
                    };
                    (p, GeneralSum([q, -q]))
                })
                .unzip();
            let branches: Vec<_> = values
                .iter()
                .enumerate()
                .map(|(i, &v)| Branch::new(i, v))
                .collect();
            for (j, beta) in [0., 2., big].into_iter().enumerate() {
                let base = PriorUpdate::reverse_kl(beta);
                for (kind, update) in [
                    ("free", base),
                    ("soft", base.with_value(PriorValue::Soft)),
                    ("transfer", base.with_value(PriorValue::Transfer)),
                    ("fixed", base.with_max_kl(0.)),
                    ("cap", base.with_max_kl(0.125)),
                    (
                        "priced_cap",
                        base.with_value(PriorValue::Soft).with_max_kl(0.125),
                    ),
                ] {
                    let rule = BranchRule::Prior(update);
                    let retained = branches.clone();
                    let weights = priors.clone();
                    out.row(&format!("stress_owned/{profile}/{j}/{kind}"), n, || {
                        rule.evaluate_root(0, retained, Some(weights))
                    });
                    let labels = branches.clone();
                    let mut policy = vec![0.; n];
                    out.row(&format!("stress_borrowed/{profile}/{j}/{kind}"), n, || {
                        let (value, cost) =
                            rule.write_values(0, &values, None, Some(&priors), &mut policy)?;
                        Ok(TreeEvaluation::new(labels, policy, value, cost))
                    });
                }
            }
        }
    }
}
