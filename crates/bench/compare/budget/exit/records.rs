//! Separate offline diagnostics from the measured deployment path.

use super::*;
use std::fmt::Write;
use std::hint::black_box;
use std::time::Instant;

struct Policies {
    budget: u32,
    long: Frozen,
    critic: Policy,
    jacobi: Policy,
    exit: Policy,
    full: Policy,
    work: Work,
}

fn policies(fit: &Fit, setup: &Setup, budget: u32) -> Result<Policies> {
    let long = plan(fit, budget)?;
    let model = &fit.pooled;
    let l = &long.policy;
    let (exit, check) = revise(model, setup, l, &fit.critic)?;
    let critic = check.select(model, l, &fit.critic)?;
    let jacobi = check.jacobi(model, l, &fit.critic)?;
    let full = check.full(model, l)?;
    let work = check.work;
    assert_eq!(long.work.initial_rows, setup.roots);
    assert!(long.work.recurrent_rows <= setup.roots * budget as usize);
    if budget < CAP {
        assert!(long.work.recurrent_rows + work.slots() <= setup.roots * CAP as usize);
    }
    if work.loops == 0 {
        assert_eq!(exit, jacobi);
    }
    Ok(Policies {
        budget,
        long,
        critic,
        jacobi,
        exit,
        full,
        work,
    })
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let setup = prepare(&fit.pooled, &fit.priors)?;
    let short = plan(&fit, SMALL)?;
    assert_eq!(short.work.initial_rows, setup.roots);
    let arms = [
        policies(&fit, &setup, CAP)?,
        policies(&fit, &setup, CAP - setup.reserved)?,
    ];
    // All candidate policies are now frozen. The true model is used only below.
    let mut previous = Vec::new();
    for arm in &arms {
        if task == Task::Contracts {
            assert_eq!(arm.exit, arm.full);
        }
        let w = &arm.work;
        let mut line = format!(
            "{panel},{task:?},{seed},{},{trust},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{}",
            arm.budget,
            a.draws,
            b.draws,
            setup.roots,
            setup.live,
            setup.legal_rows,
            setup.bound,
            setup.reserved,
            short.work.recurrent_rows,
            arm.long.work.recurrent_rows,
            w.differ,
            w.paired_slots,
            w.targets,
            w.target_slots,
            w.loops,
            w.max_self,
            w.exit_error,
            w.rows(),
            w.slots(),
        );
        for policy in [
            &short.policy,
            &setup.prior,
            &arm.long.policy,
            &arm.critic,
            &arm.jacobi,
            &arm.exit,
            &arm.full,
        ] {
            let value = score(&scenario.task, policy)?;
            if !value.is_finite() {
                return Err("invalid policy return".into());
            }
            for &(saved, earlier) in &previous {
                if policy == saved {
                    assert_eq!(value, earlier);
                }
            }
            previous.push((policy, value));
            write!(line, ",{value},{}", moves(policy)?)?;
        }
        println!("{line}");
    }
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    println!(concat!(
        "panel,task,seed,budget,trust,draws_a,draws_b,roots,live,legal_rows,bound,reserved,",
        "s_rows,l_rows,differ,paired_slots,targets,target_slots,loops,max_self,exit_error,x_rows,x_slots,",
        "s_j,s_moves,p_j,p_moves,l_j,l_moves,c_j,c_moves,j_j,j_moves,x_j,x_moves,h_j,h_moves"
    ));
    panels(FIRST, record)
}

#[derive(Clone, Copy)]
struct Arm {
    reserve: bool,
    revise: bool,
}

const ARMS: [Arm; 4] = [
    Arm {
        reserve: false,
        revise: false,
    },
    Arm {
        reserve: false,
        revise: true,
    },
    Arm {
        reserve: true,
        revise: false,
    },
    Arm {
        reserve: true,
        revise: true,
    },
];

struct Deployed {
    policy: Frozen,
    budget: u32,
    scan: usize,
    work: Work,
}

fn deploy(fit: &Fit, arm: Arm) -> Result<Deployed> {
    let setup = (arm.reserve || arm.revise)
        .then(|| prepare(&fit.pooled, &fit.priors))
        .transpose()?;
    let budget = if arm.reserve {
        CAP - setup.as_ref().ok_or("missing reservation")?.reserved
    } else {
        CAP
    };
    let mut policy = plan(fit, budget)?;
    let work = if arm.revise {
        let (revised, check) = revise(
            &fit.pooled,
            setup.as_ref().ok_or("missing setup")?,
            &policy.policy,
            &fit.critic,
        )?;
        policy.policy = revised;
        check.work
    } else {
        Work::default()
    };
    Ok(Deployed {
        policy,
        budget,
        scan: setup.map_or(0, |s| s.legal_rows),
        work,
    })
}

fn timed(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    if seed == FIRST * 1000 {
        let (scenario, a, b) = sample(task, 510_000)?;
        let warm = Fit::new(&scenario, &a, &b, trust)?;
        for arm in ARMS {
            black_box(deploy(&warm, arm)?);
        }
    }
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let mut order = ARMS;
    order.rotate_left(usize::try_from(seed % 4)?);
    let mut times = Vec::with_capacity(order.len());
    for arm in order {
        let start = Instant::now();
        let run = black_box(deploy(black_box(&fit), arm)?);
        let ns = start.elapsed().as_nanos();
        times.push((arm, run, ns));
    }
    for (index, (arm, run, ns)) in times.into_iter().enumerate() {
        println!(
            "{panel},{task:?},{seed},{index},{},{},{},{},{},{},{},{},{ns}",
            if arm.revise { "X" } else { "L" },
            run.budget,
            run.policy.work.initial_rows,
            run.policy.work.recurrent_rows,
            run.scan,
            run.work.rows(),
            run.work.slots(),
            moves(&run.policy.policy)?,
        );
    }
    Ok(())
}

pub(crate) fn cost() -> Result<()> {
    println!(
        "panel,task,seed,order,arm,budget,roots,l_rows,scan_rows,post_rows,post_slots,moves,ns"
    );
    panels(FIRST, timed)
}

#[test]
fn timed_arms_match_the_frozen_offline_decisions_on_pilot_fits() -> Result<()> {
    for (task, trust) in [
        (Task::Lake, 1.184_797_606_342_615),
        (Task::Cliff, 1.423_262_749_100_071_8),
        (Task::Contracts, 2.487_458_910_958_645_6),
    ] {
        let (scenario, a, b) = sample(task, 510_000)?;
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let setup = prepare(&fit.pooled, &fit.priors)?;
        let [_, original] = fit.freeze(&fit.pooled)?;
        for arm in ARMS {
            let run = deploy(&fit, arm)?;
            let budget = if arm.reserve {
                CAP - setup.reserved
            } else {
                CAP
            };
            let data = policies(&fit, &setup, budget)?;
            if !arm.reserve {
                assert_eq!(original, data.long);
            }
            if task == Task::Contracts {
                assert_eq!(data.exit, data.full);
            }
            assert_eq!(run.budget, budget);
            assert_eq!(run.policy.work, data.long.work);
            if arm.revise {
                assert_eq!(run.policy.policy, data.exit);
                assert_eq!(run.work.slots(), data.work.slots());
            } else {
                assert_eq!(run.policy, data.long);
                assert_eq!(run.work.rows(), 0);
            }
        }
    }
    Ok(())
}
