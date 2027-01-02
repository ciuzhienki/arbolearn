//! Test frozen, depth-dependent returns on separate simulator, calibration, and scoring streams.

use super::{
    CAP, FiniteModel, Fit, Frozen, GAMMA, Mdp, Measured, PolicyScores, Result, SMALL, STEPS, TASKS,
    Task, audit, moves, sample,
};
use arbolearn::rl::returns::ReturnPlan;
use control::{
    BackupRule::{Fixed, Learned, Ordinary},
    Control,
};
use paths::Behavior;

mod cap;
mod control;
mod cross;
mod dynamics;
mod effects;
mod paths;
mod readout;

// Give diagnostic readers the same offline data, pilot and frozen mixture.
struct Trial {
    truth: Mdp,
    fit: Fit,
    search: Control,
    pilot: Frozen,
    trained: paths::Calibration,
    draws: usize,
}

impl Trial {
    fn new(task: Task, seed: u64, trust: f64) -> Result<Self> {
        let (mut scenario, a, b) = sample(task, seed)?;
        let c = scenario.observe()?;
        assert_eq!(a.draws, b.draws);
        assert_eq!(a.draws, c.draws);
        let fit = Fit::new(&scenario, &a, &b, trust)?;
        let labels = scenario.model(&c)?;
        let search = Control::new(&fit.fitted, &fit)?;
        let pilot = search.inspect(None, |_, _, _| Ok(()))?;
        let behavior = Behavior::new(&fit, Some(&pilot.policy))?;
        let (trained, _) = behavior.fit(seed, &labels, None)?;
        Ok(Self {
            truth: scenario.task,
            fit,
            search,
            pilot,
            trained,
            draws: a.draws,
        })
    }
}

fn fields(values: impl Iterator<Item = f64>) -> String {
    values.map(|x| x.to_string()).collect::<Vec<_>>().join(",")
}

fn weights(plan: &ReturnPlan) -> String {
    let mass = plan.weights().map(|(_, w)| w).collect::<Vec<_>>();
    assert_eq!(mass.len(), 8);
    assert!((mass.iter().sum::<f64>() - 1.).abs() < 1e-12);
    fields(mass.into_iter())
}

fn record(task: Task, seed: u64, trust: f64, smoke: bool) -> Result<()> {
    let (mut scenario, a, b) = sample(task, seed)?;
    let c = scenario.observe()?;
    assert_eq!(a.draws, b.draws);
    assert_eq!(a.draws, c.draws);
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let labels = scenario.model(&c)?;
    let ac = scenario.model(&a.pooled(&c))?;
    let truth = &scenario.task;
    let planner = Control::new(&fit.fitted, &fit)?;
    let (ordinary, interior) = planner.search(Ordinary, true)?;
    let (inner, tv_u, tv_s) = interior.distance(&ordinary[1]);
    let uniform = Behavior::new(&fit, None)?;
    let search = Behavior::new(&fit, Some(&ordinary[1].policy))?;
    let (u, _) = uniform.fit(seed, &labels, None)?;
    let (s, oracle) = search.fit(seed, &labels, Some(truth))?;
    let oracle = oracle.ok_or("missing exact-label control")?;
    if smoke {
        let reference = fit.freeze(&fit.fitted)?;
        for (actual, expected) in ordinary.iter().zip(reference) {
            assert_eq!(actual.policy, expected.policy);
            assert_eq!(actual.work.initial_rows, expected.work.initial_rows);
            assert_eq!(actual.work.recurrent_rows, expected.work.recurrent_rows);
        }
        assert_eq!(planner.search(Fixed(1.), true)?.0, ordinary);
        assert_eq!(search.fit(seed, &labels, None)?.0, s);
        assert_eq!(interior.chance == 0, task == Task::Contracts);
    }

    // All policies, including the privileged control, freeze before either evaluation.
    let arms = [
        ("A", ordinary),
        (
            "AB",
            Control::new(&fit.pooled, &fit)?.search(Ordinary, smoke)?.0,
        ),
        ("AC", Control::new(&ac, &fit)?.search(Ordinary, smoke)?.0),
        ("MU", planner.search(Learned(&u.plan), smoke)?.0),
        ("MS", planner.search(Learned(&s.plan), smoke)?.0),
        ("LU", planner.search(Fixed(u.constant), smoke)?.0),
        ("LS", planner.search(Fixed(s.constant), smoke)?.0),
        ("ES", planner.search(Learned(&oracle), smoke)?.0),
    ];
    let (risk_u, check_u) = uniform.score(seed, truth, &u, &s)?;
    let (risk_s, check_s) = search.score(seed, truth, &u, &s)?;
    for costs in [s.work, check_u, check_s] {
        assert_eq!(u.work.paths, costs.paths);
    }
    if task == Task::Contracts {
        assert_eq!(inner, 0);
        assert_eq!(u, s);
        assert_eq!(risk_u, risk_s);
        assert_eq!(check_u, check_s);
        assert_eq!(arms[3].1, arms[4].1);
        assert_eq!(arms[5].1, arms[6].1);
    }
    if smoke {
        return Ok(());
    }
    let roots = arms[0].1[0].work.initial_rows;
    println!(
        "fit,{task:?},{seed},{trust},{},{roots},{},{},{},{},{},{},{},{inner},{tv_u},{tv_s},{},{},{},{},{},{},{}",
        a.draws,
        u.work.paths,
        u.work.transitions,
        s.work.transitions,
        check_u.transitions,
        check_s.transitions,
        interior.chance,
        interior.depth,
        u.constant,
        s.constant,
        fields(risk_u.into_iter()),
        fields(risk_s.into_iter()),
        weights(&u.plan),
        weights(&s.plan),
        weights(&oracle),
    );
    let mut scores = PolicyScores::new(truth);
    for (name, [short, long]) in &arms {
        assert_eq!(roots, short.work.initial_rows);
        assert_eq!(roots, long.work.initial_rows);
        println!(
            "arm,{task:?},{seed},{name},{},{},{},{},{},{},{},{},{}",
            scores.get(short)?,
            scores.get(long)?,
            short.work.recurrent_rows,
            long.work.recurrent_rows,
            short.changes(&arms[0].1[0]),
            long.changes(&arms[0].1[1]),
            short.changes(long),
            moves(&short.policy)?,
            moves(&long.policy)?,
        );
    }
    // Post hoc only. All choices above are already frozen.
    dynamics::record(task, seed, [truth, &fit.fitted, &labels], &arms)?;
    effects::record(task, seed, [truth, &fit.fitted, &ac], &arms)
}

fn panel(first: u64) -> Result<()> {
    println!(concat!(
        "\nfit,task,seed,trust,draws,roots,paths,train_u,train_s,test_u,test_s,chance,depth,inner,tv_u,tv_s,lambda_u,lambda_s,",
        "U_MU,U_MS,U_LU,U_LS,U_A,S_MU,S_MS,S_LU,S_LS,S_A,",
        "u1,u2,u4,u8,u16,u32,u64,u128,s1,s2,s4,s8,s16,s32,s64,s128,e1,e2,e4,e8,e16,e32,e64,e128\n",
        "arm,task,seed,rule,j8,j128,rows8,rows128,change8,change128,changes,policy8,policy128"
    ));
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        for seed in first..first + 256 {
            record(task, seed, trust, false).map_err(|e| format!("{task:?} seed {seed}: {e}"))?;
        }
    }
    Ok(())
}

#[test]
fn chance_depth_and_policy_controls() -> Result<()> {
    for task in TASKS {
        for seed in [6072, 6073] {
            record(task, seed, 1., true)?;
        }
    }
    Ok(())
}

#[test]
fn independent_targets_can_reverse_the_root_decision() -> Result<()> {
    use arbolearn::rl::mdp::Branch;
    let end = |reward| vec![Branch::new(1., 2, reward)];
    let model = Mdp::new(
        0,
        vec![
            vec![end(0.5), vec![Branch::new(1., 1, 0.)]],
            vec![end(1.), end(-1.)],
            vec![vec![], vec![]],
        ],
    )?;
    let fit = Fit {
        fitted: model.clone(),
        pooled: model.clone(),
        critic: vec![0.; 3],
        priors: vec![vec![0.5; 2], vec![0.5; 2], vec![0.; 2]],
        added: 0,
    };
    let uniform = Behavior::new(&fit, None)?;
    let control = Behavior::new(&fit, Some(&[Some(1), Some(0), None]))?;
    let u = uniform.fit(6072, &model, None)?.0;
    let s = control.fit(6072, &model, None)?.0;
    let risk_u = uniform.score(6072, &model, &u, &s)?.0;
    let risk_s = control.score(6072, &model, &u, &s)?.0;
    // The forced second action at the root is the only one of four state-action pairs with a nonzero crossed error. The other three terminate immediately.
    assert!(risk_u[0] < 1e-12 && risk_s[1] < 1e-12);
    for crossed in [risk_u[1], risk_s[0]] {
        assert!((4. * crossed - GAMMA.powi(2)).abs() < 1e-12);
    }
    let planner = Control::new(&model, &fit)?;
    for (plan, expected) in [(&u.plan, 0), (&s.plan, 1)] {
        let ([_, long], _) = planner.search(Learned(plan), true)?;
        assert_eq!(long.policy[0], Some(expected));
    }
    Ok(())
}

#[test]
#[ignore]
fn description() -> Result<()> {
    panel(31_834_000)
}

#[test]
#[ignore]
fn confirmation() -> Result<()> {
    panel(31_835_000)
}
