//! A paired comparison of calibration losses, independent policy selection and actual value.

use super::*;
use std::ops::RangeInclusive;

#[path = "calibration.rs"]
mod calibration;
#[path = "rollouts.rs"]
mod rollouts;

type Policy = Vec<Vec<f64>>;
const FITS: u64 = 32;
const METHODS: [&str; 11] = [
    "one",
    "row",
    "mean",
    "centered",
    "same",
    "cross",
    "half",
    "selected",
    "guarded",
    "budget-one",
    "budget-half",
];

struct Trial {
    seed: u64,
    score: [f64; METHODS.len()],
    choice: rollouts::Choice,
    optimism: f64,
    costs: [usize; 6],
    nominations: calibration::Nominations,
    worst_state: (usize, f64),
}

fn trial<T: ActionEvaluator<View, usize>>(
    task: &Mdp,
    teacher: &mut T,
    hybrid: bool,
    bounds: RangeInclusive<f64>,
    seed: u64,
) -> Trial
where
    T::Error: std::fmt::Debug,
{
    let model = hybrid.then(|| fitted(task, seed));
    let policy = distribution(task, teacher);
    let (reference, branch_steps) = rollouts::references(task, &policy, seed + 1);
    let calibration = [2, 3].map(|k| episodes(task.clone(), model.as_ref(), seed + k));
    let training = episodes(task.clone(), model.as_ref(), seed + 4);
    let cold = ReturnFit::<f64>::new(NonZeroUsize::new(LIMIT).unwrap()).freeze();
    let behavior = |&p: &f64| Some(p);
    let forecasts = std::array::from_fn(|i| {
        let rows = calibration[i].as_slice();
        let labels = cold
            .reanalyze_forecasts(rows, teacher, GAMMA, seed + i as u64 + 2, None, behavior)
            .unwrap();
        (rows, labels)
    });
    let (plans, nominations) = calibration::fit(task, forecasts, &reference);
    let mut policies = std::iter::once(&cold)
        .chain(&plans)
        .map(|plan| {
            let labels = plan
                .reanalyze(&training, teacher, GAMMA, seed + 4, None, behavior)
                .unwrap();
            student(task, &training, &labels)
        })
        .collect::<Vec<_>>();
    let cfg = TraceConfig {
        gamma: GAMMA,
        lambda: 0.5,
        seed: seed + 4,
        batch_limit: None,
    };
    let half = reanalyze_returns(&training, teacher, cfg, behavior).unwrap();
    policies.push(student(task, &training, &half));
    let choice = rollouts::choose(task, &policies, bounds, seed + 5);

    // No exact policy value or action reference enters training or selection.
    let value =
        |i: usize, steps| task.evaluate_mixture(&policies[i], GAMMA, steps).unwrap()[task.start()];
    let mut score = [0.; METHODS.len()];
    for (i, dst) in score.iter_mut().take(policies.len()).enumerate() {
        *dst = value(i, 512);
    }
    score[7] = score[choice.mean];
    score[8] = score[choice.gate];
    let optimism =
        choice.observed_gain - (value(choice.mean, rollouts::PREFIX) - value(0, rollouts::PREFIX));
    let explanation = task
        .compare_mixtures(&policies[0], &policies[5], GAMMA, 512)
        .unwrap();
    assert!((explanation.change() - (score[5] - score[0])).abs() < 1e-10);
    assert!(explanation.residual().abs() < 1e-9);
    let worst_state = explanation
        .states
        .iter()
        .enumerate()
        .map(|(s, row)| (s, row.contribution))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    let count = |rows: &[Row]| if hybrid { EPISODES } else { rows.len() };
    let fitting = if hybrid {
        (0..task.states())
            .map(|s| 4 * task.legal(s).unwrap().len())
            .sum()
    } else {
        0
    };
    let calibration_real = calibration.iter().map(|v| count(v)).sum::<usize>();
    let total = calibration.iter().map(Vec::len).sum::<usize>() + training.len();
    let simulated = total - calibration_real - count(&training);
    let costs = [
        count(&training),
        fitting + calibration_real,
        simulated,
        branch_steps,
        choice.all_steps,
        choice.gate_steps,
    ];
    // Post-hoc cost audit. Spend the full screen's actual real-transition
    // budget on fresh uniform behavior instead. Neither control is eligible.
    let budget = costs[0] + costs[1] + costs[3] + costs[4];
    let extra = collect(task.clone(), None, seed + 7, budget, budget);
    assert_eq!(extra.len(), budget);
    for (id, lambda) in [(9, 0.), (10, 0.5)] {
        let cfg = TraceConfig {
            gamma: GAMMA,
            lambda,
            seed: seed + 7,
            batch_limit: None,
        };
        let labels = reanalyze_returns(&extra, teacher, cfg, behavior).unwrap();
        let policy = student(task, &extra, &labels);
        score[id] = task.evaluate_mixture(&policy, GAMMA, 512).unwrap()[task.start()];
    }
    Trial {
        seed,
        score,
        choice,
        optimism,
        costs,
        nominations,
        worst_state,
    }
}

fn summarize(name: &str, rows: &[Trial]) {
    let n = rows.len() as f64;
    let mean = |f: &dyn Fn(&Trial) -> f64| rows.iter().map(f).sum::<f64>() / n;
    let means: [_; METHODS.len()] = std::array::from_fn(|m| mean(&|r| r.score[m]));
    let costs: [_; 6] = std::array::from_fn(|m| mean(&|r| r.costs[m] as f64));
    let proposed = rows.iter().map(|r| r.nominations.proposed).sum::<usize>();
    let shared = rows.iter().map(|r| r.nominations.shared).sum::<usize>();
    let reversed = rows.iter().map(|r| r.nominations.reversed).sum::<usize>();
    let lead = rows.iter().map(|r| r.nominations.lead).sum::<f64>() / shared.max(1) as f64;
    let held = rows.iter().map(|r| r.nominations.held).sum::<f64>() / shared.max(1) as f64;
    let optimism = mean(&|r| r.optimism);
    println!("{name} J={means:.8?} costs={costs:.2?} optimism={optimism:.8}");
    let switched = rows.iter().filter(|r| r.choice.mean != 0).count();
    let passed = rows.iter().filter(|r| r.choice.gate != 0).count();
    let tested = rows.iter().filter(|r| r.choice.all_steps > 0).count();
    let possible = rows
        .iter()
        .filter(|r| r.score[3].max(r.score[5]) > r.score[0] + 1e-12)
        .count();
    println!("tested={tested} possible={possible} switched={switched} passed={passed}");
    println!(
        "proposed={proposed} shared={shared} reversed={reversed} lead={lead:.7} held={held:.7}"
    );
    for (a, b) in [
        (2, 1),
        (3, 2),
        (5, 4),
        (3, 0),
        (5, 0),
        (7, 0),
        (8, 0),
        (8, 7),
        (7, 9),
        (7, 10),
    ] {
        let diff = |r: &Trial| r.score[a] - r.score[b];
        let gap = mean(&diff);
        let se = (mean(&|r| (diff(r) - gap).powi(2)) / (n - 1.)).sqrt();
        let wins = rows.iter().filter(|r| diff(r) > 1e-12).count();
        let losses = rows.iter().filter(|r| diff(r) < -1e-12).count();
        let worst = rows
            .iter()
            .min_by(|x, y| diff(x).total_cmp(&diff(y)))
            .unwrap();
        println!(
            "{} vs {} {gap:+.8} SE={se:.8} wins={wins} losses={losses} worst={:.8} seed={}",
            METHODS[a],
            METHODS[b],
            diff(worst),
            worst.seed
        );
        if (a, b) == (5, 0) {
            println!("worst cross contribution={:?}", worst.worst_state);
        }
    }
}

fn panel<T: ActionEvaluator<View, usize>>(
    name: &str,
    build: impl Fn(u64) -> Mdp,
    teacher: &mut T,
    hybrid: bool,
    bounds: RangeInclusive<f64>,
    base: u64,
) where
    T::Error: std::fmt::Debug,
{
    let rows = (0..FITS)
        .map(|i| {
            let seed = base + i * 10;
            trial(&build(seed + 6), teacher, hybrid, bounds.clone(), seed)
        })
        .collect::<Vec<_>>();
    summarize(name, &rows);
}

// A separate family with an irreversible choice followed by noisy payments.
fn contracts(seed: u64) -> Mdp {
    let mut rng = Rng::new(seed);
    let mut states = vec![(1..=8).map(|s| vec![Branch::new(1., s, 0.)]).collect()];
    for s in 1..=8 {
        let p = rng.open01();
        let mut actions = vec![vec![Branch::new(p, s, 1.), Branch::new(1. - p, s, 0.)]];
        actions.resize_with(8, Vec::new);
        states.push(actions);
    }
    Mdp::new(0, states).unwrap()
}

#[test]
#[ignore = "paired policy evaluation over fresh calibration and training episodes"]
fn paired_horizon_control() {
    let table = QTable::default();
    let mut teacher = table.policy(EpsilonGreedy::UNIFORM);
    panel(
        "lake",
        |_| FrozenLake::default().model().unwrap(),
        &mut teacher,
        false,
        0. ..=1.,
        8_310_000,
    );
    panel(
        "cliff",
        |_| CliffWalking::slippery().model().unwrap(),
        &mut teacher,
        false,
        -1001. ..=0.,
        8_320_000,
    );
    panel(
        "inventory",
        |_| inventory(),
        &mut teacher,
        false,
        -50. ..=76.,
        8_330_000,
    );
    panel(
        "hybrid",
        |_| inventory(),
        &mut teacher,
        true,
        -50. ..=76.,
        8_340_000,
    );
    panel(
        "contracts",
        contracts,
        &mut teacher,
        false,
        0. ..=11.,
        8_350_000,
    );
    #[cfg(feature = "search")]
    {
        use arbolearn::{
            rl::{
                control::FrozenActions,
                planning::{FiniteModel, Planner},
            },
            search::Noise,
        };
        let task = inventory();
        let mut planner = Planner::new(FiniteModel::new(&task, GAMMA, None).unwrap(), 16);
        planner.spec.noise = Noise::Zero;
        let views = (0..task.states())
            .map(|s| View::new(s, task.legal(s).unwrap()))
            .collect::<Vec<_>>();
        let actions = planner
            .recurrent()
            .inspect(
                views.iter().map(|v| (8_360_500 + v.state as u64, v)),
                |_, root| root.action_estimates(),
            )
            .unwrap()
            .into_iter()
            .collect::<Option<Vec<_>>>()
            .unwrap();
        let mut teacher = FrozenActions::from_estimates(task.actions(), actions).unwrap();
        panel(
            "search",
            |_| inventory(),
            &mut teacher,
            false,
            -50. ..=76.,
            8_360_000,
        );
    }
}

fn delayed(value: f64) -> Mdp {
    Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 2, 0.2)], vec![Branch::new(1., 1, 0.)]],
            vec![vec![Branch::new(1., 2, value)], vec![]],
            vec![vec![], vec![]],
        ],
    )
    .unwrap()
}

#[test]
fn independent_policy_check_accepts_a_delayed_reward_and_rejects_a_stale_proposal() {
    let table = QTable::default();
    let mut teacher = table.policy(EpsilonGreedy::UNIFORM);
    let result = trial(&delayed(1.), &mut teacher, false, 0. ..=1., 8_300_000);
    assert_eq!(result.score[0], 0.2);
    assert_eq!(result.score[5], GAMMA);
    assert_eq!(result.score[8], GAMMA);
    assert!(result.nominations.shared > 0);
    assert!(result.costs[5] < result.costs[4]);
    let cash = vec![vec![1., 0.], vec![1., 0.], vec![0., 0.]];
    let mut proposals = vec![cash; 6];
    let identical = rollouts::choose(&delayed(1.), &proposals, 0. ..=1., 8_300_009);
    assert_eq!((identical.all_steps, identical.gate_steps), (0, 0));
    proposals[3][0] = vec![0., 1.];
    let stale = rollouts::choose(&delayed(0.), &proposals, 0. ..=1., 8_300_010);
    assert_eq!(stale.gate, 0);
    assert_eq!(stale.mean, 0);
    assert!(stale.gate_steps < stale.all_steps);
}
