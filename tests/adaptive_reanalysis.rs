//! Calibrate on independent episodes. Check the resulting greedy policies in the true task.
#![cfg(feature = "rl")]

use arbolearn::{
    rl::{
        ActionEvaluator, ActionQuery, Discrete, End, Env, Sequence, Transition,
        control::{EpsilonGreedy, QTable},
        mdp::{Branch, Empirical, Mdp},
        returns::{ReturnFit, ReturnPlan, TraceConfig, reanalyze_returns},
        training::{ReplayConfig, ReplayTrainer},
    },
    rng::Rng,
};
use arbolearn_envs::{CliffWalking, FrozenLake};
use std::num::NonZeroUsize;

#[cfg(feature = "search")]
#[path = "adaptive_reanalysis/budget.rs"]
mod budget;
#[path = "adaptive_reanalysis/control.rs"]
mod control;

type View = Discrete<usize, usize>;
type Row = Transition<View, usize, f64, f64>;
const GAMMA: f64 = 0.9;
const LIMIT: usize = 13;
const RUNS: u64 = 8;
const EPISODES: usize = 128;

fn inventory() -> Mdp {
    let states = (0..=4usize)
        .map(|stock| {
            (0..=2)
                .map(|order| {
                    let available = (stock + order).min(4);
                    [0.10, 0.35, 0.40, 0.15]
                        .into_iter()
                        .enumerate()
                        .map(|(demand, probability)| {
                            let sold = available.min(demand);
                            let next = available - sold;
                            let reward = 2.5 * sold as f64
                                - order as f64
                                - 0.25 * next as f64
                                - 0.5 * (demand - sold) as f64;
                            // A restock takes two periods. The learner supplies the first discount.
                            Branch {
                                probability,
                                next,
                                reward,
                                discount: if order == 0 { 1. } else { GAMMA },
                            }
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Mdp::new(0, states).unwrap()
}

fn fitted(task: &Mdp, seed: u64) -> Mdp {
    let mut rng = Rng::new(seed);
    let mut model = Empirical::new(task.states(), task.actions()).unwrap();
    for s in 0..task.states() {
        let actions = task.legal(s).unwrap();
        for &action in actions {
            for _ in 0..4 {
                model
                    .observe(&Transition {
                        observation: View::new(s, actions),
                        action,
                        info: (),
                        next: task.sample(s, action, &mut rng).unwrap(),
                    })
                    .unwrap();
            }
        }
    }
    model.snapshot(task.start()).unwrap()
}

fn episodes<E>(env: E, model: Option<&Mdp>, seed: u64) -> Vec<Row>
where
    E: Env<Observation = View, Action = usize, Reward = f64>,
    E::Error: std::fmt::Debug,
{
    collect(env, model, seed, EPISODES, EPISODES * LIMIT)
}

fn collect<E>(
    mut env: E,
    model: Option<&Mdp>,
    seed: u64,
    episode_limit: usize,
    step_limit: usize,
) -> Vec<Row>
where
    E: Env<Observation = View, Action = usize, Reward = f64>,
    E::Error: std::fmt::Debug,
{
    let mut rng = Rng::new(seed);
    let mut actions = rng.fork();
    let mut rows = Vec::new();
    for _ in 0..episode_limit {
        if rows.len() == step_limit {
            break;
        }
        let mut obs = env.reset(&mut rng).unwrap();
        for t in 0..LIMIT {
            let n = obs.actions.len();
            let action = obs.actions[actions.index(n).unwrap()];
            let mut next = match model {
                Some(model) if t > 0 => model.sample(obs.state, action, &mut rng).unwrap(),
                _ => env.step(&action, &mut rng).unwrap(),
            };
            if (t + 1 == LIMIT || rows.len() + 1 == step_limit) && !next.end.done() {
                next.end = End::Truncated;
            }
            let observation = std::mem::replace(&mut obs, next.observation.clone());
            let done = next.end.done();
            rows.push(Row {
                observation,
                action,
                info: 1. / n as f64,
                next,
            });
            if done {
                break;
            }
        }
    }
    rows
}

// Integrate the teacher's actual policy, including any search improvement or greedy ties.
fn distribution<T: ActionEvaluator<View, usize>>(task: &Mdp, teacher: &mut T) -> Vec<Vec<f64>>
where
    T::Error: std::fmt::Debug,
{
    let mut policy = vec![vec![0.; task.actions()]; task.states()];
    for (s, pi) in policy.iter_mut().enumerate() {
        let obs = View::new(s, task.legal(s).unwrap());
        if obs.actions.is_empty() {
            continue;
        }
        let queries = obs
            .actions
            .iter()
            .map(|a| ActionQuery {
                observation: &obs,
                action: Some(a),
                seed: 0,
            })
            .collect::<Vec<_>>();
        for (&a, estimate) in obs
            .actions
            .iter()
            .zip(teacher.evaluate_actions(&queries).unwrap())
        {
            pi[a] = estimate.probability;
        }
    }
    policy
}

fn values<T: ActionEvaluator<View, usize>>(task: &Mdp, teacher: &mut T) -> Vec<f64>
where
    T::Error: std::fmt::Debug,
{
    task.evaluate_mixture(&distribution(task, teacher), GAMMA, 512)
        .unwrap()
}

fn student(task: &Mdp, rows: &[Row], labels: &[f64]) -> Vec<Vec<f64>> {
    let mut student = QTable::default();
    let mut counts = vec![vec![0.; task.actions()]; task.states()];
    let weighted = rows.iter().zip(labels).map(|(row, &label)| {
        let count = &mut counts[row.observation.state][row.action];
        *count += 1.;
        (row, label, 1. / *count)
    });
    student.update_weighted_returns(weighted, 1.).unwrap();
    distribution(task, &mut student.policy(EpsilonGreedy::GREEDY))
}

fn policy_return(task: &Mdp, rows: &[Row], labels: &[f64]) -> f64 {
    task.evaluate_mixture(&student(task, rows, labels), GAMMA, 512)
        .unwrap()[task.start()]
}

// Use independent fits as sampling units. Rows from one rollout overlap.
fn summary(trials: &[[f64; 6]]) -> ([f64; 6], [f64; 5]) {
    let n = trials.len() as f64;
    let means = std::array::from_fn(|m| trials.iter().map(|row| row[m]).sum::<f64>() / n);
    let paired_se = std::array::from_fn(|m| {
        let delta = means[5] - means[m];
        let ss = trials
            .iter()
            .map(|row| (row[5] - row[m] - delta).powi(2))
            .sum::<f64>();
        (ss / (n * (n - 1.))).sqrt()
    });
    (means, paired_se)
}

// Keep the logical replay indices and teacher seeds from the full pass.
// Sampling can change the request order, overlap and inference groups.
fn check_replay<T: ActionEvaluator<View, usize>>(
    rows: Vec<Row>,
    plan: &ReturnPlan,
    teacher: &mut T,
    seed: u64,
    expected: &[f64],
) where
    T::Error: std::fmt::Debug,
{
    let n = rows.len();
    let config = ReplayConfig::from_budget(n, n, n, n).unwrap();
    let mut replay = ReplayTrainer::new(config, seed).unwrap();
    replay.extend(rows);
    let mut check = |windows: &[&Sequence<'_, Row>]| {
        let labels = plan
            .reanalyze_starts(windows, teacher, GAMMA, seed, None, |&p| Some(p))
            .unwrap();
        assert_eq!(labels.len(), windows.len());
        for (window, label) in windows.iter().zip(labels) {
            assert!((label - expected[window.start()]).abs() < 1e-11);
        }
        Ok::<_, ()>(())
    };
    while replay.pending() > 0 {
        replay
            .update_sequences(&mut check, 0, NonZeroUsize::MAX)
            .unwrap()
            .unwrap();
    }
    assert!(replay.completed() > 0);
}

fn compare<E, T>(name: &str, env: E, task: &Mdp, hybrid: bool, teacher: &mut T, base: u64)
where
    E: Clone + Env<Observation = View, Action = usize, Reward = f64>,
    E::Error: std::fmt::Debug,
    T: ActionEvaluator<View, usize>,
    T::Error: std::fmt::Debug,
{
    let v = values(task, teacher);
    let truth = |row: &Row| {
        task.action_value(row.observation.state, row.action, GAMMA, &v)
            .unwrap()
    };
    let mut errors = Vec::new();
    let mut policies = Vec::new();
    let mut depths = Vec::new();
    let mut policy_losses = [0; 5];
    let mut mixtures = 0;
    for i in 0..RUNS {
        let seed = base + i * 3;
        let model = hybrid.then(|| fitted(task, seed));
        let train = episodes(env.clone(), model.as_ref(), seed + 1);
        let test = episodes(env.clone(), model.as_ref(), seed + 2);
        let batch = NonZeroUsize::new(23);
        let behavior = |&p: &f64| Some(p);
        let mut fit = ReturnFit::new(NonZeroUsize::new(LIMIT).unwrap());
        let calibration = fit
            .freeze()
            .reanalyze_forecasts(&train, teacher, GAMMA, seed + 1, batch, behavior)
            .unwrap();
        assert_eq!(calibration.len(), train.len());
        for (forecast, row) in calibration.into_iter().zip(&train) {
            fit.observe(forecast, truth(row)).unwrap();
        }
        let plan = fit.freeze();
        let depth = plan.n_step().get();
        depths.push(depth);
        mixtures += usize::from(plan.weights().filter(|&(_, w)| w > 0.).count() > 1);
        let fixed = [0., 0.5, 0.9, 1.].map(|lambda| {
            let config = TraceConfig {
                gamma: GAMMA,
                seed: seed + 2,
                batch_limit: batch,
                lambda,
            };
            reanalyze_returns(&test, teacher, config, behavior).unwrap()
        });
        let samples = plan
            .reanalyze_forecasts(&test, teacher, GAMMA, seed + 2, None, behavior)
            .unwrap();
        let mixed = plan
            .reanalyze(&test, teacher, GAMMA, seed + 2, batch, behavior)
            .unwrap();
        assert_eq!(samples.len(), test.len());
        let mut single = Vec::new();
        for (j, sample) in samples.iter().enumerate() {
            // The comparison uses the same correction at the selected depth.
            let at = |width| sample.estimates().find(|&(n, _)| n == width).unwrap().1;
            single.push(at(depth));
            assert!((mixed[j] - sample.target()).abs() < 1e-11);
            assert!((fixed[0][j] - at(1)).abs() < 1e-11);
            assert!((fixed[3][j] - at(LIMIT)).abs() < 1e-11);
        }
        let [one, half, long, full] = fixed;
        let methods = [one, half, long, full, single, mixed];
        let reference = test.iter().map(truth).collect::<Vec<_>>();
        let mut mse = [0.; 6];
        let mut returns = [0.; 6];
        for (m, labels) in methods.iter().enumerate() {
            assert_eq!(labels.len(), test.len());
            mse[m] = labels
                .iter()
                .zip(&reference)
                .map(|(&x, &y)| (x - y).powi(2))
                .sum::<f64>()
                / test.len() as f64;
            returns[m] = policy_return(task, &test, labels);
            assert!(mse[m].is_finite() && returns[m].is_finite());
        }
        check_replay(test, &plan, teacher, seed + 2, &methods[5]);
        errors.push(mse);
        policies.push(returns);
        for (m, losses) in policy_losses.iter_mut().enumerate() {
            *losses += usize::from(returns[5] + 1e-12 < returns[m]);
        }
    }
    let (errors, error_se) = summary(&errors);
    let (policies, policy_se) = summary(&policies);
    println!(
        "{name} teacher={:.8} depths={depths:?} mixtures={mixtures}\nMSE={errors:.8?} paired SE={error_se:.8?}\npolicy={policies:.8?} paired SE={policy_se:.8?} losses={policy_losses:?}",
        v[task.start()]
    );
}

#[test]
fn new_episodes_compare_frozen_targets_and_the_policies_fitted_to_them() {
    let table = QTable::default();
    let mut teacher = table.policy(EpsilonGreedy::UNIFORM);
    let lake = FrozenLake::default();
    let cliff = CliffWalking::slippery();
    let stock = inventory();
    compare(
        "lake",
        lake.clone(),
        &lake.model().unwrap(),
        false,
        &mut teacher,
        71_000,
    );
    compare(
        "cliff",
        cliff.clone(),
        &cliff.model().unwrap(),
        false,
        &mut teacher,
        72_000,
    );
    compare("stock", stock.clone(), &stock, false, &mut teacher, 73_000);
    compare(
        "hybrid stock",
        stock.clone(),
        &stock,
        true,
        &mut teacher,
        74_000,
    );
}

#[cfg(feature = "search")]
#[test]
fn live_search_is_batch_independent_and_a_frozen_search_supplies_off_policy_targets() {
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
    let mut search = planner.recurrent();
    let rows = episodes(task.clone(), None, 75_000);
    let rows = &rows[..LIMIT + 3];
    let cold = ReturnFit::<f64>::new(NonZeroUsize::new(LIMIT).unwrap()).freeze();
    let mut analyze = |batch| {
        cold.reanalyze_forecasts(rows, &mut search, GAMMA, 75_001, batch, |&p| Some(p))
            .unwrap()
    };
    let all = analyze(None);
    let separate = analyze(NonZeroUsize::new(1));
    assert_eq!(all.len(), rows.len());
    assert_eq!(separate.len(), rows.len());
    for (x, y) in all.iter().zip(separate) {
        assert!(x.estimates().eq(y.estimates()));
        assert_eq!(x.bootstrap(), y.bootstrap());
    }
    // A controlled calibration assigns half the mass to each of the
    // first two horizons. Test the label-only API on the live planner.
    let mut fit = ReturnFit::new(NonZeroUsize::new(2).unwrap());
    let pair = [0., 2.].map(|value| (arbolearn::utility::Backup::identity(), value));
    fit.observe(fit.freeze().edges(pair).unwrap(), 1.).unwrap();
    let labels = fit
        .freeze()
        .reanalyze(
            rows,
            &mut search,
            GAMMA,
            75_001,
            NonZeroUsize::new(3),
            |&p| Some(p),
        )
        .unwrap();
    assert_eq!(labels.len(), rows.len());
    check_replay(rows.to_vec(), &fit.freeze(), &mut search, 75_001, &labels);
    for (sample, label) in all.iter().zip(labels) {
        let mean = sample
            .estimates()
            .take(2)
            .map(|(_, value)| value * 0.5)
            .sum::<f64>();
        assert!((mean - label).abs() < 1e-12);
    }
    let observations = (0..task.states())
        .map(|s| View::new(s, task.legal(s).unwrap()))
        .collect::<Vec<_>>();
    let snapshots = search
        .inspect(
            observations
                .iter()
                .map(|obs| (75_002 + obs.state as u64, obs)),
            |_, root| root.action_estimates(),
        )
        .unwrap()
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .unwrap();
    let mut teacher = FrozenActions::from_estimates(task.actions(), snapshots).unwrap();
    compare(
        "frozen search",
        task.clone(),
        &task,
        false,
        &mut teacher,
        76_000,
    );
}
