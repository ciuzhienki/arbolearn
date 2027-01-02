//! Fit both students to one teacher search per position. The value examples, initialization, and batch order stay paired.

use super::*;
use arbolearn::rl::planning::GameModel;
use arbolearn::root::Rule;
use arbolearn::search::{Environment, Outcome};
use std::num::NonZeroU32;
use std::time::Instant;

#[path = "distill/audit.rs"]
mod audit;
pub(in super::super) use audit::audit;
#[path = "distill/swap.rs"]
mod swap;
pub(in super::super) use swap::swap;

const STARTS: std::ops::Range<u64> = 2026..2031;

// Use one inference implementation throughout a comparison, including the teacher used to generate labels.
pub(in super::super) fn frozen(agent: &Agent) -> Result<Prediction<impl Sized, Planes>> {
    let snapshot = agent.evaluator();
    #[cfg(feature = "cpu-fast")]
    let snapshot = snapshot.prepare_cpu()?;
    #[cfg(all(not(feature = "cpu-fast"), feature = "cuda-fast"))]
    let snapshot = snapshot.prepare_cuda(0)?;
    Ok(snapshot)
}

fn fit(rows: Vec<(&Case, &Label)>, seed: u64) -> Result<Agent> {
    let device = default_device();
    let model = ResidualNet::new(config(16, 1), &device, seed)?;
    let mut student = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    fit_labels(&mut student, rows, 4, true)?;
    Ok(student)
}

fn inputs(
    roots: &[Position<Board>],
    chunk: usize,
) -> impl Iterator<Item = (u64, &Position<Board>)> {
    roots
        .iter()
        .enumerate()
        .map(move |(i, obs)| (2026 + (chunk * 128 + i) as u64, obs))
}

fn pair<G: Environment<Action = Move, Utility = ZeroSum>>(
    out: Outcome<'_, G>,
    budget: u32,
) -> Result<(Label, Label)> {
    if out.visits() != (u64::from(budget), u64::from(budget)) {
        return Err("teacher failed to complete the requested visits".into());
    }
    Ok((out.training_targets(), out.targets_with(Rule::Visits)?))
}

fn teach<M>(
    network: &Prediction<M, Planes>,
    cases: &[Case],
    mode: Mode,
    budget: u32,
    depth: Option<NonZeroU32>,
) -> Result<(Vec<Label>, Vec<Label>)> {
    let roots = positions(mode, cases);
    // Noise depends only on the root seed and the initial action order. Chunking bounds memory for both transforms.
    let mut labels = Vec::with_capacity(cases.len());
    for (chunk, batch) in roots.chunks(128).enumerate() {
        let mut teacher = planner(Model::new(network), mode, budget);
        teacher.spec.noise = Noise::Drawn;
        let rows = inputs(batch, chunk);
        let pairs = if let Some(limit) = depth {
            teacher
                .map_evaluator(GameModel::new)
                .recurrent()
                .with_horizon(limit)
                .inspect(rows, |_, out| pair(out, budget))?
        } else {
            teacher.inspect(rows, |_, out| pair(out, budget))?
        };
        for row in pairs {
            labels.push(row?);
        }
    }
    Ok(labels.into_iter().unzip())
}

fn regret(case: &Case, action: Move) -> Result<i32> {
    let (_, score) = case
        .outcomes
        .iter()
        .find(|(a, _)| *a == action)
        .ok_or("illegal action")?;
    Ok(case.best - score)
}

fn check_policy(cases: &[Case], labels: &[Label]) -> Result<(f64, f64)> {
    if cases.is_empty() || labels.len() != cases.len() {
        return Err("incomplete teacher labels".into());
    }
    let (mut optimal, mut loss) = (0., 0.);
    for (case, label) in cases.iter().zip(labels) {
        label.policy_mass()?;
        let mut seen = HashSet::new();
        for &(a, p) in &label.policy {
            if !seen.insert(a) {
                return Err("duplicate teacher action".into());
            }
            let gap = regret(case, a)?;
            if gap == 0 {
                optimal += p;
            }
            loss += p * f64::from(gap);
        }
    }
    Ok((optimal / cases.len() as f64, loss / cases.len() as f64))
}

struct Evaluation(Vec<(u32, Vec<i32>)>);

fn evaluate<M>(
    network: &Prediction<M, Planes>,
    test: &[Case],
    budgets: &[u32],
    depth: Option<NonZeroU32>,
) -> Result<Evaluation> {
    with_evaluator(network, test, budgets, depth, || Model::new(network))
}

fn with_evaluator<M, E: Evaluator<Board>>(
    network: &Prediction<M, Planes>,
    test: &[Case],
    budgets: &[u32],
    depth: Option<NonZeroU32>,
    mut make: impl FnMut() -> E,
) -> Result<Evaluation> {
    let losses = choices(network, test, budgets, depth, &mut make)?
        .into_iter()
        .map(|(budget, actions)| Ok((budget, regrets(test, &actions)?)))
        .collect::<Result<_>>()?;
    Ok(Evaluation(losses))
}

pub(in super::super) fn regrets(test: &[Case], actions: &[Move]) -> Result<Vec<i32>> {
    if actions.len() != test.len() || test.is_empty() {
        return Err("missing predictions".into());
    }
    actions
        .iter()
        .zip(test)
        .map(|(&a, c)| regret(c, a))
        .collect()
}

pub(in super::super) fn replay<M>(
    network: &Prediction<M, Planes>,
    test: &[Case],
    budgets: &[u32],
) -> Result<Vec<(u32, Vec<Move>)>> {
    choices(network, test, budgets, None, || Model::new(network))
}

fn choices<M, E: Evaluator<Board>>(
    network: &Prediction<M, Planes>,
    test: &[Case],
    budgets: &[u32],
    depth: Option<NonZeroU32>,
    mut make: impl FnMut() -> E,
) -> Result<Vec<(u32, Vec<Move>)>> {
    let roots = positions(Mode::Pgx, test);
    let mut results = vec![(0, direct_actions(network, test)?)];
    for &budget in budgets {
        let (actions, _) = recommend(make(), &roots, budget, depth)?;
        results.push((budget, actions));
    }
    Ok(results)
}

fn recommendation<G: Environment<Action = Move, Utility = ZeroSum>>(
    out: Outcome<'_, G>,
    budget: u32,
) -> Result<Move> {
    if out.visits() != (u64::from(budget), u64::from(budget)) {
        return Err("incomplete search budget".into());
    }
    out.played_action()
        .ok_or_else(|| "missing search recommendation".into())
}

pub(super) fn recommend<E: Evaluator<Board>>(
    evaluator: E,
    roots: &[Position<Board>],
    budget: u32,
    depth: Option<NonZeroU32>,
) -> Result<(Vec<Move>, E)> {
    recommend_at(evaluator, roots, budget, depth, 0)
}

pub(super) fn recommend_at<E: Evaluator<Board>>(
    evaluator: E,
    roots: &[Position<Board>],
    budget: u32,
    depth: Option<NonZeroU32>,
    first: usize,
) -> Result<(Vec<Move>, E)> {
    let mut search = planner(evaluator, Mode::Pgx, budget);
    let rows = roots
        .iter()
        .enumerate()
        .map(|(i, obs)| ((first + i) as u64, obs));
    let (answers, predictor) = if let Some(limit) = depth {
        let mut model = search.map_evaluator(GameModel::new);
        let answers = model
            .recurrent()
            .with_horizon(limit)
            .inspect(rows, |_, out| recommendation(out, budget))?;
        (answers, model.evaluator.evaluator)
    } else {
        let answers = search.inspect(rows, |_, out| recommendation(out, budget))?;
        (answers, search.evaluator)
    };
    Ok((answers.into_iter().collect::<Result<_>>()?, predictor))
}

impl Evaluation {
    fn report(&self, name: &str, seed: u64, compare: &Self) -> Result<()> {
        if self.0.len() != compare.0.len() {
            return Err("evaluation budget count changed".into());
        }
        for ((budget, results), (other, base)) in self.0.iter().zip(&compare.0) {
            if budget != other || results.len() != base.len() || results.is_empty() {
                return Err("misaligned evaluation".into());
            }
            let hits = results.iter().filter(|&&r| r == 0).count();
            let n = results.len();
            let loss = f64::from(results.iter().sum::<i32>()) / n as f64;
            let better = results.iter().zip(base).filter(|(a, b)| a < b).count();
            let worse = results.iter().zip(base).filter(|(a, b)| a > b).count();
            println!(
                "{name} seed={seed} evaluation={budget} optimal={hits}/{n} regret={loss:.6} better={better} worse={worse}"
            );
        }
        Ok(())
    }
}

fn train_teacher(training: &[Case]) -> Result<Agent> {
    fit(
        training
            .iter()
            .map(|case| (case, &case.target.info))
            .collect(),
        2026,
    )
}

pub(in super::super) fn distill(budgets: &[u32]) -> Result<()> {
    if budgets.is_empty() || budgets.contains(&0) {
        return Err("the visit target needs a positive budget".into());
    }
    let start = Instant::now();
    let cases = dataset(640, 2718)?;
    let (training, test) = cases.split_at(512);
    diagnosis::check_split(training, test)?;
    let teacher = train_teacher(training)?;
    study(&teacher, training, test, budgets, None, |labels| {
        Ok(move |seed| fit(training.iter().zip(&labels).collect(), seed))
    })?;
    println!("elapsed_s={:.3}", start.elapsed().as_secs_f64());
    Ok(())
}

// Build each set of labels once. Every student sees the same teacher search and the same holdout.
pub(in super::super) fn study<F: FnMut(u64) -> Result<Agent>>(
    teacher: &Agent,
    training: &[Case],
    test: &[Case],
    budgets: &[u32],
    depth: Option<NonZeroU32>,
    mut students: impl FnMut(Vec<Label>) -> Result<F>,
) -> Result<()> {
    if budgets.is_empty() || budgets.contains(&0) {
        return Err("the visit target needs a positive budget".into());
    }
    let network = frozen(teacher)?;
    let baseline = evaluate(&network, test, budgets, depth)?;
    baseline.report("teacher", 2026, &baseline)?;
    for &budget in budgets {
        println!(
            "visits={budget} training={} test={}",
            training.len(),
            test.len()
        );
        for (mode, transform) in [(Mode::Pgx, "standardized"), (Mode::Gumbel, "gumbel")] {
            let (improved, visits) = teach(&network, training, mode, budget, depth)?;
            for (kind, targets) in [("improved", improved), ("visits", visits)] {
                let name = format!("{transform}-{kind}");
                let (mass, regret) = check_policy(training, &targets)?;
                println!("{name} teacher_mass={mass:.6} teacher_regret={regret:.6}");
                let mut initialize = students(targets)?;
                for seed in STARTS {
                    let student = initialize(seed)?;
                    evaluate(&frozen(&student)?, test, budgets, depth)?
                        .report(&name, seed, &baseline)?;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn labels_share_a_tree_and_match_the_recurrent_teacher() -> Result<()> {
    assert!(distill(&[]).is_err());
    assert!(distill(&[0]).is_err());
    let cases = dataset(8, 2718)?;
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 2026)?;
    let teacher = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let network = frozen(&teacher)?;
    for mode in [Mode::Pgx, Mode::Gumbel] {
        let (improved, visits) = teach(&network, &cases, mode, 8, None)?;
        assert_eq!(
            (improved.clone(), visits.clone()),
            teach(&network, &cases, mode, 8, NonZeroU32::new(8))?
        );
        assert_eq!(
            improved,
            audit::replay(Model::new(&network), &positions(mode, &cases), mode, 8, 1.)?
        );
        for labels in [&improved, &visits] {
            let (mass, regret) = check_policy(&cases, labels)?;
            assert!((0.0..=1.0).contains(&mass));
            assert!((0.0..=2.0).contains(&regret));
        }
        for label in &visits {
            assert!(label.policy.iter().all(|(_, p)| (p * 8.).fract() == 0.));
        }
        assert!(check_policy(&cases, &[]).is_err());
        let mut invalid = improved;
        let label = invalid.first_mut().ok_or("empty teacher")?;
        let (action, _) = *label.policy.first().ok_or("empty teacher policy")?;
        label.policy = vec![(action, 0.5), (action, 0.5)];
        assert!(check_policy(&cases, &invalid).is_err());
        invalid.first_mut().ok_or("empty teacher")?.policy = vec![(PASS, 1.)];
        assert!(check_policy(&cases, &invalid).is_err());
    }
    let reference = evaluate(&network, &cases, &[8, 32], None)?;
    let split = swap::cross(&network, &network, &cases, &[8, 32])?;
    assert_eq!(split.0, reference.0);
    assert!(
        reference
            .report("trial", 2026, &Evaluation(vec![]))
            .is_err()
    );
    assert!(
        reference
            .report("trial", 2026, &evaluate(&network, &cases, &[8, 16], None)?)
            .is_err()
    );
    Ok(())
}
