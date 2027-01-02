//! Does a larger search help when its recommendations replace the entire policy?
//! Fix the rule before revealing any true action labels or policy values.

use arbolearn::{rl::mdp::Mdp, root::masked_argmax};
use tasks::{GAMMA, Task, Trial};

// Reuse the fitted model and searches from the budget example. This comparison needs only the frozen policies and their costs.
#[allow(dead_code)]
#[path = "../../examples/budget/audit.rs"]
mod audit;
#[path = "budget/menu.rs"]
mod menu;
#[path = "budget/report.rs"]
mod report;
#[path = "budget/switch.rs"]
mod switch;
#[allow(dead_code)]
#[path = "../../examples/budget/tasks.rs"]
mod tasks;
#[path = "budget/verify.rs"]
mod verify;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type Policy = Vec<Option<usize>>;
const READS: [u32; 5] = [8, 16, 32, 64, 128];
const CAP: u32 = READS[4];
const STEPS: usize = 512;
const TASKS: [Task; 3] = [Task::Lake, Task::Cliff, Task::Contracts];

fn winner(values: &[f64]) -> Result<(usize, f64)> {
    Ok(masked_argmax(values, None, None)?)
}

// Each state and visit budget starts a fresh tree on one compiled graph.
fn freeze(t: &Trial, trust: f64) -> Result<[audit::Frozen; 2]> {
    let policies = audit::freeze(&t.fitted, &t.critic, &t.priors(trust), [READS[0], CAP])?;
    let [short, long] = &policies;
    assert_eq!(short.work.initial_rows, long.work.initial_rows);
    Ok(policies)
}

#[test]
fn one_graph_preserves_independent_trees_and_row_counts() -> Result<()> {
    for task in TASKS {
        let mut t = task.trial(540037)?;
        let policies = freeze(&t, 1.)?;
        for (frozen, visits) in policies.into_iter().zip([READS[0], CAP]) {
            let mut rows = (0, 0);
            assert_eq!(frozen.policy.len(), t.fitted.states());
            for (state, action) in frozen.policy.into_iter().enumerate() {
                let expected = match t.fitted.legal(state).ok_or("missing state")? {
                    [] => None,
                    [only] => Some(*only),
                    _ => {
                        t.root = state;
                        let mut run = t.start(1., visits, audit::Intervention::default())?;
                        run.advance(visits)?;
                        rows.0 += 1;
                        rows.1 += run.evaluations();
                        Some(run.action()?)
                    }
                };
                assert_eq!(action, expected);
            }
            assert_eq!(rows, (frozen.work.initial_rows, frozen.work.recurrent_rows));
        }
    }
    Ok(())
}

struct Effects {
    baseline: f64,
    candidate: f64,
    first: f64,
    whole: f64,
    local: f64,
    others: f64,
    weakest: (usize, f64),
    state_losses: f64,
}

// Reveal exact values after both verification streams finish. From the sampled state, `first` changes the first move and then resumes the old policy. `whole` uses the new policy throughout. Discounted visits under the candidate policy split the change from reset into `local` and `others`.
fn reveal(task: &Mdp, root: usize, [old, new]: [&Policy; 2]) -> Result<Effects> {
    let report = task.compare_policies(old, new, GAMMA, STEPS)?;
    let tail = task.evaluate_policy(old, GAMMA, STEPS - 1)?;
    let one = |policy: &Policy| task.action_value(root, policy[root].unwrap(), GAMMA, &tail);
    let first = one(new)? - one(old)?;
    let whole = task.evaluate_policy(new, GAMMA, STEPS)?[root] - one(old)?;
    let local = report.states[root].contribution;
    let others = report
        .states
        .iter()
        .enumerate()
        .filter(|&(s, _)| s != root)
        .map(|(_, row)| row.contribution)
        .sum::<f64>();
    let components = report.states.iter().map(|row| row.contribution);
    let state_losses = components.clone().map(|x| (-x).max(0.)).sum();
    let weakest = components
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap();
    assert!((local + others - report.change()).abs() < 1e-9);
    Ok(Effects {
        baseline: report.baseline,
        candidate: report.candidate,
        first,
        whole,
        local,
        others,
        weakest,
        state_losses,
    })
}

struct Fit {
    seed: u64,
    root: usize,
    actions: [usize; 2],
    roots: usize,
    recurrent: [usize; 2],
    changed: usize,
    screens: verify::Screens,
    optimal_gap: f64,
    effects: Effects,
}

fn run(task: Task, seed: u64, trust: f64) -> Result<Fit> {
    let t = task.trial(seed)?;
    let root = t.root;
    let [old, new] = freeze(&t, trust)?;
    let policies = [&old.policy, &new.policy];
    let changed = old.changes(&new);
    let payments = task == Task::Contracts;
    let screens = verify::screen(payments, seed, [&t.fitted, &t.task], policies)?;
    // The example also prepares oracle labels and a verifier for each fit.
    // Neither participates in screening. Only the original pilot sets trust.
    let actions = policies.map(|p| p[root].unwrap());
    let optimal_gap = t.truth[actions[1]] - t.truth[actions[0]];
    let effects = reveal(&t.task, root, policies)?;
    Ok(Fit {
        seed,
        root,
        actions,
        roots: old.work.initial_rows,
        recurrent: [old.work.recurrent_rows, new.work.recurrent_rows],
        changed,
        screens,
        optimal_gap,
        effects,
    })
}

fn panel(
    task: Task,
    trust: f64,
    name: &str,
    seeds: impl IntoIterator<Item = u64>,
) -> Result<Vec<Fit>> {
    let mut fits = Vec::new();
    for seed in seeds {
        let fit = run(task, seed, trust)?;
        report::record(name, task, &fit);
        fits.push(fit);
    }
    report::summary(name, task, &fits);
    Ok(fits)
}

#[test]
#[ignore = "nine historical cases plus 32 new independent fits per task"]
fn verify_budget_fresh() -> Result<()> {
    report::headers();
    for task in TASKS {
        let trust = task.trust(510_000..510_064)?;
        // These deliberately selected cases are never pooled with fresh fits.
        let cases = match task {
            Task::Lake => [540_121, 540_227, 550_169],
            Task::Cliff => [540_037, 540_152, 550_020],
            Task::Contracts => [540_028, 540_040, 550_022],
        };
        let replay = panel(task, trust, "cases", cases)?;
        match task {
            Task::Lake => assert_eq!(replay[0].actions, [2, 3]),
            Task::Cliff => {
                assert_eq!(replay[0].actions, [1, 0]);
                assert_eq!(replay[1].actions, [1, 0]);
                assert!((replay[1].optimal_gap - 33.23087).abs() < 1e-5);
                assert_eq!(replay[2].actions[1], 1);
            }
            Task::Contracts => assert_eq!(replay[0].actions, [7, 0]),
        }
        panel(task, trust, "fresh", 8_370_000..8_370_032)?;
    }
    Ok(())
}

#[test]
#[ignore = "replay all 1,536 original roots as complete controller replacements"]
fn verify_budget_history() -> Result<()> {
    report::headers();
    for (task, losses) in TASKS.into_iter().zip([[5_usize, 5], [32, 27], [16, 18]]) {
        let trust = task.trust(510_000..510_064)?;
        for (index, start) in [540_000, 550_000].into_iter().enumerate() {
            let name = ["54", "55"][index];
            let rows = panel(task, trust, name, start..start + 256)?;
            // Match the original root-regret reporting tolerance. The screen itself uses a strict sign comparison with no margin.
            let harms = rows.iter().filter(|row| row.optimal_gap < -1e-9).count();
            assert_eq!(harms, losses[index]);
        }
    }
    Ok(())
}

#[test]
fn a_better_first_choice_can_lose_after_the_later_policy_changes() -> Result<()> {
    use arbolearn::rl::mdp::Branch;
    let task = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 2, 1.)], vec![Branch::new(1., 1, 2.)]],
            vec![vec![Branch::new(1., 2, 0.)], vec![Branch::new(1., 2, -4.)]],
            vec![vec![], vec![]],
        ],
    )?;
    let old = vec![Some(0), Some(0), None];
    let new = vec![Some(1), Some(1), None];
    let policies = [&old, &new];
    let same = verify::screen(false, 1, [&task, &task], [&old, &old])?;
    assert!(
        same.choices
            .iter()
            .all(|d| !d.accept && d.real_steps + d.model_steps == 0)
    );
    let screens = verify::screen(false, 1, [&task, &task], policies)?;
    assert!(screens.choices[0].accept);
    assert!(!screens.choices[5].accept);
    let effects = reveal(&task, 0, policies)?;
    assert_eq!(effects.first, 1.);
    assert_eq!(effects.local, 1.);
    assert_eq!(effects.weakest.0, 1);
    assert!((effects.state_losses - 4. * GAMMA).abs() < 1e-12);
    assert!((effects.others + 4. * GAMMA).abs() < 1e-12);
    assert!((effects.whole + 2.6).abs() < 1e-12);
    Ok(())
}
