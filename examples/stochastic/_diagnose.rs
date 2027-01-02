//! Follow a budget reversal from the start return down to the two root estimates.

use super::{Decision, FiniteModel, GAMMA, Mdp, Result, random_model, roots, run};
use arbolearn::rl::mdp::PolicyComparison;

const SMALL: u32 = 12;
const LARGE: u32 = 48;
const HORIZON: usize = 256;

fn policy(decisions: &[Decision]) -> Vec<Option<usize>> {
    decisions.iter().map(|d| Some(d.action)).collect()
}

struct Trial {
    seed: u64,
    task: Mdp,
    model: FiniteModel,
    small: Vec<Decision>,
    large: Vec<Decision>,
    report: PolicyComparison,
}

impl Trial {
    fn new(seed: u64) -> Result<Self> {
        let task = random_model(seed, 4)?;
        let solution = task.value_iteration(GAMMA, 1e-12, 1024)?;
        assert!(solution.residual <= 1e-12);
        let model = FiniteModel::new(&task, GAMMA, Some(&solution.values))?;
        let states = roots();
        let small = run(&model, &model, &states, SMALL)?;
        let large = run(&model, &model, &states, LARGE)?;
        let report = task.compare_policies(&policy(&small), &policy(&large), GAMMA, HORIZON)?;
        assert!(report.residual().abs() < 1e-10);
        Ok(Self {
            seed,
            task,
            model,
            small,
            large,
            report,
        })
    }

    // Use the values after exactly HORIZON greedy sweeps (or an earlier fixed point).
    // To execute the finite-horizon choices, use the corresponding countdown layers.
    fn union_gain(&self) -> Result<f64> {
        let union = self
            .task
            .policy_union(&[policy(&self.small), policy(&self.large)])?;
        let solved = union.value_iteration(GAMMA, 0., HORIZON)?;
        let value = solved
            .values
            .get(self.task.start())
            .ok_or("missing start")?;
        let gain = value - self.report.baseline.max(self.report.candidate);
        assert!(gain >= -1e-10);
        Ok(gain)
    }

    fn worst_state(&self) -> Result<usize> {
        let (index, _) = self
            .report
            .states
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| a.contribution.total_cmp(&b.contribution))
            .filter(|(_, row)| row.contribution < 0.)
            .ok_or("no negative contribution")?;
        Ok(index)
    }

    // Reverting one row for the whole episode can change how often every state is visited.
    fn revert(&self, state: usize) -> Result<f64> {
        let mut patched = policy(&self.large);
        *patched.get_mut(state).ok_or("no replacement")? =
            Some(self.small.get(state).ok_or("no original")?.action);
        Ok(self
            .task
            .compare_policies(&policy(&self.large), &patched, GAMMA, HORIZON)?
            .change())
    }

    fn explain(&self) -> Result<()> {
        let report = &self.report;
        println!(
            "worst_seed={} start={} baseline={:.8} candidate={:.8} change={:.8} residual={:.3e}",
            self.seed,
            self.task.start(),
            report.baseline,
            report.candidate,
            report.change(),
            report.residual()
        );
        for (s, ((a, b), effect)) in self
            .small
            .iter()
            .zip(&self.large)
            .zip(&report.states)
            .enumerate()
        {
            if a.action != b.action {
                println!(
                    "state={s} action={}->{} discounted_visits={:.8} contribution={:+.8}",
                    a.action, b.action, effect.discounted_visits, effect.contribution
                );
            }
        }
        let s = self.worst_state()?;
        for (budget, decisions) in [(SMALL, &self.small), (LARGE, &self.large)] {
            let decision = decisions.get(s).ok_or("missing state")?;
            for (row, fixed) in decision.rows.iter().zip(&decision.fixed) {
                println!(
                    "state={s} budget={budget} chosen={} action={} visits={} q={:.8} reference={:.8} predictions={:.8} choices={:.8} chance={:.8} without_chance={fixed:.8}",
                    decision.action,
                    row.action,
                    row.visits,
                    row.q,
                    row.reference,
                    row.predictions,
                    row.choices,
                    row.chance
                );
            }
        }
        let centered = run(
            &self.model.clone().center_chance()?,
            &self.model,
            &roots(),
            LARGE,
        )?;
        let rerun =
            self.task
                .compare_policies(&policy(&self.large), &policy(&centered), GAMMA, HORIZON)?;
        println!(
            "state={s} revert_gain={:+.8} centered_action={} centered_policy_gain={:+.8}",
            self.revert(s)?,
            centered.get(s).ok_or("missing state")?.action,
            rerun.change()
        );
        Ok(())
    }
}

pub(super) fn report(first: u64) -> Result<()> {
    let mut worst: Option<Trial> = None;
    let (mut better, mut worse, mut total) = (0, 0, 0.);
    let (mut improved, mut extra) = (0, 0.);
    for seed in first..first + 64 {
        let trial = Trial::new(seed)?;
        let delta = trial.report.change();
        better += i32::from(delta > 1e-10);
        worse += i32::from(delta < -1e-10);
        total += delta;
        let gain = trial.union_gain()?;
        improved += i32::from(gain > 1e-10);
        extra += gain;
        if worst.as_ref().is_none_or(|w| w.report.change() > delta) {
            worst = Some(trial);
        }
    }
    println!(
        "first_seed={first} visits={SMALL}->{LARGE} better={better} worse={worse} unchanged={} mean_change={:+.8}",
        64 - better - worse,
        total / 64.
    );
    println!(
        "union_better_than_both={improved} mean_gain_over_better={:+.8}",
        extra / 64.
    );
    if worse > 0 {
        worst.ok_or("no trial")?.explain()?;
    }
    Ok(())
}

#[test]
fn a_deeper_tree_can_undervalue_the_best_action_without_prediction_error() {
    let trial = Trial::new(7332).unwrap();
    assert_eq!(trial.worst_state().unwrap(), 9);
    assert!((trial.report.change() + 0.35564278).abs() < 1e-7);
    assert!((trial.report.states[9].contribution + 0.42201927).abs() < 1e-7);
    assert!(trial.revert(9).unwrap() > -trial.report.change());
    assert!(trial.union_gain().unwrap() >= -1e-10);
    let s = &trial.large[9];
    assert_eq!((trial.small[9].action, s.action), (0, 1));
    let row = |a| s.rows.iter().find(|r| r.action == a).unwrap();
    let (a, b) = (row(0), row(1));
    assert!(a.reference > b.reference && a.q < b.q);
    assert!(a.predictions.abs() + b.predictions.abs() < 1e-10);
    assert!(a.q - a.chance < b.q - b.chance);
    assert!(a.q - a.choices > b.q - b.choices);
}
