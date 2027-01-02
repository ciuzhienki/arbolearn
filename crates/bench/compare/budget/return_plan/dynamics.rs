//! Measure errors in predicted improvements using the same frozen decisions.

use super::{Frozen, GAMMA, Mdp, Result, STEPS, Task};
use arbolearn::rl::mdp::PolicyComparison;

struct Compared<'a> {
    policy: &'a [Option<usize>],
    reference: PolicyComparison,
    check: PolicyComparison,
}

impl<'a> Compared<'a> {
    fn new(models: [&Mdp; 3], policy: &'a [Option<usize>]) -> Result<Self> {
        let [truth, fitted, check] = models;
        let compare = |other| fitted.compare_dynamics(other, policy, GAMMA, STEPS);
        let reference = compare(truth)?;
        let check = compare(check)?;
        assert_eq!(reference.baseline, check.baseline);
        for report in [&reference, &check] {
            assert!(report.residual().abs() < 1e-9);
        }
        Ok(Self {
            policy,
            reference,
            check,
        })
    }
}

// A row can predict a different action advantage even if both policies
// take the same action there. Either the visits or later moves can differ.
fn explain(task: Task, seed: u64, name: &str, old: &Compared, new: &Compared) {
    let expected = new.reference.baseline - old.reference.baseline;
    let actual = new.reference.candidate - old.reference.candidate;
    let held = new.check.candidate - old.check.candidate;
    println!("gap,{task:?},{seed},{name},{expected},{actual},{held}");
    let (mut net, mut diagnosed) = (0., 0.);
    for (s, (&a, &b)) in old.policy.iter().zip(new.policy).enumerate() {
        let truth = new.reference.states[s].contribution - old.reference.states[s].contribution;
        let check = new.check.states[s].contribution - old.check.states[s].contribution;
        net += truth;
        diagnosed += check;
        if truth != 0. || check != 0. {
            assert!(a.is_some() && b.is_some());
            println!("delta,{task:?},{seed},{name},{s},{truth},{check}");
        }
    }
    assert!((actual - expected - net).abs() < 1e-9);
    assert!((held - expected - diagnosed).abs() < 1e-9);
}

pub(super) fn record(
    task: Task,
    seed: u64,
    models: [&Mdp; 3],
    arms: &[(&str, [Frozen; 2])],
) -> Result<()> {
    // C never enters either ordinary search. The learned plan DOES use
    // labels from C. Only use C as a held-out judge for the budget pair.
    let compare = |name, index: usize| {
        let (_, policies) = arms
            .iter()
            .find(|(id, _)| *id == name)
            .ok_or("missing policy")?;
        Compared::new(models, &policies[index].policy)
    };
    let short = compare("A", 0)?;
    let long = compare("A", 1)?;
    let learned = compare("MS", 1)?;
    explain(task, seed, "budget", &short, &long);
    explain(task, seed, "mix", &long, &learned);
    Ok(())
}

#[test]
fn cliff_correction_occurs_after_the_disagreement() -> Result<()> {
    use super::{Behavior, Control, Fit, Learned, Ordinary, sample};
    let seed = 31_835_145;
    let (mut scenario, a, b) = sample(Task::Cliff, seed)?;
    let c = scenario.observe()?;
    let fitted = Fit::new(&scenario, &a, &b, Task::Cliff.trust(510_000..510_064)?)?;
    let labels = scenario.model(&c)?;
    let search = Control::new(&fitted.fitted, &fitted)?;
    let ([short, long], _) = search.search(Ordinary, false)?;
    let policy = Behavior::new(&fitted, Some(&long.policy))?;
    let (plan, _) = policy.fit(seed, &labels, None)?;
    let ([_, learned], _) = search.search(Learned(&plan.plan), false)?;
    let (old, new) = (&long.policy, &learned.policy);
    assert_eq!(
        (short.policy[17], old[17], new[17]),
        (Some(1), Some(0), Some(1))
    );
    assert_eq!((old[29], new[29]), (Some(3), Some(3)));
    let fall = |model: &Mdp| -> Result<f64> {
        Ok(model
            .outcomes(29, 3)
            .ok_or("missing left")?
            .iter()
            .filter(|b| b.reward == -100.)
            .map(|b| b.probability)
            .sum())
    };
    let truth = &scenario.task;
    let models = [truth, &fitted.fitted, &labels];
    assert_eq!(fall(&labels)?, 0.25);
    assert!((fall(truth)? - 1. / 3.).abs() < 1e-12);
    assert_eq!(fall(&fitted.fitted)?, 0.);
    let actual = truth.compare_policies(old, new, GAMMA, STEPS)?;
    assert_eq!(actual.states[29].contribution, 0.);
    assert!(actual.states[17].contribution < -1.);
    let old_error = Compared::new(models, old)?;
    let new_error = Compared::new(models, new)?;
    let gain = new_error.reference.baseline - old_error.reference.baseline;
    let correction =
        new_error.reference.states[29].contribution - old_error.reference.states[29].contribution;
    assert!(gain > 0. && gain + correction < -1.);
    assert!(actual.change() < -1.);
    Ok(())
}
