//! Change collection and learning independently at fixed replay work.
//!
//! The primary comparison on seeds 83,000 through 83,063 is the final expected return of Both minus Fixed on the online icy lake. Pair by seed within each task and stream. No exact evaluation enters training.
//!
//! The separate `--matched` comparison freezes task means from that online panel and tests each count rule against its own constant on seeds 83,100 through 83,163. The realized means on new trajectories can differ.

use super::{
    ALIGNED, Audit, Collection, FixedRate, LearningRate, MAX_BATCH, Mdp, Obs, RATE, Result, Row,
    SEEDS, Schedule, Table, TableLearner, run_with_rate, tasks,
};
use arbolearn::rl::control::{self, EpsilonGreedy};
use std::collections::{HashMap, HashSet};

const FIRST_SEED: u64 = 83_000;
const MATCHED_SEED: u64 = 83_100;
const _: () = assert!(FIRST_SEED + SEEDS <= MATCHED_SEED);
const HEADER: &str = "task,collection,seed,variant,rows,draws,updates,states,pairs,legal_pairs,first_positive,positive,reward_sum,mean_epsilon,mean_probability,mean_alpha,half_return,final_return,half_policy,final_policy";
type Pair = (usize, usize);

#[derive(Clone, Copy, Debug)]
enum Variant {
    Fixed,
    Explore,
    Rate,
    Both,
    MatchedExplore(EpsilonGreedy),
    MatchedRate(f64),
}

// Only environment actions count here. In particular, an action sampled repeatedly from replay still represents a single observation.
#[derive(Debug, Default, PartialEq)]
struct Visits {
    states: HashMap<usize, usize>,
    pairs: HashSet<Pair>,
    first_positive: Option<usize>,
    epsilon_sum: f64,
    probability_sum: f64,
}

impl Visits {
    fn behavior(&self, obs: &Obs) -> std::result::Result<EpsilonGreedy, control::Error> {
        let actions = obs.actions.len() as f64;
        let previous = self.states.get(&obs.state).copied().unwrap_or_default() as f64;
        EpsilonGreedy::new((actions / (actions + previous)).sqrt())
    }

    fn collect(
        &mut self,
        source: &mut tasks::Source,
        table: &Table,
        index: usize,
        variant: Variant,
        measure: bool,
    ) -> Result<Row> {
        let mut epsilon = 0.;
        let (row, probability) = source.next_with(table, index, |obs, fixed| {
            let rule = match variant {
                Variant::Explore | Variant::Both => self.behavior(obs)?,
                Variant::MatchedExplore(constant) => constant,
                _ => fixed,
            };
            epsilon = rule.epsilon();
            Ok(rule)
        })?;
        if let Some(p) = probability {
            if !(p > 0. && p <= 1.) {
                return Err("invalid behavior probability".into());
            }
            self.epsilon_sum += epsilon;
            self.probability_sum += p;
        }
        *self.states.entry(row.observation.state).or_default() += 1;
        self.pairs.insert((row.observation.state, row.action));
        if measure && row.next.reward > 0. {
            self.first_positive.get_or_insert(index + 1);
        }
        Ok(row)
    }
}

// This clock counts successful optimizer writes per pair, including repeated draws of the same experience. It does not measure independent evidence.
#[derive(Default)]
struct Rates {
    writes: HashMap<Pair, usize>,
    sum: f64,
}

impl LearningRate for Rates {
    fn base(&self) -> f64 {
        1.
    }

    fn apply(
        &mut self,
        learner: &mut TableLearner<'_, usize, usize>,
        batch: &[&Row],
    ) -> Result<usize> {
        // Stage only touched pairs. Repeated pairs see their earlier writes in this batch. A rejected batch advances neither clock nor table.
        let mut staged = HashMap::new();
        let mut sum = 0.;
        let report = learner.update_weighted(batch.iter().map(|&row| {
            let key = (row.observation.state, row.action);
            let count = staged
                .entry(key)
                .or_insert_with(|| self.writes.get(&key).copied().unwrap_or_default());
            *count += 1;
            let rate = (*count as f64).sqrt().recip();
            sum += rate;
            (row, rate)
        }))?;
        self.writes.extend(staged);
        self.sum += sum;
        Ok(report.len())
    }
}

#[derive(Debug, PartialEq)]
struct Fit {
    audit: Audit,
    visits: Visits,
    mean_rate: f64,
}

fn fit(model: &Mdp, mode: Collection, seed: u64, variant: Variant) -> Result<Fit> {
    train(model, mode, seed, variant, true)
}

fn train(model: &Mdp, mode: Collection, seed: u64, variant: Variant, measure: bool) -> Result<Fit> {
    let (mut source, replay_seed) = tasks::source(model, mode, seed)?;
    let mut visits = Visits::default();
    let collect =
        |table: &Table, index| visits.collect(&mut source, table, index, variant, measure);
    let evaluation = measure.then_some(model);
    let (audit, mean_rate) = if matches!(variant, Variant::Rate | Variant::Both) {
        let mut rates = Rates::default();
        let (audit, _) = run_with_rate(
            evaluation,
            ALIGNED,
            Schedule::Budget,
            replay_seed,
            collect,
            &mut rates,
        )?;
        if rates.writes.values().sum::<usize>() != audit.draws {
            return Err("learning counts diverged from replay draws".into());
        }
        let mean = rates.sum / audit.draws as f64;
        (audit, mean)
    } else {
        let alpha = match variant {
            Variant::MatchedRate(constant) => constant,
            _ => RATE,
        };
        let (audit, _) = run_with_rate(
            evaluation,
            ALIGNED,
            Schedule::Budget,
            replay_seed,
            collect,
            &mut FixedRate(alpha),
        )?;
        (audit, alpha)
    };
    if visits.states.values().sum::<usize>() != ALIGNED.rows
        || audit.draws != ALIGNED.draws
        || audit.updates != ALIGNED.draws / MAX_BATCH
    {
        return Err("different collection or replay work in count comparison".into());
    }
    Ok(Fit {
        audit,
        visits,
        mean_rate,
    })
}

fn compare(task: &str, model: &Mdp, mode: Collection, seed: u64) -> Result<()> {
    let fixed = fit(model, mode, seed, Variant::Fixed)?;
    let explore = fit(model, mode, seed, Variant::Explore)?;
    let rate = fit(model, mode, seed, Variant::Rate)?;
    let both = fit(model, mode, seed, Variant::Both)?;
    if mode == Collection::Coverage
        && (fixed != explore || rate != both || fixed.visits != rate.visits)
    {
        return Err("coverage changed with the behavior or learner".into());
    }
    report(
        task,
        model,
        mode,
        seed,
        [
            ("Fixed", fixed),
            ("Explore", explore),
            ("Rate", rate),
            ("Both", both),
        ],
        "",
    )
}

fn report(
    task: &str,
    model: &Mdp,
    mode: Collection,
    seed: u64,
    fits: impl IntoIterator<Item = (&'static str, Fit)>,
    suffix: &str,
) -> Result<()> {
    let legal_pairs: usize = (0..model.states())
        .filter_map(|state| model.legal(state))
        .map(<[usize]>::len)
        .sum();
    for (variant, result) in fits {
        let a = result.audit;
        let v = result.visits;
        // The coverage generator has no behavior rule. A blank first_positive means no positive reward within the collection limit. Rows start at one.
        let online = |sum: f64| match mode {
            Collection::Online => (sum / a.rows as f64).to_string(),
            Collection::Coverage => String::new(),
        };
        let first = v.first_positive.map(|n| n.to_string()).unwrap_or_default();
        println!(
            "{task},{mode:?},{seed},{variant},{},{},{},{},{},{legal_pairs},{first},{},{},{},{},{},{},{},{},{}{suffix}",
            a.rows,
            a.draws,
            a.updates,
            v.states.len(),
            v.pairs.len(),
            a.positive,
            a.reward_sum,
            online(v.epsilon_sum),
            online(v.probability_sum),
            result.mean_rate,
            a.half_return,
            a.final_return,
            tasks::encode(&a.half_policy)?,
            tasks::encode(&a.final_policy)?,
        );
    }
    Ok(())
}

pub(super) fn experiment() -> Result<()> {
    let models = tasks::models()?;
    println!("{HEADER}");
    for seed in FIRST_SEED..FIRST_SEED + SEEDS {
        for (task, model) in &models {
            for mode in [Collection::Coverage, Collection::Online] {
                compare(task, model, mode, seed)?;
            }
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Reference {
    epsilon: EpsilonGreedy,
    alpha: f64,
}

// Reproduce just the two online arms that each changed one setting. All seeds have the same row and draw counts. Learning still uses rewards, but this pass skips collection scores and exact evaluation.
fn calibrate(model: &Mdp) -> Result<Reference> {
    let mut epsilon = 0.;
    let mut alpha = 0.;
    for seed in FIRST_SEED..FIRST_SEED + SEEDS {
        let explore = train(model, Collection::Online, seed, Variant::Explore, false)?;
        epsilon += explore.visits.epsilon_sum / ALIGNED.rows as f64;
        let rate = train(model, Collection::Online, seed, Variant::Rate, false)?;
        alpha += rate.mean_rate;
    }
    Ok(Reference {
        epsilon: EpsilonGreedy::new(epsilon / SEEDS as f64)?,
        alpha: alpha / SEEDS as f64,
    })
}

fn matched_fits(
    model: &Mdp,
    mode: Collection,
    seed: u64,
    reference: Reference,
) -> Result<[(&'static str, Fit); 5]> {
    let run = |variant| fit(model, mode, seed, variant);
    let fixed = run(Variant::Fixed)?;
    let explore = run(Variant::Explore)?;
    let matched_explore = run(Variant::MatchedExplore(reference.epsilon))?;
    let rate = run(Variant::Rate)?;
    let matched_rate = run(Variant::MatchedRate(reference.alpha))?;
    if mode == Collection::Coverage {
        let same_input = |fit: &Fit| {
            fixed.visits == fit.visits
                && fixed.audit.reward_sum == fit.audit.reward_sum
                && fixed.audit.positive == fit.audit.positive
        };
        if fixed != explore
            || fixed != matched_explore
            || !same_input(&rate)
            || !same_input(&matched_rate)
        {
            return Err("matched controls changed the coverage stream".into());
        }
    }
    Ok([
        ("Fixed", fixed),
        ("Explore", explore),
        ("MatchedExplore", matched_explore),
        ("Rate", rate),
        ("MatchedRate", matched_rate),
    ])
}

pub(super) fn matched() -> Result<()> {
    // Finish every task's calibration before requesting any fresh seed. Reuse the same constants on the coverage controls.
    let models = tasks::models()?;
    let references = models
        .iter()
        .map(|(_, model)| calibrate(model))
        .collect::<Result<Vec<_>>>()?;
    println!("{HEADER},reference_epsilon,reference_alpha");
    for seed in MATCHED_SEED..MATCHED_SEED + SEEDS {
        for ((task, model), &reference) in models.iter().zip(&references) {
            let suffix = format!(",{},{}", reference.epsilon.epsilon(), reference.alpha);
            for mode in [Collection::Coverage, Collection::Online] {
                let fits = matched_fits(model, mode, seed, reference)?;
                report(task, model, mode, seed, fits, &suffix)?;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run;
    use arbolearn::{rl::Step, root::Rule};
    use arbolearn_envs::FrozenLake;

    #[test]
    fn the_first_action_is_uniform_even_at_a_late_reset() -> Result<()> {
        let mut visits = Visits::default();
        visits.states.insert(3, 6);
        assert_eq!(visits.behavior(&Obs::new(3, [0, 1]))?.epsilon(), 0.5);
        assert_eq!(visits.behavior(&Obs::new(7, [0, 1]))?.epsilon(), 1.);
        assert_eq!(
            visits.behavior(&Obs::new(3, [0, 1, 2, 3]))?.epsilon(),
            0.4_f64.sqrt()
        );
        Ok(())
    }

    #[test]
    fn repeated_pairs_advance_in_order_and_rejection_keeps_the_clock() -> Result<()> {
        let row = |action, reward| Row {
            observation: Obs::new(0, [0, 1]),
            action,
            info: 0,
            next: Step::terminal(Obs::new(1, []), reward),
        };
        let mut table = Table::default();
        let mut rates = Rates::default();
        let mut learner = table.learner(rates.base(), 0.97, Rule::GREEDY)?;
        rates.apply(&mut learner, &[&row(0, 2.), &row(1, 3.), &row(0, 0.)])?;
        let second = 2_f64.sqrt().recip();
        assert!((table.value(&0, &0) - 2. * (1. - second)).abs() < 1e-14);
        assert_eq!(table.value(&0, &1), 3.);
        assert_eq!(rates.writes.get(&(0, 0)), Some(&2));
        assert_eq!(rates.writes.get(&(0, 1)), Some(&1));
        let before = table.clone();
        let counts = rates.writes.clone();
        let sum = rates.sum;
        let mut learner = table.learner(rates.base(), 0.97, Rule::GREEDY)?;
        assert!(
            rates
                .apply(&mut learner, &[&row(0, 9.), &row(2, 1.)])
                .is_err()
        );
        assert_eq!(table, before);
        assert_eq!(rates.writes, counts);
        assert_eq!(rates.sum, sum);
        Ok(())
    }

    #[test]
    fn the_fixed_cell_reproduces_ordinary_training_and_coverage_ignores_exploration() -> Result<()>
    {
        let model = FrozenLake::default().model()?;
        let seed = 31;
        for mode in [Collection::Coverage, Collection::Online] {
            let original = run(&model, ALIGNED, mode, Schedule::Budget, seed)?.0;
            let fixed = fit(&model, mode, seed, Variant::Fixed)?;
            assert_eq!(fixed.audit, original);
            if mode == Collection::Coverage {
                assert_eq!(fixed, fit(&model, mode, seed, Variant::Explore)?);
                assert_eq!(
                    fit(&model, mode, seed, Variant::Rate)?,
                    fit(&model, mode, seed, Variant::Both)?
                );
            } else {
                assert!((fixed.visits.epsilon_sum / ALIGNED.rows as f64 - 0.15).abs() < 1e-12);
            }
        }
        Ok(())
    }

    #[test]
    fn calibration_reproduces_setting_means_without_scoring_policies() -> Result<()> {
        let model = FrozenLake::dry().model()?;
        for variant in [Variant::Explore, Variant::Rate] {
            let reference = train(&model, Collection::Online, 17, variant, false)?;
            let scored = fit(&model, Collection::Online, 17, variant)?;
            assert_eq!(reference.visits.epsilon_sum, scored.visits.epsilon_sum);
            assert_eq!(reference.mean_rate, scored.mean_rate);
            assert_eq!(reference.visits.states, scored.visits.states);
            assert_eq!(reference.visits.pairs, scored.visits.pairs);
            assert_eq!(reference.visits.first_positive, None);
            assert_eq!(reference.audit.reward_sum, 0.);
            assert_eq!(reference.audit.positive, 0);
            assert!(reference.audit.half_policy.is_empty());
            assert!(reference.audit.final_policy.is_empty());
            assert!(!scored.audit.final_policy.is_empty());
        }
        Ok(())
    }

    #[test]
    fn matched_controls_change_only_the_designated_setting() -> Result<()> {
        let model = FrozenLake::default().model()?;
        let reference = Reference {
            epsilon: EpsilonGreedy::new(0.25)?,
            alpha: 0.5,
        };
        let [
            (_, fixed),
            (_, explore),
            (_, constant_e),
            (_, rate),
            (_, constant_a),
        ] = matched_fits(&model, Collection::Online, 23, reference)?;
        assert_eq!(explore.mean_rate, fixed.mean_rate);
        assert_eq!(constant_e.mean_rate, fixed.mean_rate);
        assert_eq!(constant_e.visits.epsilon_sum, ALIGNED.rows as f64 * 0.25);
        assert_eq!(rate.visits.epsilon_sum, fixed.visits.epsilon_sum);
        assert_eq!(constant_a.visits.epsilon_sum, fixed.visits.epsilon_sum);
        assert_eq!(constant_a.mean_rate, reference.alpha);
        let [
            (_, fixed),
            (_, explore),
            (_, constant_e),
            (_, rate),
            (_, constant_a),
        ] = matched_fits(&model, Collection::Coverage, 23, reference)?;
        assert_eq!(fixed, explore);
        assert_eq!(fixed, constant_e);
        assert_eq!(fixed.visits, rate.visits);
        assert_eq!(fixed.visits, constant_a.visits);
        assert_eq!(constant_a.mean_rate, reference.alpha);
        Ok(())
    }
}
