//! Preserve each observed outcome law while changing how its probability is divided between search branches. See `docs/performance/budget/slot-cross-protocol.md`.

use super::{Fit, Frozen, GAMMA, Mdp, Result, Task, moves, panels, sample, support};
use arbolearn::rl::mdp::Branch;
use std::fmt::Write;

// Retrospective cases with an extra slot in an existing group. Never use them as calibration data or mix them into either of the two new panels.
const REPLAY: &[(Task, &[u64])] = &[
    (
        Task::Lake,
        &[8_980_027, 8_980_087, 8_980_109, 8_980_241, 8_981_150],
    ),
    (
        Task::Cliff,
        &[
            8_980_087, 8_981_100, 8_981_126, 8_981_181, 8_981_192, 8_981_230, 8_981_250,
        ],
    ),
];

// These laws have at most three slots, with masses in units of 1/1024.
// The same successor alone is insufficient. A fall and a safe return can coincide.
fn label(b: &Branch) -> (usize, u64, u64) {
    (b.next, b.reward.to_bits(), b.discount.to_bits())
}

fn merge(row: &[Branch]) -> Result<Vec<Branch>> {
    let mut events: Vec<Branch> = Vec::new();
    for slot in row {
        if (1024. * slot.probability).fract() != 0. {
            return Err("inexact event mass".into());
        }
        if let Some(event) = events.iter_mut().find(|e| label(e) == label(slot)) {
            event.probability += slot.probability;
        } else {
            events.push(*slot);
        }
    }
    Ok(events)
}

// Only take slot multiplicity and order from the layout. In particular, applying AB's layout to S must not import AB's revised probabilities.
fn split(events: &[Branch], layout: &[Branch]) -> Result<Vec<Branch>> {
    layout
        .iter()
        .map(|slot| {
            let event = events
                .iter()
                .find(|e| label(e) == label(slot))
                .ok_or("new event in layout")?;
            let count = layout.iter().filter(|b| label(b) == label(slot)).count();
            if count > 2 {
                return Err("more than two slots for an event".into());
            }
            Ok(Branch {
                probability: event.probability / count as f64,
                ..*event
            })
        })
        .collect()
}

// Passing `None` merges slots. The original model redistributes mass over its own slots. Passing AB gives both models the same layout.
fn represent(source: &Mdp, layout: Option<&Mdp>) -> Result<Mdp> {
    let mut states = Vec::with_capacity(source.states());
    for s in 0..source.states() {
        let mut actions = Vec::with_capacity(source.actions());
        for a in 0..source.actions() {
            let events = merge(source.outcomes(s, a).unwrap_or_default())?;
            actions.push(match layout {
                Some(model) => split(&events, model.outcomes(s, a).unwrap_or_default())?,
                None => events,
            });
        }
        states.push(actions);
    }
    Ok(Mdp::new(source.start(), states)?)
}

#[derive(Default)]
struct Checks {
    duplicates: usize,
    unequal: usize,
    extra: usize,
    collapsed: usize,
    bellman_error: f64,
}

fn row(model: &Mdp, state: usize, action: usize) -> Result<&[Branch]> {
    model
        .outcomes(state, action)
        .ok_or_else(|| "missing action".into())
}

// Check the normalized, compiled rows, not just the input to Mdp::new.
fn check(forms: [&Mdp; 4], critic: &[f64]) -> Result<Checks> {
    let [native, own, common, merged] = forms;
    let mut stats = Checks::default();
    for model in forms {
        assert_eq!(native.start(), model.start());
        assert_eq!(native.states(), model.states());
        assert_eq!(native.actions(), model.actions());
    }
    for state in 0..native.states() {
        for model in forms {
            assert_eq!(model.legal(state), native.legal(state));
        }
        for &action in native.legal(state).ok_or("missing state")? {
            let n = row(native, state, action)?;
            let u = row(own, state, action)?;
            let e = row(common, state, action)?;
            let m = row(merged, state, action)?;
            assert!(n.iter().map(label).eq(u.iter().map(label)));
            stats.duplicates += n.len().checked_sub(m.len()).ok_or("lost events")?;
            stats.unequal += usize::from(n != u);
            stats.extra += e.len().checked_sub(u.len()).ok_or("lost slots")?;
            stats.collapsed += usize::from(e.len() > 1 && m.len() == 1);
            let value = native.action_value(state, action, GAMMA, critic)?;
            for model in forms {
                let events = merge(row(model, state, action)?)?;
                let key = |b: &Branch| (label(b), b.probability.to_bits());
                if !events.iter().map(key).eq(m.iter().map(key)) {
                    return Err("event labels, order or mass changed".into());
                }
                let other = model.action_value(state, action, GAMMA, critic)?;
                stats.bellman_error = stats.bellman_error.max((value - other).abs());
            }
        }
    }
    if stats.bellman_error > 1e-9 {
        return Err("one-step discrepancy exceeds tolerance".into());
    }
    Ok(stats)
}

struct Table {
    stats: Checks,
    policies: [[Frozen; 2]; 4],
}

fn run(fit: &Fit, source: &Mdp, layout: &Mdp) -> Result<Table> {
    let own = represent(source, Some(source))?;
    let common = represent(source, Some(layout))?;
    let merged = represent(source, None)?;
    let stats = check([source, &own, &common, &merged], &fit.critic)?;
    let policies = [
        fit.freeze(source)?,
        fit.freeze(&own)?,
        fit.freeze(&common)?,
        fit.freeze(&merged)?,
    ];
    let [n, u, e, m] = &policies;
    if stats.unequal == 0 {
        assert_eq!(n, u);
    }
    if stats.extra == 0 {
        assert_eq!(u, e);
    }
    if stats.duplicates + stats.extra == 0 {
        assert_eq!(e, m);
    }
    Ok(Table { stats, policies })
}

fn record(panel: u64, task: Task, seed: u64, trust: f64) -> Result<()> {
    let (scenario, a, b) = sample(task, seed)?;
    let fit = Fit::new(&scenario, &a, &b, trust)?;
    let (restored, groups, added) = support::restore(task, &fit.pooled, &a, &b)?;
    let s = scenario.model(&restored)?;
    // Contracts already collapsed each payment law to a single mean. Using AB's payment as a layout key would leak a different reward into S.
    let layout = if task == Task::Contracts {
        &s
    } else {
        &fit.pooled
    };
    let left = run(&fit, &s, layout)?;
    let right = run(&fit, &fit.pooled, &fit.pooled)?;
    assert_eq!(left.stats.extra + added, fit.added);
    assert_eq!(right.stats.extra, 0);
    assert_eq!(
        left.stats.duplicates + left.stats.extra,
        right.stats.duplicates
    );
    if task == Task::Contracts {
        assert_eq!(right.stats.duplicates, 0);
    }
    if panel < 9000 {
        assert_eq!(left.stats.extra, 1);
    }
    let [[first, _], ..] = &left.policies;
    let roots = first.work.initial_rows;
    // All sixteen policies are frozen before scoring under the true law.
    let mut scores = super::PolicyScores::new(&scenario.task);
    for (law, table) in [("S", &left), ("AB", &right)] {
        let stats = &table.stats;
        let mut line = format!(
            "{panel},{task:?},{seed},{law},{trust},{},{},{roots},{groups},{},{},{},{},{}",
            a.draws,
            b.draws,
            stats.duplicates,
            stats.unequal,
            stats.extra,
            stats.collapsed,
            stats.bellman_error,
        );
        for policy in table.policies.iter().flatten() {
            assert_eq!(policy.work.initial_rows, roots);
            write!(
                line,
                ",{},{},{}",
                policy.work.recurrent_rows,
                scores.get(policy)?,
                moves(&policy.policy)?
            )?;
        }
        println!("{line}");
    }
    Ok(())
}

pub(crate) fn experiment() -> Result<()> {
    let mut header = String::from(
        "panel,task,seed,law,trust,draws_a,draws_b,roots,added_groups,duplicates,unequal,extra,collapsed,bellman_error",
    );
    for form in ["n", "u", "e", "m"] {
        for budget in [super::SMALL, super::CAP] {
            write!(
                header,
                ",{form}{budget}_rows,{form}{budget}_j,{form}{budget}_moves"
            )?;
        }
    }
    println!("{header}");
    panels(9010, record)?;
    for &(task, seeds) in REPLAY {
        let trust = task.trust(510_000..510_064)?;
        for &seed in seeds {
            record(seed / 1000, task, seed, trust)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::super::{Counts, FiniteModel, Measured, audit};
    use super::*;
    use arbolearn::search::{Noise, Spec};

    #[test]
    fn even_an_exact_afterstate_can_lead_to_different_first_outcomes() -> Result<()> {
        // Both actions pay 1 with probability 3/8 and otherwise pay 0. Only the second action divides the losing event between two slots.
        let lose = Branch::new(5. / 16., 1, 0.);
        let win = Branch::new(3. / 8., 1, 1.);
        let split = vec![lose, lose, win];
        let task = Mdp::new(0, vec![vec![merge(&split)?, split], vec![vec![], vec![]]])?;
        let mut model = Measured::new(FiniteModel::new(&task, GAMMA, None)?);
        let mut spec = Spec::halving(4);
        spec.noise = Noise::Zero;
        let mut tree = audit::begin(&mut model, 0, 2, spec, None)?;
        for (budget, expected) in [(2, [3. / 8., 3. / 8.]), (4, [3. / 16., 11. / 16.])] {
            audit::advance(&mut tree, &mut model, budget)?;
            let out = tree.outcome();
            for (action, q) in expected.into_iter().enumerate() {
                let edge = out.root_node().edge(action).ok_or("missing root action")?;
                assert_eq!(edge.value(), Some(q));
            }
        }
        Ok(())
    }

    #[test]
    fn an_extra_slot_can_add_a_chance_node_without_a_new_event() -> Result<()> {
        let mut scenario = Task::Lake.scenario(1)?;
        let same = Branch::new(0.5, 0, -1.);
        scenario.task = Mdp::new(
            0,
            vec![vec![vec![same, same], vec![Branch::new(1., 0, -2.)]]],
        )?;
        let counts = |slots| Counts {
            slots,
            per_row: 16,
            draws: 32,
        };
        let a = counts(vec![16, 0, 16]);
        let b = counts(vec![8, 8, 16]);
        let fit = Fit::new(&scenario, &a, &b, 1.)?;
        let (restored, groups, added) = support::restore(Task::Lake, &fit.pooled, &a, &b)?;
        assert_eq!((groups, added, fit.added), (0, 0, 1));
        let s = scenario.model(&restored)?;
        let left = run(&fit, &s, &fit.pooled)?;
        let right = run(&fit, &fit.pooled, &fit.pooled)?;
        assert_eq!(
            (
                left.stats.duplicates,
                left.stats.extra,
                left.stats.collapsed
            ),
            (0, 1, 1)
        );
        assert_eq!((right.stats.duplicates, right.stats.unequal), (1, 1));
        let [n, _, e, m] = left.policies;
        let [_, u_ab, e_ab, m_ab] = right.policies;
        assert_eq!(n, m);
        assert_eq!(m, m_ab);
        assert_eq!(e, e_ab);
        assert_eq!(e, u_ab);
        let compiled = |model| FiniteModel::new(model, GAMMA, None);
        assert_eq!(compiled(&s)?.nodes().len(), 1);
        assert_eq!(compiled(&fit.pooled)?.nodes().len(), 2);
        Ok(())
    }

    #[test]
    fn separate_unequal_and_unobserved_slots_from_the_probability_of_a_fall() -> Result<()> {
        let good = |p| Branch::new(p, 0, -1.);
        let fall = |p| Branch::new(p, 0, -100.);
        let s = [good(0.75), fall(0.25)];
        let ab = [good(0.375), fall(0.5), good(0.125)];
        let e = split(&merge(&s)?, &ab)?;
        assert_eq!(e, [good(0.375), fall(0.25), good(0.375)]);
        assert_eq!(merge(&e)?, s);
        assert_eq!(
            split(&merge(&ab)?, &ab)?,
            [good(0.25), fall(0.5), good(0.25)]
        );
        assert!(split(&s, &[good(0.5), good(0.25), good(0.25)]).is_err());
        assert!(merge(&[good(0.1), good(0.9)]).is_err());
        Ok(())
    }

    #[test]
    fn equal_terminal_values_and_discounted_returns_do_not_make_identical_events() -> Result<()> {
        let end = Branch::new(0.25, 1, 3.);
        let mut early = end;
        early.discount = 0.5;
        let distinct = Branch::new(0.25, 2, 3.);
        let task = Mdp::new(
            0,
            vec![
                vec![vec![end, early, distinct, end]],
                vec![vec![]],
                vec![vec![]],
            ],
        )?;
        let merged = represent(&task, None)?;
        assert_eq!(
            row(&merged, 0, 0)?,
            [Branch::new(0.5, 1, 3.), early, distinct]
        );
        assert_eq!(row(&task.coalesced(), 0, 0)?.len(), 1);
        Ok(())
    }

    #[test]
    fn binary_payment_updates_never_create_a_duplicate_distribution() -> Result<()> {
        // The two fitted payment means can differ even though both layouts are deterministic.
        let (scenario, a, b) = sample(Task::Contracts, 8_980_079)?;
        let fit = Fit::new(&scenario, &a, &b, 2.487_458_910_958_645_6)?;
        let (restored, _, _) = support::restore(Task::Contracts, &fit.pooled, &a, &b)?;
        let s = scenario.model(&restored)?;
        let left = run(&fit, &s, &s)?;
        let right = run(&fit, &fit.pooled, &fit.pooled)?;
        assert_eq!(left.stats.duplicates + right.stats.duplicates, 0);
        for (x, y) in left
            .policies
            .iter()
            .flatten()
            .zip(right.policies.iter().flatten())
        {
            assert_eq!((x.policy[0], y.policy[0]), (Some(2), Some(7)));
        }
        Ok(())
    }

    const LAKE: f64 = 1.184_797_606_342_615;
    const CLIFF: f64 = 1.423_262_749_100_071_8;

    // Retrospective witnesses. Neither calibration nor selection uses these scores.
    #[test]
    fn equalizing_the_same_lake_slots_can_hurt_without_changing_work() -> Result<()> {
        let (scenario, a, b) = sample(Task::Lake, 9_011_118)?;
        let fit = Fit::new(&scenario, &a, &b, LAKE)?;
        let table = run(&fit, &fit.pooled, &fit.pooled)?;
        let [[_, n], [_, u], [_, e], [_, m]] = table.policies;
        assert_eq!(table.stats.unequal, 4);
        assert_eq!(n.work, u.work);
        assert_eq!(n.changes(&u), 1);
        assert_eq!((n.policy[0], u.policy[0]), (Some(2), Some(3)));
        assert!(n.score(&scenario.task)? - u.score(&scenario.task)? > 0.03);
        assert_eq!(u, e);
        assert_eq!(n, m);
        Ok(())
    }

    #[test]
    fn merging_the_same_law_can_improve_or_degrade_the_long_policy() -> Result<()> {
        for (task, seed, trust, state, before, after, improves) in [
            (Task::Lake, 9_010_090, LAKE, 0, 3, 1, true),
            (Task::Lake, 9_010_095, LAKE, 4, 0, 1, false),
            (Task::Cliff, 9_010_221, CLIFF, 23, 1, 3, false),
        ] {
            let (scenario, a, b) = sample(task, seed)?;
            let fit = Fit::new(&scenario, &a, &b, trust)?;
            let table = run(&fit, &fit.pooled, &fit.pooled)?;
            let [[_, n], _, [_, e], [_, m]] = table.policies;
            assert_eq!(table.stats.collapsed, 0);
            assert_eq!(n.policy, e.policy);
            assert_eq!(n.changes(&m), 1);
            assert_eq!(n.policy[state], Some(before));
            assert_eq!(m.policy[state], Some(after));
            let gain = m.score(&scenario.task)? - n.score(&scenario.task)?;
            assert!(if improves { gain > 0. } else { gain < 0. });
        }
        Ok(())
    }

    #[test]
    fn adding_a_historical_slot_changes_work_with_the_same_policy() -> Result<()> {
        for (task, seed, trust, rows) in [
            (Task::Lake, 8_980_027, LAKE, (1175, 1176)),
            (Task::Cliff, 8_981_100, CLIFF, (4699, 4698)),
        ] {
            let (scenario, a, b) = sample(task, seed)?;
            let fit = Fit::new(&scenario, &a, &b, trust)?;
            let (restored, _, _) = support::restore(task, &fit.pooled, &a, &b)?;
            let s = scenario.model(&restored)?;
            let table = run(&fit, &s, &fit.pooled)?;
            let [_, [_, u], [_, e], _] = table.policies;
            assert_eq!(table.stats.extra, 1);
            assert_eq!(u.policy, e.policy);
            assert_eq!((u.work.recurrent_rows, e.work.recurrent_rows), rows);
        }
        Ok(())
    }
}
