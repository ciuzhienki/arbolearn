use super::*;
use crate::rl::control::ValuePolicy;
use crate::rl::{End, Step};

type Row = Transition<Discrete<u8, u8>, u8>;

fn sample() -> Row {
    Transition {
        observation: Discrete::new(0, [5]),
        action: 5,
        info: (),
        next: Step {
            observation: Discrete::new(1, [3, 7, 6]),
            reward: 1.,
            discount: 0.5,
            end: End::Truncated,
        },
    }
}

#[test]
fn replay_residual_uses_the_same_critic_and_cuts_without_writes() {
    let mut row = sample();
    let mut table = QTable::default();
    table.set(0, 5, 0.5).unwrap();
    table.set(1, 7, 3.).unwrap();
    let mut critic = QTable::default();
    critic.set(1, 7, 8.).unwrap();
    let original = table.clone();
    let mut learner = table
        .learner(0.25, 0.5, Rule::Argmax)
        .unwrap()
        .with_critic(&critic);
    // Truncation retains the observed successor and its task discount.
    assert_eq!(learner.td_error(&row), Ok(2.5));
    assert_eq!(*learner.table, original);
    let result = learner.update_one(&row).unwrap();
    assert_eq!(result.target - result.before, 2.5);
    assert_eq!(learner.td_error(&row), Ok(1.875));

    row.next.observation.actions.clear();
    assert_eq!(learner.td_error(&row), Err(Error::NoActions));
    row.next.end = End::Terminated;
    assert_eq!(learner.td_error(&row), Ok(-0.125));
    row.next.end = End::Continuing;
    row.next.discount = 0.;
    assert_eq!(learner.td_error(&row), Ok(-0.125));
    row.next.discount = -1.;
    assert_eq!(learner.td_error(&row), Err(Error::InvalidDiscount));
}

#[test]
fn the_same_two_models_value_live_decisions_and_ordered_double_backups() {
    let mut selector = QTable::default();
    selector.set(1, 3, 1.).unwrap();
    selector.set(1, 7, 1.).unwrap();
    selector.set(1, 9, 1000.).unwrap();
    let mut critic = QTable::new(-8.).unwrap();
    critic.set(1, 3, -4.).unwrap();
    critic.set(1, 7, 12.).unwrap();
    critic.set(1, 9, 3000.).unwrap();
    let snapshot = critic.clone();
    let mut row = sample();
    for reversed in [false, true] {
        if reversed {
            row.next.observation.actions.swap(0, 1);
        }
        for rule in [
            Rule::Argmax,
            Rule::GREEDY,
            Rule::EpsilonGreedy(0.5),
            Rule::Visits,
            Rule::Elite(1),
            Rule::Boltzmann(0.5),
        ] {
            let mut pair = ValuePolicy::new(&selector, rule).with_critic(&critic);
            let labels = pair.targets(&[&row.next.observation]).unwrap();
            let value = labels[0].value.unwrap();
            let mut online = selector.clone();
            let change = online
                .learner(1., 0.5, rule)
                .unwrap()
                .with_critic(&critic)
                .update_one(&row)
                .unwrap();
            assert_eq!(change.target, 1. + 0.25 * value);
            assert_eq!(online.value(&0, &5), change.target);
            if rule.is_greedy() {
                // Wider support changes neither the winner nor the set of ties. The stored action 9 remains masked out.
                let mut wide = row.clone();
                wide.next.observation.actions.extend(10..=127);
                let update = online
                    .learner(1., 0.5, rule)
                    .unwrap()
                    .with_critic(&critic)
                    .update_one(&wide)
                    .unwrap();
                assert_eq!(update.target, change.target);
            }
            if rule == Rule::Argmax {
                assert_eq!(change.target, if reversed { 4. } else { 0. });
            }
            if rule == Rule::GREEDY {
                assert_eq!(change.target, 2.);
            }
        }
    }
    assert_eq!(critic, snapshot);
}

#[test]
fn pending_selector_changes_are_visible_and_a_bad_last_row_rolls_back_the_batch() {
    let mut online = QTable::default();
    let mut critic = QTable::default();
    critic.set(1, 3, -4.).unwrap();
    critic.set(1, 7, 12.).unwrap();
    let row = sample();
    let promoted = Transition {
        observation: row.next.observation.clone(),
        action: 7,
        info: (),
        next: Step::terminal(Discrete::new(9, []), 3.),
    };
    let mut invalid = row.clone();
    invalid.next.observation.actions.push(3);
    let original = online.clone();
    let mut learner = online
        .learner(1., 0.5, Rule::Argmax)
        .unwrap()
        .with_critic(&critic);
    assert_eq!(
        learner.update(&[&row, &promoted, &invalid]),
        Err(Error::DuplicateAction)
    );
    assert_eq!(*learner.table, original);
    let changes = learner.update(&[&row, &promoted, &row]).unwrap();
    assert_eq!(
        changes.iter().map(|c| c.target).collect::<Vec<_>>(),
        [0., 3., 4.]
    );
    assert_eq!(online.value(&0, &5), 4.);
    assert_eq!(online.value(&1, &7), 3.);
    assert_eq!(critic.value(&1, &7), 12.);
}

#[test]
fn invalid_weights_on_losing_actions_still_reject_the_backup() {
    use crate::{rl::control::ActionPrior, root::PriorUpdate};
    let row = sample();
    let mut table = QTable::default();
    table.set(1, 3, 7.).unwrap();
    let obs = &row.next.observation;
    assert_eq!(
        table.expected_value(obs, Rule::EpsilonGreedy(f64::NAN)),
        Err(Error::InvalidRule)
    );
    let frozen = table.clone();
    for scale in [0., 1.] {
        let rule = ActionPrior::new(
            PriorUpdate::new(scale),
            |_: &Discrete<u8, u8>, a: &u8| {
                if *a == 6 { f64::NAN } else { 1. }
            },
        );
        assert_eq!(table.expected_value(obs, rule), Err(Error::InvalidRule));
        let mut learner = table.learner(1., 0.5, rule).unwrap().with_critic(&frozen);
        assert_eq!(learner.update_one(&row), Err(Error::InvalidRule));
        assert_eq!(table, frozen);
    }
}

#[test]
fn validation_depends_on_the_live_successor_and_discount() {
    let mut table = QTable::default();
    let critic = QTable::new(42.).unwrap();
    let mut row = sample();
    let mut learner = table
        .learner(1., 1., Rule::Elite(4))
        .unwrap()
        .with_critic(&critic);
    assert_eq!(learner.update_one(&row), Err(Error::InvalidRule));
    row.next.discount = 0.;
    row.next.observation.actions.clear();
    assert_eq!(learner.update_one(&row).unwrap().target, 1.);
    row.next.discount = f64::INFINITY;
    assert_eq!(learner.update_one(&row), Err(Error::InvalidDiscount));
    assert_eq!(table.value(&0, &5), 1.);
}

#[test]
fn a_restored_priority_draw_retries_at_a_safe_td_rate() {
    use crate::rl::training::{PrioritizedTrainer, ReplayConfig};
    use std::num::NonZeroU64;

    // Seed 3 draws the row with mass 1 out of 10 first.
    let mut replay = PrioritizedTrainer::new(ReplayConfig::offline(2, 1, 1).unwrap(), 3).unwrap();
    replay.push(sample(), NonZeroU64::MIN);
    replay.push(sample(), NonZeroU64::new(9).unwrap());
    let saved = replay.state();
    let mut table = QTable::default();
    let step = |trainer: &mut PrioritizedTrainer<Row>, table: &mut QTable<u8, u8>, rate| {
        trainer.update(|draws, next| {
            assert_eq!((draws[0].index, draws[0].uniform_weight), (0, 5.));
            next.fill(NonZeroU64::new(2).unwrap());
            table
                .learner(rate, 1., Rule::GREEDY)?
                .update_weighted(draws.iter().map(|d| (d.row, d.uniform_weight)))
        })
    };
    let rejected = Err(Error::InvalidLearningRate);
    assert_eq!(step(&mut replay, &mut table, 0.25), rejected);
    assert_eq!(replay.state(), saved);
    let rows = replay.entries().map(|(row, p)| (row.clone(), p));
    let mut restored = PrioritizedTrainer::from_state(replay.state(), rows).unwrap();
    assert_eq!(step(&mut restored, &mut table, 0.25), rejected);
    assert_eq!(restored.state(), saved);
    assert_eq!(table, QTable::default());

    // N * min / total = 2 / 10. The effective rate on this row is one.
    let report = step(&mut restored, &mut table, 0.2).unwrap().unwrap();
    assert_eq!(report.len(), 1);
    assert_eq!(table.value(&0, &5), 1.);
    assert_eq!((restored.completed(), restored.pending()), (1, 0));
    assert_eq!(restored.entries().next().unwrap().1.get(), 2);
}

#[test]
fn weighted_batches_scale_each_step_and_reject_invalid_late_rates_atomically() {
    let row = sample();
    let mut table = QTable::default();
    let mut critic = QTable::default();
    critic.set(1, 3, 4.).unwrap();
    // The fixed critic gives 1 + 0.5 * 0.5 * 4 = 2. Each step
    // sees the preceding update to the same pair.
    let updates = table
        .learner(0.25, 0.5, Rule::Argmax)
        .unwrap()
        .with_critic(&critic)
        .update_weighted([(&row, 2.), (&row, 1.)])
        .unwrap();
    assert_eq!(updates[0].after, 1.);
    assert_eq!(updates[1].before, 1.);
    assert_eq!(updates[1].after, 1.25);
    let mut full = QTable::default();
    assert_eq!(
        updates,
        full.update_weighted_returns([(&row, 2., 2.), (&row, 2., 1.)], 0.25)
            .unwrap()
    );
    let frozen = full.clone();
    for bad in [
        0.,
        -1.,
        4_f64.next_up(),
        f64::NAN,
        f64::INFINITY,
        f64::from_bits(1),
    ] {
        assert_eq!(
            table
                .learner(0.25, 0.5, Rule::Argmax)
                .unwrap()
                .update_weighted([(&row, 1.), (&row, bad)]),
            Err(Error::InvalidLearningRate)
        );
        assert_eq!(
            full.update_weighted_returns([(&row, 9., 1.), (&row, 2., bad)], 0.25),
            Err(Error::InvalidLearningRate)
        );
        assert_eq!(table, frozen);
        assert_eq!(full, frozen);
    }
}
