use super::*;
use crate::rl::planning::Planner;
use crate::rl::{Env, Policy, Runner, reanalyze};
use crate::rng::Rng;
use crate::search::Noise;

type View = Discrete<String, u8>;

fn step(state: &str, action: u8) -> Result<Step<View>, &'static str> {
    match (state, action) {
        ("start", 0) => Ok(Step::terminal(Discrete::new("stop".to_owned(), []), 2.0)),
        ("start", 1) => Ok(Step::new(Discrete::new("middle".to_owned(), [3]), 1.0)),
        ("middle", 3) => Ok(Step {
            observation: Discrete::new("cut".to_owned(), [4]),
            reward: 2.0,
            discount: 0.25,
            end: End::Truncated,
        }),
        _ => Err("unavailable move"),
    }
}

fn value(obs: &View) -> f64 {
    match obs.state.as_str() {
        "start" => 0.0,
        "middle" => 4.0,
        "cut" => 16.0,
        _ => panic!("no bootstrap on termination"),
    }
}

struct Walk(String);

impl Env for Walk {
    type Observation = View;
    type Action = u8;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, _: &mut Rng) -> Result<View, Self::Error> {
        self.0 = "start".to_owned();
        Ok(Discrete::new(self.0.clone(), [0, 1]))
    }

    fn step(&mut self, action: &u8, _: &mut Rng) -> Result<Step<View>, Self::Error> {
        let next = step(&self.0, *action)?;
        self.0.clone_from(&next.observation.state);
        Ok(next)
    }
}

#[test]
fn the_real_walk_and_simulations_share_rules_but_advance_independently() {
    let model = Deterministic::new(0.5, |s: &String, a| step(s, a), value).unwrap();
    let mut planner = Planner::new(model, 32);
    planner.spec.noise = Noise::Zero;
    let mut runner = Runner::new(Walk(String::new()), 71);
    let first = runner.step(&mut planner.recurrent()).unwrap();
    assert_eq!(first.action, 1);
    assert_eq!(first.next.reward, 1.0);
    assert_eq!(first.next.end, End::Continuing);
    // The default single-action shortcut returns the original estimate.
    let forced = Discrete::new("start".to_owned(), [0]);
    let shortcut = planner.recurrent().act(&forced, &mut Rng::new(7)).unwrap();
    assert_eq!(shortcut.info.value, Some(0.0));
    planner.config.search_single_action = true;
    let roots = [
        forced,
        Discrete::new("start".to_owned(), [1]),
        first.next.observation.clone(),
    ];
    let labels = reanalyze(&mut planner.recurrent(), roots.iter().map(|obs| (7, obs))).unwrap();
    for ((action, value), label) in [(0, 2.0), (1, 3.0), (3, 4.0)].into_iter().zip(labels) {
        assert_eq!(label.action, action);
        assert_eq!(label.info.policy, [(action, 1.0)]);
        assert_eq!(label.info.value, Some(value));
    }
    assert_eq!(runner.elapsed(), 1);
    let second = runner.step(&mut planner.recurrent()).unwrap();
    assert_eq!(second.action, 3);
    assert_eq!(second.next.end, End::Truncated);
    assert_eq!(second.next.discount, 0.25);
    assert_eq!(second.next.reward, 2.0);
}

#[test]
fn a_rejected_simulation_fails_the_batch_and_exposes_the_cause_until_retry() {
    let model = Deterministic::new(0.5, |s: &String, a| step(s, a), value).unwrap();
    let mut planner = Planner::new(model, 8);
    planner.config.search_single_action = true;
    let ok = Discrete::new("start".to_owned(), [1]);
    let bad = Discrete::new("start".to_owned(), [2]);
    assert!(matches!(
        reanalyze(&mut planner.recurrent(), [(1, &ok), (2, &bad)]),
        Err(crate::rl::BatchError::Policy(PlanError::Model))
    ));
    assert_eq!(planner.evaluator.last_error(), Some(&"unavailable move"));
    let decision = planner.recurrent().act(&ok, &mut Rng::new(1)).unwrap();
    assert_eq!(decision.action, 1);
    assert_eq!(planner.evaluator.last_error(), None);
}

#[test]
fn neither_a_small_gamma_nor_termination_can_hide_an_invalid_task_discount() {
    for discount in [-0.1, 1.01, f64::NAN] {
        assert!(matches!(
            Deterministic::new(discount, |s: &String, a| step(s, a), value),
            Err(PlanError::Search(Error::InvalidDiscount))
        ));
        for action in [0, 1] {
            let model = Deterministic::new(
                0.0,
                |s: &String, a| step(s, a).map(|next| Step { discount, ..next }),
                value,
            )
            .unwrap();
            let root = Discrete::new("start".to_owned(), [action]);
            let mut planner = Planner::new(model, 8);
            planner.config.search_single_action = true;
            assert_eq!(
                planner.recurrent().act(&root, &mut Rng::new(1)),
                Err(PlanError::Search(Error::InvalidDiscount))
            );
        }
    }
}

#[test]
fn a_zero_weight_cutoff_or_invalid_transition_does_not_invoke_the_leaf_estimator() {
    for end in [End::Truncated, End::Continuing] {
        for (gamma, discount, reward, error) in [
            (1.0, 0.0, 3.0, None),
            (0.0, 0.8, 3.0, None),
            (0.5, 2.0, 3.0, Some(Error::InvalidDiscount)),
            (1.0, 0.5, f64::NAN, Some(Error::NonFiniteValue)),
        ] {
            let predict = |_: &u8, _: u8| {
                Ok::<_, ()>(Step {
                    observation: Discrete::new(1, [2]),
                    end,
                    reward,
                    discount,
                })
            };
            let model = Deterministic::new(gamma, predict, |obs| {
                assert_eq!(obs.state, 0, "only the root has a usable estimate");
                0.0
            })
            .unwrap();
            let mut planner = Planner::new(model, 4);
            let choice = planner
                .recurrent()
                .act(&Discrete::new(0, [1, 2]), &mut Rng::new(0));
            match error {
                Some(error) => assert_eq!(choice.unwrap_err(), PlanError::Search(error)),
                None => assert_eq!(choice.unwrap().info.value, Some(reward)),
            }
        }
    }
}

#[test]
fn a_cached_terminal_cannot_take_an_extra_visit_at_the_model_ceiling() {
    use crate::search::{Spill, StopReason};

    let mut planner = Planner::new(
        Deterministic::new(0.5, |s: &String, a| step(s, a), value).unwrap(),
        128,
    );
    planner.spec.noise = Noise::Zero;
    planner.config.spill = Spill::Root;
    // The root and one prediction for each action exhaust storage. The next visit would expand the better action. At equal counts a terminal sibling must not win just by appearing first in a packet.
    planner.config.node_limit = Some(3);
    let roots = [[0, 1], [1, 0]].map(|actions| Discrete::new("start".to_owned(), actions));
    for packet in [1, 2, 4] {
        planner.packet = packet;
        for limit in [1, 4] {
            planner.batch_limit = std::num::NonZeroUsize::new(limit);
            let inputs = roots.iter().map(|root| (7, root));
            planner
                .recurrent()
                .inspect(inputs, |_, search| {
                    assert_eq!(search.stop_reason(), Some(StopReason::NodeLimit));
                    assert_eq!(search.node_count(), 3);
                    assert_eq!(search.action_visits(0), Some((1, 1)), "packet {packet}");
                    assert_eq!(search.action_visits(1), Some((1, 1)));
                    assert_eq!(search.played_action(), Some(1));
                })
                .unwrap();
        }
    }
}
