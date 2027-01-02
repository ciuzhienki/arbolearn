use super::*;

use crate::rl::{BatchInput, Decision};
use crate::rng::Rng;
type View = Discrete<usize, char>;

#[derive(Default)]
struct Teacher {
    calls: Vec<Vec<usize>>,
    failure: usize,
}
impl BatchPolicy<View> for Teacher {
    type Action = char;
    type Info = TrainingTargets<char>;
    type Error = &'static str;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<char, Self::Info>>, Self::Error> {
        self.calls
            .push(inputs.iter().map(|i| i.observation().state).collect());
        let mut rows = vec![];
        for input in inputs.iter_mut() {
            let (obs, rng) = input.parts();
            assert_eq!(rng.next_u64(), Rng::new(187).next_u64());
            rows.push(Decision {
                action: 'b',
                info: TrainingTargets {
                    policy: vec![('a', 0.5), ('b', 0.25), ('a', 0.25), ('z', 0.)],
                    value: Some(obs.state as f64),
                },
            });
        }
        match self.failure {
            1 => return Err("failed"),
            2 => inputs.reverse(),
            3 => rows.truncate(1),
            4 => rows[1].info.policy[0].0 = 'x',
            5 => rows[1].info.policy[1].1 = 0.,
            6 => rows[1].info.value = None,
            7 => rows[1].info.value = Some(f64::NAN),
            _ => {}
        }
        Ok(rows)
    }
}

#[test]
fn queries_share_a_batch_and_seed_and_combine_repeated_proposals_without_using_the_draw() {
    let mut teacher = Nested::new(Teacher::default(), 187);
    let a = View::new(2, ['a', 'c', 'b']);
    let b = View::new(5, ['b', 'a']);
    let mut rows = [
        Leaf {
            observation: &a,
            player: 0,
            priors: &mut [f64::NAN; 3],
            value: None,
        },
        Leaf {
            observation: &b,
            player: 0,
            priors: &mut [f64::NAN; 2],
            value: None,
        },
    ];
    for (i, cause) in [
        ScoreError::Evaluation(BatchError::Policy("failed")),
        ScoreError::Evaluation(BatchError::Order),
        ScoreError::Evaluation(BatchError::Count {
            expected: 2,
            received: 1,
        }),
        ScoreError::Misaligned { row: 1 },
        ScoreError::Invalid { row: 1 },
        ScoreError::Invalid { row: 1 },
        ScoreError::Invalid { row: 1 },
    ]
    .into_iter()
    .enumerate()
    {
        teacher.policy.failure = i + 1;
        assert_eq!(teacher.evaluate_leaves(&mut rows), Err(cause));
        assert_eq!(teacher.evaluate_leaf_costs(&mut rows), Err(cause));
    }
    teacher.policy.failure = 0;
    teacher.policy.calls.clear();
    teacher.evaluate_leaves(&mut []).unwrap();
    assert!(teacher.evaluate_leaf_costs(&mut []).unwrap().is_empty());
    teacher.evaluate_leaves(&mut rows).unwrap();
    assert_eq!(teacher.policy.calls, [[2, 5]]);
    assert_eq!(rows[0].value, Some(2.));
    assert_eq!(rows[0].priors, [0.75, 0., 0.25]);
    assert_eq!(rows[1].value, Some(5.));
    assert_eq!(rows[1].priors, [0.25, 0.75]);
    rows[1].priors = &mut [];
    assert_eq!(
        teacher.evaluate_leaves(&mut rows),
        Err(ScoreError::Misaligned { row: 1 })
    );
}

#[test]
fn nested_search_performs_an_exact_two_step_backup_with_a_live_mask() {
    use crate::rl::{
        Step,
        planning::{Deterministic, OneStep, Planner, PriorScope, ScoreUse, Scored},
    };
    use crate::{root::Rule, search::Noise};

    // The outer model excludes action 2 at the successor even though the inner simulator can score it at 100. Live actions arrive in reverse order.
    let outer = Deterministic::new(
        0.5,
        |_: &i32, a: u8| {
            Ok::<_, ()>(if a == 0 {
                Step::terminal(Discrete::new(2, []), 4.)
            } else {
                Step::new(Discrete::new(1, [1, 0]), 2.)
            })
        },
        |_| -10.,
    )
    .unwrap();
    let inner = Deterministic::new(
        0.5,
        |s: &i32, a: u8| {
            assert_eq!(*s, 1);
            Ok::<_, ()>(Step::terminal(
                Discrete::new(2, []),
                [6., 1., 100.][usize::from(a)],
            ))
        },
        |_| 0.,
    )
    .unwrap();
    let mut planner = Planner::new(inner, 8).with_rule(Rule::GREEDY);
    planner.spec.noise = Noise::Zero;
    let mut composed = Scored::new(outer, Nested::new(planner.recurrent(), 42), ScoreUse::Both);
    composed.scope = PriorScope::Interior;
    let root = Discrete::new(0, [0, 1]);
    let rows = OneStep::new(&mut composed).values(&[&root, &root]).unwrap();
    assert_eq!(rows[0].values, [(0, 4.), (1, 5.)]);
    assert_eq!(rows[1], rows[0]);
}
