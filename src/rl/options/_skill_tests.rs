use super::*;
use crate::rl::Transition;
use std::collections::BTreeSet;
use std::convert::Infallible;

mod _outcomes;

fn sample(steps: &[(usize, usize)], end: usize, gain: f64) -> Demonstration<usize> {
    Demonstration {
        steps: steps.to_vec(),
        end,
        gain,
    }
}

fn straight(s: usize) -> Discrete<usize, usize> {
    Discrete::new(s, [0, 1])
}

fn bound() -> NonZeroUsize {
    NonZeroUsize::new(8).unwrap()
}

#[test]
fn fit_scores_search_trajectories_and_rejects_resets_or_illegal_labels() {
    let mut rows = [0, 1, 2].map(|s| Transition {
        observation: straight(s),
        action: 1,
        info: (),
        next: Step {
            discount: 0.5,
            ..Step::new(straight(s + 1), 2.)
        },
    });
    let score = |rows: &[_]| Demonstration::from_rows(rows, 0.5, 1., 4.);
    assert_eq!(
        score(&rows).unwrap(),
        sample(
            &[(0, 1), (1, 1), (2, 1)],
            3,
            1. + 0.25 * (2. + 0.25 * (2. + 1.))
        )
    );
    if let Some(tail) = rows.last_mut() {
        tail.next.end = End::Truncated;
    }
    let value = score(&rows).unwrap().gain;
    if let Some(tail) = rows.last_mut() {
        tail.next.end = End::Terminated;
    }
    let terminal = Demonstration::from_rows(&rows, 0.5, 1., f64::NAN).unwrap();
    assert_eq!(terminal.gain, value - 0.25f64.powi(3) * 4.);
    if let Some(head) = rows.first_mut() {
        head.next.end = End::Truncated;
    }
    assert_eq!(score(&rows), Err(Invalid::Path));
    if let Some(head) = rows.first_mut() {
        head.next.end = End::Continuing;
        head.action = 7;
    }
    assert_eq!(score(&rows), Err(Invalid::Path));
    if let Some(head) = rows.first_mut() {
        head.action = 0;
        head.next.observation.state = 99;
    }
    assert_eq!(score(&rows), Err(Invalid::Path));
    assert_eq!(score(&[]), Err(Invalid::Path));
}

#[test]
fn the_observed_successor_must_allow_the_next_demonstrated_action() {
    let score = |key, arrival: Vec<usize>, decision: Vec<usize>| {
        let rows = [
            Transition {
                observation: straight(0),
                action: 0,
                info: (),
                next: Step::new(Discrete::new(key, arrival), 0.),
            },
            Transition {
                observation: Discrete::new(key, decision),
                action: 1,
                info: (),
                next: Step::terminal(Discrete::new(2, []), 1.),
            },
        ];
        Demonstration::from_rows(&rows, 0.5, 0., 0.)
    };
    // The same key can reappear with different legal actions. A later
    // decision mask alone cannot authorize the next command.
    for key in [0, 1] {
        assert_eq!(score(key, vec![0], vec![1]), Err(Invalid::Path));
        assert_eq!(score(key, vec![], vec![0, 1]), Err(Invalid::Path));
        assert_eq!(score(key, vec![0, 1], vec![0]), Err(Invalid::Path));
    }
    let ordered = score(1, vec![0, 1], vec![0, 1]).unwrap();
    let reordered = score(1, vec![1, 0], vec![0, 1]).unwrap();
    let masked = score(1, vec![0, 1], vec![1]).unwrap();
    assert_eq!(ordered, reordered);
    assert_eq!(ordered, masked);
    let skills = Skills::discover(&[reordered, masked], [2]).unwrap();
    assert_eq!(
        skills.entries().first().unwrap().starts,
        BTreeSet::from([0])
    );
}

#[test]
fn converging_paths_teach_a_shared_subgoal_then_a_second_skill() {
    let paths = [
        sample(&[(0, 0), (1, 0), (2, 0), (3, 0)], 4, 3.),
        sample(&[(10, 1), (11, 1), (2, 0), (3, 0)], 4, 2.),
        sample(&[(0, 1), (1, 0), (2, 0), (3, 0)], 4, -1.),
    ];
    let mut skills = Skills::discover(&paths, 2..8).unwrap();
    assert_eq!(skills.entries().len(), 2);
    let first = skills.entries().first().unwrap();
    assert_eq!(first.goals, BTreeSet::from([2]));
    assert_eq!(first.starts, BTreeSet::from([0, 10]));
    assert_eq!(first.policy.get(&0), Some(&0));
    assert_eq!(skills.compose(5, &3, &2), Err(Invalid::Incompatible));
    skills.compose(4, &2, &3).unwrap();
    let mut options = Options::new(skills, 0.5, bound()).unwrap();
    assert_eq!(options.menu(straight(0)).unwrap().actions, [0, 1, 2, 4]);
    assert_eq!(options.menu(straight(1)).unwrap().actions, [0, 1]);
    assert_eq!(options.menu(straight(2)).unwrap().actions, [0, 1, 3]);
    assert_eq!(options.menu(straight(4)).unwrap().actions, [0, 1]);
    assert_eq!(options.menu(Discrete::new(0, [1])).unwrap().actions, [1]);
    let dynamics = |s: &Discrete<usize, usize>, a: &usize| {
        let next = match (s.state, *a) {
            (10, 1) => 11,
            (11, 1) => 2,
            (0..=3, 0) => s.state + 1,
            _ => 99,
        };
        Ok::<_, Infallible>(Step::new(straight(next), 1.))
    };
    for start in [0, 10] {
        let a = options
            .run(Input::new(straight(start), 2, 7), dynamics)
            .unwrap();
        let b = options
            .run(Input::new(a.next.observation.clone(), 3, 7), dynamics)
            .unwrap();
        let both = options
            .run(Input::new(straight(start), 4, 7), dynamics)
            .unwrap();
        assert_eq!(both.next.observation.state, 4);
        assert_eq!(both.info.duration.get(), 4);
        assert_eq!(both.info.stop, Stop::Finished);
        assert_eq!(
            both.next.backup(0.5),
            a.next.backup(0.5).then(b.next.backup(0.5))
        );
    }
}

#[test]
fn compatible_stochastic_destinations_merge_and_fresh_validation_retires_skills() {
    let paths = [3, 4, 3, 4].map(|end| sample(&[(0, 0), (1, 0)], end, 1.));
    let skills = Skills::discover(&paths, 2..5).unwrap();
    assert_eq!(skills.entries().len(), 1);
    assert_eq!(
        skills.entries().first().unwrap().goals,
        BTreeSet::from([3, 4])
    );
    assert_eq!(
        skills.validated(|_| Ok::<_, Invalid>([f64::NAN])),
        Err(Invalid::Return(returns::Error::NonFinite))
    );
    let keep = skills.validated(|_| Ok::<_, Invalid>([2., -1.])).unwrap();
    assert_eq!(skills, keep);
    let tied = skills.validated(|_| Ok::<_, Invalid>([1., -1.])).unwrap();
    assert!(tied.entries().is_empty());
    assert!(
        skills
            .validated(|_| Ok::<_, Invalid>([]))
            .unwrap()
            .entries()
            .is_empty()
    );
}

#[test]
fn repeated_visits_alone_do_not_create_options_and_capacity_favors_better_paths() {
    let looped = sample(&[(0, 0), (1, 0), (0, 0), (1, 0)], 2, 1.);
    assert!(
        Skills::discover(&[looped], 2..4)
            .unwrap()
            .entries()
            .is_empty()
    );
    let low = sample(&[(0, 0), (1, 0)], 2, 1.);
    let high = sample(&[(0, 1), (3, 0)], 4, 3.);
    let mut paths = vec![low.clone(), low, high.clone(), high];
    let skills = Skills::discover(&paths, 2..3).unwrap();
    assert_eq!(skills.entries().len(), 1);
    assert_eq!(skills.entries().first().unwrap().goals, BTreeSet::from([4]));
    assert_eq!(Skills::discover(&paths, [0]), Err(Invalid::Collision));
    assert_eq!(Skills::discover(&paths, [2, 2]), Err(Invalid::Collision));
    assert_eq!(Skills::discover(&paths, 2..5).unwrap().entries().len(), 2);
    paths.push(sample(&[(0, 1), (3, 0)], 4, -7.));
    let refit = Skills::discover(&paths, 2..5).unwrap();
    assert_eq!(refit.entries().len(), 1);
    assert_eq!(refit.entries().first().unwrap().goals, BTreeSet::from([2]));
    paths.push(sample(&[(0, 1), (3, 0)], 4, f64::NAN));
    assert_eq!(
        Skills::discover(&paths, [2]),
        Err(Invalid::Return(returns::Error::NonFinite))
    );
}

#[test]
fn transfer_learns_where_to_start_and_where_to_give_control_back() {
    let path = sample(&[(0, 0), (1, 0), (2, 0), (3, 0), (4, 0)], 5, 1.);
    let source = Skills::discover(&[path.clone(), path], [2]).unwrap();
    assert_eq!(
        source.refined(|_, _, _| Ok::<_, Invalid>([f64::INFINITY])),
        Err(Invalid::Return(returns::Error::NonFinite))
    );
    let skills = source
        .refined(|_, key, _| {
            Ok::<_, Invalid>(match key {
                0 => vec![1.],
                1 => vec![2., -1.],
                2 => vec![1., -1.],
                3 => vec![-1.],
                _ => vec![],
            })
        })
        .unwrap();
    let skill = skills.entries().first().unwrap();
    assert_eq!(skill.starts, BTreeSet::from([0, 1]));
    assert_eq!(skill.goals, BTreeSet::from([5]));
    // Missing evidence for key four also removes its command.
    assert_eq!(skill.policy.keys().copied().collect::<Vec<_>>(), [0, 1]);
    let mut options = Options::new(skills, 0.5, bound()).unwrap();
    let step = |s: &Discrete<usize, usize>, _: &usize| {
        Ok::<_, Infallible>(Step::new(straight(s.state + 1), 2.))
    };
    let edge = options.run(Input::new(straight(0), 2, 4), step).unwrap();
    assert_eq!(edge.info.stop, Stop::Finished);
    assert_eq!(edge.info.duration.get(), 2);
    assert_eq!(edge.next.end, End::Continuing);
    assert_eq!(edge.next.backup(0.5).apply(4.), 4.);
    assert_eq!(options.menu(edge.next.observation).unwrap(), straight(2));
    assert!(
        source
            .refined(|_, _, _| Ok::<_, Invalid>([]))
            .unwrap()
            .entries()
            .is_empty()
    );
    assert_eq!(source.entries().first().unwrap().starts.len(), 4);
}

#[test]
fn rejected_primitive_labels_and_retired_options_cannot_alias_a_composite() {
    let mut library = Skills::discover(
        &[
            sample(&[(0, 0), (1, 0), (2, 0), (3, 0)], 4, 1.),
            sample(&[(10, 1), (11, 1), (2, 0), (3, 0)], 4, 1.),
            sample(&[(9, 8)], 99, -1.),
        ],
        2..4,
    )
    .unwrap();
    assert_eq!(library.compose(8, &2, &3), Err(Invalid::Collision));
    library.compose(4, &2, &3).unwrap();
    let mut library = library
        .validated(|skill| Ok::<_, Invalid>([if skill.id == 4 { -1. } else { 1. }]))
        .unwrap();
    assert_eq!(library.entries().len(), 2);
    assert_eq!(library.compose(4, &2, &3), Err(Invalid::Collision));
    library.compose(5, &2, &3).unwrap();
}

#[test]
fn locally_tied_demonstrations_cannot_create_a_closed_cycle() {
    let paths = [
        sample(&[(0, 0), (1, 1)], 2, 1.),
        sample(&[(1, 0), (0, 1)], 2, 1.),
    ];
    // Both locally selected actions would be zero. Neither leads to the goal.
    for order in [paths.clone(), [paths[1].clone(), paths[0].clone()]] {
        assert!(Skills::discover(&order, [2]).unwrap().entries().is_empty());
    }
    // The same goal also has two independent successful paths. Only their starts survive.
    let good = sample(&[(3, 0), (4, 0)], 2, 1.);
    let mut evidence = paths.to_vec();
    evidence.extend([good.clone(), good]);
    let library = Skills::discover(&evidence, [2]).unwrap();
    let skill = library.entries().first().unwrap();
    assert_eq!(skill.starts, BTreeSet::from([3]));
    assert_eq!(skill.policy.keys().copied().collect::<Vec<_>>(), [3, 4]);
}

#[test]
fn validation_compares_the_actual_snapshot_separately_for_each_target() {
    let learn = |a| {
        let p = sample(&[(0, a), (1, a)], 2, 1.);
        Skills::discover(&[p.clone(), p], [4]).unwrap()
    };
    let left = learn(0);
    let right = learn(1);
    let filter = |library: &Skills<usize>, target| {
        library
            .validated(|skill| {
                assert_eq!(skill.id, 4);
                let gain = if skill.policy.get(&0) == Some(&target) {
                    5.
                } else {
                    -1.
                };
                Ok::<_, Invalid>([gain])
            })
            .unwrap()
    };
    assert_eq!(filter(&left, 0), left);
    assert!(filter(&left, 1).entries().is_empty());
    assert!(filter(&right, 0).entries().is_empty());
    assert_eq!(filter(&right, 1), right);
    assert_eq!(
        left.validated(|_| Err::<[f64; 1], _>(Invalid::Path)),
        Err(Invalid::Path)
    );
    assert_eq!(filter(&left, 0), left);
}

#[test]
fn order_independent_gains_drive_discovery_voting_capacity_and_retirement() {
    let large = 1e16;
    let route = |gain| sample(&[(0, 0), (1, 1)], 2, gain);
    let reference = Skills::discover(&[route(1.), route(1.)], [3]).unwrap();
    assert_eq!(reference.entries().len(), 1);
    for gains in [
        [large, 1., -large],
        [large, -large, 1.],
        [1., large, -large],
        [1., -large, large],
        [-large, large, 1.],
        [-large, 1., large],
    ] {
        let paths = gains.map(route);
        assert_eq!(Skills::discover(&paths, [3]).unwrap(), reference);
        assert_eq!(
            reference
                .refined(|_, _, _| Ok::<_, Invalid>(gains))
                .unwrap(),
            reference
        );
        assert_eq!(
            reference.validated(|_| Ok::<_, Invalid>(gains)).unwrap(),
            reference
        );

        // The mean of the three votes for action zero is one third. Neither a new action nor a new skill scoring one half can lose to it.
        let mut votes = paths.to_vec();
        votes.push(sample(&[(0, 1), (1, 1)], 2, 0.5));
        let elected = Skills::discover(&votes, [3]).unwrap();
        assert_eq!(elected.entries().first().unwrap().policy.get(&0), Some(&1));
        let mut candidates = paths.to_vec();
        candidates.extend([0, 1].map(|_| sample(&[(10, 0), (11, 1)], 12, 0.5)));
        let winner = Skills::discover(&candidates, [3]).unwrap();
        assert_eq!(
            winner.entries().first().unwrap().goals,
            BTreeSet::from([12])
        );
    }
    let tied = [1., large, -1., -large];
    assert!(
        reference
            .validated(|_| Ok::<_, Invalid>(tied))
            .unwrap()
            .entries()
            .is_empty()
    );
    assert!(
        Skills::discover(&tied.map(route), [3])
            .unwrap()
            .entries()
            .is_empty()
    );
}

#[test]
fn waiting_on_a_key_neither_establishes_a_subgoal_nor_votes_for_entering_it() {
    let route = sample(&[(0, 0), (1, 1), (2, 1), (3, 0)], 4, 1.);
    let mut paths = vec![route.clone(), route];
    let reference = Skills::discover(&paths, 2..6).unwrap();
    assert_eq!(reference.entries().len(), 1);
    paths.push(sample(&[(2, 0)], 2, 10.));
    assert_eq!(Skills::discover(&paths, 2..6).unwrap(), reference);
    paths.push(sample(&[(4, 1)], 4, -10.));
    assert_eq!(Skills::discover(&paths, 2..6).unwrap(), reference);
    // A later real arrival after waiting must still contribute its negative evidence.
    paths.push(sample(
        &[(4, 1), (4, 0), (0, 0), (1, 1), (2, 1), (3, 0)],
        4,
        -3.,
    ));
    assert!(Skills::discover(&paths, 2..6).unwrap().entries().is_empty());
}

#[test]
fn a_lower_ranked_bridge_preserves_all_compatible_routes_in_one_slot() {
    let left = sample(&[(0, 0), (1, 1)], 10, 4.);
    let right = sample(&[(2, 0), (3, 1)], 11, 3.);
    let conflict = sample(&[(2, 1), (6, 1)], 13, 1.);
    let mut paths = [
        left.clone(),
        left,
        right.clone(),
        right,
        sample(&[(0, 0), (4, 1)], 12, 2.),
        sample(&[(2, 0), (5, 1)], 12, 2.),
        conflict.clone(),
        conflict,
    ];
    let library = Skills::discover(&paths, 7..11).unwrap();
    assert_eq!(library.entries().len(), 2);
    let combined = library.entries().first().unwrap();
    let separate = library.entries().last().unwrap();
    assert_eq!(combined.goals, BTreeSet::from([10, 11, 12]));
    assert_eq!(combined.starts, BTreeSet::from([0, 2]));
    assert_eq!(combined.policy.get(&2), Some(&0));
    assert_eq!(separate.goals, BTreeSet::from([13]));
    assert_eq!(separate.policy.get(&2), Some(&1));
    paths.reverse();
    assert_eq!(Skills::discover(&paths, [7, 8, 8]).unwrap(), library);
    let one = Skills::discover(&paths, [7]).unwrap();
    assert_eq!(one.entries(), std::slice::from_ref(combined));
    let mut options = Options::new(one, 0.5, bound()).unwrap();
    for (via, end) in [(3, 11), (5, 12)] {
        let result = options
            .run(Input::new(straight(2), 7, 42), |s, a| {
                let dest = match (s.state, *a) {
                    (2, 0) => via,
                    (key, 1) if key == via => end,
                    _ => return Err("unexpected command"),
                };
                Ok(Step::new(straight(dest), 1.))
            })
            .unwrap();
        assert_eq!(result.info.duration.get(), 2);
        assert_eq!(result.next.observation.state, end);
    }
}

#[test]
fn sharing_a_start_cannot_turn_a_goal_into_a_continuation_in_either_score_order() {
    for (first, second) in [(2., 1.), (1., 2.)] {
        let short = sample(&[(0, 0), (1, 1)], 10, first);
        let paths = [
            short.clone(),
            short,
            sample(&[(0, 0), (2, 1)], 11, second),
            sample(&[(10, 0), (3, 1)], 11, second),
        ];
        let library = Skills::discover(&paths, 4..8).unwrap();
        assert_eq!(library.entries().len(), 2);
        for entry in library.entries() {
            assert!(entry.starts.contains(&0));
            assert_ne!(entry.policy.contains_key(&10), entry.goals.contains(&10));
        }
    }
}

#[test]
fn scarce_slots_clone_only_retained_state_keys() {
    thread_local! { static CLONES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) }; }
    #[derive(Debug, PartialEq, Eq, PartialOrd, Ord)]
    struct Key(usize);
    impl Clone for Key {
        fn clone(&self) -> Self {
            CLONES.with(|n| n.set(n.get() + 1));
            Self(self.0)
        }
    }
    let paths = (0..256)
        .map(|i| {
            let base = 3 * (i / 2);
            Demonstration {
                steps: vec![(Key(base), 0), (Key(base + 1), 1)],
                end: Key(base + 2),
                gain: 1.,
            }
        })
        .collect::<Vec<_>>();
    let library = Skills::discover(&paths, [2]).unwrap();
    assert_eq!(library.entries().len(), 1);
    assert!(library.entries().first().unwrap().goals.contains(&Key(2)));
    // One start, two policy keys and one goal. The other 127 candidates stay borrowed.
    assert_eq!(CLONES.with(std::cell::Cell::get), 4);
}
