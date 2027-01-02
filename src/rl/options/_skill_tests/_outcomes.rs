use super::*;

const ROUTE: &[(usize, usize)] = &[(0, 0), (1, 1)];

#[test]
fn a_single_gain_cannot_score_commands_after_a_zero_effective_discount() {
    let mut rows = [0, 1].map(|s| Transition {
        observation: straight(s),
        action: s,
        info: (),
        next: Step::new(straight(s + 1), if s == 0 { 10. } else { -8. }),
    });
    let score =
        |part: &[_], gamma, baseline| Demonstration::from_rows(part, gamma, baseline, f64::NAN);
    for (gamma, discount) in [(0., 1.), (0.5, 0.), (0.5, f64::from_bits(1))] {
        rows[0].next.discount = discount;
        assert_eq!(score(&rows, gamma, 0.), Err(Invalid::Path));
        assert_eq!(
            score(&rows[..1], gamma, 3.).unwrap(),
            sample(&[(0, 0)], 1, 7.)
        );
    }
    // A representable positive continuation, however small, still connects
    // these two decisions. The final time limit keeps its own bootstrap.
    rows[1].next.end = End::Truncated;
    let path = Demonstration::from_rows(&rows, 1., 0., 1.).unwrap();
    assert_eq!(path.steps, ROUTE);
    assert_eq!(path.end, 2);
    assert_eq!(
        Demonstration::from_rows(&rows[1..], 1., 2., 1.)
            .unwrap()
            .gain,
        -9.
    );
}

#[test]
fn a_rare_loss_after_the_same_commands_can_retire_a_route() {
    let mut attempts = vec![sample(ROUTE, 2, 1.); 99];
    assert_eq!(Skills::discover(&attempts, [3]).unwrap().entries().len(), 1);
    attempts.push(sample(ROUTE, 99, -100.));
    for _ in 0..2 {
        assert!(
            Skills::discover(&attempts, [3])
                .unwrap()
                .entries()
                .is_empty()
        );
        attempts.reverse();
    }
}

#[test]
fn the_whole_history_must_match_before_sharing_an_outcome() {
    let good = sample(ROUTE, 2, 1.);
    let paths = [
        good.clone(),
        good,
        sample(&[(0, 0), (1, 0)], 99, -10.),
        sample(&[(0, 0), (10, 1)], 99, -10.),
        sample(&[(10, 0), (0, 0), (1, 1)], 99, -10.),
        sample(&[(0, 0)], 99, -10.),
    ];
    let library = Skills::discover(&paths, [3]).unwrap();
    let skill = library.entries().first().unwrap();
    assert_eq!(skill.starts, BTreeSet::from([0]));
    assert_eq!(skill.goals, BTreeSet::from([2]));
}

#[test]
fn an_alternate_failure_can_change_the_preferred_first_command() {
    let paths = [
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 99, -1.5),
        sample(&[(0, 1), (1, 1)], 2, 0.5),
    ];
    let library = Skills::discover(&paths, [3]).unwrap();
    assert_eq!(library.entries().first().unwrap().policy.get(&0), Some(&1));
}

#[test]
fn same_goal_and_alternate_losses_count_once_while_neutral_attempts_affect_ranking() {
    // Net gain 1/4. Duplicating either loss would wrongly discard the route.
    let mut paths = vec![
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 2, -1.),
        sample(ROUTE, 99, -0.75),
    ];
    let other = sample(&[(10, 1), (11, 1)], 12, 0.055);
    paths.extend([other.clone(), other]);
    let winner = |paths: &[_]| {
        Skills::discover(paths, [3])
            .unwrap()
            .entries()
            .first()
            .unwrap()
            .goals
            .clone()
    };
    assert_eq!(winner(&paths), BTreeSet::from([2]));
    paths.push(sample(ROUTE, 98, 0.));
    assert_eq!(winner(&paths), BTreeSet::from([12]));
}

#[test]
fn a_real_loss_at_another_landmark_does_not_authorize_a_new_start() {
    let other = sample(&[(10, 1), (11, 1)], 3, 1.);
    let paths = [
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 3, -0.5),
        other.clone(),
        other,
    ];
    let library = Skills::discover(&paths, 4..6).unwrap();
    assert_eq!(library.entries().len(), 2);
    let second = library
        .entries()
        .iter()
        .find(|p| p.goals.contains(&3))
        .unwrap();
    assert_eq!(second.starts, BTreeSet::from([10]));
    assert!(!second.policy.contains_key(&0));
    // Score 2 is (1 + 1 - 0.5)/3, score 3 is (1 + 1 - 0.5)/3. A tie favors 2.
    assert_eq!(
        library.entries().first().unwrap().goals,
        BTreeSet::from([2])
    );
}

#[test]
fn multi_goal_votes_retain_trial_counts_for_ranking_and_for_actions() {
    let make = |gain| {
        let other = sample(&[(10, 0), (11, 1)], 2, gain);
        [
            sample(ROUTE, 2, 1.),
            sample(ROUTE, 4, 1.),
            sample(ROUTE, 2, 1.),
            sample(ROUTE, 4, 1.),
            sample(ROUTE, 99, -11.),
            other.clone(),
            other,
        ]
    };
    // Five trials sum to -7. Two more sum to +6. Averaging group means would keep goal 2.
    assert!(
        Skills::discover(&make(3.), [3])
            .unwrap()
            .entries()
            .is_empty()
    );
    let mut paths = make(4.);
    let library = Skills::discover(&paths, 3..6).unwrap();
    assert_eq!(library.entries().len(), 1);
    let skill = library.entries().first().unwrap();
    assert_eq!(skill.goals, BTreeSet::from([2]));
    assert_eq!(skill.starts, BTreeSet::from([10]));
    assert!(!skill.policy.contains_key(&0));
    paths.reverse();
    assert_eq!(Skills::discover(&paths, 3..6).unwrap(), library);
}

#[test]
fn shared_outcomes_cancel_against_other_histories_before_rounding() {
    let large = 2_f64.powi(54);
    let other = &[(10, 0), (11, 1)];
    let mut paths = vec![
        sample(ROUTE, 2, large),
        sample(ROUTE, 2, 0.25),
        sample(ROUTE, 4, 0.25),
        sample(ROUTE, 4, 0.25),
        sample(other, 2, -large),
    ];
    // Even a correctly rounded mean of the four shared trials loses 0.75
    // from their sum. Only an exact merge keeps both goals.
    for _ in 0..paths.len() {
        paths.rotate_left(1);
        let library = Skills::discover(&paths, [3]).unwrap();
        assert_eq!(
            library.entries().first().unwrap().goals,
            BTreeSet::from([2, 4])
        );
    }
    paths.push(sample(other, 2, -0.75));
    let library = Skills::discover(&paths, [3]).unwrap();
    assert_eq!(
        library.entries().first().unwrap().goals,
        BTreeSet::from([4])
    );
}

#[test]
fn a_second_arrival_at_a_prefix_goal_does_not_repeat_its_vote() {
    let path = &[(0, 0), (1, 0), (2, 0), (3, 0)];
    let other = sample(&[(10, 1), (11, 1)], 2, 1.);
    let paths = [
        sample(path, 4, 1.),
        sample(path, 4, 1.),
        sample(path, 2, -3.),
        other.clone(),
        other,
    ];
    // The failed attempt returns to the earlier landmark. It votes once for the
    // prefix ending at 2 and once against the attempt to get from 2 to 4.
    let library = Skills::discover(&paths, 3..6).unwrap();
    assert_eq!(library.entries().len(), 1);
    let skill = library.entries().first().unwrap();
    assert_eq!(skill.starts, BTreeSet::from([10]));
    assert_eq!(skill.goals, BTreeSet::from([2]));
}

#[test]
fn shared_trials_weight_commands_by_attempts_and_keep_direct_losses() {
    let mut paths = vec![
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 2, 1.),
        sample(ROUTE, 4, 1.),
        sample(ROUTE, 4, 1.),
    ];
    let mut alternate = paths.clone();
    alternate.extend([
        sample(ROUTE, 99, -3.),
        sample(&[(0, 0), (5, 1)], 2, 2.),
        sample(&[(0, 1), (6, 1)], 2, 1.),
    ]);
    // The first command earns (1 + 2) / 6. Giving equal weight to
    // each history would instead yield (0.2 + 2) / 2 and flip it.
    let library = Skills::discover(&alternate, [7]).unwrap();
    let skill = library.entries().first().unwrap();
    assert_eq!(skill.goals, BTreeSet::from([2]));
    assert_eq!(skill.policy.get(&0), Some(&1));

    paths.extend([
        sample(ROUTE, 3, -5.),
        sample(&[(10, 0), (11, 1)], 3, 2.),
        sample(&[(10, 0), (11, 1)], 3, 2.),
    ]);
    // Goals 2 and 4 share a losing route. The same loss belongs
    // directly to goal 3, so neither of its wins can rescue it.
    assert!(Skills::discover(&paths, 5..8).unwrap().entries().is_empty());
}

#[test]
fn many_candidates_can_start_at_one_state_with_different_actions() {
    let n = 128;
    let paths = (0..n)
        .flat_map(|i| {
            let p = sample(&[(0, i), (i + 1, 0)], 2 * n + i, 1.);
            [p.clone(), p]
        })
        .collect::<Vec<_>>();
    let skills = Skills::discover(&paths, n..2 * n).unwrap();
    assert_eq!(skills.entries().len(), n);
    for (i, skill) in skills.entries().iter().enumerate() {
        assert_eq!(skill.starts, BTreeSet::from([0]));
        assert_eq!(skill.goals, BTreeSet::from([2 * n + i]));
        assert_eq!(skill.policy.get(&0), Some(&i));
    }
}

fn starts_at(skills: &Skills<usize>, goal: usize) -> BTreeSet<usize> {
    skills
        .entries()
        .iter()
        .find(|skill| skill.goals.contains(&goal))
        .map_or_else(BTreeSet::new, |skill| skill.starts.clone())
}

#[test]
fn a_scored_cutoff_can_match_an_intermediate_goal_but_cannot_predict_later_commands() {
    let route = sample(&[(0, 0), (1, 1), (2, 0), (3, 0)], 4, 1.);
    let mut paths = vec![
        route.clone(),
        route,
        sample(&[(10, 0), (11, 1), (2, 0), (3, 0)], 4, 4.),
        // Neither a shorter loss nor a longer path with no boundary at
        // the second decision is a scored outcome of the two commands.
        sample(&[(0, 0)], 99, -100.),
        sample(&[(0, 0), (1, 1), (90, 0)], 99, -100.),
    ];
    let cut = |end, bootstrap| {
        let rows = [
            Transition {
                observation: straight(0),
                action: 0,
                info: (),
                next: Step::new(straight(1), 0.),
            },
            Transition {
                observation: straight(1),
                action: 1,
                info: (),
                next: Step {
                    end,
                    ..Step::new(straight(99), -3.)
                },
            },
        ];
        Demonstration::from_rows(&rows, 1., 0., bootstrap).unwrap()
    };
    let fit = |paths: &[_]| Skills::discover(paths, 5..9).unwrap();
    let source = fit(&paths);
    assert_eq!(starts_at(&source, 2), BTreeSet::from([0, 10]));
    let terminal = cut(End::Terminated, f64::NAN);
    assert_eq!(terminal.gain, -3.);
    // Once scored, these two records have no remaining termination label.
    assert_eq!(terminal, cut(End::Truncated, 0.));
    for end in [End::Truncated, End::Continuing] {
        let partial = cut(end, 5.);
        assert_eq!(partial.gain, 2.);
        paths.push(partial);
        assert_eq!(fit(&paths), source);
        paths.pop().unwrap();
    }
    paths.push(terminal);
    let learned = fit(&paths);
    assert_eq!(starts_at(&learned, 2), BTreeSet::from([10]));
    assert_eq!(starts_at(&learned, 4), BTreeSet::from([2]));
    paths.reverse();
    assert_eq!(fit(&paths), learned);
}

#[test]
fn shared_short_outcomes_affect_two_longer_routes_without_inventing_starts() {
    let a = sample(&[(0, 0), (1, 1), (2, 0), (3, 0)], 4, 1.);
    let b = sample(&[(0, 0), (1, 1), (5, 0), (6, 0), (7, 1)], 8, 1.);
    let mut paths = vec![
        a.clone(),
        a,
        b.clone(),
        b,
        sample(&[(10, 0), (11, 1)], 2, 1.),
        sample(&[(20, 0), (21, 1)], 5, 1.),
        sample(ROUTE, 98, -0.5),
        sample(ROUTE, 99, -1.),
    ];
    let fit = |paths: &[_]| Skills::discover(paths, 30..40).unwrap();
    let merged = fit(&paths);
    // Each route has two actual wins at start zero. Counting the short
    // attempts twice would eliminate the shared start.
    assert_eq!(starts_at(&merged, 2), BTreeSet::from([0, 10, 20]));
    assert_eq!(starts_at(&merged, 5), starts_at(&merged, 2));
    paths.push(sample(ROUTE, 97, -0.5));
    let split = fit(&paths);
    assert_eq!(starts_at(&split, 2), BTreeSet::from([10]));
    assert_eq!(starts_at(&split, 5), BTreeSet::from([20]));
    for _ in 0..paths.len() {
        paths.rotate_left(1);
        assert_eq!(fit(&paths), split);
    }
    paths.push(sample(ROUTE, 96, -1.));
    let retired = fit(&paths);
    assert_eq!(retired.entries().len(), 2);
    assert_eq!(starts_at(&retired, 4), BTreeSet::from([2]));
    assert_eq!(starts_at(&retired, 8), BTreeSet::from([5, 6]));
}

#[test]
fn a_route_through_another_goal_cannot_also_vote_early_for_its_later_arrival() {
    let paths = [
        sample(&[(0, 0), (1, 1), (5, 0), (6, 1)], 2, 1.),
        sample(ROUTE, 2, 1.),
        sample(&[(10, 0), (11, 1)], 5, 1.),
        sample(ROUTE, 99, -2.5),
    ];
    // The longer path passes 5 on its way to 2. Scoring it for goal 2 at
    // both times would turn the true sum of -0.5 into +0.5.
    let library = Skills::discover(&paths, 7..10).unwrap();
    assert_eq!(library.entries().len(), 1);
    assert_eq!(starts_at(&library, 5), BTreeSet::from([10]));
    assert!(starts_at(&library, 2).is_empty());
}

#[test]
fn identical_local_commands_after_different_earlier_segments_do_not_pool() {
    let full = sample(&[(100, 0), (101, 1), (0, 0), (1, 1), (2, 0), (3, 1)], 4, 1.);
    let mut paths = vec![
        full.clone(),
        full,
        sample(&[(110, 0), (111, 1)], 0, 10.),
        sample(&[(10, 0), (11, 1)], 2, 10.),
        sample(&[(110, 0), (111, 1), (0, 0), (1, 1)], 99, -5.),
    ];
    let fit = |paths: &[_]| Skills::discover(paths, 7..10).unwrap();
    assert_eq!(starts_at(&fit(&paths), 2), BTreeSet::from([0, 10]));
    paths.push(sample(&[(100, 0), (101, 1), (0, 0), (1, 1)], 99, -5.));
    assert_eq!(starts_at(&fit(&paths), 2), BTreeSet::from([10]));
}
