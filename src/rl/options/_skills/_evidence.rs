//! Distinguish a witnessed route to a landmark from the returns realized when attempting it.

use super::{Demonstration, Invalid, successors};
use crate::root::{BranchSamples, Samples};
use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::rc::Rc;

pub(super) enum Score {
    Single(f64),
    Shared(Rc<BranchSamples>),
}

pub(super) struct Example<'a, S, A> {
    pub(super) steps: &'a [(S, A)],
    pub(super) score: Score,
    // At least one improving trajectory followed these exact steps to the proposed goal.
    pub(super) success: bool,
}

type Groups<'a, S, A> = BTreeMap<&'a S, Vec<Example<'a, S, A>>>;

// Preserve counts and cancellation across signatures without rounding group means.
pub(super) fn mean<'a>(
    mut scores: impl ExactSizeIterator<Item = &'a Score> + Clone,
) -> Result<f64, Invalid> {
    let count = scores.len();
    if count <= 1 {
        return match scores.next().ok_or(Invalid::Path)? {
            Score::Single(gain) => Ok(*gain),
            Score::Shared(total) => total.branch(()).map(|b| b.value).map_err(|_| Invalid::Path),
        };
    }
    let mut raw = Samples::new();
    for score in scores.clone() {
        let Score::Single(gain) = score else {
            let mut total = BranchSamples::new();
            for score in scores {
                match score {
                    Score::Single(gain) => total.observe(*gain),
                    Score::Shared(other) => total.merge(other),
                }
                .map_err(|_| Invalid::Length)?;
            }
            return total.branch(()).map(|b| b.value).map_err(|_| Invalid::Path);
        };
        raw.add(*gain);
    }
    Ok(raw.average(count))
}

struct Trial<'a, S> {
    // A cutoff, a wait, or a return to an earlier goal can earn a score without a new arrival.
    reached: Option<&'a S>,
    gain: f64,
}

struct Boundary<'a, S, A> {
    steps: &'a [(S, A)],
    trials: Vec<Trial<'a, S>>,
    // A longer path can establish this prefix. The flag records whether a finished trial itself reached the goal with a positive gain.
    goals: BTreeMap<&'a S, bool>,
}

fn record<'a, S: Ord, A>(
    groups: &mut Groups<'a, S, A>,
    goal: &'a S,
    attempts: &[Trial<'a, S>],
    steps: &'a [(S, A)],
) {
    groups
        .entry(goal)
        .or_default()
        .extend(attempts.iter().map(|p| Example {
            steps,
            score: Score::Single(p.gain),
            success: p.gain > 0. && p.reached == Some(goal),
        }));
}

pub(super) fn group<'a, S: Ord, A: Ord>(
    paths: &'a [Demonstration<S, A>],
    goals: &BTreeSet<&'a S>,
) -> Result<Groups<'a, S, A>, Invalid> {
    let mut groups = Groups::new();
    if goals.is_empty() {
        return Ok(groups);
    }
    // A complete history sorts before every strict extension of that prefix.
    // Buffer only the finished records that another path could still match.
    let mut ordered = paths.iter().collect::<Vec<_>>();
    ordered.sort_unstable_by(|a, b| a.steps.cmp(&b.steps));
    let mut ordered = ordered.into_iter().peekable();
    let mut pending = BTreeMap::<usize, Boundary<'a, S, A>>::new();
    while let Some(path) = ordered.next() {
        let shared = ordered.peek().map_or(0, |next| {
            path.steps
                .iter()
                .zip(&next.steps)
                .take_while(|(a, b)| a == b)
                .count()
        });
        let mut seen = BTreeSet::new();
        let mut start = 0;
        for (i, ((state, _), dest)) in path.steps.iter().zip(successors(path)).enumerate() {
            let depth = i + 1;
            let landmark = goals.contains(dest);
            if !landmark && depth != path.steps.len() {
                continue;
            }
            let reached = (landmark && state != dest && seen.insert(dest)).then_some(dest);
            let trial = Trial {
                reached,
                gain: path.gain,
            };
            let steps = path.steps.get(start..depth).ok_or(Invalid::Path)?;
            if depth < path.steps.len() {
                if let Some(goal) = reached {
                    // Later commands contributed to this return. Count it only at the actual arrival. A different goal may still lie ahead.
                    record(&mut groups, goal, &[trial], steps);
                    if path.gain > 0.
                        && let Some(boundary) = pending.get_mut(&depth)
                    {
                        boundary.goals.insert(goal, false);
                    }
                }
            } else {
                // A final row which also reaches a landmark is a single boundary.
                // Never extrapolate a short record past its last observed command.
                match pending.entry(depth) {
                    Entry::Vacant(_) if depth > shared => {
                        if let Some(goal) = reached {
                            record(&mut groups, goal, &[trial], steps);
                        }
                    }
                    slot => slot
                        .or_insert_with(|| Boundary {
                            steps,
                            trials: Vec::new(),
                            goals: BTreeMap::new(),
                        })
                        .trials
                        .push(trial),
                }
            }
            start = depth;
        }
        // A peer can pass this depth without a boundary of its own.
        while pending
            .last_key_value()
            .is_some_and(|(&depth, _)| depth > shared)
        {
            let (_, boundary) = pending.pop_last().ok_or(Invalid::Path)?;
            resolve(&mut groups, boundary)?;
        }
    }
    Ok(groups)
}

fn resolve<'a, S: Ord, A>(
    groups: &mut Groups<'a, S, A>,
    boundary: Boundary<'a, S, A>,
) -> Result<(), Invalid> {
    let Boundary {
        steps,
        trials,
        mut goals,
    } = boundary;
    let attempts = trials.as_slice();
    let (first, rest) = attempts.split_first().ok_or(Invalid::Path)?;
    if goals.is_empty() && rest.iter().all(|p| p.reached == first.reached) {
        let Some(goal) = first.reached else {
            return Ok(());
        };
        let success = attempts.iter().any(|p| p.gain > 0.);
        return publish(groups, steps, attempts, std::iter::once((goal, success)));
    }
    for goal in attempts
        .iter()
        .filter(|p| p.gain > 0.)
        .filter_map(|p| p.reached)
    {
        goals.insert(goal, true);
    }
    // Keep each loss once, even if only a different history reached this goal with a positive gain.
    for p in attempts {
        if let Some(goal) = p.reached.filter(|goal| !goals.contains_key(goal)) {
            record(groups, goal, std::slice::from_ref(p), steps);
        }
    }
    publish(groups, steps, attempts, goals.into_iter())
}

fn publish<'a, S: Ord, A>(
    groups: &mut Groups<'a, S, A>,
    steps: &'a [(S, A)],
    attempts: &[Trial<'a, S>],
    goals: impl ExactSizeIterator<Item = (&'a S, bool)>,
) -> Result<(), Invalid> {
    // Group identical histories so the fit needs to trace each route only once. Keep small groups with one goal inline while the extra rows cost less than one exact accumulator.
    let inline =
        (size_of::<Samples>() + size_of::<BranchSamples>()) / size_of::<Example<'a, S, A>>();
    if goals.len() == 0 || attempts.len() == 1 || (goals.len() == 1 && attempts.len() <= inline + 1)
    {
        for (goal, _) in goals {
            record(groups, goal, attempts, steps);
        }
    } else {
        // Each trial contributes one observation. Each goal shares one reference to the total, even when all the goals fit in the same skill.
        let mut total = BranchSamples::new();
        for p in attempts {
            total.observe(p.gain).map_err(|_| Invalid::Length)?;
        }
        let total = Rc::new(total);
        for (goal, success) in goals {
            groups.entry(goal).or_default().push(Example {
                steps,
                score: Score::Shared(Rc::clone(&total)),
                success,
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefix_sweep_matches_a_separate_search_for_each_trial_and_goal() {
        let keys = [2, 3, 4];
        let goals = keys.iter().collect::<BTreeSet<_>>();
        let mut paths = Vec::new();
        for origin in [0, 10] {
            for via in [2, 3, 9] {
                for branch in [0, 1] {
                    // Includes waiting, a second arrival, and departures from the route.
                    let route = [(origin, 0), (1, branch), (via, 0), (via, 1), (4, 0), (2, 1)];
                    for len in 1..=route.len() {
                        for end in [2, 3, 4, 9] {
                            let gain = match (via + len + end + branch) % 5 {
                                0 => -4.,
                                1 => 0.,
                                _ => 1.,
                            };
                            paths.push(Demonstration {
                                steps: route.get(..len).unwrap().to_vec(),
                                end,
                                gain,
                            });
                        }
                    }
                }
            }
        }
        // The independent reference gives each record at most one vote per goal. Use the first arrival or the last observed action if a successful peer establishes the same prefix.
        let mut expected = BTreeMap::new();
        for goal in keys {
            for p in &paths {
                let mut start = 0;
                for (i, &(s, _)) in p.steps.iter().enumerate() {
                    let next = p.steps.get(i + 1).map_or(p.end, |pair| pair.0);
                    let arrived = s != goal && next == goal;
                    let peer = s != goal
                        && i + 1 == p.steps.len()
                        && paths.iter().any(|q| {
                            q.gain > 0.
                                && q.steps.starts_with(&p.steps)
                                && q.steps.get(i + 1).map_or(q.end, |pair| pair.0) == goal
                        });
                    if arrived || peer {
                        let steps = p.steps.get(start..=i).unwrap();
                        let (sum, count, success) =
                            expected.entry((goal, steps)).or_insert((0., 0_u32, false));
                        *sum += p.gain;
                        *count += 1;
                        *success |= arrived && p.gain > 0.;
                        break;
                    }
                    if goals.contains(&next) {
                        start = i + 1;
                    }
                }
            }
        }
        let mut actual = BTreeMap::new();
        for (&goal, examples) in group(&paths, &goals).unwrap() {
            for e in examples {
                let (scores, success) = actual
                    .entry((goal, e.steps))
                    .or_insert_with(|| (BranchSamples::new(), false));
                match e.score {
                    Score::Single(gain) => scores.observe(gain).unwrap(),
                    Score::Shared(pool) => scores.merge(&pool).unwrap(),
                }
                *success |= e.success;
            }
        }
        assert_eq!(actual.len(), expected.len());
        for (key, (sum, count, witness)) in expected {
            let (scores, observed) = actual.get(&key).unwrap();
            assert_eq!(scores.visits(), u64::from(count), "{key:?}");
            assert_eq!(
                scores.branch(()).unwrap().value,
                sum / f64::from(count),
                "{key:?}"
            );
            assert_eq!(*observed, witness, "{key:?}");
        }
    }

    #[test]
    fn many_endpoints_of_one_history_share_one_counted_sample() {
        let paths = (0..256)
            .map(|i| Demonstration {
                steps: vec![(0, 0), (1, 1)],
                end: 2 + i / 2,
                gain: 1.,
            })
            .collect::<Vec<_>>();
        let goals = paths.iter().map(|path| &path.end).collect();
        let groups = group(&paths, &goals).unwrap();
        assert_eq!(groups.len(), 128);
        for examples in groups.values() {
            assert_eq!(examples.len(), 1);
            let score = &examples.first().unwrap().score;
            assert!(matches!(score, Score::Shared(total) if
                Rc::strong_count(total) == groups.len() && total.visits() == 256));
        }
    }

    #[test]
    fn one_repeated_route_keeps_all_scores_and_only_real_successes() {
        let goal = 2;
        let goals = BTreeSet::from([&goal]);
        for (other, success) in [(2, true), (99, true), (2, false)] {
            let mut paths = (0..128)
                .map(|i| Demonstration {
                    steps: vec![(0, 0), (1, 1)],
                    end: if i == 0 { goal } else { other },
                    gain: match (success, i) {
                        (false, _) => -1.,
                        (_, 0) => 1.,
                        (_, 1) => 1e16,
                        (_, 2) => -1e16,
                        _ => 0.,
                    },
                })
                .collect::<Vec<_>>();
            for _ in 0..2 {
                let grouped = group(&paths, &goals).unwrap();
                let rows = grouped.get(&goal).unwrap();
                assert_eq!(rows.len(), 1);
                let row = rows.first().unwrap();
                assert_eq!(row.success, success);
                assert!(matches!(&row.score, Score::Shared(s) if s.visits() == 128));
                assert_eq!(
                    mean(std::iter::once(&row.score)).unwrap(),
                    if success { 1. / 128. } else { -1. }
                );
                paths.reverse();
            }
        }
    }
}
