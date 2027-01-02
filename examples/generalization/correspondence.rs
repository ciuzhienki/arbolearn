//! Fit a correspondence from observed transitions. Only the adapter at the
//! boundary knows which anonymous labels encode physical states and actions.

use super::*;
use arbolearn::rl::options::Demonstration;
use std::collections::VecDeque;

#[derive(Clone, Default)]
struct Observed {
    next: BTreeMap<usize, u32>,
    falls: u32,
}

impl Observed {
    fn insert(&mut self, dest: usize, fall: bool) {
        if fall {
            self.falls += 1;
        } else {
            *self.next.entry(dest).or_default() += 1;
        }
    }

    fn count(&self) -> u32 {
        self.falls + self.next.values().sum::<u32>()
    }
}

struct Graph {
    edges: Vec<[Observed; 4]>,
    reset: usize,
    goal: Option<usize>,
}

struct Route {
    states: Vec<usize>,
    action: usize,
}

impl Graph {
    fn distance(&self, start: usize, reverse: bool) -> Vec<usize> {
        let n = self.edges.len();
        let mut edges = vec![Vec::new(); n];
        for (s, menu) in self.edges.iter().enumerate() {
            for a in menu {
                for &t in a.next.keys() {
                    let (from, to) = if reverse { (t, s) } else { (s, t) };
                    edges[from].push(to);
                }
            }
        }
        let mut distance = vec![usize::MAX; n];
        let mut queue = VecDeque::from([start]);
        distance[start] = 0;
        while let Some(s) = queue.pop_front() {
            for &t in &edges[s] {
                if distance[t] == usize::MAX {
                    distance[t] = distance[s] + 1;
                    queue.push_back(t);
                }
            }
        }
        distance
    }

    // Find a chain with the observed source length and one common dominant
    // action. Each edge has to reduce observed distance to a terminal.
    fn align(&self, length: usize) -> Option<Route> {
        let to_goal = self.distance(self.goal?, true);
        let access = self.distance(self.reset, false);
        let n = self.edges.len();
        let mut best = None;
        let mut best_cost = f64::INFINITY;
        for action in 0..4 {
            let mut choices = vec![vec![None; n]; length];
            let mut costs = to_goal
                .iter()
                .map(|&d| if d < n { d as f64 } else { f64::INFINITY })
                .collect::<Vec<_>>();
            for row in &mut choices {
                let mut next = vec![f64::INFINITY; n];
                for (s, menu) in self.edges.iter().enumerate() {
                    let evidence = &menu[action];
                    let count = evidence.count();
                    for (&t, &k) in &evidence.next {
                        if to_goal[t] >= to_goal[s] {
                            continue;
                        }
                        let likelihood = f64::from(k) / f64::from(count);
                        let candidate =
                            costs[t] - likelihood.ln() + 99. * risk(count, evidence.falls);
                        if candidate < next[s] {
                            next[s] = candidate;
                            row[s] = Some(t);
                        }
                    }
                }
                costs = next;
            }
            for (s, &distance) in access.iter().enumerate() {
                if distance == usize::MAX || costs[s] + distance as f64 >= best_cost {
                    continue;
                }
                let mut current = s;
                let mut states = vec![current];
                for row in choices.iter().rev() {
                    current = row[current]?;
                    states.push(current);
                }
                best_cost = costs[s] + distance as f64;
                best = Some(Route { states, action });
            }
        }
        best
    }
}

pub(super) struct Pilot {
    graph: Graph,
    states: Vec<usize>,
    actions: [usize; 4],
}

impl Pilot {
    // Relabel states (including the terminal) and primitive actions separately.
    // Neither coordinates nor direction IDs enter Graph::align.
    pub(super) fn observe(model: &Mdp, seed: u64) -> Result<Self> {
        let mut rng = Rng::new(seed);
        let mut states = (0..LIVE).chain([GOAL]).collect::<Vec<_>>();
        let mut actions = [0, 1, 2, 3];
        rng.shuffle(&mut states);
        rng.shuffle(&mut actions);
        let mut labels = [usize::MAX; 48];
        for (id, &s) in states.iter().enumerate() {
            labels[s] = id;
        }
        let mut graph = Graph {
            edges: vec![Default::default(); states.len()],
            reset: labels[model.start()],
            goal: None,
        };
        for (key, &s) in states.iter().enumerate() {
            if s == GOAL {
                continue;
            }
            for (button, &a) in actions.iter().enumerate() {
                for _ in 0..PILOTS {
                    let step = model.sample(s, a, &mut rng)?;
                    let t = labels[step.observation.state];
                    if step.end == End::Terminated {
                        graph.goal = Some(t);
                    }
                    graph.edges[key][button].insert(t, step.reward <= -100.);
                }
            }
        }
        Ok(Self {
            graph,
            states,
            actions,
        })
    }

    pub(super) fn identity(&self, paths: &[Demonstration<usize>]) -> Result<Skills<usize>> {
        let identities = self.states.iter().copied().enumerate().collect();
        Self::relabel(paths, &identities, &self.actions)
    }

    pub(super) fn fit(
        &self,
        paths: &[Demonstration<usize>],
        source: &Skills<usize>,
    ) -> Result<Skills<usize>> {
        let Some(skill) = source.entries().first() else {
            return empty();
        };
        let Some(demo) = paths.iter().find(|p| p.gain > 0.) else {
            return empty();
        };
        // Loop erasure extracts the source route without using its key order.
        let mut route = Vec::new();
        for s in demo.steps.iter().map(|&(s, _)| s).chain([demo.end]) {
            if let Some(i) = route.iter().position(|&old| old == s) {
                route.truncate(i);
            }
            route.push(s);
        }
        let Some(target) = self.graph.align(route.len() - 1) else {
            return empty();
        };
        let mut counts = [0; 4];
        for &a in skill.policy.values() {
            counts[a] += 1;
        }
        let dominant = counts
            .iter()
            .position(|&k| k == *counts.iter().max().unwrap())
            .ok_or("no action")?;
        let mut convert = self.actions;
        convert.swap(dominant, target.action);
        let physical = route
            .into_iter()
            .zip(target.states.iter().map(|&t| self.states[t]))
            .collect::<BTreeMap<_, _>>();
        // A single chain cannot account for side branches. Abstain rather
        // than silently dropping evidence from unsuccessful demonstrations.
        if paths.iter().any(|p| {
            !physical.contains_key(&p.end) || p.steps.iter().any(|(k, _)| !physical.contains_key(k))
        }) {
            return empty();
        }
        Self::relabel(paths, &physical, &convert)
    }

    // Replay the same evidence under an injective renaming. The existing
    // traversal adapter encodes physical actions in reversed slot order.
    fn relabel(
        paths: &[Demonstration<usize>],
        states: &BTreeMap<usize, usize>,
        actions: &[usize; 4],
    ) -> Result<Skills<usize>> {
        let key = |s: usize| -> Result<usize> {
            let &s = states.get(&s).ok_or("unmapped source observation")?;
            Ok(transfer::aligned(Discrete::new(s, [])).state)
        };
        let mut demos = paths.to_vec();
        for path in &mut demos {
            path.end = key(path.end)?;
            for (s, a) in &mut path.steps {
                *s = key(*s)?;
                *a = 3 - actions[*a];
            }
        }
        Ok(Skills::discover(&demos, [4])?)
    }
}

#[test]
fn sparse_source_keys_transfer_and_unmatched_evidence_causes_abstention() -> Result<()> {
    let pilot = Pilot::observe(&arena(1.)?, 105)?;
    let (mut demos, _) = transfer::history(11_000_000, 8, 0.9, 16)?;
    let source = Skills::discover(&demos, [4])?;
    assert!(!source.entries().is_empty());
    let expected = pilot.fit(&demos, &source)?;
    assert_eq!(expected.entries(), source.entries());
    let rename = |s: usize| (11 - s) * 97 + 43;
    for p in &mut demos {
        p.end = rename(p.end);
        for (k, _) in &mut p.steps {
            *k = rename(*k);
        }
    }
    let fit = |paths: &[_]| pilot.fit(paths, &Skills::discover(paths, [4])?);
    assert_eq!(fit(&demos)?, expected);
    demos.push(Demonstration {
        steps: vec![(rename(0), 2)],
        end: 998,
        gain: -1.,
    });
    assert!(fit(&demos)?.entries().is_empty());
    Ok(())
}

#[test]
fn a_permutation_of_the_path_beats_a_shorter_dangerous_edge() {
    let mut graph = Graph {
        edges: vec![Default::default(); 5],
        reset: 2,
        goal: Some(1),
    };
    for (s, t) in [(2, 4), (4, 0), (0, 1), (2, 3), (3, 0)] {
        graph.edges[s][2].insert(t, false);
    }
    graph.edges[3][2].insert(4, true);
    let chosen = graph.align(3).unwrap();
    assert_eq!(chosen.states, [2, 4, 0, 1]);
    assert_eq!(chosen.action, 2);
    assert!(graph.align(4).is_none());
    graph.goal = None;
    assert!(graph.align(1).is_none());
}

#[path = "refit.rs"]
mod refit;
