//! Compare projecting a skill's inputs with hiding the same information from the primitive policy.

use super::{
    BTreeMap, CORRIDOR, CliffWalking, EPISODES, EVALUATIONS, EnvExt, EpsilonGreedy, FirstVisits,
    FrozenLake, GAMMA, HAZARD, LIMIT, LOWER, NonZeroUsize, QTable, Result, Runner, Skills, Target,
    View, paired,
};
use arbolearn::rl::{
    mdp::{Branch, Mdp},
    options::{Controller, Error, Projected},
};
use play::{Actor, Play, play};
use std::{convert::Infallible, ops::RangeInclusive};

mod archive;
mod crossing;
mod play;
mod report;
mod review;
mod tests;

const VALIDATION: usize = 256;

#[derive(Clone, Copy)]
enum Map {
    Lake(usize),
    Cliff,
    Door,
}

impl Map {
    fn key(self, state: usize) -> usize {
        // Align the right edge to the source goal. Both visits to the door share that last key.
        match self {
            Self::Lake(width) => 12 - width + state % width,
            Self::Cliff => state % 12,
            Self::Door => match state {
                0 => 9,
                1 | 3 => 10,
                _ => 11,
            },
        }
    }

    fn action(self, a: usize) -> usize {
        match self {
            Self::Lake(_) => a,
            Self::Cliff => 3 - a,
            Self::Door => {
                if a == 0 {
                    2
                } else {
                    0
                }
            }
        }
    }

    fn restore(self, a: usize) -> usize {
        match self {
            Self::Door => usize::from(a == 0),
            _ => self.action(a),
        }
    }

    fn encode(self, obs: &mut View) {
        obs.state = self.key(obs.state);
        for a in &mut obs.actions {
            *a = self.action(*a);
        }
    }

    fn whole(self, task: &impl Target) -> impl Target {
        task.clone()
            .map_observation(move |mut view| {
                self.encode(&mut view);
                view
            })
            .map_action(move |&a| self.restore(a))
    }

    fn local(
        self,
        source: &Skills<usize>,
        reverse: bool,
    ) -> impl Controller<usize, Error = Error<Infallible, Infallible>> + Clone {
        // The negative control swaps east and west only inside the skill.
        let flip = move |a| {
            if reverse && matches!(a, 0 | 2) {
                2 - a
            } else {
                a
            }
        };
        Projected::new(
            source,
            move |raw: &View| {
                let mut view = raw.clone();
                self.encode(&mut view);
                for a in &mut view.actions {
                    *a = flip(*a);
                }
                view
            },
            move |_, a| self.restore(flip(a)),
        )
    }
}

struct Fit {
    steps: usize,
    full: Actor,
    global: Actor,
}

impl Fit {
    // Mark first visits separately in each view of one log. Projecting two keys together can remove a first visit.
    fn collect(task: &impl Target, map: Map, first: u64) -> Result<Self> {
        let mut full = FirstVisits::default();
        let mut global = FirstVisits::default();
        let table = QTable::default();
        let mut policy = table.policy(EpsilonGreedy::UNIFORM);
        let limit = NonZeroUsize::new(LIMIT).ok_or("limit")?;
        let mut episode = Vec::with_capacity(LIMIT);
        for seed in first..first + EPISODES {
            let mut runner = Runner::new(task.clone(), seed).with_time_limit(limit);
            episode.clear();
            loop {
                let row = runner.step(&mut policy)?;
                let done = row.next.end.done();
                episode.push(row);
                if done {
                    break;
                }
            }
            full.add(&episode)?;
            for row in &mut episode {
                map.encode(&mut row.observation);
                map.encode(&mut row.next.observation);
                row.action = map.action(row.action);
            }
            global.add(&episode)?;
        }
        assert_eq!(full.steps, global.steps);
        Ok(Self {
            steps: full.steps,
            full: Actor::fit(full)?,
            global: Actor::fit(global)?,
        })
    }
}

struct Study {
    source: Skills<usize>,
    empty: Skills<usize>,
    blocks: RangeInclusive<u64>,
    review: bool,
}

impl Study {
    fn task(&self, name: &str, task: &impl Target, map: Map) -> Result<()> {
        let [skill] = self.source.entries() else {
            return Err("expected one source skill".into());
        };
        let id = skill.id;
        let global = map.whole(task);
        let local = map.local(&self.source, false);
        let reversed = map.local(&self.source, true);
        let uniform = Actor::default();
        for block in self.blocks.clone() {
            let first = block * 100_000;
            let fit = Fit::collect(task, map, first)?;
            if self.review {
                review::trial(name, block, task, &fit, &self.empty, local.clone(), id)?;
                continue;
            }
            let sample = |seed| -> Result<[Play; 6]> {
                let u = play(task, &self.empty, id, &uniform, seed)?;
                let p = play(task, &self.empty, id, &fit.full, seed)?;
                let g = play(&global, &self.empty, id, &fit.global, seed)?;
                let w = play(&global, &self.source, id, &fit.global, seed)?;
                let l = play(task, local.clone(), id, &fit.full, seed)?;
                let n = play(task, reversed.clone(), id, &fit.full, seed)?;
                for (candidate, base) in [(w, g), (l, p), (n, p)] {
                    if candidate.starts == 0 {
                        candidate.same_path(base);
                    }
                }
                if name.ends_with("-source") {
                    p.same_path(g);
                    w.same_path(l);
                }
                Ok([u, p, g, w, l, n])
            };
            let validation = (first + 10_000..)
                .take(VALIDATION)
                .map(sample)
                .collect::<Result<Vec<_>>>()?;
            let chosen = report::select(&validation)?;
            let test = (first + 20_000..)
                .take(EVALUATIONS)
                .map(sample)
                .collect::<Result<Vec<_>>>()?;
            report::rows(name, block, &fit, &validation, &chosen, &test)?;
        }
        Ok(())
    }
}

// The branch table for the key round trip runs the environment only. Neither the primitive learners nor deployment read it.
fn door() -> Result<Mdp> {
    let step = |to, reward| vec![Branch::new(1., to, reward)];
    let exit = || step(5, 0.);
    Ok(Mdp::new(
        0,
        vec![
            vec![step(1, 0.), exit()],
            vec![step(2, 0.), exit()],
            vec![exit(), step(3, 0.)],
            vec![step(4, 0.), exit()],
            vec![step(5, 1.), exit()],
            vec![vec![], vec![]],
        ],
    )?)
}

fn panel(blocks: RangeInclusive<u64>, review: bool) -> Result<()> {
    let study = Study {
        source: crate::discover()?.0,
        empty: Skills::discover(&[], [])?,
        blocks,
        review,
    };
    if review {
        review::header();
    } else {
        report::header();
    }
    for (kind, success, cliff) in [
        ("dry", 1., CliffWalking::default()),
        ("slippery", 0.9, CliffWalking::slippery()),
    ] {
        for (layout, rows) in [
            ("source", vec![CORRIDOR]),
            ("open", vec![CORRIDOR, LOWER]),
            ("middle", vec![HAZARD, LOWER]),
            ("bend", vec!["SFFFHFFFFFFF", "FFFFFFFHFFFF", "FFFFFFFFFFFG"]),
        ] {
            let lake = FrozenLake::new(&rows, success, LIMIT)?;
            study.task(&format!("{kind}-{layout}"), &lake, Map::Lake(12))?;
        }
        study.task(&format!("{kind}-cliff"), &cliff, Map::Cliff)?;
    }
    study.task("slippery-standard", &FrozenLake::default(), Map::Lake(4))?;
    study.task("slippery-large", &FrozenLake::large(), Map::Lake(8))?;
    let key = door()?;
    study.task("key-visible", &key, Map::Door)?;
    let hidden = key.map_observation(|mut view| {
        if view.state == 4 {
            view.state = 2;
        }
        view
    });
    study.task("key-hidden", &hidden, Map::Door)
}

#[test]
#[ignore = "separate projection smoke"]
fn smoke() -> Result<()> {
    panel(1999..=1999, false)
}

#[test]
#[ignore = "first held-out projection panel"]
fn first() -> Result<()> {
    panel(2001..=2008, false)
}

#[test]
#[ignore = "repeat with disjoint blocks"]
fn second() -> Result<()> {
    panel(2009..=2016, false)
}
