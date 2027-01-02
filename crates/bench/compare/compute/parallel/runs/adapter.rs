// Compile this module once per linked library.
use crate::{LANES, Report, STATES, STEPS, Sample, Task, View, runners};
use arbolearn::{
    rl::{BatchInput, BatchPolicy, Decision, collect_batch},
    rng::Rng,
};
use d::{Config, Edge, Outcome, Root, State, Table};
use std::{borrow::Borrow, collections::BTreeMap, fmt::Debug, hint::black_box, time::Instant};

fn append(to: &mut Vec<u64>, out: &Outcome, width: usize, players: usize, budget: u32) {
    assert_eq!(out.visits.len(), width);
    assert_eq!(out.visits.iter().sum::<u32>(), budget);
    assert!(out.action.unwrap() < width);
    to.push(out.action.unwrap() as u64);
    to.extend(out.visits.iter().copied().map(u64::from));
    let mut values = |v: &[f64], n| {
        assert_eq!(v.len(), n);
        assert!(v.iter().all(|x| x.is_finite()));
        to.extend(v.iter().map(|x| x.to_bits()));
    };
    values(&out.value, players);
    values(&out.improved, width);
    values(&out.policy_value, players);
    assert_eq!(out.qvalues.len(), width);
    for q in &out.qvalues {
        values(q, players);
    }
}

fn view(words: &mut Vec<u64>, obs: &View) {
    words.extend([obs.state as u64, obs.actions.len() as u64]);
    words.extend(obs.actions.iter().map(|&a| a as u64));
}

// A fixed, fully observed model permits references to complete labels.
struct Lookup<'a>(&'a [Option<Outcome>]);
impl<'a> BatchPolicy<View> for Lookup<'a> {
    type Action = usize;
    type Info = &'a Outcome;
    type Error = std::convert::Infallible;
    fn act_batch(
        &mut self,
        inputs: &mut [BatchInput<View>],
    ) -> Result<Vec<Decision<usize, Self::Info>>, Self::Error> {
        let cache = self.0;
        Ok(inputs
            .iter()
            .map(|input| {
                let obs = input.observation();
                assert_eq!(obs.actions, [0, 1, 2, 3]);
                let info = cache[obs.state].as_ref().unwrap();
                Decision {
                    action: info.action.unwrap(),
                    info,
                }
            })
            .collect())
    }
}

fn release<T>(mut sample: Sample, owner: T) -> Sample {
    let start = Instant::now();
    drop(owner);
    sample.times[3] += start.elapsed().as_nanos();
    sample
}

pub(super) fn teach(table: &Table, live: &[usize], first: u64, cache: bool) -> Sample {
    let start = Instant::now();
    let cfg = Config {
        budget: 32,
        max_depth: Some(1),
        ..Config::default()
    };
    if cache {
        let roots: Vec<_> = live.iter().copied().map(Root::new).collect();
        let mut storage = vec![None; 16];
        let outputs = table.search(&roots, cfg).unwrap();
        assert_eq!(outputs.len(), live.len());
        for (&state, output) in live.iter().zip(outputs) {
            storage[state] = Some(output);
        }
        drop(roots);
        let sample = collect(
            start,
            table,
            cfg,
            live,
            first,
            &mut Lookup(&storage),
            Some(&storage),
        );
        release(sample, storage)
    } else {
        let mut policy = table.planner(cfg);
        let sample = collect(start, table, cfg, live, first, &mut policy, None);
        release(sample, policy)
    }
}

fn collect<P: BatchPolicy<View, Action = usize>>(
    start: Instant,
    table: &Table,
    cfg: Config,
    live: &[usize],
    first: u64,
    policy: &mut P,
    cache: Option<&[Option<Outcome>]>,
) -> Sample
where
    P::Info: Borrow<Outcome>,
    P::Error: Debug,
{
    let mut envs = runners(first);
    let mut lanes = Vec::new();
    let setup = start.elapsed().as_nanos();
    collect_batch(&mut envs, policy, STEPS, &mut lanes).unwrap();
    let batch = start.elapsed().as_nanos() - setup;
    let mut labels: BTreeMap<usize, &Outcome> = BTreeMap::new();
    for row in lanes.iter().flatten() {
        labels
            .entry(row.observation.state)
            .or_insert(row.info.borrow());
    }
    let missing: Vec<_> = live
        .iter()
        .filter(|s| !labels.contains_key(*s))
        .copied()
        .map(Root::new)
        .collect();
    let extra = if cache.is_none() && !missing.is_empty() {
        table.search(&missing, cfg).unwrap()
    } else {
        Vec::new()
    };
    for (i, r) in missing.iter().enumerate() {
        let out = match cache {
            Some(s) => s[r.state].as_ref().unwrap(),
            None => &extra[i],
        };
        labels.insert(r.state, out);
    }
    black_box(&labels);
    let finish = start.elapsed().as_nanos() - setup - batch;
    assert_eq!(labels.len(), 11);
    assert_eq!(lanes.len(), LANES);
    let mut report = Report {
        streams: envs.iter().map(|r| r.state()).collect(),
        waves: vec![[0; 4]; STEPS],
        missing: missing.iter().map(|r| r.state).collect(),
        ..Report::default()
    };
    for lane in &lanes {
        assert_eq!(lane.len(), STEPS);
        for (row, wave) in lane.iter().zip(&mut report.waves) {
            let info: &Outcome = row.info.borrow();
            let obs = &row.observation;
            let next = &row.next;
            assert_eq!(obs.actions, [0, 1, 2, 3]);
            assert_eq!(Some(row.action), info.action);
            assert!(obs.state < 16 && matches!(next.reward, 0. | 1.));
            wave[0] = wave[0] * 16 + obs.state as u64;
            wave[1] = wave[1] * 16 + row.action as u64;
            wave[2] = wave[2] * 16 + next.end as u64;
            wave[3] = wave[3] * 2 + next.reward as u64;
            view(&mut report.words, obs);
            report.words.extend([
                row.action as u64,
                next.end as u64,
                next.reward.to_bits(),
                next.discount.to_bits(),
            ]);
            view(&mut report.words, &next.observation);
            append(&mut report.words, info, 4, 1, cfg.budget);
        }
    }
    for (&state, &out) in &labels {
        report.words.push(state as u64);
        append(&mut report.words, out, 4, 1, cfg.budget);
        report.labels.push((state, out.action.unwrap()));
    }
    let start = Instant::now();
    drop(labels);
    drop(missing);
    drop(extra);
    drop(lanes);
    drop(envs);
    let freed = start.elapsed().as_nanos();
    Sample {
        times: [setup, batch, finish, freed],
        report,
    }
}

pub(super) fn graph(first: u64, width: usize) -> Table {
    let mut rng = Rng::new(first ^ 0x39ae_4ad5_c8c6_112b);
    let states = (0..STATES)
        .map(|i| {
            let v = ((rng.next_u64() % 33) as f64 - 16.) / 32.;
            let actions = (0..width)
                .map(|_| {
                    let reward = ((rng.next_u64() % 17) as f64 - 8.) / 16.;
                    Some(Edge {
                        child: rng.next_u64() as usize % STATES,
                        prior: 1. + (rng.next_u64() % 5) as f64,
                        reward: vec![reward, -reward],
                        discount: 0.875,
                    })
                })
                .collect();
            State {
                player: i % 2,
                chance: false,
                value: vec![v, -v],
                actions,
            }
        })
        .collect::<Vec<_>>();
    Table::new(&states).unwrap()
}

pub(super) fn roots(task: Task, states: &[usize]) -> Vec<Root> {
    let mut rows: Vec<_> = states.iter().copied().map(Root::new).collect();
    if task.name == "mask" {
        rows.last_mut().unwrap().exclude.push(0);
    }
    rows
}

fn decode(out: &[Outcome], roots: &[Root], cfg: Config, width: usize) -> Report {
    let mut result = Report::default();
    assert_eq!(out.len(), roots.len());
    for (row, r) in out.iter().zip(roots) {
        for &slot in &r.exclude {
            assert_ne!(row.action, Some(slot));
            assert_eq!(row.visits[slot], 0);
            assert_eq!(row.improved[slot], 0.);
            assert!(row.qvalues[slot].iter().all(|&v| v == 0.));
        }
        append(
            &mut result.words,
            row,
            width,
            2,
            r.budget.unwrap_or(cfg.budget),
        );
    }
    result
}

pub(super) fn search(table: &Table, roots: &[Root], t: Task) -> Sample {
    let cfg = Config {
        budget: t.budget,
        ..Config::default()
    };
    let start = Instant::now();
    let out = table.search(roots, cfg).unwrap();
    let ns = start.elapsed().as_nanos();
    let report = decode(&out, roots, cfg, table.actions());
    release(
        Sample {
            times: [0, ns, 0, 0],
            report,
        },
        out,
    )
}

// Confirm the two other public output layouts and guard paths outside timing.
pub(super) fn verify(table: &Table, t: Task, mut roots: Vec<Root>) -> Report {
    let mut checked = Report::default();
    let width = table.actions();
    for mode in 0..3 {
        let mut cfg = Config {
            budget: t.budget,
            ..Config::default()
        };
        if mode == 1 {
            cfg.gumbel_scale = 1.;
        }
        if mode == 2 {
            roots[1].budget = Some(1);
        }
        let full = table.search(&roots, cfg).unwrap();
        checked
            .words
            .extend(decode(&full, &roots, cfg, width).words);
        let columns = table.search_columns(&roots, cfg, 1).unwrap();
        assert_eq!(
            columns.action,
            table.search_actions(&roots, cfg, 1).unwrap()
        );
        for (i, out) in full.iter().enumerate() {
            assert_eq!(columns.action[i], out.action.unwrap() as i64);
            assert_eq!(columns.visits[i * width..][..width], out.visits);
            let eq = |v: &[f64], expected: &[f64]| {
                assert!(
                    v.iter()
                        .map(|x| x.to_bits())
                        .eq(expected.iter().map(|x| x.to_bits()))
                );
            };
            eq(&columns.value[i * 2..][..2], &out.value);
            eq(&columns.improved[i * width..][..width], &out.improved);
            eq(&columns.policy_value[i * 2..][..2], &out.policy_value);
            for (j, score) in out.qvalues.iter().enumerate() {
                eq(&columns.qvalues[(i * width + j) * 2..][..2], score);
            }
        }
    }
    roots[3].state = STATES;
    assert!(matches!(
        table.search(&roots, Config::default()),
        Err(d::Error::Root { row: 3 })
    ));
    checked
}

// Separate decision and chance layers force interior visits on this cyclic game.
fn chance_cases(search: impl Fn(&[Root], Config) -> Vec<Outcome>) -> Report {
    let roots: Vec<_> = (0..64).map(|i| Root::new((i / 2) % 16)).collect();
    let mut result = Report::default();
    for max_depth in [Some(1), Some(2), Some(5), None] {
        let cfg = Config {
            budget: 32,
            max_depth,
            ..Config::default()
        };
        let mut scalar = Vec::new();
        for i in 0..16 {
            let root = [Root::new(i)];
            let v = search(&root, cfg);
            scalar.push(decode(&v, &root, cfg, 4).words);
        }
        let expected: Vec<_> = roots
            .iter()
            .flat_map(|r| scalar[r.state].iter().copied())
            .collect();
        for (seed, rollout_seed) in [(0, 0), (u64::MAX, u32::MAX), (0, 1 << 31)] {
            let config = Config {
                seed,
                rollout_seed,
                ..cfg
            };
            let answers = search(&roots, config);
            assert_eq!(decode(&answers, &roots, config, 4).words, expected);
        }
        result.words.extend(expected);
    }
    let n = result.words.len() / 4;
    assert_ne!(result.words[..n], result.words[3 * n..]);
    result
}

pub(super) fn guards() -> Report {
    let mut states = (0..64)
        .map(|i| State {
            player: i % 2,
            chance: (16..32).contains(&i),
            value: vec![i as f64 / 32., -0.125],
            actions: (0..4)
                .map(|a| {
                    Some(Edge {
                        child: (i + a + 1) % 16 + if i < 16 { 16 } else { 0 },
                        prior: (a + 1) as f64,
                        reward: vec![(a as f64 - 1.) / 8., 0.125],
                        discount: 0.875,
                    })
                })
                .collect(),
        })
        .collect::<Vec<_>>();
    let table = Table::new(&states).unwrap();
    let single = table.to_f32().unwrap();
    let mut checked = chance_cases(|roots, cfg| table.search(roots, cfg).unwrap());
    checked
        .words
        .extend(chance_cases(|roots, cfg| single.search(roots, cfg).unwrap()).words);

    for i in 34..38 {
        states[i].player = 0;
        states[i].actions.fill(None);
        states[i].actions[0] = Some(Edge {
            child: if i == 37 { 32 } else { i + 1 },
            prior: 1.,
            reward: vec![0., 0.],
            discount: 1.,
        });
    }
    overflow(&mut states, f64::MAX);
    let table = Table::new(&states).unwrap();
    precedence(|roots, cfg, error| {
        assert_eq!(table.search(roots, cfg).unwrap_err(), error);
        assert_eq!(table.search_columns(roots, cfg, 1).unwrap_err(), error);
        assert_eq!(table.search_actions(roots, cfg, 1).unwrap_err(), error);
    });
    overflow(&mut states, f64::from(f32::MAX));
    let table = Table::new(&states).unwrap().to_f32().unwrap();
    precedence(|roots, cfg, error| {
        assert_eq!(table.search(roots, cfg).unwrap_err(), error);
        assert_eq!(table.search_columns(roots, cfg, 1).unwrap_err(), error);
        assert_eq!(table.search_actions(roots, cfg, 1).unwrap_err(), error);
    });
    checked
}

fn overflow(states: &mut [State], bound: f64) {
    // Player two overflows at compact rows 9 and 18 in separate CPU blocks.
    for s in &mut states[32..34] {
        s.player = 0;
        s.actions.fill(None);
        s.actions[0] = Some(Edge {
            child: 63,
            prior: 1.,
            reward: vec![0., bound],
            discount: 1.,
        });
    }
    states[63].value[1] = bound;
    states[63].actions.fill(None);
}

fn precedence(expect: impl Fn(&[Root], Config, d::Error)) {
    let cfg = Config {
        budget: 1,
        search_single_action: true,
        ..Config::default()
    };
    let mut roots: Vec<_> = (0..64)
        .map(|i| Root::new(i / 2 + if i < 32 { 0 } else { 24 }))
        .collect();
    roots[18..20].fill(Root::new(32));
    roots[36..38].fill(Root::new(33));
    for row in [18, 36] {
        expect(&roots, cfg, d::Error::Numerical { row });
        roots[63].state = 64;
        expect(&roots, cfg, d::Error::Root { row: 63 });
        roots[63].state = 55;
        roots[18..20].fill(Root::new(9));
    }
    // A late error in the first block must beat an immediate error in
    // the second, even when both roots move into the same compact block.
    roots.truncate(16);
    roots[..8].fill(Root::new(34));
    roots[8..].fill(Root::new(33));
    expect(&roots, cfg, d::Error::Numerical { row: 8 });
    expect(
        &roots,
        Config { budget: 5, ..cfg },
        d::Error::Numerical { row: 0 },
    );
}
