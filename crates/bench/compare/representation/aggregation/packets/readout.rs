//! Export cluster decisions and cross two frozen policies at their first disagreement.
use super::{
    Empirical, Env, Error, Frame, K, ModelOutcome, Result, Row, STARTS, VISITS, budget, column,
    inspect, prepared,
};
use arbolearn::{
    rl::{Decision, EpisodeStart, mdp::Mdp},
    rng::Rng,
    root::ranked_argmax,
    search::{Noise, Transform},
};
use std::cell::RefCell;

pub(crate) const HEADER: &str =
    "task,block,view,packet,root,feature,actions,visits,q,scale,play,replay,first";
pub(crate) const FORK_HEADER: &str = "panel,task,block,view,packet,start,step,root,old_play,new_play,position,delta,velocity,original,once,later,fixed,after_old,after_new";

struct Edge {
    action: usize,
    visits: u64,
    q: f64,
}

struct Evidence {
    edges: Vec<Edge>,
    scale: f64,
    replay: usize,
}

// Under equal log priors and zero noise, the standardized halving comparator compares the unrounded Q directly. Exact ties prefer the earlier edge, even if another action has a smaller ID.
fn replay(edges: &[Edge], best: u64, scale: f64) -> Result<usize> {
    let ((_, action), _) = ranked_argmax(
        edges
            .iter()
            .enumerate()
            .filter(|(_, e)| e.visits == best)
            .map(|(i, e)| ((i, e.action), if scale == 0. { 0. } else { e.q }, 0.)),
    )?;
    Ok(action)
}

fn evidence(tree: ModelOutcome<'_, usize, f64>) -> Result<Evidence> {
    let mut prior = None;
    let mut edges = Vec::new();
    let mut best = 0;
    for e in tree.allowed_edges() {
        if e.in_flight() != 0
            || e.visits == 0
            || e.prior <= 0.
            || *prior.get_or_insert(e.prior) != e.prior
        {
            return Err("expected uniform priors and completed visits on every action".into());
        }
        let q = e
            .value()
            .filter(|x| x.is_finite())
            .ok_or("missing finite Q")?;
        best = best.max(e.visits);
        edges.push(Edge {
            action: e.action,
            visits: e.visits,
            q,
        });
    }
    // Include every original candidate. The remaining shortlist directs allocation only.
    let all = tree.halving().map_or(edges.len() == 1, |h| {
        h.candidates().eq(edges.iter().map(|e| e.action))
    });
    let scale = tree.standardized_scale(best);
    if !all || !scale.is_finite() || scale < 0. {
        return Err("unsupported root ranking".into());
    }
    let replay = replay(&edges, best, scale)?;
    Ok(Evidence {
        edges,
        scale,
        replay,
    })
}

// Each cluster uses its earliest assigned training observation as a second identifier, independent of the cluster label.
pub(super) fn anchors(train: &[Row], id: &impl Fn(Frame) -> Result<usize>) -> Result<Vec<usize>> {
    let mut labels = vec![None; K];
    let mut remaining = K;
    for (i, row) in train.iter().enumerate() {
        let slot = labels.get_mut(id(row.observation)?).ok_or("bad cluster")?;
        if slot.is_none() {
            *slot = Some(i);
            remaining -= 1;
            if remaining == 0 {
                break;
            }
        }
    }
    labels
        .into_iter()
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| "empty cluster".into())
}

// One-based steps leave zero for unreachable roots. Until two frozen policies first disagree, both visit the same clusters on a paired start.
fn arrivals(
    path: Vec<usize>,
    lengths: impl IntoIterator<Item = usize>,
) -> Result<Vec<[usize; STARTS]>> {
    let mut path = path.into_iter();
    let mut first = vec![[0; STARTS]; K];
    for (i, n) in lengths.into_iter().enumerate() {
        for t in 1..=n {
            let s = path.next().ok_or("missing decision")?;
            let entry = first
                .get_mut(s)
                .and_then(|row| row.get_mut(i))
                .ok_or("bad arrival")?;
            if *entry == 0 {
                *entry = t;
            }
        }
    }
    if path.next().is_some() {
        return Err("unassigned decision".into());
    }
    Ok(first)
}

pub(crate) fn run(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    limit: usize,
    data: &Empirical,
    train: &[Row],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<()> {
    let graph = data.snapshot(0)?;
    let roots = budget::roots(&graph)?;
    let features = anchors(train, &id)?;
    let mut planner = prepared(&graph, VISITS)?;
    if planner.spec.noise != Noise::Zero || planner.config.transform != Transform::Standardized {
        return Err("expected standardized search with zero noise".into());
    }
    for packet in [1, 2, 4] {
        let mut details = Vec::with_capacity(K);
        let (rows, _) = inspect(&mut planner, &roots, seed, Some(33), packet, |tree, _| {
            details.push(evidence(tree)?);
            Ok(())
        })?;
        let actions: Vec<_> = rows.iter().map(|r| Some(r.action)).chain([None]).collect();
        let path = RefCell::new(Vec::new());
        let (report, _, _) = budget::deploy(env.clone(), seed, limit, &actions, |f| {
            let s = id(f)?;
            path.borrow_mut().push(s);
            Ok(s)
        })?;
        let first = arrivals(path.into_inner(), report.episodes().iter().map(|e| e.steps))?;
        let mut mismatches = 0;
        for (s, ((root, detail), arrived)) in rows.iter().zip(details).zip(first).enumerate() {
            let feature = features.get(s).ok_or("missing feature")?;
            mismatches += usize::from(root.action != detail.replay);
            println!(
                "{label},{packet},{s},{feature},{},{},{},{},{},{},{}",
                column(detail.edges.iter().map(|e| e.action)),
                column(detail.edges.iter().map(|e| e.visits)),
                column(detail.edges.iter().map(|e| e.q)),
                detail.scale,
                root.action,
                detail.replay,
                column(arrived)
            );
        }
        if mismatches != 0 {
            eprintln!("{label} packet {packet} replay mismatches {mismatches}/{K}");
        }
    }
    Ok(())
}

// Match the run and the first training index in every cluster. Both policies must choose actions observed there.
fn policies(line: &str, prefix: &str, graph: &Mdp) -> Result<Vec<[usize; 2]>> {
    let mut rows = line
        .trim_end()
        .strip_prefix(prefix)
        .ok_or("unexpected policy key or training anchors")?
        .split(',');
    let mut table = Vec::with_capacity(K);
    for s in 0..K {
        let (a, b) = rows
            .next()
            .and_then(|r| r.split_once(' '))
            .ok_or("missing action pair")?;
        let pair = [a.parse()?, b.parse()?];
        let legal = graph.legal(s).ok_or("missing cluster")?;
        if !pair.iter().all(|x| legal.contains(x)) {
            return Err("unsupported action".into());
        }
        table.push(pair);
    }
    if rows.next().is_some() {
        return Err("extra action pair".into());
    }
    Ok(table)
}

pub(super) fn load(key: &str, features: &str, graph: &Mdp) -> Result<Vec<[usize; 2]>> {
    let mut line = String::new();
    std::io::stdin().read_line(&mut line)?;
    policies(&line, &format!("{key},{features},"), graph)
}

pub(crate) fn fork(
    label: &str,
    seed: u64,
    env: impl Env<Observation = Frame, Action = usize, Reward = f64, Error = Error> + Clone,
    limit: usize,
    data: &Empirical,
    train: &[Row],
    id: impl Fn(Frame) -> Result<usize>,
) -> Result<()> {
    let graph = data.snapshot(0)?;
    let features = column(anchors(train, &id)?);
    for packet in [2, 4] {
        let key = format!("{label},{packet}");
        let table = load(&key, &features, &graph)?;
        let policy = |f: &Frame, _: &mut Rng| -> Result<_> {
            let s = id(*f)?;
            Ok(Decision {
                action: *table.get(s).ok_or("unknown cluster")?,
                info: s,
            })
        };
        for (start, episode) in EpisodeStart::sequence(seed + 3).take(STARTS).enumerate() {
            let crossed = episode.cross(env.clone(), policy, limit)?;
            let [[original, later], [once, fixed]] = crossed.paths;
            // Count only disagreements after the fork on each of the two Fixed continuations.
            let after_new = fixed
                .changes
                .checked_sub(usize::from(crossed.fork.is_some()))
                .ok_or("missing first change")?;
            let info = if let Some((frame, decision)) = crossed.fork {
                let [old, new] = decision.action;
                format!(
                    "{},{},{old},{new},{},{},{}",
                    crossed.common_steps + 1,
                    decision.info,
                    column(frame.position),
                    column(frame.delta),
                    column(frame.velocity)
                )
            } else {
                "0,,,,,,".to_owned()
            };
            println!(
                "{key},{start},{info},{},{},{},{},{},{after_new}",
                original.episode.reward,
                once.episode.reward,
                later.episode.reward,
                fixed.episode.reward,
                later.changes
            );
        }
    }
    Ok(())
}

#[test]
fn frozen_pairs_must_match_the_cluster_support_and_order() -> Result<()> {
    use arbolearn::rl::mdp::Branch;
    let mut states = vec![vec![vec![Branch::new(1., K, 0.)], vec![]]; K];
    states.push(vec![vec![], vec![]]);
    let graph = Mdp::new(0, states)?;
    let prefix = "panel,anchors,";
    let line = format!("{prefix}{}", vec!["0 0"; K].join(","));
    assert_eq!(policies(&line, prefix, &graph)?, vec![[0, 0]; K]);
    assert!(policies(&line, "panel,other,", &graph).is_err());
    assert!(policies(&line.replacen("0 0", "0 1", 1), prefix, &graph).is_err());
    assert!(policies(&format!("{line},0 0"), prefix, &graph).is_err());
    assert!(policies(prefix, prefix, &graph).is_err());
    Ok(())
}

#[test]
fn ranking_uses_visits_then_full_precision_then_edge_order() -> Result<()> {
    let mut edges = [
        Edge {
            action: 2,
            visits: 9,
            q: 1.,
        },
        Edge {
            action: 0,
            visits: 9,
            q: 1.,
        },
        Edge {
            action: 1,
            visits: 8,
            q: 99.,
        },
    ];
    assert_eq!(replay(&edges, 9, 1.)?, 2);
    let [_, b, _] = &mut edges;
    b.q = 1_f64.next_up();
    assert_eq!(replay(&edges, 9, 1.)?, 0);
    assert_eq!(replay(&edges, 9, 0.)?, 2);
    Ok(())
}

#[test]
fn revisiting_a_cluster_preserves_its_first_step_per_episode() -> Result<()> {
    let first = arrivals(vec![2, 3, 2, 3, 2, 4], [3, 3])?;
    let steps = |cluster: usize| first.get(cluster).and_then(|r| r.get(..3));
    assert_eq!(steps(2), Some([1, 2, 0].as_slice()));
    assert_eq!(steps(3), Some([2, 1, 0].as_slice()));
    assert_eq!(steps(4), Some([0, 3, 0].as_slice()));
    assert!(arrivals(vec![0], [2]).is_err());
    assert!(arrivals(vec![0, 1], [1]).is_err());
    Ok(())
}
