//! Change the selected Q on each visit and compare with the full initial
//! shortlist, including its cut flags and the bit pattern of every output.
use super::*;
use crate::{
    Config, Edge, Error, PackedTable, Root, RootPolicy, State, Transform,
    plan::{Plan, Precision},
};

// Recompute every score at every visit. Keep the original shortlist
// and use a stable sort in slot order for each immediate cut.
pub(in super::super) fn choose(
    d: Dims,
    row: usize,
    node: usize,
    tree: &[u32],
    data: &[Real],
    out: &mut [u32],
    scores: &mut [Real],
    params: &[u32],
    reals: &[Real],
    visit: u32,
    final_play: bool,
) -> usize {
    if node != row || params[HEADER + row + 2 * d.b] == 0 {
        let target = next_count(d, row, node, tree, visit);
        return select(
            d, row, node, tree, data, out, scores, reals, final_play, target,
        );
    }
    let width = params[HEADER + row + 2 * d.b] as usize;
    let slot = |a| row + (3 + d.a + a) * d.b;
    let mut keep = 0;
    if !final_play {
        for level in 0..d.levels {
            let pos = HEADER + row + (3 + 2 * level) * d.b;
            let end = params[pos];
            let count = params[pos + d.b];
            if d.reconsider && visit > end && visit - end == count {
                let most = (0..d.a)
                    .map(|a| visits(d, tree, row, a))
                    .max()
                    .unwrap_or_default();
                for a in 0..d.a {
                    if out[slot(a)] == 1 && visits(d, tree, row, a) < most {
                        out[slot(a)] = 2;
                    }
                }
            } else if !d.reconsider && visit == end {
                keep = count as usize;
            }
        }
    }
    let (winner, most, _) = improve(
        d, row, node, tree, data, out, scores, reals, width, final_play,
    );
    if keep != 0 {
        let mut live = (0..d.a).filter(|&a| out[slot(a)] == 1).collect::<Vec<_>>();
        // This reference uses small integer Qs. Widen the affine
        // score before sorting so even f32 preserves the noisy prior.
        #[allow(
            clippy::useless_conversion,
            reason = "this reference also runs with f32 trees"
        )]
        let key = |a| {
            let p = prob(d, data, row, a);
            let score = if d.standard {
                let child = link(d, tree, row, a);
                let player = tree[row + 2 * d.n] as usize;
                let q = data[child + (1 + 2 * d.p + player) * d.n];
                let (units, scale) = transform(d, row, scores, 0., 0., most);
                let base = p.ln() + halving::noise(d, row, reals, a);
                f64::from(scale * units).mul_add(f64::from(q), f64::from(base))
            } else {
                f64::from(scores[slot(a)])
            };
            (score, p)
        };
        live.sort_by(|&a, &b| {
            key(b)
                .partial_cmp(&key(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        for a in live.into_iter().skip(keep) {
            out[slot(a)] = 2;
        }
    }
    winner
}

#[test]
fn round_leader_uses_the_acting_player_before_a_delayed_cut() -> Result<(), Error> {
    let table = PackedTable::<Real>::new(&[0, 1].map(|player| {
        State {
            player,
            chance: false,
            value: vec![0., 0.],
            actions: [1., -1.]
                .into_iter()
                .map(|reward| {
                    Some(Edge {
                        prior: 1.,
                        reward: vec![reward, -reward],
                        child: player,
                        discount: 0.,
                    })
                })
                .collect(),
        }
    }))?;
    let roots = [Root::new(0), Root::new(1)];
    // Each action was expanded once. The last partial round keeps both
    // actions eligible, with opposite Q preferences for the two actors.
    let cfg = Config {
        budget: 3,
        root: Some(RootPolicy::Halving { candidates: 2 }),
        transform: Transform::Standardized,
        reconsider: true,
        ..Config::default()
    };
    let check = |out: Vec<crate::Outcome>| {
        assert_eq!(out[0].visits, [2, 1]);
        assert_eq!(out[1].visits, [1, 2]);
        assert_eq!(out[0].action, Some(0));
        assert_eq!(out[1].action, Some(1));
    };
    check(table.search(&roots, cfg)?);
    #[cfg(feature = "cuda")]
    check(table.cuda(0).search(&roots, cfg)?);
    Ok(())
}

#[test]
fn compact_rounds_match_every_rank_and_final_report() -> Result<(), Error> {
    for actions in [2, 3, 8, 17, 37] {
        let state = |kind| State {
            player: 0,
            chance: kind == 2,
            value: vec![0.125],
            actions: (0..actions)
                .map(|a| {
                    (kind != 1 || a % 7 != 0).then_some(Edge {
                        prior: if kind == 1 { (a % 5) as f64 } else { 1. },
                        reward: vec![0.],
                        discount: 1.,
                        child: 0,
                    })
                })
                .collect(),
        };
        let table = PackedTable::<Real>::new(&[state(0), state(1), state(2)])?;
        let roots = (0..=70)
            .map(|n| Root {
                state: if n % 11 == 0 { 2 } else { n % 2 },
                budget: Some((n * 2 + n % 3) as u32),
                seed: Some(63 + n as u64),
                exclude: if n % 4 == 1 { vec![1] } else { vec![] },
            })
            .collect::<Vec<_>>();
        for candidates in [1, 2, 7, actions as u32] {
            for reconsider in [false, true] {
                for transform in [Transform::Gumbel, Transform::Standardized] {
                    let cfg = Config {
                        budget: 137,
                        search_single_action: true,
                        root: Some(RootPolicy::Halving { candidates }),
                        gumbel_scale: if candidates == 7 { 0.6 } else { 0. },
                        transform,
                        reconsider,
                        root_scale_limit: std::num::NonZeroU32::new(3),
                        ..Config::default()
                    };
                    compare(&table, &roots, cfg)?;
                    if actions == 17 {
                        compare(
                            &table,
                            &roots,
                            Config {
                                max_depth: Some(1),
                                ..cfg
                            },
                        )?;
                    }
                }
            }
        }
    }
    Ok(())
}

fn compare(table: &PackedTable<Real>, roots: &[Root], cfg: Config) -> Result<(), Error> {
    let plan = Plan::new(table, roots, cfg)?;
    let params = &plan.params;
    let reals = Real::parameters(plan.reals);
    let d = dims(params);
    let mut tree = vec![0; plan.tree];
    let mut data = vec![0.; plan.data];
    let mut out = vec![0; plan.result];
    let mut scores = vec![0.; plan.scores];
    for row in 0..d.b {
        begin(
            d,
            row,
            params,
            &reals,
            &table.index,
            &table.weights,
            &table.values,
            &mut tree,
            &mut data,
            &mut out,
            &mut scores,
        );
    }
    let mut flags = out.clone();
    let mut full = scores.clone();
    for row in 0..d.b {
        let width = params[HEADER + row + 2 * d.b];
        let mut used = 0;
        let mut skipped = None;
        let budget = params[HEADER + row + d.b];
        for visit in 0..budget {
            // The bandit can finish all its remaining visits as soon as
            // the first round has expanded every initial candidate.
            if d.depth == 1 && width > 0 && visit == width {
                let mut fast = tree.clone();
                let mut labels = out.clone();
                let mut report = scores.clone();
                let done = next_visit(
                    d,
                    row,
                    params,
                    &reals,
                    &mut fast,
                    &data,
                    &mut labels,
                    &mut report,
                    visit - 1,
                );
                assert_eq!(done, budget);
                skipped = Some((fast, labels, report));
            }
            // A short first round just consumes the prefix. Its plan can
            // contain a cut at zero that neither descent should execute.
            let expected = if visit < width {
                flags[row + (3 + visit as usize) * d.b] as usize
            } else {
                choose(
                    d, row, row, &tree, &data, &mut flags, &mut full, params, &reals, visit, false,
                )
            };
            let slot = |a| row + (3 + d.a + a) * d.b;
            // Infer the round from actual counts, independently of the
            // schedule's position arithmetic. An immediate cut still
            // needs all scores, even if every count is the same.
            let live = (0..d.a).filter(|&a| flags[slot(a)] == 1);
            let skip_scores = width > 1 && visit >= width && live.clone().count() > 1 && {
                let n = visits(d, &tree, row, expected);
                let forced = live
                    .clone()
                    .all(|a| a == expected || visits(d, &tree, row, a) > n);
                let opening = d.standard
                    && (d.reconsider
                        || !(0..d.levels)
                            .any(|i| params[HEADER + row + (3 + 2 * i) * d.b] == visit))
                    && live.clone().all(|a| visits(d, &tree, row, a) == n);
                forced || opening
            };
            if skip_scores {
                for a in live.clone() {
                    scores[slot(a)] = Real::NAN;
                }
            }
            let action = first_action(
                d,
                row,
                params,
                &reals,
                &tree,
                &data,
                &mut out,
                &mut scores,
                visit,
            );
            assert_eq!(action, expected, "row={row} visit={visit} {cfg:?}");
            if skip_scores {
                assert!(live.clone().all(|a| scores[slot(a)].is_nan()));
            }
            for a in 0..d.a {
                assert_eq!(out[slot(a)], flags[slot(a)]);
            }
            let mut child = link(d, &tree, row, action);
            if child == 0 {
                used += 1;
                child = allocate_node(d, &mut tree, row, true, used);
                tree[row + 6 * d.n + action * d.edges] = child as u32;
            }
            tree[child + 4 * d.n] += 1;
            if d.depth > 1 || tree[child + 4 * d.n] == 1 {
                data[child + 3 * d.n] = match row % 5 {
                    0 => -0.,
                    1 if action == 1 => -1000.,
                    _ => ((visit as usize + 5 * action) % 11) as Real - 5.,
                };
            }
        }
        finish(d, row, &tree, &data, &mut flags, &mut full, params, &reals);
        finish(d, row, &tree, &data, &mut out, &mut scores, params, &reals);
        if let Some((fast, mut labels, mut report)) = skipped {
            assert_eq!(tree, fast, "row={row} {cfg:?}");
            finish(
                d,
                row,
                &fast,
                &data,
                &mut labels,
                &mut report,
                params,
                &reals,
            );
            assert_eq!(labels[row], flags[row]);
            for i in (row..report.len()).step_by(d.b) {
                assert_eq!(report[i].to_bits(), full[i].to_bits(), "row={row} {cfg:?}");
            }
        }
    }
    assert_eq!(out, flags, "{cfg:?}");
    for (a, b) in scores.iter().zip(&full) {
        assert_eq!(a.to_bits(), b.to_bits(), "{cfg:?}");
    }
    Ok(())
}
