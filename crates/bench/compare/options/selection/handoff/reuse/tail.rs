//! When a wide menu no longer fits, fund complete rounds on its parents.
//! All policies here use only validation draws. The model audit runs last.
use super::{
    BranchSamples, CAPS, Combined, Demonstration, Draw, Mdp, Menu, NAMES, RangeInclusive, Result,
    Study, Target, Test, View, distinct, exact, masked_argmax, run,
};

struct Choices {
    parents: [f64; 3],
    adjusted: [f64; 5],
    wide: usize,
    incumbent: usize,
    extend: usize,
    anchored: usize,
    stable: usize,
    weakest: f64,
}

fn average(xs: impl Iterator<Item = f64>) -> Result<f64> {
    let mut total = BranchSamples::new();
    for x in xs {
        total.observe(x)?;
    }
    Ok(total.branch(())?.value)
}

// Freeze both arms before testing sensitivity. A single comparison covers
// every deletion because dropping the largest gain is least favorable.
fn weakest(wide: &[Draw], candidate: usize, incumbent: usize) -> Result<f64> {
    if wide.len() < 2 || candidate == incumbent {
        return Ok(0.);
    }
    let gains = wide.iter().map(|d| d.gains[candidate] - d.gains[incumbent]);
    let (best, _) = gains
        .clone()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.total_cmp(b))
        .ok_or("empty paired stream")?;
    average(
        gains
            .enumerate()
            .filter_map(|(i, x)| (i != best).then_some(x)),
    )
}

fn decide(wide: &[Draw], tail: &[Draw]) -> Result<Choices> {
    if wide.is_empty() && tail.is_empty() {
        return Err("no validation samples".into());
    }
    let common = Test::means(wide)?;
    let mut parents = [0.; 3];
    for (i, value) in parents.iter_mut().enumerate() {
        *value = average(wide.iter().chain(tail).map(|d| d.gains[i]))?;
    }
    let (incumbent, _) = masked_argmax(&parents, None, None)?;
    let (winner, _) = masked_argmax(&common, None, None)?;
    // The first readout leaves the wider winner intact when it is a new
    // action. Otherwise it uses every available draw for the old actions.
    let extend = if winner >= parents.len() {
        winner
    } else {
        incumbent
    };
    let mut adjusted = common;
    adjusted[..3].copy_from_slice(&parents);
    // Evaluate an extra priority relative to its first policy. An exact
    // duplicate inherits its parent's score, including the cheaper rounds.
    if !tail.is_empty() && !wide.is_empty() {
        for (extra, parent) in [(3, 1), (4, 2)] {
            let delta = average(wide.iter().map(|d| d.gains[extra] - d.gains[parent]))?;
            adjusted[extra] = parents[parent] + delta;
        }
    }
    let anchored = if wide.is_empty() {
        incumbent
    } else {
        masked_argmax(&adjusted, None, None)?.0
    };
    let weakest = weakest(wide, anchored, incumbent)?;
    // A diagnostic veto, with no claim of statistical coverage.
    let stable = if weakest > 0. { anchored } else { incumbent };
    Ok(Choices {
        parents,
        adjusted,
        wide: winner,
        incumbent,
        extend,
        anchored,
        stable,
        weakest,
    })
}

fn spent(draws: &[Draw]) -> usize {
    draws.iter().map(|d| d.paid.steps).sum()
}

fn calls(draws: &[Draw]) -> usize {
    draws.iter().map(|d| d.paid.decisions).sum()
}

pub(in super::super::super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    paths: &[Demonstration<usize>],
) -> Result<()> {
    let menu = Menu::fit(paths)?;
    let Some(route) = distinct(&menu, paths)? else {
        // No added arm can enter the menu. This is the population counted
        // in the denominators, excluded from the paired comparison.
        println!("{name},{block},false{}", ",".repeat(COLUMNS.len()));
        return Ok(());
    };
    let pair = Combined::new(&menu.o, &route)?;
    let c = Test {
        menu: &menu,
        pair: Some(pair.clone()),
        expanded: false,
    };
    let h = Test {
        menu: &menu,
        pair: Some(pair),
        expanded: true,
    };
    let mut results = Vec::new();
    let mut wide = Vec::new();
    let mut narrow = Vec::new();
    for cap in CAPS {
        let full = h.charged(task, block, cap, &mut wide)?;
        let mut more = Vec::new();
        let tail = c.charged_from(task, block, cap - spent(full), full.len(), &mut more)?;
        let pick = decide(full, tail)?;
        assert!(cap - spent(full) - spent(tail) < c.reserve());

        // Audit the counterfactual from scratch. These samples never enter decide().
        let base = c.charged(task, block, cap, &mut narrow)?;
        let prefix = full.iter().chain(tail);
        assert!(base.len() >= full.len() + tail.len());
        for (i, (x, y)) in prefix.zip(base).enumerate() {
            assert_eq!(
                x.common.map(|s| s.value.to_bits()),
                y.common.map(|s| s.value.to_bits())
            );
            assert!(x.paid.steps >= y.paid.steps);
            if i >= full.len() {
                assert_eq!(x.paid.steps, y.paid.steps);
            }
        }
        let [_, o, k] = pick.parents;
        let [_, _, _, ok, ko] = pick.adjusted;
        let picks = [
            pick.wide,
            pick.incumbent,
            pick.extend,
            pick.anchored,
            pick.stable,
        ]
        .map(|i| NAMES[i])
        .join(",");
        results.push(format!(
            "{cap},{},{},{},{},{},{},{},{},{},{o},{k},{ok},{ko},{picks},{}",
            base.len(),
            spent(base),
            c.pick(base)?,
            full.len(),
            spent(full),
            calls(full),
            tail.len(),
            spent(tail),
            calls(tail),
            pick.weakest
        ));
    }
    let fit = exact(&menu, Some(&route), model, project)?;
    for row in results {
        println!("{name},{block},true,{fit},{row}");
    }
    Ok(())
}

const COLUMNS: [&str; 27] = [
    "o",
    "k",
    "u_j",
    "o_j",
    "k_j",
    "ok_j",
    "ko_j",
    "cap",
    "c_n",
    "c_spent",
    "c_pick",
    "h_n",
    "h_spent",
    "h_calls",
    "tail_n",
    "tail_spent",
    "tail_calls",
    "o_gain",
    "k_gain",
    "ok_gain",
    "ko_gain",
    "h_pick",
    "parent_pick",
    "extend_pick",
    "anchor_pick",
    "stable_pick",
    "weakest",
];

fn panel(range: RangeInclusive<u64>) -> Result<()> {
    println!("\ntask,block,paired,{}", COLUMNS.join(","));
    run(range, Study::Tail)
}

#[test]
#[ignore = "small independent panel"]
fn smoke() -> Result<()> {
    panel(1800..=1800)
}

#[test]
#[ignore = "recover every earlier decomposition case"]
fn replay() -> Result<()> {
    panel(1601..=1728)
}

#[test]
#[ignore = "fresh first half"]
fn first() -> Result<()> {
    panel(1801..=1864)
}

#[test]
#[ignore = "fresh second half"]
fn second() -> Result<()> {
    panel(1865..=1928)
}

fn row(gains: [f64; 5]) -> Draw {
    Draw {
        gains,
        paid: Default::default(),
        common: Default::default(),
        separate: Default::default(),
    }
}

#[test]
fn exact_children_remain_tied_after_more_parent_evidence() -> Result<()> {
    let same = [row([0., 1., 2., 1., 2.])];
    let tail = [row([0., 3., -4., 0., 0.])];
    let q = decide(&same, &tail)?;
    assert_eq!(q.wide, 2);
    assert_eq!(q.parents, [0., 2., -1.]);
    assert_eq!(q.adjusted, [0., 2., -1., 2., -1.]);
    assert_eq!((q.extend, q.anchored, q.stable), (1, 1, 1));
    assert_eq!(decide(&[], &tail)?.anchored, 1);
    assert!(decide(&[], &[]).is_err());
    Ok(())
}

#[test]
fn unchanged_menu_and_a_single_pivotal_rollout() -> Result<()> {
    let full = [row([0., 2., 1., 5., 3.]), row([0., 2., 1., 2., 1.])];
    let q = decide(&full, &[])?;
    assert_eq!((q.wide, q.anchored, q.extend), (3, 3, 3));
    assert_eq!(q.weakest, 0.);
    assert_eq!(q.stable, 1);
    Ok(())
}

#[test]
fn leave_one_out_matches_explicit_deletions_with_signed_gains() -> Result<()> {
    let draws = [4., -2., 7., 3., 5.].map(|x| row([0., 1., -1., x + 1., -1.]));
    let weakest = (0..draws.len())
        .map(|j| {
            average(
                draws
                    .iter()
                    .enumerate()
                    .filter_map(|(i, d)| (i != j).then_some(d.gains[3] - d.gains[1])),
            )
        })
        .collect::<Result<Vec<_>>>()?
        .into_iter()
        .min_by(f64::total_cmp)
        .ok_or("no estimates")?;
    let q = decide(&draws, &[])?;
    assert_eq!(q.weakest, weakest);
    assert_eq!((q.stable, q.incumbent), (3, 1));
    Ok(())
}
