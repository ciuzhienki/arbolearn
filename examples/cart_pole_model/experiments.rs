//! Treatment lists and planned contrasts for the paired budget studies.

use super::*;

pub(crate) fn run(replay: bool) -> Result<()> {
    let (first, start) = if replay { (1000, 81173) } else { (2000, 77531) };
    let mut cases = PAIRS
        .into_iter()
        .flat_map(|case| [(case, 8), (case, 32)])
        .collect::<Vec<_>>();
    let mut contrasts = (0..PAIRS.len())
        .map(|i| (2 * i, 2 * i + 1))
        .collect::<Vec<_>>();
    if !replay {
        contrasts.push((cases.len() - 1, cases.len()));
        cases.push((Both, 128));
    }
    experiment(first, start, &cases, &contrasts)
}

pub(crate) fn positions() -> Result<()> {
    let cases = [Original, PositionOnly, RestOnly, Translated]
        .into_iter()
        .flat_map(|case| [(case, 8), (case, 32)])
        .collect::<Vec<_>>();
    experiment(
        2000,
        77531,
        &cases,
        &[(0, 1), (2, 3), (4, 5), (6, 7), (1, 3), (1, 5), (1, 7)],
    )
}

pub(crate) fn boundaries(confirm: bool) -> Result<()> {
    let cases = [Both, Boundary, BoundaryPosition]
        .into_iter()
        .flat_map(|t| [(t, 8), (t, 32), (t, 128)])
        .collect::<Vec<_>>();
    let (first, start) = if confirm {
        (3000, 64873)
    } else {
        (2000, 77531)
    };
    experiment(
        first,
        start,
        &cases,
        &[(1, 2), (4, 5), (7, 8), (2, 5), (2, 8)],
    )
}

pub(crate) fn sensitivity(confirm: bool) -> Result<()> {
    let (first, start) = if confirm {
        (3000, 64873)
    } else {
        (2000, 77531)
    };
    let cases = [Both, Penalty(0.25), Penalty(1.), Baseline]
        .into_iter()
        .flat_map(|t| [(t, 8), (t, 32), (t, 128)])
        .collect::<Vec<_>>();
    experiment(
        first,
        start,
        &cases,
        &[(1, 2), (4, 5), (7, 8), (10, 11), (2, 5), (2, 8), (2, 11)],
    )
}

pub(crate) fn priors(confirm: bool) -> Result<()> {
    let (first, start) = if confirm {
        (3000, 64873)
    } else {
        (2000, 77531)
    };
    use PriorScope::{All, Interior, Root};
    let cases = [
        Both,
        Prior(Interior, 1.),
        Prior(Root, 1.),
        Prior(All, 1.),
        Prior(Interior, 4.),
    ]
    .into_iter()
    .flat_map(|t| [(t, 8), (t, 32), (t, 128)])
    .collect::<Vec<_>>();
    compare_priors(first, start, &cases)
}

pub(crate) fn split_priors() -> Result<()> {
    // Fix both temperatures before looking at this set of fits and
    // apply exactly the same two rules at every search budget.
    let cases = [
        Both,
        Prior(PriorScope::Root, 1.),
        Prior(PriorScope::Interior, 4.),
        SplitPrior(1., 4., None),
    ]
    .into_iter()
    .flat_map(|t| [(t, 8), (t, 32), (t, 128)])
    .collect::<Vec<_>>();
    compare_priors(84000, 981047, &cases)
}

// A new series of fits for a full budget curve, including the
// intermediate and extrapolated budgets absent from the first panel.
pub(crate) fn curve() -> Result<()> {
    doubling(95000, 991027, [Both, SplitPrior(1., 4., None)], 1..=9)
}

// Fix the horizon after the 95007 replay. Keep training seeds and real
// starts separate. Include one budget beyond those used for diagnosis.
pub(crate) fn tail_confirm() -> Result<()> {
    doubling(
        109000,
        1009037,
        [
            SplitPrior(1., 4., None),
            SplitPrior(1., 4., NonZeroU32::new(16)),
        ],
        7..=10,
    )
}

fn doubling(
    first: u64,
    start: u64,
    [a, b]: [Treatment; 2],
    powers: impl Iterator<Item = u32>,
) -> Result<()> {
    let mut cases = Vec::new();
    let mut contrasts = Vec::new();
    for power in powers {
        let budget = 1 << power;
        let i = cases.len();
        cases.extend([(a, budget), (b, budget)]);
        contrasts.push((i, i + 1));
        if i > 0 {
            contrasts.extend([(i - 2, i), (i - 1, i + 1)]);
        }
    }
    experiment(first, start, &cases, &contrasts)
}

fn compare_priors(first: u64, start: u64, cases: &[(Treatment, u32)]) -> Result<()> {
    let mut comparisons = Vec::new();
    for k in (0..cases.len()).step_by(3) {
        comparisons.extend([(k, k + 1), (k + 1, k + 2)]);
        if k > 0 {
            comparisons.extend([(0, k), (1, k + 1), (2, k + 2)]);
        }
    }
    experiment(first, start, cases, &comparisons)
}

pub(crate) fn traces() -> Result<()> {
    let mut cases = Vec::new();
    let mut comparisons = Vec::new();
    for treatment in [
        Original,
        OriginalTrace(0.),
        OriginalTrace(0.5),
        OriginalTrace(0.9),
        Both,
        Trace(0.),
        Trace(0.5),
        Trace(0.9),
    ] {
        let i = cases.len();
        cases.extend([(treatment, 8), (treatment, 32)]);
        comparisons.push((i, i + 1));
        if i % 8 != 0 {
            comparisons.push(((i / 8) * 8 + 1, i + 1));
        }
    }
    experiment(2000, 77531, &cases, &comparisons)
}

pub(crate) fn rules() -> Result<()> {
    let cases = [Both, Gumbel, Uct, Puct, Regularized]
        .into_iter()
        .flat_map(|t| [(t, 32), (t, 128)])
        .collect::<Vec<_>>();
    experiment(
        2000,
        77531,
        &cases,
        &[
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (8, 9),
            (1, 3),
            (1, 5),
            (1, 7),
            (1, 9),
        ],
    )
}

pub(crate) fn depth() -> Result<()> {
    // Same fits and evaluation states. Only the upper bound on a path changes.
    let cases = [
        (Original, 32),
        (OriginalDepth(4), 32),
        (OriginalDepth(8), 32),
        (Both, 32),
        (Both, 128),
        (BothDepth(4), 128),
        (BothDepth(8), 128),
        (BothDepth(16), 128),
        (BothDepth(32), 128),
        (BothPhysics, 128),
    ];
    experiment(
        2000,
        77531,
        &cases,
        &[
            (0, 1),
            (0, 2),
            (3, 4),
            (4, 5),
            (4, 6),
            (4, 7),
            (4, 8),
            (4, 9),
        ],
    )
}
