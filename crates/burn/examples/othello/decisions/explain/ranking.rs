//! Learn a rule for choosing among visited actions at a fixed search budget.
//! Labels come from separate solved roots. Evaluation reads only tree evidence.

use super::*;
use arbolearn::{
    rl::linear::{
        Linear,
        tree::{self, CoverageFeatures, Features, ProfileFeatures},
    },
    root::preferred_maxima,
};

#[path = "ranking/cross.rs"]
mod cross;

struct ModelWeights {
    base: Heads<7>,
    profile: Heads<9>,
    count: Heads<17>,
    coverage: Heads<12>,
}

struct Heads<const N: usize> {
    advantages: Linear<N, 2>,
    policy: Option<Linear<N, 1>>,
    policy_roots: usize,
    preferences: Option<Linear<N, 1>>,
    preference_roots: usize,
}

const PENALTY: f64 = 0.25;
const METHODS: [&str; 17] = [
    "played",
    "fit-outcome",
    "fit-optimal",
    "fit-policy",
    "fit-preferences",
    "profile-outcome",
    "profile-optimal",
    "profile-policy",
    "profile-preferences",
    "count-outcome",
    "count-optimal",
    "count-policy",
    "count-preferences",
    "coverage-outcome",
    "coverage-optimal",
    "coverage-policy",
    "coverage-preferences",
];
const COUNT: usize = METHODS.len();

// All variants observe the same trees and use the same labels.
fn profile([a, b, c, d, e, f, g, h, i, ..]: CoverageFeatures) -> ProfileFeatures {
    [a, b, c, d, e, f, g, h, i]
}

fn base([prior, visits, q, shallow, mixed, deep, played, ..]: CoverageFeatures) -> Features {
    [prior, visits, q, shallow, mixed, deep, played]
}

// An early reply can move a one-visit estimate considerably. Let the
// fitted slopes vary with inverse square root visits, retaining a free
// intercept on this extra basis. The visits are adaptively allocated,
// so this factor is a feature and carries no confidence guarantee.
fn by_count(x: ProfileFeatures) -> [f64; 17] {
    let [prior, visits, q, shallow, mixed, deep, played, own, others] = x;
    let c = (-0.5 * visits).exp();
    [
        prior,
        visits,
        q,
        shallow,
        mixed,
        deep,
        played,
        own,
        others,
        c,
        c * prior,
        c * q,
        c * shallow,
        c * mixed,
        c * deep,
        c * own,
        c * others,
    ]
}

#[cfg_attr(test, derive(Debug, PartialEq))]
struct Root {
    played: Move,
    actions: Vec<(Move, CoverageFeatures)>,
}

impl Root {
    fn read(tree: &Search<Board>) -> Result<Self> {
        let out = tree.outcome();
        let played = out.played_action().ok_or("missing recommendation")?;
        let actions = out
            .tree_evidence_profiles(tree::coverage_profiles())?
            .into_iter()
            .map(|(a, row)| (a, tree::coverage_features(row)))
            .collect();
        Ok(Self { played, actions })
    }

    fn labels(&self, case: &Case) -> Result<Vec<(CoverageFeatures, [f64; 2])>> {
        self.actions
            .iter()
            .map(|&(a, features)| {
                let v = score_for(case, a)?;
                Ok((features, [f64::from(v), f64::from(v == case.best)]))
            })
            .collect()
    }

    fn choose(&self, model: Option<&ModelWeights>) -> Result<[Move; COUNT]> {
        let Some(model) = model else {
            return Ok([self.played; COUNT]);
        };
        let [v, h, p, b] = model.base.choose(self, base)?;
        let [pv, ph, pp, pb] = model.profile.choose(self, profile)?;
        let [wv, wh, wp, wb] = model.coverage.choose(self, std::convert::identity)?;
        let [cv, ch, cp, cb] = model.count.choose(self, |x| by_count(profile(x)))?;
        Ok([
            self.played,
            v,
            h,
            p,
            b,
            pv,
            ph,
            pp,
            pb,
            cv,
            ch,
            cp,
            cb,
            wv,
            wh,
            wp,
            wb,
        ])
    }
}

impl<const N: usize> Heads<N> {
    fn choose(&self, row: &Root, inputs: fn(CoverageFeatures) -> [f64; N]) -> Result<[Move; 4]> {
        // Share a single traversal across all four heads. Compare logits
        // directly to preserve close decisions. The uniform reference is
        // implicit because the prior is already an input feature.
        let scores = row.actions.iter().map(|&(a, x)| {
            let x = inputs(x);
            let [value, hit] = self.advantages.predict(x);
            let [logit] = self.policy.as_ref().map_or([0.], |fit| fit.predict(x));
            let [preference] = self.preferences.as_ref().map_or([0.], |fit| fit.predict(x));
            (a, [value, hit, logit, preference])
        });
        Ok(preferred_maxima(row.played, scores)?)
    }
}

type Indexed<'a> = (usize, &'a Case);

fn training_roots(cases: &[Case]) -> Vec<Indexed<'_>> {
    // Constant labels have no within-root signal for any of these fits.
    // Only the training panel can inspect outcomes before the search.
    cases
        .iter()
        .enumerate()
        .filter(|(_, c)| c.informative())
        .collect()
}

fn evidence<M>(
    network: &Prediction<M, Planes>,
    cases: &[Indexed<'_>],
    budget: u32,
    views: Views,
    block: usize,
) -> Result<Vec<Root>> {
    let mut rows = Vec::with_capacity(cases.len());
    for chunk in cases.chunks(block) {
        // Keep original seeds across filters and block boundaries. A fresh
        // model marks precisely the first prediction batch as root views.
        let positions = chunk
            .iter()
            .map(|&(seed, c)| (seed as u64, position(Mode::Pgx, c)))
            .collect::<Vec<_>>();
        let mut plan = planner(Model::new(network).with_views(views), Mode::Pgx, budget);
        let trees = plan.search_batch(positions.iter().map(|(seed, p)| (*seed, p)))?;
        if trees.len() != chunk.len() {
            return Err("incomplete evidence block".into());
        }
        for tree in &trees {
            rows.push(Root::read(tree)?);
        }
    }
    Ok(rows)
}

fn fit(rows: &[Root], cases: &[Indexed<'_>]) -> Result<Option<ModelWeights>> {
    if rows.len() != cases.len() {
        return Err("incomplete calibration roots".into());
    }
    let data = rows
        .iter()
        .zip(cases)
        .filter(|(r, (_, c))| r.actions.len() >= 2 && c.informative())
        .map(|(r, (_, c))| r.labels(c))
        .collect::<Result<Vec<_>>>()?;
    if data.is_empty() {
        // No informative root offered alternatives. Keep the played move.
        return Ok(None);
    }
    Ok(Some(ModelWeights {
        base: fit_transform(&data, base)?,
        profile: fit_transform(&data, profile)?,
        count: fit_transform(&data, |x| by_count(profile(x)))?,
        coverage: fit_heads(&data)?,
    }))
}

fn fit_transform<const N: usize>(
    data: &[Vec<(CoverageFeatures, [f64; 2])>],
    inputs: fn(CoverageFeatures) -> [f64; N],
) -> Result<Heads<N>> {
    let rows = data
        .iter()
        .map(|row| row.iter().map(|&(x, y)| (inputs(x), y)).collect())
        .collect::<Vec<_>>();
    fit_heads(&rows)
}

fn fit_heads<const N: usize>(data: &[Vec<([f64; N], [f64; 2])>]) -> Result<Heads<N>> {
    let advantages = Linear::fit_advantages(data.iter().map(Vec::as_slice), PENALTY)?;
    // No supported optimal move means there is no teacher distribution
    // for this root. The other fits can still use its outcome contrasts.
    let supported = data
        .iter()
        .filter(|r| r.iter().any(|(_, [_, hit])| *hit > 0.));
    let policy_roots = supported.clone().count();
    let policy = if policy_roots == 0 {
        None
    } else {
        Some(Linear::fit_uniform_policy(
            supported.map(|r| r.iter().map(|&(x, [_, hit])| (x, hit))),
            PENALTY,
        )?)
    };
    let comparisons = data
        .iter()
        .filter(|r| {
            r.windows(2)
                .any(|pair| matches!(pair, [(_, [a,_]), (_, [b,_])] if a != b))
        })
        .map(|row| row.iter().map(|&(x, [v, _])| (x, v)).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let preference_roots = comparisons.len();
    let preferences = if comparisons.is_empty() {
        None
    } else {
        Some(Linear::fit_preferences(
            comparisons.iter().map(Vec::as_slice),
            PENALTY,
        )?)
    };
    Ok(Heads {
        advantages,
        preferences,
        preference_roots,
        policy,
        policy_roots,
    })
}

fn report<const N: usize>(
    prefix: &str,
    model: Option<&Heads<N>>,
    budget: u32,
    calibration: &[Case],
) {
    println!(
        "{prefix}ranking budget={budget} roots={} penalty={PENALTY} weights={:?}",
        calibration.len(),
        model.map(|m| m.advantages.weights())
    );
    println!(
        "{prefix}policy_rank budget={budget} roots={} weights={:?}",
        model.map_or(0, |m| m.policy_roots),
        model.and_then(|m| m.policy.as_ref()).map(Linear::weights)
    );
    println!(
        "{prefix}preference_rank budget={budget} roots={} weights={:?}",
        model.map_or(0, |m| m.preference_roots),
        model
            .and_then(|m| m.preferences.as_ref())
            .map(Linear::weights)
    );
}

pub(in super::super::super) fn rank(
    agent: &Agent,
    test: &[Case],
    budgets: &[u32],
    labels: calibration::Labels<'_>,
    views: Views,
    errors: bool,
) -> Result<()> {
    let calibration = labels.rows;
    // A single row can select a matrix-vector kernel with a different
    // summation order. Keep inference shape fixed even in the final block.
    let net = super::super::super::distill::frozen(agent)?.with_batch_size(128)?;
    let mut previous = vec![[None; COUNT]; test.len()];
    let train = training_roots(calibration);
    let evaluation = test.iter().enumerate().collect::<Vec<_>>();
    // Keep only the resulting feature rows between blocks of trees.
    const BLOCK: usize = 512;
    for &budget in budgets {
        let rows = match labels.folds {
            Some(folds) => cross::evidence_for_folds(&net, &train, folds, budget, views, BLOCK)?,
            None => evidence(&net, &train, budget, views, BLOCK)?,
        };
        let model = fit(&rows, &train)?;
        drop(rows);
        report("", model.as_ref().map(|m| &m.base), budget, calibration);
        report(
            "profile_",
            model.as_ref().map(|m| &m.profile),
            budget,
            calibration,
        );
        report(
            "count_",
            model.as_ref().map(|m| &m.count),
            budget,
            calibration,
        );
        report(
            "coverage_",
            model.as_ref().map(|m| &m.coverage),
            budget,
            calibration,
        );
        // Commit all choices before reading any scores in the test panel.
        let picks = evidence(&net, &evaluation, budget, views, BLOCK)?
            .iter()
            .map(|row| row.choose(model.as_ref()))
            .collect::<Result<Vec<_>>>()?;
        let mut stats: [Scores; COUNT] = std::array::from_fn(|_| Scores::default());
        for ((case, before), moves) in test.iter().zip(&mut previous).zip(picks) {
            let [original, ..] = moves;
            let base = score_for(case, original)?;
            for ((metric, prior), pick) in stats.iter_mut().zip(before).zip(moves) {
                let v = score_for(case, pick)?;
                metric.add(pick, original, v, base, case.best, prior.replace(v));
            }
        }
        for (metric, name) in stats.into_iter().zip(METHODS) {
            metric.report(name, budget, test.len())
        }
    }
    if errors {
        training::report_errors(&net, test, views)?;
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn rankers_share_searches_and_only_need_training_labels_for_fitting() -> Result<()> {
    let cases = dataset(10, 1817)?;
    let (train, test) = cases.split_at(6);
    let views = Views::default();
    let device = default_device();
    let model = ResidualNet::new(config(4, 0), &device, 1294)?;
    let agent = PolicyValue::for_mover(model, Planes, &device, 0.002)?;
    let net = super::super::super::distill::frozen(&agent)?.with_batch_size(8)?;
    let train = training_roots(train);
    let test = test.iter().enumerate().collect::<Vec<_>>();
    let forced = evidence(&net, &train, 1, views, 2)?;
    assert!(fit(&forced, &train)?.is_none());
    for row in &forced {
        assert_eq!(row.choose(None)?, [row.played; COUNT]);
    }
    let roots = evidence(&net, &train, 16, views, train.len())?;
    assert_eq!(roots, evidence(&net, &train, 16, views, 2)?);
    let weights = fit(&roots, &train)?.ok_or("no training pairs")?;
    assert!(fit(&roots, &test).is_err());
    for row in evidence(&net, &test, 16, views, 3)? {
        let choices = row.choose(Some(&weights))?;
        assert_eq!(choices[0], row.played);
        for a in choices {
            assert!(row.actions.iter().any(|v| v.0 == a));
        }
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn constant_labels_among_visited_moves_keep_the_recommendation() -> Result<()> {
    let mut case = dataset(1, 1817)?.pop().ok_or("missing root")?;
    // The only optimal action was never visited. Both fitted labels
    // are constant at first, then only the optimality label stays flat.
    case.outcomes = vec![(0, 1), (1, -1), (2, -1)];
    case.best = 1;
    let row = Root {
        played: 2,
        actions: vec![(1, [1.; 12]), (2, [0.; 12])],
    };
    let choose = |case: &Case| -> Result<_> {
        let fit = fit(std::slice::from_ref(&row), &[(0, case)])?;
        row.choose(Some(&fit.ok_or("missing contrasts")?))
    };
    assert_eq!(choose(&case)?, [2; COUNT]);
    case.outcomes = vec![(0, 1), (1, 0), (2, -1)];
    assert_eq!(
        choose(&case)?,
        [2, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1, 1, 2, 2, 1]
    );
    case.outcomes = vec![(0, 0), (1, 1), (2, -1)];
    assert_eq!(
        choose(&case)?,
        [2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    Ok(())
}

#[cfg(test)]
#[test]
fn training_filter_preserves_seed_and_order_without_requiring_a_pair() -> Result<()> {
    let mut cases = dataset(4, 31117)?;
    for case in cases.iter_mut().step_by(2) {
        for (_, score) in &mut case.outcomes {
            *score = case.best;
        }
    }
    let train = training_roots(&cases);
    assert!(train.iter().map(|(seed, _)| *seed).eq([1, 3]));
    assert!(fit(&[], &[])?.is_none());
    Ok(())
}

#[cfg(test)]
#[test]
fn count_basis_keeps_original_evidence_and_decays_with_visits() {
    for n in [1., 4., 100., 1024., u64::MAX as f64] {
        let raw = [0.3, n.ln(), 1., 2., 3., 4., 1., 5., 6.];
        let x = by_count(raw);
        assert!(x.starts_with(&raw));
        for (i, value) in [1., 0.3, 1., 2., 3., 4., 5., 6.].into_iter().enumerate() {
            assert!((x[9 + i] * n.sqrt() - value).abs() < 1e-13);
        }
    }
}
