//! Fit a root scorer from a fixed set of search measurements.
//!
//! These feature sets are research examples. The scorer does not guarantee an improvement over the original recommendation.
//!
//! Use disjoint decisions for fitting and evaluation. Changing the search
//! budget, allocation or predictor can change the meaning of the features.
//! Retest the scorer when any of those changes. For other features or
//! backups, supply a closure directly to [`TreeSelector::new`].

use super::Linear;
use crate::root::{Rule, TreeProfile, TreeRule};
use crate::search::{TreeEvidence, TreeSelector};

/// Log prior, log count, search Q, three alternative backups and an
/// indicator for the original recommendation. See [`features`].
pub type Features = [f64; 7];

/// Greedy with prediction retention, followed by visit backups with
/// trace decay one half and zero. Chance nodes use the observed support,
/// so a simulator need not provide predictions for afterstates.
#[must_use]
pub fn rules() -> [TreeRule; 3] {
    let visits = TreeRule::from(Rule::Visits);
    [
        TreeRule {
            keep_prediction: true,
            ..Rule::GREEDY.into()
        },
        visits.with_trace_decay(0.5),
        visits.with_trace_decay(0.),
    ]
}

/// Apply to each row from `outcome.tree_evidence(tree::rules())`.
/// A zero prior remains eligible for a visited action. The log transform
/// floors the prior at `1e-12`. Counts are positive by construction.
#[must_use]
pub fn features(row: TreeEvidence<3>) -> Features {
    common(&row, row.values)
}

fn common<const N: usize>(row: &TreeEvidence<N>, [deep, mixed, shallow]: [f64; 3]) -> Features {
    [
        row.prior.max(1e-12).ln(),
        (row.visits as f64).ln(),
        row.estimate,
        shallow,
        mixed,
        deep,
        f64::from(row.played),
    ]
}

/// Use the same inputs for collection and replay. Fit the model with
/// [`Linear::fit_uniform_policy`] for a teacher distribution or
/// [`Linear::fit_preferences`] for returns. Use `Rule::Boltzmann(1.)` to deploy
/// the fitted probabilities or `Rule::GREEDY` to select their modes.
/// The value target uses the first backup in [`rules`].
///
/// ```
/// use arbolearn::learning::linear::{Linear, tree};
/// use arbolearn::root::Rule;
/// use arbolearn::search::TreeReader;
/// let model = Linear::fit_uniform_policy([[
///     ([0., 2., 0., 0., 0., 0., 1.], 1.),
///     ([0., 1., 0., 0., 0., 0., 0.], 0.),
/// ]], 0.25)?;
/// let reader = tree::selector(&model, Rule::Boltzmann(1.));
/// reader.check_reader()?;
/// # Ok::<(), Box<dyn std::error::Error>>(())
/// ```
#[must_use]
pub fn selector(
    model: &Linear<7, 1>,
    root: impl Into<crate::root::BranchRule>,
) -> TreeSelector<impl Fn(TreeEvidence<3>) -> f64 + Copy + '_, 3> {
    TreeSelector::new(rules(), root, |row| model.predict(features(row))[0])
}

/// [`Features`] followed by the two asymmetric backups in [`profiles`].
pub type ProfileFeatures = [f64; 9];

/// Add two alternatives to [`rules`]. In the first, the root player
/// chooses greedily with prediction retention while other players follow
/// visits. The second reverses these roles. This lets a scorer discount
/// optimism due to a poorly explored reply separately from uncertainty
/// about the root player's next move. The contrast is most useful in
/// multi-player environments.
#[must_use]
pub fn profiles() -> [TreeProfile; 5] {
    let [deep, mixed, shallow] = rules();
    [
        deep.into(),
        mixed.into(),
        shallow.into(),
        TreeProfile::new(deep, Rule::Visits),
        TreeProfile::new(Rule::Visits, deep),
    ]
}

/// Apply to each row from `outcome.tree_evidence_profiles(tree::profiles())`.
#[must_use]
pub fn profile_features(row: TreeEvidence<5>) -> ProfileFeatures {
    profile_inputs(&row, row.values)
}

fn profile_inputs<const N: usize>(
    row: &TreeEvidence<N>,
    [deep, mixed, shallow, own, others]: [f64; 5],
) -> ProfileFeatures {
    let [prior, visits, q, short, mid, long, played] = common(row, [deep, mixed, shallow]);
    [prior, visits, q, short, mid, long, played, own, others]
}

/// Use a model fitted on [`profile_features`]. The value target uses the
/// same first backup as [`selector`]. The two extra columns affect only
/// the fitted score that selects or weights actions.
#[must_use]
pub fn profile_selector(
    model: &Linear<9, 1>,
    root: impl Into<crate::root::BranchRule>,
) -> TreeSelector<impl Fn(TreeEvidence<5>) -> f64 + Copy + '_, 5> {
    TreeSelector::from_profiles(profiles(), root, |row| {
        model.predict(profile_features(row))[0]
    })
}

/// [`ProfileFeatures`] followed by three prior-coverage backups.
pub type CoverageFeatures = [f64; 12];

/// Extend [`profiles`] with greedy backups weighted by the visited
/// share of the prior. The first uses this rule at all decisions.
/// The second uses it on the root player's turns, the third on other
/// turns. In the latter two profiles the remaining turns use visits.
/// All three use the same chance rule as the original features.
#[must_use]
pub fn coverage_profiles() -> [TreeProfile; 8] {
    let [deep, mixed, shallow, own, others] = profiles();
    let covered = TreeRule::from(Rule::GREEDY).with_prior_coverage();
    [
        deep,
        mixed,
        shallow,
        own,
        others,
        covered.into(),
        TreeProfile::new(covered, Rule::Visits),
        TreeProfile::new(Rule::Visits, covered),
    ]
}

/// Extract visited action features from [`coverage_profiles`].
/// The first nine entries match [`profile_features`] exactly.
#[must_use]
pub fn coverage_features(row: TreeEvidence<8>) -> CoverageFeatures {
    let [deep, mixed, shallow, own, others, all, active, replies] = row.values;
    let [prior, visits, q, short, mid, long, played, a, b] =
        profile_inputs(&row, [deep, mixed, shallow, own, others]);
    [
        prior, visits, q, short, mid, long, played, a, b, all, active, replies,
    ]
}

/// Read a fitted coverage scorer. As with [`profile_selector`], the
/// first backup supplies the value and all features inform the policy.
#[must_use]
pub fn coverage_selector(
    model: &Linear<12, 1>,
    root: impl Into<crate::root::BranchRule>,
) -> TreeSelector<impl Fn(TreeEvidence<8>) -> f64 + Copy + '_, 8> {
    TreeSelector::from_profiles(coverage_profiles(), root, |row| {
        model.predict(coverage_features(row))[0]
    })
}
