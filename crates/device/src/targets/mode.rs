//! Encode root and interior policy parameters for the shared CPU and CUDA kernels.

use crate::Error;
use arbolearn::root::{self, Rule};

pub(crate) fn parameters(rule: Rule) -> Result<(u32, f64, u32), Error> {
    rule.check_parameters().map_err(|_| Error::Config)?;
    Ok(match rule {
        Rule::Visits => (0, 0., 0),
        Rule::Argmax => (4, 0., 0),
        // Elite(1) includes every tie, including in a Double Q read.
        // Use the shared-maximum kernel without a top-k selection.
        r if r.is_greedy() => (1, 0., 0),
        Rule::EpsilonGreedy(e) => (1, e, 0),
        Rule::Boltzmann(t) => (2, t, 0),
        Rule::Elite(k) => (3, 0., u32::try_from(k).unwrap_or(u32::MAX)),
    })
}

// Low three bits select the rule or value objective. Bits 3 and 4
// control completion. Bit 5 selects reverse KL even with zero beta or
// cap. Bit 6 scales decision traces by the covered prior mass.
// Bit 7 requests empirical replay. A zero horizon reads all depths.
// For Elite, k is occupied and the scalar parameter is unused. Every
// u32 depth is exactly representable in f64. Other rules leave k free.
// Root rules keep their original arguments and have no cutoff.
pub(crate) fn tree_parameters(
    rule: impl Into<root::TreeRule>,
    players: usize,
) -> Result<(u32, f64, u32, f64, f64), Error> {
    let rule = rule.into();
    rule.check_parameters().map_err(|_| Error::Config)?;
    let depth = rule.horizon.map_or(0, std::num::NonZeroU32::get);
    if rule.empirical_backup {
        return Ok((128, 0., depth, 1., -1.));
    }
    let (mode, parameter, k, prior_limit) = branch_parameters(rule.decision, players)?;
    let (parameter, k) = if mode == 3 {
        (f64::from(depth), k)
    } else {
        (parameter, depth)
    };
    let prediction = u32::from(rule.chance == root::ChanceBackup::Predicted);
    Ok((
        mode | (prediction << 3)
            | (u32::from(rule.keep_prediction) << 4)
            | (u32::from(rule.prior_coverage) << 6),
        parameter,
        k,
        rule.trace_decay,
        prior_limit,
    ))
}

pub(super) fn branch_parameters(
    rule: root::BranchRule,
    players: usize,
) -> Result<(u32, f64, u32, f64), Error> {
    match rule {
        root::BranchRule::Weighted(r) => {
            let (mode, parameter, k) = parameters(r)?;
            Ok((mode, parameter, k, -1.))
        }
        root::BranchRule::Prior(update) => {
            update.check_parameters().map_err(|_| Error::Config)?;
            let mode = match update.value {
                root::PriorValue::Expected => 5,
                root::PriorValue::Soft => 6,
                root::PriorValue::Transfer if players == 2 => 7,
                root::PriorValue::Transfer => return Err(Error::Config),
            };
            Ok((
                mode | (u32::from(update.direction == root::KlDirection::PriorToPolicy) << 5),
                update.inverse_temperature,
                0,
                update.max_kl.unwrap_or(-1.),
            ))
        }
    }
}
