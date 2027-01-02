//! Decode the same immutable trajectory buffers for a fixed policy
//! and for a policy obtained from current root scores.

use super::{Error, TraceSteps, VTraceSteps, column};

pub(crate) type Recorded<'a> = (
    &'a [u8],
    &'a [u8],
    &'a [u8],
    Option<&'a [u8]>,
    Option<&'a [u8]>,
);

pub(crate) type Decisions<'a> = (
    &'a [u8],
    &'a [u8],
    &'a [u8],
    &'a [u8],
    Option<&'a [u8]>,
    Option<&'a [u8]>,
    Option<&'a [u8]>,
    Option<&'a [u8]>,
);

// Both scalar score tables and fixed vector labels use the same recorded decisions.
pub(crate) fn with_decisions<T>(
    lanes: usize,
    inputs: Decisions<'_>,
    f: impl FnOnce(VTraceSteps<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let (r, d, a, mu, ids, cut, boot, last) = inputs;
    let last = last.map(column).transpose()?;
    let ids = ids.map(column).transpose()?;
    let cuts = cut.map(|x| x.iter().map(|&b| b != 0).collect::<Vec<_>>());
    let bootstrap = boot.map(column).transpose()?;
    f(VTraceSteps {
        lanes,
        rewards: &column(r)?,
        discounts: &column(d)?,
        actions: &column(a)?,
        behavior: &column(mu)?,
        roots: ids.as_deref(),
        cuts: cuts.as_deref(),
        bootstrap: bootstrap.as_deref(),
        bootstrap_roots: last.as_deref(),
    })
}

pub(crate) fn with_actions<T>(
    lanes: usize,
    inputs: Recorded<'_>,
    f: impl FnOnce(TraceSteps<'_>) -> Result<T, Error>,
) -> Result<T, Error> {
    let (r, d, a, s, b) = inputs;
    let ids = s.map(column).transpose()?;
    let mu = b.map(column).transpose()?;
    f(TraceSteps {
        lanes,
        rewards: &column(r)?,
        discounts: &column(d)?,
        next_actions: &column(a)?,
        successors: ids.as_deref(),
        behavior: mu.as_deref(),
    })
}
