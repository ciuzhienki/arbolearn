//! Malformed recordings for action and state return lookups.

use super::{Error, TraceSteps, VTraceSteps};

pub(super) fn successors(
    clean: TraceSteps<'_>,
) -> impl IntoIterator<Item = (TraceSteps<'_>, Error)> {
    [
        (TraceSteps { lanes: 2, ..clean }, Error::Dimensions),
        (
            TraceSteps {
                next_actions: &[1],
                ..clean
            },
            Error::Dimensions,
        ),
        (
            TraceSteps {
                successors: Some(&[0, 0]),
                ..clean
            },
            Error::Dimensions,
        ),
        (
            TraceSteps {
                discounts: &[1., -0.1, 1.],
                ..clean
            },
            Error::Transition { row: 1 },
        ),
        (
            TraceSteps {
                rewards: &[1., f64::NAN, 1.],
                ..clean
            },
            Error::Transition { row: 1 },
        ),
        (
            TraceSteps {
                successors: Some(&[0, 1, 3]),
                ..clean
            },
            Error::Transition { row: 2 },
        ),
        (
            TraceSteps {
                next_actions: &[1, 3],
                ..clean
            },
            Error::Transition { row: 1 },
        ),
        (
            TraceSteps {
                next_actions: &[1, -2],
                ..clean
            },
            Error::Transition { row: 1 },
        ),
        (
            TraceSteps {
                behavior: Some(&[1., 0.]),
                ..clean
            },
            Error::Transition { row: 1 },
        ),
        (
            TraceSteps {
                next_actions: &[2, 0],
                ..clean
            },
            Error::Transition { row: 0 },
        ),
        (
            TraceSteps {
                successors: Some(&[0, 2, 1]),
                ..clean
            },
            Error::Transition { row: 1 },
        ),
    ]
}

pub(super) fn decisions(
    batch: VTraceSteps<'_>,
) -> impl IntoIterator<Item = (VTraceSteps<'_>, Error)> {
    [
        (batch, Error::Transition { row: 2 }),
        (
            VTraceSteps {
                actions: &[2, 1, 0],
                ..batch
            },
            Error::Transition { row: 0 },
        ),
        (
            VTraceSteps {
                actions: &[0, 3, 0],
                ..batch
            },
            Error::Transition { row: 1 },
        ),
        (
            VTraceSteps {
                roots: Some(&[0, 2, 2]),
                ..batch
            },
            Error::Transition { row: 1 },
        ),
        (
            VTraceSteps {
                roots: Some(&[0, 9, 2]),
                ..batch
            },
            Error::Transition { row: 1 },
        ),
        (
            VTraceSteps {
                behavior: &[0.5, 0., 1.],
                ..batch
            },
            Error::Transition { row: 1 },
        ),
        (VTraceSteps { lanes: 0, ..batch }, Error::Dimensions),
        (
            VTraceSteps {
                cuts: Some(&[true]),
                ..batch
            },
            Error::Dimensions,
        ),
        (
            VTraceSteps {
                bootstrap: Some(&[1., 2.]),
                ..batch
            },
            Error::Dimensions,
        ),
        (
            VTraceSteps {
                actions: &[0, 1],
                ..batch
            },
            Error::Dimensions,
        ),
        (
            VTraceSteps {
                behavior: &[0.5],
                ..batch
            },
            Error::Dimensions,
        ),
        (
            VTraceSteps {
                roots: Some(&[1]),
                ..batch
            },
            Error::Dimensions,
        ),
    ]
}
