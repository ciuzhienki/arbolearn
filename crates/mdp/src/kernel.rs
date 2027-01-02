//! Internal entry points shared with Arbolearn's compiled chance nodes and policy sweeps.
//! The caller supplies validated action laws, discounts in [0, 1], and zero continuation at terminals.
//! Use [`Mdp::action_value`] to validate individual queries.

use super::{Branch, Error, Mdp, Row};
use arbolearn_numerics::joint;
pub use arbolearn_numerics::joint::Edge;

/// Integrate a validated, nonempty outcome law. Supply zero at terminal successors.
/// Use [`Mdp::action_value`] for checked state, action, and discount inputs.
#[inline]
pub fn expected(
    outcomes: &[Branch],
    gamma: f64,
    value: impl Fn(usize) -> f64,
) -> Result<f64, Error> {
    expected_edges(
        outcomes.iter().map(|b| {
            (
                b.probability,
                b.next,
                Edge {
                    reward: b.reward,
                    discount: gamma * b.discount,
                },
            )
        }),
        value,
    )
}

/// Integrate a validated, nonempty chance law with the agent discount already applied.
/// The value callback must be pure and supply zero at terminals.
#[inline]
pub fn expected_edges(
    edges: impl ExactSizeIterator<Item = (f64, usize, Edge)> + Clone,
    value: impl Fn(usize) -> f64,
) -> Result<f64, Error> {
    let mut outcomes = edges.map(|(p, next, edge)| {
        let future = if edge.discount == 0. { 0. } else { value(next) };
        (p, edge, future)
    });
    if outcomes.len() == 0 {
        return Err(Error::Shape);
    }
    if outcomes.len() == 1 {
        // Construction normalizes every deterministic law to one.
        let (_, edge, next) = outcomes.next().ok_or(Error::Shape)?;
        let q = edge.apply(next);
        return q.is_finite().then_some(q).ok_or(Error::NonFinite);
    }
    // A chance node is the same backup with a fixed parent action. Retain the reward and discounted continuation as separate factors for exact recovery when outcomes nearly cancel.
    joint::mean(std::iter::once((1., outcomes)), 1.).ok_or(Error::NonFinite)
}

/// Score a subset of actions in the requested order, or every legal action in slot order.
/// Supply a validated discount and a continuation vector with zero at terminal states.
#[inline]
pub fn expand<'a>(
    row: &'a Row,
    requested: Option<&'a [usize]>,
    gamma: f64,
    values: &'a [f64],
) -> impl ExactSizeIterator<Item = Result<(usize, f64), Error>> + 'a {
    requested.unwrap_or(&row.legal).iter().map(move |&a| {
        let outcomes = if requested.is_some() {
            row.outcomes(a).ok_or(Error::Action)?
        } else {
            row.actions.get(a).ok_or(Error::Shape)?
        };
        Ok((a, Mdp::score(outcomes, gamma, values)?))
    })
}

/// Validate the stopping rule shared by synchronous and ordered solvers.
pub fn validate_iteration(gamma: f64, tolerance: f64, limit: usize) -> Result<(), Error> {
    if !(0.0..=1.0).contains(&gamma) || !tolerance.is_finite() || tolerance < 0. || limit == 0 {
        return Err(Error::Iteration);
    }
    Ok(())
}

// Both general rules and greedy scans return the input to the final check.
/// Iterate a custom Bellman operator from zero. The callback reads a frozen continuation, overwrites the entire next vector, and returns the maximum absolute update. The last call checks the residual without accepting an update.
pub fn synchronous(
    table: &Mdp,
    gamma: f64,
    tolerance: f64,
    limit: usize,
    mut apply: impl FnMut(usize, &[f64], &mut [f64]) -> Result<f64, Error>,
) -> Result<(Vec<f64>, usize, f64), Error> {
    validate_iteration(gamma, tolerance, limit)?;
    let mut values = vec![0.; table.states()];
    let mut next = values.clone();
    let mut sweeps = 0;
    loop {
        let residual = apply(sweeps, &values, &mut next)?;
        if residual.is_nan() {
            return Err(Error::NonFinite);
        }
        if residual < 0. {
            return Err(Error::Iteration);
        }
        if sweeps == limit || residual <= tolerance {
            return Ok((values, sweeps, residual));
        }
        std::mem::swap(&mut values, &mut next);
        sweeps += 1;
    }
}

#[test]
fn invalid_residuals_are_rejected_but_overflow_does_not_imply_convergence() {
    let model = Mdp::new(0, vec![vec![vec![Branch::new(1., 0, 0.)]]]).unwrap();
    let run = |change| synchronous(&model, 1., 0., 2, |_, _, _| Ok(change));
    assert_eq!(run(f64::NAN), Err(Error::NonFinite));
    assert_eq!(run(-1.), Err(Error::Iteration));
    assert_eq!(run(f64::INFINITY), Ok((vec![0.], 2, f64::INFINITY)));
}
