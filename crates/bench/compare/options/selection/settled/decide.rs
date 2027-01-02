//! Fixed-sample positive-gain selection, with the fallback at slot zero.

use super::Result;
use arbolearn::root::BoundedReturns;

pub(super) type Limits = (f64, f64);

// Each branch has one interval per original visit. A callback is needed only for nontrivial intervals, in order within that branch. The first argument indexes the supplied candidates. The returned index includes the fallback.
pub(super) fn select(
    limits: &[Vec<Limits>],
    mut reveal: impl FnMut(usize, usize) -> Result<f64>,
) -> Result<usize> {
    let mut rows = vec![BoundedReturns::uniform(1, (0., 0.))?];
    for row in limits {
        rows.push(BoundedReturns::from_bounds(row)?);
    }
    let mut active = Vec::with_capacity(rows.len());
    loop {
        active.clear();
        active.extend(BoundedReturns::contenders(&rows));
        if let [winner] = active.as_slice() {
            return Ok(*winner);
        }
        for &slot in &active {
            let Some(i) = slot.checked_sub(1) else {
                continue;
            };
            let row = rows.get_mut(slot).ok_or("slot")?;
            let visits = limits.get(i).ok_or("arm")?;
            while row.remaining() > 0 {
                let index = visits.len() - row.remaining() as usize;
                let &(l, h) = visits.get(index).ok_or("visit")?;
                if l == h {
                    row.observe(l)?;
                } else {
                    row.observe(reveal(i, index)?)?;
                    break;
                }
            }
        }
    }
}

#[test]
fn equal_or_earlier_maxima_keep_the_incumbent() -> Result<()> {
    let unknown = |_, _| Err("unexpected observation".into());
    assert_eq!(select(&[], unknown)?, 0);
    assert_eq!(select(&[vec![(-1., 0.)]], unknown)?, 0);
    assert_eq!(select(&[vec![(1., 1.)], vec![(0., 1.)]], unknown)?, 1);
    assert_eq!(select(&[vec![(0., 1.)], vec![(1., 1.)]], |_, _| Ok(1.))?, 1);
    assert!(select(&[vec![(0., 1.)]], |_, _| Ok(2.)).is_err());
    Ok(())
}

#[test]
fn dropping_known_zeros_changes_the_winner() -> Result<()> {
    let other = vec![(0.5, 0.5)];
    let original = vec![(0., 0.), (0., 0.), (0., 0.), (1., 1.)];
    let unknown = |_, _| Err("unexpected observation".into());
    assert_eq!(select(&[original, other.clone()], unknown)?, 2);
    assert_eq!(select(&[vec![(1., 1.)], other], unknown)?, 1);
    Ok(())
}

#[test]
fn completion_order_can_falsely_certify_fallback() -> Result<()> {
    let limits = vec![vec![(-1., 1.), (0., 0.)]];
    assert_eq!(
        select(&limits, |_, index| {
            assert_eq!(index, 0);
            Ok(1.)
        })?,
        1
    );
    // Zero from the second start lies in the first interval too.
    assert_eq!(select(&limits, |_, _| Ok(0.))?, 0);
    Ok(())
}
