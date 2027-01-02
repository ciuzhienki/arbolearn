//! Stable selection for scored branches, with an optional summary of losing branches.

use std::convert::Infallible;

// Callers validate eligible scores. A masked slot may carry negative infinity.
pub fn first_max<V: PartialOrd>(values: impl Iterator<Item = V>) -> Option<(usize, V)> {
    let Ok(best) = try_first_max(values.enumerate().map(Ok::<_, Infallible>));
    best
}

pub fn try_first_max<A, V: PartialOrd, E>(
    scores: impl Iterator<Item = Result<(A, V), E>>,
) -> Result<Option<(A, V)>, E> {
    scan(scores, |_| {})
}

// For a visit certificate only the strongest rival matters. A mean can break the leader tie even when we only need the runner-up's count.
pub fn first_with_rival<V: PartialOrd, R: Ord + Copy>(
    values: impl Iterator<Item = V>,
    mut rival: R,
    rank: impl Fn(&V) -> R,
) -> Option<(usize, V, R)> {
    let Ok(best) = scan(values.enumerate().map(Ok::<_, Infallible>), |v| {
        rival = rival.max(rank(v));
    });
    best.map(|(i, v)| (i, v, rival))
}

// Each branch is read once. A later winner displaces the previous leader into the same summary as any other loser.
pub fn scan<A, V: PartialOrd, E>(
    mut scores: impl Iterator<Item = Result<(A, V), E>>,
    mut lose: impl FnMut(&V),
) -> Result<Option<(A, V)>, E> {
    let Some(mut best) = scores.next().transpose()? else {
        return Ok(None);
    };
    for item in scores {
        let mut pair = item?;
        if pair.1 > best.1 {
            std::mem::swap(&mut best, &mut pair);
        }
        lose(&pair.1);
    }
    Ok(Some(best))
}
