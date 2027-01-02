//! Alternative evaluation for a result close to zero. Never form a difference of rounded multipliers.
//! Collapse all possible third-list boundaries into one weight per pair.

use super::Reply;

#[derive(Clone, Copy)]
pub(super) struct Cut<'a> {
    pub row: &'a Reply,
    pub release: f64,
    pub direct: f64,
    pub known: f64,
    pub terminal: f64,
    pub ratio: f64,
}

pub(super) fn explicit(cuts: &[Cut<'_>], end: f64, more: f64, high: f64) -> Option<f64> {
    let (mut mass, mut known) = (0., 0.);
    let (mut sum, mut error) = (0_f64, 0.);
    let mut right = cuts;
    while let Some((j, left)) = right.split_last() {
        right = left;
        mass += j.ratio;
        known += j.ratio * j.known;
        // For a later label j, collect its weight in every closing prefix from j onwards.
        let reverse = more * (j.direct * mass + j.row.p * known + j.terminal * j.ratio);
        known += mass * j.release;
        let Some(prev) = left.last() else {
            break;
        };
        let mut gap = 0.;
        for (step, i) in left.iter().rev().enumerate() {
            // For i before j, include j as the first new label of the last list or as an earlier discovery.
            let common = i.direct + i.row.p * gap;
            gap += i.release;
            let a = i.row;
            let b = j.row;
            if a.weight == b.weight || a.score == b.score {
                continue;
            }
            let forward = more * b.p * (common * mass + a.p * known)
                + end * (common + a.p * prev.known + if step == 0 { i.terminal } else { 0. });
            let both = match a.bit.cmp(&b.bit) {
                std::cmp::Ordering::Less => forward,
                std::cmp::Ordering::Greater => a.p * reverse,
                std::cmp::Ordering::Equal => 0.5 * (forward + a.p * reverse),
            };
            let dx = (i128::from(a.weight) - i128::from(b.weight)) as f64 / high;
            let term = both * dx * (a.score - b.score);
            let partial = sum + term;
            error += if sum.abs() >= term.abs() {
                (sum - partial) + term
            } else {
                (term - partial) + sum
            };
            sum = partial;
        }
    }
    (sum + error).is_finite().then_some(sum + error)
}
