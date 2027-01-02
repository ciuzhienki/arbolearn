//! A large device report arrives one batch-wide plane at a time. Copy adjacent words while they are hot.

use super::{Columns, Error, Plan};

impl Plan {
    // Use the row reader at small sizes. It also gives the precise first error, in input order, on any failed validation.
    pub(crate) fn read_columns(&self, results: &[u32], scores: &[f64]) -> Result<Columns, Error> {
        let &[b, a, p, ..] = self.params.as_slice() else {
            return Err(Error::Dimensions);
        };
        let (b, a, p) = (b as usize, a as usize, p as usize);
        if results.len() != self.result || scores.len() != self.scores {
            return Err(Error::Dimensions);
        }
        if b < 32 || scores.len() < 8192 {
            return self.decode(results, scores);
        }
        let take = |start: usize, planes: usize| {
            scores
                .get(b * start..b * (start + planes))
                .ok_or(Error::Dimensions)
        };
        let choices = results.get(..b).ok_or(Error::Dimensions)?;
        let status = results.get(b..2 * b).ok_or(Error::Dimensions)?;
        let counts = results.get(3 * b..(3 + a) * b).ok_or(Error::Dimensions)?;
        let policy = take(3, a)?;
        let start = 3 + 2 * a;
        let values = take(start, (2 + a) * p)?;
        let finite = |data: &[f64]| data.iter().fold(true, |ok, x| ok & x.is_finite());
        if status.iter().any(|&x| x != 0) || !finite(policy) || !finite(values) {
            return self.decode(results, scores);
        }
        let (state, rest) = values.split_at(b * p);
        let (expected, q) = rest.split_at(b * p);
        Ok(Columns {
            actions: a,
            players: p,
            action: choices.iter().map(|&a| i64::from(a) - 1).collect(),
            visits: transpose(counts, b),
            value: transpose(state, b),
            improved: transpose(policy, b),
            policy_value: transpose(expected, b),
            qvalues: transpose(q, b),
        })
    }
}

// All inputs are complete nonempty planes. A small tile keeps eight streams in cache instead of touching one cache line per action on every row.
#[allow(clippy::indexing_slicing)]
fn transpose<T: Copy + Default>(src: &[T], rows: usize) -> Vec<T> {
    let width = src.len() / rows;
    if width == 1 {
        return src.to_vec();
    }
    let mut output = vec![T::default(); src.len()];
    let full = width / 8 * 8;
    for (block, dst) in output.chunks_mut(32 * width).enumerate() {
        let first = block * 32;
        for col in (0..full).step_by(8) {
            let start = first + col * rows;
            for (i, row) in dst.chunks_exact_mut(width).enumerate() {
                let tile: [T; 8] = std::array::from_fn(|j| src[start + i + j * rows]);
                row[col..col + 8].copy_from_slice(&tile);
            }
        }
        for (i, row) in dst.chunks_exact_mut(width).enumerate() {
            for col in full..width {
                row[col] = src[first + i + col * rows];
            }
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Edge, Root, State, Table};

    #[test]
    fn columns_match_the_row_reader_across_partial_tiles_and_errors() {
        for (rows, actions, players) in [
            (1, 2, 3),
            (32, 43, 7),
            (63, 65, 1),
            (257, 16, 2),
            (71, 129, 3),
        ] {
            let table = Table::new(&[State {
                player: 0,
                chance: false,
                value: vec![0.; players],
                actions: vec![
                    Some(Edge {
                        child: 0,
                        prior: 1.,
                        reward: vec![0.; players],
                        discount: 1.
                    });
                    actions
                ],
            }])
            .unwrap();
            let roots = vec![Root::new(0); rows];
            let plans = Plan::blocks(&table, &roots, Config::default(), rows).unwrap();
            let plan = &plans[0];
            let mut ints = (0..plan.result)
                .map(|i| (i % actions) as u32)
                .collect::<Vec<_>>();
            ints[rows..2 * rows].fill(0);
            let mut reals = (0..plan.scores)
                .map(|i| f64::from_bits(i as u64))
                .collect::<Vec<_>>();
            reals[0..3 * rows].fill(f64::NAN);
            reals[(3 + actions) * rows..(3 + 2 * actions) * rows].fill(f64::NEG_INFINITY);
            let expected: Columns = plan.decode(&ints, &reals).unwrap();
            assert_eq!(plan.read_columns(&ints, &reals).unwrap(), expected);
            assert_eq!(
                plan.read_columns(&ints[..ints.len() - 1], &reals),
                Err(Error::Dimensions)
            );
            assert_eq!(
                plan.read_columns(&ints, &reals[1..]),
                Err(Error::Dimensions)
            );
            let last = reals.len() - 1;
            reals[last] = f64::NAN;
            assert_eq!(
                plan.read_columns(&ints, &reals),
                Err(Error::Numerical { row: rows - 1 })
            );
            ints[rows + rows / 2] = 2;
            assert_eq!(
                plan.read_columns(&ints, &reals),
                Err(Error::Transition { row: rows / 2 })
            );
            if rows > 1 {
                reals[4 * rows] = f64::INFINITY;
                assert_eq!(
                    plan.read_columns(&ints, &reals),
                    Err(Error::Numerical { row: 0 })
                );
            }
        }
    }
}
