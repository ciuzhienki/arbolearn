//! An edge may resolve as a terminal on one path and reach a shared node on another.

use super::Store;
use crate::game::{Player, Utility};
use crate::root::{Samples, finite};

#[derive(Clone, Debug)]
enum Aggregate<U> {
    Repeated(U),
    Sum(U),
    Detailed(Box<Detailed<U>>),
}

// A vector may agree for only some players. Keep each constant until it changes. Use the same extra storage for sums that overflow.
#[derive(Clone, Debug)]
enum Coordinate {
    Sum,
    Constant(f64),
    Exact(Box<Samples>),
}

#[derive(Clone, Debug)]
struct Detailed<U> {
    sum: U,
    mean: U,
    // On overflow, start from the exact repeated term or the last finite sum. Add the current and subsequent batches exactly.
    coordinates: Box<[Coordinate]>,
}

/// Keep identical path returns as one value and a count. Track players separately only when a nonzero coordinate stays constant or a sum overflows.
#[derive(Clone, Debug)]
pub struct PathResults<U> {
    pub count: u64,
    aggregate: Aggregate<U>,
}

impl<U: Utility> PathResults<U> {
    fn sum(&self) -> U {
        match &self.aggregate {
            Aggregate::Repeated(value) => value.scaled(self.count as f64),
            Aggregate::Sum(sum) => *sum,
            Aggregate::Detailed(state) => state.sum,
        }
    }

    // A repeated value may have no finite sum. Pass its count directly to the exact reduction.
    fn prefix(&self) -> (U, u64) {
        match &self.aggregate {
            Aggregate::Repeated(value) => (*value, self.count),
            _ => (self.sum(), 1),
        }
    }

    fn constant(&self, player: Player) -> Option<f64> {
        match &self.aggregate {
            Aggregate::Repeated(x) => Some(x.of(player)),
            Aggregate::Detailed(state) => match state.coordinates.get(usize::from(player))? {
                Coordinate::Constant(x) => Some(*x),
                _ => None,
            },
            Aggregate::Sum(_) => None,
        }
    }

    fn repeats(&self, value: U) -> bool {
        matches!(self.aggregate, Aggregate::Repeated(first)
            if (0..U::PLAYERS).all(|p| first.of(p) == value.of(p)))
    }

    // Once whole vectors differ, only a nonzero coordinate needs protection from rounding.
    fn needs_columns(&self, value: U) -> bool {
        match self.aggregate {
            Aggregate::Repeated(first) => {
                (0..U::PLAYERS).any(|p| first.of(p) != 0. && first.of(p) == value.of(p))
            }
            Aggregate::Sum(_) => false,
            Aggregate::Detailed(_) => true,
        }
    }

    fn add(&mut self, count: u64, value: U) {
        if self.repeats(value) {
            self.count += count;
            return;
        }
        let sum = self.sum().plus_scaled(value, count as f64);
        if finite(sum) && !self.needs_columns(value) {
            self.aggregate = Aggregate::Sum(sum);
        } else {
            self.update_columns(sum, count, value);
        }
        self.count += count;
    }

    #[cold]
    fn update_columns(&mut self, sum: U, count: u64, value: U) {
        let (previous, copies) = self.prefix();
        if !matches!(self.aggregate, Aggregate::Detailed(_)) {
            self.aggregate = Aggregate::Detailed(Box::new(Detailed {
                sum,
                mean: U::zero(),
                coordinates: (0..U::PLAYERS)
                    .map(|p| {
                        self.constant(p)
                            .filter(|x| x.is_finite())
                            .map_or(Coordinate::Sum, Coordinate::Constant)
                    })
                    .collect(),
            }));
        }
        let Aggregate::Detailed(state) = &mut self.aggregate else {
            return;
        };
        let mut retained = false;
        for (p, slot) in (0..U::PLAYERS).zip(&mut state.coordinates) {
            let x = value.of(p);
            let (prior, n) = match *slot {
                Coordinate::Constant(first) if first == x && x != 0. => {
                    retained = true;
                    continue;
                }
                Coordinate::Constant(first) => (first, self.count),
                _ => (previous.of(p), copies),
            };
            if sum.of(p).is_finite() || !x.is_finite() {
                *slot = Coordinate::Sum;
                continue;
            }
            if prior.is_finite() {
                let mut terms = Box::new(Samples::new());
                terms.add_counted(prior, n);
                *slot = Coordinate::Exact(terms);
            }
            if let Coordinate::Exact(terms) = slot {
                terms.add_counted(x, count);
            }
        }
        if !retained && finite(sum) {
            self.aggregate = Aggregate::Sum(sum);
            return;
        }
        state.sum = sum;
        let n = self.count + count;
        let ordinary = sum.scaled(1. / n as f64);
        state.mean = U::from_coordinates(|p| match state.coordinates.get(usize::from(p)) {
            Some(Coordinate::Constant(x)) => *x,
            Some(Coordinate::Exact(terms)) => terms.as_ref().clone().finish(u128::from(n)),
            _ => ordinary.of(p),
        });
    }

    pub fn mean(&self) -> U {
        match &self.aggregate {
            Aggregate::Repeated(value) => *value,
            Aggregate::Sum(sum) => sum.scaled(1. / self.count.max(1) as f64),
            Aggregate::Detailed(state) => state.mean,
        }
    }

    pub fn coordinate(&self, player: Player) -> f64 {
        if let Some(value) = self.constant(player) {
            return value;
        }
        let total = self.sum().of(player);
        if total.is_finite() {
            total / self.count.max(1) as f64
        } else {
            self.mean().of(player)
        }
    }

    /// Include the visits that reached the child, without changing the path results.
    pub fn with_child(&self, count: u64, value: U) -> U {
        if self.repeats(value) {
            return value;
        }
        let total = value.scaled(count as f64).plus_scaled(self.sum(), 1.);
        if finite(total) && !self.needs_columns(value) {
            return total.scaled(1. / (self.count + count) as f64);
        }
        self.blend(total, count, value)
    }

    #[cold]
    fn blend(&self, total: U, count: u64, value: U) -> U {
        let n = self.count + count;
        let ordinary = total.scaled(1. / n as f64);
        let (previous, copies) = self.prefix();
        U::from_coordinates(|p| {
            let (prior, copies) = match self.constant(p) {
                Some(first) if first == value.of(p) => return first,
                Some(first) => (first, self.count),
                None => (previous.of(p), copies),
            };
            let x = ordinary.of(p);
            if x.is_finite() || !value.of(p).is_finite() {
                return x;
            }
            let mut terms = if prior.is_finite() {
                let mut terms = Samples::new();
                terms.add_counted(prior, copies);
                terms
            } else if let Aggregate::Detailed(state) = &self.aggregate
                && let Some(Coordinate::Exact(terms)) = state.coordinates.get(usize::from(p))
            {
                terms.as_ref().clone()
            } else {
                return x;
            };
            terms.add_counted(value.of(p), count);
            terms.finish(u128::from(n))
        })
    }
}

impl<A: Copy, U: Utility> Store<A, U> {
    pub fn path_results(&self, n: u32, edge: u32) -> Option<&PathResults<U>> {
        if self.path.is_empty() {
            return None;
        }
        self.path.get(&(n, edge))
    }

    pub fn path_visits(&self, n: u32, edge: u32) -> u64 {
        self.path_results(n, edge).map_or(0, |r| r.count)
    }

    pub fn add_path_results(&mut self, n: u32, edge: u32, count: u32, u: U) {
        if count == 0 {
            return;
        }
        let count = u64::from(count);
        self.path
            .entry((n, edge))
            .and_modify(|path| path.add(count, u))
            .or_insert(PathResults {
                count,
                aggregate: Aggregate::Repeated(u),
            });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::game::ZeroSum;
    use crate::search::_store::Kind;

    #[test]
    fn ordinary_path_entries_keep_the_size_of_a_sum_or_a_mean() {
        fn check<U>() {
            assert_eq!(
                size_of::<PathResults<U>>(),
                size_of::<(u64, Result<U, U>)>()
            );
        }
        check::<f64>();
        check::<ZeroSum>();
        check::<crate::game::GeneralSum<4>>();
    }

    #[test]
    fn cancellation_after_overflow_retains_the_smallest_sample_in_a_compacted_path() {
        use crate::game::GeneralSum;
        for sign in [-1., 1.] {
            let m = sign * f64::MAX;
            let tiny = sign * f64::from_bits(5);
            let mut store = Store::new();
            let root = store.push(Kind::Decision, 0, GeneralSum([0.; 3]), &[1]);
            store.add_path_results(root, 0, 2, GeneralSum([m, 0., 1.]));
            // The second coordinate overflows after the first receives a term far below its current magnitude.
            store.add_path_results(root, 0, 1, GeneralSum([tiny, m, 2.]));
            store.add_path_results(root, 0, 1, GeneralSum([-m, m, 3.]));
            let mut copy = store.compact(root).0;
            let path = copy.path_results(0, 0).unwrap();
            let last = GeneralSum([-m, -m, 4.]);
            assert_eq!(path.with_child(1, last).0[0], tiny / 5.);
            assert_eq!(path.with_child(1, last).0[1], m / 5.);
            copy.add_path_results(0, 0, 1, last);
            let path = copy.path_results(0, 0).unwrap();
            assert_eq!(path.mean(), GeneralSum([tiny / 5., m / 5., 11. * 0.2]));
            assert_eq!(path.coordinate(0), tiny / 5.);
        }
    }

    #[test]
    fn path_means_include_shared_children_and_survive_compaction() {
        let mut store = Store::new();
        let root = store.push(Kind::Decision, 0, ZeroSum(0.), &[1]);
        store.add_path_results(root, 0, 0, ZeroSum(f64::MAX));
        assert!(store.path.is_empty());
        store.add_path_results(root, 0, 1, ZeroSum(f64::MAX));
        let path = store.path_results(root, 0).unwrap();
        assert_eq!(path.with_child(1, ZeroSum(f64::MAX)), ZeroSum(f64::MAX));
        assert!((path.with_child(2, ZeroSum(-f64::MAX)).0 / f64::MAX + 1. / 3.).abs() < 1e-14);
        store.add_path_results(root, 0, 2, ZeroSum(f64::MAX));
        let mut copy = store.compact(root).0;
        let path = copy.path_results(0, 0).unwrap();
        assert_eq!(path.count, 3);
        assert_eq!(path.mean(), ZeroSum(f64::MAX));
        assert_eq!(path.coordinate(1), -f64::MAX);
        assert_eq!(path.with_child(3, ZeroSum(-f64::MAX)), ZeroSum(0.));
        copy.add_path_results(0, 0, 3, ZeroSum(-f64::MAX));
        assert_eq!(copy.path_results(0, 0).unwrap().mean(), ZeroSum(0.));
    }

    #[test]
    fn a_shared_child_does_not_break_a_tie_for_one_player() {
        use crate::game::GeneralSum;
        let x = GeneralSum([0.3, 1.]);
        let y = GeneralSum([0.3, -1.]);
        let mut store = Store::new();
        let root = store.push(Kind::Decision, 0, x, &[1]);
        store.add_path_results(root, 0, 2, x);
        let path = store.path_results(root, 0).unwrap();
        assert_eq!(path.with_child(1, y), GeneralSum([0.3, 1. / 3.]));
        assert!(matches!(path.aggregate, Aggregate::Repeated(_)));
        store.add_path_results(root, 0, 1, y);
        let mut copy = store.compact(root).0;
        let path = copy.path_results(0, 0).unwrap();
        assert_eq!(path.mean(), GeneralSum([0.3, 1. / 3.]));
        assert_eq!(path.with_child(2, y), GeneralSum([0.3, -0.2]));
        assert_eq!(path.with_child(1, GeneralSum([-0.9, 1.])).0[1], 0.5);
        assert_eq!(path.coordinate(0), 0.3);
        copy.add_path_results(0, 0, 1, GeneralSum([-0.3, -1.]));
        let path = copy.path_results(0, 0).unwrap();
        assert!((path.mean().0[0] - 0.15).abs() < 1e-15);
        assert_eq!(path.mean().0[1], 0.);
        assert!(matches!(path.aggregate, Aggregate::Sum(_)));
    }

    #[test]
    fn a_constant_coordinate_can_vary_after_its_sum_overflows() {
        use crate::game::GeneralSum;
        let m = f64::MAX;
        let x = GeneralSum([0.3, m, m]);
        let mut store = Store::new();
        let root = store.push(Kind::Decision, 0, x, &[1]);
        store.add_path_results(root, 0, 2, x);
        store.add_path_results(root, 0, 1, GeneralSum([0.3, m, -m]));
        let path = store.path_results(root, 0).unwrap();
        assert_eq!(path.mean(), GeneralSum([0.3, m, m / 3.]));
        let y = GeneralSum([0.3, -m, -m]);
        assert_eq!(path.with_child(1, y), GeneralSum([0.3, m / 2., 0.]));
        store.add_path_results(root, 0, 3, y);
        let path = store.path_results(root, 0).unwrap();
        assert_eq!(path.mean(), GeneralSum([0.3, 0., -m / 3.]));
        assert_eq!(path.coordinate(0), 0.3);
    }

    #[test]
    fn a_nonfinite_input_cannot_become_a_constant_column() {
        use crate::game::GeneralSum;
        for invalid in [f64::INFINITY, f64::NEG_INFINITY, f64::NAN] {
            let mut path = PathResults {
                count: 1,
                aggregate: Aggregate::Repeated(GeneralSum([invalid, 0.3])),
            };
            path.add(2, GeneralSum([0., 0.3]));
            assert!(!path.mean().of(0).is_finite());
            assert_eq!(path.constant(0), None);
            assert_eq!(path.constant(1), Some(0.3));
        }
    }

    #[test]
    fn a_compact_sum_is_enough_when_only_zero_is_constant() {
        use crate::game::GeneralSum;
        let mut path = PathResults {
            count: 2,
            aggregate: Aggregate::Repeated(GeneralSum([0., 0.1, 1.])),
        };
        path.add(1, GeneralSum([0., 0.1, -1.]));
        assert_eq!(path.coordinate(1), 0.1);
        path.add(1, GeneralSum([0., -0.1, 0.]));
        assert!(matches!(path.aggregate, Aggregate::Sum(_)));
        let y = GeneralSum([0., 1.]);
        let mut path = PathResults {
            count: 2,
            aggregate: Aggregate::Repeated(y),
        };
        path.add(1, GeneralSum([0., -1.]));
        assert!(matches!(path.aggregate, Aggregate::Sum(_)));
    }
}
