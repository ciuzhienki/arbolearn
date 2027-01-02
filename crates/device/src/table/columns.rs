//! Borrow flattened model columns to build a single owned table.

use super::{Error, size};

/// A finite model in row-major order. Use [`super::Table::from_columns`] to pack the inputs once. Each flag is a `bool` or a byte, with zero for false. Slot positions identify actions, including unavailable slots.
///
/// Numeric columns share a scalar type. Borrow `f32` buffers directly when available.
/// Each prior row is normalized in `f64` before conversion to the table precision.
///
/// For example, state zero has one legal move. It enters state one, which has no actions. The unused slots need no valid successor or other data.
///
/// ```
/// use arbolearn_device::{Table, TableColumns};
/// let columns = TableColumns {
///     player: &[0, 0], chance: None, value: &[1., 0.],
///     legal: &[true, false, false, false],
///     priors: &[1., 0., 0., 0.],
///     child: &[1, u32::MAX, u32::MAX, u32::MAX],
///     reward: &[2., 0., 0., 0.],
///     discount: &[0.; 4],
/// };
/// let model = Table::from_columns(columns)?;
/// assert_eq!(model.actions(), 2);
/// # Ok::<(), arbolearn_device::Error>(())
/// ```
#[derive(Clone, Copy, Debug)]
pub struct TableColumns<'a, Flag = bool, Real = f64> {
    /// Acting player per state, including a valid index at terminal and chance rows.
    pub player: &'a [u32],
    /// A flag per state, or `None` for deterministic models.
    pub chance: Option<&'a [Flag]>,
    /// Initial values, shaped `[states, players]`.
    pub value: &'a [Real],
    /// Action mask, shaped `[states, actions]`. A terminal has no legal action.
    pub legal: &'a [Flag],
    /// Nonnegative weights with the same shape as `legal`.
    pub priors: &'a [Real],
    /// Successor state indices with the same shape as `legal`.
    pub child: &'a [u32],
    /// Per-player rewards, shaped `[states, actions, players]`.
    pub reward: &'a [Real],
    /// Continuation discounts with the same shape as `legal`.
    pub discount: &'a [Real],
}

impl<F, R> TableColumns<'_, F, R> {
    pub(super) fn dimensions(&self) -> Result<(usize, usize, usize), Error> {
        let states = self.player.len();
        if states == 0 {
            return Err(Error::Dimensions);
        }
        let players = self.value.len() / states;
        let actions = self.legal.len() / states;
        let slots = size(states, actions)?;
        if players == 0
            || actions == 0
            || self.chance.is_some_and(|x| x.len() != states)
            || self.value.len() != size(states, players)?
            || self.legal.len() != slots
            || self.priors.len() != slots
            || self.child.len() != slots
            || self.reward.len() != size(slots, players)?
            || self.discount.len() != slots
        {
            return Err(Error::Dimensions);
        }
        Ok((states, players, actions))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Config, Edge, F32Table, Root, State, Table};

    const PAD: f64 = f64::NAN;
    const BAD: u32 = u32::MAX;

    fn input() -> TableColumns<'static, u8> {
        TableColumns {
            player: &[1, 0, 0],
            chance: Some(&[0, 2, 0]),
            value: &[0., 1., 3., -1., 5., 6.],
            legal: &[1, 0, 255, 1, 1, 1, 0, 0, 0],
            priors: &[0., PAD, 0., f64::MAX, f64::MAX, 0., PAD, PAD, PAD],
            child: &[1, BAD, 2, 0, 2, 1, BAD, BAD, BAD],
            reward: &[
                1., -1., PAD, PAD, 3., 4., 5., 6., 7., 8., 9., 0., PAD, PAD, PAD, PAD, PAD, PAD,
            ],
            discount: &[1., PAD, 0., 0.5, 0.75, 1., PAD, PAD, PAD],
        }
    }

    #[test]
    fn column_and_row_inputs_pack_identical_cycles_masks_and_payoffs() {
        let edge = |prior, child, x, y, discount| {
            Some(Edge {
                prior,
                child,
                reward: vec![x, y],
                discount,
            })
        };
        let expected = Table::new(&[
            State {
                player: 1,
                chance: false,
                value: vec![0., 1.],
                actions: vec![edge(1., 1, 1., -1., 1.), None, edge(1., 2, 3., 4., 0.)],
            },
            State {
                player: 0,
                chance: true,
                value: vec![3., -1.],
                actions: vec![
                    edge(1., 0, 5., 6., 0.5),
                    edge(1., 2, 7., 8., 0.75),
                    edge(0., 1, 9., 0., 1.),
                ],
            },
            State {
                player: 0,
                chance: false,
                value: vec![5., 6.],
                actions: vec![None; 3],
            },
        ])
        .unwrap();
        for weight in [f64::MAX, f64::from_bits(1), 1.] {
            let actual = Table::from_columns(TableColumns {
                priors: &[0., PAD, 0., weight, weight, 0., PAD, PAD, PAD],
                ..input()
            })
            .unwrap();
            assert!(actual.stochastic);
            assert_eq!(actual.index, expected.index);
            assert_eq!(actual.data, expected.data);
            assert_eq!(actual.weights, expected.weights);
            assert_eq!(actual.values, expected.values);
            let roots = [0, 1, 2].map(Root::new);
            let config = Config {
                budget: 31,
                ..Config::default()
            };
            assert_eq!(
                actual.search(&roots, config),
                expected.search(&roots, config)
            );
        }
    }

    #[test]
    fn borrowed_single_and_double_columns_agree_with_rounding_after_normalization() {
        let wide = input();
        let staged = Table::from_columns(wide).unwrap().to_f32().unwrap();
        let compact = |src: &[f64]| src.iter().map(|&v| v as f32).collect::<Vec<_>>();
        let pad = f32::NAN;
        for w in [f32::MAX, f32::from_bits(1), 0.5] {
            let short = TableColumns {
                player: wide.player,
                chance: wide.chance,
                value: &compact(wide.value),
                legal: wide.legal,
                priors: &[0., pad, 0., w, w, 0., pad, pad, pad],
                child: wide.child,
                reward: &compact(wide.reward),
                discount: &compact(wide.discount),
            };
            for actual in [
                F32Table::from_columns(wide).unwrap(),
                F32Table::from_columns(short).unwrap(),
                Table::from_columns(short).unwrap().to_f32().unwrap(),
            ] {
                assert_eq!(actual.index, staged.index);
                assert_eq!(actual.data, staged.data);
                assert_eq!(actual.weights, staged.weights);
                assert_eq!(actual.values, staged.values);
                assert_eq!(actual.stochastic, staged.stochastic);
            }
        }
        let tiny = TableColumns {
            priors: &[0., PAD, 0., 1., 1e-80, 0., PAD, PAD, PAD],
            ..wide
        };
        assert_eq!(
            F32Table::from_columns(tiny).unwrap_err(),
            Error::Model { state: 1 }
        );
    }

    #[test]
    fn replacing_values_checks_every_player_and_preserves_previous_snapshots() {
        use std::sync::Arc;
        let old = Table::from_columns(input()).unwrap();
        for len in [0, 1, 5, 7] {
            assert_eq!(
                old.with_values(&vec![1.; len]).unwrap_err(),
                Error::Dimensions
            );
        }
        for i in 0..6 {
            for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let mut values = [0.; 6];
                values[i] = bad;
                assert_eq!(
                    old.with_values(&values).unwrap_err(),
                    Error::Model { state: i / 2 }
                );
            }
        }
        let mut values = [7., 4., 8., -10., 11., 12.];
        let new = old.with_values(&values).unwrap();
        let rebuilt = Table::from_columns(TableColumns {
            value: &values,
            ..input()
        })
        .unwrap();
        values.fill(0.);
        assert!(Arc::ptr_eq(&old.index, &new.index));
        assert!(Arc::ptr_eq(&old.data, &new.data));
        assert!(Arc::ptr_eq(&old.weights, &new.weights));
        assert_eq!(new.values(), rebuilt.values());
        assert_eq!(old.values(), input().value);

        let roots = [2, 0, 1, 0].map(Root::new);
        for (budget, max_depth) in [(0, None), (1, None), (6, Some(1)), (48, None)] {
            let cfg = Config {
                budget,
                max_depth,
                ..Config::default()
            };
            let expected = rebuilt.search_columns(&roots, cfg, 1).unwrap();
            let before = old.search_forest(&roots, cfg, 1).unwrap();
            let actual = new.search_forest(&roots, cfg, 2).unwrap();
            assert_eq!(actual.columns(), &expected);
            assert_ne!(before.columns(), actual.columns());
            assert_eq!(
                old.search_columns(&roots, cfg, 1).unwrap(),
                *before.columns()
            );
        }
        // All transforms must detach shared buffers before writing to them.
        let original = Table::from_columns(input()).unwrap();
        let rule = crate::Boltzmann::new(0.5).unwrap();
        let transform = |model: Table| {
            model
                .center_chance()
                .unwrap()
                .with_lookahead(rule)
                .unwrap()
                .with_potential(&[[1., 0.], [-2., 4.], [0., 0.]])
                .unwrap()
        };
        let result = transform(new);
        assert!(!Arc::ptr_eq(&old.data, &result.data));
        let direct = transform(rebuilt);
        assert_eq!(result.data, direct.data);
        assert_eq!(result.weights, direct.weights);
        assert_eq!(result.values(), direct.values());
        assert_eq!(old.data, original.data);
        assert_eq!(old.weights, original.weights);
        assert_eq!(old.values(), original.values());
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn value_uploads_keep_each_prepared_search_and_frozen_tree_independent() {
        let values = [7., 4., 8., -10., 11., 12.];
        let old = Table::from_columns(input()).unwrap();
        let rebuilt = Table::from_columns(TableColumns {
            value: &values,
            ..input()
        })
        .unwrap()
        .into_cuda(0);
        let roots = [2, 0, 1, 0].map(Root::new);
        let cfg = Config {
            budget: 24,
            ..Config::default()
        };
        let base = old.cuda(0);
        let mut first = base.prepare(&roots, cfg).unwrap();
        let before = first.run_columns().unwrap();
        let forest = base.search_forest(&roots, cfg).unwrap();
        assert!(matches!(
            base.with_values(&values[..5]),
            Err(Error::Dimensions)
        ));
        let updated = base.with_values(&values).unwrap();
        assert_eq!(before, first.run_columns().unwrap());
        drop(first);
        drop(base);
        let after = updated.search_columns(&roots, cfg).unwrap();
        assert_eq!(after, rebuilt.search_columns(&roots, cfg).unwrap());
        assert_ne!(before, after);
        let back = updated.with_values(old.values()).unwrap();
        drop(updated);
        drop(old);
        assert_eq!(before, back.search_columns(&roots, cfg).unwrap());
        assert_eq!(before, forest.columns().unwrap());
    }

    #[test]
    fn every_column_must_have_whole_aligned_rows() {
        let ok = input();
        for bad in [
            TableColumns { player: &[], ..ok },
            TableColumns {
                chance: Some(&[0]),
                ..ok
            },
            TableColumns {
                value: &[1.; 7],
                ..ok
            },
            TableColumns {
                legal: &[1; 10],
                ..ok
            },
            TableColumns {
                priors: &[0.; 8],
                ..ok
            },
            TableColumns {
                child: &[0; 10],
                ..ok
            },
            TableColumns {
                reward: &[1.; 17],
                ..ok
            },
            TableColumns {
                discount: &[1.; 10],
                ..ok
            },
            TableColumns { legal: &[], ..ok },
            TableColumns { value: &[], ..ok },
        ] {
            assert_eq!(Table::from_columns(bad).unwrap_err(), Error::Dimensions);
        }
    }

    #[test]
    fn invalid_last_coordinates_and_legal_priors_identify_their_state() {
        let ok = input();
        let mut reward = ok.reward.to_vec();
        reward[11] = f64::INFINITY;
        let mut value = ok.value.to_vec();
        value[5] = f64::INFINITY;
        let mut discount = ok.discount.to_vec();
        discount[5] = 1_f64.next_up();
        for (columns, state) in [
            (
                TableColumns {
                    reward: &reward,
                    ..ok
                },
                1,
            ),
            (
                TableColumns {
                    value: &value,
                    ..ok
                },
                2,
            ),
            (
                TableColumns {
                    discount: &discount,
                    ..ok
                },
                1,
            ),
        ] {
            assert_eq!(
                Table::from_columns(columns).unwrap_err(),
                Error::Model { state }
            );
        }
        let mut priors = ok.priors.to_vec();
        for bad in [-1., -f64::from_bits(1), f64::NAN, f64::INFINITY] {
            priors[5] = bad;
            assert_eq!(
                Table::from_columns(TableColumns {
                    priors: &priors,
                    ..ok
                })
                .unwrap_err(),
                Error::Model { state: 1 }
            );
        }
    }

    #[test]
    fn legal_zero_weight_links_and_empty_chance_rows_have_distinct_meanings() {
        let ok = input();
        for bad in [
            TableColumns {
                player: &[1, 2, 0],
                ..ok
            },
            TableColumns {
                child: &[1, BAD, 2, 0, 2, BAD, BAD, BAD, BAD],
                ..ok
            },
            TableColumns {
                child: &[1, BAD, 2, 0, 3, 1, BAD, BAD, BAD],
                ..ok
            },
            TableColumns {
                priors: &[0.; 9],
                ..ok
            },
            TableColumns {
                discount: &[1., PAD, 0., 0.5, 0.75, PAD, PAD, PAD, PAD],
                ..ok
            },
        ] {
            assert_eq!(
                Table::from_columns(bad).unwrap_err(),
                Error::Model { state: 1 }
            );
        }
        let deterministic = Table::from_columns(TableColumns { chance: None, ..ok }).unwrap();
        assert!(!deterministic.stochastic);
        let terminal = Table::from_columns(TableColumns {
            chance: Some(&[0, 1, 1]),
            ..ok
        })
        .unwrap();
        assert!(terminal.stochastic);
        assert_eq!(terminal.priors(2).collect::<Vec<_>>(), [-1.; 3]);
    }
}
