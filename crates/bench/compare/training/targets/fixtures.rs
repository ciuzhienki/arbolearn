// Append to the isolated slots worker's joint.rs for the CUDA tests only.
#[cfg(all(
    test,
    feature = "cube-root",
    not(feature = "cpu"),
    not(feature = "fusion")
))]
mod slot_tests {
    use super::{Device, Error, Rows, Rule, Tensor};
    use crate::Mlp;
    use crate::dqn::profile::{FixedReplay, Replay};
    use crate::dqn::{Dqn, DqnConfig};
    use arbolearn::rl::{Discrete, End, Step, Transition};
    use arbolearn::root::Rule::Argmax;

    #[test]
    fn only_the_payoff_uses_the_map() -> Result<(), Error> {
        use crate::_cube::root::first_mapped;
        use burn::tensor::{Int, TensorData};
        let d = Device::cuda(0);
        assert!(crate::_cube::eager_cuda(&d));
        let index = |v, dims| Tensor::<2, Int>::from_data(TensorData::new(v, dims), &d);
        let excluded = i32::MAX;
        let order = index(
            vec![0i32, 1, excluded, 1, 0, excluded, excluded, 0, 1],
            [3, 3],
        );
        let target =
            Tensor::<2>::from_floats([[f32::NAN, 0., 11.], [-0., 4., f32::NAN], [7., 8., 9.]], &d);
        let online = Tensor::<2>::from_floats(
            [[f32::NAN; 3], [1., 1., 5.], [0., 0., 5.], [8., 0., 2.]],
            &d,
        );
        let map = index(vec![1, 1, 0], [3, 1]);
        let apply = |selector: Option<&Tensor<2>>, start, table: &Tensor<2, Int>| {
            first_mapped(&target, selector, &order, None, start, Some(table))
        };
        let y = apply(Some(&online), 1, &map).ok_or(Error::Dimensions)?;
        let actual = crate::_network::read(y)?;
        assert_eq!(actual, [-0., 4., 11.]);
        assert!(actual[0].is_sign_negative());
        let y = apply(None, 0, &map).ok_or(Error::Dimensions)?;
        assert_eq!(crate::_network::read(y)?, [4., 4., 11.]);
        for invalid in [3, -1] {
            let bad = index(vec![1, invalid, 0], [3, 1]);
            let y = apply(None, 0, &bad).ok_or(Error::Dimensions)?;
            let values = y.try_into_vec_as::<f32>().map_err(|_| Error::Output)?;
            assert_eq!(values[0], 4.);
            assert!(values[1].is_nan());
            assert_eq!(values[2], 11.);
        }
        let transposed = index(vec![1, 1, 0], [1, 3]);
        assert!(apply(None, 0, &transposed).is_none());
        Ok(())
    }

    #[test]
    fn refresh_after_a_terminal_step_and_a_partial_final_window() -> Result<(), Error> {
        let d = Device::cuda(0);
        assert!(crate::_cube::eager_cuda(&d));
        let live = |x, y, mask| Transition {
            observation: Discrete::new(vec![x], [2, 1]),
            action: 2,
            info: (),
            next: Step {
                observation: Discrete::new(vec![y], mask),
                reward: 0.25,
                discount: 0.5,
                end: End::Truncated,
            },
        };
        let a = live(0.5f32, 0.75, [1, 2]);
        let b = live(-0.25, 0.75, [0, 1]);
        let c = live(-0.5, 1.25, [2, 1]);
        let mut end = a.clone();
        end.next = Step::terminal(Discrete::new(vec![], []), -1.);
        for rule in [Rule::Dqn, Rule::Double] {
            let config = DqnConfig {
                sync_every: 3,
                rule,
                ..Default::default()
            };
            let model = Mlp::new(1, 7, 3, &d, 26)?;
            let initial = model.export()?;
            let mut learner = Dqn::new(model, &d, config)?;
            let rows = [
                vec![&a, &end, &c],
                vec![&c, &b],
                vec![&end],
                vec![&end],
                vec![&a, &b],
                vec![&b, &a],
                vec![&end, &a, &c],
                vec![&c, &end, &b],
            ];
            let batches = rows
                .iter()
                .map(|r| learner.prepare_with_rule(r, Argmax))
                .collect::<Result<Vec<_>, _>>()?;
            let plan = Rows::prepare(&batches, 3, &d)?;
            let starts: Vec<_> = plan.iter().map(|s| s.as_ref().map(|x| x.first)).collect();
            assert_eq!(
                starts,
                [
                    Some(0),
                    Some(0),
                    None,
                    None,
                    Some(4),
                    Some(4),
                    Some(6),
                    Some(6)
                ]
            );
            let padded = plan[4].as_ref().unwrap().input.clone().unwrap();
            assert_eq!(crate::_network::read(padded)?, [0.75, 0.]);
            let expected: Vec<_> = batches
                .iter()
                .map(|batch| learner.update_prepared(batch))
                .collect::<Result<_, _>>()?;
            let mut run = FixedReplay::record(&initial, &d, config, batches)?;
            for _ in 0..2 {
                let updates = run.fit()?;
                for (a, b) in updates.iter().zip(&expected) {
                    assert_eq!((a.step, a.synced), (b.step, b.synced));
                    assert!((a.loss - b.loss).abs() <= 2e-5 * (1. + b.loss.abs()));
                }
                assert_eq!(updates.len(), expected.len());
                for (x, y) in [
                    (run.weights()?, learner.model().export()?),
                    (run.target_weights()?, learner.target().export()?),
                ] {
                    assert_eq!(x.data.len(), y.data.len());
                    for (a, b) in x.data.iter().zip(&y.data) {
                        assert!((a - b).abs() <= 2e-5 * (1. + b.abs()));
                    }
                }
            }
            let p = live(0.25, 0., [1, 2]);
            let n = live(0.25, -0., [1, 2]);
            let over = [
                learner.prepare_with_rule(&[&p, &c], Argmax)?,
                learner.prepare_with_rule(&[&n, &c], Argmax)?,
            ];
            assert!(Rows::prepare(&over, 2, &d)?.iter().all(Option::is_none));
            let single = [
                learner.prepare_with_rule(&[&p, &c], Argmax)?,
                learner.prepare_with_rule(&[&p, &c], Argmax)?,
            ];
            assert!(Rows::prepare(&single, 1, &d)?.iter().all(Option::is_none));
            assert!(Rows::prepare(&single, 2, &d)?.iter().all(Option::is_some));
        }
        Ok(())
    }
}
