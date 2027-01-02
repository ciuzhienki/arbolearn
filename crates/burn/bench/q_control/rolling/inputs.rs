#![allow(clippy::unwrap_used)]
use super::*;
use crate::{
    _cube::refresh::tests::mark_stale,
    _network::read,
    dqn::{DqnConfig, Row, Rule},
};
use arbolearn::rl::{Discrete, End, Step};
use burn::tensor::TensorData;

fn rows() -> [Row<[f32; 2], ()>; 3] {
    let item = |x: f32, action, next| Row {
        observation: Discrete::new([x, x + 1.], [1, 2]),
        action,
        next,
        info: (),
    };
    [
        item(
            1.,
            2,
            Step {
                observation: Discrete::new([4., 5.], [2, 1]),
                end: End::Truncated,
                reward: 2.,
                discount: 0.5,
            },
        ),
        item(2., 1, Step::terminal(Discrete::new([f32::NAN; 2], []), -0.)),
        item(3., 1, Step::new(Discrete::new([6., 7.], [1, 2]), -4.)),
    ]
}

fn columns(b: &Batch) -> Vec<TensorData> {
    let mut data = vec![
        b.actions.current.clone().inner().into_data(),
        b.actions.taken.clone().inner().into_data(),
        b.base.clone().into_data(),
    ];
    if let Some(live) = &b.successors {
        data.extend([
            live.next.clone().into_data(),
            live.argmax_order().unwrap().clone().into_data(),
            live.weights.clone().into_data(),
        ]);
    }
    data
}

fn evaluate(b: &Batch) -> Result<Vec<f32>, Error> {
    let live = b.successors.as_ref().ok_or(Error::Dimensions)?;
    let scores = |values| {
        let data = if live.next.dims()[0] == 2 {
            vec![values, values]
        } else {
            // The closed lane must bypass both non-finite predictions.
            vec![values, [f32::NAN; 3], values]
        };
        let n = data.len();
        Tensor::<2>::from_data(
            TensorData::new(data.into_flattened(), [n, 3]),
            &b.base.device(),
        )
    };
    let critic = scores([f32::NAN, 4., -2.]);
    read(live.readout(&b.base, critic, || {
        Ok((live.selector == Rule::Double).then(|| scores([f32::NAN, 1., 1.])))
    })?)
}

#[test]
fn dense_inputs_keep_legal_tie_order_and_bypass_closed_rows() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let samples = rows();
    for rule in [Rule::Dqn, Rule::Double] {
        let config = DqnConfig {
            rule,
            gamma: 0.5,
            ..Default::default()
        };
        let compact = Batch::new(&samples.each_ref(), 2, 3, config, RootRule::Argmax, &d)?;
        assert!(compact.recorded_inputs().is_err());
        let dense = compact.dense_snapshot(&d, None)?;
        let expected = [if rule == Rule::Double { 1.5 } else { 3. }, -0., -2.];
        let private = Stack::pack(std::slice::from_ref(&dense))?.private_snapshot()?;
        let view = private.views(1)?.pop().ok_or(Error::Output)?;
        #[cfg(feature = "cube-lt")]
        assert_eq!(view.joint.is_some(), rule == Rule::Double);
        let view = view.batch;
        for batch in [&compact, &dense, &view] {
            let actual = evaluate(batch)?;
            assert_eq!(actual, expected);
            assert_eq!(actual[1].to_bits(), (-0f32).to_bits());
        }
        let live = dense.successors.as_ref().ok_or(Error::Dimensions)?;
        assert_eq!(read(live.next.clone())?, [4., 5., 4., 5., 6., 7.]);
        assert_eq!(read(live.weights.clone())?, [0.25, 0., 0.5]);
        let closed = Batch::new(&[&samples[1]; 3], 2, 3, config, RootRule::Argmax, &d)?;
        assert_eq!(closed.recorded_inputs()?.len(), 3);
        let full = closed.dense_snapshot(&d, Some(&compact))?;
        assert_eq!(full.recorded_inputs()?.len(), 6);
        assert!(
            evaluate(&full)?
                .iter()
                .all(|x| x.to_bits() == (-0f32).to_bits())
        );
    }
    Ok(())
}

#[test]
fn refresh_of_private_views_leaves_every_source_intact() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let [a, b, c] = rows();
    for bootstrap in [true, false] {
        let prepare = |rows: &[&Row<[f32; 2], ()>], targets: &[f64]| {
            let batch = if bootstrap {
                Batch::new(rows, 2, 3, DqnConfig::default(), RootRule::Argmax, &d)?
            } else {
                Batch::returns(rows, targets, 2, 3, &d)?
            };
            batch.dense_snapshot(&d, None)
        };
        let mut first = prepare(&[&a, &b, &c], &[2., -0., -4.])?;
        let second = prepare(&[&c, &a, &a], &[4., 5., 6.])?;
        let both = Tensor::<2>::from_data([[1f32, 2., 2.], [2., 3., -0.], [3., 4., -4.]], &d);
        first.actions.current = both.clone().slice([0..3, 0..2]).autodiff();
        first.base = both.slice([0..3, 2..3]);
        let before = columns(&first);
        let after = columns(&second);
        let batch = [first, second];
        let source = Stack::pack(&batch)?;
        let private = source.private_snapshot()?;
        let views = private.views(2)?;
        assert!(private.views(3).is_err());
        let reversed = Stack::pack(&[
            batch[1].dense_snapshot(&d, None)?,
            batch[0].dense_snapshot(&d, None)?,
        ])?;
        let destinations = private.recorded_inputs()?;
        for (src, expected) in [
            (&source, [&before, &after]),
            (&reversed, [&after, &before]),
            (&source, [&before, &after]),
        ] {
            let mut writes = Inputs::default();
            let inputs = src.recorded_inputs()?;
            assert_eq!(inputs.len(), destinations.len());
            for (dst, src) in destinations.iter().zip(inputs) {
                writes.push(dst, src)?;
            }
            writes.upload(|| Ok(()))?;
            for (view, expected) in views.iter().zip(expected) {
                assert_eq!(&columns(&view.batch), expected);
                #[cfg(feature = "cube-lt")]
                {
                    assert_eq!(view.joint.is_some(), bootstrap);
                    if let Some(joined) = &view.joint {
                        let n = view.batch.base.dims()[0];
                        let next = joined.clone().narrow(0, n, n).into_data();
                        assert_eq!(&next, expected.get(3).ok_or(Error::Output)?);
                    }
                }
            }
            assert_eq!(columns(&batch[0]), before);
            assert_eq!(columns(&batch[1]), after);
        }
    }
    Ok(())
}

#[test]
fn recording_rejects_a_wrong_readout_stream_or_failed_input() -> Result<(), Error> {
    let d = Device::cuda(0);
    if !eager_cuda(&d) {
        return Ok(());
    }
    let rows = rows();
    let make = |rule| Batch::new(&rows.each_ref(), 2, 3, DqnConfig::default(), rule, &d);
    let ties = make(RootRule::GREEDY)?;
    assert!(ties.dense_snapshot(&d, None).is_err());
    let dense = make(RootRule::Argmax)?.dense_snapshot(&d, None)?;
    StreamId::allocate().executes(|| assert!(dense.recorded_inputs().is_err()));
    mark_stale(&matrix(&dense.base)?);
    assert!(Stack::pack(&[dense]).is_err());
    Stack::pack(&[make(RootRule::Argmax)?.dense_snapshot(&d, None)?])?.private_snapshot()?;
    Ok(())
}
