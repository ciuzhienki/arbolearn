use super::{ResidualConfig, ResidualNet, Tensor, config, default_device};
use crate::_network::{heads, matrix, read, train};
use crate::{Error, Network};

fn inputs(n: usize) -> Tensor<2> {
    let data = (0..12 * n)
        .map(|i| (((7 * i + 5) % 23) as f32 - 11.) / 8.)
        .collect();
    matrix(data, 12, &default_device().autodiff()).require_grad()
}

fn outputs(split: bool, n: usize, p: usize, v: usize, reduce: bool) -> Vec<Vec<f32>> {
    let device = default_device();
    let spec = ResidualConfig {
        values: 2,
        ..config()
    };
    let mut model = ResidualNet::new(spec, &device, 917).unwrap();
    if reduce {
        model = model.with_reduction_heads();
    }
    let model = train(model, &device).unwrap();
    let x = inputs(n);
    let (scores, values) = if split {
        heads::predict(&model, x.clone(), [p, 3], [v, 2])
    } else {
        heads::joined(&model, x.clone(), [p, 3], [v, 2])
    }
    .unwrap();
    let loss = (scores.clone() + 0.25).square().sum() - values.clone().square().sum();
    let grads = loss.backward();
    vec![
        read(scores).unwrap(),
        read(values).unwrap(),
        read(model.policy.weight.val().grad(&grads).unwrap()).unwrap(),
        read(model.value.weight.val().grad(&grads).unwrap()).unwrap(),
        read(model.stem.weight.val().grad(&grads).unwrap()).unwrap(),
        read(model.blocks[0].second.weight.val().grad(&grads).unwrap()).unwrap(),
        read(x.grad(&grads).unwrap()).unwrap(),
    ]
}

#[test]
fn shared_rows_separate_rows_and_partial_overlap_preserve_adjoints() {
    for (n, p, v) in [(1, 1, 1), (4, 2, 2), (4, 2, 4), (5, 4, 2), (3, 1, 2)] {
        for reduce in [false, true] {
            let a = outputs(true, n, p, v, reduce);
            let b = outputs(false, n, p, v, reduce);
            for (i, (a, b)) in a.iter().zip(&b).enumerate() {
                assert_eq!(a.len(), b.len());
                assert!(b.iter().any(|x| *x != 0.), "empty control {i}");
                for (&x, &y) in a.iter().zip(b) {
                    assert!(
                        (x - y).abs() <= 4e-5 * (1. + y.abs()),
                        "rows {n},{p},{v}, reduce {reduce}, slot {i}: {x} vs {y}"
                    );
                }
            }
        }
    }
}

#[test]
fn alternate_output_partitions_keep_column_order_and_validate_shapes() {
    let model = ResidualNet::new(config(), &default_device(), 41).unwrap();
    let all = read(model.forward(inputs(3))).unwrap();
    let (policy, value) = model.forward_heads(inputs(3), [2, 2], [1, 2]).unwrap();
    assert_eq!(read(policy).unwrap(), [all[0], all[1], all[4], all[5]]);
    assert_eq!(read(value).unwrap(), [all[10], all[11]]);
    // The dedicated and fallback column layouts must reject this before
    // the encoder reshapes each example into a spatial grid.
    for (p, v) in [([2, 3], [1, 1]), ([2, 2], [1, 2])] {
        let short = Tensor::zeros([3, model.inputs() - 1], &default_device());
        assert!(matches!(
            model.forward_heads(short, p, v),
            Err(Error::Dimensions)
        ));
    }
    for (p, v) in [
        ([1, 3], [1, 1]),
        ([0, 3], [3, 1]),
        ([3, 3], [4, 1]),
        ([3, 0], [3, 4]),
        ([3, 3], [3, 2]),
        ([3, usize::MAX], [3, 1]),
    ] {
        assert!(matches!(
            model.forward_heads(inputs(3), p, v),
            Err(Error::Dimensions)
        ));
    }
}
