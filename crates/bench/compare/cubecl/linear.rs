//! Integration test for the isolated Burn dispatch change. Use integer
//! data to make different reduction orders and matrix layouts comparable.
use burn::tensor::{Tensor, TensorData, module::linear};

fn compare<const D: usize>(shape: [usize; D], bias: bool, transpose: bool) {
    let run = |reference: bool| {
        let device = arbolearn_burn::default_device().autodiff();
        let elements = shape.iter().product::<usize>();
        let data: Vec<_> = (0..elements).map(|v| (v % 11) as f32 - 5.).collect();
        let x = Tensor::<D>::from_data(TensorData::new(data, shape), &device).require_grad();
        let w = Tensor::<2>::from_data([[2., 1., 0.], [-1., 2., 4.]], &device).require_grad();
        let b = Tensor::<1>::from_data([-1., 2.], &device).require_grad();
        let view = if transpose {
            x.clone().swap_dims(0, 1)
        } else {
            x.clone()
        };
        let mut out = view.dims();
        out[D - 1] = 2;
        let y = if reference {
            let product = view
                .reshape([elements / 3, 3])
                .matmul(w.clone().transpose());
            if bias {
                product + b.clone().unsqueeze_dim(0)
            } else {
                product
            }
            .reshape(out)
        } else {
            linear(view, w.clone().transpose(), bias.then(|| b.clone()))
        };
        assert_eq!(y.dims(), out);
        let g = y.clone().square().sum().backward();
        (
            y.into_data(),
            x.grad(&g).unwrap().into_data(),
            w.grad(&g).unwrap().into_data(),
            b.grad(&g).map(Tensor::into_data),
        )
    };
    let actual = run(false);
    assert_eq!(actual.3.is_some(), bias);
    assert_eq!(actual, run(true));
}

#[test]
fn dispatch_matches_the_flattened_reference() {
    for bias in [false, true] {
        compare([3], bias, false);
        compare([5, 3], bias, false);
        compare([2, 5, 3], bias, true);
        compare([2, 3, 1, 3], bias, true);
    }
}
