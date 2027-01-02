//! Exercise Burn's public backward contract on the Flex CPU backend.
use burn::tensor::{Device, Tensor};
use std::panic::{AssertUnwindSafe, catch_unwind};

fn gradients(between_merges: impl FnOnce(&Tensor<1>, Tensor<1>)) {
    let device = Device::flex().autodiff();
    let value = |v: f32| Tensor::<1>::from_floats([v], &device);
    let a = value(2.).require_grad();
    let input = value(3.);
    let b = input.clone().require_grad();
    let c = value(5.).require_grad();

    let branch = b.clone() + c.clone();
    between_merges(&b, input);
    let product = a.clone() * branch;

    // No backward pass has used c yet. The product can still use it as a leaf.
    let direct = c.backward();
    assert_eq!(c.grad(&direct).unwrap().into_scalar::<f32>(), 1.);
    let grads = product.backward();
    for (tensor, expected) in [(a, 8.), (b, 2.), (c, 2.)] {
        assert_eq!(tensor.grad(&grads).unwrap().into_scalar::<f32>(), expected);
    }
}

#[test]
fn direct_backward_after_two_merges() {
    gradients(|_, _| {});
}

#[test]
fn rejecting_a_second_backward_preserves_the_branch() {
    gradients(|b, _| {
        drop(b.backward());
        let Err(error) = catch_unwind(AssertUnwindSafe(|| b.backward())) else {
            panic!("a consumed step ran twice");
        };
        let message = error.downcast_ref::<String>().unwrap();
        assert!(message.contains("graph tape has already been consumed"));
    });
}

#[test]
fn tracking_the_same_input_again_preserves_the_branch() {
    gradients(|b, input| {
        drop(b.backward());
        assert!(input.require_grad().is_tracked());
    });
}
