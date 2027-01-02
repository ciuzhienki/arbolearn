//! Exercise the packed replay layout as well as the eventual value.

use super::*;
use crate::_network::read;
use arbolearn::rl::{Discrete, Step};

fn batch(selector: Rule, rule: RootRule, device: &Device) -> Result<Batch, Error> {
    let row = |next| Row {
        observation: Discrete::new([1f32], [0]),
        action: 0,
        info: (),
        next,
    };
    // A closed edge aliases the first compact root. The live decisions
    // reverse the legal order of a tie, leaving physical slot zero masked.
    let a = row(Step::new(Discrete::new([1.], [2, 1, 3]), -0.));
    let b = row(Step::terminal(Discrete::new([0.], []), -0.));
    let c = row(Step::new(Discrete::new([1.], [1, 2, 3]), -0.));
    let config = DqnConfig {
        rule: selector,
        gamma: 1.,
        ..Default::default()
    };
    Batch::new(&[&a, &b, &c], 1, 4, config, rule, device)
}

fn evaluate(
    batch: &Batch,
    critic: [f32; 4],
    selector: Option<[f32; 4]>,
) -> Result<Vec<f32>, Error> {
    let live = batch.successors.as_ref().ok_or(Error::Dimensions)?;
    let make = |q| Tensor::<2>::from_data([q; 2], &batch.base.device());
    read(live.readout(&batch.base, make(critic), || Ok(selector.map(make)))?)
}

#[test]
fn single_head_greedy_rules_share_the_prepared_maximum() -> Result<(), Error> {
    let device = crate::default_device();
    let ordered = cfg!(feature = "cpu-fast");
    #[cfg(feature = "cube-root")]
    let ordered = ordered || crate::_cube::eager_cuda(&device);
    for rule in [RootRule::Argmax, RootRule::GREEDY, RootRule::Elite(1)] {
        let batch = batch(Rule::Dqn, rule, &device)?;
        let live = batch.successors.as_ref().unwrap();
        assert!(matches!(live.root, Readout::Weighted(RootRule::Argmax)));
        assert_eq!(matches!(live.support, Support::Order(_)), ordered);
        for v in [7., f32::MAX, -f32::MAX] {
            assert_eq!(evaluate(&batch, [f32::NAN, v, v, v], None)?, [v, -0., v]);
        }
        let zeros = evaluate(&batch, [f32::NAN, 0., -0., -1.], None)?;
        assert_eq!(zeros, [0.; 3]);
        if ordered {
            assert_eq!(zeros[0].to_bits(), (-0f32).to_bits());
            assert_eq!(zeros[2].to_bits(), 0f32.to_bits());
        }
        assert_eq!(
            evaluate(&batch, [0., 1., 1., f32::NEG_INFINITY], None),
            Err(Error::Output)
        );
    }
    Ok(())
}

#[test]
fn double_head_ties_still_evaluate_the_requested_distribution() -> Result<(), Error> {
    let device = crate::default_device();
    let target = [f32::NAN, 4., -2., 7.];
    let online = [f32::INFINITY, 3., 3., 1.];
    for rule in [RootRule::Argmax, RootRule::GREEDY, RootRule::Elite(1)] {
        let batch = batch(Rule::Double, rule, &device)?;
        let live = batch.successors.as_ref().unwrap();
        assert!(matches!(live.root, Readout::Weighted(r) if r == rule));
        assert_eq!(
            matches!(live.support, Support::Order(_)),
            rule == RootRule::Argmax
        );
        let expected = if rule == RootRule::Argmax {
            [-2., -0., 4.]
        } else {
            [1., -0., 1.]
        };
        assert_eq!(evaluate(&batch, target, Some(online))?, expected);
        for bad_selector in [false, true] {
            let mut q = online;
            let mut y = target;
            if bad_selector {
                q[3] = f32::NAN;
            } else {
                y[3] = f32::INFINITY;
            }
            assert_eq!(evaluate(&batch, y, Some(q)), Err(Error::Output));
        }
    }
    Ok(())
}
