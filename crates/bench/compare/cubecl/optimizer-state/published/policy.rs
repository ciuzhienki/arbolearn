//! A real PolicyValue update with three identically shaped filters and two heads.
use super::{PolicyValue, Position, Target};
use crate::{
    _adam::bridge::Template,
    Error, ResidualConfig, ResidualNet,
    dqn::probe_check::{adam_record, equal},
};
use burn::module::Module;
use burn_pack::Reader;

type Student = PolicyValue<ResidualNet>;

fn compare(a: &Student, b: &Student) -> Result<(), crate::RecordError> {
    let weights = |x: &Student| x.network.clone().into_record().into_bytes();
    equal(weights(a)?, weights(b)?, 5)?;
    equal(a.optimizer.into_bytes()?, b.optimizer.into_bytes()?, 10)
}

pub(crate) fn spatial() -> Result<(), Box<dyn std::error::Error>> {
    let d = crate::default_device();
    let network = ResidualConfig {
        image: [3, 3, 2],
        width: 2,
        blocks: 1,
        actions: 3,
        values: 1,
    };
    let new = |seed| PolicyValue::indexed(ResidualNet::new(network, &d, seed)?, 1, &d, 0.003);
    let mut reference = new(27)?;
    let state =
        |i: usize| std::array::from_fn::<_, 18, _>(|j| ((i + j * 3) % 13) as f32 / 7. - 0.5);
    let (left, right) = (state(1), state(3));
    let a = Target {
        position: Position {
            features: &left,
            legal: &[2, 0],
        },
        policy: &[0.25, 0., 0.75],
        value: &[0.6],
    };
    let b = Target {
        position: Position {
            features: &right,
            legal: &[1, 0],
        },
        policy: &[0.625, 0.375, 0.],
        value: &[-0.5],
    };
    let x = reference.prepare_indexed(&[&a, &b], None)?;
    let y = reference.prepare_indexed(&[&b, &a], Some(&[&left, &right]))?;
    for batch in [&x, &y] {
        reference.update_prepared(batch)?;
    }
    let history = reference.checkpoint()?;
    let tensors = Reader::from_bytes(reference.optimizer.into_bytes()?)?.into_tensors()?;
    assert_eq!(tensors.len(), 10);
    assert_eq!(
        tensors
            .iter()
            .filter(|x| x.shape.to_vec() == [2, 2, 3, 3])
            .count(),
        6
    );
    let mut live = new(39)?;
    live.restore(&history)?;
    let (template, mut bank) = Template::adopt(&live.network, &d, adam_record(&history)?)?;
    template.reject_equal_shape_swap(&live.network, &bank)?;
    let mut scratch = new(22)?;
    // Each group keeps a fixed input layout, just as a single recording would.
    for batch in [&x, &y] {
        let initial = live.checkpoint()?;
        let mut held = new(171)?;
        held.restore(&initial)?;
        let (opt, watch) = template.bind(&live.network, &bank, usize::MAX)?;
        scratch.network = live.network.clone();
        scratch.optimizer = opt;
        let mut pending = bank.clone();
        for rate in [0.001, 0.007, 0.005] {
            let loss = scratch.update_prepared_with_rate(batch, rate)?;
            assert_eq!(loss, reference.update_prepared_with_rate(batch, rate)?);
            let output = watch.observe(&scratch.network)?;
            assert_eq!(output.clock, pending.clock + 1);
            pending = output;
        }
        drop(watch);
        // Force the only surviving Adam payload through the bridge.
        scratch.optimizer = crate::_adam::optimizer();
        for stop in [2, 5] {
            assert!(matches!(
                template.bind(&scratch.network, &pending, stop),
                Err(Error::Output)
            ));
            compare(&live, &held)?;
        }
        // A late failure can discard even a fully constructed optimizer.
        drop(template.bind(&scratch.network, &pending, usize::MAX)?);
        compare(&live, &held)?;
        let (optimizer, capture) = template.bind(&scratch.network, &pending, usize::MAX)?;
        drop(capture);
        live.network = scratch.network.clone();
        live.optimizer = optimizer;
        bank = pending;
        compare(&live, &reference)?;
    }
    let mut restored = new(88)?;
    restored.restore(&live.checkpoint()?)?;
    let expected = reference.update_prepared(&y)?;
    assert_eq!(restored.update_prepared(&y)?, expected);
    assert_eq!(live.update_prepared(&y)?, expected);
    compare(&restored, &reference)?;
    compare(&live, &reference)?;
    println!("PASS PolicyValue<ResidualNet> filters=3 heads=2 groups=2 rejected=7");
    Ok(())
}
