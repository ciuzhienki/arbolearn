//! The state type is independent of the arithmetic used for tree backup.

use super::*;

#[cube(launch)]
#[allow(clippy::too_many_arguments, clippy::indexing_slicing)]
fn step<S: Numeric>(
    seed: u32,
    offset: u32,
    state: &[S],
    actions: &[u32],
    visits: &[u32],
    child: &mut [S],
    actor: &mut [u32],
    discount: &mut [f64],
    reward: &mut [f64],
    value: &mut [f64],
    prior: &mut [f64],
) {
    let row = ABSOLUTE_POS;
    if row < actions.len() && actions[row] < 2 {
        // For u64 the marker and its neighbor round to the same f64.
        // Dropping even the least significant bit breaks the reply.
        let marker = state[2 * row + 1];
        if marker == S::max_value() - S::from_int(1) {
            let remaining = state[2 * row] - S::from_int(1);
            child[2 * row] = remaining;
            child[2 * row + 1] = marker;
            actor[row] = if remaining == S::from_int(2) {
                1u32
            } else {
                0u32
            };
            discount[row] = 0.5;
            reward[row] = score(seed, offset as usize + row, visits[row], actions[row]);
            value[row] = f64::cast_from(remaining);
            if remaining > S::from_int(0) {
                prior[2 * row] = 1.;
                prior[2 * row + 1] = 3.;
            }
        }
    }
}

fn run<S: Numeric + CubeElement>(b: &CudaExpansion<'_, S>) -> Result<(), Error> {
    let (n, width) = b.state.shape();
    assert_eq!(width, 2);
    assert_eq!(b.child.shape(), (n, 2));
    assert_eq!(b.reward.shape(), (n, 1));
    assert_eq!(b.prior.shape(), (n, 2));
    // SAFETY: The two state matrices have exactly 2*n elements of
    // type S. Inputs and outputs are disjoint and used on this stream.
    unsafe {
        step::launch::<S>(
            b.client,
            CubeCount::Static(n.div_ceil(64) as u32, 1, 1),
            CubeDim::new(b.client, 64),
            b.rollout_seed,
            b.offset as u32,
            b.state.arg(),
            b.action.arg(),
            b.visit.arg(),
            b.child.arg(),
            b.actor.arg(),
            b.discount.arg(),
            b.reward.arg(),
            b.value.arg(),
            b.prior.arg(),
        );
    }
    Ok(())
}

fn check_cpu(
    actual: &arbolearn_device::Columns,
    reference: &arbolearn_device::Columns,
    epsilon: f64,
) {
    assert_eq!(actual.action, reference.action);
    assert_eq!(actual.visits, reference.visits);
    assert_eq!(actual.value, reference.value);
    assert_eq!(actual.qvalues, reference.qvalues);
    // CUDA exp and fused operations can round differently from the CPU
    // when normalizing the policy and accumulating its weighted value.
    for (xs, ys) in [
        (&actual.improved, &reference.improved),
        (&actual.policy_value, &reference.policy_value),
    ] {
        assert_eq!(xs.len(), ys.len());
        for (i, (&a, &b)) in xs.iter().zip(ys).enumerate() {
            assert!(
                (a - b).abs() <= 8. * epsilon * b.abs().max(1.),
                "slot {i}: {a} vs {b}"
            );
        }
    }
}

fn compare<S: Numeric + CubeElement>(max_depth: Option<u32>) {
    let predictions = [1, 4, 0]
        .map(|n| start(n as f64).map_state(|_| [S::from_int(n), S::max_value() - S::from_int(1)]));
    let m = BatchedModel::new(predictions.to_vec())
        .unwrap()
        .with_chance()
        .with_batch_limit(NonZeroUsize::new(69).unwrap());
    let batch = roots();
    let config = Config {
        budget: 11,
        max_depth,
        rollout_seed: 237,
        ..Config::default()
    };
    let reference = model().with_batch_limit(NonZeroUsize::new(69).unwrap());
    let wanted = reference.search_columns(&batch, config, cpu).unwrap();
    let promoted = m
        .cuda_typed::<S>(0)
        .unwrap()
        .search_columns(&batch, config, run)
        .unwrap();
    let classic = reference
        .cuda(0)
        .unwrap()
        .search_columns(&batch, config, gpu)
        .unwrap();
    assert_eq!(promoted, classic);
    check_cpu(&promoted, &wanted, f64::EPSILON);
    let reference = reference.into_f32().unwrap();
    let wanted = reference.search_columns(&batch, config, cpu).unwrap();
    let low = m
        .into_f32()
        .unwrap()
        .cuda_typed::<S>(0)
        .unwrap()
        .search_columns(&batch, config, run)
        .unwrap();
    let classic = reference
        .cuda(0)
        .unwrap()
        .search_columns(&batch, config, gpu)
        .unwrap();
    assert_eq!(low, classic);
    check_cpu(&low, &wanted, f64::from(f32::EPSILON));
}

#[test]
fn mixed_precision_and_exact_bitboards() {
    for depth in [None, Some(1), Some(2)] {
        compare::<f32>(depth);
        compare::<u32>(depth);
        compare::<u64>(depth);
    }
}

#[test]
fn invalid_initial_component_keeps_the_original_index() {
    for x in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
        let predictions = [1., x].map(|n| start(1.).map_state(|_| [n]));
        let m = BatchedModel::new(predictions.to_vec()).unwrap();
        assert_eq!(
            m.cuda_typed::<f32>(0).err(),
            Some(Error::Model { state: 1 })
        );
    }
}
