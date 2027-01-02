use super::*;
use arbolearn::root::decision_mass_with_tolerance;

fn batch(actions: usize, players: usize, policy: &[f64], value: &[f64]) -> CudaDecisionBatch {
    let client = cubecl::Device::Cuda(CudaDevice { index: 0 }).client();
    CudaDecisionBatch {
        actions,
        players,
        scores: None,
        priced: None,
        policy: Buffer::upload(&client, policy),
        value: Buffer::upload(&client, value),
        client,
    }
}

fn open(actions: usize, rows: usize) -> CudaTrainingMask {
    CudaTrainingMask::new(actions, &vec![false; actions * rows], 0).unwrap()
}

fn read(labels: CudaTrainingLabels) -> (Vec<f32>, Vec<f32>) {
    let (client, device, policy, value) = labels.into_parts();
    assert!(matches!(device, cubecl::Device::Cuda(d) if d.index == 0));
    let [p, v] = [policy, value].map(|handle| {
        let bytes = client.read_one(handle).unwrap();
        f32::from_bytes(&bytes).to_vec()
    });
    (p, v)
}

fn single(xs: &[f64]) -> Vec<f32> {
    xs.iter().map(|&x| x as f32).collect()
}

#[test]
fn many_rows_and_players_keep_row_major_order_and_outlive_their_inputs() {
    // More than two blocks of 128 threads, with a partial last block.
    let rows = 301;
    let mut policy = Vec::new();
    let mut illegal = Vec::new();
    for row in 0..rows {
        let p = row as f64 / rows as f64;
        policy.extend([p, if row % 2 == 0 { 0. } else { -0. }, 1. - p]);
        illegal.extend([false, true, false]);
    }
    let value = (0..2 * rows)
        .map(|i| (i as f64 - 300.) / 7.)
        .collect::<Vec<_>>();
    let decisions = batch(3, 2, &policy, &value);
    let mask = CudaTrainingMask::new(3, &illegal, 0).unwrap();
    let first = decisions.training_labels(&mask, 1e-10).unwrap();
    let second = decisions.training_labels(&mask, 1e-10).unwrap();
    assert_eq!(first.shape(), (rows, 3, 2));
    let source = decisions.read().unwrap();
    assert_eq!(source.policy.as_slice(), policy);
    assert_eq!(source.value.as_slice(), value);
    drop((decisions, mask));
    let expected = (single(&policy), single(&value));
    assert_eq!(read(first), expected);
    assert_eq!(read(second), expected);
}

#[test]
fn policy_checks_agree_with_the_serial_rule() {
    let e = 2f64.powi(-54);
    let rows = [
        [0.5, 0.25, 0.25, 0., -0.],
        // The same terms round to one in this order, but not in the reverse order.
        [1., e, e, e, e],
        [e, e, e, e, 1.],
        [0.2, 0.2, 0.2, 0.2, 0.2],
        [0.5, 0.5, 1e-7, 0., 0.],
        [0.5, 0.25, 0., 0., 0.],
        [0., 0., 0., 0., 0.],
        [1.5, -0.5, 0., 0., 0.],
        [1., -1e-300, 0., 0., 0.],
        [1. + f64::EPSILON, 0., 0., 0., 0.],
        [f64::NAN, 1., 0., 0., 0.],
        [f64::INFINITY, 0., 0., 0., 0.],
    ];
    let mask = open(5, 1);
    for tolerance in [0., 1e-10, 1e-6, 0.25, 0.5] {
        for row in &rows {
            let serial = decision_mass_with_tolerance(row.iter().copied(), tolerance).is_ok();
            let result = batch(5, 1, row, &[0.]).training_labels(&mask, tolerance);
            let expected = (!serial).then_some(Error::Root { row: 0 });
            assert_eq!(result.err(), expected, "{row:?} with {tolerance}");
        }
    }
    let forward = batch(5, 1, &rows[1], &[0.]).training_labels(&mask, 0.);
    let reverse = batch(5, 1, &rows[2], &[0.]).training_labels(&mask, 0.);
    assert!(forward.is_ok() && reverse.is_err());
}

#[test]
fn labels_and_frozen_critics_share_ordered_mass_boundaries() {
    use crate::cuda::targets::CudaRootBatch;

    let check = |row: &[f64], rows: usize| {
        let accepted = decision_mass_with_tolerance(row.iter().copied(), 1e-10).is_ok();
        let expected = (!accepted).then_some(Error::Root { row: 0 });
        let width = row.len();
        let decisions = batch(width, 1, &row.repeat(rows), &vec![0.; rows]);
        let labels = decisions.training_labels(&open(width, rows), 1e-10);
        assert_eq!(labels.err(), expected);
        let critic =
            CudaRootBatch::from_owned_scores(width, vec![2.; width * rows], None, None, 0).unwrap();
        assert_eq!(decisions.with_critic(&critic).err(), expected);
    };

    // Short rows can reach the tolerance from either side in lane order.
    let e = f64::EPSILON / 2.;
    let mut row = [1., e, e, 1e-10 - e];
    for _ in 0..2 {
        check(&row, 4096);
        row.reverse();
    }

    // The tail forms a second group, including its first half-ulp slot.
    let n = 1 << 16;
    let mut wide = vec![0.; n + 4];
    wide[0] = 1.;
    wide[n..].fill(e);
    wide[n + 3] = 1e-10 - f64::EPSILON;
    check(&wide, 1);
    wide[n + 3] = 0.;
    check(&wide, 1);
}

#[test]
fn forbidden_mass_is_rejected_before_it_rounds_to_zero() {
    let tiny = 1e-60_f64;
    assert_eq!(tiny as f32, 0.);
    let policy = [0., 1., tiny, 1.];
    let decisions = batch(2, 1, &policy, &[1., 2.]);
    let mask = CudaTrainingMask::new(2, &[true, false, true, false], 0).unwrap();
    assert_eq!(
        decisions.training_labels(&mask, 1e-6).err(),
        Some(Error::Root { row: 1 })
    );
    // The same probability is harmless on an available slot.
    let labels = decisions.training_labels(&open(2, 2), 1e-6).unwrap();
    assert_eq!(read(labels).0, [0., 1., 0., 1.]);
}

#[test]
fn values_must_be_finite_after_rounding() {
    let max = f64::from(f32::MAX);
    // Slightly above the largest f32, but still rounded down to it.
    let near = max * (1. + 2f64.powi(-26));
    assert!(near > max);
    let mask = open(1, 2);
    let labels = batch(1, 2, &[1., 1.], &[max, -max, near, -near])
        .training_labels(&mask, 0.)
        .unwrap();
    let m = f32::MAX;
    assert_eq!(read(labels).1, [m, -m, m, -m]);
    for bad in [1e39, -1e39, f64::INFINITY, f64::NAN] {
        let result = batch(1, 2, &[1., 1.], &[0., 0., 0., bad]).training_labels(&mask, 0.);
        assert_eq!(result.err(), Some(Error::Numerical { row: 1 }));
    }
}

#[test]
fn report_the_first_bad_row_and_prefer_its_policy_error() {
    let mask = open(1, 3);
    for (policy, value, expected) in [
        ([1., 1., 0.], [0., 1e39, 0.], Error::Numerical { row: 1 }),
        ([1., 0., 1.], [0., 0., 1e39], Error::Root { row: 1 }),
        ([1., 1., 0.], [0., 0., 1e39], Error::Root { row: 2 }),
    ] {
        let result = batch(1, 1, &policy, &value).training_labels(&mask, 1e-6);
        assert_eq!(result.err(), Some(expected));
    }
}

#[test]
fn malformed_masks_and_arguments_are_rejected() {
    let mask = |actions, flags: &[bool]| CudaTrainingMask::new(actions, flags, 0).err();
    assert_eq!(mask(0, &[false]), Some(Error::Dimensions));
    assert_eq!(mask(2, &[]), Some(Error::Dimensions));
    assert_eq!(mask(2, &[false; 3]), Some(Error::Dimensions));
    assert_eq!(
        mask(2, &[true, false, true, true]),
        Some(Error::Root { row: 1 })
    );
    let decisions = batch(2, 1, &[1., 0., 0., 1.], &[0., 0.]);
    // Equal slot counts do not make the shapes compatible.
    for other in [open(4, 1), open(1, 4), open(2, 1), open(2, 3)] {
        assert_eq!(
            decisions.training_labels(&other, 0.).err(),
            Some(Error::Dimensions)
        );
    }
    let fits = open(2, 2);
    for tolerance in [-1e-10, 1., f64::INFINITY, f64::NAN] {
        assert_eq!(
            decisions.training_labels(&fits, tolerance).err(),
            Some(Error::Config)
        );
    }
    assert!(decisions.training_labels(&fits, 0.).is_ok());
    if crate::cuda::device_count() > 1 {
        let remote = CudaTrainingMask::new(2, &[false; 4], 1).unwrap();
        assert!(matches!(
            decisions.training_labels(&remote, 0.),
            Err(Error::Device(_))
        ));
    }
}

#[test]
fn direct_single_precision_keeps_unvisited_probabilities_and_checks_mass() {
    use crate::{Config, Edge, Root, State, Table};
    let edge = Some(Edge {
        child: 0,
        prior: 1.,
        reward: vec![0.25, -0.5],
        discount: 0.5,
    });
    let table = Table::new(&[State {
        player: 1,
        chance: false,
        value: vec![1., -1.],
        actions: vec![edge; 3],
    }])
    .unwrap();
    let single_table = table
        .to_f32()
        .unwrap()
        .with_compensated_backups()
        .into_cuda(0);
    let roots = [
        Root {
            budget: Some(0),
            ..Root::new(0)
        },
        Root::new(0),
    ];
    let mask = open(3, 2);
    let mut search = single_table
        .prepare(
            &roots,
            Config {
                budget: 19,
                ..Default::default()
            },
        )
        .unwrap();
    let expected = search.run_columns().unwrap();
    // Three rounded thirds require a precision-aware tolerance. Their sum in
    // f64 differs from one even though the f32 sum may equal one.
    assert_eq!(
        (&mut search).training_labels(&mask, 1e-10).err(),
        Some(Error::Root { row: 0 })
    );
    let blocked = CudaTrainingMask::new(3, &[false, true, false, false, false, false], 0).unwrap();
    assert_eq!(
        (&mut search).training_labels(&blocked, 1e-6).err(),
        Some(Error::Root { row: 0 })
    );
    let labels = (&mut search).training_labels(&mask, 1e-6).unwrap();
    assert_eq!(
        read(labels),
        (single(&expected.improved), single(&expected.policy_value))
    );
}

#[test]
fn a_recurrent_search_feeds_the_same_labels_as_its_snapshot() {
    use crate::{Config, Recurrent, Root};
    let model = Recurrent::from_affine(
        &[[1.]],
        &[1., 1., 0., 0., 0., 0., 1., 0.],
        &[0.75, 0.],
        &[0.; 6],
    )
    .unwrap();
    let device = model.cuda(0);
    let roots = [
        Root::new(0),
        Root {
            budget: Some(0),
            ..Root::new(0)
        },
    ];
    let mut rollout = device
        .prepare(
            &roots,
            Config {
                budget: 13,
                ..Default::default()
            },
        )
        .unwrap();
    let mask = open(2, 2);
    let original = rollout.run_decisions().unwrap();
    let labels = (&mut rollout).training_labels(&mask, 1e-6).unwrap();
    assert_eq!(
        read(labels),
        read(original.training_labels(&mask, 1e-6).unwrap())
    );
}

#[test]
fn forbidden_slots_cross_word_and_row_boundaries_without_padding() {
    for width in [3, 31, 32, 33, 65] {
        let rows = 5;
        let mut illegal = vec![true; width * rows];
        let mut targets = vec![0.; illegal.len()];
        for (row, (mask, policy)) in illegal
            .chunks_exact_mut(width)
            .zip(targets.chunks_exact_mut(width))
            .enumerate()
        {
            let live = match row {
                0 => 0,
                1 => width - 1,
                _ => (row * 31) % width,
            };
            mask[live] = false;
            policy[live] = 1.;
        }
        let mask = CudaTrainingMask::new(width, &illegal, 0).unwrap();
        assert_eq!(mask.illegal.len, illegal.len().div_ceil(32));
        let validate = |policy: &[f64]| {
            batch(width, 1, policy, &[0.; 5])
                .training_labels(&mask, 0.)
                .err()
        };
        assert_eq!(validate(&targets), None);
        for row in 0..rows {
            let mut bad = targets.clone();
            bad[row * width..(row + 1) * width].rotate_left(1);
            assert_eq!(validate(&bad), Some(Error::Root { row }));
        }
    }
}
