use super::*;
use crate::{Mlp, planning::Target};
use arbolearn::root::Rule;
use arbolearn_device::{
    Config, Edge, Root, State, Table,
    cuda::{CudaDecisionBatch, CudaRootBatch},
};

fn student(players: usize) -> PolicyValue<Mlp> {
    let device = Device::cuda(0);
    let network = Mlp::new(2, 8, 3 + players, &device, 37).unwrap();
    PolicyValue::indexed(network, players, &device, 0.01).unwrap()
}

fn game() -> Table {
    let edge = |child, first: f64| {
        Some(Edge {
            prior: 1.,
            child,
            discount: 0.75,
            reward: vec![first, 0.5 - first],
        })
    };
    let state = |player, actions| State {
        player,
        chance: false,
        value: vec![0.25, -0.75],
        actions,
    };
    Table::new(&[
        state(1, vec![edge(1, 0.), None, edge(2, -1.)]),
        state(0, vec![None, edge(2, 1.), None]),
        state(0, vec![None; 3]),
    ])
    .unwrap()
}

fn positions() -> [Position<'static>; 3] {
    let choice = Position {
        features: &[0., 0.5],
        legal: &[2, 0],
    };
    let forced = Position {
        features: &[1., 0.],
        legal: &[1],
    };
    [choice, forced, choice]
}

fn host(learner: &PolicyValue<Mlp>, decisions: &CudaDecisionBatch) -> PreparedBatch {
    let data = decisions.read().unwrap();
    from_planes(learner, data.policy.as_slice(), data.value.as_slice())
}

fn from_planes(learner: &PolicyValue<Mlp>, policies: &[f64], values: &[f64]) -> PreparedBatch {
    assert_eq!(policies.len(), 3 * positions().len());
    assert_eq!(values.len(), 2 * positions().len());
    let rows: Vec<_> = positions()
        .into_iter()
        .zip(policies.as_chunks::<3>().0)
        .zip(values.as_chunks::<2>().0)
        .map(|((position, policy), value)| Target {
            position,
            policy,
            value,
        })
        .collect();
    learner
        .prepare_indexed(&rows.iter().collect::<Vec<_>>(), None)
        .unwrap()
}

#[test]
fn resident_search_and_forest_train_like_checked_host_targets() {
    let mut a = student(2);
    let mut b = student(2);
    let (direct, original, search_gpu, search_host, tree_gpu, tree_host) = {
        let device = game();
        let table = device.cuda(0);
        let config = Config {
            budget: 12,
            trace_decay: 0.6,
            search_single_action: true,
            ..Default::default()
        };
        let roots = [Root::new(0), Root::new(1), Root::new(0)];
        let inputs = a.prepare_cuda_positions(&positions()).unwrap();
        assert_eq!(inputs.rows(), 3);
        let mut workspace = table.prepare(&roots, config).unwrap();
        let direct = a.prepare_cuda_decisions(&inputs, &mut workspace).unwrap();
        let batch = workspace.run_decisions().unwrap();
        let x = a.prepare_cuda_decisions(&inputs, &batch).unwrap();
        let mut forest = table.search_forest(&roots, config).unwrap();
        let original = a.prepare_cuda_decisions(&inputs, &forest).unwrap();
        let y = forest
            .decisions(Rule::Visits, Rule::Boltzmann(0.7))
            .unwrap();
        let z = a.prepare_cuda_decisions(&inputs, &y).unwrap();
        assert_eq!(x.rows(), 3);
        assert_eq!(z.rows(), 3);
        (direct, original, x, host(&b, &batch), z, host(&b, &y))
    };
    // The workspace, decisions and positions have all been dropped.
    for _ in 0..2 {
        let got = a
            .fit_prepared([&direct, &original, &search_gpu, &tree_gpu])
            .unwrap();
        let expected = b
            .fit_prepared([&search_host, &search_host, &search_host, &tree_host])
            .unwrap();
        assert_eq!(got, expected);
        assert_eq!(a.model().export().unwrap(), b.model().export().unwrap());
    }
}

#[test]
fn direct_single_precision_updates_match_the_same_raw_policy_on_the_host() {
    let mut direct = student(2);
    let mut reference = student(2);
    let inputs = direct.prepare_cuda_positions(&positions()).unwrap();
    let table = game()
        .to_f32()
        .unwrap()
        .with_compensated_backups()
        .into_cuda(0);
    let roots = [
        Root {
            budget: Some(0),
            ..Root::new(0)
        },
        Root::new(1),
        Root::new(0),
    ];
    let mut search = table
        .prepare(
            &roots,
            Config {
                budget: 31,
                ..Default::default()
            },
        )
        .unwrap();
    let expected = search.run_columns().unwrap();
    let host = from_planes(&reference, &expected.improved, &expected.policy_value);
    let labels = direct.prepare_cuda_decisions(&inputs, &mut search).unwrap();
    assert_eq!(
        reference.update_prepared(&host).unwrap(),
        direct.update_prepared(&labels).unwrap()
    );
    assert_eq!(
        reference.model().export().unwrap(),
        direct.model().export().unwrap()
    );
}

#[test]
fn reject_incompatible_or_invalid_batches_before_any_learning() {
    let mut a = student(1);
    let before = a.model().export().unwrap();
    let pos = positions()[0];
    assert_eq!(a.prepare_cuda_positions(&[]).err(), Some(Error::EmptyBatch));
    for (bad, error) in [
        (
            Position {
                legal: &[2, 2],
                ..pos
            },
            Error::DuplicateSlot,
        ),
        (Position { legal: &[3], ..pos }, Error::ActionSlot),
        (
            Position {
                features: &[f32::NAN, 0.],
                ..pos
            },
            Error::Observation,
        ),
    ] {
        assert_eq!(a.prepare_cuda_positions(&[bad]).err(), Some(error));
    }
    let positions = a.prepare_cuda_positions(&[pos, pos]).unwrap();
    let batch = |q: &[f64]| {
        CudaRootBatch::from_scores(3, q, None, None, 0)
            .unwrap()
            .prepare(Rule::Argmax)
            .unwrap()
    };
    let good = batch(&[1., 0., 0., 1., 0., 4.]);
    let prepare = |d: &CudaDecisionBatch| a.prepare_cuda_decisions(&positions, d).err();
    assert_eq!(prepare(&batch(&[1., 0., 0.])), Some(Error::Dimensions));
    assert_eq!(
        prepare(&batch(&[0., 1., 0., 1., 0., 0.])),
        Some(Error::PolicyTarget)
    );
    assert_eq!(
        prepare(&batch(&[0., 0., 1., f64::from(f32::MAX) * 2., 0., 0.])),
        Some(Error::ValueTarget)
    );
    assert_eq!(
        student(2).prepare_cuda_decisions(&positions, &good).err(),
        Some(Error::Dimensions)
    );
    let retained = a.prepare_cuda_decisions(&positions, &good).unwrap();
    a.set_replicas(&[Device::cuda(0)]);
    assert_eq!(
        a.prepare_cuda_decisions(&positions, &good).err(),
        Some(Error::Dimensions)
    );
    assert_eq!(
        a.prepare_cuda_positions(&[pos, pos]).err(),
        Some(Error::Dimensions)
    );
    assert_eq!(a.update_prepared(&retained), Err(Error::Dimensions));
    assert_eq!(a.model().export().unwrap(), before);
    a.set_replicas(&[]);
    assert!(a.update_prepared(&retained).unwrap().is_finite());
}

#[cfg(feature = "cpu")]
#[test]
fn reject_a_cpu_student_before_opening_cuda() {
    let device = Device::flex();
    let network = Mlp::new(2, 8, 5, &device, 3).unwrap();
    let learner = PolicyValue::indexed(network, 2, &device, 0.01).unwrap();
    assert!(matches!(
        learner.prepare_cuda_positions(&positions()),
        Err(Error::Cuda(_))
    ));
}
