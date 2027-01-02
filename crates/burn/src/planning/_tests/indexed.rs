use super::*;
use crate::planning::{Position, Target};

#[test]
fn dense_targets_match_sparse_losses_weights_and_checkpoint() {
    let mut sparse = agent();
    let mut dense =
        PolicyValue::indexed(agent().model().clone(), 2, &default_device(), 0.05).unwrap();
    let first = row();
    let mut only = row();
    only.observation.actions = vec![1];
    only.info.policy = vec![(1, 1.0)];
    let x = Target {
        position: Position {
            features: &[1.0],
            legal: &[1, 2],
        },
        policy: &[0.0, 0.6, 0.4],
        value: &[0.0, 0.0],
    };
    let y = Target {
        position: Position {
            legal: &[1],
            ..x.position
        },
        policy: &[0.0, 1.0, 0.0],
        ..x
    };
    let before = dense.evaluator();
    let game = sparse.evaluator();
    for _ in 0..2 {
        let a = sparse.update(&[&first, &only]).unwrap();
        let b = Learner::update(&mut dense, &[&x, &y]).unwrap();
        assert!((a - b).abs() < 1e-6);
        assert_eq!(
            crate::_network::read(sparse.model().weights.val()).unwrap(),
            crate::_network::read(dense.model().weights.val()).unwrap()
        );
        dense.restore(&sparse.checkpoint().unwrap()).unwrap();
    }
    assert_eq!(before.predict_indexed(&[]).unwrap(), []);
    let estimates = before.predict_indexed(&[x.position, y.position]).unwrap();
    assert_eq!(estimates[0].value, [2.0, 0.0]);
    assert_eq!(estimates[1].policy, [0.0, 1.0, 0.0]);
    assert_eq!(estimates[0].policy[0], 0.0);
    // Compare the same matrix shape on both paths. CUDA may round the stored ln(3) in the matrix product before either softmax sees it.
    let expected = game.predict(&[&Turn::Decision, &Turn::Decision]).unwrap();
    let p = estimates[0].policy[2];
    assert!((p - f64::from(expected[0].priors[0])).abs() < 1e-7, "{p}");
    assert!((p - 0.75).abs() < 1e-4, "{p}");
    let changed = dense.evaluator().predict_indexed(&[x.position]).unwrap();
    assert!(changed[0].policy[1] > estimates[0].policy[1]);
}

#[test]
fn indexed_leaves_project_into_the_same_player_coordinates_as_games() {
    use arbolearn::rl::planning::{Leaf, LeafEvaluator, ScoreError};
    use arbolearn::utility::GeneralSum;
    let mut evaluator = PolicyValue::indexed(agent().model().clone(), 2, &default_device(), 0.05)
        .unwrap()
        .evaluator()
        .with_batch_size(3)
        .unwrap();
    let obs = Discrete::new([1f32], [2, 1]);
    let mut a = [0.; 2];
    let mut b = [0.; 2];
    let only = Discrete::new([2f32], [1]);
    let mut c = [0.];
    let mut zero: [Leaf<'_, _, _, ZeroSum>; 2] = [
        Leaf {
            observation: &obs,
            player: 1,
            priors: &mut a,
            value: None,
        },
        Leaf {
            observation: &only,
            player: 0,
            priors: &mut c,
            value: None,
        },
    ];
    evaluator.evaluate_leaves(&mut zero).unwrap();
    assert_eq!(zero[0].value, Some(ZeroSum(1.)));
    assert_eq!(zero[1].value, Some(ZeroSum(2.)));
    assert_eq!(c, [1.]);
    let game = agent().evaluator().predict(&[&Turn::Decision]).unwrap();
    for (&p, &q) in a.iter().zip(&game[0].priors) {
        assert!((p - f64::from(q)).abs() < 1e-5);
    }

    let mut general = [Leaf {
        observation: &obs,
        player: 1,
        priors: &mut b,
        value: None::<GeneralSum<2>>,
    }];
    evaluator.evaluate_leaves(&mut general).unwrap();
    assert_eq!(general[0].value, Some(GeneralSum([2., 0.])));
    assert_eq!(a, b);

    let mut mismatch = [Leaf {
        observation: &obs,
        player: 0,
        priors: &mut a,
        value: None::<f64>,
    }];
    assert_eq!(
        evaluator.evaluate_leaves(&mut mismatch),
        Err(ScoreError::Evaluation(Error::Output))
    );
}

#[test]
fn indexed_batched_prediction_can_initialize_a_live_search() {
    use arbolearn::model::Prediction;
    use arbolearn::rl::planning::{ActionValues, Model, ScoreUse, Scored};
    let network =
        PolicyValue::indexed(agent().model().clone(), 1, &default_device(), 0.05).unwrap();
    let mut model = Scored::new(
        ActionValues::new(|_: &[f32; 1], a: usize| a as f64),
        network.evaluator(),
        ScoreUse::Both,
    );
    let root = Discrete::new([1.], [2, 1]);
    let mut predictions = Vec::new();
    model.initial(&[&root], &mut predictions);
    assert!(
        matches!(&predictions[0],Prediction::Decision{actions,priors,..} if actions==&[2,1] && (priors[0]-0.75).abs()<1e-5)
    );
    let mut planner = Planner::new(model, 1);
    planner.spec.noise = arbolearn::search::Noise::Zero;
    let decision = planner.recurrent().act(&root, &mut Rng::new(11)).unwrap();
    assert_eq!(decision.action, 2);
}
