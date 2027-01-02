//! Check all player coordinates before and after expanding imagined turns.

use super::*;
use arbolearn::rl::{ActionEvaluator, ActionQuery, latent::Turn};
use arbolearn::utility::{GeneralSum, Utility, ZeroSum};
use arbolearn_device::{TreePrecision, nn::LatentNetwork};

fn game(actor: usize, legal: [f32; 3]) -> Weights<ZeroSum> {
    let shape = Shape::gated(2, 16, 3)
        .unwrap()
        .with_utility::<ZeroSum>()
        .unwrap();
    let mut w = vec![0.; shape.parameters()];
    let h = shape.heads();
    let bias = &mut w[shape.parameters() - h.legal.end..];
    bias[h.actor.start + actor] = 1.;
    bias[h.value].copy_from_slice(&[3., -1.]);
    bias[h.reward].copy_from_slice(&[2., -2., 7., -7., -4., 2.]);
    bias[h.legal].copy_from_slice(&legal);
    Weights::new(shape, w).unwrap()
}

fn turn(player: u8) -> Turn<&'static [f32]> {
    Turn {
        player,
        features: &[0.25, -1.],
    }
}

#[test]
fn actor_and_support_change_backups_in_the_same_player_coordinates() {
    let mut q = Vec::new();
    for (actor, legal) in [(0, [0., -1., 0.]), (1, [0., -1., 0.]), (0, [-3., -1., -1.])] {
        let w = game(actor, legal);
        let obs = [0, 1].map(|p| Discrete::new(w.encode_turn(turn(p), None).unwrap(), [0, 2]));
        let net = LatentNetwork::new(&w, 1.).unwrap();
        let cfg = Config {
            budget: 48,
            max_depth: Some(2),
            ..Config::default()
        };
        let roots = [Root::new(0), Root::new(1)];
        let reference = net.prepare(&obs).unwrap().search(&roots, cfg).unwrap();
        q.push(reference[0].qvalues[0][0]);
        for (i, row) in reference.iter().enumerate() {
            assert_eq!(row.action, Some(i * 2));
            assert_eq!(row.visits[1], 0);
            assert_eq!(row.value[0], -row.value[1]);
            for v in &row.qvalues {
                assert_eq!(v[0], -v[1]);
            }
        }
        for precision in [
            TreePrecision::F64,
            TreePrecision::F32,
            TreePrecision::F32Compensated,
        ] {
            let mut live = net.planner(cfg).with_precision(precision);
            let choice = live.act(&obs[1], &mut Rng::new(45)).unwrap();
            assert_eq!(choice.action, 2);
            let queries = obs.each_ref().map(|o| ActionQuery {
                observation: o,
                action: Some(&0),
                seed: 13,
            });
            let values = live.evaluate_actions(&queries).unwrap();
            for (row, label) in reference.iter().zip(values) {
                assert!((label.value.0 - row.policy_value[0]).abs() < 1e-5);
            }
        }
        #[cfg(feature = "cuda")]
        {
            let gpu = net.into_cuda(0);
            let got = gpu.prepare(&obs).unwrap().search(&roots, cfg).unwrap();
            for (device, host) in got.iter().zip(&reference) {
                assert_eq!(device.action, host.action);
                assert_eq!(device.visits, host.visits);
                assert_eq!(device.qvalues.len(), host.qvalues.len());
                for (a, b) in device
                    .qvalues
                    .iter()
                    .flatten()
                    .zip(host.qvalues.iter().flatten())
                {
                    assert!((a - b).abs() < 1e-11);
                }
            }
            let mut policy = gpu.planner(cfg).with_precision(TreePrecision::F32);
            assert_eq!(policy.act(&obs[1], &mut Rng::new(45)).unwrap().action, 2);
        }
    }
    // The second player chooses the lower player-zero return.
    // With every logit negative the tied best support keeps slot 1.
    assert!(q[1] + 1. < q[0] && q[0] + 1. < q[2], "{q:?}");
}

#[test]
fn general_sum_matches_one_step_and_rejects_other_snapshots() {
    let s = Shape::gated(2, 19, 5)
        .unwrap()
        .with_utility::<GeneralSum<3>>()
        .unwrap();
    let w = Weights::new(
        s,
        (0..s.parameters())
            .map(|i| (i % 31) as f32 * 0.021 - 0.27)
            .collect(),
    )
    .unwrap();
    let obs = [0, 1, 2].map(|p| Discrete::new(w.encode_turn(turn(p), None).unwrap(), [1, 2, 4]));
    let other = Weights::from_slice(s, w.parameters()).unwrap();
    assert!(matches!(
        Recurrent::from_latent(&other, &obs, 1.),
        Err(Error::Model { state: 0 })
    ));
    let cfg = Config {
        budget: 32,
        max_depth: Some(1),
        ..Config::default()
    };
    let roots = [Root::new(0), Root::new(1), Root::new(2)];
    for gamma in [0., 0.9] {
        let mut dynamics = w.model(gamma).unwrap();
        let expected = OneStep::new(&mut dynamics).values(&obs.each_ref()).unwrap();
        let model = Recurrent::from_latent(&w, &obs, gamma).unwrap();
        let batch = model.search_parallel(&roots, cfg, 2).unwrap();
        for (row, target) in batch.iter().zip(&expected) {
            for &(a, q) in &target.values {
                assert_eq!(row.qvalues[a].len(), 3);
                for (p, &v) in row.qvalues[a].iter().enumerate() {
                    assert!((q.of(p as u8) - v).abs() < 1e-6);
                }
            }
        }
        #[cfg(feature = "cuda")]
        for (actual, row) in model
            .cuda(0)
            .search(&roots, cfg)
            .unwrap()
            .iter()
            .zip(&batch)
        {
            assert_eq!(actual.visits, row.visits);
            let gap = actual
                .qvalues
                .iter()
                .flatten()
                .zip(row.qvalues.iter().flatten())
                .map(|(x, y)| (x - y).abs())
                .fold(0., f64::max);
            assert!(
                gap < 1e-10,
                "gamma {gamma}, largest CPU to GPU Q difference {gap:e}, CPU {:?}, GPU {:?}",
                row.qvalues,
                actual.qvalues
            );
        }
    }
}

#[test]
fn cancelling_logits_keep_the_same_legal_action_and_actor_as_the_snapshot() {
    let shape = Shape::new(2, 2, 2)
        .unwrap()
        .with_utility::<ZeroSum>()
        .unwrap();
    let heads = shape.heads();
    let width = heads.legal.end;
    for slot in [heads.legal.start, heads.actor.start + 1] {
        let mut data = vec![0.; shape.parameters()];
        let head = data.len() - 3 * width;
        data[head - 2..head].fill(1.);
        let bias = &mut data[head + 2 * width..];
        bias[heads.reward.clone()].copy_from_slice(&[2., -2., -2., 2.]);
        // At f32 precision the first addition rounds away the bias,
        // leaving an exact tie after the second addition. A widened
        // accumulator would remove slot 0 or hand the turn to player 1.
        let eps = 2_f32.powi(-30);
        bias[slot] = if slot == heads.legal.start { -eps } else { eps };
        data[head + slot] = -1.;
        data[head + width + slot] = 1.;
        let w = Weights::new(shape, data).unwrap();
        let start = w.encode_turn(turn(0), None).unwrap();
        let imagined = w.imagine(&start, 0).unwrap();
        assert_eq!(imagined.player(), 0);
        assert_eq!(imagined.predicted_actions(), [0, 1]);
        let obs = [Discrete::new(start, [0, 1])];
        let model = Recurrent::from_latent(&w, &obs, 1.).unwrap();
        let cfg = Config {
            budget: 48,
            max_depth: Some(2),
            ..Default::default()
        };
        let roots = [Root::new(0)];
        let host = model.search(&roots, cfg).unwrap();
        let q = host[0].qvalues[0][0];
        assert!(q > 2.5, "head {slot} returned {q}");
        #[cfg(feature = "cuda")]
        {
            let gpu = model.cuda(0).search(&roots, cfg).unwrap();
            assert_eq!(gpu[0].visits, host[0].visits);
            assert!((gpu[0].qvalues[0][0] - q).abs() < 1e-10);
        }
    }
}
