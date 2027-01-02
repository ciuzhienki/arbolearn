//! Small, deterministic trees with exact replies. These never generate study cases.
use arbolearn::{
    model::{ModelSearch, Prediction, Transition},
    redraw::{self, Method},
    search::{Config, Noise, Spec, Status, cut},
    utility::ZeroSum,
};

fn tree<const N: usize>(
    improve: bool,
    next_player: u8,
    replies: [[f64; 2]; N],
    budget: u32,
) -> ModelSearch<u8, u8, ZeroSum> {
    generated(improve, Some(next_player), replies, budget, 0.)
}

fn generated<const N: usize>(
    improve: bool,
    next_player: Option<u8>,
    replies: [[f64; 2]; N],
    budget: u32,
    reward: f64,
) -> ModelSearch<u8, u8, ZeroSum> {
    cut::begin(improve);
    redraw::select(Method::Mean);
    let root = Prediction::Decision {
        handle: u8::MAX,
        player: 0,
        value: ZeroSum(0.),
        actions: (0..N as u8).collect(),
        priors: vec![1.; N],
    };
    let mut tree = ModelSearch::new(&root, Config::default()).unwrap();
    tree.begin(Spec {
        noise: Noise::Zero,
        ..Spec::halving(budget)
    })
    .unwrap();
    let mut requests = Vec::new();
    for _ in 0..1000 {
        let report = tree.step(1, &mut requests);
        if matches!(report.status, Status::Finished(_)) {
            assert_eq!(
                tree.outcome().visits(),
                (u64::from(budget), u64::from(budget))
            );
            return tree;
        }
        for request in requests.drain(..) {
            let input = request.state;
            let child = if input.parent == u8::MAX {
                let [x, y] = replies[input.action as usize];
                let handle = input.action;
                let value = ZeroSum((x + y) * 0.5);
                if let Some(player) = next_player {
                    Prediction::Decision {
                        handle,
                        player,
                        value,
                        actions: vec![0, 1],
                        priors: vec![1., 1.],
                    }
                } else {
                    Prediction::Chance {
                        handle,
                        value,
                        outcomes: vec![(0, 0.5), (1, 0.5)],
                    }
                }
            } else {
                Prediction::Terminal(ZeroSum(
                    replies[input.parent as usize][input.action as usize],
                ))
            };
            tree.resolve(
                request.token,
                &Transition {
                    reward: ZeroSum(if input.parent == u8::MAX { reward } else { 0. }),
                    discount: 1.,
                    child,
                },
            )
            .unwrap();
        }
    }
    panic!("unfinished tree")
}

#[test]
fn no_difference_before_alternative_offers() {
    let replies = [[0., 0.]; 16];
    for enabled in [false, true] {
        let model = tree(enabled, 0, replies, 32);
        cut::read(enabled);
        assert_eq!(model.outcome().played_action(), Some(0));
        cut::inspect(|log| {
            assert_eq!(log.phases.len(), 2);
            assert_eq!(log.phases[0].after, 0xff);
            assert_eq!(log.phases[1].after, 0x0f);
            assert!(log.rows.iter().all(|q| q.price == q.raw));
            for (i, stage) in log.phases.iter().enumerate() {
                for q in &log.rows[stage.start..stage.end] {
                    assert_eq!(q.visits, (i + 1) as u64);
                    assert_eq!(q.from, q.to);
                }
            }
        });
    }
}

#[test]
fn recommendation_does_not_mutate_the_tree() {
    for (player, sign) in [(0, 1.), (1, -1.)] {
        // With three visits per action, the two replies follow one model prediction.
        let model = tree(false, player, [[-sign, sign], [sign * 0.1; 2]], 6);
        let out = model.outcome();
        let counts = out.visit_counts().collect::<Vec<_>>();
        assert_eq!(counts, [(0, 3, 3), (1, 3, 3)]);
        cut::read(false);
        let native = out.played_action();
        cut::read(true);
        let alternative = out.played_action();
        assert_eq!(native, Some(u8::from(player == 0)));
        assert_eq!(alternative, Some(player));
        cut::inspect(|log| {
            let q = log
                .rows
                .iter()
                .find(|q| q.sign != 0 && q.slot == 0)
                .unwrap();
            assert_eq!(q.price - q.raw, sign / 3.);
        });
        cut::read(false);
        assert_eq!(out.visit_counts().collect::<Vec<_>>(), counts);
        assert_eq!(out.played_action(), native);
    }
}

#[test]
fn a_change_at_the_first_cut_can_change_the_visited_set() {
    let replies = [[-1., 1.], [0.05; 2], [0.15; 2], [-0.25; 2]];
    for (enabled, expected) in [(false, 0b0110), (true, 0b0101)] {
        let model = tree(enabled, 0, replies, 24);
        cut::inspect(|log| {
            let phase = &log.phases[0];
            assert_eq!(phase.after, expected);
            for row in &log.rows[phase.start..phase.end] {
                assert_eq!(row.visits, 3);
            }
        });
        let leaders = model
            .outcome()
            .visit_counts()
            .filter(|x| x.1 > 3)
            .fold(0, |m, (a, _, _)| m | 1 << a);
        assert_eq!(leaders, expected);
    }
}

#[test]
fn keep_payments_and_ignore_chance() {
    for mover in [None, Some(0)] {
        let model = generated(true, mover, [[-1., 1.], [0.1; 2]], 6, 0.25);
        cut::read(true);
        model.outcome().played_action().unwrap();
        cut::inspect(|s| {
            let q = s.rows.iter().find(|r| r.slot == 0).unwrap();
            if mover.is_some() {
                assert_eq!(q.raw, 0.25);
                assert_eq!(q.price, 0.25 + 1. / 3.);
            } else {
                assert_eq!(q.raw, q.price);
                assert_eq!(q.sign, 0);
            }
            let steady = s.rows.iter().find(|r| r.slot == 1).unwrap();
            assert_eq!(steady.price, steady.raw);
        });
    }
}

#[test]
fn rounded_scores_still_rank_distinct_offers() {
    let tiny = 2f64.powi(-90);
    let model = tree(true, 0, [[0.; 2], [tiny; 2]], 6);
    cut::read(true);
    assert_eq!(model.outcome().played_action(), Some(1));
    cut::inspect(|log| {
        let [x, y] = &log.rows[..] else {
            panic!("two offers")
        };
        assert_ne!(x.price, y.price);
        assert_eq!(
            x.scale.mul_add(x.price, x.base),
            y.scale.mul_add(y.price, y.base)
        );
    });
}
