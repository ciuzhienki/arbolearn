//! An independently fixed horizon must reproduce every subsequent
//! request, residual-dependent choice and training target of the pilot.
use super::*;

type Handle = (u32, u64);
type Session = ModelSearch<Handle, u8, Score>;

fn node(handle: Handle) -> Prediction<Handle, u8, Score> {
    let (level, path) = handle;
    let value = score((path % 13) as f64 / 4. - 1.);
    if level % 3 == 1 {
        Prediction::Chance {
            handle,
            value,
            outcomes: vec![(0, 1.), (1, 3.)],
        }
    } else {
        Prediction::Decision {
            handle,
            value,
            player: 0,
            actions: vec![0, 1, 2, 3],
            priors: vec![2., 4., 3., 1.],
        }
    }
}

fn visit(tree: &mut Session) -> Option<Input<Handle, u8>> {
    let mut requests = Vec::new();
    assert_eq!(tree.step(1, &mut requests).placed, 1);
    let r = requests.pop()?;
    let (depth, path) = r.state.parent;
    let a = r.state.action;
    let child = if a == 3 {
        Prediction::Terminal(score(0.5))
    } else {
        node((
            depth + 1,
            path.wrapping_mul(5).wrapping_add(1 + u64::from(a)),
        ))
    };
    tree.resolve(
        r.token,
        &Transition {
            reward: score((f64::from(a) - 1.5) / 8.),
            discount: 0.875,
            child,
        },
    )
    .unwrap();
    Some(r.state)
}

fn compare(spec: Spec<u8>, config: Config, pilot: usize) {
    let root = node((0, 0));
    let mut tree = Session::new(&root, config).unwrap();
    let total = spec.budget.unwrap() as usize;
    tree.begin_with_checkpoints(spec.clone(), NonZeroU32::MIN)
        .unwrap();
    let known: Vec<_> = (0..pilot).map(|_| visit(&mut tree)).collect();
    let depth = known
        .iter()
        .flatten()
        .map(|x| x.parent.0 + 1)
        .max()
        .unwrap();
    let horizon = NonZeroU32::new(depth).unwrap();
    let before = tree.outcome().training_targets();
    assert_eq!(tree.freeze_horizon().unwrap(), Some(horizon));
    assert_eq!(tree.outcome().training_targets(), before);

    let mut fixed = Session::new_with_horizon(&root, config, horizon).unwrap();
    fixed.begin_with_checkpoints(spec, NonZeroU32::MIN).unwrap();
    for request in known {
        assert_eq!(visit(&mut fixed), request);
    }
    for done in pilot..=total {
        let a = tree.outcome();
        let b = fixed.outcome();
        assert_eq!(a.visits(), b.visits());
        assert_eq!(a.visits().1, done as u64);
        assert_eq!(a.value(), b.value());
        assert_eq!(a.training_targets(), b.training_targets());
        assert_eq!(a.actions(), b.actions());
        assert_eq!(a.played_action(), b.played_action());
        assert_eq!(
            a.checkpoints().unwrap().observations(),
            b.checkpoints().unwrap().observations()
        );
        if done != total {
            assert_eq!(visit(&mut tree), visit(&mut fixed));
        }
    }
    for search in [&mut tree, &mut fixed] {
        assert_eq!(
            search.step(1, &mut Vec::new()).status,
            Status::Finished(StopReason::Budget)
        );
    }
    // Retirement times may differ. Every prediction is owned once.
    let mut left = tree.into_handles();
    let mut right = fixed.into_handles();
    left.sort_unstable();
    right.sort_unstable();
    assert_eq!(left, right);
}

#[test]
fn fixing_the_frontier_keeps_the_live_schedule_and_every_checkpoint() {
    for interior in [
        Interior::Tracking,
        Interior::Regularized,
        Interior::Uct { c: 1.5 },
        Interior::Puct {
            c: 1.25,
            fpu: 0.2,
            loss: None,
        },
    ] {
        for root in [RootPolicy::Interior, RootPolicy::HALVING] {
            for pilot in [1, 4, 9, 23, 71] {
                let config = Config {
                    interior,
                    seed: 967,
                    variance: true,
                    reconsider: true,
                    ..Config::default()
                };
                let spec = Spec {
                    root,
                    exclude: vec![2],
                    ..Spec::halving(71)
                };
                compare(spec, config, pilot);
            }
        }
    }
}
