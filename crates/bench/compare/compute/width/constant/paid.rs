// Append to the game adapter. The extra coordinate has no effect on the mover.
use arbolearn::{
    game::{GeneralSum, Utility},
    model::{ModelSearch, Prediction, Transition},
    search::Status,
};

fn paid<U: Utility>(
    seed: u64,
    actions: &mut Vec<u8>,
    utility: impl Fn(f64) -> U,
) -> (u64, u64, u64, u64, u64) {
    let root = Prediction::Decision {
        handle: (),
        player: 0,
        value: utility(0.),
        actions: (0..16_u8).collect(),
        priors: vec![1.; 16],
    };
    let mut tree = ModelSearch::new(
        &root,
        Config {
            seed,
            ..Config::default()
        },
    )
    .unwrap();
    tree.begin(Spec::halving(32)).unwrap();
    let mut requests = Vec::new();
    let mut rows = 0;
    loop {
        let report = tree.step(1, &mut requests);
        for r in requests.drain(..) {
            let index = (seed ^ u64::from(r.state.action)) & 15;
            let q = utility((index as f64 - 7.5) / 16.);
            let result = Transition {
                reward: q.scaled(0.5),
                discount: 0.5,
                child: Prediction::Terminal(q),
            };
            tree.resolve(r.token, &result).unwrap();
            rows += 1;
        }
        if matches!(report.status, Status::Finished(_)) {
            break;
        }
    }
    let out = tree.outcome();
    actions.push(out.played_action().unwrap());
    let value = out.value();
    let aux = if U::PLAYERS > 1 {
        value.of(1).to_bits()
    } else {
        0
    };
    (
        value.of(0).to_bits(),
        aux,
        rows,
        out.visits().1,
        out.node_count() as u64,
    )
}

pub fn collect(case: u32, seed: u64, actions: &mut Vec<u8>) -> (u64, u64, u64, u64, u64) {
    match case {
        0..=3 => run(case, seed, actions),
        4 => paid(seed, actions, |x| x),
        5 => paid(seed, actions, |x| GeneralSum([x, 0.3])),
        _ => unreachable!(),
    }
}
