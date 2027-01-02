//! Initial ties, a returned visit and a new search with old values.
#![cfg(feature = "search")]

use arbolearn::{
    game::Game,
    search::{Config, Evaluation, Noise, Search, Spec, Statistics, Transform},
};

#[derive(Clone, Debug)]
struct Choice(Option<u8>);

impl Game for Choice {
    type Action = u8;
    type Utility = f64;

    fn to_move(&self) -> u8 {
        0
    }

    fn legal_actions(&self, out: &mut Vec<u8>) {
        out.extend(0..if self.0.is_none() { 8 } else { 1 });
    }

    fn play(&mut self, action: u8) {
        self.0.get_or_insert(action);
    }

    fn outcome(&self) -> Option<f64> {
        None
    }
}

fn opening(transform: Transform, magnitude: f64) {
    let mut search = Search::new(
        Choice(None),
        Config {
            transform,
            ..Config::default()
        },
    );
    let spec = Spec {
        noise: Noise::Zero,
        exclude: vec![4],
        ..Spec::halving(32)
    };
    search.begin(spec.clone()).unwrap();
    let mut requests = vec![];
    search.step(1, &mut requests);
    let root = requests.pop().unwrap();
    search
        .resolve(
            root.token,
            Evaluation {
                actions: &[0, 1, 2, 3, 4, 5, 6, 7],
                priors: &[1., 2., 1., 3., 5., 0., 3., 2.],
                value: magnitude,
            },
        )
        .unwrap();
    // The best prior is masked. Break exact ties by edge, even as the shared estimate for the remaining actions changes.
    for (i, expected) in [3, 6, 1, 7, 0, 2].into_iter().enumerate() {
        if i == 3 {
            search.step(1, &mut requests);
            let retry = requests.pop().unwrap();
            assert_eq!(retry.state.0, Some(expected));
            search.cancel_request(retry.token).unwrap();
        }
        search.step(1, &mut requests);
        let request = requests.pop().unwrap();
        assert_eq!(request.state.0, Some(expected));
        search
            .resolve(
                request.token,
                Evaluation {
                    actions: &[0],
                    priors: &[1.],
                    value: if expected == 2 { magnitude } else { -magnitude },
                },
            )
            .unwrap();
    }
    // Every new count is zero, yet the old values distinguish the edges.
    search
        .begin(Spec {
            statistics: Statistics::Keep,
            ..spec
        })
        .unwrap();
    search.step(1, &mut requests);
    let first = requests.pop().unwrap();
    assert_eq!(first.state.0, Some(2));
    search.cancel_request(first.token).unwrap();
}

#[test]
fn missing_values_tie_until_statistics_distinguish_them() {
    opening(Transform::Standardized, 1.);
    opening(Transform::Standardized, f64::MAX);
    opening(Transform::Gumbel, 1.);
}
