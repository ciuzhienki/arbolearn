//! Root action validation and exclusion lists with and without an order.

use crate::game::{Game, Step, ZeroSum};
use crate::search::{Config, Error, Evaluation, Noise, RootPolicy, Search, Spec};
use std::hint::black_box;
use std::time::Instant;

/// List the moves in descending order so that the engine and the evaluator can disagree about order.
#[derive(Clone)]
struct Wide(u32);

impl Game for Wide {
    type Action = u32;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u32>) {
        out.extend((0..self.0).rev());
    }
    fn check_play(&self, _: u32) -> Step<ZeroSum> {
        Step::Legal
    }
    fn play(&mut self, action: u32) {
        self.0 = action + 1;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

fn permuted(n: u32) -> Vec<u32> {
    (0..n).map(|i| i * 499 % n).collect()
}

fn spec(exclude: Vec<u32>) -> Spec<u32> {
    Spec {
        noise: Noise::Zero,
        root: RootPolicy::Interior,
        exclude,
        ..Spec::halving(0)
    }
}

fn evaluate(search: &mut Search<Wide>, actions: &[u32], priors: &[f32]) {
    let mut requests = Vec::new();
    search.step(1, &mut requests);
    let token = requests.pop().unwrap().token;
    fn reply<'a>(actions: &'a [u32], priors: &'a [f32]) -> Evaluation<'a, u32, ZeroSum> {
        Evaluation {
            actions,
            priors,
            value: ZeroSum(0.25),
        }
    }
    for invalid in [actions[1], u32::MAX] {
        let mut bad = actions.to_vec();
        bad[0] = invalid;
        assert_eq!(
            search.resolve(token, reply(&bad, priors)),
            Err(Error::InvalidActions)
        );
        assert_eq!(search.pending_requests(), 1);
        assert_eq!(search.outcome().evaluation(), None);
    }
    search.resolve(token, reply(actions, priors)).unwrap();
}

#[test]
fn arbitrary_input_order_survives_restriction_reuse_and_retry() {
    for n in [2, 17, 128, 129, 2048] {
        let mut ordered = Search::new_ordered(Wide(n), Config::default());
        let mut reference = Search::new(Wide(n), Config::default());
        let actions = permuted(n);
        let priors = vec![1.0; n as usize];
        for s in [&mut ordered, &mut reference] {
            s.begin(spec(vec![n + 1, 0, 0])).unwrap();
            evaluate(s, &actions, &priors);
            assert_eq!(s.outcome().played_action(), Some(actions[1]));
            assert_eq!(
                s.outcome()
                    .actions()
                    .iter()
                    .map(|r| r.action)
                    .collect::<Vec<_>>(),
                actions
            );
            s.begin(spec(vec![0, n + 1])).unwrap();
        }
        assert_eq!(ordered.outcome().actions(), reference.outcome().actions());
        for s in [&mut ordered, &mut reference] {
            s.begin(spec(vec![])).unwrap();
            s.advance(n - 1).unwrap();
            s.begin(spec((0..n).step_by(2).rev().collect())).unwrap();
            let sorted: Vec<_> = (0..n).collect();
            evaluate(s, &sorted, &priors);
            assert_eq!(s.outcome().played_action(), Some(1));
        }
        assert_eq!(ordered.outcome().actions(), reference.outcome().actions());
    }
}

#[test]
fn ordered_checks_match_equality_on_all_short_tails() {
    let ordered = Search::new_ordered(Wide(5), Config::default());
    let equality = Search::new(Wide(5), Config::default());
    for n in 0..=5 {
        let prefix = 6..138;
        let legal: Vec<_> = prefix.clone().rev().chain(0..n).collect();
        for mut code in 0..6_u32.pow(n) {
            let tail = (0..n).map(|_| {
                let a = code % 6;
                code /= 6;
                a
            });
            let supplied: Vec<_> = prefix.clone().chain(tail).collect();
            assert_eq!(
                ordered.same_actions(&legal, &supplied),
                equality.same_actions(&legal, &supplied)
            );
        }
    }
    assert!(!ordered.same_actions(&[1, 2], &[1, 2, 3]));
}

#[test]
#[ignore = "paired measurement of root setup with reordered evaluations"]
fn root_action_cost() {
    for (n, repeats) in [
        (16, 4096),
        (32, 2048),
        (64, 1024),
        (128, 512),
        (256, 256),
        (1024, 64),
        (8192, 2),
    ] {
        let priors = vec![1.0; n as usize];
        for (label, actions, exclude) in [
            ("same", (0..n).rev().collect::<Vec<_>>(), vec![]),
            ("shuffled", permuted(n), vec![]),
            ("masked", permuted(n), (0..n).step_by(2).rev().collect()),
        ] {
            let time = |ordered: bool| {
                let start = Instant::now();
                for _ in 0..repeats {
                    let make = if ordered {
                        Search::new_ordered
                    } else {
                        Search::new
                    };
                    let mut s = make(Wide(n), Config::default());
                    s.begin(spec(exclude.clone())).unwrap();
                    let mut requests = Vec::new();
                    s.step(1, &mut requests);
                    s.resolve(
                        requests[0].token,
                        Evaluation {
                            actions: &actions,
                            priors: &priors,
                            value: ZeroSum(0.0),
                        },
                    )
                    .unwrap();
                    black_box(s);
                }
                start.elapsed().as_nanos() / repeats
            };
            let mut samples = [Vec::new(), Vec::new()];
            for trial in 0..=8 {
                for which in [trial % 2, 1 - trial % 2] {
                    let elapsed = time(which == 1);
                    if trial > 0 {
                        samples[which].push(elapsed);
                    }
                }
            }
            for values in &mut samples {
                values.sort_unstable();
            }
            println!("{n} actions, {label}, ns/root: {samples:?}");
        }
    }
}
