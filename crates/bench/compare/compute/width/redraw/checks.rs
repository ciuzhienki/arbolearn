use arbolearn::{
    driver::{self, Uniform},
    game::{Game, GeneralSum},
    redraw::{Method, adjust, select},
    search::{Config, Noise, Search, Spec},
};

#[test]
fn enumerate_all_pairs_of_offers() {
    for i in 1..=7_u64 {
        for j in 1..=7_u64 {
            for k in 1..=7_u64 {
                let n = i + j + k;
                let rows = [(i, -2.), (j, 1.), (k, 4.)];
                let prediction = 3.;
                let sum = (k * 4 + j) as f64 - 2. * i as f64;
                let mut brute = 0.;
                for (na, a) in rows {
                    for (nb, b) in rows {
                        let accepted = if a * n as f64 >= sum { a } else { b };
                        brute += (na * nb) as f64 * accepted;
                    }
                }
                let actual = adjust(
                    Method::Redraw,
                    0,
                    prediction,
                    n,
                    prediction + sum,
                    rows.into_iter(),
                );
                assert!((actual - prediction - brute / n as f64).abs() < 1e-12);
                assert!(
                    actual >= prediction + sum - 1e-12
                        && actual <= prediction + 4. * n as f64 + 1e-12
                );
            }
        }
    }
}

#[test]
fn tie_uses_the_whole_vector_and_greedy_keeps_relative_counts() {
    let v = GeneralSum([1., 0.]);
    let rows = [
        (1, GeneralSum([2., 0.])),
        (2, GeneralSum([4., 1.])),
        (3, GeneralSum([6., 2.])),
        (1, GeneralSum([10., 2.])),
    ];
    let sum = GeneralSum([39., 10.]);
    let greedy = adjust(Method::Greedy, 1, v, 7, sum, rows.into_iter());
    assert_eq!(greedy, GeneralSum([50., 14.]));
    let a = [
        (1, GeneralSum([1., 0.])),
        (2, GeneralSum([7., 1.])),
        (1, GeneralSum([5., 2.])),
    ];
    let x = adjust(
        Method::Redraw,
        1,
        v,
        4,
        GeneralSum([21., 4.]),
        a.into_iter(),
    );
    assert_eq!(x, GeneralSum([25., 5.]));
}

#[derive(Clone, Debug)]
struct Tree(u8, u8);

impl Game for Tree {
    type Action = u8;
    type Utility = f64;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, actions: &mut Vec<u8>) {
        if self.0 < 2 {
            actions.extend([0, 1]);
        }
    }
    fn play(&mut self, action: u8) {
        self.0 += 1;
        self.1 = action;
    }
    fn outcome(&self) -> Option<f64> {
        (self.0 == 2).then_some(f64::from(self.1))
    }
}

#[test]
fn only_internal_decisions_change() {
    for (rule, expected) in [
        (Method::Mean, 1. / 3.),
        (Method::Redraw, 0.5),
        (Method::Greedy, 2. / 3.),
    ] {
        select(rule);
        let mut search = Search::new(Tree(0, 0), Config::default());
        let mut spec = Spec::halving(6);
        spec.noise = Noise::Zero;
        search.begin(spec).unwrap();
        select(Method::Mean);
        driver::single_until(&mut search, &mut Uniform, 1, |s| s.visits().1 >= 6).unwrap();
        let out = search.outcome();
        for a in out.actions() {
            assert_eq!(a.visits, 3);
            assert!((a.value.unwrap() - expected).abs() < 1e-14);
        }
        assert!((out.value() - expected * 6. / 7.).abs() < 1e-14);
    }
}
