//! A forced tail exposes the exact vote at every depth.
use arbolearn::{
    driver::{self, Evaluated, Evaluator, Uniform},
    game::{Game, ZeroSum},
    search::{Config, Noise, Search, Spec},
    vote::{Method, select},
};

#[derive(Clone, Copy, Debug)]
struct Line(u8);

impl Game for Line {
    type Action = u8;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, actions: &mut Vec<u8>) {
        actions.push(0);
        if self.0 == 0 {
            actions.push(1);
        }
    }
    fn play(&mut self, _: u8) {
        self.0 += 1;
    }
    fn outcome(&self) -> Option<ZeroSum> {
        (self.0 == 12).then_some(ZeroSum(0.))
    }
}

struct Depth(f64);

impl Evaluator<Line> for Depth {
    fn evaluate(&mut self, batch: &[&Line], out: &mut Vec<Evaluated<u8, ZeroSum>>) {
        for &state in batch {
            let mut row = Uniform::predict(state);
            row.value = ZeroSum(f64::from(state.0) * self.0);
            out.push(row);
        }
    }
}

#[test]
fn exact_chain_including_the_root_vote() {
    for (rule, a) in [
        (Method::One, 1.),
        (Method::Withdraw, 0.),
        (Method::Multiple, 4.),
    ] {
        for k in 1..=5_u32 {
            select(rule);
            let mut search = Search::new(Line(0), Config::default());
            let mut spec = Spec::halving(2 * k);
            spec.noise = Noise::Zero;
            search.begin(spec).unwrap();
            // Existing searches must keep their own weight.
            select(Method::One);
            driver::single_until(&mut search, &mut Depth(1. / 16.), 1, |s| {
                s.visits().1 >= u64::from(2 * k)
            })
            .unwrap();
            let n = f64::from(k);
            let mut v = n / 16.;
            for i in (1..k).rev() {
                let d = f64::from(i);
                v = (a * d / 16. + (n - d) * v) / (a + n - d);
            }
            let out = search.outcome();
            assert_eq!(out.actions().len(), 2);
            for arm in out.actions() {
                assert_eq!(arm.visits, k);
                assert!((arm.value.unwrap().0 - v).abs() < 1e-14);
            }
            assert!((out.value().0 - (2. * n * v) / (2. * n + 1.)).abs() < 1e-14);
        }
    }
}

#[test]
fn an_overflow_in_the_initial_weight_keeps_four_votes() {
    select(Method::Multiple);
    let mut search = Search::new(Line(0), Config::default());
    let mut spec = Spec::halving(4);
    spec.noise = Noise::Zero;
    search.begin(spec).unwrap();
    let unit = f64::MAX / 3.;
    driver::single_until(&mut search, &mut Depth(unit), 1, |s| s.visits().1 >= 4).unwrap();
    let rows = search.outcome().actions();
    assert_eq!(rows.len(), 2);
    for arm in rows {
        assert_eq!(arm.visits, 2);
        assert!((arm.value.unwrap().0 / unit - 1.2).abs() < 1e-14);
    }
}
