//! Independent arithmetic and monotone-count checks for the private intervention.

use arbolearn::cuts::{Method, phases, select};

fn counts(k: u32, budget: u32, method: Method) -> Vec<u32> {
    select(method);
    let mut result = vec![0u32; k as usize];
    let mut last = 0;
    let mut width = k as usize;
    for (m, quota) in phases(k, budget) {
        assert!(m > 0 && m <= width && quota > last);
        result[..m].fill(quota);
        last = quota;
        width = m;
    }
    assert!(result.windows(2).all(|ab| ab[0] >= ab[1]));
    assert_eq!(result.iter().copied().sum::<u32>(), budget);
    result
}

#[test]
fn exact_examples() {
    assert_eq!(
        counts(16, 64, Method::Balanced),
        [19, 18, 6, 4, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]
    );
    assert_eq!(
        counts(12, 256, Method::Reciprocal),
        [51, 50, 32, 24, 19, 16, 14, 12, 11, 10, 9, 8]
    );
    assert_eq!(counts(7, 64, Method::Balanced), [22, 21, 8, 5, 3, 3, 2]);
    assert_eq!(counts(4, 64, Method::Reciprocal), [21, 20, 13, 10]);
    assert_eq!(
        counts(16, 64, Method::Halving),
        [15, 15, 7, 7, 3, 3, 3, 3, 1, 1, 1, 1, 1, 1, 1, 1]
    );
}

#[test]
fn all_widths_and_remainders() {
    for k in 1..=16 {
        for b in (k..=512).chain([u32::MAX - 1, u32::MAX]) {
            for method in [Method::Balanced, Method::Reciprocal] {
                let actual = counts(k, b, method);
                assert!(actual.last().is_some_and(|x| *x > 0));
                if k > 1 {
                    assert!(actual[0] - actual[1] <= 1);
                }
            }
        }
    }
}

#[derive(Clone, Debug)]
struct Menu(u8, bool);

impl arbolearn::game::Game for Menu {
    type Action = u8;
    type Utility = f64;

    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, actions: &mut Vec<u8>) {
        if !self.1 {
            actions.extend(0..self.0);
        }
    }
    fn play(&mut self, _: u8) {
        self.1 = true;
    }
    fn outcome(&self) -> Option<f64> {
        self.1.then_some(0.)
    }
}

#[test]
fn root_counts() {
    use arbolearn::{
        driver::{self, Uniform},
        search::{Config, Noise, Search, Spec},
    };

    for k in 2..=16_u8 {
        for b in [64, 256] {
            for (label, method) in [("W", Method::Balanced), ("M", Method::Reciprocal)] {
                let expected = counts(u32::from(k), b, method);
                let mut search = Search::new(Menu(k, false), Config::default());
                let mut spec = Spec::halving(b);
                spec.noise = Noise::Zero;
                search.begin(spec).unwrap();
                driver::single_until(&mut search, &mut Uniform, 1, |s| {
                    s.visits().1 >= u64::from(b)
                })
                .unwrap();
                let mut actual = search
                    .outcome()
                    .visit_counts()
                    .map(|(_, n, _)| u32::try_from(n).unwrap())
                    .collect::<Vec<_>>();
                actual.sort_unstable_by(|a, b| b.cmp(a));
                assert_eq!(actual, expected);
                println!("root {k} {b} {label} {actual:?}");
            }
        }
    }
}
