#[path = "../redraw/checks.rs"]
mod original;

use crate::{Unit, monitor};
use arbolearn::{
    driver::{self, Uniform},
    game::{Game, GeneralSum},
    redraw::{Method, adjust, select},
    search::{Config, Noise, Search, Spec},
};

#[derive(Clone)]
struct Choice(Option<u8>);

impl Game for Choice {
    type Action = u8;
    type Utility = f64;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, actions: &mut Vec<u8>) {
        if self.0.is_none() {
            actions.extend([0, 1]);
        }
    }
    fn play(&mut self, action: u8) {
        self.0 = Some(action);
    }
    fn outcome(&self) -> Option<f64> {
        self.0.map(f64::from)
    }
}

#[test]
fn root_keeps_its_mean_even_across_unequal_returns() {
    for method in [Method::Mean, Method::Greedy, Method::Redraw] {
        select(method);
        let mut tree = Search::new(Choice(None), Config::default());
        let mut spec = Spec::halving(2);
        spec.noise = Noise::Zero;
        tree.begin(spec).unwrap();
        driver::single(&mut tree, &mut Uniform, 1, || false).unwrap();
        assert_eq!(tree.outcome().value(), 1. / 3.);
    }
}

#[test]
fn compare_greedy_to_the_expanded_visit_list() {
    for mask in 0..64 {
        let mut rows = Vec::new();
        for i in 0..3 {
            let q = f64::from((mask >> (2 * i)) & 3);
            let copies = i + 1;
            rows.push((copies, GeneralSum([f64::from(i as u32), q])));
        }
        let values = rows
            .iter()
            .flat_map(|&(n, v)| std::iter::repeat_n(v.0, n as usize))
            .collect::<Vec<_>>();
        let best = values.iter().map(|v| v[1]).reduce(f64::max).unwrap();
        let top = values.iter().filter(|v| v[1] == best).collect::<Vec<_>>();
        let sum = GeneralSum([
            1. + values.iter().map(|v| v[0]).sum::<f64>(),
            values.iter().map(|v| v[1]).sum(),
        ]);
        let x = adjust(
            Method::Greedy,
            1,
            GeneralSum([1., 0.]),
            6,
            sum,
            rows.into_iter(),
        );
        assert!(
            (x.0[0] - 1. - 6. * top.iter().map(|v| v[0]).sum::<f64>() / top.len() as f64).abs()
                < 1e-12
        );
        assert_eq!(x.0[1], 6. * best);
    }
}

#[test]
fn every_adapter_charges_the_initial_row_and_freezes_the_search() {
    for task in ["G", "D", "J", "R"] {
        let u = Unit::new(task, 77);
        let play = |m| u.decide(12, true, true, 128, m).0;
        let reference = play("T16");
        assert_eq!(monitor::reason(reference), "budget");
        for m in ["MC", "TC"] {
            let limited = play(m);
            if task == "J" && m == "TC" {
                // The shared job graph exhausted its visits before row 64.
                assert_eq!(monitor::reason(limited), "budget");
                assert_eq!(limited, reference);
                assert!(limited.rows < 64);
            } else {
                assert_eq!(limited.rows, if task == "R" { 32 } else { 64 });
                assert_eq!(monitor::reason(limited), "rows");
                assert!(limited.visits < reference.visits);
            }
            assert_eq!(limited.admitted, reference.admitted);
        }
        for m in ["M16", "W16", "R16", "U16", "V16", "Q16", "P16", "G16"] {
            assert_eq!(play(m).admitted, reference.admitted);
        }
        assert_eq!(play("A16"), reference);
        assert_eq!(monitor::reason(play("Z")), "direct");
    }
    monitor::setting("T16", false);
}
