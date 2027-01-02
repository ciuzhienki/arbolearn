use arbolearn::{
    game::GeneralSum,
    model::{ModelSearch, Prediction, Transition},
    search::{Config, Noise, Spec, Statistics, Status},
};
type Value = GeneralSum<2>;
type State = Prediction<u8, u8, Value>;
fn menu(handle: u8, player: u8, value: Value, priors: Vec<f32>) -> State {
    State::Decision {
        handle,
        player,
        value,
        actions: (0..priors.len() as u8).collect(),
        priors,
    }
}
#[derive(Clone, Copy, Debug)]
enum Case {
    Parallel,
    Conflict,
}
impl Case {
    fn payoff(self, move_: u8, high: bool, unit: f64, shift: f64, swap: bool) -> Value {
        let a = match self {
            Case::Parallel => f64::from(move_),
            Case::Conflict => {
                if move_ == 1 {
                    0.75
                } else if high {
                    1.
                } else {
                    -1.
                }
            }
        };
        let b = if high { unit + shift } else { shift };
        GeneralSum(if swap { [b, a] } else { [a, b] })
    }
    fn optimal(self) -> u8 {
        u8::from(matches!(self, Case::Parallel))
    }
}
type ResultRow = (u8, u64, f64, Vec<(u8, u64, f64)>);
fn evaluate(
    case: Case,
    scale: f64,
    shift: f64,
    swap: bool,
    visits: u32,
    batch: u32,
    drawn: bool,
) -> ResultRow {
    let p = u8::from(swap);
    let v = |a, high| case.payoff(a, high, scale, shift, swap);
    let root = menu(0, p, v(case.optimal(), true), vec![3., 1.]);
    let mut tree = ModelSearch::new(&root, Config::default()).unwrap();
    let mut spec = Spec::halving(visits);
    if !drawn {
        spec.noise = Noise::Zero;
    }
    tree.begin(spec).unwrap();
    let mut requests = vec![];
    let mut count = 0;
    while !matches!(tree.step(batch, &mut requests).status, Status::Finished(_)) {
        for reply in requests.drain(..) {
            count += 1;
            let (h, a) = (reply.state.parent, reply.state.action);
            let child = match h {
                0 => menu(1 + a, 1 - p, v(a, true), vec![1., 1.]),
                1 | 2 => menu(3 + 2 * (h - 1) + a, p, v(h - 1, a == 1), vec![1.]),
                _ => Prediction::Terminal(v((h - 3) / 2, (h - 3) % 2 == 1)),
            };
            tree.resolve(
                reply.token,
                &Transition {
                    reward: GeneralSum([0., 0.]),
                    discount: 1.,
                    child,
                },
            )
            .unwrap();
        }
    }
    let out = tree.outcome();
    let q = out
        .root_node()
        .edges()
        .map(|e| (e.action, e.visits, e.value().unwrap().0[usize::from(p)]))
        .collect::<Vec<_>>();
    assert_eq!(q[0].1, q[1].1);
    let result = (
        out.played_action().unwrap(),
        count,
        out.standardized_scale(q[0].1),
        q,
    );
    for statistics in [Statistics::Keep, Statistics::Extend] {
        let mut resumed = Spec::halving(2 * visits);
        resumed.statistics = statistics;
        tree.begin(resumed).unwrap();
        assert_eq!(tree.outcome().standardized_scale(result.3[0].1), result.2);
    }
    if visits == 32 && matches!(case, Case::Parallel) && batch == 1 {
        tree.advance(0).unwrap();
        let squared = if cfg!(axis) {
            2. * scale * scale
        } else {
            1. + 2. * scale * scale
        };
        let expected = (12. / squared).sqrt();
        assert!((tree.outcome().standardized_scale(1) - expected).abs() < 1e-12);
    }
    let mut reset = Spec::halving(visits);
    reset.statistics = Statistics::Reset;
    tree.begin(reset).unwrap();
    assert_eq!(tree.outcome().standardized_scale(1), 1e8);
    result
}
fn main() {
    for b in [4, 32, 128] {
        for u in [1., 4., 32.] {
            let result = evaluate(Case::Parallel, u, 0., false, b, 1, false);
            assert_eq!(result, evaluate(Case::Parallel, u, 0., true, b, 1, false));
            assert_eq!(result, evaluate(Case::Parallel, u, -2., false, b, 1, false));
            let n = u64::from(b / 2);
            assert_eq!(result.3, vec![(0, n, 0.), (1, n, 1.)]);
            let energy = if cfg!(axis) { 1. } else { 1. + 2. * u * u };
            let observations = if b == 4 { 4. } else { 6. };
            let expected = (f64::from(b) * observations / energy).sqrt();
            assert!((result.2 - expected).abs() < 1e-12);
            assert_eq!(result.0, u8::from(expected > 3f64.ln()));
            if u != 4. {
                assert_eq!(
                    result.0,
                    evaluate(Case::Parallel, u, 0., false, b, 1, true).0
                );
            }
            println!("Axis={} Parallel visits={b} u={u} {result:?}", cfg!(axis));
        }
    }
    for case in [Case::Parallel, Case::Conflict] {
        let r = evaluate(case, 4., 0., false, 4, 1, false);
        assert_eq!(r.0, u8::from(cfg!(axis)));
        assert_eq!(r, evaluate(case, 4., 0., true, 4, 1, false));
        println!("Axis={} {case:?} visits=4 u=4 {r:?}", cfg!(axis));
        if cfg!(axis) {
            for swap in [false, true] {
                let run = |u| evaluate(case, u, 0., swap, 32, 4, false);
                assert_eq!(run(1.), run(32.));
            }
        }
    }
}
