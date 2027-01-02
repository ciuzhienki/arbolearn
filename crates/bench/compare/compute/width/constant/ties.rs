//! Two constructed decisions under a common shift of every payoff and prediction.

use arbolearn::{
    game::{Game, GeneralSum, Step},
    model::{ModelSearch, Prediction, Transition},
    search::{Config, Evaluation, Noise, Search, Spec, Status},
};

const BASES: [f64; 2] = [0.25, 0.30];

fn draw(c: f64, seed: u64) -> (u8, u64) {
    let decision = |handle, value, width: u8| Prediction::Decision {
        handle,
        player: 0,
        value,
        actions: (0..width).collect(),
        priors: vec![1.; usize::from(width)],
    };
    let config = Config {
        seed,
        ..Config::default()
    };
    let mut tree = ModelSearch::new(&decision(0_u8, c + 0.125, 2), config).unwrap();
    tree.begin(Spec::halving(16)).unwrap();
    let mut pending = Vec::new();
    while !matches!(tree.step(1, &mut pending).status, Status::Finished(_)) {
        for r in pending.drain(..) {
            let child = match (r.state.parent, r.state.action) {
                (0, 0) => decision(1, c, 2),
                (0, 1) => Prediction::Terminal(c + 1. / 128.),
                (1, 0) => decision(2, c, 3),
                (2, 2) => Prediction::Terminal(c + 0.125),
                _ => Prediction::Terminal(c),
            };
            tree.resolve(
                r.token,
                &Transition {
                    reward: 0.,
                    discount: 1.,
                    child,
                },
            )
            .unwrap();
        }
    }
    let out = tree.outcome();
    assert_eq!(out.visits(), (16, 16));
    assert!(out.root_node().edges().all(|e| e.visits == 8));
    let child = out.root_node().edges().next().unwrap().child.unwrap();
    assert_eq!(child.visits(), 7);
    (
        out.played_action().unwrap(),
        child.edges().next().unwrap().visits,
    )
}

#[derive(Clone)]
struct Fork {
    at: u8,
    first: u8,
    mixed: bool,
    c: f64,
}

impl Game for Fork {
    type Action = u8;
    type Utility = GeneralSum<2>;
    const ACYCLIC_KEYS: bool = true;

    fn legal_actions(&self, out: &mut Vec<u8>) {
        match self.at {
            0 => out.extend(0..4),
            1 => out.extend(0..2),
            _ => {}
        }
    }

    fn to_move(&self) -> u8 {
        0
    }

    fn play(&mut self, a: u8) {
        if self.at == 0 {
            self.first = a;
            self.at = if a < 2 { 1 } else { 2 };
        } else {
            self.at = 3 + a;
        }
    }

    fn try_play(&mut self, a: u8) -> Step<Self::Utility> {
        if self.at == 1 && a == 0 && !(self.mixed && self.first == 0) {
            let side = if self.first == 0 { 1. } else { -1. };
            return Step::Terminal(GeneralSum([self.c, side]));
        }
        self.play(a);
        Step::Legal
    }

    fn key(&self) -> Option<u128> {
        (self.at == 1).then_some(1)
    }

    fn outcome(&self) -> Option<Self::Utility> {
        Some(GeneralSum(match self.at {
            2 => [self.c, 0.],
            3 => [self.c, 1.],
            4 => [self.c + 0.125, 0.],
            _ => return None,
        }))
    }
}

fn shared(c: f64, mixed: bool, packet: u32) -> (u8, f64, u64) {
    let mut tree = Search::new(
        Fork {
            at: 0,
            first: 0,
            mixed,
            c,
        },
        Config::default(),
    );
    tree.begin(Spec {
        noise: Noise::Zero,
        ..Spec::halving(32)
    })
    .unwrap();
    let mut cut = None;
    let mut pending = Vec::new();
    while !matches!(tree.step(packet, &mut pending).status, Status::Finished(_)) {
        for r in pending.drain(..) {
            let mut actions = Vec::new();
            r.state.legal_actions(&mut actions);
            let root = r.state.at == 0;
            tree.resolve(
                r.token,
                Evaluation {
                    value: GeneralSum([if root { c + 0.125 } else { c }, 0.]),
                    actions: &actions,
                    priors: if root { &[1.; 4] } else { &[6., 1.] },
                },
            )
            .unwrap();
        }
        let out = tree.outcome();
        if out.visits().0 == 16 {
            assert!(out.root_node().edges().all(|e| e.visits == 4));
            let mut root = out.root_node().edges();
            let child = root.next().unwrap().child.unwrap();
            assert_eq!(child.id(), root.next().unwrap().child.unwrap().id());
            let mut edges = child.edges();
            let tied = edges.next().unwrap();
            assert_eq!(tied.visits, 3);
            assert_eq!(tied.child.is_some(), mixed);
            let GeneralSum([q, other]) = tied.value().unwrap();
            assert_eq!(other.abs(), 1. / 3.);
            cut = Some((q, edges.next().unwrap().visits));
        }
    }
    let out = tree.outcome();
    assert_eq!(out.visits(), (32, 32));
    let (q, bonus) = cut.unwrap();
    (out.played_action().unwrap(), q, bonus)
}

fn main() {
    let mut args = std::env::args().skip(1);
    let role = args.next().expect("control, proposal, or report");
    assert!(args.next().is_none());
    let control = role == "control";
    let strict = role != "report";
    assert!(control || role == "proposal" || !strict);

    let mut pairs = [0; 4];
    let mut changes = 0;
    for seed in 0..1024 {
        let [(a, left), (b, right)] = BASES.map(|c| draw(c, seed));
        pairs[usize::from(2 * a + b)] += 1;
        changes += usize::from(left != right);
        if strict {
            assert_eq!(
                (left, right),
                (4, if control { 3 } else { 4 }),
                "seed {seed}"
            );
        }
    }
    println!("{role} root pairs {pairs:?} interior changes {changes}");
    if strict {
        assert_eq!(
            pairs,
            if control {
                [437, 180, 0, 407]
            } else {
                [617, 0, 0, 407]
            }
        );
    }
    for mixed in [false, true] {
        for packet in [2, 3, 4] {
            let [a, b] = BASES.map(|c| shared(c, mixed, packet));
            println!("mixed={mixed} packet={packet} {a:?} {b:?}");
            if strict {
                let bonus = u64::from(packet == 4);
                assert_eq!(a, (0, 0.25, bonus));
                let expected = if control {
                    (2, 0.3_f64.next_down(), 0)
                } else {
                    (0, 0.3, bonus)
                };
                assert_eq!(b, expected);
            }
        }
    }
}
