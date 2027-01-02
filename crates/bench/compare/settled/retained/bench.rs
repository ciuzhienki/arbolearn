// Isolated one-core process. Each command returns 31 wall-time samples.
use mcts::game::{Game, ZeroSum};
use mcts::root::{Branch, BranchRule, PriorUpdate, PriorValue, Rule, Target};
use mcts::sampled::{Move, Outcome};
use mcts::search::{Config, Evaluation, RootPolicy, Search, Spec, Status};
use std::hint::black_box;
use std::io::{self, BufRead, Write};
use std::time::Instant;

#[derive(Clone, Hash)]
struct Menu {
    n: u16,
    chosen: Option<u16>,
}
fn value(i: u16) -> f64 {
    let x = (u32::from(i) * 43 + 11) % 97;
    (f64::from(x) - 48.) / 64.
}
impl Game for Menu {
    type Action = u16;
    type Utility = ZeroSum;
    fn to_move(&self) -> u8 {
        0
    }
    fn legal_actions(&self, out: &mut Vec<u16>) {
        if self.chosen.is_none() {
            out.extend(0..self.n);
        }
    }
    fn play(&mut self, a: u16) {
        self.chosen = Some(a);
    }
    fn outcome(&self) -> Option<ZeroSum> {
        self.chosen.map(|i| ZeroSum(value(i)))
    }
}

struct Row {
    search: Search<Menu>,
    sampled: Outcome<u16>,
    branches: Vec<Branch<u16>>,
    priors: Vec<f64>,
}

impl Row {
    fn new(n: u16, k: u16) -> Self {
        let mut search = Search::new(Menu { n, chosen: None }, Config::default());
        let jobs = u32::from(k);
        search
            .begin(Spec {
                root: RootPolicy::Halving { candidates: jobs },
                ..Spec::halving(jobs)
            })
            .unwrap();
        let mut batch = Vec::new();
        search.step(1, &mut batch);
        let actions: Vec<_> = (0..n).collect();
        let priors: Vec<_> = (0..n).map(|i| f32::from((i * 7) % 11 + 1) / 16.0).collect();
        search
            .resolve(
                batch[0].token,
                Evaluation {
                    actions: &actions,
                    priors: &priors,
                    value: ZeroSum(0.),
                },
            )
            .unwrap();
        for _ in 0..10000 {
            batch.clear();
            let step = search.step(8, &mut batch);
            assert!(batch.is_empty());
            if matches!(step.status, Status::Finished(_)) {
                break;
            }
        }
        let policy: Vec<_> = search
            .outcome()
            .root_node()
            .edges()
            .filter_map(|e| {
                Some(Move {
                    action: e.action,
                    visits: e.visits.try_into().unwrap(),
                    probability: e.prior,
                    mean: e.value()?.0,
                })
            })
            .collect();
        assert!(!policy.is_empty());
        let branches = policy
            .iter()
            .map(|m| Branch {
                action: m.action,
                value: m.mean,
                visits: u64::from(m.visits),
            })
            .collect();
        let priors = policy.iter().map(|m| m.probability).collect();
        let sampled = Outcome {
            edges: policy.len(),
            information_sets: 1,
            policy,
        };
        Self {
            search,
            sampled,
            branches,
            priors,
        }
    }
}

fn measure<T>(mut read: impl FnMut() -> T, iterations: usize) -> [u128; 31] {
    let mut times = [0; 31];
    for _ in 0..2 {
        black_box(read());
    }
    for t in &mut times {
        let start = Instant::now();
        for _ in 0..iterations {
            black_box(read());
        }
        *t = start.elapsed().as_nanos()
    }
    times
}

fn main() {
    let fixtures =
        [(2, 2), (17, 17), (65, 65), (257, 257), (4096, 97)].map(|(n, k)| Row::new(n, k));
    println!("{:?}", fixtures.each_ref().map(|x| x.branches.len()));
    io::stdout().flush().unwrap();
    for request in io::stdin().lock().lines() {
        let line = request.unwrap();
        let mut fields = line.split_whitespace();
        let row = black_box(&fixtures[fields.next().unwrap().parse::<usize>().unwrap()]);
        let engine = fields.next().unwrap();
        let update = PriorUpdate::new(1.25);
        let rule: BranchRule = match fields.next().unwrap() {
            "forward" => update.into(),
            "visits" => Rule::Visits.into(),
            "charged" => update
                .with_value(if engine == "discrete" {
                    PriorValue::Transfer
                } else {
                    PriorValue::Soft
                })
                .into(),
            "reverse" => PriorUpdate::reverse_kl(0.5).into(),
            _ => panic!(),
        };
        let iterations = fields.next().unwrap().parse().unwrap();
        let rule = black_box(rule);
        let times = match engine {
            "sampled" => measure(
                || row.sampled.evaluate_target(Target::from(rule)).unwrap(),
                iterations,
            ),
            "owned" => measure(
                || {
                    rule.evaluate_root(0, row.branches.clone(), Some(row.priors.clone()))
                        .unwrap()
                },
                iterations,
            ),
            "discrete" => measure(
                || {
                    row.search
                        .outcome()
                        .evaluate_tree(Target::from(rule))
                        .unwrap()
                },
                iterations,
            ),
            _ => panic!(),
        };
        println!("{times:?}");
        io::stdout().flush().unwrap();
    }
}
