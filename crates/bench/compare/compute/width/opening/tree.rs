// Included once per library so the call sites, driver and leaf model match.
use api::{
    game::{Game, ZeroSum},
    search::{Config, Evaluation, Noise, Search, Spec, Statistics, Status, Transform},
};

#[derive(Clone)]
struct Tree {
    key: u64,
    depth: u32,
    width: u32,
}

impl Game for Tree {
    type Action = u32;
    type Utility = ZeroSum;

    fn to_move(&self) -> u8 {
        (self.depth % 2) as u8
    }

    fn legal_actions(&self, out: &mut Vec<u32>) {
        out.extend(0..self.width);
    }

    fn play(&mut self, action: u32) {
        self.key = mix(self.key.wrapping_add(u64::from(action) + 1));
        self.depth += 1;
        self.width = 3;
    }

    fn outcome(&self) -> Option<ZeroSum> {
        None
    }
}

#[inline(never)]
pub(super) fn run<const TRACE: bool>(plan: Plan, seed: u64, audit: &mut Vec<u64>) -> u32 {
    let Plan {
        width,
        visits,
        packet,
        case,
    } = plan;
    let transform = if case == "gumbel" {
        Transform::Gumbel
    } else {
        Transform::Standardized
    };
    let root = Tree {
        key: seed,
        depth: 0,
        width,
    };
    let mut search = Search::new(
        root,
        Config {
            seed,
            transform,
            ..Config::default()
        },
    );
    let actions = (0..width).collect::<Vec<_>>();
    let priors = actions
        .iter()
        .map(|&i| {
            if case == "uniform" {
                1.
            } else {
                (1 + (mix(seed ^ u64::from(i)) % 9)) as f32
            }
        })
        .collect::<Vec<_>>();
    let mut pending = Vec::new();
    let rounds = if case == "reuse" { 2 } else { 1 };
    for pass in 0..rounds {
        let mut spec = Spec::halving(visits);
        if pass > 0 {
            spec.statistics = Statistics::Keep;
        }
        if case == "uniform" {
            spec.noise = Noise::Zero;
        }
        if case == "masked" {
            spec.exclude = (0..width).step_by(3).collect();
        }
        search.begin(spec).unwrap();
        let mut cancel = TRACE && seed % 3 == 0;
        loop {
            let report = search.step(packet, &mut pending);
            if TRACE {
                audit.extend([report.placed.into(), pending.len() as u64]);
            }
            if matches!(report.status, Status::Finished(_)) {
                assert!(pending.is_empty());
                break;
            }
            assert!(report.placed != 0 || !pending.is_empty());
            for r in pending.drain(..) {
                let state = r.state;
                let n = state.width as usize;
                if TRACE {
                    audit.extend([state.key, state.depth.into(), state.width.into()]);
                }
                if cancel && state.depth > 0 {
                    search.cancel_request(r.token).unwrap();
                    cancel = false;
                    continue;
                }
                search
                    .resolve(
                        r.token,
                        Evaluation {
                            value: ZeroSum(
                                (state.key >> 11) as f64 * (2. / (1_u64 << 53) as f64) - 1.,
                            ),
                            actions: &actions[..n],
                            priors: &priors[..n],
                        },
                    )
                    .unwrap();
            }
        }
        if TRACE {
            let outcome = search.outcome();
            let stats = outcome.actions();
            assert_eq!(stats.iter().map(|a| a.new_visits).sum::<u32>(), visits);
            audit.push(u64::from(outcome.played_action().unwrap()));
            audit.push(outcome.node_count() as u64);
            for row in stats {
                audit.extend([
                    row.action.into(),
                    row.prior.to_bits(),
                    row.visits.into(),
                    row.new_visits.into(),
                    row.improved.to_bits(),
                    row.value.map_or(u64::MAX, |q| q.0.to_bits()),
                ]);
            }
        }
    }
    search.outcome().played_action().unwrap()
}
