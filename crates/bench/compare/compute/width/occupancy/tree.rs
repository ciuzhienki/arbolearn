//! Allocate exact visit quotas and run independent public model searches.

use super::{Result, world::Fit};
use arbolearn::{
    model::{self, ModelSearch},
    rl::{
        Discrete,
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, NodeView, Noise, RootPolicy, Spec},
};
use std::{cmp::Reverse, num::NonZeroU32};

#[derive(Clone, Copy, Debug)]
pub struct Plan {
    width: u32,
    depth: u32,
    puct: bool,
}

pub const PLAY: Plan = Plan {
    width: 16,
    depth: 0,
    puct: false,
};

impl Plan {
    pub fn name(self) -> String {
        format!(
            "{}-{}-{}",
            if self.puct { "p" } else { "t" },
            self.width,
            self.depth
        )
    }

    pub fn grid(width: usize) -> Vec<Plan> {
        let mut plans = Vec::new();
        for k in [2, 4, 8, 16] {
            if width == 4 && matches!(k, 4 | 8) {
                continue;
            }
            for depth in [0, 2] {
                for puct in [false, true] {
                    plans.push(Self {
                        width: k,
                        depth,
                        puct,
                    });
                }
            }
        }
        plans
    }

    pub fn lookup(name: &str, width: usize) -> Result<Self> {
        Self::grid(width)
            .into_iter()
            .find(|p| p.name() == name)
            .ok_or_else(|| "unknown configuration".into())
    }
}

pub struct Schedule {
    pub quota: Vec<u32>,
    pub d: Vec<u64>,
    pub g: Vec<u64>,
}

fn spread(order: &[usize], b: u32, floor: bool) -> Vec<u32> {
    let base = if floor { b / 2 } else { 0 };
    let mut quota = vec![base; order.len()];
    let mut left = (b - base) * order.len() as u32;
    for &i in order {
        let extra = left.min(32 - base);
        quota[i] += extra;
        left -= extra;
    }
    quota
}

pub fn assign(name: &str, b: u32, fit: &Fit, live: &[usize], seed: u64) -> Result<Schedule> {
    if matches!(name, "uniform" | "play") {
        return Ok(Schedule {
            quota: vec![b; live.len()],
            d: Vec::new(),
            g: Vec::new(),
        });
    }
    let d = if matches!(name, "gap" | "floor" | "random") {
        vec![1; live.len()]
    } else {
        fit.visits(live)?
    };
    let g = if matches!(name, "visits" | "random") {
        vec![1; live.len()]
    } else {
        fit.gap()
    };
    let mut order: Vec<_> = (0..live.len()).collect();
    Rng::new(!seed).shuffle(&mut order);
    order.sort_by_key(|&i| Reverse(u128::from(d[i]) * u128::from(g[i])));
    Ok(Schedule {
        quota: spread(&order, b, matches!(name, "floor" | "balanced")),
        d,
        g,
    })
}

fn depth(node: NodeView<'_, usize, f64>) -> usize {
    node.touched_edges()
        .filter_map(|edge| edge.child)
        .map(|child| 1 + depth(child))
        .max()
        .unwrap_or(0)
}

#[derive(Default, Clone)]
pub struct Root {
    pub action: usize,
    pub visits: u32,
    pub recurrent: usize,
    pub depth: usize,
    pub admitted: u32,
    pub tried: u32,
}

impl Root {
    pub fn fallback(action: usize) -> Self {
        Self {
            action,
            ..Self::default()
        }
    }
}

pub fn search(
    model: &FiniteModel,
    state: usize,
    seed: u64,
    plan: Plan,
    visits: u32,
) -> Result<Root> {
    let mut model = Measured::new(model);
    let obs = Discrete::new(state, (0..model.inner.width()).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let root = roots.pop().ok_or("missing root")?;
    let config = Config {
        seed: seed.wrapping_add(state as u64),
        interior: if plan.puct {
            Interior::Puct {
                c: 0.4,
                fpu: 0.2,
                loss: None,
            }
        } else {
            Interior::Tracking
        },
        ..Config::default()
    };
    let mut tree = if let Some(h) = NonZeroU32::new(plan.depth) {
        ModelSearch::new_with_horizon(&root, config, h)?
    } else {
        ModelSearch::new(&root, config)?
    };
    let mut spec = Spec::halving(visits);
    spec.noise = Noise::Zero;
    spec.root = RootPolicy::Halving {
        candidates: plan.width,
    };
    tree.begin(spec)?;
    model::single_until(&mut tree, &mut model, 1, |r| {
        r.visits().1 >= u64::from(visits)
    })?;
    let out = tree.outcome();
    let counts = model.counts();
    if counts.initial_rows != 1
        || counts.initial_batches != 1
        || counts.recurrent_rows != counts.recurrent_batches
        || out.visits().1 != u64::from(visits)
        || tree.in_flight() != 0
    {
        return Err("unexpected model work".into());
    }
    let admitted = out
        .halving()
        .ok_or("missing shortlist")?
        .candidates()
        .fold(0, |m, i| m | (1 << i));
    let mut tried = 0;
    let mut total = 0;
    for (i, n, _) in out.visit_counts() {
        total += n;
        if n > 0 {
            tried |= 1 << i;
        }
    }
    if total != u64::from(visits) {
        return Err("incorrect visit accounting".into());
    }
    Ok(Root {
        action: out.played_action().ok_or("missing action")?,
        visits,
        recurrent: counts.recurrent_rows,
        depth: depth(out.root_node()),
        admitted,
        tried,
    })
}

#[test]
fn partial_and_floor_quotas_use_all_visits() {
    for n in [11, 24, 37, 53] {
        for b in [8, 16] {
            for floor in [false, true] {
                let q = spread(&(0..n).collect::<Vec<_>>(), b, floor);
                assert_eq!(q.iter().sum::<u32>(), b * n as u32);
                assert!(q.iter().all(|&v| v <= 32 && (!floor || v >= b / 2)));
            }
        }
    }
}

#[test]
fn fresh_terminal_edges_need_a_prediction() -> Result<()> {
    use arbolearn::rl::mdp::{Branch, Mdp};
    let task = Mdp::new(
        0,
        vec![vec![vec![Branch::new(1., 1, 1.)]; 4], vec![Vec::new(); 4]],
    )?;
    let model = FiniteModel::new(&task, 0.9, None)?;
    for v in [1, 4, 8, 32] {
        let root = search(&model, 0, 19, PLAY, v)?;
        assert_eq!(root.depth, 1);
        assert_eq!(root.recurrent, v.min(4) as usize);
    }
    Ok(())
}
