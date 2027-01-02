//! Hold out complete episodes when choosing which actions to compare.

use super::{LIMIT, Mdp, Row};
use arbolearn::{
    rl::returns::{Forecast, ReturnFit, ReturnPlan},
    utility::Backup,
};
use std::num::NonZeroUsize;

// Keep a slot for every possible depth. The plan only reads the candidate slots.
type Scores = [f64; LIMIT];

#[derive(Clone, Copy, Default)]
struct Mean {
    n: usize,
    scores: Scores,
    reference: f64,
}

impl Mean {
    fn add(&mut self, sample: &Forecast, reference: f64) {
        self.n += 1;
        let rate = 1. / self.n as f64;
        self.reference += rate * (reference - self.reference);
        for (depth, value) in sample.estimates() {
            let old = &mut self.scores[depth - 1];
            *old += rate * (value - *old);
        }
    }

    fn residual(&self, weight: f64, dst: &mut Scores) {
        for (sum, x) in dst.iter_mut().zip(self.scores) {
            *sum += weight * (x - self.reference);
        }
    }
}

#[derive(Clone)]
struct Root {
    actions: Vec<Mean>,
    pooled: Mean,
}

impl Root {
    // Split ties just like the greedy student. Never invent evidence for an
    // unobserved action. Nominations are fixed before reading the other fold.
    fn proposal(&self, slot: usize) -> Vec<f64> {
        let best = self
            .actions
            .iter()
            .filter(|a| a.n > 0)
            .map(|a| a.scores[slot])
            .fold(f64::NEG_INFINITY, f64::max);
        let tied = self
            .actions
            .iter()
            .filter(|a| a.n > 0 && a.scores[slot] == best)
            .count();
        self.actions
            .iter()
            .map(|a| {
                if a.n > 0 && a.scores[slot] == best {
                    1. / tied as f64
                } else {
                    0.
                }
            })
            .collect()
    }
}

fn group(
    task: &Mdp,
    rows: &[Row],
    forecasts: Vec<Forecast>,
    reference: &[Vec<f64>],
    raw: &mut ReturnFit,
) -> Vec<Root> {
    assert_eq!(rows.len(), forecasts.len());
    let mut groups = vec![
        Root {
            actions: vec![Mean::default(); task.actions()],
            pooled: Mean::default(),
        };
        task.states()
    ];
    for (row, sample) in rows.iter().zip(forecasts) {
        let (s, a) = (row.observation.state, row.action);
        let y = reference[s][a];
        groups[s].actions[a].add(&sample, y);
        groups[s].pooled.add(&sample, y);
        raw.observe(sample, y).unwrap();
    }
    groups
}

// A neutral path leaves each supplied scalar unchanged at its candidate
// depth. This lets the experiment reuse the production covariance solver.
// Repetition reproduces the original row weights, not extra independent data.
fn observe(fit: &mut ReturnFit, plan: &ReturnPlan, errors: Scores, weight: usize) {
    let sample = plan.edges(errors.map(|e| (Backup::identity(), e))).unwrap();
    for _ in 0..weight {
        fit.observe(sample.clone(), 0.).unwrap();
    }
}

#[derive(Default)]
pub(super) struct Nominations {
    pub proposed: usize,
    pub shared: usize,
    pub reversed: usize,
    pub lead: f64,
    pub held: f64,
}

pub(super) fn fit(
    task: &Mdp,
    folds: [(&[Row], Vec<Forecast>); 2],
    reference: &[Vec<f64>],
) -> ([ReturnPlan; 5], Nominations) {
    let new = || ReturnFit::new(NonZeroUsize::new(LIMIT).unwrap());
    let plan = new().freeze();
    let mut raw = new();
    let groups = folds.map(|(rows, forecasts)| group(task, rows, forecasts, reference, &mut raw));
    let [mut means, mut centered, mut same, mut cross] = std::array::from_fn(|_| new());
    let mut stats = Nominations::default();
    for (pick, check) in [(&groups[0], &groups[1]), (&groups[1], &groups[0])] {
        for (root, held) in pick.iter().zip(check) {
            if root.pooled.n == 0 {
                continue;
            }
            for a in root.actions.iter().filter(|a| a.n > 0) {
                let mut residual = [0.; LIMIT];
                a.residual(1., &mut residual);
                observe(&mut means, &plan, residual, a.n);
                root.pooled.residual(-1., &mut residual);
                observe(&mut centered, &plan, residual, a.n);
            }
            // Compare the two endpoint policies on the same state. A nomination
            // contributes to both fits or neither, with identical state weight.
            let delta = root
                .proposal(LIMIT - 1)
                .into_iter()
                .zip(root.proposal(0))
                .map(|(later, earlier)| later - earlier)
                .collect::<Vec<_>>();
            if delta.iter().all(|&x| x == 0.) {
                continue;
            }
            stats.proposed += 1;
            if delta
                .iter()
                .zip(&held.actions)
                .any(|(&d, a)| d != 0. && a.n == 0)
            {
                continue;
            }
            stats.shared += 1;
            let score = |group: &Root, fit: &mut ReturnFit| {
                let mut errors = [0.; LIMIT];
                let mut lead = 0.;
                for (&d, a) in delta.iter().zip(&group.actions) {
                    a.residual(d, &mut errors);
                    lead += d * a.scores[LIMIT - 1];
                }
                observe(fit, &plan, errors, root.pooled.n);
                lead
            };
            stats.lead += score(root, &mut same);
            let other = score(held, &mut cross);
            stats.held += other;
            stats.reversed += usize::from(other < 0.);
        }
    }
    assert_eq!(raw.count(), means.count());
    assert_eq!(raw.count(), centered.count());
    assert_eq!(same.count(), cross.count());
    (
        [raw, means, centered, same, cross].map(|fit| fit.freeze()),
        stats,
    )
}

#[test]
fn hold_out_the_scores_and_drop_unsupported_directions_from_both_fits() {
    use super::{Rng, View, delayed};
    let task = delayed(1.);
    let rows = [0, 1].map(|action| Row {
        observation: View::new(0, task.legal(0).unwrap()),
        action,
        info: 0.5,
        next: task.sample(0, action, &mut Rng::new(0)).unwrap(),
    });
    let cold = ReturnFit::<f64>::new(NonZeroUsize::new(LIMIT).unwrap()).freeze();
    let pair = |short, long| {
        cold.edges([short, long].map(|x| (Backup::identity(), x)))
            .unwrap()
    };
    // Only the first block switches its preferred action at depth two.
    // The held-out block assigns the same negative gap to every depth.
    let run = |n| {
        let first = vec![pair(0., 2.), pair(1., 0.)];
        let mut held = vec![pair(0., 0.), pair(1., 1.)];
        held.truncate(n);
        fit(&task, [(&rows, first), (&rows[..n], held)], &[vec![2., 0.]])
    };
    let (plans, stats) = run(2);
    assert_eq!((stats.shared, stats.reversed), (1, 1));
    assert_eq!((stats.lead, stats.held), (2., -1.));
    assert_eq!(plans[3].n_step().get(), 2);
    assert_eq!(plans[4].n_step().get(), 1);
    let (plans, stats) = run(1);
    assert_eq!((stats.proposed, stats.shared), (1, 0));
    assert_eq!(plans[3].n_step().get(), 1);
    assert_eq!(plans[4].n_step().get(), 1);
}
