//! Pilot twins share a reset. The action comparison also fixes their first action.
//! The policies here are stateless. Never use this reset-at-each-query
//! collector for a controller with recurrent memory.
use super::{
    HORIZON, LIMIT, Learner, Result, Sample, TASK, TRIALS, Task, View, make, score, value,
};
use arbolearn::rl::{
    End, Env, Report, Runner, collect_batch, reanalyze,
    returns::{ReturnFit, ReturnPlan},
    step_batch,
};
use arbolearn::rng::Rng;
use arbolearn::utility::Backup;
use std::num::NonZeroUsize;
use std::time::Instant;

const ROUNDS: usize = 80;
const BATCH: usize = 256;
const LANES: usize = BATCH / HORIZON;
const PAIRS: usize = LANES / 2;

#[derive(Clone, Copy, PartialEq, serde::Serialize)]
#[serde(rename_all = "lowercase")]
enum Reference {
    State,
    Action,
}

pub(super) struct Score {
    pub report: Report,
    pub hits: usize,
    pub gap: Option<f64>,
}

#[derive(Default, serde::Serialize)]
struct Work {
    updates: usize,
    samples: usize,
    adam: usize,
    tail_samples: usize,
    tail_adam: usize,
    pairs: usize,
    candidate: usize,
    cut_queries: usize,
    reference: usize,
    beyond_limit: usize,
    max_reference: usize,
    geometric_stops: usize,
    calibration_batches: usize,
    calibration_s: f64,
    collection_s: f64,
    training_s: f64,
    mass_one_sum: f64,
    horizon_sum: f64,
}

struct Branch {
    index: usize,
    candidate: bool,
    env: Task,
    view: View,
    actions: Rng,
    dynamics: Rng,
    survival: Rng,
}

fn twins<T: Clone>(start: T) -> [T; 2] {
    [start.clone(), start]
}

fn calibrate(
    agent: &Learner,
    rng: &mut Rng,
    cost: &mut Work,
    reference: Reference,
) -> Result<ReturnPlan> {
    let mut branches = Vec::with_capacity(2 * PAIRS);
    for index in 0..PAIRS {
        let mut env = Task::default();
        let view = env.reset(&mut rng.fork())?;
        for (candidate, (env, view)) in [true, false].into_iter().zip(twins((env, view))) {
            branches.push(Branch {
                index,
                candidate,
                env,
                view,
                actions: rng.fork(),
                dynamics: rng.fork(),
                survival: rng.fork(),
            });
        }
    }
    let mut actor = agent.policy();
    let gamma = agent.config().gamma;
    let mut pairs = vec![(Vec::<(Backup<f64>, f64)>::new(), 0.); PAIRS];
    let mut next = Vec::with_capacity(2 * PAIRS);
    let mut depth = 0;
    while !branches.is_empty() {
        // Abort the study on an unexpected tail. Never censor the longest paths.
        if depth >= 1024 {
            return Err("geometric reference exceeded study resource bounds".into());
        }
        let draws = reanalyze(
            &mut actor,
            branches.iter_mut().map(|b| (b.actions.next_u64(), &b.view)),
        )?;
        cost.calibration_batches += 1;
        let mut shared = None;
        for (mut b, draw) in branches.drain(..).zip(draws) {
            let (path, truth) = pairs.get_mut(b.index).ok_or("pilot index")?;
            if b.candidate {
                if let Some(previous) = path.last_mut() {
                    previous.1 = value(&draw.info);
                }
                // Read the frozen critic once at a live horizon, taking no action.
                if depth == HORIZON {
                    cost.cut_queries += 1;
                    continue;
                }
            }
            // This is the original Env. Only the training Runner and evaluation
            // have a time limit. A genuine task truncation needs different handling.
            // At depth zero all pairs are present in candidate/reference order.
            // Both actors consume their own first draw. Only the candidate's
            // action is played on both branches in the conditional comparison.
            let action = if depth == 0 && reference == Reference::Action {
                if b.candidate {
                    shared = Some((b.index, draw.action));
                    draw.action
                } else {
                    let (index, first) = shared.take().ok_or("missing first action")?;
                    assert_eq!(index, b.index);
                    first
                }
            } else {
                draw.action
            };
            let step = b.env.step(&action, &mut b.dynamics)?;
            if step.end == End::Truncated {
                return Err("reference encountered unknown task truncation".into());
            }
            let edge = step.backup(gamma);
            if b.candidate {
                cost.candidate += 1;
                path.push((edge, 0.));
                if edge.discount == 0. {
                    continue;
                }
            } else {
                cost.reference += 1;
                cost.max_reference = cost.max_reference.max(depth + 1);
                cost.beyond_limit += usize::from(depth >= LIMIT);
                // P(observe reward t | path) is the product of earlier discounts.
                // The sum needs no second gamma or critic at a random stop.
                *truth += edge.reward;
                if b.survival.open01() >= edge.discount {
                    cost.geometric_stops += usize::from(edge.discount != 0.);
                    continue;
                }
            }
            b.view = step.observation;
            next.push(b);
        }
        std::mem::swap(&mut branches, &mut next);
        depth += 1;
    }
    let mut fit = ReturnFit::new(NonZeroUsize::new(HORIZON).ok_or("zero horizon")?);
    let before = fit.freeze();
    for (path, truth) in pairs {
        fit.observe(before.edges(path)?, truth)?;
    }
    cost.pairs += PAIRS;
    let plan = fit.freeze();
    for (h, mass) in plan.weights() {
        if h == 1 {
            cost.mass_one_sum += mass;
        }
        cost.horizon_sum += mass * h as f64;
    }
    Ok(plan)
}

struct Arm {
    agent: Learner,
    runners: Vec<Runner<Task>>,
    lanes: Vec<Vec<Sample>>,
    shuffle: Rng,
    calibration: Rng,
    work: Work,
}

impl Arm {
    fn new(seed: u64, collection: u64) -> Result<Self> {
        let mut streams = Rng::new(collection);
        let shuffle = streams.fork();
        let limit = NonZeroUsize::new(LIMIT).ok_or("zero episode limit")?;
        let runners = (0..LANES)
            .map(|_| Runner::new(Task::default(), streams.next_u64()).with_time_limit(limit))
            .collect();
        Ok(Self {
            agent: make(seed)?,
            runners,
            lanes: vec![],
            shuffle,
            calibration: Rng::new(seed ^ 0xc411_ba7e_0000_0000),
            work: Work::default(),
        })
    }

    fn update(&mut self, n: usize, reference: Option<Reference>) -> Result<()> {
        let w = &mut self.work;
        let plan = if let Some(reference) = reference {
            let start = Instant::now();
            let plan = calibrate(&self.agent, &mut self.calibration, w, reference)?;
            w.calibration_s += start.elapsed().as_secs_f64();
            Some(plan)
        } else {
            None
        };
        let start = Instant::now();
        let mut actor = self.agent.policy();
        collect_batch(&mut self.runners, &mut actor, n / LANES, &mut self.lanes)?;
        if !n.is_multiple_of(LANES) {
            let mut tail = Vec::new();
            let runners = self.runners.get_mut(..n % LANES).ok_or("tail width")?;
            step_batch(runners, &mut actor, &mut tail)?;
            for (lane, row) in self.lanes.iter_mut().zip(tail) {
                lane.push(row);
            }
        }
        w.collection_s += start.elapsed().as_secs_f64();
        let start = Instant::now();
        let report = if let Some(plan) = &plan {
            self.agent.update_with_plan(
                &self.lanes,
                &mut self.shuffle,
                plan,
                self.agent.config().learning_rate,
            )?
        } else {
            self.agent.update(&self.lanes, &mut self.shuffle)?
        };
        w.training_s += start.elapsed().as_secs_f64();
        assert!(report.mean_loss.is_finite());
        assert_eq!(report.samples, n);
        w.samples += n;
        w.updates += 1;
        w.adam += report.steps;
        if n < BATCH {
            w.tail_samples = n;
            w.tail_adam = report.steps;
        }
        Ok(())
    }

    fn snapshot(&self, seed: u64, fit: Reference, phase: &str) -> Result<()> {
        let held_out = seed ^ 0xe7a1_0000_0000_0000;
        let Score { report, hits, gap } = score(&self.agent, held_out)?;
        let w = &self.work;
        let row = serde_json::json!({
            "task": TASK, "seed": seed, "fit": fit, "phase": phase, "work": w,
            "env": w.samples + w.candidate + w.reference,
            "seconds": w.calibration_s + w.collection_s + w.training_s,
            "eval_seed": held_out, "eval_episodes": TRIALS, "hits": hits, "gap": gap,
            "eval_steps": report.episodes().iter().map(|r| r.steps).sum::<usize>(),
            "mean_return": report.mean_reward(),
        });
        println!("{row}");
        Ok(())
    }
}

fn pair(seed: u64, collection: u64, reference: Reference, first: bool) -> Result<()> {
    let mut gae = Arm::new(seed, collection)?;
    let mut plan = Arm::new(seed, collection)?;
    // Balance first-use overhead. Evaluation follows a fixed schedule.
    for fitted in [first, !first] {
        let arm = if fitted { &mut plan } else { &mut gae };
        for _ in 0..ROUNDS {
            arm.update(BATCH, fitted.then_some(reference))?;
        }
        arm.snapshot(seed, reference, if fitted { "plan" } else { "gae" })?;
    }
    assert_eq!(plan.work.samples, gae.work.samples);
    assert_eq!(plan.work.adam, gae.work.adam);
    let extra = plan.work.candidate + plan.work.reference;
    for _ in 0..extra / BATCH {
        gae.update(BATCH, None)?;
    }
    if !extra.is_multiple_of(BATCH) {
        gae.snapshot(seed, reference, "gae_pre_tail")?;
        gae.update(extra % BATCH, None)?;
    }
    assert_eq!(gae.work.samples, plan.work.samples + extra);
    gae.snapshot(seed, reference, "gae_matched")
}

pub(super) fn run() -> Result<()> {
    let i: u64 = std::env::args()
        .nth(1)
        .ok_or("supply index 0..7 or seed 12300..12331")?
        .parse()?;
    match i {
        0..=7 => {
            let seed = 65_537 + 104_729 * i;
            pair(seed, seed + 1, Reference::State, i.is_multiple_of(2))
        }
        12300..=12331 => {
            // Adjacent seeds require a separate domain for the training stream.
            let mut modes = [Reference::State, Reference::Action];
            if !i.is_multiple_of(2) {
                modes.reverse();
            }
            for mode in modes {
                pair(
                    i,
                    i ^ 0xc011_ec70_0000_0000,
                    mode,
                    (i / 2).is_multiple_of(2),
                )?;
            }
            Ok(())
        }
        _ => Err("outside the fixed experiments".into()),
    }
}

#[test]
fn fitting_state_noise_can_remove_the_first_action_gradient() -> Result<()> {
    use arbolearn::rl::{Step, Transition, returns::VTrace};
    let mut states = ReturnFit::new(NonZeroUsize::new(2).ok_or("zero horizon")?);
    let mut actions = states.clone();
    let before = states.freeze();
    // Both critic predictions are zero. The first action fixes the second reward.
    let path = |a: f64| {
        [
            Transition {
                observation: 0.,
                action: a,
                info: (),
                next: Step::new(a, 0.),
            },
            Transition {
                observation: a,
                action: 0.,
                info: (),
                next: Step::terminal(2., a),
            },
        ]
    };
    for a in [-1., 1.] {
        for independent in [-1., 1.] {
            let sample = before.forecast(&path(a), 1., |_| 0.)?;
            states.observe(sample.clone(), independent)?;
            actions.observe(sample, a)?;
        }
    }
    for (plan, expected) in [(states.freeze(), 0.), (actions.freeze(), 0.5)] {
        let mut gradient = 0.;
        for a in [-1., 1.] {
            let rows = plan.vtrace(&path(a), 1., |_| VTrace::on_policy(0.), |_, _| 0.)?;
            // Probability 1/2 and derivative of the log probability a/2.
            gradient += a * rows.first().ok_or("no first decision")?.advantage / 4.;
        }
        assert_eq!(gradient, expected);
    }
    Ok(())
}
