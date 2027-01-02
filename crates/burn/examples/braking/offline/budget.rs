//! Solve the remaining cart task at the first decision that changes between two visit budgets.

use super::*;
use arbolearn::rl::{Report, evaluate_batch_with};

#[derive(Clone, Copy)]
struct Move {
    cart: Cart,
    action: usize,
    reward: f64,
}

#[derive(Default)]
struct Trial {
    cart: Cart,
    path: Vec<Move>,
}

impl Env for Trial {
    type Observation = View;
    type Action = usize;
    type Reward = f64;
    type Error = &'static str;

    fn reset(&mut self, rng: &mut Rng) -> std::result::Result<View, Self::Error> {
        self.path.clear();
        self.cart.reset(rng)
    }

    fn step(
        &mut self,
        action: &usize,
        rng: &mut Rng,
    ) -> std::result::Result<Step<View>, Self::Error> {
        let cart = self.cart;
        let step = self.cart.step(action, rng)?;
        self.path.push(Move {
            cart,
            action: *action,
            reward: step.reward,
        });
        Ok(step)
    }
}

struct Trials {
    report: Report,
    paths: Vec<Vec<Move>>,
}

fn play<P>(actor: &mut P, evaluation: u64) -> Result<Trials>
where
    P: BatchPolicy<View, Action = usize>,
    P::Error: std::fmt::Debug + 'static,
{
    let mut paths = vec![Vec::new(); 128];
    let report = evaluate_batch_with(
        Trial::default,
        actor,
        evaluation,
        128,
        LIMIT,
        32,
        |i, t, _, _| {
            if let Some(row) = paths.get_mut(i) {
                row.clone_from(&t.path);
            }
        },
    )?;
    Ok(Trials { report, paths })
}

fn advance(mut state: Cart, action: usize) -> Result<(f64, End, Cart)> {
    let step = state.step(&action, &mut Rng::new(0))?;
    Ok((step.reward, step.end, state))
}

// For gamma in [0,1] the discounted distance improvements telescope to at most |x|. A continuation costs at least 0.04 and has at most one bonus (1.2). Visit attractive moves first to tighten the bound.
fn solve(
    cart: Cart,
    left: usize,
    gamma: f64,
    earned: f64,
    scale: f64,
    best: &mut f64,
) -> Result<()> {
    if left == 0 {
        *best = best.max(earned);
        return Ok(());
    }
    if earned + scale * (cart.position.abs() + 1.16) < *best - 1e-12 {
        return Ok(());
    }
    let mut moves = [advance(cart, 0)?, advance(cart, 1)?, advance(cart, 2)?];
    moves.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    for (reward, end, next) in moves {
        let total = earned + scale * reward;
        if end.done() {
            *best = best.max(total);
        } else {
            solve(next, left - 1, gamma, total, scale * gamma, best)?;
        }
    }
    Ok(())
}

fn q(cart: Cart, action: usize, left: usize, gamma: f64) -> Result<f64> {
    let (reward, end, next) = advance(cart, action)?;
    if end.done() {
        return Ok(reward);
    }
    let mut best = f64::NEG_INFINITY;
    solve(next, left - 1, gamma, reward, gamma, &mut best)?;
    Ok(best)
}

fn total(path: &[Move], gamma: f64) -> f64 {
    path.iter().rev().fold(0., |sum, m| m.reward + gamma * sum)
}

#[derive(Default)]
struct Change {
    total: f64,
    first: f64,
    worse: usize,
    better: usize,
}

impl Change {
    fn record(&mut self, old: &[Move], new: &[Move], index: usize, gamma: f64) -> Result<f64> {
        let a = old.get(index).ok_or("missing first choice")?;
        let b = new.get(index).ok_or("missing second choice")?;
        if a.cart != b.cart {
            return Err("different states at first change".into());
        }
        let value = |m: &Move| q(m.cart, m.action, LIMIT - index, gamma);
        let gap = gamma.powi(index as i32) * (value(b)? - value(a)?);
        self.total += total(new, gamma) - total(old, gamma);
        self.first += gap;
        self.better += usize::from(gap > 1e-12);
        self.worse += usize::from(gap < -1e-12);
        Ok(gap)
    }

    fn print(&self, n: f64, gamma: f64) {
        println!(
            "gamma={gamma} total={:+.7} first={:+.7} later={:+.7} better={} worse={}",
            self.total / n,
            self.first / n,
            (self.total - self.first) / n,
            self.better,
            self.worse
        );
    }
}

pub(super) fn audit<M: Model<[f32; 2], usize, Utility = f64>>(
    model: M,
    name: &str,
    evaluation: u64,
    budgets: [u32; 2],
) -> Result<()> {
    let [small, large] = budgets;
    let mut planner = Planner::new(model, small);
    planner.spec.noise = Noise::Zero;
    let a = play(&mut planner.recurrent(), evaluation)?;
    planner.spec.budget = Some(large);
    let b = play(&mut planner.recurrent(), evaluation)?;
    let paired = b.report.paired_rewards(&a.report)?;
    let mut measured = Change::default();
    let mut discounted = Change::default();
    let mut worst = 0.;
    let mut witness = None;
    let mut different = 0;
    for (episode, (old, new)) in a.paths.iter().zip(&b.paths).enumerate() {
        if let Some(index) = old.iter().zip(new).position(|(a, b)| a.action != b.action) {
            different += 1;
            measured.record(old, new, index, 1.)?;
            let change = discounted.record(old, new, index, GAMMA)?;
            if change < worst {
                worst = change;
                witness = Some((episode, index));
            }
        } else if old.len() != new.len() {
            return Err("inconsistent episode lengths".into());
        }
    }
    let n = a.paths.len() as f64;
    if (paired.mean_delta - measured.total / n).abs() > 1e-12 {
        return Err("unmatched evaluations".into());
    }
    println!(
        "Audit {name} starts={evaluation} budgets={small},{large} changed={different} delta={:+.7} se={:.7}",
        paired.mean_delta,
        paired.standard_error.unwrap_or_default()
    );
    measured.print(n, 1.);
    discounted.print(n, GAMMA);
    if let Some((episode, index)) = witness {
        let first = |trials: &Trials| {
            trials
                .paths
                .get(episode)
                .and_then(|p| p.get(index))
                .copied()
                .ok_or("missing decision")
        };
        let x = first(&a)?;
        let y = first(&b)?;
        let state = x.cart;
        let obs = state.view();
        println!(
            "Largest discounted first loss episode={episode} turn={index} state={state:?} actions={},{}",
            x.action, y.action
        );
        for gamma in [1., GAMMA] {
            let values = (0..3)
                .map(|a| q(state, a, LIMIT - index, gamma))
                .collect::<Result<Vec<_>>>()?;
            println!("Optimal gamma={gamma} {values:.7?}");
        }
        for (budget, action) in [(small, x.action), (large, y.action)] {
            planner.spec.budget = Some(budget);
            let played = planner.recurrent().inspect([(0,&obs)], |_, out| -> Result<_> {
                let rows = out.explain(&(obs.state,LIMIT-index),|&(s, left),edge| -> Result<_> {
                    let step = motion(&s,edge.action)?;
                    if edge.backup()!=Some(step.backup(GAMMA)) {return Err("different simulated transition".into())}
                    let left=left.saturating_sub(1);
                    let [x,v]=step.observation.state;
                    let mut reference=0.;
                    if left>0 && !step.end.done() {
                        let next=Cart { position:f64::from(x), velocity:f64::from(v)*0.4 };
                        reference=f64::NEG_INFINITY;
                        solve(next,left,GAMMA,0.,1.,&mut reference)?;
                    }
                    Ok(((step.observation.state,left),reference))
                })?;
                for row in rows{
                    if row.max_residual>1e-10 {return Err("inconsistent explanation".into())}
                    println!("Budget {budget} action={} visits={} Q={:.7} optimal={:.7} predictions={:+.7} choices={:+.7} greedy={:.7}",row.action,row.visits,row.q,row.reference,row.predictions,row.choices,row.greedy);
                }
                Ok(out.played_action())
            })?.into_iter().collect::<Result<Vec<_>>>()?;
            if played != [Some(action)] {
                return Err("diagnostic could not replay the recommendation".into());
            }
        }
    }
    Ok(())
}

// On failure replay the batch under the same policy. Look for repeated coasting in every timeout and report the first witness in detail.
pub(super) fn evaluate<P>(actor: &mut P, evaluation: u64) -> Result<Option<Cart>>
where
    P: BatchPolicy<View, Action = usize>,
    P::Error: std::fmt::Debug + 'static,
{
    if super::super::evaluate(actor, evaluation)? == 128 {
        return Ok(None);
    }
    let trials = play(actor, evaluation)?;
    let mut witness = None;
    let mut coasting = 0;
    let mut alternating = 0;
    for (i, (episode, path)) in trials
        .report
        .episodes()
        .iter()
        .zip(&trials.paths)
        .enumerate()
    {
        if episode.end != End::Truncated {
            continue;
        }
        let tail = path.iter().rev().take(8).map(|m| m.action);
        if tail.clone().all(|a| a == 1) {
            coasting += 1;
        } else if tail
            .clone()
            .zip(tail.skip(1))
            .all(|(a, b)| matches!((a, b), (0, 2) | (2, 0)))
        {
            alternating += 1;
        }
        if witness.is_none() {
            let state = path.last().ok_or("empty path")?.cart;
            println!(
                "Timeout {i} last={state:?}, actions={:?}",
                path.iter().map(|m| m.action).collect::<Vec<_>>()
            );
            witness = Some(state);
        }
    }
    println!(
        "Last eight steps coasted={coasting} alternated={alternating} timeouts={}",
        trials.report.truncated()
    );
    Ok(witness)
}

pub(super) fn inspect<M: Model<[f32; 2], usize, Utility = f64>>(
    planner: &mut Planner<M, usize>,
    witness: Option<Cart>,
    budget: u32,
) -> Result<()> {
    let Some(cart) = witness else { return Ok(()) };
    let obs = cart.view();
    for n in [3, budget, budget * 2] {
        planner.spec.budget = Some(n);
        for row in planner
            .recurrent()
            .inspect([(0, &obs)], |_, out| -> Result<()> {
                let scores = out
                    .root_node()
                    .edges()
                    .map(|e| (e.visits, e.value()))
                    .collect::<Vec<_>>();
                let interior = |rule| -> Result<_> {
                    Ok(out
                        .revalue(rule)?
                        .into_iter()
                        .map(|b| b.value)
                        .collect::<Vec<_>>())
                };
                println!(
                    "Budget {n} played={:?} edges={scores:.7?} visits={:.7?} greedy={:.7?}",
                    out.played_action(),
                    interior(Rule::Visits)?,
                    interior(Rule::GREEDY)?
                );
                if n == budget {
                    for e in out.root_node().edges() {
                        let child = e.child.ok_or("missing root transition")?;
                        let next = motion(&obs.state, e.action)?;
                        let replies = child
                            .edges()
                            .map(|reply| (reply.visits, reply.value()))
                            .collect::<Vec<_>>();
                        println!(
                            "Action {} reward={:.7} end={:?} replies={replies:.7?}",
                            e.action, next.reward, next.end
                        );
                    }
                }
                Ok(())
            })?
        {
            row?;
        }
    }
    planner.spec.budget = Some(budget);
    Ok(())
}

#[test]
fn a_short_exhaustive_tree_checks_the_pruning_bound_and_cutoff() -> Result<()> {
    fn enumerate(cart: Cart, left: usize, gamma: f64) -> Result<f64> {
        if left == 0 {
            return Ok(0.);
        }
        let mut best = f64::NEG_INFINITY;
        for action in 0..3 {
            let (reward, end, next) = advance(cart, action)?;
            let tail = if end.done() {
                0.
            } else {
                enumerate(next, left - 1, gamma)?
            };
            best = best.max(reward + gamma * tail);
        }
        Ok(best)
    }
    let mut rng = Rng::new(712);
    let mut states = vec![
        Cart {
            position: 0.13207141672459277,
            velocity: -3.093631924885583e-5,
        },
        Cart {
            position: 1.59,
            velocity: 0.32,
        },
        Cart {
            position: -0.13,
            velocity: 0.20,
        },
    ];
    for _ in 0..12 {
        let mut cart = Cart::default();
        cart.reset(&mut rng)?;
        states.push(cart);
    }
    for cart in states {
        for gamma in [0., 0.5, GAMMA, 1.] {
            for left in [1, 2, 4, 7] {
                let mut value = f64::NEG_INFINITY;
                solve(cart, left, gamma, 0., 1., &mut value)?;
                let reference = enumerate(cart, left, gamma)?;
                assert!(reference <= cart.position.abs() + 1.16 + 1e-12);
                assert!((value - reference).abs() < 1e-12);
            }
        }
    }
    Ok(())
}

#[test]
fn a_worse_first_choice_survives_the_true_dynamics_and_both_objectives() -> Result<()> {
    let cart = Cart {
        position: 0.6635654482482639,
        velocity: -0.1873848281644024,
    };
    for gamma in [GAMMA, 1.] {
        let a = q(cart, 0, 22, gamma)?;
        let b = q(cart, 1, 22, gamma)?;
        let c = q(cart, 2, 22, gamma)?;
        assert!(a > b && b > c);
        let expected = if gamma == 1. { 0.0768820 } else { 0.1543348 };
        assert!((a - b - expected).abs() < 1e-7);
    }
    let mut planner = Planner::new(simulator()?, 12);
    planner.spec.noise = Noise::Zero;
    let obs = cart.view();
    for (budget, action) in [(12, 0), (24, 1)] {
        planner.spec.budget = Some(budget);
        let chosen = planner
            .recurrent()
            .inspect([(0, &obs)], |_, out| out.played_action())?;
        assert_eq!(chosen, [Some(action)]);
    }
    Ok(())
}
