//! Compare identical validation trajectories, then spend the saved simulator calls on further complete rounds.
use super::{
    BranchSamples, CAPS, Combined, Demonstration, LIMIT, Mdp, Menu, Pair, RangeInclusive, Result,
    Score, Skills, Study, Target, View, charge_round, distinct, labels, masked_argmax, oracle,
    present, prioritized, run, settle_round, validation_seed,
};
use crate::adapt::{Episode, rollout};
use arbolearn::rl::options::Controller;
use std::ops::ControlFlow;

pub(in super::super) mod decomposition;
mod fork;
pub(in super::super) mod tail;
pub(in super::super) mod timing;

const NAMES: [&str; 5] = ["u", "o", "k", "ok", "ko"];

#[derive(Default, Clone, Copy)]
struct Cost {
    steps: usize,
    decisions: usize,
}

#[derive(Clone, Copy, Default)]
struct Player {
    arm: usize,
    priority: &'static [usize],
    secondary: usize,
    score: Score,
}

fn simulate<C>(task: &impl Target, controller: C, seed: u64, players: &mut [Player]) -> Result<Cost>
where
    C: Controller<usize, Error: std::fmt::Debug + 'static> + Clone,
{
    let root = Episode::start(task, controller, seed)?;
    let mut cost = Cost::default();
    fork::play(
        root,
        players,
        |state, player| -> Result<_> {
            let (action, secondary) = state.choose(player.priority)?;
            player.secondary += usize::from(secondary);
            Ok(action)
        },
        |state, action| {
            let before = state.score.steps;
            let done = state.advance(action)?;
            cost.steps += state.score.steps - before;
            cost.decisions += 1;
            Ok(if done {
                ControlFlow::Break(state.score)
            } else {
                ControlFlow::Continue(())
            })
        },
        |player, score| player.score = *score,
    )?;
    Ok(cost)
}

struct Test<'a> {
    menu: &'a Menu,
    pair: Option<Pair<'a>>,
    expanded: bool,
}

struct Draw {
    paid: Cost,
    separate: Cost,
    common: [Score; 3],
    gains: [f64; 5],
}

impl Test<'_> {
    fn legal(&self) -> [bool; 5] {
        [
            true,
            present(&self.menu.o),
            present(&self.menu.k),
            self.expanded,
            self.expanded,
        ]
    }

    fn evaluate(&self, task: &impl Target, seed: u64, shared: bool) -> Result<(Vec<Player>, Cost)> {
        let route: &'static [usize] = if self.pair.is_some() { &[5] } else { &[4] };
        let order: [&'static [usize]; 5] = [&[], &[4], route, &[4, 5], &[5, 4]];
        let mut players: Vec<_> = order
            .into_iter()
            .zip(self.legal())
            .enumerate()
            .filter_map(|(arm, (priority, legal))| {
                legal.then_some(Player {
                    arm,
                    priority,
                    ..Player::default()
                })
            })
            .collect();
        if !shared {
            let mut separate = Cost::default();
            for p in &mut players {
                let (s, starts) = match p.arm {
                    0 => (rollout(task, &self.menu.empty, None, seed)?, 0),
                    1 => (rollout(task, &self.menu.o, Some(4), seed)?, 0),
                    2 => (rollout(task, &self.menu.k, Some(4), seed)?, 0),
                    _ => prioritized(
                        task,
                        self.pair.clone().ok_or("missing pair")?,
                        p.priority,
                        seed,
                    )?,
                };
                p.score = s;
                p.secondary = starts;
                separate.steps += s.steps;
                separate.decisions += s.decisions;
            }
            return Ok((players, separate));
        }
        let paid = if let Some(pair) = &self.pair {
            simulate(task, pair.clone(), seed, &mut players)?
        } else {
            let only = if present(&self.menu.o) {
                &self.menu.o
            } else {
                &self.menu.k
            };
            simulate(task, only, seed, &mut players)?
        };
        Ok((players, paid))
    }

    fn draw(&self, task: &impl Target, seed: u64) -> Result<Draw> {
        let (players, paid) = self.evaluate(task, seed, true)?;
        // Audit every logical trajectory on its own. These simulations never enter the forked fit.
        let (direct, separate) = self.evaluate(task, seed, false)?;
        let mut gains = [0.; 5];
        let mut common = [Score::default(); 3];
        let baseline = players.first().ok_or("empty menu")?.score.value;
        assert_eq!(players.len(), direct.len());
        for (p, other) in players.into_iter().zip(direct) {
            assert_eq!(p.arm, other.arm);
            let (s, starts) = (other.score, other.secondary);
            assert_eq!(s.value.to_bits(), p.score.value.to_bits());
            assert_eq!(s.raw.to_bits(), p.score.raw.to_bits());
            assert_eq!(
                (s.steps, s.decisions, starts),
                (p.score.steps, p.score.decisions, p.secondary)
            );
            if let Some(slot) = common.get_mut(p.arm) {
                *slot = p.score;
            }
            *gains.get_mut(p.arm).ok_or("unknown arm")? = p.score.value - baseline;
        }
        assert!(paid.steps <= separate.steps && paid.decisions <= separate.decisions);
        Ok(Draw {
            paid,
            separate,
            common,
            gains,
        })
    }

    fn means(rows: &[Draw]) -> Result<[f64; 5]> {
        let mut sums: [BranchSamples; 5] = std::array::from_fn(|_| BranchSamples::new());
        for row in rows {
            for (acc, x) in sums.iter_mut().zip(row.gains) {
                acc.observe(x)?;
            }
        }
        let mut values = [0.; 5];
        if !rows.is_empty() {
            for (slot, sum) in values.iter_mut().zip(sums) {
                *slot = sum.branch(())?.value;
            }
        }
        Ok(values)
    }

    fn pick(&self, rows: &[Draw]) -> Result<&'static str> {
        let (i, _) = masked_argmax(&Self::means(rows)?, None, Some(&self.legal()))?;
        NAMES.get(i).copied().ok_or_else(|| "unknown winner".into())
    }

    fn reserve(&self) -> usize {
        if self.expanded {
            5 * LIMIT
        } else {
            self.menu.quote(true)
        }
    }

    // Reuse the same draws at both caps. Only actual shared primitive steps
    // are charged, and each new round must be affordable in the worst case.
    fn charged<'r>(
        &self,
        task: &impl Target,
        block: u64,
        cap: usize,
        rows: &'r mut Vec<Draw>,
    ) -> Result<&'r [Draw]> {
        self.charged_from(task, block, cap, 0, rows)
    }

    fn charged_from<'r>(
        &self,
        task: &impl Target,
        block: u64,
        cap: usize,
        start: usize,
        rows: &'r mut Vec<Draw>,
    ) -> Result<&'r [Draw]> {
        let reserve = self.reserve();
        let mut remaining = cap as u64;
        let mut n = 0;
        while let Some(order) = charge_round(&mut remaining, reserve) {
            if n == rows.len() {
                rows.push(self.draw(task, validation_seed(block, start + n))?);
            }
            let cost = rows.get(n).ok_or("missing round")?.paid.steps;
            settle_round(order, cost)?;
            n += 1;
        }
        let charged = rows.get(..n).ok_or("short panel")?;
        let paid = charged.iter().map(|r| r.paid.steps).sum::<usize>();
        assert_eq!(cap, paid + remaining as usize);
        assert!(reserve == 0 || cap - paid < reserve);
        Ok(charged)
    }

    fn measure(
        &self,
        task: &impl Target,
        block: u64,
        cap: usize,
        rows: &mut Vec<Draw>,
    ) -> Result<String> {
        let size = self.legal().into_iter().filter(|on| *on).count();
        let reserve = self.reserve();
        let fixed = cap.checked_div(reserve).unwrap_or(0);
        let charged = self.charged(task, block, cap, rows)?;
        let n = charged.len();
        let mut m = 0;
        let mut old = cap;
        for row in charged {
            if old < reserve {
                break;
            }
            old = old.checked_sub(row.separate.steps).ok_or("over budget")?;
            m += 1;
        }
        assert!(reserve == 0 || old < reserve);
        let prior = charged.get(..m).ok_or("missing paid prefix")?;
        let unconditional = prior.get(..fixed).ok_or("short fixed panel")?;
        let spent = |rows: &[Draw]| rows.iter().map(|r| r.paid.steps).sum::<usize>();
        let decisions = |rows: &[Draw]| rows.iter().map(|r| r.paid.decisions).sum::<usize>();
        let separate = |rows: &[Draw]| rows.iter().map(|r| r.separate.steps).sum::<usize>();
        let calls = |rows: &[Draw]| rows.iter().map(|r| r.separate.decisions).sum::<usize>();
        Ok(format!(
            "{cap},{size},{fixed},{},{m},{},{},{},{},{},{n},{},{},{},{},{}",
            self.pick(unconditional)?,
            self.pick(prior)?,
            separate(prior),
            calls(prior),
            spent(prior),
            decisions(prior),
            self.pick(charged)?,
            spent(charged),
            decisions(charged),
            separate(charged),
            calls(charged)
        ))
    }
}

pub(in super::super) fn trial(
    name: &str,
    block: u64,
    task: &impl Target,
    model: &Mdp,
    project: fn(View) -> View,
    paths: &[Demonstration<usize>],
) -> Result<()> {
    let menu = Menu::fit(paths)?;
    let route = distinct(&menu, paths)?;
    let pair = route
        .as_ref()
        .map(|r| Combined::new(&menu.o, r))
        .transpose()?;
    let mut data = Vec::new();
    for expanded in [false, true] {
        if expanded && pair.is_none() {
            continue;
        }
        let test = Test {
            menu: &menu,
            pair: pair.clone(),
            expanded,
        };
        let mut rows = Vec::new();
        for cap in CAPS {
            let readout = test.measure(task, block, cap, &mut rows)?;
            data.push((if expanded { "h" } else { "c" }, readout));
        }
    }
    let fit = exact(&menu, route.as_ref(), model, project)?;
    for (group, row) in data {
        println!("{name},{block},{fit},{group},{row}");
    }
    Ok(())
}

// Only consult the model after freezing every choice for this fit.
fn exact(
    menu: &Menu,
    route: Option<&Skills<usize>>,
    model: &Mdp,
    project: fn(View) -> View,
) -> Result<String> {
    let audit = oracle::Audit::new(model.clone(), project);
    let k = route.unwrap_or(&menu.k);
    let uniform = audit.value(None)?;
    let first = audit.value(Some(&menu.o))?;
    let second = audit.value(Some(&menu.k))?;
    let ok = audit.prioritized(&[&menu.o, k])?;
    let ko = audit.prioritized(&[k, &menu.o])?;
    let a = labels(&menu.o, model.states())?;
    let b = labels(&menu.k, model.states())?;
    Ok(format!("{a},{b},{uniform},{first},{second},{ok},{ko}"))
}

fn panel(range: RangeInclusive<u64>) -> Result<()> {
    println!(
        "\ntask,block,o,k,u_j,o_j,k_j,ok_j,ko_j,menu,cap,size,fixed,fixed_pick,original,original_pick,steps,decisions,matched_steps,matched_decisions,extra,extra_pick,spent,calls,logical,logical_calls"
    );
    run(range, Study::Forks)
}

#[test]
#[ignore = "protocol smoke"]
fn smoke() -> Result<()> {
    panel(998..=998)
}

#[test]
#[ignore = "first held-out panel"]
fn first() -> Result<()> {
    panel(1129..=1192)
}

#[test]
#[ignore = "second held-out panel"]
fn second() -> Result<()> {
    panel(1193..=1256)
}
