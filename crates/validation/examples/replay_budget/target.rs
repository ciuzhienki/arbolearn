//! Check the online critic against the old snapshot on newly arrived rows,
//! before this replay trigger makes any of those rows available to learning.

use super::{
    ALIGNED, Audit, Collection, GAMMA, Learner, Mdp, Obs, RATE, ReplayConfig, ReplayRule,
    ReplayTrainer, Result, Row, Rule, Schedule, Table, run_with_rate, tasks,
};
use arbolearn::{
    rl::{End, Replay, Step, control::ValuePolicy, mdp::Branch, returns::bootstrap_returns},
    rng::Rng,
    utility::{Backup, Continuation},
};
use arbolearn_envs::FrozenLake;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Arm {
    Batch,
    Window,
    Frozen,
    Fresh,
    Swap,
    Even,
}

#[derive(Default)]
struct Evidence {
    labels: usize,
    live: usize,
    ties: usize,
}

impl Evidence {
    // Same action and same one-step reference for both predictions.
    // The common teacher selects with online scores and evaluates with
    // the old target. No true model or future replay labels enter this test.
    fn improves<'a>(
        &mut self,
        online: &Table,
        old: &Table,
        fresh: impl Iterator<Item = &'a Row>,
    ) -> Result<bool> {
        let pairs = fresh
            .filter_map(|row| {
                let obs = &row.observation;
                let a = old.value(&obs.state, &row.action);
                let b = online.value(&obs.state, &row.action);
                // Equal predictions cancel whatever the observed outcome.
                (a != b).then_some((&row.next, a, b))
            })
            .collect::<Vec<_>>();
        let mut teacher = ValuePolicy::new(online, Rule::GREEDY).with_critic(old);
        let labels = bootstrap_returns(
            pairs.iter().map(|&(step, _, _)| step),
            &mut teacher,
            GAMMA,
            0,
            None,
        )?;
        let mut total = Continuation::new(0.);
        let mut live = 0;
        for (&(step, a, b), y) in pairs.iter().zip(labels) {
            // (y-a)^2 - (y-b)^2. The toy tasks have bounded rewards.
            let reward = (b - a) * ((y - a) + (y - b));
            total = total.prepend(Backup {
                reward,
                discount: 1.,
            });
            live += usize::from(step.continuation() > 0.);
        }
        let gain = total.value();
        if !gain.is_finite() {
            return Err("nonfinite paired error".into());
        }
        self.labels += pairs.len();
        self.live += live;
        self.ties += usize::from(gain == 0.);
        Ok(gain > 0.)
    }
}

struct Clock<'a> {
    arm: Arm,
    other: &'a [bool],
    target: Table,
    windows: Vec<bool>,
    copies: usize,
    evidence: Evidence,
}

impl ReplayRule for Clock<'_> {
    fn begin(&mut self, online: &Table, replay: &Replay<Row>, fresh: usize) -> Result<()> {
        let start = replay
            .len()
            .checked_sub(fresh)
            .ok_or("fresh rows evicted")?;
        let copy = match self.arm {
            Arm::Frozen => false,
            // Never pay for an initial copy between identical empty tables.
            Arm::Batch | Arm::Window => !self.windows.is_empty(),
            Arm::Fresh => {
                self.evidence
                    .improves(online, &self.target, replay.iter().skip(start))?
            }
            Arm::Swap | Arm::Even => *self.other.get(self.windows.len()).ok_or("missing window")?,
        };
        if copy {
            self.target.clone_from(online);
            self.copies += 1;
        }
        self.windows.push(copy);
        Ok(())
    }

    fn batches(&mut self, table: &mut Table) -> Result<impl FnMut(&[&Row]) -> Result<usize>> {
        let mut first = true;
        Ok(move |batch: &[&Row]| {
            if self.arm == Arm::Batch && !first {
                self.target.clone_from(table);
                self.copies += 1;
            }
            let changes = table
                .learner(RATE, GAMMA, Rule::GREEDY)?
                .with_critic(&self.target)
                .update(batch)?;
            first = false;
            Ok(changes.len())
        })
    }
}

impl<'a> Clock<'a> {
    fn new(arm: Arm, other: &'a [bool]) -> Self {
        Self {
            arm,
            other,
            target: Table::default(),
            windows: Vec::new(),
            copies: 0,
            evidence: Evidence::default(),
        }
    }
}

fn train<'a>(
    model: &Mdp,
    mode: Collection,
    seed: u64,
    arm: Arm,
    other: &'a [bool],
) -> Result<(Audit, Clock<'a>)> {
    let mut clock = Clock::new(arm, other);
    let (mut source, replay_seed) = tasks::source(model, mode, seed)?;
    let (audit, _) = run_with_rate(
        Some(model),
        ALIGNED,
        Schedule::Budget,
        replay_seed,
        |table, i| source.next(table, i),
        &mut clock,
    )?;
    if clock.windows.len() != audit.drains
        || (matches!(arm, Arm::Swap | Arm::Even) && clock.windows != other)
    {
        return Err("wrong target clock".into());
    }
    Ok((audit, clock))
}

fn emit(task: &str, mode: Collection, seed: u64, audit: &Audit, clock: &Clock<'_>) -> Result<()> {
    let arm = clock.arm;
    let pattern: String = clock
        .windows
        .iter()
        .map(|&b| if b { '1' } else { '0' })
        .collect();
    let metrics = &clock.evidence;
    println!(
        "{task},{mode:?},{seed},{arm:?},{},{},{},{},{},{},{},{},{},{},{},{},{},{},{pattern}",
        audit.rows,
        audit.draws,
        audit.updates,
        audit.drains,
        clock.copies,
        metrics.labels,
        metrics.live,
        metrics.ties,
        audit.distinct,
        audit.positive,
        audit.reward_sum,
        audit.half_return,
        audit.final_return,
        tasks::encode(&audit.final_policy)?,
    );
    Ok(())
}

// Hindsight control. Spread this seed's realized Fresh copy count
// uniformly across eligible windows. Exclude the initial empty snapshot.
fn even_clock(windows: usize, copies: usize) -> Vec<bool> {
    let width = windows.saturating_sub(1);
    let mut clock = vec![false; windows];
    let mut debt = width / 2;
    for tick in clock.iter_mut().skip(1) {
        debt += copies;
        if debt >= width {
            debt -= width;
            *tick = true;
        }
    }
    clock
}

#[test]
#[ignore = "print paired target refresh ledgers with --nocapture"]
fn target_refresh_ledger() -> Result<()> {
    // Pair adjacent seeds. Replay each schedule on the other seed,
    // conserving the joint number and positions of copies in each pair.
    println!(
        "\ntask,mode,seed,arm,rows,draws,updates,windows,copies,labels,live,ties,distinct,positive,reward,half_return,final_return,policy,pattern"
    );
    for (task, model) in tasks::models()? {
        for mode in [Collection::Coverage, Collection::Online] {
            for base in (3_817_000..3_817_016).step_by(2) {
                let a = train(&model, mode, base, Arm::Fresh, &[])?;
                let b = train(&model, mode, base + 1, Arm::Fresh, &[])?;
                for (seed, (own, gate), other) in [(base, &a, &b.1), (base + 1, &b, &a.1)] {
                    emit(task, mode, seed, own, gate)?;
                    let even = even_clock(gate.windows.len(), gate.copies);
                    for arm in [Arm::Swap, Arm::Window, Arm::Batch, Arm::Frozen, Arm::Even] {
                        let schedule = if arm == Arm::Even {
                            &even
                        } else {
                            &other.windows
                        };
                        let (audit, clock) = train(&model, mode, seed, arm, schedule)?;
                        if arm == Arm::Even && gate.copies != clock.copies {
                            return Err("wrong copy count".into());
                        }
                        if (audit.distinct, audit.age) != (own.distinct, own.age)
                            || (mode == Collection::Coverage && audit.reward_sum != own.reward_sum)
                        {
                            return Err("control changed matched inputs".into());
                        }
                        emit(task, mode, seed, &audit, &clock)?;
                    }
                }
            }
        }
    }
    Ok(())
}

#[test]
fn even_keeps_the_same_count_with_half_a_copy_of_prefix_error() {
    for copies in 0..64 {
        let mask = even_clock(64, copies);
        assert_eq!(mask.first(), Some(&false));
        let mut actual = 0_usize;
        for (window, &copy) in mask.iter().enumerate() {
            actual += usize::from(copy);
            assert!((63 * actual).abs_diff(window * copies) <= 31);
        }
        assert_eq!(actual, copies);
    }
}

#[test]
fn fresh_scores_keep_greedy_ties_closed_edges_and_real_cuts() -> Result<()> {
    let mut online = Table::default();
    let mut old = Table::default();
    online.set(0, 0, 2.)?;
    old.set(1, 1, 4.)?;
    let mut row = Row {
        observation: Obs::new(0, [0]),
        action: 0,
        info: 0,
        next: Step::new(Obs::new(1, [0, 1]), 0.),
    };
    row.next.end = End::Truncated;
    let mut check = Evidence::default();
    // The old critic averages 0 and 4 over tied online maxima.
    // At y=1.94 the new estimate 2 wins. At y=0.97 the old 0 wins.
    assert!(check.improves(&online, &old, std::iter::once(&row))?);
    row.next.discount = 0.5;
    assert!(!check.improves(&online, &old, std::iter::once(&row))?);
    row.next = Step::terminal(Obs::new(2, []), 1.);
    assert!(!check.improves(&online, &old, std::iter::once(&row))?);
    assert_eq!((check.labels, check.live, check.ties), (3, 2, 1));
    row.next.end = End::Continuing;
    row.next.discount = 1.;
    assert!(
        check
            .improves(&online, &old, std::iter::once(&row))
            .is_err()
    );
    assert_eq!((check.labels, check.live, check.ties), (3, 2, 1));
    Ok(())
}

#[test]
fn reusing_a_clock_on_the_same_stream_reproduces_the_whole_audit() -> Result<()> {
    let task = FrozenLake::default().model()?;
    let mode = Collection::Online;
    let (a, fresh) = train(&task, mode, 3_819_000, Arm::Fresh, &[])?;
    let (b, swap) = train(&task, mode, 3_819_000, Arm::Swap, &fresh.windows)?;
    assert_eq!(a, b);
    assert_eq!(fresh.copies, swap.copies);
    assert_eq!(fresh.windows.first(), Some(&false));
    assert!(fresh.evidence.live <= fresh.evidence.labels);
    assert!(fresh.evidence.labels <= a.rows);
    for (arm, expected) in [
        (Arm::Batch, a.updates - 1),
        (Arm::Window, a.drains - 1),
        (Arm::Frozen, 0),
    ] {
        let (_, clock) = train(&task, mode, 3_819_000, arm, &[])?;
        assert_eq!(clock.copies, expected);
        assert_eq!(clock.evidence.labels, 0);
    }
    Ok(())
}

#[test]
fn unchanged_source_can_hide_a_new_successor_payoff() -> Result<()> {
    // From state zero, either stop or take one step toward a unit payoff.
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 2, 0.)], vec![Branch::new(1., 1, 0.)]],
            vec![vec![Branch::new(1., 2, 1.)], vec![]],
            vec![vec![], vec![]],
        ],
    )?;
    let config = ReplayConfig {
        capacity: 1,
        warmup: 1,
        every: 1,
        updates: 1,
        batch_size: 1,
    };
    for (arm, expected) in [(Arm::Fresh, 0.), (Arm::Window, 1.)] {
        let mut trainer = ReplayTrainer::new(config, 0)?;
        let mut audit = Audit::default();
        let mut table = Table::default();
        let mut clock = Clock::new(arm, &[]);
        let mut drawn = [false; 2];
        let mut rng = Rng::new(0);
        // Reverse order is deliberate. A singleton FIFO makes the two
        // draws deterministic and the second observation is genuinely new.
        for (info, (state, action)) in [(1, 0), (0, 1)].into_iter().enumerate() {
            trainer.push(Row {
                observation: Obs::new(state, model.legal(state).ok_or("missing state")?),
                action,
                info,
                next: model.sample(state, action, &mut rng)?,
            });
            audit.rows += 1;
            audit.drain(&mut trainer, &mut table, &mut drawn, 2, &mut clock)?;
        }
        assert_eq!(drawn, [true, true]);
        assert_eq!(table.value(&1, &0), RATE);
        assert_eq!(table.value(&0, &1), expected * RATE * (GAMMA * RATE));
        assert_eq!(tasks::score(&model, &table)?.0, expected);
        if arm == Arm::Fresh {
            assert_eq!(
                (clock.copies, clock.evidence.ties, clock.evidence.live),
                (0, 2, 0)
            );
        }
    }
    Ok(())
}
