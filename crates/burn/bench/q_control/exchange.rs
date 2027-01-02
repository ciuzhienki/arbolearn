//! Replay an independent partner's copy schedule on the same training data.
//! Within a pair, this preserves the exact multiset of target ages at every step.
use super::*;
use arbolearn_burn::dqn::plan::CpuRun;
use serde::Serialize;

const STEPS: usize = 1344;
const WINDOW: usize = 112;
const FIRST: usize = 448;
const PROBE: usize = 7;

enum Clock<'a> {
    Stable,
    Partner(&'a [usize]),
    Fixed(usize),
}

#[derive(Serialize, PartialEq, Debug)]
struct Arm {
    copies: Vec<usize>,
    unstable: Vec<usize>,
    scores: Vec<(usize, f64, Vec<f64>)>,
}

struct Trace {
    features: Vec<f32>,
    menus: Vec<Vec<usize>>,
    width: usize,
}

type Choice = (usize, f64);

fn choice(row: &[f64]) -> Choice {
    let (mut top, mut gap) = (0, f64::INFINITY);
    for (i, &q) in row.iter().enumerate().skip(1) {
        if q > row[top] {
            gap = q - row[top];
            top = i;
        } else {
            gap = gap.min(row[top] - q);
        }
    }
    (top, gap)
}

impl Trace {
    fn new(data: &Problem) -> Self {
        Self {
            features: data
                .live
                .iter()
                .flat_map(|&s| data.features[s].iter().copied())
                .collect(),
            menus: data.live.iter().map(|&s| data.legal[s].clone()).collect(),
            width: data.output_width(),
        }
    }

    fn probe(&self, run: &mut CpuRun<'_>) -> Result<(Vec<Choice>, Vec<f64>)> {
        let dense = run.predict(&self.features)?;
        let mut policies = Vec::with_capacity(self.menus.len());
        let mut scores = Vec::with_capacity(dense.len());
        for (menu, q) in self.menus.iter().zip(dense.chunks_exact(self.width)) {
            let first = scores.len();
            scores.extend(menu.iter().map(|&a| f64::from(q[a])));
            policies.push(choice(&scores[first..]));
        }
        assert_eq!(policies.len(), self.menus.len());
        Ok((policies, scores))
    }

    fn fit(&self, plan: &DecisionPlan<'_>, initial: &MlpWeights, clock: Clock<'_>) -> Result<Arm> {
        let mut run = plan.start(initial, DecisionLoss::Huber)?;
        let (mut before, _) = self.probe(&mut run)?;
        let mut arm = Arm {
            copies: vec![],
            unstable: vec![],
            scores: vec![],
        };
        let mut raw = [0.; WINDOW];
        while let Some(loss) = run.advance()? {
            let t = run.completed();
            raw[(t - 1) % WINDOW] = f64::from(loss.huber);
            if !t.is_multiple_of(PROBE) {
                continue;
            }
            let (now, values) = self.probe(&mut run)?;
            let count = before
                .iter()
                .zip(&now)
                .filter(|((i, g), (j, h))| i != j || (g.is_finite() && 2. * h <= *g))
                .count();
            arm.unstable.push(count);
            let age = t - arm.copies.last().copied().unwrap_or_default();
            let copy = match clock {
                Clock::Stable => age >= 28 || (age >= 14 && 3 * count <= now.len()),
                Clock::Partner(times) => times.binary_search(&t).is_ok(),
                Clock::Fixed(n) => t.is_multiple_of(n),
            };
            if copy {
                run.sync();
                arm.copies.push(t);
            }
            if t >= FIRST && t.is_multiple_of(WINDOW) {
                arm.scores
                    .push((t, raw.iter().sum::<f64>() / WINDOW as f64, values));
            }
            before = now;
        }
        assert_eq!(arm.unstable.len(), run.completed() / PROBE);
        Ok(arm)
    }
}

struct Learner {
    data: Problem,
    plan: Box<Plan>,
    trace: Trace,
    initial: MlpWeights,
    model: u64,
}

impl Learner {
    fn new(task: Task, batch: usize, seed: u64, model: u64, steps: usize) -> Result<Self> {
        let data = Problem::new(Spec {
            task,
            batch,
            seed,
            steps,
            hidden: 127,
            sync: 14,
            engine: Engine::Schedule,
            ..Spec::default()
        })?;
        let Prepared::Schedule(plan, initial) = Student::with_seed(&data, model)?.prepared else {
            return Err("missing CPU replay".into());
        };
        let trace = Trace::new(&data);
        Ok(Self {
            data,
            plan,
            trace,
            initial,
            model,
        })
    }

    fn block(&self, plan: &DecisionPlan<'_>, own: &Arm, other: &Arm) -> Result<Value> {
        let run = |clock| self.trace.fit(plan, &self.initial, clock);
        let swap = run(Clock::Partner(&other.copies))?;
        assert_eq!(swap.copies, other.copies);
        let short = run(Clock::Fixed(14))?;
        let long = run(Clock::Fixed(28))?;
        for arm in [own, &swap, &short, &long] {
            assert_eq!(arm.scores.len(), 9);
            assert_eq!(arm.unstable[..2], own.unstable[..2]);
        }
        Ok(
            json!({"spec":self.data.spec,"model_seed":self.model,"legal":self.data.legal,
            "arms":{"stable":own,"swap":swap,"14":short,"28":long}}),
        )
    }
}

#[test]
fn prescribed_clock_reproduces_every_readout_on_its_own_fit() -> Result<()> {
    let a = Learner::new(Task::Lake, 44, 37, 103, FIRST + WINDOW)?;
    let plan = a.plan.decisions()?;
    let own = a.trace.fit(&plan, &a.initial, Clock::Stable)?;
    assert_eq!(own.scores.len(), 2);
    assert_eq!(
        own,
        a.trace
            .fit(&plan, &a.initial, Clock::Partner(&own.copies))?
    );
    assert_eq!(choice(&[3., 3., 2.]), (0, 0.));
    assert_eq!(choice(&[3., 5., 9., 2., 7.]), (2, 2.));
    assert_eq!(choice(&[1.]), (0, f64::INFINITY));
    Ok(())
}

#[test]
#[ignore = "exchange stable copy times within a block of two independent seeds"]
fn collect() -> Result<()> {
    let read = |key, default: u64| -> Result<u64> {
        Ok(std::env::var(key)
            .unwrap_or_else(|_| default.to_string())
            .parse()?)
    };
    let seeds = [
        (
            read("ARBOLEARN_REPLAY", 3_577_001)?,
            read("ARBOLEARN_INITIAL", 3_687_001)?,
        ),
        (
            read("ARBOLEARN_PEER_REPLAY", 3_577_002)?,
            read("ARBOLEARN_PEER_INITIAL", 3_687_002)?,
        ),
    ];
    println!();
    for (task, batch) in [(Task::Cliff, 148), (Task::Lake, 44), (Task::Inventory, 55)] {
        let [left, right] = seeds.map(|(r, m)| Learner::new(task, batch, r, m, STEPS));
        let (left, right) = (left?, right?);
        let (a, b) = (left.plan.decisions()?, right.plan.decisions()?);
        let x = left.trace.fit(&a, &left.initial, Clock::Stable)?;
        let y = right.trace.fit(&b, &right.initial, Clock::Stable)?;
        println!(
            "exchange,[{},{}]",
            left.block(&a, &x, &y)?,
            right.block(&b, &y, &x)?
        );
    }
    Ok(())
}
