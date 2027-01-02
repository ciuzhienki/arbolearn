//! Compare different sources of additional labels at the same visit and update budgets.

use super::*;
use arbolearn::rl::{PerLane, collect_batch_with};

const LANES: usize = 8;
const HALF: usize = TRAIN / 2;
const ROUNDS: usize = 8;

struct Pool {
    transitions: Vec<Row>,
    actions: Vec<usize>,
    work: Value,
}

impl Pool {
    fn examples(&self, encode: Encoder) -> Result<Vec<Example>> {
        encode.examples(&self.transitions, &self.actions)
    }
}

struct Data<'a> {
    initial: &'a Pool,
    random: &'a Pool,
    teacher: &'a Pool,
    check: &'a Pool,
}

impl<E: Control> Block<E> {
    fn collect_lanes<P>(&self, policy: &mut P, seed: u64, n: usize) -> Result<Vec<Row>>
    where
        P: BatchPolicy<Frame, Action = usize, Error: std::fmt::Debug + 'static>,
    {
        if n == 0 || !n.is_multiple_of(LANES) {
            return Err("incomplete lanes".into());
        }
        let mut rng = Rng::new(seed);
        let limit = NonZeroUsize::new(self.task.limit()).ok_or("empty task")?;
        let mut runners = (0..LANES)
            .map(|_| Runner::new(self.env.clone(), rng.next_u64()).with_time_limit(limit))
            .collect::<Vec<_>>();
        let mut trajectories = Vec::new();
        collect_batch_with(
            &mut runners,
            policy,
            n / LANES,
            &mut trajectories,
            |_, _| (),
        )?;
        let rows: Vec<_> = trajectories.into_iter().flatten().collect();
        if rows.len() != n {
            return Err("short collection".into());
        }
        Ok(rows)
    }

    fn label(&self, transitions: Vec<Row>, seed: u64) -> Result<Pool> {
        let targets = self.task.targets(&transitions, seed, false)?;
        Ok(Pool {
            transitions,
            actions: targets.actions,
            work: targets.summary,
        })
    }

    fn random(&self, seed: u64, n: usize, labels: u64) -> Result<Pool> {
        let task = self.task;
        let mut policy = PerLane::new(move |_| move |s: &Frame, r: &mut Rng| task.uniform(s, r));
        self.label(self.collect_lanes(&mut policy, seed, n)?, labels)
    }

    fn expert(&self) -> Result<Pool> {
        let task = self.task;
        let mut planner = task.teacher()?;
        let search = planner.recurrent().with_horizon(teacher::horizon());
        let mut policy = MappedPolicy::new(search, move |f: &Frame| Ok::<_, ()>(task.menu(*f)));
        let transitions = self.collect_lanes(&mut policy, self.seed + 4, HALF)?;
        let actions = transitions.iter().map(|t| t.action).collect();
        Ok(Pool {
            transitions,
            actions,
            work: teacher::work(planner.evaluator.counts()),
        })
    }

    fn student(&self, device: &Device, view: View, data: &Data<'_>) -> Result<Value> {
        let s = self.seed;
        let c = self.task.width();
        let mut net = Supervised::new(
            Mlp::new(4, HIDDEN, c, device, s + 2)?,
            device,
            CrossEntropy,
            RATE,
        )?;
        let encode = Encoder::fit(view, &data.initial.transitions)?;
        let mut train = Arm::Policy.targets(&data.initial.examples(encode)?, c, 0)?;
        let first = optimize(&mut net, &train, s + 3, ROUNDS, |_, _, _| Ok(()))?;
        let checkpoint = net.checkpoint()?;
        let mut pilot = actor(&net, encode, self.task)?;
        let on_policy = self.label(self.collect_lanes(&mut pilot, s + 4, HALF)?, s + 5)?;
        let probe = self.label(self.collect_lanes(&mut pilot, s + 8, DIAGNOSTIC)?, s + 10)?;
        let sampled = probe.examples(encode)?;
        let uniform = data.check.examples(encode)?;
        let assess = |net: &Supervised<Mlp>| -> Result<Value> {
            Ok(json!({
                "random":Arm::Policy.check(net,c,&uniform)?,
                "pilot":Arm::Policy.check(net,c,&sampled)?,
                "score":self.deploy(net,encode,s+11)?,
            }))
        };
        let before = assess(&net)?;
        let mut arms = Vec::new();
        for (name, pool) in [
            ("Uniform", data.random),
            ("Student", &on_policy),
            ("Teacher", data.teacher),
        ] {
            net.restore(&checkpoint)?;
            train.truncate(HALF);
            train.extend(Arm::Policy.targets(&pool.examples(encode)?, c, 0)?);
            if train.len() != TRAIN {
                return Err("wrong aggregate".into());
            }
            let added = optimize(&mut net, &train, s + 6, ROUNDS, |_, _, _| Ok(()))?;
            arms.push(json!({"arm":name,"updates":first+added,"report":assess(&net)?}));
        }
        Ok(json!({
            "view":format!("{view:?}"),"initial":before,
            "student_labels":on_policy.work,"diagnostic_labels":probe.work,
            "arms":arms
        }))
    }

    pub(crate) fn collection(&self, device: &Device) -> Result<Value> {
        let s = self.seed;
        let first = self.random(s, HALF, s + 1)?;
        let random = self.random(s + 4, HALF, s + 5)?;
        let teacher = self.expert()?;
        let check = self.random(s + 7, DIAGNOSTIC, s + 9)?;
        let data = Data {
            initial: &first,
            random: &random,
            teacher: &teacher,
            check: &check,
        };
        let mut students = Vec::new();
        for view in [View::Position, View::History, View::Full] {
            students.push(self.student(device, view, &data)?);
        }
        Ok(json!({
            "task":format!("{:?}",self.task),"seed":s,
            "initial_labels":first.work,"uniform_labels":random.work,
            "teacher_labels":teacher.work,"diagnostic_labels":check.work,
            "teacher":self.reference(s+11)?,"students":students
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lane_starts_are_shared_and_relabeling_keeps_the_student_actions() -> Result<()> {
        let panel = Block {
            task: Task::Cart,
            env: cart(),
            seed: 112,
        };
        let mut flat =
            PerLane::new(|_| |_: &Frame, _: &mut Rng| Ok::<_, ()>(Decision::new(0usize)));
        let mut other =
            PerLane::new(|_| |_: &Frame, _: &mut Rng| Ok::<_, ()>(Decision::new(1usize)));
        assert!(panel.collect_lanes(&mut flat, 33, LANES - 1).is_err());
        let first = panel.collect_lanes(&mut flat, 33, LANES * 3)?;
        let next = panel.collect_lanes(&mut other, 33, LANES * 3)?;
        let labeled = panel.label(first, 34)?;
        for (left, right) in labeled
            .transitions
            .chunks_exact(3)
            .zip(next.chunks_exact(3))
        {
            let begin = left.first().ok_or("missing start")?;
            let paired = right.first().ok_or("missing pair")?;
            assert_eq!(begin.observation.delta, [0.; 2]);
            assert_eq!(begin.observation.position, paired.observation.position);
            assert_eq!(begin.observation.velocity, paired.observation.velocity);
            assert_ne!(
                begin.next.observation.velocity,
                paired.next.observation.velocity
            );
            assert!(left.iter().all(|row| row.action == 0));
            assert!(right.iter().all(|row| row.action == 1));
            for part in left.windows(2) {
                let [a, b] = part else {
                    return Err("bad lane".into());
                };
                assert_eq!(a.next.observation.position, b.observation.position);
            }
        }
        assert!(labeled.actions.contains(&1));
        Ok(())
    }

    #[test]
    fn optimizer_restart_preserves_the_next_shuffle_and_update() -> Result<()> {
        let device = default_device();
        let panel = Block {
            task: Task::Pendulum,
            env: swing(),
            seed: 116,
        };
        let first = panel.random(15, LANES * 3, 16)?;
        let encode = Encoder::fit(View::Position, &first.transitions)?;
        let data = Arm::Policy.targets(&first.examples(encode)?, 3, 0)?;
        let mut net = Supervised::new(
            Mlp::new(4, HIDDEN, 3, &device, 63)?,
            &device,
            CrossEntropy,
            RATE,
        )?;
        let steps = optimize(&mut net, &data, 49, 2, |_, _, _| Ok(()))?;
        assert_eq!(steps, 2);
        let start = net.checkpoint()?;
        let continuation = |net: &mut Supervised<Mlp>| -> Result<MlpWeights> {
            optimize(net, &data, 50, 3, |_, _, _| Ok(()))?;
            Ok(net.model().export()?)
        };
        let first = continuation(&mut net)?;
        net.restore(&start)?;
        assert_eq!(continuation(&mut net)?, first);
        Ok(())
    }
}
