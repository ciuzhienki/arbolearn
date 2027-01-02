use super::Case;
use arbolearn::{
    rl::{Decision, Env, EpisodeStart, Policy, Step},
    rng::Rng,
    utility::Continuation,
};
use std::{cell::Cell, fmt::Debug, mem};

pub(super) const HEADER: &str = "task,variant,seed,row,limit,swapped,left_reward,right_reward,left_steps,right_steps,left_end,right_end,common_steps,env_steps,env_resets,env_clones,rng_split_prefix";

#[derive(Default)]
struct Counters {
    resets: Cell<usize>,
    steps: Cell<usize>,
    clones: Cell<usize>,
}

// A clone shares counters only, never the simulated state.
struct Measured<'a, E>(E, &'a Counters);
impl<E: Clone> Clone for Measured<'_, E> {
    fn clone(&self) -> Self {
        self.1.clones.set(self.1.clones.get() + 1);
        Self(self.0.clone(), self.1)
    }
}
impl<E: Env<Reward = f64>> Env for Measured<'_, E> {
    type Observation = E::Observation;
    type Action = E::Action;
    type Reward = f64;
    type Error = E::Error;
    fn reset(&mut self, rng: &mut Rng) -> Result<Self::Observation, Self::Error> {
        self.1.resets.set(self.1.resets.get() + 1);
        self.0.reset(rng)
    }
    fn step(
        &mut self,
        a: &Self::Action,
        rng: &mut Rng,
    ) -> Result<Step<Self::Observation>, Self::Error> {
        self.1.steps.set(self.1.steps.get() + 1);
        self.0.step(a, rng)
    }
    fn step_reward_sum(&self) -> Option<Continuation<f64>> {
        self.0.step_reward_sum()
    }
}

#[derive(Debug, PartialEq)]
struct Call<O, A> {
    observation: O,
    action: A,
    before: [u64; 4],
    after: [u64; 4],
}

// Deliberately non-Clone to check the public policy bound.
struct Trace<P, O, A> {
    policy: P,
    calls: Vec<Call<O, A>>,
    resets: usize,
}
impl<P, O, A> Trace<P, O, A> {
    fn new(policy: P) -> Self {
        Self {
            policy,
            calls: Vec::new(),
            resets: 0,
        }
    }
    fn finish(&mut self, steps: usize) -> Vec<Call<O, A>> {
        assert_eq!(mem::take(&mut self.resets), 1);
        assert_eq!(self.calls.len(), steps);
        mem::take(&mut self.calls)
    }
}
impl<P, O: Clone, A: Clone> Policy<O> for Trace<P, O, A>
where
    P: Policy<O, Action = A>,
{
    type Action = A;
    type Error = P::Error;
    type Info = P::Info;
    fn reset(&mut self) {
        self.resets += 1;
        self.policy.reset()
    }
    fn act(&mut self, o: &O, rng: &mut Rng) -> Result<Decision<A, P::Info>, P::Error> {
        let before = rng.state();
        let decision = self.policy.act(o, rng)?;
        self.calls.push(Call {
            observation: o.clone(),
            action: decision.action.clone(),
            before,
            after: rng.state(),
        });
        Ok(decision)
    }
}

pub(super) fn check<E, P>(case: Case, env: E, policies: [P; 2]) -> super::Result<()>
where
    E: Env<Reward = f64> + Clone,
    E::Observation: Clone + PartialEq + Debug,
    E::Action: Clone + PartialEq + Debug,
    E::Error: Debug + 'static,
    P: Policy<E::Observation, Action = E::Action>,
    P::Error: Debug + 'static,
{
    let Case {
        task,
        variant,
        seed,
        limit,
    } = case;
    let [mut left, mut right] = policies.map(Trace::<P, E::Observation, E::Action>::new);
    // The final starts probe limits around the controlled action change.
    let limits = std::iter::repeat_n(limit, 128).chain([1, 2, 39, 40, 41]);
    for (row, (start, max)) in EpisodeStart::sequence(seed).zip(limits).enumerate() {
        let lhs = start.evaluate(env.clone(), &mut left, max)?;
        let rhs = start.evaluate(env.clone(), &mut right, max)?;
        let a = left.finish(lhs.steps);
        let b = right.finish(rhs.steps);
        let shared = a.iter().zip(&b).take_while(|(x, y)| x.action == y.action);
        let prefix = shared.clone().count();
        let rng_split = shared.filter(|(x, y)| x.after != y.after).count();

        let counters = Counters::default();
        let measured = Measured(env.clone(), &counters);
        let swapped = row % 2 == 1;
        let result = if swapped {
            start.paired(measured, &mut right, &mut left, max)?
        } else {
            start.paired(measured, &mut left, &mut right, max)?
        };
        let mut got = result.episodes;
        if swapped {
            got.reverse()
        }
        assert_eq!(got, [lhs, rhs], "{task} {variant} {row}");
        assert_eq!(
            got.map(|x| x.reward.to_bits()),
            [lhs.reward.to_bits(), rhs.reward.to_bits()]
        );
        assert_eq!(left.finish(lhs.steps), a, "left {task} {variant} {row}");
        assert_eq!(right.finish(rhs.steps), b, "right {task} {variant} {row}");
        assert_eq!(result.common_steps, prefix, "prefix {task} {variant} {row}");
        assert_eq!(counters.steps.get(), a.len() + b.len() - prefix);
        assert_eq!(counters.resets.get(), 1);
        assert_eq!(
            counters.clones.get(),
            usize::from(prefix < a.len().max(b.len()))
        );
        match variant {
            "same" => assert_eq!((a.len(), b.len()), (prefix, prefix)),
            "pulse_40" => assert_eq!((prefix, rng_split), (a.len().min(40), prefix)),
            "pulse_0" => assert_eq!(prefix, 0),
            _ => {}
        }
        println!(
            "{task},{variant},{seed},{row},{max},{swapped},{},{},{},{},{:?},{:?},{prefix},{},{},{},{rng_split}",
            lhs.reward,
            rhs.reward,
            lhs.steps,
            rhs.steps,
            lhs.end,
            rhs.end,
            counters.steps.get(),
            counters.resets.get(),
            counters.clones.get()
        );
    }
    Ok(())
}
