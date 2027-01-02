//! Compare EpisodeStart::paired with two ordinary evaluations.
//! Run audit for exact traces and time for uninstrumented, paired blocks.
mod audit;
mod tasks;
mod timing;

use arbolearn::rl::Policy;
use arbolearn_envs::Task;
use std::fmt::Debug;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Clone, Copy)]
enum Run {
    Audit,
    Time,
}

struct Case {
    task: &'static str,
    variant: &'static str,
    seed: u64,
    limit: usize,
}

impl Run {
    fn compare<E, P>(
        self,
        task: &'static str,
        variant: &'static str,
        seed: u64,
        env: E,
        policies: [P; 2],
    ) -> Result<()>
    where
        E: Task + Clone,
        E::Observation: Clone + PartialEq + Debug,
        E::Action: Clone + PartialEq + Debug,
        E::Error: Debug + 'static,
        P: Policy<E::Observation, Action = E::Action>,
        P::Error: Debug + 'static,
    {
        let limit = env.spec().max_steps.ok_or("missing task limit")?.get();
        let case = Case {
            task,
            variant,
            seed,
            limit,
        };
        match self {
            Self::Audit => audit::check(case, env, policies),
            Self::Time => timing::measure(case, env, policies),
        }
    }
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (run, header) = match (args.next().as_deref(), args.next()) {
        (Some("audit"), None) => (Run::Audit, audit::HEADER),
        (Some("time"), None) => (Run::Time, timing::HEADER),
        _ => return Err("expected audit or time".into()),
    };
    println!("{header}");
    tasks::run(run)
}
