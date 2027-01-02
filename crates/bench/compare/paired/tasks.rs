//! Use the same frozen controllers in the label checks and the timed runs.
use super::Run;
use arbolearn::{
    rl::{
        Decision, Discrete, Policy,
        control::{EpsilonGreedy, QTable},
    },
    rng::Rng,
    sampled::{Tree, TreeConfig, Widening},
};
use arbolearn_envs::{Acrobot, CartPole, FrozenLake, Pendulum, Task};
use std::convert::Infallible;

fn lake() -> super::Result<QTable<usize, usize>> {
    let mut runner = FrozenLake::default().runner(180_000_000);
    let mut table = QTable::default();
    let explore = EpsilonGreedy::new(0.25)?;
    for _ in 0..150_000 {
        let row = runner.step(&mut table.policy(explore))?;
        table.q_learning(&row, 0.12, 0.97)?;
    }
    Ok(table)
}

fn pole(gain: f32) -> impl Policy<Discrete<[f32; 4], usize>, Action = usize, Error = Infallible> {
    move |obs: &Discrete<[f32; 4], usize>, _: &mut Rng| {
        let [_, _, angle, rate] = obs.state;
        Ok::<_, Infallible>(Decision::new(usize::from(angle + gain * rate > 0.)))
    }
}

// The treated controller consumes a random word at every step, including
// the prefix on which it agrees with the unmodified controller.
struct Swing {
    pulse: Option<usize>,
    elapsed: usize,
}

impl Swing {
    fn new(pulse: Option<usize>) -> Self {
        Self {
            pulse,
            elapsed: usize::MAX,
        }
    }
}

impl Policy<Discrete<[f32; 6], usize>> for Swing {
    type Action = usize;
    type Info = ();
    type Error = Infallible;

    fn reset(&mut self) {
        self.elapsed = 0;
    }

    fn act(
        &mut self,
        obs: &Discrete<[f32; 6], usize>,
        rng: &mut Rng,
    ) -> Result<Decision<usize>, Infallible> {
        assert_ne!(self.elapsed, usize::MAX);
        let [.., rate] = obs.state;
        let mut action = if rate < 0. { 0 } else { 2 };
        if let Some(at) = self.pulse {
            let shift = 1 + (rng.next_u64() >> 63) as usize;
            if self.elapsed == at {
                action = (action + shift) % 3;
            }
        }
        self.elapsed += 1;
        Ok(Decision::new(action))
    }
}

fn search(
    simulations: u32,
) -> impl Policy<[f32; 3], Action = [f32; 1], Error = Box<dyn std::error::Error>> {
    move |obs: &[f32; 3], rng: &mut Rng| -> super::Result<_> {
        let config = TreeConfig {
            simulations,
            max_depth: 6,
            outcomes: Widening::ONE,
            ..TreeConfig::default()
        };
        let mut tree = Tree::new(*obs, config, rng.next_u64())?;
        while let Some(req) = tree.request(|_, rng| [4. * rng.open01() as f32 - 2.])? {
            let step = Pendulum::predict(*req.state, req.action)?;
            tree.resolve(step.backup(0.99), 0., Some(step.observation))?;
        }
        assert_eq!(tree.completed(), simulations);
        let best = tree
            .outcome()
            .and_then(|root| root.best())
            .ok_or("no recommendation")?;
        Ok(Decision::new(best))
    }
}

pub(super) fn run(run: Run) -> super::Result<()> {
    let table = lake()?;
    for (variant, eps) in [("same", 0.), ("eps_02", 0.02), ("eps_80", 0.8)] {
        run.compare(
            "lake_q",
            variant,
            181_000_000,
            FrozenLake::default(),
            [
                table.policy(EpsilonGreedy::GREEDY),
                table.policy(EpsilonGreedy::new(eps)?),
            ],
        )?;
    }
    for (variant, gain) in [("same", 0.2), ("gain_10", 0.1), ("opposite_rate", -0.2)] {
        run.compare(
            "cartpole",
            variant,
            182_000_000,
            CartPole::default(),
            [pole(0.2), pole(gain)],
        )?;
    }
    for (variant, pulse) in [("same", None), ("pulse_40", Some(40)), ("pulse_0", Some(0))] {
        run.compare(
            "acrobot",
            variant,
            183_000_000,
            Acrobot::default(),
            [Swing::new(None), Swing::new(pulse)],
        )?;
    }
    for (variant, budget) in [("same", 12), ("visits_13", 13), ("visits_24", 24)] {
        run.compare(
            "pendulum_uct",
            variant,
            184_000_000,
            Pendulum::default(),
            [search(12), search(budget)],
        )?;
    }
    Ok(())
}
