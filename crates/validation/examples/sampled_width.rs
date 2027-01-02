//! Compare sampled root schedules with matched proposals. See docs/performance/budget/sampled-width.md.

use arbolearn::{
    rl::{
        Env, Step,
        linear::{
            Linear,
            regulator::{Feedback, Quadratic, Regulator},
        },
    },
    rng::{Rng, stratified_open01},
    sampled::{self, Finalists, Scenarios, Tree, TreeConfig, Widening},
};
use arbolearn_envs::Pendulum;
use std::num::NonZeroU32;

#[cfg(test)]
#[path = "sampled_width/tests.rs"]
mod tests;

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const START: u64 = 91_000_000;

#[derive(Clone, Copy, Debug, PartialEq)]
enum Mode {
    Uct,
    Auto,
    Fixed8,
}

#[derive(Clone, Copy)]
enum Proposals {
    Original,
    Iid,
    Stratified,
}

// The archived run uses open01 and index on the original streams. In the
// paired experiment both proposals use the same grid of 52-bit midpoints.
enum Draw<'a> {
    Stream(&'a mut Rng),
    Quantile(f64),
}

impl Draw<'_> {
    fn open01(self) -> f64 {
        match self {
            Self::Stream(rng) => rng.open01(),
            Self::Quantile(x) => x,
        }
    }
}

#[derive(Clone, Copy)]
struct Trial {
    seed: u64,
    budget: u32,
    mode: Mode,
    proposals: Proposals,
}

struct Read<A> {
    evidence: Finalists<A>,
    chosen: A,
    samples: u32,
    nonterminal: u32,
}

impl Trial {
    fn stream(self) -> u64 {
        self.seed ^ (1 << 61)
    }

    fn search<S: Copy, A: Copy>(
        self,
        (seed, state): (u64, S),
        depth: u32,
        gamma: f64,
        outcomes: Widening,
        propose: impl Fn(Draw<'_>) -> Option<A>,
        simulate: impl Fn(S, A, &mut Rng) -> Result<Step<S>>,
    ) -> Result<Read<A>> {
        let mut config = TreeConfig {
            simulations: self.budget,
            max_depth: depth,
            outcomes,
            ..Default::default()
        };
        config.schedule.scenarios = Scenarios::BySlot;
        if self.mode == Mode::Fixed8 {
            config.actions = Widening::Fixed(NonZeroU32::try_from(8_u32)?);
        }
        let mut tree = match self.mode {
            Mode::Uct => Tree::new((state, true), config, seed)?,
            _ => Tree::new_halving((state, true), config, seed, 2)?,
        };
        let mut nonterminal = 0;
        let base = seed ^ (1 << 63);
        let mut source = Rng::new(base);
        let key = [source.next_u64(), source.next_u64()];
        // Preserve the root prefix even if a different traversal consumes
        // the proposal stream at different interior nodes.
        while let Some(req) = tree.try_request(|&(_, root), slot, rng| {
            let draw = if !root {
                propose(Draw::Stream(rng))
            } else {
                let indexed = || Rng::new(base ^ ((slot as u64) << 32));
                match self.proposals {
                    Proposals::Original => propose(Draw::Stream(&mut indexed())),
                    Proposals::Iid => {
                        let word = indexed().next_u64();
                        let x = ((word >> 12) as f64 + 0.5) / (1_u64 << 52) as f64;
                        propose(Draw::Quantile(x))
                    }
                    Proposals::Stratified => propose(Draw::Quantile(stratified_open01(key, slot))),
                }
            };
            draw.ok_or(sampled::Error::NoActions)
        })? {
            let step = simulate(req.state.0, req.action, &mut Rng::new(req.seed))?;
            let edge = step.backup(gamma);
            nonterminal += u32::from(edge.discount > 0.);
            tree.resolve(edge, 0., Some((step.observation, false)))?;
        }
        let (evidence, chosen) = match self.mode {
            Mode::Uct => {
                let root = tree.outcome().ok_or("empty search")?;
                let action = root.best().ok_or("missing visit leader")?;
                (Finalists::from(root), action)
            }
            _ => {
                let result = tree.finalists().ok_or("empty search")?;
                let retained = result.retained();
                let best = retained
                    .best_mean_slot()
                    .and_then(|i| retained.policy.get(i));
                (result, best.ok_or("missing mean leader")?.action)
            }
        };
        assert_eq!(tree.completed(), self.budget);
        let samples = tree.samples();
        assert_eq!(samples, self.budget);
        Ok(Read {
            evidence,
            chosen,
            samples,
            nonterminal,
        })
    }

    fn report<A: Copy>(
        self,
        task: &str,
        read: Read<A>,
        regret: impl Fn(A) -> Result<f64>,
    ) -> Result<()> {
        let policy = &read.evidence.root().policy;
        let mut best = f64::INFINITY;
        for m in policy {
            best = best.min(regret(m.action)?);
        }
        let loss = regret(read.chosen)?;
        assert!(best <= loss);
        println!(
            "{task},{},{},{:?},{},{loss},{best},{},{}",
            self.seed,
            self.budget,
            self.mode,
            policy.len(),
            read.samples,
            read.nonterminal
        );
        Ok(())
    }

    // Same scalar problem as crates/bench/examples/dpw.rs. Zero-mean noise
    // adds a constant to expected cost, leaving first-action regret intact.
    fn quadratic(self, noisy: bool, oracle: &Feedback<1, 1>) -> Result<()> {
        let x = 2. * Rng::new(self.seed).open01() - 1.;
        let outcomes = if noisy { Widening::Sqrt } else { Widening::ONE };
        let read = self.search(
            (self.stream(), x),
            6,
            0.95,
            outcomes,
            |draw| Some(2. * draw.open01() - 1.),
            |s, a, rng| {
                let noise = if noisy {
                    (2. * rng.open01() - 1.) * 0.125
                } else {
                    0.
                };
                Ok(Step::new(0.5 * s + a + noise, -(s * s + 0.125 * a * a)))
            },
        )?;
        self.report(
            if noisy { "stochastic" } else { "deterministic" },
            read,
            |a| Ok(oracle.extra([x], [a])),
        )
    }

    // The eight rates from examples/budget/tasks.rs. A fresh Bernoulli
    // sample prices the full continuation as in budget/adaptation/rollouts.rs.
    fn contracts(self, rates: &[f64]) -> Result<Read<usize>> {
        self.search(
            (self.stream(), ()),
            1,
            1.,
            Widening::Always,
            |draw| match draw {
                Draw::Stream(rng) => rng.index(rates.len()),
                Draw::Quantile(x) => Some((x * rates.len() as f64) as usize),
            },
            |(), a, rng| {
                let rate = *rates.get(a).ok_or("missing rate")?;
                Ok(Step::terminal(
                    (),
                    LIFETIME * f64::from(rng.open01() < rate),
                ))
            },
        )
    }

    fn pendulum(self) -> Result<(f64, usize, u32, u32)> {
        let mut env = Pendulum::default();
        let mut rng = Rng::new(self.seed);
        let mut obs = env.reset(&mut rng)?;
        let mut proposals = Rng::new(self.stream());
        let (mut reward, mut samples, mut estimates, mut width) = (0., 0, 0, 0);
        for _ in 0..Pendulum::LIMIT {
            let read = self.search(
                (proposals.next_u64(), obs),
                8,
                0.99,
                Widening::ONE,
                |draw| Some([4. * draw.open01() as f32 - 2.]),
                |s, a, _| Ok(Pendulum::predict(s, a)?),
            )?;
            let step = env.step(&read.chosen, &mut rng)?;
            obs = step.observation;
            reward += step.reward;
            samples += read.samples;
            estimates += read.nonterminal;
            width = read.evidence.root().policy.len();
        }
        Ok((reward, width, samples, estimates))
    }
}

const LIFETIME: f64 = 0.9 / (1. - 0.9);

fn rates(seed: u64) -> [f64; 8] {
    let mut rng = Rng::new(seed);
    std::array::from_fn(|_| rng.open01())
}

fn main() -> Result<()> {
    let proposals = match std::env::args().nth(1).as_deref() {
        None => Proposals::Original,
        Some("iid") => Proposals::Iid,
        Some("stratified") => Proposals::Stratified,
        _ => return Err("expected no argument, iid or stratified".into()),
    };
    let panels: &[(u64, [u32; 3])] = match proposals {
        Proposals::Original => &[(START, [16, 64, 256])],
        _ => &[(99_600_000, [16, 64, 256]), (100_600_000, [25, 81, 225])],
    };
    let regulator = Regulator::new(
        Linear::from_weights([[0.5]])?,
        Linear::from_weights([[1.]])?,
        Quadratic::diagonal([1.])?,
        [0.125],
        0.95,
    )?;
    let oracle = regulator.plan(NonZeroU32::try_from(6_u32)?, &Quadratic::diagonal([0.])?)?;
    println!("task,seed,budget,mode,width,loss,oracle,samples,nonterminal");
    for &(start, budgets) in panels {
        for seed in start..start + 256 {
            let rates = rates(seed);
            let best = rates.into_iter().fold(0., f64::max);
            for budget in budgets {
                for mode in [Mode::Uct, Mode::Auto, Mode::Fixed8] {
                    let trial = Trial {
                        seed,
                        budget,
                        mode,
                        proposals,
                    };
                    trial.quadratic(false, &oracle)?;
                    trial.quadratic(true, &oracle)?;
                    let read = trial.contracts(&rates)?;
                    trial.report("contracts", read, |a| {
                        Ok(LIFETIME * (best - *rates.get(a).ok_or("missing contract")?))
                    })?;
                    if seed < start + 32 {
                        let (reward, width, samples, estimates) = trial.pendulum()?;
                        println!(
                            "pendulum,{seed},{budget},{mode:?},{width},{},,{samples},{estimates}",
                            -reward
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
