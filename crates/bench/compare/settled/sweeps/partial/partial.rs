//! Disentangle fixed-prefix visit eligibility from the effect of an additional noisy score.
use arbolearn::{
    rl::{
        Step,
        evolution::{CemConfig, CrossEntropy},
        planning::{Generator, Proposal, SampledPlanner},
    },
    rng::Rng,
    sampled::{RootSchedule, Scenarios},
};
use std::{convert::Infallible, fmt::Debug};

include!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/crates/bench/compare/settled/sweeps/episodes.rs"
));

use arbolearn::{
    rl::planning::{Play, Target},
    root::{Branch, Rule},
    sampled::Outcome,
};
use std::{
    cell::{Cell, RefCell},
    collections::HashSet,
};
const W: usize = 8;
const REPS: usize = 32;
const HELD: usize = 64;
const TAPE: usize = 17 * W;
type Scores = [f64; W];
type Payoff<A> = fn(&A, &mut Rng) -> Trial;

#[derive(Clone)]
struct Draw<A> {
    action: A,
    stream: Rng,
    value: f64,
    steps: usize,
}

fn top(scores: &Scores, n: usize) -> usize {
    let mut first = 0;
    for i in 1..n {
        if scores[i] > scores[first] {
            first = i;
        }
    }
    first
}

fn mean(values: &[f64]) -> f64 {
    Branch::from_returns((), values).unwrap().value
}

fn choices(old: &Scores, new: &Scores, extra: usize) -> (usize, usize) {
    let mut values = *old;
    values[..extra].copy_from_slice(&new[..extra]);
    (
        top(&values, W),
        top(&values, if extra == 0 { W } else { extra }),
    )
}

// Verify separate start seeds. Controllers consume the next simulator word as the episode seed.
fn aux(seed: u64, domain: u64, i: usize) -> Rng {
    assert!(seed < (1 << 40) && i < 65536);
    Rng::new((domain << 56) | (seed << 16) | i as u64)
}

struct Panels {
    holdout: Scores,
    center: Scores,
    replacements: [Scores; REPS],
}

fn panels<A>(
    tape: &[Draw<A>],
    seed: u64,
    mode: Scenarios,
    payoff: Payoff<A>,
    truth: Option<fn(&A) -> f64>,
) -> Panels {
    let mut seen = HashSet::new();
    for (domain, n) in [(1, HELD), (2, REPS), (3, REPS * W), (4, REPS)] {
        for i in 0..n {
            assert!(seen.insert(aux(seed, domain, i).next_u64()));
        }
    }
    let mut streams = HashSet::new();
    for (i, d) in tape.iter().enumerate() {
        let next = d.stream.clone().next_u64();
        assert!(!seen.contains(&next));
        let is_new = streams.insert(next);
        if mode == Scenarios::Shared {
            assert_eq!(is_new, i % W == 0);
            assert_eq!(d.stream, tape[i - i % W].stream);
        } else {
            assert!(is_new);
        }
    }
    let score = |domain, count| {
        std::array::from_fn(|i| {
            let action = &tape[i].action;
            if let Some(value) = truth {
                return value(action);
            }
            let values = (0..count)
                .map(|j| payoff(action, &mut aux(seed, domain, j)).0)
                .collect::<Vec<_>>();
            mean(&values)
        })
    };
    let holdout = score(1, HELD);
    let center = score(2, REPS);
    let replacements = std::array::from_fn(|rep| {
        std::array::from_fn(|i| {
            let mut rng = if mode == Scenarios::Shared {
                aux(seed, 4, rep)
            } else {
                aux(seed, 3, W * rep + i)
            };
            payoff(&tape[i].action, &mut rng).0
        })
    });
    Panels {
        holdout,
        center,
        replacements,
    }
}

struct Estimates {
    old: Scores,
    new: Scores,
    center: Scores,
    draws: [Scores; REPS],
}
impl Estimates {
    fn from<A>(tape: &[Draw<A>], k: usize, panels: &Panels) -> Self {
        let values: [Vec<f64>; W] =
            std::array::from_fn(|i| (0..k).map(|j| tape[j * W + i].value).collect());
        let old = std::array::from_fn(|i| mean(&values[i]));
        let update = |extra: Scores| {
            std::array::from_fn(|i| {
                let mut series = values[i].clone();
                series.push(extra[i]);
                mean(&series)
            })
        };
        let new = update(std::array::from_fn(|i| tape[k * W + i].value));
        let center = update(panels.center);
        let draws = panels.replacements.map(update);
        Self {
            old,
            new,
            center,
            draws,
        }
    }

    fn read<A: Copy + PartialEq + Debug>(
        &self,
        row: &Outcome<A>,
        tape: &[Draw<A>],
        hold: &Scores,
        k: usize,
        r: usize,
    ) -> String {
        let prefix = if r == 0 { W } else { r };
        let c = top(&self.old, W);
        let p = top(&self.old, prefix);
        let (m, v) = choices(&self.old, &self.new, r);
        let (m0, v0) = choices(&self.old, &self.center, r);
        assert_eq!(row.best_slot(), Some(v));
        assert_eq!(row.best_mean_slot(), Some(m));
        assert_eq!(row.policy.len(), W);
        let mut distribution = [0.; W];
        row.write_targets(Rule::GREEDY, &mut distribution).unwrap();
        let mut tied = Vec::new();
        for (i, branch) in row.policy.iter().enumerate() {
            assert_eq!(branch.action, tape[i].action);
            assert_eq!(branch.visits as usize, k + usize::from(i < r));
            assert_eq!(branch.mean, if i < r { self.new[i] } else { self.old[i] });
            if branch.mean == row.policy[m].mean {
                tied.push(hold[i]);
            }
            assert_eq!(distribution[i] > 0., branch.mean == row.policy[m].mean);
        }
        for &prob in distribution.iter().filter(|&&p| p > 0.) {
            assert_eq!(prob, 1. / tied.len() as f64);
        }
        let g = mean(&tied);
        if r == 0 || r == W {
            assert_eq!((p, v, v0), (c, m, m0));
        }
        if r == 1 {
            assert_eq!((p, v, v0), (0, 0, 0));
        }
        let mut mv = [0.; REPS];
        let mut vv = [0.; REPS];
        let (mut mf, mut vf) = (0, 0);
        for (j, new) in self.draws.iter().enumerate() {
            let (mi, vi) = choices(&self.old, new, r);
            if r == 1 {
                assert_eq!(vi, 0);
            }
            mv[j] = hold[mi];
            vv[j] = hold[vi];
            mf += usize::from(mi != m0);
            vf += usize::from(vi != v0);
        }
        let moments = |x: &[f64]| {
            let avg = mean(x);
            let sd =
                (x.iter().map(|y| (y - avg).powi(2)).sum::<f64>() / (x.len() - 1) as f64).sqrt();
            (avg, sd)
        };
        let (mm, ms) = moments(&mv);
        let (vm, vs) = moments(&vv);
        let changed = |a: usize, b: usize| usize::from(tape[a].action != tape[b].action);
        let steps: usize = tape.iter().take(k * W + r).map(|x| x.steps).sum();
        format!(
            "{k},{r},{c},{p},{m},{v},{m0},{v0},{},{},{},{},{g},{},{},{mm},{vm},{ms},{vs},{mf},{vf},{},{},{},{},{steps}",
            hold[c],
            hold[p],
            hold[m],
            hold[v],
            hold[m0],
            hold[v0],
            changed(c, m),
            changed(c, v),
            changed(m, v),
            tied.len()
        )
    }
}

fn study<A, M>(
    task: &str,
    first: u64,
    n: u64,
    mut model: M,
    payoff: Payoff<A>,
    truth: Option<fn(&A) -> f64>,
) where
    A: Copy + PartialEq + Debug,
    M: Proposal<usize, Action = A, Candidate = A, Parameters = ()>,
    M::Error: Debug,
{
    for seed in first..first + n {
        let mut prior = None;
        for mode in [Scenarios::Sequential, Scenarios::Shared] {
            let log = RefCell::new(Vec::<Draw<A>>::new());
            let cursor = Cell::new(0usize);
            let step = |&s: &usize, action: &A, r: &mut Rng| {
                let index = cursor.get();
                cursor.set(index + 1);
                if log.borrow().len() == index {
                    let stream = r.clone();
                    let (value, steps) = payoff(action, r);
                    log.borrow_mut().push(Draw {
                        action: *action,
                        stream,
                        value,
                        steps,
                    });
                    return Ok::<_, Infallible>(Step::terminal(s, value));
                }
                let tape = log.borrow();
                let d = &tape[index];
                assert_eq!(d.action, *action);
                assert_eq!(d.stream, *r);
                Ok(Step::terminal(s, d.value))
            };
            let schedule = RootSchedule {
                initial_rounds: 17,
                scenarios: mode,
            };
            let mut actor =
                SampledPlanner::repeated_sweep(step, model, W as u32, schedule).unwrap();
            assert_eq!(actor.play, Play::Improved);
            assert_eq!(actor.target, Target::from(Rule::GREEDY));
            let root = [(seed, &0usize)];
            let _ = actor.search(&root).unwrap();
            assert_eq!(cursor.get(), TAPE);
            let tape = log.borrow();
            let panel = panels(&tape, seed, mode, payoff, truth);
            let candidates: [A; W] = std::array::from_fn(|i| tape[i].action);
            let reference = (candidates, panel.holdout, panel.center);
            if let Some(previous) = prior {
                assert_eq!(previous, reference);
            } else {
                prior = Some(reference);
            }
            for k in [4, 16] {
                let estimate = Estimates::from(&tape, k, &panel);
                for r in [0, 1, 4, 7, 8] {
                    let budget = k * W + r;
                    actor.config.simulations = budget as u32;
                    cursor.set(0);
                    let out = actor.search(&root).unwrap().pop().unwrap();
                    assert_eq!(cursor.get(), budget);
                    cursor.set(0);
                    assert_eq!(actor.recommend(&root).unwrap(), [out.best().unwrap()]);
                    assert_eq!(cursor.get(), budget);
                    let stats = estimate.read(&out, &tape, &panel.holdout, k, r);
                    println!("{task},{seed},{mode:?},{stats}");
                }
            }
            model = actor.model;
        }
    }
}

fn main() {
    let args = std::env::args().collect::<Vec<_>>();
    let task = args[1].as_str();
    let first = args[2].parse::<u64>().unwrap();
    let n = args[3].parse::<u64>().unwrap();
    let cfg = CemConfig {
        population: 48,
        elite: 6,
        floor: 0.04,
    };
    println!(
        "task,seed,mode,k,r,c,p,m,v,m0,v0,C,P,M,V,G,M0,V0,MM,VM,MS,VS,MF,VF,change_m,change_v,change_vm,ties,steps"
    );
    match task {
        "cart" => study(
            task,
            first,
            n,
            CrossEntropy::new([0.; 4], 1., cfg, 0)
                .unwrap()
                .proposal::<4, _>(|_: &usize| 0.)
                .unwrap(),
            cart,
            None,
        ),
        "pendulum" => study(
            task,
            first,
            n,
            CrossEntropy::new([0.; 5], 1., cfg, 0)
                .unwrap()
                .proposal::<5, _>(|_: &usize| 0.)
                .unwrap(),
            pendulum,
            None,
        ),
        "binary" => study(
            task,
            first,
            n,
            Generator::new(|_: &usize, rng| rng.open01() < 0.5, |_| 0.),
            binary,
            Some(|&risk| if risk { 5. } else { 6. }),
        ),
        _ => panic!("unknown task"),
    }
}
