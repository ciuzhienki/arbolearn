//! Compare full rows of behavior probabilities with scalar queries on the same decisions. See `docs/performance/regression/roots.md`.

use arbolearn::rl::{
    Decision, Discrete, Step,
    control::ActionProbability,
    planning::{
        ActionValues, Candidates, LeafProposal, Planner, Play, Proposal, SampledPlanner,
        proposals::Prediction,
    },
};
use arbolearn::{
    rng::Rng,
    root::{TrainingTargets, TreePolicy},
    sampled::Pooling,
};
use std::{fmt::Debug, hash::Hash, hint::black_box, num::NonZeroU16, time::Instant};

type Result<T> = std::result::Result<T, &'static str>;
type Obs<A> = Discrete<(), A>;
type Case = (&'static str, u32, u32, u32);

const REGULAR: &[Case] = &[
    ("tiny", 3, 3, 3),
    ("small", 16, 16, 16),
    ("boundary", 17, 17, 17),
    ("subset", 63, 63, 8),
    ("single", 257, 257, 1),
    ("pair", 257, 257, 2),
    ("triple", 257, 257, 3),
    ("wide", 257, 257, 257),
    ("aliases", 257, 31, 31),
    ("sparse", 31, 31, 257),
    ("irregular", 1021, 241, 241),
];
const HELD_OUT: &[Case] = &[
    ("few", 5, 5, 5),
    ("cross", 11, 11, 79),
    ("one", 127, 43, 1),
    ("short", 131, 41, 4),
    ("shorter", 181, 67, 7),
    ("partial", 257, 53, 13),
    ("broad", 103, 103, 103),
    ("paired", 241, 73, 73),
    ("thin", 43, 43, 223),
    ("packed", 631, 631, 389),
    ("many", 1237, 139, 139),
];

// The decisions already contain every candidate. No simulation or prediction belongs in the timer.
#[derive(Clone, Copy)]
struct Draws<F>(F);

impl<A, F: Fn(u32) -> A> Proposal<Obs<A>> for Draws<F> {
    type Action = A;
    type Candidate = (u32, u32);
    type Parameters = ();
    type Error = ();
    fn predict(
        &mut self,
        _: &[&Obs<A>],
        _: &mut Vec<Prediction<()>>,
    ) -> std::result::Result<(), ()> {
        Err(())
    }
    fn draw(
        &self,
        _: &Obs<A>,
        _: &(),
        _: usize,
        _: &mut Rng,
    ) -> std::result::Result<Self::Candidate, ()> {
        Err(())
    }
    fn action(&self, c: Self::Candidate) -> A {
        (self.0)(c.1)
    }
}

fn measure(reps: u32, mut call: impl FnMut() -> Option<Vec<f64>>) -> Result<()> {
    const BLOCKS: usize = 31;
    let mut block = || {
        let start = Instant::now();
        for _ in 0..reps {
            drop(black_box(call().ok_or("missing probabilities")?));
        }
        Ok::<_, &'static str>(start.elapsed().as_nanos() as f64 / f64::from(reps))
    };
    for _ in 0..3 {
        block()?;
    }
    let mut samples = [0.; BLOCKS];
    for sample in &mut samples {
        *sample = block()?;
    }
    samples.sort_unstable_by(f64::total_cmp);
    let median = samples.get(BLOCKS / 2).ok_or("missing median")?;
    let tail = samples
        .get((95 * BLOCKS).div_ceil(100) - 1)
        .ok_or("missing P95")?;
    println!("{reps},{BLOCKS},{median:.4},{tail:.4}");
    Ok(())
}

struct Row<'a, A> {
    spec: Case,
    timing: bool,
    wide: bool,
    obs: &'a Obs<A>,
    queries: &'a [A],
    extra: &'a [A],
}

impl<A: Eq + Hash> Row<'_, A> {
    fn run<C>(
        &self,
        name: &str,
        policy: &impl ActionProbability<Obs<A>, A, TrainingTargets<C>>,
        decision: &Decision<A, TrainingTargets<C>>,
    ) -> Result<()> {
        let (case, slots, distinct, k) = self.spec;
        print!("{case},{slots},{distinct},{k},{name},");
        if self.timing {
            let work = match (self.wide, name) {
                (true, "deterministic") => k,
                (true, "dense") => k + slots,
                _ => slots * k,
            };
            return measure((24_576 / work).clamp(1, 4096), || {
                black_box(policy).action_probabilities(
                    black_box(self.obs),
                    black_box(decision),
                    black_box(self.queries),
                )
            });
        }
        for actions in [self.queries, self.extra, &[]] {
            let expected = actions
                .iter()
                .map(|a| policy.action_probability(self.obs, decision, a))
                .collect::<Option<Vec<_>>>();
            let result = policy.action_probabilities(self.obs, decision, actions);
            assert_eq!(result, expected, "{case} {name}");
            let bits = result
                .ok_or("invalid row")?
                .into_iter()
                .map(|p| if p == 0. { 0 } else { p.to_bits() })
                .collect::<Vec<_>>();
            print!("{bits:?} ");
        }
        println!();
        Ok(())
    }
}

fn compare<A: Copy + Eq + Hash + Debug>(
    spec: Case,
    encode: impl Fn(u32) -> A + Copy,
    wide: bool,
    timing: bool,
) -> Result<()> {
    let (_, slots, distinct, k) = spec;
    let obs = Discrete::new((), (0..slots.max(k)).map(encode).collect::<Vec<_>>());
    let queries = (0..k)
        .map(|i| encode(if wide { (37 * i + 11) % k } else { k - i - 1 }))
        .collect::<Vec<_>>();
    let mut extra = queries.clone();
    extra.extend_from_slice(&[encode(0), encode(0), encode(slots.max(k) + 17)]);
    let row = Row {
        spec,
        timing,
        wide,
        obs: &obs,
        queries: &queries,
        extra: &extra,
    };
    let weight = |i: u32| f64::MAX / f64::from(1 + (i * 17) % 23);
    let sampled_labels = Decision {
        action: encode(0),
        info: TrainingTargets {
            policy: (0..slots).map(|i| ((i, i % distinct), weight(i))).collect(),
            value: None,
        },
    };
    let dense_labels = Decision {
        action: encode(0),
        info: TrainingTargets {
            policy: (0..slots).map(|i| (encode(i), weight(i))).collect(),
            value: None,
        },
    };
    let step = |_: &Obs<A>, _: &A| -> std::result::Result<Step<Obs<A>>, ()> { Err(()) };
    let mut sampled = SampledPlanner::new(|s, a, _: &mut Rng| step(s, a), Draws(encode), slots);
    let width = u16::try_from(slots)
        .ok()
        .and_then(NonZeroU16::new)
        .ok_or("invalid width")?;
    let mut fixed = Planner::new(Candidates::new(width, step, Draws(encode)), slots);
    let mut planner = Planner::new(ActionValues::new(|_: &(), _: A| 0.), slots);
    sampled.play = Play::Improved;
    fixed.play = Play::Improved;
    planner.play = Play::Improved;
    row.run("sampled", &sampled, &sampled_labels)?;
    row.run(
        "pooled",
        &sampled.pooled_by(Pooling::Merge, |c| c.1),
        &sampled_labels,
    )?;
    row.run("fixed", &fixed.proposed(), &sampled_labels)?;
    row.run("leaf", &LeafProposal::new(()), &dense_labels)?;
    row.run("dense", &planner.recurrent(), &dense_labels)?;
    row.run(
        "tree",
        &planner.recurrent().with_tree_policy(TreePolicy::PREDICTED),
        &dense_labels,
    )?;
    sampled.play = Play::Mode;
    row.run("deterministic", &sampled, &sampled_labels)
}

fn main() -> Result<()> {
    let mut wide = false;
    let mut timing = false;
    for arg in std::env::args().skip(1) {
        match arg.as_str() {
            "--wide" => wide = true,
            "--bench" => timing = true,
            _ => return Err("usage: behavior [--wide] [--bench]"),
        }
    }
    if timing {
        println!("case,slots,distinct_sampled,queries,operation,reps,blocks,median_ns,p95_ns");
    }
    if wide {
        for &case in HELD_OUT {
            compare(
                case,
                |index| {
                    let x = u64::from(index) + 1;
                    [x, !x, x.rotate_left(13), x.rotate_right(17)]
                },
                true,
                timing,
            )?;
        }
    } else {
        for &case in REGULAR {
            compare(case, std::convert::identity, false, timing)?;
        }
    }
    Ok(())
}
