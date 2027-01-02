//! Drive one workload per process. Compare the same invocation across builds.
//! For example, `sampled_means tree binary 33 16 64 8 11` uses 8 roots.
//! Each ns value times a whole block of repeats, including output disposal.
//! Throughput is visits * repeats * 1e9 / ns. VmHWM includes setup and checks.
//! An order flip is an unequal mean within an equal-visit pair of reversed
//! tapes. It counts a broken exact tie even when the selected slot is unchanged.

use arbolearn::{
    rl::{
        Step,
        planning::{
            SampledPlanner,
            proposals::{Prediction, Proposal},
        },
    },
    rng::Rng,
    root::Branch,
    sampled::{Error, Outcome, RootSchedule, Scenarios, Tree, TreeConfig, Widening},
    utility::Backup,
};
use std::{convert::Infallible, hint::black_box, num::NonZeroU32, time::Instant};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const USAGE: &str = "sampled_means tree|halving|sweep fixed|binary|signed|range|near SLOTS ROUNDS REPEATS [ROOTS] [BLOCKS]";

// The sweep uses the same original slot numbers as the direct tree.
struct Slots;
impl Proposal<usize> for Slots {
    type Action = usize;
    type Candidate = usize;
    type Parameters = ();
    type Error = Infallible;

    fn predict(
        &mut self,
        states: &[&usize],
        out: &mut Vec<Prediction<()>>,
    ) -> std::result::Result<(), Infallible> {
        out.resize(
            states.len(),
            Prediction {
                policy: (),
                value: 0.,
            },
        );
        Ok(())
    }

    fn draw(
        &self,
        _: &usize,
        _: &(),
        slot: usize,
        _: &mut Rng,
    ) -> std::result::Result<usize, Infallible> {
        Ok(slot)
    }

    fn action(&self, slot: usize) -> usize {
        slot
    }
}

// Adjacent slots see the same multiset in opposite orders. Share a small
// bank across roots and wide menus to avoid timing a large input matrix.
fn tapes(case: &str, width: u32, rounds: u32, halve: bool) -> Result<Vec<Vec<f64>>> {
    let mut rng = Rng::new(0x524f_4f54);
    let mut bank = Vec::new();
    for i in 0..width.div_ceil(2).min(16) {
        let base = 0.5 + rng.open01();
        let big = 2_f64.powi(160 + i as i32 * 19);
        let mut values = Vec::with_capacity(rounds as usize);
        for j in 0..rounds {
            values.push(match case {
                "fixed" => base,
                "binary" => f64::from(j < (rounds / 2 + i) % rounds),
                "signed" => base * (2. * rng.open01() - 1.),
                "range" => match j % 4 {
                    0 => big,
                    1 => base / big,
                    2 => -big,
                    _ => base,
                },
                "near" => {
                    if j + 1 == rounds {
                        base + 1e-12
                    } else {
                        base
                    }
                }
                _ => return Err(USAGE.into()),
            });
        }
        if halve {
            values.extend_from_within(..);
        }
        bank.push(values.clone());
        values.reverse();
        bank.push(values);
    }
    Ok(bank)
}

struct Input {
    config: TreeConfig,
    keep: u32,
    sweep: bool,
    width: usize,
    bank: Vec<Vec<f64>>,
}

impl Input {
    fn tape(&self, slot: usize) -> std::result::Result<&[f64], Error> {
        self.bank
            .get(slot % self.bank.len())
            .map(Vec::as_slice)
            .ok_or(Error::InvalidConfig)
    }

    fn run(&self, roots: &[(u64, &usize)], cursors: &mut [u32]) -> Result<Vec<Outcome<usize>>> {
        cursors.fill(0);
        let mut draw = |row: usize, slot: usize| -> std::result::Result<f64, Error> {
            let n = cursors
                .get_mut(row * self.width + slot)
                .ok_or(Error::InvalidConfig)?;
            let value = *self
                .tape(slot)?
                .get(*n as usize)
                .ok_or(Error::InvalidConfig)?;
            *n += 1;
            Ok(value)
        };
        if self.sweep {
            let step =
                |&row: &usize, &slot: &usize, _: &mut Rng| -> std::result::Result<_, Error> {
                    Ok(Step::terminal(row, draw(row, slot)?))
                };
            let mut planner = SampledPlanner::repeated_sweep(
                step,
                Slots,
                self.width as u32,
                self.config.schedule,
            )?;
            return Ok(planner.search(roots)?);
        }
        let mut rows = Vec::with_capacity(roots.len());
        for &(seed, &row) in roots {
            let mut tree = if self.keep == 0 {
                Tree::new((), self.config, seed)?
            } else {
                Tree::new_halving((), self.config, seed, self.keep)?
            };
            while let Some(req) = tree.try_request::<Error>(|_, slot, _| Ok(slot))? {
                let reward = draw(row, req.action)?;
                tree.resolve(
                    Backup {
                        reward,
                        discount: 0.,
                    },
                    0.,
                    None,
                )?;
            }
            rows.push(tree.outcome().ok_or("missing root")?);
        }
        Ok(rows)
    }

    fn check(&self, rows: Vec<Outcome<usize>>, roots: usize) -> Result<Check> {
        let mut check = Check::default();
        assert_eq!(rows.len(), roots);
        for row in rows {
            assert_eq!(row.policy.len(), self.width);
            let mut visits = 0_u64;
            for (i, m) in row.policy.iter().enumerate() {
                assert_eq!(m.action, i);
                assert!(m.mean.is_finite());
                let n = self.config.schedule.initial_rounds;
                assert!(m.visits == n || (self.keep > 0 && m.visits == 2 * n));
                visits += u64::from(m.visits);
                let tape = self
                    .tape(i)?
                    .get(..m.visits as usize)
                    .ok_or("invalid count")?;
                let exact = Branch::from_returns((), tape)?.value;
                check.mismatches += usize::from(m.mean != exact);
                check.max_abs = check.max_abs.max((m.mean - exact).abs());
                check.max_ulp = check.max_ulp.max(ordered(m.mean).abs_diff(ordered(exact)));
                for word in [i as u64, u64::from(m.visits), m.mean.to_bits()] {
                    check.digest = check
                        .digest
                        .rotate_left(17)
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        ^ word;
                }
            }
            assert_eq!(visits, u64::from(self.config.simulations));
            for pair in row.policy.as_chunks::<2>().0 {
                let [a, b] = pair;
                if a.visits == b.visits {
                    check.order_pairs += 1;
                    check.order_flips += usize::from(a.mean != b.mean);
                }
            }
        }
        Ok(check)
    }
}

// Count representable steps across zero, identifying the two signed zeros.
fn ordered(x: f64) -> u64 {
    let zero = 1 << 63;
    if x < 0. {
        zero - x.abs().to_bits()
    } else {
        zero + x.abs().to_bits()
    }
}

#[derive(Debug, Default, PartialEq)]
struct Check {
    mismatches: usize,
    max_abs: f64,
    max_ulp: u64,
    order_pairs: usize,
    order_flips: usize,
    digest: u64,
}

fn peak() -> Option<u64> {
    let status = std::fs::read_to_string("/proc/self/status").ok()?;
    status
        .lines()
        .find_map(|l| l.strip_prefix("VmHWM:"))?
        .split_whitespace()
        .next()?
        .parse()
        .ok()
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let mode = args.next().ok_or(USAGE)?;
    let case = args.next().ok_or(USAGE)?;
    let slots: NonZeroU32 = args.next().ok_or(USAGE)?.parse()?;
    let rounds: u32 = args.next().ok_or(USAGE)?.parse()?;
    let repeats: usize = args.next().ok_or(USAGE)?.parse()?;
    let roots: usize = args.next().as_deref().unwrap_or("1").parse()?;
    let blocks: usize = args.next().as_deref().unwrap_or("11").parse()?;
    if rounds == 0 || repeats == 0 || roots == 0 || blocks == 0 || args.next().is_some() {
        return Err(USAGE.into());
    }
    // One cut gives every survivor exactly one extra pass over its tape.
    let keep = match mode.as_str() {
        "tree" | "sweep" => 0,
        "halving" if slots.get() >= 2 => slots.get().div_ceil(2),
        _ => return Err(USAGE.into()),
    };
    let simulations = slots
        .get()
        .checked_add(keep)
        .and_then(|n| n.checked_mul(rounds))
        .ok_or(USAGE)?;
    let config = TreeConfig {
        max_depth: 1,
        simulations,
        exploration: 0.,
        actions: Widening::Fixed(slots),
        outcomes: Widening::Always,
        schedule: RootSchedule {
            initial_rounds: rounds,
            scenarios: Scenarios::BySlot,
        },
    };
    let input = Input {
        config,
        keep,
        sweep: mode == "sweep",
        width: slots.get() as usize,
        bank: tapes(&case, slots.get(), rounds, keep > 0)?,
    };
    let visits = roots.checked_mul(simulations as usize).ok_or(USAGE)?;
    let mut cursors = vec![0; roots * input.width];
    let states = (0..roots).collect::<Vec<_>>();
    let batch = states
        .iter()
        .map(|i| (71_000 + *i as u64, i))
        .collect::<Vec<_>>();
    let mut run = || input.run(black_box(&batch), &mut cursors);
    let result = input.check(run()?, roots)?;
    let mut times = Vec::with_capacity(blocks);
    for b in 0..blocks.checked_add(3).ok_or(USAGE)? {
        let begin = Instant::now();
        for _ in 0..repeats {
            drop(black_box(run()?));
        }
        let ns = begin.elapsed().as_nanos();
        if b >= 3 {
            times.push(ns);
        }
    }
    assert_eq!(result, input.check(run()?, roots)?);
    let peak = peak().map_or_else(|| "-".to_owned(), |k| k.to_string());
    let Check {
        mismatches,
        max_abs,
        max_ulp,
        order_pairs,
        order_flips,
        digest,
    } = result;
    println!(
        "mode,case,slots,rounds,roots,repeats,visits,mismatches,max_abs,max_ulp,order_pairs,order_flips,digest,peak_kib,block,ns"
    );
    for (block, ns) in times.into_iter().enumerate() {
        println!(
            "{mode},{case},{slots},{rounds},{roots},{repeats},{visits},{mismatches},{max_abs:e},{max_ulp},{order_pairs},{order_flips},{digest:016x},{peak},{block},{ns}"
        );
    }
    Ok(())
}
