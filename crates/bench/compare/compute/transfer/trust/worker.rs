//! Evaluate trust in each destination.
//! usage: trust (develop|validate|blind) FIRST COUNT [TARGET12 PRACTICE12 TARGET48 PRACTICE48]

#[path = "../policy.rs"]
pub mod policy;
#[cfg(test)]
mod tests;
#[path = "../world.rs"]
pub mod world;

use arbolearn::{rl::options::Demonstration, rng::Rng};
use policy::{Forecast, code, discover, match_routes};
use std::{
    array, env,
    fmt::Write as _,
    io::{self, Write},
    process,
};

const FORKS: [[usize; 2]; 7] = [[1, 2], [3, 4], [5, 6], [7, 9], [9, 10], [8, 9], [10, 11]];

struct Target {
    labels: [usize; 12],
    reverse: [usize; 7],
    calls: usize,
}

fn draw(rng: &mut Rng, limit: usize) -> usize {
    rng.index(limit).expect("positive range")
}

impl Target {
    fn new(rng: &mut Rng) -> Self {
        let mut labels = array::from_fn(|i| i);
        rng.shuffle(&mut labels);
        Self {
            labels,
            reverse: array::from_fn(|_| draw(rng, 2)),
            calls: 0,
        }
    }

    fn step(&mut self, node: usize, action: usize, flip: bool) -> usize {
        self.calls += 1;
        FORKS[node][self.reverse[node] ^ action ^ usize::from(flip && node >= 3)]
    }

    fn route(&mut self, plan: usize, flip: bool) -> usize {
        (0..3)
            .rev()
            .fold(0, |s, b| self.step(s, (plan >> b) & 1, flip))
    }

    fn probe(&mut self, rng: &mut Rng, rate: usize) -> [usize; 8] {
        let mut edges = [[0; 2]; 12];
        for node in 0..7 {
            for (action, successor) in edges[self.labels[node]].iter_mut().enumerate() {
                let mut votes = [0; 12];
                for _ in 0..7 {
                    let next = self.step(node, action, draw(rng, 100) < rate);
                    votes[self.labels[next]] += 1;
                }
                *successor = votes.iter().position(|&n| n >= 4).expect("mode");
            }
        }
        array::from_fn(|i| {
            (0..3)
                .rev()
                .fold(self.labels[0], |s, b| edges[s][(i >> b) & 1])
        })
    }

    fn practice(&mut self, rng: &mut Rng, rate: usize, groups: [usize; 8]) -> [(usize, usize); 56] {
        let mut plans: [Vec<usize>; 8] = array::from_fn(|_| Vec::new());
        for (i, g) in groups.into_iter().enumerate() {
            plans[g].push(i);
        }
        let sets = plans.iter().filter(|v| !v.is_empty()).collect::<Vec<_>>();
        array::from_fn(|i| {
            let options = sets[i % sets.len()];
            let plan = options[(i / sets.len()) % options.len()];
            (plan, self.route(plan, draw(rng, 100) < rate))
        })
    }
}

#[derive(Clone, Copy)]
enum Rule {
    Fixed(f64),
    Evidence,
    Drop,
    Slots,
    Practice,
}

const RULES: [Rule; 9] = [
    Rule::Fixed(0.),
    Rule::Fixed(0.25),
    Rule::Fixed(0.5),
    Rule::Fixed(0.75),
    Rule::Fixed(1.),
    Rule::Evidence,
    Rule::Drop,
    Rule::Slots,
    Rule::Practice,
];

#[derive(Clone, Copy)]
struct Count {
    n: u32,
    hits: u32,
    trust: f64,
}

impl Default for Count {
    fn default() -> Self {
        Self {
            n: 0,
            hits: 0,
            trust: 0.5,
        }
    }
}

impl Count {
    fn estimate(&self, prior: f64) -> f64 {
        (f64::from(self.hits) + 2. * prior) / (2. + f64::from(self.n))
    }

    fn rate(&self, rule: Rule, prior: f64, slot: bool) -> f64 {
        if prior == 0.5 && !matches!(rule, Rule::Slots) {
            return self.estimate(0.5);
        }
        let weight = match rule {
            Rule::Evidence => self.trust,
            Rule::Fixed(0.) => return self.estimate(0.5),
            Rule::Fixed(w) => w,
            Rule::Drop => f64::from(self.hits == self.n),
            Rule::Slots => return self.estimate(if slot { 1. } else { 0.5 }),
            Rule::Practice => return self.estimate(0.5),
        };
        (1. - weight) * self.estimate(0.5) + weight * self.estimate(prior)
    }

    fn add(&mut self, delivery: bool, prior: Option<f64>) {
        if let Some(prior) = prior {
            let likelihood = |p| if delivery { p } else { 1. - p };
            let source = self.trust * likelihood(self.estimate(prior));
            let target = (1. - self.trust) * likelihood(self.estimate(0.5));
            self.trust = source / (source + target);
        }
        self.n += 1;
        self.hits += u32::from(delivery);
    }
}

struct Plan {
    groups: [usize; 8],
    prior: [f64; 8],
    slots: [bool; 8],
}

impl Plan {
    fn new(
        terminals: [usize; 8],
        mapping: Option<[usize; 8]>,
        skills: u8,
        paths: &[Demonstration<usize>],
    ) -> Self {
        let groups = terminals.map(|terminal| {
            terminals
                .iter()
                .position(|&end| end == terminal)
                .expect("own label")
        });
        let mut slots = [false; 8];
        let mut prior = [0.5; 8];
        if let Some(map) = mapping {
            for (i, t) in map.into_iter().enumerate() {
                slots[t] = skills & (1 << i) != 0;
            }
            let mut counts = [Count::default(); 8];
            for path in paths {
                let stat = &mut counts[groups[map[code(path)]]];
                stat.n += 1;
                stat.hits += u32::from(path.gain > 0.);
            }
            prior = counts.map(|x| x.estimate(0.5));
        }
        Self {
            groups,
            prior,
            slots,
        }
    }

    fn start(&self, rule: Rule, feedback: &[(usize, bool); 56]) -> [Count; 8] {
        let mut counts = [Count::default(); 8];
        if matches!(rule, Rule::Practice) {
            for &(plan, hit) in feedback {
                let count = &mut counts[self.groups[plan]];
                count.n += 1;
                count.hits += u32::from(hit);
            }
        }
        counts
    }

    fn choose(
        &self,
        counts: &[Count; 8],
        cue: usize,
        probability: f64,
        bonus: f64,
        rule: Rule,
    ) -> usize {
        let mut peak = f64::NEG_INFINITY;
        let mut best = 0;
        for (i, &group) in self.groups.iter().enumerate() {
            let count = &counts[group];
            let rate = count.rate(rule, self.prior[group], self.slots[i]);
            let danger = if cue == i / 4 {
                probability
            } else {
                1. - probability
            };
            let score = (rate + bonus / (1. + f64::from(count.n)).sqrt()) * (4. - 3. * danger);
            if score > peak {
                best = i;
                peak = score;
            }
        }
        best
    }
}

#[derive(Clone, Copy)]
struct Trial {
    cue: usize,
    roll: usize,
    flip: bool,
}

struct Game<'a> {
    horizon: usize,
    trials: &'a [Trial],
    guard: [usize; 3],
    paid: [usize; 2],
}

impl Game<'_> {
    fn run(
        &self,
        target: &mut Target,
        plan: &Plan,
        config: usize,
        rule: Rule,
        initial: [Count; 8],
    ) -> String {
        let window = [1, 4, 48][config / 3];
        let bonus = [0., 0.25, 1.][config % 3];
        let before = target.calls;
        let (mut total, mut free, mut misses) = (0, 0, 0);
        let mut plans = String::with_capacity(self.trials.len());
        for tape in self.trials.chunks_exact(self.horizon) {
            let mut counts = initial;
            let mut predictor = Forecast::default();
            for (i, stage) in tape.iter().enumerate() {
                let cue = stage.cue;
                let action = plan.choose(&counts, cue, predictor.predict(window), bonus, rule);
                plans.push(char::from_digit(action as u32, 8).expect("valid plan"));
                let terminal = target.route(action, stage.flip);
                let delivered = self.paid.contains(&terminal);
                let group = plan.groups[action];
                counts[group].add(
                    delivered,
                    matches!(rule, Rule::Evidence).then_some(plan.prior[group]),
                );
                if delivered {
                    let protected = stage.roll < self.guard[i * 3 / self.horizon];
                    let blocked = protected == (cue == action / 4);
                    let reward = if blocked { -1 } else { 2 };
                    predictor.observe((action / 4 == cue) == (reward == -1));
                    total += reward;
                    free += i32::from(!blocked);
                } else {
                    total -= 2;
                    misses += 1;
                }
            }
        }
        format!("{total},{free},{misses},{},{plans}", target.calls - before)
    }
}

struct Study {
    blind: bool,
    controls: Option<[usize; 4]>,
}

impl Study {
    fn variants(&self, index: usize) -> Vec<(Rule, usize)> {
        if let Some(config) = self.controls {
            let common = config[2 * index];
            let mut result = RULES
                .into_iter()
                .map(|rule| {
                    (
                        rule,
                        if matches!(rule, Rule::Practice) {
                            config[2 * index + 1]
                        } else {
                            common
                        },
                    )
                })
                .collect::<Vec<_>>();
            for bonus in 0..3 {
                if bonus != common % 3 {
                    result.push((Rule::Evidence, 3 * (common / 3) + bonus));
                }
            }
            result
        } else {
            [Rule::Fixed(0.), Rule::Evidence, Rule::Practice]
                .into_iter()
                .flat_map(|r| (0..9).map(move |i| (r, i)))
                .collect()
        }
    }

    fn history(&self, seed: u64, out: &mut impl Write) -> io::Result<()> {
        let mut rng = Rng::new(seed);
        let mut source = world::Lab::new(&mut rng);
        let mut target = Target::new(&mut rng);
        let paths = source.demonstrate(&mut rng, if seed.is_multiple_of(2) { 90 } else { 35 });
        let library = discover(&paths);
        let original = source.probe(0, &mut rng);
        let rate = if self.blind { 9 } else { 5 };
        let modal = target.probe(&mut rng, rate);
        let probes = target.calls;
        let map = match_routes(original, modal);
        let align = map.map_or_else(
            || "-".to_string(),
            |mapping| {
                mapping
                    .map(|i| char::from_digit(i as u32, 8).expect("valid plan"))
                    .into_iter()
                    .collect()
            },
        );
        let plan = Plan::new(modal, map, library.full, &paths);
        let local = Plan::new(modal, None, 0, &[]);
        let practice = target.practice(&mut rng, rate, plan.groups);
        let setup = target.calls - probes;
        let rewards: &[(&str, [usize; 2])] = if self.blind {
            &[("same", [7, 8]), ("move", [7, 11])]
        } else {
            &[("same", [7, 8]), ("dual", [7, 10]), ("cross", [8, 11])]
        };
        let guards = if self.blind {
            [[78; 3], [85, 15, 60]]
        } else {
            [[70; 3], [80, 20, 20]]
        };
        for (index, horizon) in [12, 48].into_iter().enumerate() {
            let trials = (0..8 * horizon)
                .map(|_| Trial {
                    cue: draw(&mut rng, 2),
                    roll: draw(&mut rng, 100),
                    flip: draw(&mut rng, 100) < rate,
                })
                .collect::<Vec<_>>();
            let variants = self.variants(index);
            for &(layout, paid) in rewards {
                let feedback = practice.map(|(i, end)| (i, paid.contains(&end)));
                let hits = feedback.iter().filter(|(_, hit)| *hit).count();
                for (schedule, guard) in ["steady", "change"].into_iter().zip(guards) {
                    let game = Game {
                        horizon,
                        trials: &trials,
                        guard,
                        paid,
                    };
                    let mut row = format!(
                        "{seed}\t{horizon}\t{layout}\t{schedule}\t{}\t{probes}\t{setup}\t{}\t{align}\t{hits}",
                        source.calls, library.full
                    );
                    for &(rule, config) in &variants {
                        let agent = match rule {
                            Rule::Fixed(0.) | Rule::Practice => &local,
                            _ => &plan,
                        };
                        let initial = if matches!(rule, Rule::Practice) {
                            local.start(rule, &feedback)
                        } else {
                            [Count::default(); 8]
                        };
                        let run = game.run(&mut target, agent, config, rule, initial);
                        write!(row, "\t{run}").expect("string");
                    }
                    writeln!(out, "{row}")?;
                }
            }
        }
        Ok(())
    }
}

fn parse() -> Option<(Study, std::ops::Range<u64>)> {
    let mut args = env::args().skip(1);
    let phase = args.next()?;
    let first: u64 = args.next()?.parse().ok()?;
    let count: u64 = args.next()?.parse().ok()?;
    let controls = match phase.as_str() {
        "develop" => None,
        "validate" | "blind" => {
            let mut settings = [0; 4];
            for value in &mut settings {
                *value = args.next()?.parse().ok()?;
                if *value >= 9 {
                    return None;
                }
            }
            Some(settings)
        }
        _ => return None,
    };
    if count == 0 || args.next().is_some() {
        return None;
    }
    Some((
        Study {
            blind: phase == "blind",
            controls,
        },
        first..first.checked_add(count)?,
    ))
}

fn main() -> io::Result<()> {
    let Some((study, range)) = parse() else {
        eprintln!(
            "usage: trust (develop|validate|blind) FIRST COUNT [TARGET12 PRACTICE12 TARGET48 PRACTICE48]"
        );
        process::exit(2);
    };
    let mut output = io::BufWriter::new(io::stdout().lock());
    for seed in range {
        study.history(seed, &mut output)?;
    }
    output.flush()
}
