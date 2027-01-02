//! Learn an exchangeable win-loss model from solved positions. Read
//! only the sign of a node prediction and the observed replies at test
//! time. The log likelihoods retain unlikely events on deep paths.

use super::*;

#[path = "evidence/forecast.rs"]
mod forecast;
use forecast::{Choice, Totals};
#[path = "evidence/selection.rs"]
pub(super) mod selection;

const N: usize = WIDTH as usize;
const NEG: f64 = f64::NEG_INFINITY;

#[derive(Clone, Copy, Debug, PartialEq)]
struct Message {
    loss: f64,
    win: f64,
}

impl Message {
    const UNSEEN: Self = Self { loss: 0., win: 0. };

    fn certain(win: bool) -> Self {
        if win {
            Self { loss: NEG, win: 0. }
        } else {
            Self { loss: 0., win: NEG }
        }
    }

    fn rank(self) -> f64 {
        (self.loss - self.win).clamp(-f64::MAX, f64::MAX)
    }
}

// Logarithm of the sum of two likelihoods, including exact zero.
fn merge(a: f64, b: f64) -> f64 {
    let hi = a.max(b);
    if hi == NEG {
        NEG
    } else {
        hi + (a.min(b) - hi).exp().ln_1p()
    }
}

#[derive(Default)]
struct Observations {
    signs: [[u64; 2]; 2],
    counts: [u64; N],
}

impl Observations {
    fn record(&mut self, signal: f64, good: usize) -> Result<()> {
        let [loss, win] = &mut self.signs;
        let [minus, plus] = if good == 0 { loss } else { win };
        if signal > 0. {
            *plus += 1;
        } else if signal < 0. {
            *minus += 1;
        }
        if good > 0 {
            *self.counts.get_mut(good - 1).ok_or("invalid reply count")? += 1;
        }
        Ok(())
    }

    fn fit(self) -> Result<Readout> {
        let n = self.counts.iter().sum::<u64>() as f64;
        if n == 0. {
            return Err("no solved win".into());
        }
        // Jeffreys smoothing keeps a finite likelihood for a sign that
        // has not yet occurred in a small calibration set.
        let positive = self
            .signs
            .map(|[minus, plus]| (plus as f64 + 0.5) / ((minus + plus) as f64 + 1.));
        Ok(Readout {
            positive,
            log_mass: self.counts.map(|x| (x as f64 / n).ln()),
        })
    }
}

struct Readout {
    // P(positive sign | loss), P(positive sign | win).
    positive: [f64; 2],
    // P(k winning actions | win) in log space, for k = 1..=N.
    log_mass: [f64; N],
}

impl Readout {
    fn known(mixed: bool, noise: f64) -> Self {
        Self {
            positive: [noise, 1. - noise],
            log_mass: std::array::from_fn(|i| {
                if mixed && i < N - 1 {
                    -((N - 1) as f64).ln()
                } else if !mixed && i == 0 {
                    0.
                } else {
                    NEG
                }
            }),
        }
    }

    fn signal(&self, h: f64) -> Message {
        if h == 0. {
            return Message::UNSEEN;
        }
        let [loss, win] = self
            .positive
            .map(|p| if h > 0. { p.ln() } else { (-p).ln_1p() });
        Message { loss, win }
    }

    fn reduce(&self, h: f64, children: &[Branch<u8, Message>]) -> Result<Message> {
        if !h.is_finite() || children.len() > N {
            return Err("invalid win-loss observation".into());
        }
        // mean[k] averages over every size-k subset of winning moves
        // among the j children seen so far. A winning action leads to
        // a loss for the next actor. An unobserved child contributes
        // unit likelihood, including when it belongs to the subset.
        let obs = self.signal(h);
        if children.iter().all(|b| b.value.loss == b.value.win) {
            return Ok(obs);
        }
        let mean = means(N, children.iter().map(|child| child.value));
        let loss = obs.loss + mean[0];
        let win = obs.win
            + self
                .log_mass
                .into_iter()
                .zip(&mean[1..])
                .map(|(w, x)| w + x)
                .fold(NEG, merge);
        let top = loss.max(win);
        if !top.is_finite() {
            return Err("no feasible win-loss assignment".into());
        }
        Ok(Message {
            loss: loss - top,
            win: win - top,
        })
    }

    fn choice(&self, out: &Outcome<'_, Position>) -> Result<Choice> {
        let branches = out.try_fold_branches(|_, node, children| -> Result<_> {
            match node.kind() {
                NodeKind::Decision(player) => self.reduce(
                    node.evaluation().ok_or("missing prediction")?.of(player),
                    children,
                ),
                NodeKind::Terminal if !node.bootstrapped() => {
                    let payoff = node.value().ok_or("missing outcome")?.of(DEPTH % 2);
                    Ok(Message::certain(payoff > 0.))
                }
                _ => Err("expected an alternating win-loss tree".into()),
            }
        })?;
        // With exchangeable moves, for any two candidates the cases in
        // which both win or both lose cancel in the ranking. Only their
        // two likelihood ratios matter when precisely one wins.
        let scores = branches.iter().map(|b| Branch {
            action: b.action,
            visits: b.visits,
            value: b.value.rank(),
        });
        let action = chosen(Rule::Argmax.targets(0, scores)?).ok_or("no scored move")?;
        let mut signals = [Message::UNSEEN; N];
        for b in branches {
            *signals
                .get_mut(usize::from(b.action))
                .ok_or("unknown action")? = b.value;
        }
        Ok(Choice { action, signals })
    }
}

fn means(width: usize, signals: impl ExactSizeIterator<Item = Message>) -> [f64; N + 1] {
    let missing = width - signals.len();
    let mut mean = std::array::from_fn(|k| if k <= missing { 0. } else { NEG });
    for (i, x) in signals.enumerate() {
        let j = missing + i + 1;
        let previous = mean;
        for (k, (sum, less)) in (1..=j).zip(mean[1..].iter_mut().zip(previous)) {
            let with = (k as f64 / j as f64).ln();
            let without = ((j - k) as f64 / j as f64).ln();
            *sum = merge(*sum + without + x.win, less + with + x.loss);
        }
        mean[0] += x.win;
    }
    mean
}

fn preserves(p: Position, action: u8) -> bool {
    let mut child = p;
    child.play(action);
    child.winner == p.to_move()
}

fn train(seeds: std::ops::Range<u64>, mixed: bool, sensor: &Estimate) -> Result<Readout> {
    let mut data = Observations::default();
    for seed in seeds {
        let p = Position {
            mixed,
            ..Position::new(seed)
        };
        // These labels are available only on solved training positions.
        for a in 0..WIDTH {
            let mut child = p;
            child.play(a);
            let good = (0..WIDTH).filter(|&b| preserves(child, b)).count();
            data.record(sensor.predict(child).of(child.to_move()), good)?;
        }
    }
    data.fit()
}

// Keep each new observation. Budgets refer to cumulative visits, so
// even readers that reverse a choice see nested sets of observations.
fn extend(tree: &mut Search<Position>, noise: f64, visits: u32) -> Result<()> {
    tree.begin(Spec {
        root: RootPolicy::Interior,
        noise: Noise::Zero,
        statistics: arbolearn::search::Statistics::Extend,
        ..Spec::halving(visits)
    })?;
    driver::single(tree, &mut Estimate { noise }, 1, || false)?;
    Ok(())
}

pub(super) fn run(mut args: impl Iterator<Item = String>) -> Result<()> {
    let start = args.next().as_deref().unwrap_or("0").parse::<u32>()?;
    let samples = args.next().as_deref().unwrap_or("1000").parse::<u32>()?;
    let noise = args.next().as_deref().unwrap_or("0.2").parse::<f64>()?;
    if samples == 0 || !(0.0..=0.5).contains(&noise) || args.next().is_some() {
        return Err("expected --evidence [start [samples [flip in 0..=0.5]]]".into());
    }
    let end = start
        .checked_add(samples)
        .ok_or("test seed range overflow")?;
    let first = (1_u64 << 32) + u64::from(start);
    let training = first..first + u64::from(samples);
    println!("Train {training:?}, test {start}..{end}, flip {noise}");
    println!("game visits played learned known gains losses recovered dropped");
    for (mixed, name) in [(false, "single"), (true, "mixed")] {
        let learned = train(training.clone(), mixed, &Estimate { noise })?;
        println!(
            "{name} positive {:?} reply_counts {:?}",
            learned.positive,
            learned.log_mass.map(f64::exp)
        );
        let known = Readout::known(mixed, noise);
        let mut reports = [10, 50, 100, 500, 1000]
            .map(|budget| (budget, [0_u32; 7], Totals::default(), Totals::default()));
        for seed in start..end {
            let p = Position {
                mixed,
                ..Position::new(u64::from(seed))
            };
            let mut tree = Search::new(
                p,
                Config {
                    interior: Interior::Uct {
                        c: std::f64::consts::SQRT_2,
                    },
                    ..Config::default()
                },
            );
            let mut before = None;
            for (budget, total, trained, specified) in &mut reports {
                extend(&mut tree, noise, *budget)?;
                let out = tree.outcome();
                let played = out.played_action().ok_or("no recommendation")?;
                let selected = learned.choice(&out)?;
                let matched = known.choice(&out)?;
                let prior = before.replace((selected.action, matched.action));
                let hit = trained.record(&learned, selected, prior.map(|v| v.0), p)?;
                let oracle = specified.record(&known, matched, prior.map(|v| v.1), p)?;
                let uct = preserves(p, played);
                let last = prior.map(|v| preserves(p, v.0));
                let changes = [
                    uct,
                    hit,
                    oracle,
                    hit && !uct,
                    !hit && uct,
                    hit && last == Some(false),
                    !hit && last == Some(true),
                ];
                for (x, b) in total.iter_mut().zip(changes) {
                    *x += u32::from(b);
                }
            }
        }
        for (budget, total, trained, specified) in reports {
            let [uct, hits, reference, gain, loss, recovered, dropped] = total;
            println!(
                "{name} {budget} {uct} {hits} {reference} {gain} {loss} {recovered} {dropped}"
            );
            trained.report(name, budget, "learned");
            specified.report(name, budget, "known");
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cumulative_search_keeps_the_exact_standalone_visit_sequence() -> Result<()> {
        let c = std::f64::consts::SQRT_2;
        for seed in 0..8 {
            let p = Position {
                mixed: seed % 2 != 0,
                ..Position::new(seed)
            };
            for noise in [0., 0.2, 0.45, 0.5] {
                let mut tree = Search::new(
                    p,
                    Config {
                        interior: Interior::Uct { c },
                        ..Config::default()
                    },
                );
                for budget in [10, 50, 100, 500, 1000] {
                    extend(&mut tree, noise, budget)?;
                    let separate = search(p, c, noise, budget)?;
                    let (a, b) = (tree.outcome(), separate.outcome());
                    let mut actions = a.actions();
                    for row in &mut actions {
                        row.new_visits = row.visits;
                    }
                    assert_eq!(actions, b.actions());
                    assert_eq!(a.played_action(), b.played_action());
                    let model = Readout::known(p.mixed, noise);
                    assert_eq!(model.choice(&a)?, model.choice(&b)?);
                }
            }
        }
        Ok(())
    }

    fn probabilities(p: f64) -> Message {
        Message {
            loss: p.ln(),
            win: (-p).ln_1p(),
        }
    }

    #[test]
    fn subsets_match_the_recursion_for_every_missing_pattern() -> Result<()> {
        let mixture: [f64; N] = [0.1, 0.4, 0.3, 0.2];
        let model = Readout {
            positive: [0.15, 0.75],
            log_mass: mixture.map(f64::ln),
        };
        let p = [0.05, 0.4, 0.7, 0.94];
        for seen in 0..1u32 << N {
            let children = p
                .into_iter()
                .enumerate()
                .filter(|(i, _)| seen & (1 << i) != 0)
                .map(|(i, x)| Branch::new(i as u8, probabilities(x)))
                .collect::<Vec<_>>();
            let likelihood = |mask: u32| {
                p.into_iter()
                    .enumerate()
                    .filter(|(i, _)| seen & (1 << i) != 0)
                    .map(|(i, x)| if mask & (1 << i) != 0 { x } else { 1. - x })
                    .product::<f64>()
            };
            let win = mixture
                .into_iter()
                .enumerate()
                .map(|(i, w)| {
                    let sets = (0..1u32 << N).filter(|mask| mask.count_ones() as usize == i + 1);
                    let n = sets.clone().count();
                    w * sets.map(likelihood).sum::<f64>() / n as f64
                })
                .sum::<f64>();
            for (h, a, b) in [(0., 1., 1.), (-0.1, 0.85, 0.25), (0.99, 0.15, 0.75)] {
                let odds = model.reduce(h, &children)?.rank();
                assert!((odds - (a * likelihood(0) / (b * win)).ln()).abs() < 1e-13);
                let mut reverse = children.clone();
                reverse.reverse();
                assert!((model.reduce(h, &reverse)?.rank() - odds).abs() < 1e-13);
            }
        }
        Ok(())
    }

    #[test]
    fn old_likelihood_and_fitted_family_agree_on_a_single_reply() -> Result<()> {
        let model = Readout {
            positive: [0.2, 0.8],
            log_mass: [0., NEG, NEG, NEG],
        };
        for n in 0..=WIDTH {
            let ps = (0..n)
                .map(|a| Branch::new(a, 0.15 + 0.24 * f64::from(a)))
                .collect::<Vec<_>>();
            let rows = ps
                .iter()
                .map(|x| Branch::new(x.action, probabilities(x.value)))
                .collect::<Vec<_>>();
            for h in [-0.6, 0., 0.6] {
                let want = loss_probability(h, &ps)?;
                let odds = model.reduce(h, &rows)?.rank();
                assert!((1. / (1. + (-odds).exp()) - want).abs() < 1e-14);
            }
        }
        let a = Branch::new(0, Message::certain(false));
        assert_eq!(model.reduce(0., &[a])?.rank(), -f64::MAX);
        assert!(model.reduce(0., &[a, a]).is_err());
        assert!(model.reduce(f64::NAN, &[]).is_err());
        let x = Branch::new(
            0,
            Message {
                loss: 0.,
                win: -1600.,
            },
        );
        let rank = model.reduce(0., &[x; N])?.rank();
        assert!((rank + 1600.).abs() < 1e-10);
        Ok(())
    }

    #[test]
    fn solve_disjoint_seeds_and_fit_once_for_all_budgets() -> Result<()> {
        let first = 1_u64 << 32;
        assert!(Observations::default().fit().is_err());
        for mixed in [false, true] {
            let fit = train(first..first + 512, mixed, &Estimate { noise: 0. })?;
            let [loss, win] = fit.positive;
            assert!(loss < 0.01 && win > 0.99);
            if mixed {
                assert_eq!(fit.log_mass.iter().filter(|x| x.is_finite()).count(), N - 1);
            } else {
                assert_eq!(fit.log_mass, [0., NEG, NEG, NEG]);
            }
            for seed in 0..24 {
                let p = Position {
                    mixed,
                    ..Position::new(seed)
                };
                for budget in [4, 10, 50, 100] {
                    let tree = search(p, std::f64::consts::SQRT_2, 0., budget)?;
                    let out = tree.outcome();
                    assert!(preserves(p, fit.choice(&out)?.action));
                }
            }
        }
        Ok(())
    }

    #[test]
    fn readout_never_gets_a_sign_or_label_from_an_unvisited_position() -> Result<()> {
        let model = Readout {
            positive: [0.21, 0.97],
            log_mass: [0.1_f64.ln(), 0.4_f64.ln(), 0.5_f64.ln(), NEG],
        };
        let child = Branch::new(0, Message::UNSEEN);
        for n in 0..=N {
            assert_eq!(model.reduce(0., &vec![child; n])?.rank(), 0.);
        }
        assert!(run(["42", "0"].map(str::to_owned).into_iter()).is_err());
        assert!(run(["42", "12", "NaN"].map(str::to_owned).into_iter()).is_err());
        Ok(())
    }
}
