//! Hold forecasts and menu values fixed while changing the discount on payments.

#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        mdp::{Branch, Mdp},
        planning::{FiniteModel, Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use std::{
    cmp::Reverse,
    io::{self, BufRead, BufWriter, Write},
    rc::Rc,
    time::Instant,
};
use tasks::{Input, Pool};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const POOL: usize = 8;
type Plan = [u8; POOL];
include!(env!("TRANSFER_SCHEDULER"));

fn compile(q: &[f64], r: &[f64], payments: &[f64], g: f64) -> Result<FiniteModel> {
    let mut states = vec![
        (1..=q.len())
            .map(|id| vec![Branch::new(1., id, 0.)])
            .collect(),
    ];
    for (i, p) in payments.iter().enumerate() {
        let mut row = vec![vec![Branch::new(1., i + 1, 9. * (1. - g) * p / g)]];
        row.resize_with(q.len(), Vec::new);
        states.push(row);
    }
    let mdp = Mdp::new(0, states)?;
    let mut critic = vec![q.iter().copied().fold(f64::NEG_INFINITY, f64::max)];
    critic.extend(q.iter().map(|value| value / g));
    let mean = q
        .iter()
        .zip(r)
        .map(|(a, b)| (a + b) / 2.)
        .collect::<Vec<_>>();
    let mut priors = vec![
        tasks::standardize(&mean)
            .into_iter()
            .map(f64::exp)
            .collect(),
    ];
    let mut only_action = vec![1.];
    only_action.resize(q.len(), 0.);
    priors.resize(q.len() + 1, only_action);
    Ok(FiniteModel::with_policy(&mdp, g, &critic, &priors)?)
}

fn payments(input: &Input) -> Result<Vec<f64>> {
    input
        .blended
        .nodes()
        .iter()
        .skip(1)
        .map(|node| Ok(node.edges.first().ok_or("no payment")?.reward))
        .collect()
}

struct Decision {
    action: usize,
    visits: u64,
    initial: usize,
    recurrent: usize,
    extra: u128,
    first: Option<usize>,
}

fn play(input: &Input, source: &FiniteModel, n: u8, mix: Option<f64>) -> Result<Decision> {
    let mut model = Measured::new(source);
    let obs = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let root = roots.pop().ok_or("missing prediction")?;
    let (action, visits, extra, first) = if n == 0 {
        let Prediction::Decision {
            actions, priors, ..
        } = root
        else {
            return Err("not a decision".into());
        };
        let best = priors.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let ties = actions
            .into_iter()
            .zip(priors)
            .filter_map(|(a, p)| (p == best).then_some(a))
            .collect::<Vec<_>>();
        let idx = Rng::new(input.seed).index(ties.len()).ok_or("empty tie")?;
        (
            *ties.get(idx).ok_or("invalid draw")?,
            0,
            0,
            ties.first().copied(),
        )
    } else {
        let config = Config {
            seed: input.seed,
            interior: Interior::Puct {
                c: 0.4,
                fpu: 0.2,
                loss: None,
            },
            ..Config::default()
        };
        let mut tree = ModelSearch::new(&root, config)?;
        tree.begin(Spec {
            noise: Noise::Zero,
            root: RootPolicy::Halving { candidates: 2 },
            ..Spec::halving(u32::from(n))
        })?;
        model::single(&mut tree, &mut model, 1, || false)?;
        let result = tree.outcome();
        let mut action = result.played_action().ok_or("no action")?;
        let mut extra = 0;
        let mut first = None;
        if let Some(w) = mix {
            let start = Instant::now();
            let mut pair = result
                .root_node()
                .edges()
                .filter(|x| x.visits > 0)
                .collect::<Vec<_>>();
            pair.sort_by(|a, b| b.prior.total_cmp(&a.prior).then(a.action.cmp(&b.action)));
            let [a, b] = pair.as_slice() else {
                return Err("expected two contenders".into());
            };
            let mean = |i: usize| {
                input
                    .q
                    .get(i)
                    .zip(input.r.get(i))
                    .map(|(x, y)| (x + y) / 2.)
                    .ok_or("missing forecast")
            };
            let (x, y) = (mean(a.action)?, mean(b.action)?);
            let (u, v) = (
                a.value().ok_or("missing left")?,
                b.value().ok_or("missing right")?,
            );
            let rerank = |weight: f64| {
                let left = (1. - weight) * x + weight * u;
                let right = (1. - weight) * y + weight * v;
                if right > left + 1e-8 {
                    b.action
                } else {
                    a.action
                }
            };
            action = rerank(w);
            first = Some(rerank(0.));
            extra = start.elapsed().as_nanos();
        }
        (action, result.visits().1, extra, first)
    };
    let count = model.counts();
    Ok(Decision {
        action,
        visits,
        initial: count.initial_rows,
        recurrent: count.recurrent_rows,
        extra,
        first,
    })
}

fn bills(
    out: &mut impl Write,
    pool: &Pool,
    g: u8,
    offset: usize,
    choice: &str,
    weights: &[f64],
) -> Result<()> {
    let start = Instant::now();
    let models = pool
        .inputs
        .iter()
        .map(|x| compile(&x.q, &x.r, &payments(x)?, f64::from(g) / 100.))
        .collect::<Result<Vec<_>>>()?;
    let prep = start.elapsed().as_nanos();
    let mut names = if g == 90 {
        vec!["zero", "native", "1", "2", "3", "4"]
    } else {
        vec!["zero", "native", choice, "protected", "exact"]
    };
    let count = names.len();
    names.rotate_left(offset % count);
    let mut batches = Vec::new();
    for name in names {
        let mix = name.parse::<u8>().ok().map(|i| f64::from(i) / 4.);
        let begin = Instant::now();
        let (levels, schedule_ns) = match name {
            "protected" | "exact" => {
                let plan = schedule(
                    pool.inputs.iter().map(|x| gains(x, weights)),
                    name == "protected",
                )?;
                (plan, begin.elapsed().as_nanos())
            }
            "zero" => ([0; POOL], 0),
            _ => ([2; POOL], 0),
        };
        let decisions = pool
            .inputs
            .iter()
            .zip(&models)
            .zip(levels)
            .map(|((input, source), level)| play(input, source, level * 16, mix))
            .collect::<Result<Vec<_>>>()?;
        let ns = begin.elapsed().as_nanos();
        batches.push((name, ns, schedule_ns, decisions));
    }
    writeln!(out, "G\t{g}\t{prep}")?;
    for (name, ns, assign, d) in batches {
        write!(
            out,
            "D\t{name}\t{ns}\t{assign}\t{}",
            d.iter().map(|e| e.extra).sum::<u128>()
        )?;
        for x in d {
            write!(
                out,
                "\t{},{},{},{}",
                x.action, x.visits, x.initial, x.recurrent
            )?;
            if let Some(first) = x.first {
                write!(out, ",{first}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn collect(
    out: &mut impl Write,
    panel: &str,
    index: usize,
    seed: u64,
    choice: &str,
    weights: &[f64],
) -> Result<()> {
    let pool = Pool::draw("contracts", seed)?;
    writeln!(
        out,
        "P\t{panel}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for input in &pool.inputs {
        if Rc::ptr_eq(&input.model, &input.blended) {
            return Err("missing prior".into());
        }
        write!(out, "R\t{}", input.seed)?;
        for row in [&input.q, &input.r] {
            for (i, v) in row.iter().enumerate() {
                write!(out, "{}{v}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let [_, a, b, c] = gains(input, weights)?;
        let estimate = input
            .blended
            .nodes()
            .first()
            .ok_or("missing estimate")?
            .value;
        write!(out, "\t{a},{b},{c}\t{estimate}\t")?;
        for (i, p) in payments(input)?.iter().enumerate() {
            write!(out, "{}{}", if i == 0 { "" } else { "," }, 16. * p)?;
        }
        writeln!(out)?;
    }
    if panel.starts_with("blind-") {
        if !matches!(choice, "1" | "2" | "3" | "4") {
            return Err("invalid chosen weight".into());
        }
        for g in if index % 2 == 0 { [65, 99] } else { [99, 65] } {
            bills(out, &pool, g, index, choice, weights)?;
        }
    } else if matches!(panel, "dev" | "validation") && choice == "-" {
        bills(out, &pool, 90, index, choice, weights)?;
    } else {
        return Err("unexpected panel".into());
    }
    Ok(())
}

fn main() -> Result<()> {
    let coefficients = include_str!("../benefit/coefficients.tsv")
        .lines()
        .find_map(|line| line.strip_prefix("contracts\t32\t"))
        .ok_or("missing weights")?;
    let weights = coefficients
        .split('\t')
        .map(str::parse)
        .collect::<std::result::Result<Vec<f64>, _>>()?;
    if weights.len() != 21 {
        return Err("invalid weights".into());
    }
    let mut out = BufWriter::new(io::stdout().lock());
    for line in io::stdin().lock().lines() {
        let line = line?;
        let fields = line.split('\t').collect::<Vec<_>>();
        let &[panel, index, seed, choice] = fields.as_slice() else {
            return Err("invalid job".into());
        };
        collect(
            &mut out,
            panel,
            index.parse()?,
            seed.parse()?,
            choice,
            &weights,
        )?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn identical_forecasts_need_not_give_identical_search_actions() -> Result<()> {
    let q = vec![6.75, 5.625];
    let r = vec![6.75, 6.75];
    let rates = [0.5, 1.];
    let short = Rc::new(compile(&q, &r, &rates, 0.65)?);
    let long = Rc::new(compile(&q, &r, &rates, 0.99)?);
    let input = Input {
        q,
        r,
        state: 0,
        seed: 1,
        model: short,
        blended: long,
    };
    assert_eq!(play(&input, &input.model, 32, None)?.action, 1);
    assert_eq!(play(&input, &input.blended, 32, None)?.action, 0);
    let blended = play(&input, &input.model, 32, Some(0.5))?;
    assert_eq!(
        (blended.initial, blended.recurrent, blended.action),
        (1, 32, 1)
    );
    assert_eq!(blended.first, Some(0));
    assert_eq!(play(&input, &input.blended, 0, None)?.action, 0);
    Ok(())
}

#[test]
fn stable_ties_need_the_discrete_forecast_grid() -> Result<()> {
    for delta in [0., 1.5e-8, 9. / 32.] {
        let mut q = vec![0.; 32];
        q[0] = 8.;
        q[1] = 8. + delta;
        let model = Rc::new(compile(&q, &q, &[0.5; 32], 0.65)?);
        let input = Input {
            r: q.clone(),
            q,
            state: 0,
            seed: 1,
            model: model.clone(),
            blended: model.clone(),
        };
        let stable = play(&input, &model, 0, None)?.first;
        let zero_weight = play(&input, &model, 32, Some(0.5))?.first;
        assert_eq!(stable, Some(usize::from(delta > 1e-7)));
        assert_eq!(zero_weight, Some(usize::from(delta > 0.)));
    }
    Ok(())
}
