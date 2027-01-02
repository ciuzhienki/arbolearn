//! Compare equal numbers of two-offer searches with fixed coverage.

#[path = "../src/tasks.rs"]
mod tasks;

use arbolearn::{
    model::{self, ModelSearch, Prediction},
    rl::{
        Discrete,
        planning::{Measured, Model},
    },
    rng::Rng,
    search::{Config, Interior, Noise, RootPolicy, Spec},
};
use std::{
    io::{self, BufRead, BufWriter, Write},
    rc::Rc,
    time::Instant,
};
use tasks::{Input, Pool};

type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
const POOL: usize = 8;
const METHODS: [&str; 16] = [
    "zero", "first", "w2", "w4", "w8", "w16", "perfect", "low", "value", "shift", "random", "ties",
    "direct", "one", "single", "stand",
];
type Values = [[u128; 33]; 33];

fn choose(n: usize, k: usize) -> u128 {
    (1..=k).fold(1, |x, i| x * (n - k + i) as u128 / i as u128)
}

fn expected_gains() -> Values {
    let mut mass = [[0_u128; 17]; 33];
    for (s, row) in mass.iter_mut().enumerate() {
        for (h, x) in row.iter_mut().enumerate() {
            *x = choose(s + h, h) * choose(48 - s - h, 16 - h);
        }
    }
    // All table entries have the same positive multiplier. Compare the integer numerators directly.
    let mut table = [[0; 33]; 33];
    for (a, row) in table.iter_mut().enumerate() {
        for (b, v) in row.iter_mut().enumerate().take(a + 1) {
            for (i, &x) in mass[a].iter().enumerate() {
                for (j, &y) in mass[b].iter().enumerate() {
                    *v += (b + j).saturating_sub(a + i) as u128 * x * y;
                }
            }
        }
    }
    table
}

fn count(value: f64) -> Result<u8> {
    let x = value * (16. / 9.);
    if !(0.0..=16.0).contains(&x.round()) || (x - x.round()).abs() > 1e-7 {
        return Err("forecast outside count grid".into());
    }
    Ok(x.round() as u8)
}

fn leaders(q: &[f64], r: &[f64]) -> Result<(u8, u8)> {
    let (mut first, mut second) = (0, 0);
    for (&x, &y) in q.iter().zip(r) {
        let score = count(x)? + count(y)?;
        second = second.max(first.min(score));
        first = first.max(score);
    }
    Ok((first, second))
}

fn assign(counts: &[(u8, u8)], name: &str, seed: u64, table: &Values) -> Result<[u8; POOL]> {
    let mut plan = [0; POOL];
    let m = counts.iter().filter(|&&pair| pair == (32, 32)).count();
    if matches!(name, "direct" | "stand") {
        for k in plan.iter_mut().take(m) {
            *k = if name == "direct" { 2 } else { 1 };
        }
        return Ok(plan);
    }
    let mut order = Vec::new();
    for (i, &(a, b)) in counts.iter().enumerate() {
        if matches!(name, "perfect" | "ties") {
            plan[i] = 2 * u8::from(a == b && (name == "ties" || a == 32));
        } else if name == "value" {
            let gain = table[a as usize][b as usize];
            if gain > 0 {
                order.push((std::cmp::Reverse(gain), i));
            }
        } else if a == b {
            order.push((std::cmp::Reverse(u128::from(33 - a)), i));
        }
    }
    if !matches!(name, "perfect" | "ties") {
        if order.len() < m {
            return Err("too few eligible menus".into());
        }
        order.sort_unstable();
        for &(_, i) in order.iter().take(m) {
            plan[i] = if name == "single" { 1 } else { 2 };
        }
    }
    if name == "shift" {
        plan.rotate_left(1);
    }
    if name == "random" {
        Rng::new(seed ^ 0xd1b54a32d192ed03).shuffle(&mut plan);
    }
    Ok(plan)
}

struct Decision {
    action: usize,
    head: usize,
    visits: u64,
    initial: usize,
    recurrent: usize,
    hits: Vec<u8>,
    readout_ns: u128,
}

fn play(input: &Input, width: u8, name: &str) -> Result<Decision> {
    let mut model = Measured::new(input.blended.as_ref());
    let obs = Discrete::new(input.state, (0..input.q.len()).collect::<Vec<_>>());
    let mut roots = Vec::new();
    model.initial(&[&obs], &mut roots);
    let Prediction::Decision {
        handle,
        player,
        value,
        actions,
        priors,
    } = roots.pop().ok_or("no root")?
    else {
        return Err("expected decision".into());
    };
    let mut offered = actions
        .into_iter()
        .zip(priors)
        .map(|(i, p)| {
            let x = count(*input.q.get(i).ok_or("missing q")?)?
                + count(*input.r.get(i).ok_or("missing r")?)?;
            Ok((i, p, x))
        })
        .collect::<Result<Vec<_>>>()?;
    offered.sort_by_key(|e| (std::cmp::Reverse(e.2), e.0));
    let &(mut action, _, peak) = offered.first().ok_or("empty menu")?;
    let mut head = action;
    let mut visits = 0;
    let mut hits = Vec::with_capacity(width.into());
    let mut readout_ns = 0;
    if width == 0 {
        if name != "first" {
            let tied = offered.iter().take_while(|x| x.2 == peak).count();
            let slot = Rng::new(input.seed).index(tied).ok_or("empty tie")?;
            action = offered.get(slot).ok_or("bad tie draw")?.0;
        }
        head = action;
    } else {
        let config = Config {
            seed: input.seed,
            search_single_action: width == 1,
            interior: Interior::Puct {
                c: 0.4,
                fpu: 0.2,
                loss: None,
            },
            ..Config::default()
        };
        let mut best = None;
        let choices = offered.get(..usize::from(width)).ok_or("too few offers")?;
        for pair in choices.chunks(2) {
            let root = Prediction::Decision {
                handle,
                player,
                value,
                actions: pair.iter().map(|e| e.0).collect(),
                priors: pair.iter().map(|e| e.1).collect(),
            };
            let mut tree = ModelSearch::new(&root, config)?;
            tree.begin(Spec {
                noise: Noise::Zero,
                root: RootPolicy::Halving { candidates: 2 },
                ..Spec::halving(if width == 1 { 2 } else { 4 })
            })?;
            model::single(&mut tree, &mut model, 1, || false)?;
            let result = tree.outcome();
            if visits == 0 {
                head = result.played_action().ok_or("missing first choice")?;
            }
            visits += result.visits().1;
            let start = Instant::now();
            for &(i, _, s) in pair {
                let edge = result
                    .root_node()
                    .edges()
                    .find(|e| e.action == i)
                    .ok_or("missing candidate")?;
                if edge.visits != 2 {
                    return Err("wrong evidence budget".into());
                }
                let q = *input.q.get(i).ok_or("missing q")?;
                let v = count((edge.value().ok_or("no value")? - 0.95 * q) / 0.05)?;
                hits.push(v);
                let score = s + v;
                if best.is_none_or(|b| score > b) {
                    best = Some(score);
                    action = i;
                }
            }
            if width == 1 {
                let &(alternative, _, score) = offered.get(1).ok_or("missing alternative")?;
                if 50 * (u16::from(score) + 1) > 34 * (u16::from(best.ok_or("missing score")?) + 1)
                {
                    action = alternative;
                }
            }
            readout_ns += start.elapsed().as_nanos();
        }
    }
    let measured = model.counts();
    Ok(Decision {
        action,
        head,
        visits,
        initial: measured.initial_rows,
        recurrent: measured.recurrent_rows,
        hits,
        readout_ns,
    })
}

fn order(index: usize) -> [usize; 16] {
    [0, 1, 15, 2, 14, 3, 13, 4, 12, 5, 11, 6, 10, 7, 9, 8].map(|slot| (index % 16 + slot) % 16)
}

fn collect(
    out: &mut impl Write,
    panel: &str,
    index: usize,
    seed: u64,
    table: &Values,
) -> Result<()> {
    let pool = Pool::draw("contracts", seed)?;
    let mut batches = Vec::new();
    for slot in order(index) {
        let name = *METHODS.get(slot).ok_or("unknown policy")?;
        let start = Instant::now();
        let widths = if matches!(name, "zero" | "first") {
            [0; POOL]
        } else if name == "one" {
            [1; POOL]
        } else if let Some(k) = name.strip_prefix('w') {
            [k.parse()?; POOL]
        } else {
            let counts = pool
                .inputs
                .iter()
                .map(|x| leaders(&x.q, &x.r))
                .collect::<Result<Vec<_>>>()?;
            assign(&counts, name, seed, table)?
        };
        let assignment = start.elapsed().as_nanos();
        let decisions = pool
            .inputs
            .iter()
            .zip(widths)
            .map(|(x, n)| play(x, n, name))
            .collect::<Result<Vec<_>>>()?;
        batches.push((name, start.elapsed().as_nanos(), assignment, decisions));
    }
    writeln!(
        out,
        "P\t{panel}\t{index}\t{seed}\t{}\t{}",
        pool.fit_ns, pool.observations
    )?;
    for input in &pool.inputs {
        if Rc::ptr_eq(&input.model, &input.blended) {
            return Err("missing mean prior".into());
        }
        write!(out, "R\t{}", input.seed)?;
        for row in [&input.q, &input.r] {
            for (i, value) in row.iter().enumerate() {
                write!(out, "{}{value}", if i == 0 { '\t' } else { ',' })?;
            }
        }
        let (root, offers) = input.blended.nodes().split_first().ok_or("missing root")?;
        write!(out, "\t{}\t", root.value)?;
        for (i, offer) in offers.iter().enumerate() {
            let hits = 16. * offer.edges.first().ok_or("missing payment")?.reward;
            write!(out, "{}{hits}", if i == 0 { "" } else { "," })?;
        }
        writeln!(out)?;
    }
    for (name, ns, assignment, decisions) in batches {
        write!(
            out,
            "D\t{name}\t{ns}\t{assignment}\t{}",
            decisions.iter().map(|d| d.readout_ns).sum::<u128>()
        )?;
        for d in decisions {
            write!(
                out,
                "\t{},{},{},{},{}",
                d.action, d.visits, d.initial, d.recurrent, d.head
            )?;
            for x in d.hits {
                write!(out, ",{x}")?;
            }
        }
        writeln!(out)?;
    }
    Ok(())
}

fn main() -> Result<()> {
    let mut out = BufWriter::new(io::stdout().lock());
    let start = Instant::now();
    let table = expected_gains();
    write!(out, "V\t{}", start.elapsed().as_nanos())?;
    for (a, row) in table.iter().enumerate() {
        for v in row.iter().take(a + 1) {
            write!(out, "\t{v}")?;
        }
    }
    writeln!(out)?;
    for line in io::stdin().lock().lines() {
        let text = line?;
        let fields = text.split('\t').collect::<Vec<_>>();
        let &[panel, index, seed] = fields.as_slice() else {
            return Err("invalid job".into());
        };
        collect(&mut out, panel, index.parse()?, seed.parse()?, &table)?;
    }
    out.flush()?;
    Ok(())
}

#[test]
fn compare_three_rules_at_one_search() -> Result<()> {
    let table = expected_gains();
    let scores = [
        (32, 32),
        (31, 31),
        (25, 24),
        (32, 31),
        (32, 30),
        (31, 28),
        (32, 24),
        (29, 28),
    ];
    assert_eq!(leaders(&[9., 9.], &[9., 9.])?, (32, 32));
    assert_eq!(leaders(&[9., 9.], &[8.4375, 8.4375])?, (31, 31));
    assert!(count(9. - 1e-11).is_ok());
    assert!(count(8.75).is_err());
    assert!(table[31][31] > table[28][27]);
    assert!(table[28][27] > table[32][32]);
    assert_eq!(table[32][16], 0);
    for (name, index) in [("low", 1), ("perfect", 0), ("value", 1)] {
        let plan = assign(&scores, name, 3, &table)?;
        assert_eq!(plan.iter().sum::<u8>(), 2);
        assert_eq!(plan[index], 2);
    }
    let mut pool = scores;
    pool[1] = (28, 27);
    assert_ne!(
        assign(&pool, "low", 3, &table)?,
        assign(&pool, "value", 3, &table)?
    );
    Ok(())
}

#[test]
fn second_visits_reveal_the_payment() -> Result<()> {
    use arbolearn::rl::{
        mdp::{Branch, Mdp},
        planning::FiniteModel,
    };
    let mut states = vec![(1..=4).map(|i| vec![Branch::new(1., i, 0.)]).collect()];
    for (i, p) in [0.25, 0.5, 0., 1.].into_iter().enumerate() {
        states.push(vec![
            vec![Branch::new(1., i + 1, p)],
            vec![],
            vec![],
            vec![],
        ]);
    }
    let mut prior = vec![vec![1., 0., 0., 0.]; 5];
    prior[0] = vec![1.; 4];
    let model = Rc::new(FiniteModel::with_policy(
        &Mdp::new(0, states)?,
        0.9,
        &[9., 10., 10., 10., 10.],
        &prior,
    )?);
    let input = Input {
        state: 0,
        seed: 1,
        q: vec![9.; 4],
        r: vec![9.; 4],
        model: model.clone(),
        blended: model,
    };
    assert_eq!(play(&input, 0, "first")?.action, 0);
    let d = play(&input, 1, "one")?;
    assert_eq!((d.action, d.head, d.initial, d.recurrent), (1, 0, 1, 2));
    let d = play(&input, 2, "low")?;
    assert_eq!((d.action, d.head, d.initial, d.recurrent), (1, 1, 1, 4));
    let d = play(&input, 4, "w4")?;
    assert_eq!((d.action, d.initial, d.recurrent), (3, 1, 8));
    assert_eq!(d.hits, [4, 8, 0, 16]);
    Ok(())
}
