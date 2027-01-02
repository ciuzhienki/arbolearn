//! One observation can occur in several requests. Reuse requires a fixed model.

use super::{Answer, Input, Inputs, Mode, Rng, black_box};
use crate::draw::{Dense, Packet, immediate};
use arbolearn::rl::planning::{ActionValues, InferenceCounts, Measured, OneStep, Planner};
use arbolearn::root::VisitSampler;

#[derive(Default, PartialEq, Debug)]
pub struct Results {
    pub draws: Vec<Answer>,
    pub calls: InferenceCounts,
    pub paid: usize,
    pub waves: usize,
}

fn lookup(row: Input<'_>, packet: Packet, rng: &mut Rng) -> Answer {
    let scores = packet.slots().iter().map(|&i| row.score(i)).collect();
    packet.finish(scores, rng)
}

fn direct(data: &Inputs, mode: Mode, repeats: usize, seed: u64) -> Results {
    let mut rng = Rng::new(seed);
    let mut out = Results::default();
    let mut cached = Vec::new();
    for pass in 0..repeats {
        for (s, row) in data.rows.iter().enumerate() {
            let input = Input { s, data };
            let mut tape = rng.fork();
            let draws = if mode == Mode::Immediate {
                let before = out.paid;
                let ans = immediate(input, &mut tape, &mut out.paid);
                out.waves += out.paid - before;
                ans
            } else if mode == Mode::Direct {
                let packet = Packet::new(mode, input, &mut tape, None);
                out.paid += packet.slots().len();
                out.waves += 1;
                lookup(input, packet, &mut tape)
            } else {
                if pass == 0 || mode == Mode::Full {
                    let n = row.prior.len();
                    out.paid += n;
                    out.waves += 1;
                    let full = Dense::new(input, (0..n).map(|i| input.score(i)).collect());
                    if mode == Mode::Full {
                        out.draws.push(full.answer(&mut tape));
                        continue;
                    }
                    cached.push(full);
                }
                cached[s].answer(&mut tape)
            };
            out.draws.push(draws);
        }
    }
    out
}

fn mask(data: &Inputs, repeats: usize, seed: u64) -> Results {
    let mut rng = Rng::new(seed);
    let mut out = Results::default();
    let mut planner = Planner::new(
        Measured::new(ActionValues::new(|&s: &usize, a| data.score(s, a))),
        1,
    );
    for _ in 0..repeats {
        for (s, row) in data.rows.iter().enumerate() {
            let input = Input { s, data };
            let mut tape = rng.fork();
            let plan = Packet::new(Mode::Mask, input, &mut tape, None);
            let mut paid = vec![false; row.prior.len()];
            for &i in plan.slots() {
                paid[i] = true;
            }
            planner.spec.exclude.clear();
            planner
                .spec
                .exclude
                .extend((0..paid.len()).filter(|&i| !paid[i]));
            let values = planner
                .one_step()
                .values(&[&row.root])
                .unwrap()
                .pop()
                .unwrap();
            let mut raw = vec![f64::NAN; paid.len()];
            for &(i, q) in &values.values {
                raw[i] = q;
            }
            let replies = plan
                .slots()
                .iter()
                .map(|&i| input.reply(i, raw[i]))
                .collect();
            out.waves += 1;
            out.paid += plan.slots().len();
            out.draws.push(plan.finish(replies, &mut tape));
        }
    }
    out.calls = planner.evaluator.counts();
    out
}

fn one_step(data: &Inputs, mode: Mode, batch: usize, repeats: usize, seed: u64) -> Results {
    let mut rng = Rng::new(seed);
    let mut out = Results::default();
    let n = data.rows.len();
    let mut model = Measured::new(ActionValues::new(|&s: &usize, a| data.score(s, a)));
    let mut policy = OneStep::new(&mut model);
    let mut cache: Vec<Dense> = Vec::new();
    let mut indices: Vec<VisitSampler> = if mode == Mode::Reuse {
        data.rows
            .iter()
            .map(|r| r.prior.iter().copied().collect())
            .collect()
    } else {
        Vec::new()
    };
    for pass in 0..repeats {
        for start in (0..n).step_by(batch) {
            let end = (start + batch).min(n);
            let rows = &data.rows[start..end];
            if mode == Mode::Cache && pass > 0 {
                for full in &cache[start..end] {
                    out.draws.push(full.answer(&mut rng.fork()));
                }
                continue;
            }
            out.waves += 1;
            if matches!(mode, Mode::All | Mode::Ordinary | Mode::Cache) {
                let dense = if mode == Mode::Ordinary {
                    let obs = rows.iter().map(|r| &r.root).collect::<Vec<_>>();
                    policy
                        .values(&obs)
                        .unwrap()
                        .into_iter()
                        .map(|v| v.values.into_iter().map(|(_, q)| q).collect::<Vec<_>>())
                        .collect::<Vec<_>>()
                } else {
                    let requests = rows
                        .iter()
                        .map(|r| (&r.root, r.root.actions.as_slice()))
                        .collect::<Vec<_>>();
                    policy.values_at(&requests).unwrap()
                };
                for (j, values) in dense.into_iter().enumerate() {
                    let input = Input { s: start + j, data };
                    out.paid += values.len();
                    let replies = values
                        .into_iter()
                        .enumerate()
                        .map(|(i, q)| input.reply(i, q))
                        .collect();
                    let full = Dense::new(input, replies);
                    out.draws.push(full.answer(&mut rng.fork()));
                    if mode == Mode::Cache {
                        cache.push(full);
                    }
                }
                continue;
            }

            let packets: Vec<_> = (start..end)
                .map(|s| {
                    let input = Input { s, data };
                    let mut tape = rng.fork();
                    let packet = Packet::new(mode, input, &mut tape, indices.get_mut(s));
                    (packet, tape)
                })
                .collect();
            let requests: Vec<_> = rows
                .iter()
                .zip(&packets)
                .map(|(row, (packet, _))| (&row.root, packet.slots()))
                .collect();
            let q = policy.values_at(&requests).unwrap();
            for (j, ((packet, mut tape), values)) in packets.into_iter().zip(q).enumerate() {
                let input = Input { s: start + j, data };
                out.paid += values.len();
                let replies = packet
                    .slots()
                    .iter()
                    .zip(values)
                    .map(|(&i, q)| input.reply(i, q))
                    .collect();
                out.draws.push(packet.finish(replies, &mut tape));
            }
        }
    }
    out.calls = model.counts();
    out
}

pub fn run(data: &Inputs, mode: Mode, batch: usize, repeats: usize, seed: u64) -> Results {
    let data = black_box(data);
    match mode {
        Mode::Direct | Mode::Full | Mode::DirectCache | Mode::Immediate => {
            direct(data, mode, repeats, seed)
        }
        Mode::Mask => mask(data, repeats, seed),
        _ => one_step(data, mode, batch, repeats, seed),
    }
}
