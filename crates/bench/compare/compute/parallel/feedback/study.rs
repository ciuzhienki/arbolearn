//! Read one panel, seed, task and method list per stdin row.

mod estimator;
mod fit;
mod pairs;
#[path = "../../../../../../examples/posterior/sampler.rs"]
pub mod sampler;
mod signals;
mod tasks;

use fit::{STOPS, fit, kl, parameters};
use signals::{Sample, subtract};
use std::io::BufRead;
use tasks::{Airfoil, Query, World, dot, normalize};

fn risk(prefix: &str, world: &World, method: &str, power: f64) {
    let n = world.train.len();
    let mut values = [0.; 7];
    let mut errors = Vec::new();
    let mut count = 0;
    for q in &world.train {
        let pi = &q.truth;
        let r = match power {
            0. => q.menu.p.clone(),
            1. => pi.clone(),
            _ => normalize(
                q.menu
                    .p
                    .iter()
                    .zip(&q.teacher)
                    .map(|(a, &m)| a * (m as f64 / q.menu.high as f64).powf(power))
                    .collect(),
            ),
        };
        let sample = Sample::new(q);
        count += sample.paid.len();
        let g = sample.gradient(method, &r);
        let truth = subtract(r.clone(), pi);
        let mut mass = 0.;
        let mut negative = 0.;
        for (&a, &b) in r.iter().zip(&g) {
            mass += a - b;
            negative += (b - a).max(0.);
        }
        assert!((mass - 1.).abs() < 1e-9);
        let e = subtract(g, &truth);
        let error = e.iter().map(|x| x * x).sum::<f64>();
        let grad = parameters(&q.menu, &truth);
        let noise = parameters(&q.menu, &e);
        errors.push(error);
        values[0] += kl(pi, &r);
        values[1] += error;
        values[2] += dot(&noise, &noise);
        values[3] += dot(&grad, &grad);
        values[4] += dot(&grad, &noise);
        values[5] += negative;
        values[6] += f64::from(negative > 1e-13);
    }
    errors.sort_by(f64::total_cmp);
    let [loss, risk, variance, signal, inner, negative, frequency] = values.map(|v| v / n as f64);
    println!(
        "{prefix}\t{method}\t{power}\t{count}\t{loss}\t{risk}\t{variance}\t{signal}\t{inner}\t{negative}\t{frequency}\t{}\t{}",
        errors[(99 * n).div_ceil(100) - 1],
        errors[n - 1]
    );
}

fn dump(prefix: &str, rows: &[Query], test: bool) {
    for (j, q) in rows.iter().enumerate() {
        let sample = Sample::new(q);
        for (i, features) in q.menu.features.iter().enumerate() {
            let paid = usize::from(!test && sample.labels().binary_search(&i).is_ok());
            let f = features.map(|v| v.to_string()).join(",");
            let id = q.ids.get(i).map_or(-1, |&t| t as i64);
            println!(
                "{prefix}\t{}\t{j}\t{i}\t{id}\t{paid}\t{}\t{}\t{}\t{}\t{f}",
                usize::from(test),
                q.menu.count[i],
                q.menu.low,
                q.menu.high,
                q.teacher[i]
            );
        }
    }
}

fn main() {
    let air = std::env::args().nth(1).map(|p| Airfoil::load(&p));
    for line in std::io::stdin().lock().lines() {
        let line = line.unwrap();
        let mut fields = line.split_whitespace();
        let kind = fields.next().unwrap();
        let panel: usize = fields.next().unwrap().parse().unwrap();
        let seed: u64 = fields.next().unwrap().parse().unwrap();
        let case = fields.next().unwrap();
        assert!(panel < 4);
        let prefix = format!("{panel}\t{seed}\t{case}");
        let steps = if kind == "risk" {
            128
        } else {
            *STOPS.last().unwrap()
        };
        let world = World::new(
            case,
            seed,
            air.as_ref().filter(|_| case == "airfoil"),
            panel,
            steps,
        );
        match kind {
            "fit" | "risk" => {
                for arg in fields {
                    let (method, rate) = arg.split_once('@').unwrap();
                    let rate: f64 = rate.parse().unwrap();
                    if kind == "fit" {
                        fit(&prefix, &world, method, rate);
                    } else {
                        risk(&prefix, &world, method, rate);
                    }
                }
            }
            "dump" => {
                dump(&prefix, &world.train, false);
                dump(&prefix, &world.test, true);
            }
            _ => panic!("unknown job {kind}"),
        }
    }
}
