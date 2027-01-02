//! Time a complete search or reuse the identical inputs to its reverse pass.

use crate::{Panel, csv, device::Device, model::Model};
use arbolearn::rng::Rng;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

fn modes(width: usize) -> &'static [&'static str] {
    if width == 4 {
        &["g", "s", "a"]
    } else {
        &["g", "s", "w", "a"]
    }
}

pub fn paired(p: &Panel, m: &Model, groups: usize) {
    let key = &p.key;
    let then = Instant::now();
    let mut device = Device::new(p, m);
    let init = then.elapsed().as_nanos();
    println!("layout {key} {} {init}", device.bytes);
    let methods = modes(p.map.table.width);
    let expect = (0..p.starts.len())
        .map(|j| p.reference.output(&p.map.table, j).action as u32)
        .collect::<Vec<_>>();
    let mut decisions = vec![];
    for &method in methods {
        device.poison(false);
        let a = device.run(method, true);
        let full = device.check(p, &a);
        let flips = a.iter().zip(&expect).filter(|(l, r)| l != r).count();
        device.poison(true);
        let repeated = device.run(method, false);
        assert_eq!(repeated, a);
        let fixed = device.check(p, &repeated);
        let [v, n, y, e] = std::array::from_fn(|i| full[i].max(fixed[i]));
        println!(
            "check {key} {method} {v:e} {n:e} {y:e} {e:e} {flips} {}",
            csv(&a)
        );
        decisions.push(a);
    }
    let seed = 0xe834b2ee00000000
        + u64::from(p.starts[0].1)
        + ((p.budget as u64) << 44)
        + ((p.starts.len() as u64) << 32)
        + (u64::from(p.features.is_some()) << 43);
    let mut rng = Rng::new(seed);
    let mut order = (0..2 * methods.len()).collect::<Vec<_>>();
    let mut clocks = Vec::with_capacity((groups + 1) * order.len() * 2);
    for group in 0..=groups {
        for j in (1..order.len()).rev() {
            order.swap(j, rng.index(j + 1).unwrap());
        }
        for pass in 0..2 {
            for (j, &i) in order.iter().enumerate() {
                let id = i % methods.len();
                device.reset_actions();
                let start = Instant::now();
                let a = device.run(methods[id], i < methods.len());
                let elapsed = start.elapsed().as_nanos();
                assert_eq!(decisions[id], a);
                clocks.push((group, pass, j, i, elapsed));
            }
            order.reverse();
        }
    }
    for (group, pass, j, i, elapsed) in clocks {
        println!("clock {key} {group} {pass} {j} {i} {elapsed}");
    }
}

fn time_ns() -> u128 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos()
}

pub fn sustain(p: &Panel, m: &Model, name: &str) {
    let mut device = Device::new(p, m);
    assert!(modes(p.map.table.width).contains(&name));
    let expect = device.run(name, true);
    println!("profile {} {name} {}", p.key, csv(&expect));
    let start = time_ns();
    let clock = Instant::now();
    let mut batches = 0usize;
    while clock.elapsed() < Duration::from_millis(2600) {
        assert_eq!(device.run(name, true), expect);
        batches += 1;
    }
    println!(
        "load {} {name} {batches} {start} {} {}",
        p.key,
        time_ns(),
        clock.elapsed().as_nanos()
    );
}
