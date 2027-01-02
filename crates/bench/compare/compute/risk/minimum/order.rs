//! Independently replay both uncertainty allocations from the ordered sampled outcomes.

use super::{Row, estimate};

#[derive(Default, Clone, Copy)]
struct Action {
    count: usize,
    hits: usize,
    calls: usize,
    bound: usize,
}

impl Action {
    fn bounds(self) -> (f64, f64) {
        let p = estimate(self.count, self.hits);
        let second = p * (self.hits + 2) as f64 / (self.count + 3) as f64;
        (p, (second - p * p).sqrt())
    }
}

#[derive(Default)]
struct Rollouts {
    n: usize,
    steps: usize,
    center: f64,
    scatter: f64,
}

impl Rollouts {
    fn add(&mut self, steps: usize, falls: usize) {
        self.n += 1;
        self.steps += steps;
        let loss = (steps + 99 * falls) as f64;
        let gap = loss - self.center;
        self.center += gap / self.n as f64;
        self.scatter += gap * (loss - self.center);
    }

    fn request(&self, menu: &[Action], room: usize) -> Option<usize> {
        if self.n == 0 {
            return None;
        }
        let mut score = ((9801. + self.scatter) / (self.steps * (self.n + 1)) as f64).sqrt();
        let upper = menu
            .iter()
            .map(|item| {
                let (p, s) = item.bounds();
                p + s
            })
            .fold(1., f64::min);
        let mut choice = None;
        for (i, item) in menu.iter().enumerate() {
            let (p, s) = item.bounds();
            let cost = if item.count == 0 {
                item.bound as f64
            } else {
                item.calls as f64 / item.count as f64
            };
            let priority = 99. * s / cost.sqrt();
            if p - s <= upper && item.bound <= room && priority > score {
                choice = Some(i);
                score = priority;
            }
        }
        choice
    }
}

pub fn replay(order: &str, prefix: &str, state: usize, rows: &[Row], cap: usize, ledger: &[usize]) {
    let bridge = rows.len() == 5 * 18;
    let skill = if bridge { 3 } else { 4 };
    let mut actions = vec![
        Action {
            bound: 1,
            ..Default::default()
        };
        skill
    ];
    if bridge || (24..35).contains(&state) {
        let bound = if bridge { 18 - state } else { 35 - state };
        actions.push(Action {
            bound,
            ..Default::default()
        });
    }
    let mut simulations = Rollouts::default();
    let (mut paid, mut probes, mut hits, mut switches) = (0, 0, 0, 0);
    let mut earlier = None;
    let mut forced = prefix.bytes();
    for digits in order.as_bytes().chunks(4) {
        let [code, outcome, length, falls] = <[u8; 4]>::try_from(digits)
            .unwrap()
            .map(|v| char::from(v).to_digit(36).unwrap() as usize);
        let (slot, probe) = (code % 5, code >= 5);
        let room = cap - simulations.steps - paid;
        assert!(room >= 24 && code < 10 && length <= 24 && falls <= length);
        let requested = if let Some(next) = forced.next() {
            assert_eq!(digits[1], next);
            Some(skill)
        } else {
            simulations.request(&actions, room)
        };
        assert_eq!(
            requested,
            probe.then_some(slot),
            "state {state} with {room} left"
        );
        let item = &mut actions[slot];
        let duration = outcome % 18 + 1;
        let fell = outcome / 18;
        assert!(duration <= item.bound && length >= duration && falls >= fell);
        if probe {
            assert_eq!((duration, fell), (length, falls));
            paid += length;
            probes += 1;
        } else {
            simulations.add(length, falls);
        }
        item.count += 1;
        item.calls += duration;
        item.hits += fell;
        hits += falls;
        switches += usize::from(earlier.is_some_and(|prev| prev != probe));
        earlier = Some(probe);
    }
    assert!(forced.next().is_none());
    assert_eq!(
        ledger[..4],
        [probes, paid, simulations.n, simulations.steps]
    );
    assert_eq!((switches, hits), (ledger[8], ledger[15]));
    for (a, item) in actions.iter().enumerate() {
        let row = &rows[5 * state + a];
        assert_eq!((item.count, item.hits), super::counts(row));
        assert_eq!(
            item.calls,
            row.iter().map(|(e, k)| k * e.length).sum::<usize>()
        );
    }
}
