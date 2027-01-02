//! Complete and restricted observations of deterministic, cyclic decision tables.
use arbolearn::{rl::Discrete, rng::Rng};

pub type View = Discrete<usize, usize>;

pub const CASES: [&str; 17] = [
    "s1", "su", "sr", "z1", "zu", "zr", "f1", "fu", "fr", "sp", "mr", "qu", "du", "nr", "hu", "tu",
    "sl",
];

pub struct Entry {
    pub weight: f64,
    pub reward: f64,
    pub child: usize,
}

pub struct Input {
    pub width: usize,
    pub table: Vec<Vec<Option<Entry>>>,
    pub rows: Vec<View>,
    pub streams: Vec<u64>,
    pub seed: u64,
    pub budget: u32,
    pub noise: f64,
    pub single: bool,
    pub chance_child: bool,
}

impl Input {
    pub fn new(name: &str, budget: u32, seed: u64) -> Self {
        assert!(CASES.contains(&name));
        let family = name.as_bytes()[0];
        let shape = name.as_bytes()[1];
        let n = if shape == b'1' { 1 } else { 64 };
        let states = match shape {
            b'r' => 2,
            b'l' => 4096,
            _ => 64,
        };
        let width = if family == b't' { 8 } else { 32 };
        let support = match family {
            b'f' | b'd' => width,
            b't' => 4,
            _ => 8,
        };
        let mut rng = Rng::new(seed);
        let mut menus = Vec::new();
        let mut table = Vec::new();
        for state in 0..states {
            let order: Vec<_> = (0..support)
                .map(|j| (seed as usize % width + 3 * state + 5 * j) % width)
                .collect();
            let mut slots: Vec<_> = (0..width).map(|_| None).collect();
            for (i, &a) in order.iter().enumerate() {
                let weight = match i {
                    0 => {
                        if state % 2 == 0 {
                            0.
                        } else {
                            -0.
                        }
                    }
                    1 => 1. + f64::EPSILON,
                    2 => 2f64.powi(-90),
                    _ => 1. + (rng.next_u64() % 5) as f64,
                };
                slots[a] = Some(Entry {
                    weight,
                    reward: ((rng.next_u64() % 31) as f64 - 15.) / 16.,
                    child: state ^ ((rng.next_u64() & 1) as usize),
                });
            }
            table.push(slots);
            menus.push(order);
        }
        // Extra unreachable states must not change a repeated request.
        let mut rng = Rng::new(seed ^ 0x39ae_4ad5_c8c6_112b);
        let mut streams = Vec::new();
        let rows = (0..n)
            .map(|i| {
                let state = if matches!(shape, b'u' | b'l') {
                    i
                } else {
                    i % 2
                };
                let mut actions = menus[state].clone();
                if matches!(family, b'z' | b'd') {
                    actions.remove(0);
                } else if family == b'q' || (family == b'm' && i + 1 == n) {
                    actions.remove(1);
                }
                rng.shuffle(&mut actions);
                streams.push(rng.next_u64());
                View::new(state, actions)
            })
            .collect();
        Self {
            width,
            table,
            rows,
            streams,
            seed,
            budget,
            noise: if family == b'n' { 0.875 } else { 0. },
            single: family == b'h',
            chance_child: false,
        }
    }

    pub fn requests(&self) -> impl Iterator<Item = (u64, &View)> {
        self.streams.iter().copied().zip(&self.rows)
    }
}
