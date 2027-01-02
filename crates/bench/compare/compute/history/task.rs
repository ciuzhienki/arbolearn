//! Fixed contexts prevent training transitions from reaching a held-out observation.

pub const TRAIN: usize = 30;
pub const STATES: usize = 66;
pub const ACTIONS: usize = 3;
pub const GAMMA: f64 = 0.95;
pub type Row = [f64; ACTIONS];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    Dispatch,
    Reserve,
    Service,
}

#[derive(Clone, Copy)]
pub struct Sample {
    pub reward: f64,
    pub next: Option<usize>,
}

fn state(row: usize) -> [f64; 3] {
    let index = [0, 4, 8, 12, 16, 2, 6, 10, 14, -1, 17][row / 6];
    [
        f64::from(index) / 16.,
        (row / 2 % 3) as f64,
        (row % 2) as f64,
    ]
}

pub fn features(row: usize) -> [f64; 3] {
    let [x, t, s] = state(row);
    [2. * x - 1., t - 1., 2. * s - 1.]
}

// Indexed SplitMix64 draws allow exact replay from a seed and update count.
pub fn draw(seed: u64, index: usize) -> f64 {
    let mut z = seed.wrapping_add((index as u64 + 1).wrapping_mul(0x9e37_79b9_7f4a_7c15));
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((z ^ (z >> 31)) >> 11) as f64 / (1u64 << 53) as f64
}

impl Task {
    pub fn batch(self, replay: u64, update: usize) -> [[Sample; ACTIONS]; TRAIN] {
        std::array::from_fn(|row| {
            let [x, t, s] = state(row);
            std::array::from_fn(|action| {
                let a = action as f64;
                let p = match self {
                    Self::Dispatch => 0.35 + 0.20 * s - 0.25 * x + (0.09 + 0.16 * x) * a,
                    Self::Reserve => 0.80 - 0.18 * x + 0.12 * s - (0.06 + 0.22 * x) * a,
                    Self::Service => {
                        0.19 + 0.44 * s - 0.12 * x
                            + (0.28 - 0.10 * s) * f64::from(action > 0)
                            + (0.26 - 0.15 * s) * f64::from(action == 2)
                    }
                };
                assert!((0. ..1.).contains(&p));
                let ticket = draw(replay, (update * TRAIN + row) * ACTIONS + action);
                let y = f64::from(ticket < p);
                let reward = match self {
                    Self::Dispatch => {
                        (1. + 0.15 * t) * y - 0.08 * a * a - 0.06 * a - 0.08 * (1. - s)
                    }
                    Self::Reserve => {
                        (0.14 + 0.055 * x) * a - 0.03 * a * (a - 1.) + 0.38 * s
                            - (1. - y) * (0.25 + 0.25 * t)
                    }
                    Self::Service => {
                        (0.6 + 0.4 * x) * y - [0., 0.19, 0.44][action] + 0.12 * s - 0.10 * t
                    }
                };
                let next = (t < 2.).then_some(row / 2 * 2 + 2 + y as usize);
                Sample { reward, next }
            })
        })
    }
}
