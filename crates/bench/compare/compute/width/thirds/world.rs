//! One hidden menu and independent, indexed observation tapes per root.

pub struct Random(u64);

impl Random {
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn word(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }

    fn uniform(&mut self, n: u32) -> u32 {
        let m = u64::from(n);
        loop {
            let x = self.word();
            if x >= m.wrapping_neg() % m {
                return (x % m) as u32;
            }
        }
    }

    pub fn shuffle<T>(&mut self, items: &mut [T]) {
        for j in (1..items.len()).rev() {
            items.swap(j, self.uniform((j + 1) as u32) as usize);
        }
    }
}

struct Fare {
    p: u32,
    reward: u32,
}

impl Fare {
    fn draw(rng: &mut Random) -> Self {
        Self {
            p: 4 + rng.uniform(9),
            reward: 2 + rng.uniform(9),
        }
    }

    fn mean(&self) -> u32 {
        self.p * (self.reward + 2)
    }

    fn sample(&self, rng: &mut Random) -> (u32, usize) {
        if rng.uniform(16) < self.p {
            (self.reward + 2, 0)
        } else {
            (0, 1)
        }
    }
}

enum Law {
    Stock(usize, [u32; 3]),
    Dispatch(Vec<Fare>),
    Spike,
    Dense(Vec<u32>),
}

fn sale(stock: usize, order: usize, event: usize) -> (u32, usize) {
    let supply = (stock + order).min(23);
    let sold = supply.min([4, 11, 20][event]);
    let left = supply - sold;
    ((1311 + 100 * sold - 45 * order - 12 * left) as u32, left)
}

fn demand(rng: &mut Random, weights: &[u32; 3]) -> usize {
    let draw = rng.uniform(weights.iter().sum());
    usize::from(draw >= weights[0]) + usize::from(draw >= weights[0] + weights[1])
}

pub struct World {
    law: Law,
    labels: Vec<usize>,
    pub scale: u32,
    pub denominator: u64,
    seed: u64,
}

impl World {
    pub fn new(name: &str, draw: u64, seed: u64) -> Self {
        let mut rng = Random::new(draw);
        let (law, n, scale, mass) = match name {
            "stock" => {
                let stock = rng.uniform(24) as usize;
                let w = [(); 3].map(|()| 1029 + 10 * rng.uniform(1024));
                (
                    Law::Stock(stock, w),
                    576,
                    3611 * 19,
                    w.iter().copied().map(u64::from).sum::<u64>().pow(2),
                )
            }
            "dispatch" => (
                Law::Dispatch((0..192).map(|_| Fare::draw(&mut rng)).collect()),
                144,
                12 * 19,
                256,
            ),
            "spike" => (Law::Spike, 256, 1, 4),
            "dense" => (
                Law::Dense((0..256).map(|_| 128 + rng.uniform(769)).collect()),
                256,
                1024,
                1,
            ),
            _ => panic!("task"),
        };
        Self {
            law,
            labels: (0..n).collect(),
            scale,
            denominator: u64::from(scale) * mass,
            seed,
        }
    }

    pub fn permute(&mut self, seed: u64) {
        Random::new(seed).shuffle(&mut self.labels);
    }

    pub fn width(&self) -> usize {
        self.labels.len()
    }

    pub fn sample(&self, i: usize, count: u32) -> u32 {
        let mut rng = Random::new(self.seed ^ ((i as u64) << 32) ^ u64::from(count));
        let a = self.labels[i];
        match &self.law {
            Law::Stock(s, w) => {
                let (x, left) = sale(*s, a / 24, demand(&mut rng, w));
                10 * x + 9 * sale(left, a % 24, demand(&mut rng, w)).0
            }
            Law::Dispatch(fares) => {
                let destination = a / 3;
                let (x, shift) = fares[destination].sample(&mut rng);
                let local = 48 + 3 * ((destination + shift) % 48) + a % 3;
                10 * x + 9 * fares[local].sample(&mut rng).0
            }
            Law::Spike => u32::from(rng.uniform(4) < 2 + u32::from(a == 0)),
            Law::Dense(means) => means[a] + rng.uniform(257) - 128,
        }
    }

    pub fn truth(&self) -> Vec<u64> {
        self.labels
            .iter()
            .map(|&a| match &self.law {
                Law::Stock(s, w) => {
                    let mut total = 0;
                    let all = w.iter().sum::<u32>();
                    for (i, &v) in w.iter().enumerate() {
                        let (x, left) = sale(*s, a / 24, i);
                        let future: u64 = w
                            .iter()
                            .enumerate()
                            .map(|(j, &z)| u64::from(z) * u64::from(sale(left, a % 24, j).0))
                            .sum();
                        total += u64::from(v) * (10 * u64::from(x) * u64::from(all) + 9 * future);
                    }
                    total
                }
                Law::Dispatch(fares) => {
                    let d = a / 3;
                    let second = |s: usize| fares[48 + 3 * ((d + s) % 48) + a % 3].mean();
                    let first = &fares[d];
                    u64::from(
                        160 * first.mean() + 9 * (first.p * second(0) + (16 - first.p) * second(1)),
                    )
                }
                Law::Spike => 2 + u64::from(a == 0),
                Law::Dense(m) => u64::from(m[a]),
            })
            .collect()
    }
}
