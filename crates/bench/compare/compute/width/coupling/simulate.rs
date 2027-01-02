//! Simulate one frozen packet. A fresh table spans different first actions only.

use crate::gameplay::{START, Simulation};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Rule {
    Plain,
    Separate,
    Clock,
    Map,
    Join,
}
pub const RULES: [Rule; 5] = [
    Rule::Plain,
    Rule::Separate,
    Rule::Clock,
    Rule::Map,
    Rule::Join,
];

pub fn mix(mut x: u64) -> u64 {
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub fn slot(n: u8, mut draw: impl FnMut() -> u64) -> u8 {
    let bound = u64::from(n);
    loop {
        let product = u128::from(draw()) * u128::from(n);
        let low = product as u64;
        if low >= bound || low >= bound.wrapping_neg() % bound {
            return (product >> 64) as u8;
        }
    }
}

#[derive(Default, Clone, Copy, PartialEq, Eq, Debug)]
pub struct Counts {
    pub choices: u32,
    pub shocks: u32,
    pub hits: u32,
    pub peak: u32,
}

impl Counts {
    pub fn add(&mut self, other: Self) {
        self.choices += other.choices;
        self.shocks += other.shocks;
        self.hits += other.hits;
        self.peak = self.peak.max(other.peak);
    }
}

pub type Points = [u16; 2];

#[derive(Clone, Copy)]
struct Saved {
    location: u64,
    result: Points,
}

struct Packet {
    seed: u64,
    next: u64,
    size: u32,
    rule: Rule,
}

impl Packet {
    fn draw<S: Simulation>(&mut self, state: S, lane: u8, first: u8) -> u8 {
        if self.rule == Rule::Plain {
            return slot(state.limit(), || {
                self.next = self.next.wrapping_add(0x9e37_79b9_7f4a_7c15);
                mix(self.next)
            });
        }
        let tag = if self.rule == Rule::Separate {
            u64::from(first)
        } else {
            0
        };
        let site = if self.rule == Rule::Clock {
            2 * u64::from(state.clock()) + u64::from(state.shock())
        } else {
            state.code()
        };
        // The largest identity in these two games uses 41 bits.
        let word = (u64::from(lane) << 56) | (tag << 48) | (site << 6);
        let mut attempt = 0;
        slot(state.limit(), || {
            assert!(attempt < 64);
            let x = mix((word + attempt) ^ self.seed);
            attempt += 1;
            x
        })
    }

    fn simulate<S: Simulation>(
        &mut self,
        mut state: S,
        lane: u8,
        first: u8,
        cache: &mut [Vec<Saved>],
        count: &mut Counts,
    ) -> Points {
        let mut prefix = 0;
        let mut locations = [(0usize, 0usize); 40];
        let mut used = 0;
        let result = loop {
            if let Some(end) = state.outcome() {
                break [prefix + end.0[0] as u16, end.0[1] as u16];
            }
            if self.rule == Rule::Join {
                let level = usize::from(state.clock());
                assert!(level <= 40 && used < locations.len());
                let location = (u64::from(lane) << 48) | state.code();
                let saved = &mut cache[level];
                if let Some(hit) = saved.iter().find(|slot| slot.location == location) {
                    count.hits += 1;
                    break [prefix + hit.result[0], hit.result[1]];
                }
                locations[used] = (level, saved.len());
                used += 1;
                saved.push(Saved {
                    location,
                    result: [prefix, 0],
                });
                self.size += 1;
            }
            if state.shock() {
                count.shocks += 1;
            } else {
                count.choices += 1;
            }
            prefix += state.advance(self.draw(state, lane, first));
        };
        for &(level, i) in &locations[..used] {
            let saved = &mut cache[level][i];
            saved.result = [result[0] - saved.result[0], result[1]];
        }
        count.peak = count.peak.max(self.size);
        result
    }
}

pub struct Engine {
    seed: u64,
    packet: u64,
    rule: Rule,
    cache: Vec<Vec<Saved>>,
}

impl Engine {
    pub fn new(seed: u64, rule: Rule) -> Self {
        Self {
            seed,
            packet: 0,
            rule,
            cache: if rule == Rule::Join {
                vec![Vec::new(); 41]
            } else {
                vec![]
            },
        }
    }

    pub fn evaluate<S: Simulation>(&mut self, leaves: &[(S, u8)], out: &mut Vec<Points>) -> Counts {
        let mut counts = Counts::default();
        out.clear();
        assert!(!leaves.is_empty() && leaves.len() <= 8);
        if self.packet == 0 {
            assert_eq!(leaves.len(), 1);
        }
        let rule = if leaves.len() == 1 {
            Rule::Plain
        } else {
            self.rule
        };
        let seed = mix(self.seed ^ self.packet);
        self.packet += 1;
        let mut packet = Packet {
            seed,
            next: seed,
            rule,
            size: 0,
        };
        let mut seen = [0_u8; 32];
        for level in &mut self.cache {
            level.clear();
        }
        for &(state, first) in leaves {
            let lane = if rule == Rule::Plain {
                0
            } else {
                assert!(first < START);
                let n = &mut seen[usize::from(first)];
                *n += 1;
                *n - 1
            };
            out.push(packet.simulate(state, lane, first, &mut self.cache, &mut counts));
        }
        counts
    }
}
