//! Answer a price request only after reaching its source. All bounds use integer units.

use super::{Plan, Point, Prices};

const COUNT: usize = 19;
const FULL: u32 = (1 << COUNT) - 4;
pub const UNIT: Point = 10_i128.pow(36);
pub const TOLERANCE: Point = UNIT / 50;

#[derive(Clone, Copy)]
struct Scores {
    value: [Point; COUNT],
    winner: [usize; COUNT],
}

impl Scores {
    fn start(plan: &Plan, cost: &Prices) -> Self {
        let mut table = Self {
            value: [0; COUNT],
            winner: [0; COUNT],
        };
        table.value[0] = 97_i128.pow(13) * 10_i128.pow(10);
        table.value[1] = 97_i128.pow(15) * 10_i128.pow(6);
        table.repair(plan, cost, FULL);
        table
    }
    fn repair(&mut self, plan: &Plan, cost: &Prices, mut changed: u32) -> u32 {
        let mut work = 0;
        while changed != 0 {
            let i = changed.trailing_zeros() as usize;
            changed &= changed - 1;
            let (a, b) = plan.spans[i];
            let mut best = Point::MIN;
            for (j, &(k, w, c, _)) in plan.arcs.iter().enumerate().take(b).skip(a) {
                let v = self.value[c] - w * Point::from(cost[k]);
                if v > best {
                    best = v;
                    self.winner[i] = j;
                }
            }
            if self.value[i] != best {
                changed |= plan.up[i];
                self.value[i] = best;
            }
            work += 1;
        }
        work
    }
    fn top(&self) -> Point {
        self.value[COUNT - 1]
    }
    fn path(&self, plan: &Plan) -> u64 {
        let mut index = 0;
        let mut node = COUNT - 1;
        while node >= 2 {
            let (_, _, child, offset) = plan.arcs[self.winner[node]];
            index += offset;
            node = child;
        }
        plan.codes[index]
    }
    fn request(&self, plan: &Plan, paid: u64, one: bool) -> u64 {
        let mut node = COUNT - 1;
        let mut mask = 0;
        while node >= 2 {
            let (k, _, child, _) = plan.arcs[self.winner[node]];
            mask |= plan.prefix[k] & !paid;
            if mask != 0 && one {
                break;
            }
            node = child;
        }
        mask
    }
}

pub struct Cache {
    plan: &'static Plan,
    optimistic: Scores,
    pessimistic: Scores,
}
impl Cache {
    pub fn new(plan: &'static Plan) -> Self {
        Self {
            plan,
            optimistic: Scores::start(plan, &[0; 256]),
            pessimistic: Scores::start(plan, &[10_000; 256]),
        }
    }
}

pub trait Device {
    fn ask(&self, k: usize) -> u16;
}

struct Survey {
    paid: u64,
    available: u64,
    low: Prices,
    high: Prices,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Outcome {
    pub path: u64,
    pub lower: Point,
    pub upper: Point,
    pub fees: u32,
    pub waves: u32,
    pub updates: u32,
    pub batches: [u64; 42],
    pub rounds: usize,
}

impl Survey {
    fn read(&mut self, plan: &Plan, device: &impl Device, mask: u64, row: &mut Outcome) -> u32 {
        let mut todo = mask & !self.paid;
        assert_ne!(todo, 0);
        row.batches[row.rounds] = todo;
        row.rounds += 1;
        self.paid |= todo;
        let mut dirty = 0;
        while todo != 0 {
            let mut wave = todo & self.available;
            assert_ne!(wave, 0);
            todo &= !wave;
            row.waves += 1;
            while wave != 0 {
                let i = wave.trailing_zeros() as usize;
                wave &= wave - 1;
                let (edge, dest) = plan.order[i];
                let cost = device.ask(edge);
                self.available |= plan.available[dest];
                self.low[edge] = cost;
                self.high[edge] = cost;
                dirty |= plan.watch[edge];
                row.fees += u32::from(plan.watch[edge] != 0);
            }
        }
        dirty
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Policy {
    Static,
    Once(u64),
    Blocks,
    Whole,
    First,
    Rebuild,
    Bounded,
    Limited(u64),
}

pub fn decide(cache: &Cache, device: &impl Device, method: Policy) -> Outcome {
    let plan = cache.plan;
    let all = (1 << plan.order.len()) - 1;
    let mut survey = Survey {
        low: [0; 256],
        high: [10_000; 256],
        paid: 0,
        available: plan.available[0],
    };
    let mut upper = cache.optimistic;
    let mut lower = cache.pessimistic;
    let mut result = Outcome {
        path: 0,
        lower: 0,
        upper: 0,
        fees: 0,
        waves: 0,
        updates: 0,
        batches: [0; 42],
        rounds: 0,
    };
    let limited = matches!(method, Policy::Limited(_) | Policy::Bounded);
    let choice = loop {
        if limited && upper.top() - lower.top() <= TOLERANCE {
            break lower;
        }
        let mut mask = if method == Policy::Static {
            all
        } else {
            upper.request(plan, survey.paid, method == Policy::First)
        };
        if mask == 0 {
            break upper;
        }
        match method {
            Policy::Once(start) | Policy::Limited(start) => {
                mask = if survey.paid == 0 { start } else { all }
            }
            Policy::Blocks => mask = (15 << survey.paid.count_ones()) & all,
            _ => {}
        }
        let work = survey.read(plan, device, mask, &mut result);
        let dirty = if matches!(method, Policy::Static | Policy::Rebuild) {
            FULL
        } else {
            work
        };
        result.updates += upper.repair(plan, &survey.low, dirty);
        if limited {
            result.updates += lower.repair(plan, &survey.high, dirty);
        }
        if survey.paid == all {
            break upper;
        }
    };
    result.path = choice.path(plan);
    result.lower = choice.top();
    result.upper = upper.top();
    result
}
