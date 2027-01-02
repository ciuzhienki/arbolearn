//! Single-core batches with four independent chains interleaved at each step.

use super::{Arithmetic, Chain, Decision, Error, LIMIT, Layer, RELATIVE_FLOOR, Row, start};

type Lanes = [f64; 4];

#[repr(C, align(32))]
struct Packed {
    p: [Lanes; 2],
    price: [Lanes; 2],
    reward_gap: [Lanes; 2],
    transition_gap: [Lanes; 2],
    center: [Lanes; 2],
    radius2: [Lanes; 2],
    r: Lanes,
    a: Lanes,
    dr: Lanes,
    da: Lanes,
}

impl Packed {
    fn from(lanes: [Layer; 4]) -> Self {
        macro_rules! states {
            ($field:ident) => {
                std::array::from_fn(|s| lanes.map(|l| l.$field[s]))
            };
        }
        Self {
            p: states!(p),
            price: states!(price),
            reward_gap: states!(reward_gap),
            transition_gap: states!(transition_gap),
            center: states!(center),
            radius2: states!(radius2),
            r: lanes.map(|l| l.r),
            a: lanes.map(|l| l.a),
            dr: lanes.map(|l| l.dr),
            da: lanes.map(|l| l.da),
        }
    }

    #[inline(always)]
    fn lane(&self, i: usize) -> Layer {
        Layer {
            p: self.p.map(|v| v[i]),
            price: self.price.map(|v| v[i]),
            reward_gap: self.reward_gap.map(|v| v[i]),
            transition_gap: self.transition_gap.map(|v| v[i]),
            center: self.center.map(|v| v[i]),
            radius2: self.radius2.map(|v| v[i]),
            r: self.r[i],
            a: self.a[i],
            dr: self.dr[i],
            da: self.da[i],
        }
    }
}

struct Group<'a> {
    chains: Vec<Chain<'a>>,
    packed: Vec<Packed>,
}

/// Counts complete groups run together and scalar preparations rebuilt for exceptional terminals.
#[derive(Debug, Default, PartialEq, Eq)]
pub struct Work {
    pub groups: usize,
    pub rebuilt: usize,
}

pub struct Batch<'a> {
    groups: Vec<Group<'a>>,
    horizon: usize,
    len: usize,
}

#[allow(
    dead_code,
    reason = "The standalone single-chain driver only calls Chain."
)]
impl<'a> Batch<'a> {
    /// Rows are flattened in chain, time, state order. All chains have the same horizon.
    pub fn new(rows: &'a [[Row; 2]], horizon: usize) -> Result<Self, Error> {
        if horizon == 0 || rows.is_empty() || !rows.chunks_exact(horizon).remainder().is_empty() {
            return Err(Error::Shape);
        }
        let len = rows.len() / horizon;
        let mut groups = Vec::with_capacity(len.div_ceil(4));
        for block in rows.chunks(horizon.checked_mul(4).ok_or(Error::Shape)?) {
            let mut chains = block
                .chunks_exact(horizon)
                .map(Chain::new)
                .collect::<Result<Vec<_>, _>>()?;
            let mut packed = Vec::new();
            if chains.len() == 4 && chains.iter().all(|c| !c.fast.is_empty()) {
                packed = (0..horizon)
                    .map(|t| Packed::from(std::array::from_fn(|i| chains[i].fast[t])))
                    .collect();
                // Keep inputs and guards for fallback. Only the transposed coefficients persist.
                for chain in &mut chains {
                    chain.fast = Vec::new();
                }
            }
            groups.push(Group { chains, packed });
        }
        Ok(Self {
            groups,
            horizon,
            len,
        })
    }

    /// Heap storage owned by this batch, excluding shared rows and caller-owned outputs.
    pub fn bytes(&self) -> usize {
        self.groups.capacity() * size_of::<Group>()
            + self
                .groups
                .iter()
                .map(|group| {
                    group.chains.capacity() * size_of::<Chain>()
                        + group.packed.capacity() * size_of::<Packed>()
                        + group
                            .chains
                            .iter()
                            .map(|c| c.fast.capacity() * size_of::<Layer>())
                            .sum::<usize>()
                })
                .sum::<usize>()
    }

    /// One terminal pair and one arithmetic report per chain. Discard all output on error.
    pub fn solve(
        &self,
        terminal: &[[f64; 2]],
        out: &mut [[Decision; 2]],
        routes: &mut [Arithmetic],
    ) -> Result<Work, Error> {
        let h = self.horizon;
        if terminal.len() != self.len || out.len() != self.len * h || routes.len() != self.len {
            return Err(Error::Shape);
        }
        let mut work = Work::default();
        for ((group, values), (dst, methods)) in self
            .groups
            .iter()
            .zip(terminal.chunks(4))
            .zip(out.chunks_mut(4 * h).zip(routes.chunks_mut(4)))
        {
            let mut c = [0.; 4];
            let mut x = [0.; 4];
            let mut packed = !group.packed.is_empty();
            if packed {
                for (i, chain) in group.chains.iter().enumerate() {
                    (c[i], x[i]) = start(values[i], h, h)?;
                    packed &= c[i].abs() <= LIMIT && x[i].abs() + chain.span <= LIMIT;
                }
            }
            if packed {
                let retry = run(&group.packed, c, x, dst)?;
                work.groups += 1;
                for (i, target) in dst.chunks_exact_mut(h).enumerate() {
                    methods[i] = if retry[i] {
                        group.chains[i].solve_scaled(values[i], target)?;
                        Arithmetic::RepeatedScaled
                    } else {
                        Arithmetic::Prepared
                    };
                }
            } else {
                for (i, target) in dst.chunks_exact_mut(h).enumerate() {
                    let chain = &group.chains[i];
                    methods[i] = if group.packed.is_empty() {
                        chain.solve(values[i], target)?
                    } else if c[i].abs() > LIMIT || x[i].abs() + chain.span > LIMIT {
                        chain.solve_scaled(values[i], target)?;
                        Arithmetic::Scaled
                    } else {
                        // A neighbor has an exceptional terminal. Never run a dummy lane.
                        work.rebuilt += 1;
                        Chain::new(chain.input)?.solve(values[i], target)?
                    };
                }
            }
        }
        Ok(work)
    }
}

// Transpose a bounded tile into the caller's chain order.
#[derive(Default, Copy, Clone)]
#[repr(C, align(32))]
struct Output {
    probability: [Lanes; 2],
    value: [Lanes; 2],
    gap: [Lanes; 2],
    greedy: [[u8; 4]; 2],
}

fn run(
    packed: &[Packed],
    mut c: Lanes,
    mut x: Lanes,
    out: &mut [[Decision; 2]],
) -> Result<[bool; 4], Error> {
    const TILE: usize = 16;
    let mut tmp = [Output::default(); TILE];
    let mut retry = [false; 4];
    let mut end = packed.len();
    for layers in packed.rchunks(TILE) {
        let start = end - layers.len();
        let block = &mut tmp[..layers.len()];
        step(layers, &mut c, &mut x, &mut retry, block)?;
        for (i, dst) in out.chunks_exact_mut(packed.len()).enumerate() {
            for (target, source) in dst[start..end].iter_mut().zip(block.iter()) {
                *target = std::array::from_fn(|s| Decision {
                    probability: source.probability[s][i],
                    value: source.value[s][i],
                    gap: source.gap[s][i],
                    greedy: source.greedy[s][i],
                });
            }
        }
        end = start;
    }
    Ok(retry)
}

#[inline(never)]
fn step(
    packed: &[Packed],
    c: &mut Lanes,
    x: &mut Lanes,
    retry: &mut [bool; 4],
    out: &mut [Output],
) -> Result<(), Error> {
    let mut range = false;
    for (layer, target) in packed.iter().zip(out).rev() {
        // Keep the four independent chains visible together to the vectorizer.
        macro_rules! lane {
            ($i:expr) => {{
                let i = $i;
                let data = layer.lane(i);
                let left = data.local(0, x[i]);
                let right = data.local(1, x[i]);
                let correction = right.shift - left.shift;
                let delta = data.da.mul_add(x[i], data.dr) + correction;
                let base = (c[i] + data.r) + data.a.mul_add(x[i], left.shift);
                let other = base + delta;
                retry[i] |= left.cancels(data.price[0], data.reward_gap[0])
                    | right.cancels(data.price[1], data.reward_gap[1])
                    | (delta.abs() < RELATIVE_FLOOR * (data.dr.abs() + correction.abs()))
                    | (base.abs()
                        < RELATIVE_FLOOR * (c[i].abs() + data.r.abs() + left.shift.abs()))
                    | (other.abs() < RELATIVE_FLOOR * base.abs());
                range |= !base.is_finite() | !other.is_finite();
                for (s, item) in [left.finish(base), right.finish(other)]
                    .into_iter()
                    .enumerate()
                {
                    target.probability[s][i] = item.probability;
                    target.value[s][i] = item.value;
                    target.gap[s][i] = item.gap;
                    target.greedy[s][i] = item.greedy;
                }
                c[i] = base;
                x[i] = delta;
            }};
        }
        lane!(0);
        lane!(1);
        lane!(2);
        lane!(3);
    }
    if range { Err(Error::Range) } else { Ok(()) }
}
