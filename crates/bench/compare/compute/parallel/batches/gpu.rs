//! Keep all requested rules on one queue, then collect their root vectors together.
use super::{
    Engine, Graph, Model, Output, Root, Rule, Setup, Snapshot,
    image::{Buffers, Number, Shape},
    kernel, measure,
};
use arbolearn_device::cuda::CudaMatrix;
use cubecl::prelude::*;
use std::time::Instant;

#[cube(launch)]
fn invalidate<F: Float>(
    states: usize,
    len: usize,
    out: &mut [F],
    picks: &mut [u32],
    values: &mut [F],
    ids: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < states {
        out[i] = F::cast_from(1024.0_f32);
        picks[i] = u32::MAX - 1;
        picks[states + i] = u32::MAX - 1;
    }
    if i < len {
        values[i] = F::cast_from(1024.0_f32);
        ids[i] = u32::MAX;
        ids[len + i] = u32::MAX;
    }
}

#[cube(launch)]
#[allow(clippy::too_many_arguments)]
fn gather<F: Float>(
    n: usize,
    s: usize,
    base: usize,
    len: usize,
    out: &[F],
    picks: &[u32],
    values: &mut [F],
    ids: &mut [u32],
) {
    let i = ABSOLUTE_POS;
    if i < len {
        let offset = (base + i / n) * s;
        let row = offset + i % n;
        let mut j = i % n;
        let mut fresh = true;
        while j < s {
            let k = offset + j;
            if picks[k] == u32::MAX - 1
                || picks[3 * s + k] == u32::MAX - 1
                || out[k] == F::cast_from(1024.0_f32)
            {
                fresh = false;
            }
            j += n;
        }
        values[i] = out[row];
        ids[i] = select(fresh, picks[row], u32::MAX - 1);
        ids[len + i] = picks[3 * s + row];
    }
}

struct Device<F> {
    issued: usize,
    d: Shape,
    joint: bool,
    n: usize,
    rules: &'static [Rule],
    data: CudaMatrix<F>,
    index: CudaMatrix<u32>,
    out: CudaMatrix<F>,
    picks: CudaMatrix<u32>,
    values: CudaMatrix<F>,
    ids: CudaMatrix<u32>,
}

impl<F: Float + CubeElement + Number> Engine for Device<F> {
    fn issued(&self) -> usize {
        self.issued
    }

    fn invalidate(&mut self) -> super::Result<()> {
        let client = self.data.client();
        let states = 3 * self.d.s;
        // SAFETY: The arrays have disjoint allocations. This writes only state and root slots between completed requests.
        unsafe {
            invalidate::launch::<F>(
                client,
                CubeCount::Static(states.div_ceil(128) as u32, 1, 1),
                CubeDim::new(client, 128),
                states,
                self.n * self.rules.len(),
                self.out.arg(),
                self.picks.arg(),
                self.values.arg(),
                self.ids.arg(),
            );
        }
        self.out.wait_pair(&self.values)?;
        self.picks.wait_pair(&self.ids)?;
        Ok(())
    }

    fn serve(&mut self, roots: &mut [Root]) -> super::Result<[u128; 3]> {
        let t = Instant::now();
        let d = &self.d;
        let single = self.rules.len() == 1;
        let client = self.data.client();
        let mut issued = 0;
        let mut active = 0;
        self.d.visits(self.joint, |start, width, base, passes| {
            if single && base != 1 {
                return;
            }
            issued += 1;
            active += width * passes;
            // SAFETY: All six allocations have the same CUDA owner and no overlaps.
            // Later levels are complete. One lane owns each written slot.
            unsafe {
                kernel::level::launch::<F>(
                    client,
                    CubeCount::Static((width * passes).div_ceil(4) as u32, 1, 1),
                    CubeDim::new(client, 128),
                    start,
                    width,
                    base,
                    passes,
                    d.s,
                    d.a,
                    d.e,
                    self.index.arg(),
                    self.data.arg(),
                    self.out.arg(),
                    self.picks.arg(),
                );
            }
        });
        if active != d.s * self.rules.len() {
            return Err("missing state work".into());
        }
        self.out.wait_pair(&self.data)?;
        self.picks.wait_pair(&self.index)?;
        let solve = t.elapsed().as_nanos();
        let t = Instant::now();
        // SAFETY: The first n states remain the original roots even with split levels. All input writes have finished.
        unsafe {
            gather::launch::<F>(
                client,
                CubeCount::Static(roots.len().div_ceil(128) as u32, 1, 1),
                CubeDim::new(client, 128),
                self.n,
                d.s,
                usize::from(single),
                roots.len(),
                self.out.arg(),
                self.picks.arg(),
                self.values.arg(),
                self.ids.arg(),
            );
        }
        self.issued = issued + 1;
        self.values.wait_pair(&self.out)?;
        self.ids.wait_pair(&self.picks)?;
        let collect = t.elapsed().as_nanos();
        let t = Instant::now();
        let values = self.values.read()?;
        let ids = self.ids.read()?;
        let n = roots.len();
        for (i, row) in roots.iter_mut().enumerate() {
            *row = Root {
                value: Into::<f64>::into(values[i]).to_bits(),
                best: ids[i],
                mode: ids[n + i],
            };
        }
        drop((values, ids));
        Ok([solve, collect, t.elapsed().as_nanos()])
    }

    fn snapshot(&self) -> super::Result<Snapshot> {
        let out = self.out.read()?;
        let picks = self.picks.read()?;
        let (s, a) = (self.d.s, self.d.a);
        let index = |x: u32| if x == u32::MAX { -1 } else { x as isize };
        let slice = |start: usize, n: usize| {
            out[start..start + n]
                .iter()
                .copied()
                .map(Into::<f64>::into)
                .collect()
        };
        let mut reports = Vec::new();
        for (offset, _) in self.rules.iter().enumerate() {
            let role = offset + usize::from(self.rules.len() == 1);
            let from = s * role;
            reports.push(Output {
                values: slice(from, s),
                q: slice(3 * s + role * a, a),
                policy: slice(3 * s + (3 + role) * a, a),
                best: picks[from..from + s].iter().copied().map(index).collect(),
                mode: picks[3 * s + from..4 * s + from]
                    .iter()
                    .copied()
                    .map(index)
                    .collect(),
            });
        }
        Ok(Snapshot::Reports(reports))
    }
}

pub(super) fn run<F: Float + CubeElement + Number>(
    model: &Model,
    graph: &Graph,
    rules: &'static [Rule],
    joint: bool,
    mut setup: Setup,
) -> super::Result<()> {
    let t = Instant::now();
    let d = graph.shape()?;
    let image = graph.image::<F>()?;
    setup.pack = t.elapsed().as_nanos();
    let n = model.spec.roots;
    let len = rules.len() * n;
    if n > d.s || (joint && rules.len() != 3) {
        return Err("invalid root shape".into());
    }
    let t = Instant::now();
    let work = Buffers::<F>::new(&d);
    let ids = vec![u32::MAX; 2 * len];
    let values = vec![F::narrow(f64::NAN); len];
    let b = size_of::<F>();
    setup.input = 4 * image.index.len() + b * image.data.len();
    setup.output = 4 * work.picks.len() + b * work.out.len();
    setup.roots = 4 * ids.len() + b * values.len();
    setup.launches = 1 + (d.levels.len() - 1) * if joint { 1 } else { rules.len() };
    if setup.input + setup.output + setup.roots > 2_147_483_648 {
        return Err("device array allowance".into());
    }
    setup.alloc = t.elapsed().as_nanos();
    let t = Instant::now();
    let device = Device {
        issued: 0,
        d,
        joint,
        n,
        rules,
        data: CudaMatrix::from_rows(1, image.data, 0)?,
        index: CudaMatrix::from_rows(1, image.index, 0)?,
        out: CudaMatrix::from_rows(1, work.out, 0)?,
        picks: CudaMatrix::from_rows(1, work.picks, 0)?,
        values: CudaMatrix::from_rows(1, values, 0)?,
        ids: CudaMatrix::from_rows(1, ids, 0)?,
    };
    setup.upload = t.elapsed().as_nanos();
    measure(model, rules, setup, device)
}
