//! Mechanical gate. No optimizer call or timing.
use arbolearn::rl::{Discrete, Step, Transition};
use arbolearn::root::{Rule as Root, ranked_argmax};
use arbolearn_burn::{
    Device, Dqn, DqnConfig, Mlp, MlpWeights, Network,
    dqn::{QPolicy, Rule},
};
use burn::{
    backend::Flex,
    module::Module,
    tensor::{Tensor, TensorData},
};
use std::{
    collections::HashMap,
    hash::{Hash, Hasher},
};

#[derive(Clone, Copy, Debug)]
struct Shape {
    i: usize,
    w: usize,
    a: usize,
}
impl Shape {
    fn parameters(self) -> usize {
        self.w * (self.i + self.a + 1) + self.a
    }
    fn in_range(self) -> bool {
        (3..=512).contains(&self.i) && (3..=512).contains(&self.w) && (2..=512).contains(&self.a)
    }
}

struct Bits<'a>(&'a [f32]);
impl Eq for Bits<'_> {}
impl PartialEq for Bits<'_> {
    fn eq(&self, other: &Self) -> bool {
        self.0.len() == other.0.len()
            && self
                .0
                .iter()
                .zip(other.0)
                .all(|(x, y)| x.to_bits() == y.to_bits())
    }
}
impl Hash for Bits<'_> {
    fn hash<H: Hasher>(&self, h: &mut H) {
        for v in self.0 {
            h.write_u32(v.to_bits())
        }
    }
}

fn input(v: Vec<f32>, n: usize) -> Tensor<2> {
    let width = v.len() / n;
    Tensor::from_data(TensorData::new(v, [n, width]), &Device::flex())
}
fn read(x: Tensor<2>) -> Vec<f32> {
    x.into_data().try_into_vec::<f32>().unwrap()
}
fn same(x: &[f32], y: &[f32]) {
    assert_eq!(x.len(), y.len());
    for (j, (a, b)) in x.iter().zip(y).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "coordinate {j}: {a} versus {b}");
    }
}

struct Compact {
    data: Vec<f32>,
    ids: Vec<usize>,
    unique: usize,
}
fn plan(xs: &[f32], s: Shape) -> Option<Compact> {
    let count = xs.len() / s.i;
    let cap = s.w.min(count / 2);
    if cap < 2 || count > s.parameters() || !s.in_range() {
        return None;
    }
    let mut data = Vec::with_capacity(cap * s.i);
    let mut ids = Vec::with_capacity(count);
    let mut lookup = HashMap::<Bits<'_>, usize>::with_capacity(cap);
    for x in xs.chunks_exact(s.i) {
        let next = lookup.len();
        let j = *lookup.entry(Bits(x)).or_insert(next);
        if j == next {
            if next == cap || x.iter().any(|v| !v.is_finite()) {
                return None;
            }
            data.extend_from_slice(x);
        }
        ids.push(j);
    }
    (lookup.len() >= 2).then_some(Compact {
        data,
        ids,
        unique: lookup.len(),
    })
}

// Only built-in models from the public finite constructors, frozen on the caller.
fn compact(m: &Mlp, s: Shape, rows: &Tensor<2>) -> Option<(usize, Tensor<2>)> {
    if !m.layout().is_empty() || rows.is_autodiff() || rows.device() != Device::flex() {
        return None;
    }
    let [n, i] = rows.dims();
    assert_eq!(i, s.i);
    let raw = rows.clone().try_into_primitive::<Flex>().ok()?;
    let Compact { data, ids, unique } = plan(raw.as_slice::<f32>()?, s)?;
    let y = m
        .forward(input(data, unique))
        .try_into_primitive::<Flex>()
        .ok()?;
    let matrix = y.as_slice::<f32>()?;
    if !matrix.iter().all(|x| x.is_finite()) {
        return None;
    }
    let mut result = Vec::with_capacity(n * s.a);
    for j in ids {
        result.extend_from_slice(&matrix[j * s.a..(j + 1) * s.a]);
    }
    Some((unique, input(result, n)))
}

// Use the public parameter order. One scalar accumulator per output visits depth in order.
fn affine(x: &[f32], params: &[f64], out: &mut [f32], relu: bool, fused: bool) {
    let width = out.len();
    for (j, y) in out.iter_mut().enumerate() {
        let mut a = 0f32;
        for (i, &v) in x.iter().enumerate() {
            let w = params[i * width + j] as f32;
            a = if fused { w.mul_add(v, a) } else { w * v + a };
        }
        a += params[x.len() * width + j] as f32;
        *y = if relu && a <= 0. { 0. } else { a };
    }
}
fn scalar(m: &MlpWeights, xs: &[f32], fused: bool) -> Vec<f32> {
    let mut h = vec![0f32; m.hidden];
    let mut y = vec![0f32; m.outputs * xs.len() / m.inputs];
    let (left, right) = m.data.split_at((m.inputs + 1) * m.hidden);
    for (x, out) in xs.chunks_exact(m.inputs).zip(y.chunks_exact_mut(m.outputs)) {
        affine(x, left, &mut h, true, fused);
        affine(&h, right, out, false, fused);
    }
    y
}

#[derive(Default)]
struct Totals {
    cases: usize,
    pure: usize,
    full: usize,
    unique: usize,
    slots: usize,
    ranks: usize,
    targets: usize,
}

fn evaluate(xs: &[f32], s: Shape, unique: usize, k: u64) -> (Mlp, Vec<f32>, Vec<f32>) {
    let n = xs.len() / s.i;
    let m = Mlp::new(s.i, s.w, s.a, &Device::flex(), k).unwrap().valid();
    let rows = input(xs.to_vec(), n);
    let expected = read(m.forward(rows.clone()));
    let (count, out) = compact(&m, s, &rows).expect("missed a required compact case");
    assert_eq!(unique, count);
    let restored = read(out);
    same(&expected, &restored);
    let scalar_ref = scalar(&m.export().unwrap(), xs, true);
    same(&expected, &scalar_ref);
    (m, expected, restored)
}

fn legal(i: usize, a: usize) -> Vec<usize> {
    match i % 4 {
        0 => (0..a).rev().collect(),
        1 => (0..a).step_by(2).collect(),
        2 => vec![i % a],
        _ => (0..a).collect(),
    }
}
fn decide(menu: &[usize], select: &[f32], evaluate: &[f32]) -> (usize, u32) {
    let (r, p) = ranked_argmax(
        menu.iter()
            .enumerate()
            .map(|(r, &a)| (r, select[a] as f64, evaluate[a] as f64)),
    )
    .unwrap();
    (menu[r], (p as f32).to_bits())
}

fn observations(m: Mlp, s: Shape, xs: &[f32], q: &[f32], totals: &mut Totals) {
    let obs: Vec<_> = xs
        .chunks_exact(s.i)
        .enumerate()
        .map(|(j, x)| Discrete::new(x.to_vec(), legal(j, s.a)))
        .collect();
    let d = Device::flex();
    let policy = QPolicy::from_model(m.clone(), &d, Root::Argmax).unwrap();
    let rows = policy.values(&obs.iter().collect::<Vec<_>>()).unwrap();
    for ((o, y), row) in obs.iter().zip(q.chunks_exact(s.a)).zip(rows) {
        let expected = o.actions.iter().map(|&a| y[a]).collect::<Vec<_>>();
        let got = row.into_iter().map(|x| x as f32).collect::<Vec<_>>();
        same(&expected, &got);
    }
    let mut transitions = Vec::new();
    let mut expected = Vec::new();
    for (j, (o, y)) in obs.iter().zip(q.chunks_exact(s.a)).enumerate() {
        let action = o.actions[0];
        if j % 5 == 1 {
            transitions.push(Transition {
                observation: o.clone(),
                action,
                next: Step::terminal(Discrete::new(vec![], []), -0.25),
                info: (),
            });
            expected.push(-0.25);
        }
        transitions.push(Transition {
            observation: o.clone(),
            action,
            next: Step::new(o.clone(), 0.125),
            info: (),
        });
        let slot = decide(&o.actions, y, y).0;
        expected.push(0.125 + 0.875 * y[slot]);
    }
    let refs = transitions.iter().collect::<Vec<_>>();
    for rule in [Rule::Double, Rule::Dqn] {
        let agent = Dqn::new(
            m.clone(),
            &d,
            DqnConfig {
                rule,
                gamma: 0.875,
                ..Default::default()
            },
        )
        .unwrap();
        same(&agent.targets(&refs).unwrap(), &expected);
        assert_eq!(agent.updates(), 0);
        totals.targets += expected.len();
    }
}

fn matrix(s: Shape, n: usize, u: usize, mode: usize) -> Vec<f32> {
    let mut state = 0x19758aa383662f3du64;
    let mut x = (0..u * s.i)
        .map(|_| {
            state = state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((state >> 40) as f32) / 8388608.0 - 1.0
        })
        .collect::<Vec<_>>();
    for j in 0..u {
        x[j * s.i] = j as f32 / 256.0;
    }
    if s.i >= 3 {
        x[1] = f32::from_bits(1);
        x[2] = -0.;
        x[s.i + 1] = -f32::from_bits(1);
        x[s.i + 2] = 0.;
    }
    let mut xs = Vec::with_capacity(n * s.i);
    for j in 0..n {
        let z = match mode {
            0 => j % u,
            1 => (n - 1 - j) % u,
            _ => j * u / n,
        };
        xs.extend_from_slice(&x[z * s.i..(z + 1) * s.i]);
    }
    xs
}
fn case(totals: &mut Totals, s: Shape, n: usize, u: usize, full: bool) {
    for mode in 0..3 {
        let xs = matrix(s, n, u, mode);
        let (model, y, v) = evaluate(&xs, s, u, 701 + mode as u64);
        let (_, p, w) = evaluate(&xs, s, u, 869 + mode as u64);
        for (j, (ys, ps)) in y.chunks_exact(s.a).zip(p.chunks_exact(s.a)).enumerate() {
            let menu = legal(j, s.a);
            let start = s.a * j;
            let vs = &v[start..start + s.a];
            let ws = &w[start..start + s.a];
            assert_eq!(decide(&menu, ys, ps), decide(&menu, vs, ws));
            assert_eq!(decide(&menu, ps, ps), decide(&menu, ws, ws));
        }
        if full {
            observations(model, s, &xs, &v, totals);
        }
        totals.cases += 1;
        totals.pure += 2;
        totals.full += 2 * n;
        totals.unique += 2 * u;
        totals.slots += 2 * n * s.a;
        totals.ranks += 2 * n;
    }
}

fn rejected() {
    let s = Shape { i: 5, w: 8, a: 3 };
    let m = Mlp::new(s.i, s.w, s.a, &Device::flex(), 55)
        .unwrap()
        .valid();
    let good = matrix(s, 8, 3, 0);
    let t = input(good.clone(), 8);
    assert!(compact(&m, s, &t).is_some());
    let mut unique = good.clone();
    for j in 0..8 {
        unique[j * s.i] = j as f32;
    }
    let mut single = good[..s.i].repeat(8);
    for xs in [&unique, &single] {
        assert!(compact(&m, s, &input(xs.clone(), 8)).is_none());
    }
    assert!(compact(&m, s, &input(single[..s.i].to_vec(), 1)).is_none());
    single[2] = 0.;
    assert_eq!(plan(&single, s).unwrap().unique, 2);
    single[2] = f32::NAN;
    assert!(compact(&m, s, &input(single, 8)).is_none());
    assert!(compact(&m.clone().with_reductions(), s, &t).is_none());
    assert!(compact(&m, s, &t.clone().autodiff()).is_none());
    let col_data = (0..s.i)
        .flat_map(|j| good.chunks_exact(s.i).map(move |x| x[j]))
        .collect();
    let view = input(col_data, s.i).transpose();
    assert_eq!(view.dims(), t.dims());
    assert!(compact(&m, s, &view).is_none());
    for s in [
        Shape { i: 2, w: 8, a: 3 },
        Shape { i: 513, w: 8, a: 3 },
        Shape { i: 5, w: 2, a: 3 },
        Shape { i: 5, w: 513, a: 3 },
        Shape { i: 5, w: 8, a: 1 },
        Shape { i: 5, w: 8, a: 513 },
    ] {
        assert!(plan(&matrix(s, 8, 2, 0), s).is_none());
    }
    assert!(plan(&matrix(s, s.parameters() + 1, 2, 0), s).is_none());
    assert!(plan(&matrix(s, 2 * (s.w + 1), s.w + 1, 0), s).is_none());
    let mut huge = m.export().unwrap();
    huge.data.fill(f64::from(f32::MAX));
    let bad = Mlp::from_weights(&huge, &Device::flex()).unwrap().valid();
    let mut x = vec![1.; 8 * s.i];
    x[0] = 2.;
    let t = input(x, 8);
    assert!(read(bad.forward(t.clone())).iter().any(|v| !v.is_finite()));
    assert!(compact(&bad, s, &t).is_none());
    println!("fallback controls passed");
}

fn reversal() {
    let u = f32::EPSILON;
    let h = 2f32.powi(-51);
    let x = [1., (1. + u) / 16., 0.];
    // Pad the earlier witness to three hidden units so that a proper two-row table exercises the positive path as well.
    let weights = MlpWeights {
        inputs: 3,
        hidden: 3,
        outputs: 2,
        data: [
            1. / 16.,
            0.,
            0.,
            u - 1.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            0.,
            1.,
            0.,
            0.,
            0.,
            0.,
            h,
            0.,
        ]
        .map(f64::from)
        .to_vec(),
    };
    let s = Shape { i: 3, w: 3, a: 2 };
    let mut q = weights.clone();
    q.data[18] = 3.;
    q.data[19] = -1.;
    let f = scalar(&weights, &x, true);
    let p = scalar(&weights, &x, false);
    let target = scalar(&q, &x, true);
    assert!(f[1] > f[0] && p[1] < p[0]);
    assert_ne!(
        decide(&[1, 0], &f, &target).1,
        decide(&[1, 0], &p, &target).1
    );
    let m = Mlp::from_weights(&weights, &Device::flex())
        .unwrap()
        .valid();
    let one = read(m.forward(input(x.to_vec(), 1)));
    let repeated = input(x.repeat(6), 6);
    assert!(compact(&m, s, &repeated).is_none());
    let many = read(m.forward(repeated));
    let mixed = input([x, [0.; 3], x, [0.; 3], x].concat(), 5);
    let (count, compressed) = compact(&m, s, &mixed).unwrap();
    assert_eq!(count, 2);
    same(&read(m.forward(mixed)), &read(compressed));
    same(&f, &many[..2]);
    let mut tied = weights.clone();
    tied.data[18] = 2. * f64::from(h);
    let y = scalar(&tied, &x, true);
    assert_eq!(y[0], y[1]);
    assert_ne!(decide(&[1, 0], &y, &target), decide(&[0, 1], &y, &target));
    println!(
        "separate={:08x} fused={:08x} singleton={:08x} repeated={:08x} tie_order=checked",
        p[1].to_bits(),
        f[1].to_bits(),
        one[1].to_bits(),
        many[1].to_bits()
    );
}
fn main() {
    assert!(std::is_x86_feature_detected!("fma"));
    let mut t = Totals::default();
    for (i, w, a, b, n, u) in [
        (48, 127, 4, 148, 147, 37),
        (16, 127, 4, 44, 34, 11),
        (13, 127, 5, 55, 55, 13),
    ] {
        let s = Shape { i, w, a };
        case(&mut t, s, n, u, true);
        let cursor = w * (b * (2 * i + 3 * a) + 2 * n * (i + a));
        let save = w * 2 * (n - u) * (i + a);
        println!(
            "I={i} W={w} A={a} B={b} L={n} U={u} products={cursor} saved={save} compact={} ids={} restored={}",
            u * i * 4,
            n * size_of::<usize>(),
            n * a * 4
        );
    }
    let widths = [
        3, 4, 5, 7, 8, 11, 13, 16, 23, 32, 47, 48, 63, 64, 65, 127, 128, 129, 255, 256, 257, 511,
        512,
    ];
    for (j, &i) in widths.iter().enumerate() {
        let w = widths[widths.len() - 1 - j];
        let a = [2, 3, 4, 5, 9, 16, 31, 32, 64, 127, 255, 512][j % 12];
        case(&mut t, Shape { i, w, a }, 5 + 2 * (j % 3), 2, false);
    }
    for u in (2..=16).chain([31, 32, 33, 63, 64, 65, 127, 128, 129]) {
        let s = Shape {
            i: 13,
            w: u.max(17),
            a: 5,
        };
        case(&mut t, s, 2 * u, u, false);
        case(&mut t, s, 2 * u + 1, u, false);
    }
    for n in [
        7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256, 257,
    ] {
        case(&mut t, Shape { i: 37, w: 65, a: 4 }, n, 3, false);
    }
    rejected();
    reversal();
    println!(
        "matrices={} model_calls_per_arm={} baseline_rows={} compact_rows={} score_slots={} rank_checks={} public_targets={}",
        t.cases, t.pure, t.full, t.unique, t.slots, t.ranks, t.targets
    );
}
