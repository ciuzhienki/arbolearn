use std::hint::black_box;
use std::time::Instant;

struct Packed {
    x: Tensor<2>,
    ids: Vec<usize>,
}

struct Work {
    models: [Mlp; 2],
    s: Shape,
    x: Tensor<2>,
    label: &'static str,
}

impl Work {
    fn new((label, i, w, a, n, u): (&'static str, usize, usize, usize, usize, usize)) -> Self {
        let s = Shape { i, w, a };
        let xs = if u == 1 {
            matrix(s, n, 2, 0)[..i].repeat(n)
        } else {
            matrix(s, n, u, 0)
        };
        let models =
            [701, 869].map(|seed| Mlp::new(i, w, a, &Device::flex(), seed).unwrap().valid());
        Self {
            models,
            s,
            x: input(xs, n),
            label,
        }
    }
    fn index(&self) -> Option<Compact> {
        let rows = black_box(&self.x);
        if rows.is_autodiff() || rows.device() != Device::flex() {
            return None;
        }
        let raw = rows.clone().try_into_primitive::<Flex>().ok()?;
        plan(raw.as_slice::<f32>()?, self.s)
    }
    fn prepared(&self) -> Option<Packed> {
        if self.models.iter().any(|model| !model.layout().is_empty()) {
            return None;
        }
        let Compact { data, ids, unique } = self.index()?;
        Some(Packed {
            x: input(data, unique),
            ids,
        })
    }
    fn gather(&self, m: &Mlp, index: &Packed) -> Tensor<2> {
        let rows = m
            .forward(black_box(index.x.clone()))
            .try_into_primitive::<Flex>()
            .ok()
            .unwrap();
        let y = rows.as_slice::<f32>().unwrap();
        if !y.iter().all(|v| v.is_finite()) {
            return m.forward(black_box(self.x.clone()));
        }
        let mut scores = Vec::with_capacity(self.s.a * index.ids.len());
        for &j in &index.ids {
            scores.extend_from_slice(&y[j * self.s.a..(j + 1) * self.s.a]);
        }
        input(scores, index.ids.len())
    }
    fn pair(&self, letter: u8, prepared: Option<&Packed>) -> [Tensor<2>; 2] {
        let local = if letter == b'S' {
            self.prepared()
        } else {
            None
        };
        let pre = local.as_ref().or(prepared);
        self.models.each_ref().map(|m| {
            let rows = black_box(&self.x);
            match letter {
                b'A' | b'B' => m.forward(rows.clone()),
                b'I' => {
                    drop(black_box(self.index()));
                    m.forward(rows.clone())
                }
                b'C' => compact(m, self.s, rows)
                    .map(|(_, y)| y)
                    .unwrap_or_else(|| m.forward(rows.clone())),
                b'S' | b'P' => {
                    if let Some(p) = pre {
                        self.gather(m, p)
                    } else {
                        m.forward(rows.clone())
                    }
                }
                b'U' => m.forward(black_box(pre.map_or(rows, |p| &p.x)).clone()),
                _ => unreachable!(),
            }
        })
    }
    fn warm(&self) {
        let pre = self.prepared();
        let full = self.pair(b'A', None).map(read);
        for letter in LETTERS {
            let other = self.pair(
                letter,
                if letter == b'U' || letter == b'P' {
                    pre.as_ref()
                } else {
                    None
                },
            );
            for (expected, y) in full.iter().zip(other) {
                let y = read(y);
                if letter == b'U'
                    && let Some(p) = &pre
                {
                    let mut v = Vec::new();
                    for &i in &p.ids {
                        v.extend_from_slice(&y[i * self.s.a..(i + 1) * self.s.a]);
                    }
                    same(expected, &v)
                } else {
                    same(expected, &y);
                }
            }
        }
    }
    fn time(&self, letter: u8) -> u128 {
        let early = if letter == b'U' {
            self.prepared()
        } else {
            None
        };
        let begin = Instant::now();
        {
            let block = if letter == b'P' {
                self.prepared()
            } else {
                None
            };
            for _ in 0..48 {
                let [l, r] = self.pair(letter, early.as_ref().or(block.as_ref()));
                drop(black_box(l));
                drop(black_box(r));
            }
        }
        begin.elapsed().as_nanos()
    }
}
const LETTERS: [u8; 7] = *b"ACSBIPU";

fn main() {
    assert!(std::is_x86_feature_detected!("fma"));
    let inputs = [
        ("cliff", 48, 127, 4, 147, 37),
        ("lake", 16, 127, 4, 34, 11),
        ("inventory", 13, 127, 5, 55, 13),
        ("cliff_distinct", 48, 127, 4, 147, 147),
        ("lake_distinct", 16, 127, 4, 34, 34),
        ("inventory_distinct", 13, 127, 5, 55, 55),
        ("lake_single", 16, 127, 4, 34, 1),
        ("braking", 2, 32, 3, 64, 64),
    ];
    let tasks = inputs.map(Work::new);
    for t in &tasks {
        t.warm();
    }
    println!("block\tcase\torder\teval\telapsed_ns");
    for block in 0..14 {
        let mut order = LETTERS;
        order.rotate_left(block % 7);
        if block >= 7 {
            order.reverse();
        }
        for i in 0..tasks.len() {
            let t = &tasks[(block + i) % tasks.len()];
            for (index, &letter) in order.iter().enumerate() {
                let elapsed = t.time(letter);
                println!(
                    "{block}\t{}\t{index}\t{}\t{elapsed}",
                    t.label, letter as char
                );
            }
        }
    }
}
