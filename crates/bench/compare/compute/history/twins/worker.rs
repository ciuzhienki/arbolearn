// The build helper imports the prior masked loss, learner, and action order.
use std::collections::VecDeque;
use std::io::Read;

mod task {
    pub use crate::regional::{ACTIONS, ANCHORS, GAMMA, Row, Sample, TEST, TRAIN, draw, support};

    pub fn features(row: usize) -> [f64; 3] {
        if row < TRAIN + TEST {
            return crate::regional::features(row);
        }
        assert!(row < TRAIN + TEST + 18);
        [
            [0., -0.25, 0.25][(row - TRAIN - TEST) / 6],
            (row / 2 % 3) as f64 - 1.,
            (row % 2 * 2) as f64 - 1.,
        ]
    }
}

const CUTS: [usize; 4] = [252, 336, 588, 672];
type Cell = (f64, u16, u16);
type Law = [f64; 3];

fn event([p, r, b]: Law, u: f64) -> (f64, usize) {
    assert!((0.0..=1.0).contains(&p));
    let hit = usize::from(u < p);
    (r + b * hit as f64, hit)
}

fn store(cells: &[Cell], out: &mut Vec<u8>) {
    for &(r, k, n) in cells {
        assert!(r.is_finite() && k <= n);
        out.extend(r.to_le_bytes());
        out.extend(k.to_le_bytes());
        out.extend(n.to_le_bytes());
    }
}

fn probe(laws: &[Law; 18], seed: u64) -> [Cell; 18] {
    std::array::from_fn(|k| {
        let mut r = 0.;
        let mut hits = 0;
        for i in 0..140 {
            let (reward, y) = event(laws[k], task::draw(seed, i * 18 + k));
            r += reward;
            hits += y as u16;
        }
        (r, hits, 140)
    })
}

struct Observations<'a> {
    laws: &'a [Law; 90],
    order: &'a [u8],
    replay: u64,
    visible: usize,
}

impl Observations<'_> {
    fn batch(&self, step: usize, table: &mut Table) -> [[task::Sample; 3]; TRAIN] {
        let m = self.visible;
        std::array::from_fn(|i| {
            let a = self.order[3 * i + step % m] as usize;
            let k = 3 * i + a;
            let (r, y) = event(self.laws[k], task::draw(self.replay, 90 * (step / m) + k));
            let (reward, hits, n) = &mut table[k];
            *reward += r;
            *hits += y as u16;
            *n += 1;
            let mut xs = [task::Sample {
                reward: f64::NEG_INFINITY,
                next: None,
            }; 3];
            xs[a] = task::Sample {
                reward: r,
                next: (i % 6 < 4).then_some(i / 2 * 2 + 2 + y),
            };
            xs
        })
    }
}

struct Measurements {
    out: Vec<u8>,
    ns: Vec<u128>,
    gap: bool,
    witness: bool,
    rotation: usize,
}

fn predict<const N: usize>(m: &Model, offset: usize) -> [u8; N] {
    let mut ties = 0;
    std::array::from_fn(|j| choose(scores(m, j + offset), &mut ties))
}

impl Measurements {
    fn record(
        &mut self,
        ring: &VecDeque<Model>,
        rows: &Table,
        counts: [u128; 3],
        step: usize,
        main: bool,
    ) {
        assert_eq!(ring.len(), 9);
        self.out.extend((step as u16).to_le_bytes());
        store(rows, &mut self.out);
        self.ns.extend(counts);
        let mut times = [0; 18];
        let mut avg = RULES.map(|r| Average::new(r, 9));
        for (k, rule) in avg.iter_mut().enumerate() {
            timed(&mut times[k], || {
                for snapshot in ring {
                    rule.push(snapshot, &[]).unwrap();
                }
            });
        }
        let models: [&Model; 8] = std::array::from_fn(|k| {
            if k == 7 {
                ring.back().unwrap()
            } else {
                avg[k].weights().unwrap().try_into().unwrap()
            }
        });
        for model in models {
            self.out
                .extend(timed(&mut times[7], || predict::<TRAIN>(model, 0)));
        }
        if main {
            for model in models {
                self.out
                    .extend(timed(&mut times[8], || predict::<18>(model, TRAIN + TEST)));
            }
            if self.gap {
                let mut pi = [[0u8; TEST]; 8];
                for k in 0..8 {
                    let j = (k + self.rotation) % 8;
                    pi[j] = timed(&mut times[9 + j], || predict(models[j], TRAIN));
                }
                self.out.extend(pi.into_iter().flatten());
            }
        }
        if self.witness {
            for v in ring.iter().flatten() {
                assert!(v.is_finite());
                self.out.extend(v.to_le_bytes());
            }
        }
        times[17] = step as u128;
        self.ns.extend(times);
    }

    fn fit(&mut self, source: Observations<'_>, seed: u64, main: bool) {
        let mut clocks = [0; 3];
        let mut learner = timed(&mut clocks[1], || Learner::new(seed, loss::Loss::Masked));
        let mut data = [(0., 0, 0); 90];
        let mut ring = VecDeque::with_capacity(9);
        for i in 0..672 {
            let batch = timed(&mut clocks[0], || source.batch(i, &mut data));
            timed(&mut clocks[1], || learner.advance(&batch));
            if learner.step.is_multiple_of(28) {
                timed(&mut clocks[2], || {
                    if ring.len() == 9 {
                        ring.pop_front();
                    }
                    ring.push_back(learner.online);
                });
            }
            if CUTS.contains(&learner.step) {
                assert_eq!(ring.back(), Some(&learner.online));
                self.record(&ring, &data, clocks, learner.step, main);
            }
        }
    }
}

fn main() -> io::Result<()> {
    let mut packet = Vec::new();
    io::stdin().read_to_end(&mut packet)?;
    assert_eq!(packet.len(), 78 + 180 * 24);
    assert_eq!(&packet[..4], b"TWN\x01");
    let args: Vec<_> = packet[4..76]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| u64::from_le_bytes(*w))
        .collect();
    assert!(packet[76] <= 1 && packet[77] <= 1);
    let mut words = packet[78..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| f64::from_le_bytes(*w));
    let mut law = || std::array::from_fn(|_| words.next().unwrap());
    let anchors: [Law; 90] = std::array::from_fn(|_| law());
    let tests: [[Law; 18]; 5] = std::array::from_fn(|_| std::array::from_fn(|_| law()));
    assert_eq!(words.next(), None);
    let xs = task::support(args[1]);
    task::ANCHORS.set(xs).unwrap();
    let mut order = Vec::new();
    sampling::Generator::new(xs, [0, 0, 0, args[2], 0], 3, false, false).describe(&mut order);
    let mut job = Measurements {
        out: packet[..78].to_vec(),
        ns: Vec::new(),
        gap: packet[76] != 0,
        witness: packet[77] != 0,
        rotation: (args[1] >> 1) as usize % 8,
    };
    job.out.extend(&order[5..]);
    for laws in tests {
        let mut elapsed = 0;
        let rows = timed(&mut elapsed, || probe(&laws, args[7]));
        job.ns.push(elapsed);
        store(&rows, &mut job.out);
    }
    for main in [true, false] {
        let j = if main { 3 } else { 5 };
        for visible in [1, 3] {
            let source = Observations {
                laws: &anchors,
                order: &order[5..],
                replay: args[j],
                visible,
            };
            job.fit(source, args[j + 1], main);
        }
    }
    assert_eq!(job.ns.len(), 341);
    let mut err = io::stderr().lock();
    for v in job.ns {
        writeln!(err, "{v}")?;
    }
    io::stdout().lock().write_all(&job.out)
}

#[test]
fn success_counts_include_terminal_labels() {
    let order: Vec<_> = (0..90).map(|i| ((i + 2) % 3) as u8).collect();
    let laws = [[1., -0.25, 1.]; 90];
    for visible in [1, 3] {
        let generator = Observations {
            laws: &laws,
            order: &order,
            replay: 100,
            visible,
        };
        let mut data = [(0., 0, 0); 90];
        for i in 0..672 {
            let b = generator.batch(i, &mut data);
            for (index, states) in b.iter().enumerate() {
                let a = order[i % visible] as usize;
                assert_eq!(states[a].reward, 0.75);
                assert_eq!(states[a].next, (index % 6 < 4).then_some(index / 2 * 2 + 3));
                assert_eq!(states.iter().filter(|s| s.reward.is_finite()).count(), 1);
            }
            if CUTS.contains(&(i + 1)) {
                for (k, &(r, h, n)) in data.iter().enumerate() {
                    let m = if visible == 1 && k % 3 != 2 {
                        0
                    } else {
                        ((i + 1) / visible) as u16
                    };
                    assert_eq!((r, h, n), (m as f64 * 0.75, m, m));
                }
            }
        }
    }
}

#[test]
fn independent_location_and_age() {
    for i in 0..6 {
        assert_eq!(
            task::features(TRAIN + TEST + i),
            [0., (i / 2) as f64 - 1., (i % 2 * 2) as f64 - 1.]
        );
    }
    let cells = probe(&[[0., -1., 0.]; 18], 10);
    assert_eq!(cells, [(-140., 0, 140); 18]);
    for n in CUTS {
        assert!(n >= 252 && n.is_multiple_of(28));
    }
}
