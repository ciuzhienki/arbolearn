// Shared training prefixes, empirical center probes, and branches with or without new coordinates.
// The build helper supplies the masked learner, sampler, and streaming average.

mod direct;
static SCREEN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
const EXTRA: [Rule; 3] = [Rule::Swa(4), Rule::Swa(6), Rule::Swa(8)];
const MODELS: usize = 19;
const CENTER: usize = TRAIN + TEST;
type Batch = [[task::Sample; 3]; TRAIN];

struct Packet {
    origin: usize,
    batches: Vec<Batch>,
    counts: [Cell; 18],
}

impl Packet {
    fn new(laws: &[Law; 18], seed: u64, origin: usize) -> Self {
        let mut counts = [(0., 0, 0); 18];
        let mut batches = Vec::with_capacity(84);
        for b in 0..84 {
            batches.push(std::array::from_fn(|i| {
                let group = 5 * b + i / 6;
                let a = group % 3;
                let pair = 3 * (i % 6) + a;
                let index = 18 * (group / 3) + pair;
                let (reward, y) = event(laws[pair], task::draw(seed, index));
                let row = &mut counts[pair];
                row.0 += reward;
                row.1 += y as u16;
                row.2 += 1;
                let mut obs = [task::Sample {
                    reward: f64::NEG_INFINITY,
                    next: None,
                }; 3];
                obs[a] = task::Sample {
                    reward,
                    next: (i % 6 < 4).then_some(i / 2 * 2 + 2 + y),
                };
                obs
            }));
        }
        Self {
            origin,
            batches,
            counts,
        }
    }
}

#[derive(Clone)]
struct Path {
    learner: Learner,
    copies: VecDeque<Model>,
    ns: [u128; 2],
    audit: bool,
    trace: Vec<u8>,
    content: u64,
}

impl Path {
    fn new(seed: u64, audit: bool) -> Self {
        let mut ns = [0; 2];
        let learner = timed(&mut ns[0], || Learner::new(seed, loss::Loss::Masked));
        Self {
            learner,
            audit,
            trace: Vec::new(),
            content: 0,
            copies: VecDeque::with_capacity(9),
            ns,
        }
    }

    fn step(
        &mut self,
        tag: u8,
        index: usize,
        batch: &Batch,
        probe: Option<(usize, &[task::Row; 6])>,
    ) {
        let mut token = 0u64;
        for actions in batch {
            let a = actions.iter().position(|x| x.reward.is_finite()).unwrap();
            let obs = actions[a];
            let marker =
                obs.reward.to_bits() ^ ((a as u64) << 8) ^ obs.next.map_or(0, |i| i as u64 + 1);
            token = token.wrapping_mul(1_000_003).wrapping_add(marker);
        }
        self.content = self.content.wrapping_mul(1_000_033).wrapping_add(token);
        self.trace.push(tag);
        self.trace
            .extend(u16::try_from(index).unwrap().to_le_bytes());
        let before = self.audit.then(|| direct::state(&self.learner));
        timed(&mut self.ns[0], || self.learner.advance(probe, batch));
        if let Some(state) = before {
            direct::verify(state, &self.learner, batch, probe.map(|p| p.0));
        }
        if self.learner.step.is_multiple_of(learn::PERIOD) {
            timed(&mut self.ns[1], || {
                if self.copies.len() == 9 {
                    self.copies.pop_front();
                }
                self.copies.push_back(self.learner.online);
            });
        }
    }

    fn continue_fit(&mut self, tape: &[Batch], data: Option<&Packet>, stride: usize) {
        let end = self.learner.step + stride * 84;
        assert!(self.learner.step >= 84 && self.learner.step.is_multiple_of(learn::PERIOD));
        let mut cursor = self.learner.step;
        let mut cache = [[0.; 3]; 6];
        let mut period = usize::MAX;
        let mut fills = 0;
        for i in 0..84 {
            for _ in 1..stride {
                self.step(255, cursor, &tape[cursor], None);
                cursor += 1;
            }
            let Some(data) = data else {
                self.step(254, i, &tape[i], None);
                continue;
            };
            let next = self.learner.step / learn::PERIOD;
            if next != period {
                cache = timed(&mut self.ns[0], || self.learner.probe(data.origin));
                period = next;
                fills += 1;
            }
            self.step(
                data.origin as u8,
                i,
                &data.batches[i],
                Some((data.origin, &cache)),
            );
        }
        assert_eq!(fills, if data.is_some() { stride * 3 } else { 0 });
        assert_eq!(cursor, end - 84);
        assert_eq!(self.learner.step, end);
    }
}

struct Record {
    out: Vec<u8>,
    ns: Vec<u128>,
    witness: bool,
    rotation: usize,
}

impl Record {
    fn record(&mut self, path: &Path) {
        let ring = &path.copies;
        assert_eq!(ring.len(), 9);
        assert_eq!(ring.back(), Some(&path.learner.online));
        self.out.extend((path.learner.step as u16).to_le_bytes());
        assert_eq!(path.trace.len(), 3 * path.learner.step);
        self.ns.extend(path.ns);
        let mut times = [0; 4];
        let models: Vec<_> = timed(&mut times[0], || {
            RULES
                .into_iter()
                .chain(EXTRA)
                .map(|rule| {
                    let mut a = Average::new(rule, 9);
                    for model in ring {
                        a.push(model, &[]).unwrap();
                    }
                    a
                })
                .collect()
        });
        let all: Vec<&Model> = models
            .iter()
            .map(|a| a.weights().unwrap().try_into().unwrap())
            .chain(ring)
            .collect();
        assert_eq!(all.len(), MODELS);
        let mut policies = [[0u8; CENTER + 6]; MODELS];
        let mut ties = 0;
        for j in 0..MODELS {
            let k = (self.rotation + j) % MODELS;
            let mut count = 0;
            for (q, rows) in [0..TRAIN, TRAIN..CENTER, CENTER..CENTER + 6]
                .into_iter()
                .enumerate()
            {
                timed(&mut times[q + 1], || {
                    for i in rows {
                        policies[k][i] = choose(scores(all[k], i), &mut count);
                    }
                });
            }
            ties += u16::from(count);
        }
        self.out.extend(ties.to_le_bytes());
        self.out.extend(&path.trace);
        self.out.extend(path.content.to_le_bytes());
        self.out.extend(policies.into_iter().flatten());
        self.ns.extend(times);
        if self.witness {
            for v in ring.iter().flatten() {
                assert!(v.is_finite());
                self.out.extend(v.to_le_bytes());
            }
        }
    }

    fn fit(&mut self, obs: Observations<'_>, initial: u64, probes: &[Packet; 4]) {
        let mut tape = Vec::with_capacity(672);
        let mut rows = [(0., 0, 0); 90];
        let mut elapsed = 0;
        let mut base = Path::new(initial, self.witness);
        for t in [336, 672] {
            let mut branches = Vec::new();
            while base.learner.step < t {
                let step = base.learner.step;
                if [t - 252, t - 168].contains(&step) {
                    self.ns.extend(base.ns);
                    branches.push(base.clone());
                }
                let batch = timed(&mut elapsed, || obs.batch(step, &mut rows));
                base.step(255, step, &batch, None);
                tape.push(batch);
                if CUTS.contains(&base.learner.step) {
                    self.ns.push(elapsed);
                    store(&rows, &mut self.out);
                    self.record(&base);
                }
            }
            assert_eq!(branches.len(), 2);
            for (start, stride) in branches.iter().zip([3, 2]) {
                for packet in probes.iter().map(Some).chain([None]) {
                    let mut branch = start.clone();
                    branch.continue_fit(&tape[..t - 84], packet, stride);
                    self.record(&branch);
                }
            }
        }
    }
}

fn main() -> io::Result<()> {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    assert_eq!(bytes.len(), 78 + 162 * 24);
    assert_eq!(&bytes[..4], b"INT\x01");
    assert!(bytes[76] <= 1);
    SCREEN.set(bytes[76] == 1).unwrap();
    assert!(bytes[77] <= 1);
    let args: Vec<_> = bytes[4..76]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| u64::from_le_bytes(*w))
        .collect();
    let mut raw = bytes[78..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|w| f64::from_le_bytes(*w));
    let mut law = || std::array::from_fn(|_| raw.next().unwrap());
    let training: [Law; 90] = std::array::from_fn(|_| law());
    let extra: [[Law; 18]; 4] = std::array::from_fn(|_| std::array::from_fn(|_| law()));
    assert_eq!(raw.next(), None);
    let xs = task::support(args[1]);
    task::ANCHORS.set(xs).unwrap();
    let mut order = Vec::new();
    sampling::Generator::new(xs, [0, 0, 0, args[2], 0], 3, false, false).describe(&mut order);
    let mut record = Record {
        out: bytes[..78].to_vec(),
        ns: Vec::new(),
        witness: bytes[77] != 0,
        rotation: args[1] as usize % MODELS,
    };
    record.out.extend(&order[5..]);
    let probes: [Packet; 4] = std::array::from_fn(|j| {
        let origin = if j == 0 {
            let x = if args[8] & 1 == 0 { 0.25 } else { 0.75 };
            6 * xs.iter().position(|&v| v == x).unwrap()
        } else {
            CENTER
        };
        let mut ns = 0;
        let result = timed(&mut ns, || Packet::new(&extra[j], args[7], origin));
        assert_eq!(result.counts, probe(&extra[j], args[7]));
        record.ns.push(ns);
        store(&result.counts, &mut record.out);
        result
    });
    for visible in [1, 3] {
        record.fit(
            Observations {
                laws: &training,
                order: &order[5..],
                replay: args[3],
                visible,
            },
            args[4],
            &probes,
        );
    }
    assert_eq!(record.ns.len(), 316);
    for value in record.ns {
        writeln!(io::stderr().lock(), "{value}")?;
    }
    io::stdout().lock().write_all(&record.out)
}

#[test]
fn schedule_uses_every_probe_once() {
    let packet = Packet::new(&[[1., -0.125, 1.]; 18], 1, CENTER);
    assert_eq!(packet.counts, [(122.5, 140, 140); 18]);
    let mut visits = [0; 18];
    for batch in &packet.batches {
        for (i, sample) in batch.iter().enumerate() {
            let a = sample.iter().position(|s| s.reward.is_finite()).unwrap();
            visits[3 * (i % 6) + a] += 1;
            assert_eq!(sample[a].next, (i % 6 < 4).then_some(i / 2 * 2 + 3));
            assert_eq!(sample.iter().filter(|s| s.reward.is_finite()).count(), 1);
        }
    }
    assert_eq!(visits, [140; 18]);
}

#[test]
#[ignore = "the build helper starts a separate process for this fixture to isolate the global anchor grid"]
fn probe_and_replay_cover_the_same_steps() {
    task::ANCHORS.get_or_init(|| task::support(1));
    SCREEN.get_or_init(|| true);
    let packet = Packet::new(&[[0.4, -0.125, 1.]; 18], 1, CENTER);
    let tape = packet.batches.repeat(3);
    for stride in [2, 3] {
        let mut base = Path::new(12345, true);
        for batch in &tape[..336 - stride * 84] {
            base.step(255, base.learner.step, batch, None);
        }
        let mut replay = base.clone();
        replay.continue_fit(&tape, None, stride);
        base.continue_fit(&tape, Some(&packet), stride);
        let n = 9 - stride * 3;
        for j in 0..9 {
            assert_eq!(base.copies[j] == replay.copies[j], j < n);
        }
        assert_eq!(base.learner.step, 336);
        assert_eq!(replay.learner.step, 336);
    }
}
