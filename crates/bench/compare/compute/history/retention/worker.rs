// Each request reuses the exact screen implementation for the network and the ten memory rules.
impl Report {
    fn collect(
        &mut self,
        task: Task,
        [replay, init, mask, jump, local]: [u64; 5],
        requested: &[u8],
    ) {
        let order = sampling::order(mask);
        let time = |seed, i| 169 + (132. * task::draw(seed, i)) as usize;
        let shared = time(jump, 0);
        let times = std::array::from_fn(|i| time(local, i));
        for t in std::iter::once(shared).chain(times) {
            self.data.extend((t as u16).to_le_bytes());
        }
        self.data.extend(order.iter().map(|a| a[2] as u8));
        let mut fits = requested.as_chunks::<10>().0.iter();
        for changes in [[usize::MAX; 5], [shared; 5], times] {
            let first = *changes.iter().min().unwrap();
            let mark = if first == usize::MAX { shared } else { first };
            let start = Instant::now();
            let mut batches: Vec<Batch> = (0..672)
                .map(|step| task.batch(replay, step, changes.map(|t| step + 1 >= t)))
                .collect();
            self.clocks.push(start.elapsed().as_nanos() as u64);
            for visible in [3, 2] {
                if visible == 2 {
                    let start = Instant::now();
                    for batch in &mut batches {
                        for (samples, slots) in batch.iter_mut().zip(&order) {
                            samples[slots[2]] = Sample {
                                reward: f64::NEG_INFINITY,
                                next: None,
                            };
                        }
                    }
                    self.clocks.push(start.elapsed().as_nanos() as u64);
                }
                let selected = fits.next().unwrap();
                assert_eq!(&selected[7..], &[1, 1, 1]);
                for (id, &on) in selected.iter().enumerate() {
                    if on == 1 {
                        self.fit(&batches, init, visible, id, mark);
                    }
                }
            }
        }
        assert_eq!(fits.len(), 0);
    }
}

fn main() -> std::io::Result<()> {
    let mut input = [0; 105];
    std::io::stdin().lock().read_exact(&mut input)?;
    assert_eq!(&input[..4], b"RTN1");
    let seeds = std::array::from_fn(|i| {
        u64::from_le_bytes(input[4 + i * 8..12 + i * 8].try_into().unwrap())
    });
    let task = [Task::Dispatch, Task::Reserve][input[44] as usize];
    let mut report = Report {
        data: input.to_vec(),
        ..Report::default()
    };
    report.collect(task, seeds, &input[45..]);
    std::io::stdout().lock().write_all(&report.data)?;
    let mut clock = std::io::stderr().lock();
    for v in report.clocks {
        writeln!(clock, "{v}")?;
    }
    Ok(())
}
