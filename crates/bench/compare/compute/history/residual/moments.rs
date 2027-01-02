// Store sufficient statistics for either budget, keeping masked observations out of every sum.
fn block(batches: &[Batch]) -> [[f64; 4]; 90] {
    let mut data = [[0.; 4]; 90];
    for batch in batches {
        for (sample, row) in batch.iter().flatten().zip(&mut data) {
            let r = sample.reward;
            if r == f64::NEG_INFINITY {
                continue;
            }
            assert!(r.abs() <= 1.5);
            let high = sample.next.map_or(0., |i| (i % 2) as f64);
            for (z, add) in row.iter_mut().zip([r, r * r, high, r * high]) {
                *z += add;
            }
        }
    }
    data
}

impl Report {
    fn moments(&mut self, batches: &[Batch]) {
        let start = Instant::now();
        assert_eq!(batches.len(), 672);
        for batch in batches.as_chunks::<28>().0 {
            for x in block(batch).as_flattened() {
                self.data.extend(x.to_le_bytes());
            }
        }
        self.clocks.push(start.elapsed().as_nanos() as u64);
    }

    fn emit_values(&mut self, id: usize, requests: &[u8]) {
        assert_eq!(requests.len(), 4);
        assert_eq!(self.values.len(), 16);
        for (j, item) in requests.as_chunks::<2>().0.iter().enumerate() {
            assert!(item[1] < 8);
            if id == usize::from(item[0]) {
                let q = &self.values[8 * j + usize::from(item[1])];
                for x in q.as_flattened() {
                    assert!(x.is_finite());
                    self.data.extend(x.to_le_bytes());
                }
            }
        }
    }
}
