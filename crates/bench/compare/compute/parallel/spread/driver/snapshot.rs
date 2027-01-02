// Staged only. Inspect a revalued snapshot before applying any root rule.
impl CudaRootBatch {
    pub fn inspection(&self) -> Vec<u64> {
        let parts = self
            .client
            .read(vec![self.counts.handle.clone(), self.scores.handle.clone()])
            .unwrap();
        let [ints, values] = parts.as_slice() else {
            panic!("missing snapshot");
        };
        let counts = u32::from_bytes(ints);
        let scores = f64::from_bytes(values);
        assert_eq!(counts.len(), self.counts.len);
        assert_eq!(scores.len(), self.scores.len);
        assert_eq!(counts.len(), scores.len());
        counts
            .iter()
            .copied()
            .map(u64::from)
            .chain(scores.iter().map(|f| f.to_bits()))
            .collect()
    }
}
