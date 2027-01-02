// Staged only. Count calls to expand(), including later revisits only once.
// The host reads the plane outside every timer.
impl CudaForest {
    pub fn expansions(&self) -> Vec<u32> {
        let parts = self.client.read(vec![self.result.handle.clone()]).unwrap();
        let [ints] = parts.as_slice() else {
            panic!("missing report");
        };
        u32::from_bytes(ints)[2 * self.rows..3 * self.rows].to_vec()
    }
}
