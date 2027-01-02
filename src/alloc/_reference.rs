//! Reference algorithms that the optimized allocators are tested against.

/// Gives each of `k` units to the edge with the largest next marginal, scanning every edge per unit; ties go to the lower edge index.
pub fn greedy<F>(edges: usize, k: u32, marginal: F) -> Vec<u32>
where
    F: Fn(usize, u32) -> f64,
{
    let mut out = vec![0_u32; edges];
    for _ in 0..k {
        let mut best: Option<(usize, f64)> = None;
        for (a, &t) in out.iter().enumerate() {
            let score = marginal(a, t);
            if best.is_none_or(|(_, s)| score > s) {
                best = Some((a, score));
            }
        }
        if let Some((a, _)) = best {
            out[a] += 1;
        }
    }
    out
}
