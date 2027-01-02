//! Timed deployment of the historical dispatch control.

use super::*;

impl Panel {
    pub(crate) fn dispatch(&self, seed: u64) -> Play {
        let mut order = std::array::from_fn::<_, N, _>(|i| i as u8);
        Rng::new(!seed).shuffle(&mut order);
        order.sort_by(|&a, &b| {
            let x = self.jobs[usize::from(a)];
            let y = self.jobs[usize::from(b)];
            (y.weight * x.span).cmp(&(x.weight * y.span))
        });
        let mut best = i32::MIN;
        let mut result = Play {
            rows: 1,
            ..Play::default()
        };
        for first in 0..N as u8 {
            let mut clock = 0;
            let mut total = 0;
            for i in std::iter::once(first).chain(order.iter().copied().filter(|&a| a != first)) {
                let job = self.jobs[usize::from(i)];
                total += job.score(clock);
                clock += job.span;
                result.moves += 1;
            }
            if total > best {
                best = total;
                result.action = first;
            }
        }
        result
    }
}
