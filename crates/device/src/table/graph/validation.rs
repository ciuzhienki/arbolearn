//! Check all rows before constructing a graph key. A key in a cycle
//! without a repetition rule can make one simulation loop forever.

use super::*;

impl<U: Utility, F: Precision> TableGame<'_, U, F> {
    fn topological(self) -> Result<Vec<usize>, Error> {
        let mut incoming = vec![0usize; self.table.states];
        for state in 0..self.table.states {
            let row = self.at(state)?;
            row.check_payoff(row.values())?;
            let header = row.header();
            for (a, p) in row.slots() {
                if header[1] == 0 && single::convert(p, true).is_none() {
                    return Err(Error::Model { state });
                }
                row.check_payoff(&row.edge(a)[1..])?;
                incoming[header[a + 2] as usize] += 1;
            }
        }
        // Kahn's queue is also the final order. No recursion or reverse
        // adjacency lists, even for long chains and high fan-in.
        let mut order: Vec<_> = (0..self.table.states)
            .filter(|&s| incoming[s] == 0)
            .collect();
        let mut next = 0;
        while let Some(&state) = order.get(next) {
            let row = self.at(state)?;
            for (a, _) in row.slots() {
                let child = row.header()[a + 2] as usize;
                incoming[child] -= 1;
                if incoming[child] == 0 {
                    order.push(child)
                }
            }
            next += 1;
        }
        if let Some(state) = incoming.iter().position(|&n| n > 0) {
            return Err(Error::Model { state });
        }
        Ok(order)
    }

    pub(super) fn validate(self) -> Result<(U, U), Error> {
        let order = self.topological()?;
        // Reuse one pair per state across players. The hull includes
        // every action, hence any choice of player or chance probabilities.
        let mut paths = vec![[0.; 2]; self.table.states];
        let mut bounds = vec![[f64::INFINITY, f64::NEG_INFINITY]; self.table.players];
        for (p, endpoints) in bounds.iter_mut().enumerate() {
            for &state in order.iter().rev() {
                let row = self.at(state)?;
                let mut interval = None;
                for (a, _) in row.slots() {
                    let child = row.header()[a + 2] as usize;
                    let edge = row.edge(a);
                    let step = Backup::<f64> {
                        reward: edge[p + 1].into(),
                        discount: edge[0].into(),
                    };
                    let (lo, hi) = step.enclose(paths[child].into());
                    if !lo.is_finite() || !hi.is_finite() {
                        return Err(Error::Model { state });
                    }
                    let [min, max] = interval.get_or_insert([lo, hi]);
                    *min = min.min(lo);
                    *max = max.max(hi);
                }
                let [lo, hi] = interval.unwrap_or_else(|| [row.values()[p].into(); 2]);
                paths[state] = [lo, hi];
                endpoints[0] = endpoints[0].min(lo);
                endpoints[1] = endpoints[1].max(hi);
            }
        }
        let corner = |i: usize| U::from_coordinates(|p| bounds[usize::from(p)][i]);
        let (a, b) = (corner(0), corner(1));
        // A compact zero-sum type reads only one coordinate. It must
        // reproduce the complete box, possibly reversing some endpoints.
        for p in 0..U::PLAYERS {
            let (x, y) = (a.of(p), b.of(p));
            if [x.min(y), x.max(y)] != bounds[usize::from(p)] {
                return Err(Error::Dimensions);
            }
        }
        Ok((a, b))
    }
}
