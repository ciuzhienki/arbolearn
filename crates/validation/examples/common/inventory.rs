use arbolearn::rl::mdp::{Branch, Error, Mdp};

// Same demand, costs, order mask, and initial stock as crates/burn/bench/q_control/problem.rs.
pub(super) fn model() -> Result<Mdp, Error> {
    const LIMIT: usize = 12;
    let states = (0..=LIMIT)
        .map(|stock| {
            (0..=4)
                .map(|order| {
                    let ready = stock + order;
                    if ready > LIMIT {
                        return Vec::new();
                    }
                    [0.1, 0.25, 0.35, 0.2, 0.1]
                        .into_iter()
                        .enumerate()
                        .map(|(demand, probability)| {
                            let sold = ready.min(demand);
                            let left = ready - sold;
                            let cost = 0.55 * order as f64
                                + 0.15 * left as f64
                                + 0.3 * (demand - sold) as f64
                                + if order > 0 { 0.2 } else { 0. };
                            Branch::new(probability, left, sold as f64 - cost)
                        })
                        .collect()
                })
                .collect()
        })
        .collect();
    Mdp::new(LIMIT / 2, states)
}
