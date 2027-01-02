//! Execute every requested episode before submitting its action's full batch.

use crate::grid::{Grid, Snapshot, Trial, batch};
use arbolearn::{
    rng::Rng,
    sampled::{Finalists, HalvingBudget, HalvingRoot, Outcome},
};

#[derive(Debug, PartialEq)]
pub struct Decision {
    pub full: Finalists<usize>,
    pub retained: Outcome<usize>,
    pub paired: Outcome<usize>,
    pub best: usize,
}

#[derive(Debug, PartialEq)]
pub struct Visit {
    pub arm: usize,
    pub index: u32,
    pub seed: u64,
    pub row: Trial,
}

#[derive(Debug, PartialEq)]
pub struct ResultRow {
    pub visits: Vec<Visit>,
    pub decision: Option<Decision>,
    pub steps: [usize; 2],
}

fn run_group<G: Grid, const MODE: usize>(
    root: &Snapshot<G>,
    policy: &[usize],
    visits: &mut Vec<Visit>,
    arms: &[usize],
    draw: u32,
    seeds: &[u64],
) -> usize {
    let mut rows = [Trial::default(); 4];
    let used = batch::<G, MODE>(root, policy, arms, seeds, &mut rows[..arms.len()]);
    for (i, &arm) in arms.iter().enumerate() {
        visits.push(Visit {
            arm,
            index: draw,
            seed: seeds[i],
            row: rows[i],
        });
    }
    used
}

pub fn evaluate<G: Grid, const MODE: usize>(
    root: &Snapshot<G>,
    policy: &[usize],
    episodes: u32,
    seed: u64,
) -> ResultRow {
    let mut steps = [0, 0];
    if episodes == 0 {
        // Independent negative controls never enter paired estimation.
        let mut visits = Vec::with_capacity(32);
        let mut draws = Rng::new(seed);
        for index in 0..8 {
            let keys: [u64; 4] = std::array::from_fn(|_| draws.next_u64());
            steps[0] +=
                run_group::<G, MODE>(root, policy, &mut visits, &[0, 1, 2, 3], index, &keys);
        }
        return ResultRow {
            visits,
            decision: None,
            steps,
        };
    }
    let budget = HalvingBudget {
        episodes,
        initial_rounds: 2,
        finalists: 2,
    };
    let mut tree = HalvingRoot::new(vec![0, 1, 2, 3], seed, budget).unwrap();
    let mut visits = Vec::with_capacity(episodes as usize);
    for (phase, used) in steps.iter_mut().enumerate() {
        let requests: Vec<_> = tree.requests().collect();
        assert_eq!(requests.len(), 4 >> phase);
        let first = requests[0].first;
        let mut draws: Vec<_> = requests.iter().map(|r| r.scenario_seeds()).collect();
        let mut returns: Vec<_> = requests
            .iter()
            .map(|r| Vec::with_capacity(r.episodes))
            .collect();
        let n = requests.iter().map(|r| r.episodes).max().unwrap();
        for i in 0..n {
            let mut slots = [0; 4];
            let mut seeds = [0; 4];
            let mut count = 0;
            for (request, stream) in requests.iter().zip(&mut draws) {
                assert_eq!(request.first, first);
                if let Some(s) = stream.next() {
                    slots[count] = request.slot;
                    seeds[count] = s;
                    assert_eq!(s, seeds[0]);
                    count += 1;
                }
            }
            let begin = visits.len();
            *used += run_group::<G, MODE>(
                root,
                policy,
                &mut visits,
                &slots[..count],
                first + i as u32,
                &seeds[..count],
            );
            for v in &visits[begin..] {
                let j = requests.iter().position(|r| r.slot == v.arm).unwrap();
                returns[j].push(f64::from(v.row.reward));
            }
        }
        for (request, values) in requests.into_iter().zip(returns) {
            tree.submit(request, &values).unwrap();
        }
    }
    assert_eq!(tree.completed(), episodes);
    let full = tree.finish().unwrap();
    let decision = Decision {
        best: full.best_paired_slot().unwrap(),
        retained: full.retained(),
        paired: full.paired_estimates().unwrap(),
        full,
    };
    ResultRow {
        visits,
        decision: Some(decision),
        steps,
    }
}
