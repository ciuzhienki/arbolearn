//! Check each slot and physical action directly, including torque bits.
use super::{Model, Result, Root, search::*};
use arbolearn::sampled::TreeConfig;

pub(super) const HEADER: &str = "task,budget,roots,prev_budget,prev_matched,changed_action,visit_ties,exact_ties,lead_one,external_early,cache_early,extra_early,replay_only,full_visits,external_visits,cache_visits,full_requests,external_requests,cache_requests,model_reward_sd,checksum";

#[derive(Default)]
struct Work {
    visits: u64,
    requests: u64,
    early: usize,
}

impl Work {
    fn add<A>(&mut self, pick: &Pick<A>, budget: u32) {
        self.visits += u64::from(pick.visits);
        self.requests += u64::from(pick.requests);
        self.early += usize::from(pick.visits < budget);
    }
}

fn check_prefix<A>(short: &Pick<A>, long: &Pick<A>) {
    assert!(short.visits <= long.visits && short.requests <= long.requests);
    assert!(long.visits - short.visits >= long.requests - short.requests);
}

pub(super) fn run<S: Model>(task: &str, roots: &[Root<S>], mut config: TreeConfig) -> Result<()> {
    let mut previous = Vec::new();
    let mut prev_budget = 0;
    for budget in [1, 2, 3, 4, 8, 12, 13, 14, 16, 17, 32, 64, 128, 256] {
        config.simulations = budget;
        let count = if task == "pendulum" && (12..=14).contains(&budget) {
            roots.len()
        } else {
            2048
        };
        let mut current = Vec::with_capacity(count);
        let (mut ties, mut exact, mut one) = (0, 0, 0);
        let (mut earlier, mut replay_only) = (0, 0);
        let (mut full, mut external, mut cache) =
            (Work::default(), Work::default(), Work::default());
        let (mut rewards, mut squares, mut hash) = (0., 0., 0);
        for (i, root) in roots.iter().take(count).enumerate() {
            let reference = play::<FULL, true, _>(root, config)?;
            let once = play::<ONCE, true, _>(root, config)?;
            let outside = play::<EXTERNAL, true, _>(root, config)?;
            let inside = play::<CACHE, true, _>(root, config)?;
            let label = |p: &Pick<S::Action>| (p.slot, p.action, S::bits(p.action));
            for other in [&once, &outside, &inside] {
                assert_eq!(
                    label(other),
                    label(&reference),
                    "{task} budget {budget} root {i} tree seed {}",
                    root.1
                );
            }
            assert_eq!((reference.visits, once.visits), (budget, budget));
            assert_eq!(reference.requests, once.requests);
            check_prefix(&outside, &reference);
            check_prefix(&inside, &outside);
            full.add(&reference, budget);
            external.add(&outside, budget);
            cache.add(&inside, budget);
            if inside.visits < outside.visits {
                earlier += 1;
                replay_only += usize::from(inside.requests == outside.requests);
            }
            current.push(S::bits(reference.action));
            hash = digest::<S>(hash, &reference);
            let d = reference.diagnostics;
            ties += usize::from(d.lead == 0);
            exact += usize::from(d.exact_tie);
            one += usize::from(d.lead == 1);
            rewards += d.rewards;
            squares += d.squares;
        }
        let matched = previous.len().min(current.len());
        let changed = previous
            .iter()
            .zip(&current)
            .filter(|(a, b)| a != b)
            .count();
        let n = full.requests as f64;
        let sd = (squares / n - (rewards / n).powi(2)).max(0.).sqrt();
        println!(
            "{task},{budget},{count},{prev_budget},{matched},{changed},{ties},{exact},{one},{},{},{earlier},{replay_only},{},{},{},{},{},{},{sd},{hash}",
            external.early,
            cache.early,
            full.visits,
            external.visits,
            cache.visits,
            full.requests,
            external.requests,
            cache.requests
        );
        previous = current;
        prev_budget = budget;
    }
    Ok(())
}
