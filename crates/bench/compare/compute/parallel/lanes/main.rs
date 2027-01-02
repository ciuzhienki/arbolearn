//! Match certified inputs within one option dynamics callback.

use arbolearn::rl::options::Request;

#[cfg(test)]
mod cliff;
#[cfg(test)]
mod contract;

// Only the simulator knows whether it can certify a complete transition.
// The executor supplies unique lane indices and an empty reply buffer.
// On failure discard the entire batch, including simulator snapshots.
fn advance<S, A: Eq, World: Clone, Key: Eq, Reply: Clone, Error>(
    requests: &[Request<'_, S, A>],
    worlds: &mut [World],
    replies: &mut Vec<Reply>,
    groups: &mut Vec<(usize, Key)>,
    certify: impl Fn(&World, &Request<'_, S, A>) -> Option<Key>,
    mut simulate: impl FnMut(&mut World, &Request<'_, S, A>) -> Result<Reply, Error>,
) -> Result<(), Error> {
    debug_assert!(replies.is_empty());
    groups.clear();
    for (index, query) in requests.iter().enumerate() {
        if requests.len() > 1
            && let Some(key) = certify(&worlds[query.lane], query)
        {
            // Indices here refer to requests. The simulator uses original lanes.
            if let Some(&(first, _)) = groups
                .iter()
                .find(|(i, k)| requests[*i].action == query.action && *k == key)
            {
                worlds[query.lane] = worlds[requests[first].lane].clone();
                replies.push(replies[first].clone());
                continue;
            }
            groups.push((index, key));
        }
        replies.push(simulate(&mut worlds[query.lane], query)?);
    }
    Ok(())
}
