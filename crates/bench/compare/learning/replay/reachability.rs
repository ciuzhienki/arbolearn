//! Identify the last recoverable decision after a lost successful stop.
use super::*;

#[cfg(test)]
fn reachable(cart: Cart, action: usize, left: usize, calls: &mut usize) -> Result<Option<bool>> {
    if *calls >= 100_000 {
        return Ok(None);
    }
    let (_, end, next) = advance(cart, action)?;
    *calls += 1;
    if end.done() || left == 1 {
        return Ok(Some(next.stopped()));
    }
    for a in 0..3 {
        match reachable(next, a, left - 1, calls)? {
            Some(false) => {}
            result => return Ok(result),
        }
    }
    Ok(Some(false))
}

// Search backward from failure for the last state where another action could still stop on time. The actual action there leaves no feasible continuation.
#[cfg(test)]
fn last_chance(path: &[Move], calls: &mut usize) -> Result<serde_json::Value> {
    use serde_json::json;
    for (t, m) in path.iter().enumerate().rev() {
        let mut feasible = Vec::new();
        for a in 0..3 {
            match reachable(m.cart, a, LIMIT - t, calls)? {
                Some(true) => feasible.push(a),
                Some(false) => {}
                None => return Ok(serde_json::Value::Null),
            }
        }
        if !feasible.is_empty() {
            if feasible.contains(&m.action) {
                return Err("later reachable state was skipped".into());
            }
            return Ok(
                json!({"t":t,"action":m.action,"feasible":feasible,"state":m.cart.view().state}),
            );
        }
    }
    Err("earlier controller succeeded from an unreachable state".into())
}

#[cfg(test)]
pub(crate) fn late_diagnosis(rows: &[crate::quality::Outcome]) -> Result<serde_json::Value> {
    use arbolearn::root::Rule;
    use serde_json::json;
    let get = |key| rows.iter().find(|r| r.name == key).ok_or("missing policy");
    let early = get("half")?;
    let late = get("flat")?;
    let actual = play(&mut late.actor.clone(), late.report.seed())?;
    if actual.report != late.report {
        return Err("traced policy changed".into());
    }
    let mut cases = Vec::new();
    let mut calls = 0;
    let mut model_rows = 0;
    for (index, path) in actual.paths.iter().enumerate() {
        if early.good.get(index) != Some(&true) || late.good.get(index) != Some(&false) {
            continue;
        }
        let mut opportunity = serde_json::Value::Null;
        for (t, m) in path.iter().enumerate() {
            let mut candidates = Vec::new();
            for action in 0..3 {
                let (reward, _, next) = advance(m.cart, action)?;
                calls += 1;
                if next.stopped() {
                    candidates.push((action, reward));
                }
            }
            let Some(&(stop, payoff)) = candidates.iter().max_by(|a, b| a.1.total_cmp(&b.1)) else {
                continue;
            };
            let (reward, end, child) = advance(m.cart, m.action)?;
            calls += 1;
            let obs = m.cart.view();
            let mut q = serde_json::Map::new();
            for row in rows {
                let values = row
                    .actor
                    .values(&[&obs])?
                    .pop()
                    .ok_or("absent current values")?;
                q.insert(row.name.into(), json!(values));
                model_rows += 1;
            }
            let future = if end == End::Terminated {
                0.
            } else {
                model_rows += 1;
                let values = late
                    .actor
                    .values(&[&child.view()])?
                    .pop()
                    .ok_or("absent next values")?;
                Rule::Argmax.expected(&values)?
            };
            let tail = path.get(t..).ok_or("short episode")?;
            opportunity = json!({"t":t,"state":obs.state,"action":m.action,"stop":stop,"stop_reward":payoff,
                "stops":candidates,"q":q,"target":reward+GAMMA*future,
                "observed":total(tail,1.),"discounted":total(tail,GAMMA)});
            break;
        }
        let mut extra = 0;
        let barrier = last_chance(path, &mut extra)?;
        calls += extra;
        cases.push(json!({
            "barrier":barrier,"solver_steps":extra,
            "i":index,"op":opportunity,"actions":path.iter().map(|m|m.action).collect::<Vec<_>>(),
            "last":path.last().map(|m|m.cart.view().state)
        }));
    }
    Ok(
        json!({"cases":cases,"extra_sim":calls,"extra_q":model_rows,"trace_steps":actual.report.episodes().iter().map(|r|r.steps).sum::<usize>()}),
    )
}
