//! A decision and a chance node with the same prediction and sole payoff.

use arbolearn_device::{Config, Edge, Error, Root, State, Table, Transform};

// The first root compares the two equivalent branches. The second
// compares the decision with zero, so the sign determines the winner.
pub(super) fn pair(
    initial: f64,
    payoff: f64,
    budget: u32,
) -> Result<(Table, Config, [Root; 2]), Error> {
    let edge = |child, reward, discount| {
        Some(Edge {
            child,
            prior: 1.,
            reward: vec![reward],
            discount,
        })
    };
    let branch = |chance| State {
        player: 0,
        chance,
        value: vec![initial],
        actions: vec![edge(0, payoff, 0.), None],
    };
    let root = |other| State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![edge(2, 0., 1.), edge(other, 0., 1.)],
    };
    let terminal = State {
        player: 0,
        chance: false,
        value: vec![0.],
        actions: vec![None; 2],
    };
    let table = Table::new(&[terminal, root(3), branch(false), branch(true), root(0)])?;
    let config = Config {
        budget,
        max_depth: Some(2),
        search_single_action: true,
        transform: Transform::Gumbel,
        ..Config::default()
    };
    Ok((table, config, [Root::new(1), Root::new(4)]))
}
