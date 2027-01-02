//! Freeze a navigation skill on a source task before transfer tests.
use super::Result;
use arbolearn::rl::{
    Discrete, Transition,
    options::{Demonstration, Skills},
    planning::{FiniteModel, InferenceCounts, Measured, Planner},
};
use arbolearn::search::Noise;
use arbolearn_envs::{FrozenLake, Task};

pub(super) type View = Discrete<usize, usize>;
pub(super) const GAMMA: f64 = 0.97;
pub(super) const VISITS: u32 = 16;
pub(super) const CORRIDOR: &str = "SFFFFFFFFFFG";

fn score_episode<I>(
    rows: &[Transition<View, usize, f64, I>],
    gamma: f64,
    paths: &mut Vec<Demonstration<usize>>,
) -> Result<()> {
    // Staying put on the source corridor has zero return from every start.
    // Keep every segment, including losses after a cut in the return.
    for part in rows.split_inclusive(|row| row.next.backup(gamma).discount == 0.) {
        paths.push(Demonstration::from_rows(part, gamma, 0., 0.)?);
    }
    Ok(())
}

pub(super) fn discover() -> Result<(Skills<usize>, usize, InferenceCounts)> {
    let (paths, counts) = history(0, 16, 0.9, VISITS)?;
    let skills = Skills::discover(&paths, 4..8)?;
    Ok((skills, paths.len(), counts))
}

/// Preserve full, scored demonstrations for independent history refits.
pub(super) fn history(
    first: u64,
    episodes: u64,
    success: f64,
    visits: u32,
) -> Result<(Vec<Demonstration<usize>>, InferenceCounts)> {
    let lake = FrozenLake::new(&[CORRIDOR], success, 64)?;
    let mdp = lake.model()?;
    let prior = mdp.value_iteration(GAMMA, 1e-8, 256)?;
    let model = FiniteModel::new(&mdp, GAMMA, Some(&prior.values))?;
    let mut planner = Planner::new(Measured::new(model), visits);
    planner.spec.noise = Noise::Zero;
    let mut paths = Vec::new();
    for seed in first..first.checked_add(episodes).ok_or("source range")? {
        let mut runner = lake.clone().runner(seed);
        let mut rows = Vec::new();
        loop {
            let row = runner.step(&mut planner.recurrent())?;
            let done = row.next.end.done();
            rows.push(row);
            if done {
                break;
            }
        }
        score_episode(&rows, GAMMA, &mut paths)?;
    }
    Ok((paths, planner.evaluator.counts()))
}

// The source uses left/down/right/up. The target reverses that order. Only the twelve squares on the safe row share the lake's state keys.
pub(super) fn aligned(state: View) -> View {
    let key = match state.state {
        24..=35 => state.state - 24,
        s => s + 12,
    };
    Discrete::new(
        key,
        state.actions.into_iter().map(|a| 3 - a).collect::<Vec<_>>(),
    )
}

#[test]
fn credit_segments_keep_losses_and_share_one_environment_episode() -> Result<()> {
    use arbolearn::{
        rl::{
            Decision, End, Runner,
            mdp::{Branch, Mdp},
        },
        rng::Rng,
    };
    use std::convert::Infallible;

    let edge = |next, reward, discount| {
        vec![vec![Branch {
            discount,
            ..Branch::new(1., next, reward)
        }]]
    };
    let task = Mdp::new(
        0,
        vec![
            edge(1, 1., 1.),
            edge(2, 10., 0.),
            edge(3, -8., 0.5),
            edge(4, -8., 1.),
            vec![vec![]],
        ],
    )?;
    let mut runner = Runner::new(task, 7);
    let mut policy = |_: &View, _: &mut Rng| Ok::<_, Infallible>(Decision::new(0));
    let rows = (0..4)
        .map(|_| runner.step(&mut policy))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    assert_eq!(rows[1].next.end, End::Continuing);
    assert_eq!(rows[2].observation.state, 2);
    assert_eq!(rows[3].next.end, End::Terminated);
    assert_eq!(runner.elapsed(), 4);

    let mut paths = Vec::new();
    score_episode(&rows, 0.5, &mut paths)?;
    let [win, loss] = paths.as_slice() else {
        return Err("expected two independent scores".into());
    };
    assert_eq!((win.end, win.gain), (2, 6.));
    assert_eq!((loss.end, loss.gain), (4, -10.));
    // Two other episodes improved on the suffix. The retained loss must
    // retire their proposal without invalidating the useful prefix.
    let mut lucky = loss.clone();
    lucky.gain = 1.;
    let mut demos = vec![win.clone(), win.clone(), lucky.clone(), lucky];
    assert_eq!(Skills::discover(&demos, [1, 2])?.entries().len(), 2);
    demos.push(loss.clone());
    let skills = Skills::discover(&demos, [1, 2])?;
    assert_eq!(skills.entries().len(), 1);
    assert!(skills.entries()[0].goals.contains(&2));

    paths.clear();
    score_episode(&rows, 0., &mut paths)?;
    assert!(paths.iter().all(|p| p.steps.len() == 1));
    assert_eq!(
        paths.iter().map(|p| p.gain).collect::<Vec<_>>(),
        [1., 10., -8., -8.]
    );
    paths.extend_from_within(..);
    assert!(Skills::discover(&paths, [1, 2])?.entries().is_empty());
    Ok(())
}
