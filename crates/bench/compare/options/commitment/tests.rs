use super::*;
use arbolearn::rl::options::Demonstration;

fn source(id: usize) -> Result<Skills<usize>> {
    let path = Demonstration {
        steps: vec![(0, 0), (1, 0)],
        end: 2,
        gain: 1.,
    };
    Ok(Skills::discover(&[path.clone(), path], [id])?)
}

fn branch(p: f64, next: usize, reward: f64, discount: f64) -> Branch {
    Branch {
        probability: p,
        next,
        reward,
        discount,
    }
}

#[test]
fn a_shared_endpoint_preserves_mixed_durations_and_a_distinct_terminal() -> Result<()> {
    let skill = source(1)?;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![
                branch(0.5, 1, 2., 0.7),
                branch(0.25, 2, 3., 1.),
                branch(0.25, 3, -4., 0.),
            ]],
            vec![vec![branch(1., 2, 5., 0.4)]],
            vec![vec![branch(1., 2, 0., 1.)]],
            vec![vec![]],
        ],
    )?;
    let graphs = model::graphs(&model, &skill)?;
    assert!(graphs.check(&skill)? < 1e-12);
    assert_eq!(graphs.starts, 1);
    assert!(graphs.full.outcomes(1, 1).is_none());
    let [shared, terminal] = graphs.full.outcomes(0, 1).ok_or("missing option")? else {
        return Err("expected exactly two endpoints".into());
    };
    assert_eq!(terminal, &branch(0.25, 3, -4., 0.));
    assert_eq!((shared.next, shared.probability), (2, 0.75));
    let reward = (0.25 * 3. + 0.5 * (2. + GAMMA * 0.7 * 5.)) / 0.75;
    let discount = (0.25 + 0.5 * GAMMA * 0.7 * 0.4) / 0.75;
    assert!((shared.reward - reward).abs() < 1e-12);
    assert!((shared.discount - discount).abs() < 1e-12);
    Ok(())
}

#[test]
fn one_recommendation_can_reverse_sign_only_through_commitment() -> Result<()> {
    let skill = source(2)?;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 0.)], vec![]],
            vec![vec![Branch::new(1., 2, -1.)], vec![Branch::new(1., 2, 1.)]],
            vec![vec![], vec![]],
        ],
    )?;
    let plan = Plan {
        choices: vec![Some(2), Some(1), None],
        counts: InferenceCounts::default(),
    };
    for (commit, value, decisions) in [(false, GAMMA, 2.), (true, -GAMMA, 1.)] {
        let policy = score::Frozen {
            skill: &skill,
            plan: &plan,
            commit,
        };
        let score = policy.exact(&model, std::convert::identity)?;
        assert_eq!(
            (score.value, score.steps, score.decisions),
            (value, 2., decisions)
        );
        assert_eq!(policy.check(&model, 123)?, 2);
    }
    Ok(())
}

#[test]
fn a_running_loop_reaches_the_primitive_cutoff_without_an_extra_decision() -> Result<()> {
    let skill = source(1)?;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 1.)]],
            vec![vec![Branch::new(1., 1, 1.)]],
        ],
    )?;
    let graphs = model::graphs(&model, &skill)?;
    assert!(graphs.check(&skill)? < 1e-11);
    let [edge] = graphs.full.outcomes(0, 1).ok_or("missing loop")? else {
        return Err("expected a single live endpoint".into());
    };
    let expected = (1. - GAMMA.powi(LIMIT as i32)) / (1. - GAMMA);
    assert!((edge.reward - expected).abs() < 1e-11);
    assert!((edge.discount - GAMMA.powi(LIMIT as i32 - 1)).abs() < 1e-12);
    let plan = Plan {
        choices: vec![Some(1), Some(0)],
        counts: InferenceCounts::default(),
    };
    let policy = score::Frozen {
        skill: &skill,
        plan: &plan,
        commit: true,
    };
    let score = policy.exact(&model, std::convert::identity)?;
    assert!((score.value - expected).abs() < 1e-11);
    assert_eq!((score.steps, score.decisions), (LIMIT as f64, 1.));
    assert_eq!(policy.check(&model, 19)?, LIMIT);
    Ok(())
}

#[test]
fn an_illegal_continuation_hands_back_control_at_the_same_primitive_time() -> Result<()> {
    let skill = source(2)?;
    let model = Mdp::new(
        0,
        vec![
            vec![vec![Branch::new(1., 1, 1.)], vec![]],
            vec![vec![], vec![Branch::new(1., 2, 3.)]],
            vec![vec![], vec![]],
        ],
    )?;
    let graphs = model::graphs(&model, &skill)?;
    assert_eq!(graphs.full.outcomes(0, 2), graphs.alias.outcomes(0, 2));
    let plan = Plan {
        choices: vec![Some(2), Some(1), None],
        counts: InferenceCounts::default(),
    };
    let policy = score::Frozen {
        skill: &skill,
        plan: &plan,
        commit: true,
    };
    let score = policy.exact(&model, std::convert::identity)?;
    assert_eq!((score.steps, score.decisions), (2., 2.));
    assert!((score.value - (1. + 3. * GAMMA)).abs() < 1e-12);
    assert_eq!(policy.check(&model, 29)?, 2);
    Ok(())
}

// Record the recommendation and how many visits action zero survived.
fn play(model: &Mdp, visits: u32, center: bool) -> Result<(usize, u64)> {
    let mut graph = FiniteModel::new(model, 1., None)?;
    if center {
        graph = graph.center_chance()?;
    }
    let mut planner = Planner::new(graph, visits);
    planner.spec.noise = Noise::Zero;
    let root = View::new(0, model.legal(0).ok_or("missing root")?);
    let mut result = planner.recurrent().inspect([(0, &root)], |_, out| {
        Some((out.played_action()?, out.action_visits(0)?.0))
    })?;
    result
        .pop()
        .flatten()
        .ok_or_else(|| "missing decision".into())
}

fn terminal(reward: f64) -> Vec<Branch> {
    vec![Branch::new(1., 2, reward)]
}

fn cut_model(first: [Vec<Branch>; 3], duplicate: bool) -> Result<Mdp> {
    let mut root = Vec::from(first);
    root.push(terminal(-2.));
    if duplicate {
        root.push(terminal(-2.));
    }
    let mut delayed = vec![Vec::new(); root.len()];
    *delayed.first_mut().ok_or("no slot")? = terminal(3.);
    let end = vec![Vec::new(); root.len()];
    Ok(Mdp::new(0, vec![root, delayed, end])?)
}

#[test]
fn a_second_visit_can_eliminate_the_best_move_with_exact_afterstates() -> Result<()> {
    // The first visit sees exact expectations −1/4 and −1/2. At the
    // second only the more likely outcome of each gamble has been visited.
    // By four visits both outcomes have been seen at their true weights.
    let bets = [
        terminal(0.),
        vec![Branch::new(0.75, 2, 1.), Branch::new(0.25, 2, -4.)],
        vec![Branch::new(0.625, 2, 1.), Branch::new(0.375, 2, -3.)],
    ];
    let four = cut_model(bets.clone(), false)?;
    let five = cut_model(bets, true)?;
    assert_eq!(play(&four, 10, false)?, (0, 4));
    assert_eq!(play(&four, 16, false)?, (1, 2));
    assert_eq!(play(&four, 32, false)?, (0, 12));
    assert_eq!(play(&four, 16, true)?, (0, 6));
    assert_eq!(play(&five, 16, false)?, (0, 7));
    Ok(())
}

#[test]
fn an_earlier_cut_can_hide_a_delayed_reward() -> Result<()> {
    // A single visit sees the zero leaf estimate. Two visits average
    // that estimate with +3. The extra copy always pays −2.
    let choices = [vec![Branch::new(1., 1, 0.)], terminal(1.), terminal(0.9)];
    let four = cut_model(choices.clone(), false)?;
    let five = cut_model(choices, true)?;
    assert_eq!(play(&four, 16, false)?, (0, 6));
    assert_eq!(play(&five, 16, false)?, (1, 1));
    assert_eq!(play(&five, 32, false)?, (0, 13));
    Ok(())
}
