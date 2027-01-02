use super::*;

#[test]
fn tail_requires_a_finite_discount_and_strict_separation() {
    let stable = [[2., 2.], [1., 1.]];
    for discount in [None, Some(-0.1), Some(1.), Some(f64::NAN)] {
        assert_eq!(margin(stable.into_iter(), discount), 0.);
    }
    for discount in [0., GAMMA, 1_f64.next_down()] {
        let check = |values: [[f64; 2]; 2]| margin(values.into_iter(), Some(discount));
        assert!(check(stable) > 0.);
        assert_eq!(check(stable), check([[1., 1.], [2., 2.]]));
        assert_eq!(check([[1.; 2], [1_f64.next_up(); 2]]), 0.);
        assert_eq!(check([[1.; 2], [1_f64.next_up().next_up(); 2]]), 0.);
        assert_eq!(check([[1.; 2], [1., 5.]]), 0.);
        assert_eq!(check([[f64::MAX; 2], [-f64::MAX; 2]]), 0.);
        assert_eq!(check([[1.; 2], [-f64::MAX, f64::MAX]]), 0.);
    }
    assert_eq!(margin([[2., 1.9], [1., 1.1]].into_iter(), Some(GAMMA)), 0.);
}

fn zero_radius() -> Result<Guard> {
    let mut training = Training::new()?;
    for _ in 0..9 {
        training.observe(1., [4., 4.])?;
    }
    let guard = training.finish()?;
    assert_eq!(guard.radius(), 0.);
    Ok(guard)
}

#[test]
fn tail_prunes_full_depth_only_above_the_fitted_radius() -> Result<()> {
    for n in [0, 8] {
        let mut training = Training::new()?;
        for _ in 0..n {
            training.observe(1., [1., 0.])?;
        }
        let guard = training.finish()?;
        assert_eq!(guard.radius(), f64::INFINITY);
        assert!(!guard.freeze(f64::MAX)?);
    }
    let guard = zero_radius()?;
    assert!(!guard.freeze(0.)?);
    assert!(guard.freeze(f64::from_bits(1))?);

    let mut training = Training::new()?;
    for _ in 0..8 {
        training.observe(3., [2., 1.])?;
    }
    training.observe(1., [0., f64::from_bits(1)])?;
    let guard = training.finish()?;
    assert_eq!(guard.radius(), 1_f64.next_up());
    assert!(!guard.freeze(guard.radius())?);
    assert!(guard.freeze(guard.radius().next_up())?);
    Ok(())
}

#[test]
fn tail_keeps_the_old_fifth_transition_reversal_open_without_labels() -> Result<()> {
    let base = gate::base(2, 12);
    let fit = Fit::new(Task::Contracts, base)?;
    let mut t = Task::Contracts.trial(base + 1024 + 40)?;
    t.verifier.clear();
    t.truth.clear();
    let trial = pilot(&fit, &t)?;
    assert!(trial.signal.reason.freeze());
    assert_eq!(trial.signal.margin, 0.);
    let live = trial.live.as_ref().ok_or("missing pilot")?;
    let (_, rows) = gate::inspect(&live.tree)?;
    for (a, expected) in [(5, 6.1875), (7, 7.3125)] {
        let row = rows
            .iter()
            .find(|r| r.action == a)
            .ok_or("missing contract")?;
        let tail = extrapolate(row.values, GAMMA).ok_or("invalid extrapolation")?;
        assert!((tail - expected).abs() < 1e-9);
    }
    let [prefix, full, freeze, gate, tail, calibrated] = evaluate(trial, &zero_radius()?)?;
    assert_eq!((prefix.action, full.action, freeze.action), (5, 7, 5));
    assert_eq!((gate, tail, calibrated), (freeze, full, full));
    Ok(())
}

#[test]
fn tail_online_and_control_runs_agree_for_both_pruning_extremes() -> Result<()> {
    let zero = zero_radius()?;
    let infinite = Training::new()?.finish()?;
    // Use only old roots in unit tests. The new evaluation split is separate.
    for (id, task) in TASKS.into_iter().enumerate() {
        let base = gate::base(id, 0);
        let fit = Fit::new(task, base)?;
        for offset in 0..8 {
            let t = task.trial(base + 1024 + offset)?;
            let [p, full, freeze, old, tail, selected] = evaluate(pilot(&fit, &t)?, &zero)?;
            assert_eq!(selected, tail);
            assert_eq!(
                evaluate(pilot(&fit, &t)?, &infinite)?,
                [p, full, freeze, old, tail, full]
            );
        }
    }
    Ok(())
}

#[test]
fn tail_cannot_identify_a_delayed_payoff_from_identical_pilots() -> Result<()> {
    use arbolearn::rl::{
        Discrete,
        mdp::{Branch, Mdp},
        planning::Model,
    };

    // Two forced chains with exact dynamics, uniform priors, and a zero critic. The first action pays one now. Only its first unseen edge differs. No pilot observation bounds the size of that reward.
    let mut previous = None;
    let terminal = SMALL as usize + 1;
    let edge = |next, reward| vec![Branch::new(1., next, reward)];
    for delayed in [4., -4.] {
        let mut states = vec![vec![edge(1, 1.), edge(2, 0.)]];
        for state in 1..terminal {
            let reward = if state + 2 == terminal { delayed } else { 0. };
            states.push(vec![edge((state + 2).min(terminal), reward), vec![]]);
        }
        states.push(vec![vec![], vec![]]);
        let task = Mdp::new(0, states)?;
        let mut model = Measured::new(FiniteModel::new(&task, GAMMA, None)?);
        let mut roots = Vec::new();
        model.initial(&[&Discrete::new(0, [0, 1])], &mut roots);
        let root = roots.pop().ok_or("missing root")?;
        assert_eq!(model.take_counts().initial_rows, 1);
        let mask = vec![true, true];
        let mut tree = start(&root, &mask, CAP, None)?;
        audit::advance(&mut tree, &mut model, SMALL)?;
        let prefix = read(&tree, model.counts().recurrent_rows)?;
        let (reason, rows) = gate::inspect(&tree)?;
        assert_eq!((prefix.depth, prefix.rows), (SMALL / 2, SMALL as usize));
        let gap = margin(rows.iter().map(|r| r.values), Some(GAMMA));
        assert!(reason.freeze() && gap > 0.);
        if let Some(first) = previous.replace((prefix, rows.clone())) {
            assert_eq!(first, (prefix, rows));
        }
        let trial = Pilot {
            signal: Signal {
                width: mask.len(),
                reason,
                margin: gap,
            },
            prefix,
            live: Some(Live {
                mask,
                model,
                root,
                tree,
            }),
        };
        let [_, full, freeze, _, _, calibrated] = evaluate(trial, &zero_radius()?)?;
        assert_eq!((freeze.action, calibrated), (0, freeze));
        // Both finish CAP visits. Two extra recurrent rows reveal the terminal rewards. Only the unlimited tree can use them.
        assert_eq!((freeze.rows, full.rows), (prefix.rows, prefix.rows + 2));
        let value = 1. + GAMMA.powi(prefix.depth.try_into()?) * delayed;
        assert_eq!(full.action, usize::from(value < 0.));
        assert_eq!(full.action != calibrated.action, delayed < 0.);
    }
    Ok(())
}

#[test]
#[ignore = "refit the guard and replay every disagreement including equal-return ties"]
fn replay_tail_disagreements() -> Result<()> {
    let index = crate::tests::archived("docs/performance/budget/menus/tail-cases.csv")?;
    let mut cases = index.lines();
    assert_eq!(
        cases.next(),
        Some(
            "task,stream,offset,reason,prefix,full,freeze,gate,tail,calibrated,full_minus_prefix,freeze_minus_full"
        )
    );
    assert_eq!(cases.clone().count(), 1_955);
    let mut cases = cases.peekable();
    for (id, (task, expected)) in TASKS.into_iter().zip([585, 731, 639]).enumerate() {
        let mut count = 0;
        for stream in 0..32 {
            let key = format!("{task:?},{stream},");
            if !cases.peek().is_some_and(|s| s.starts_with(&key)) {
                continue;
            }
            let base = base(id, stream);
            let fit = Fit::new(task, base)?;
            let guard = train(&fit, task, stream, base, &mut io::sink())?;
            let mut previous = None;
            while let Some(row) = cases.next_if(|s| s.starts_with(&key)) {
                count += 1;
                let mut fields = row.strip_prefix(&key).ok_or("invalid case")?.split(',');
                let offset = fields.next().ok_or("missing offset")?.parse::<u64>()?;
                assert!(offset < 128 && previous.is_none_or(|n| n < offset), "{row}");
                previous = Some(offset);
                let t = task.trial(base + 1024 + offset)?;
                let trial = pilot(&fit, &t)?;
                assert_eq!(fields.next(), Some(trial.signal.reason.label()), "{row}");
                let decisions = evaluate(trial, &guard)?;
                for (name, d) in ARMS.into_iter().zip(decisions) {
                    let action = fields.next().ok_or("missing action")?.parse::<usize>()?;
                    assert_eq!(d.action, action, "{name} {row}");
                }
                let [prefix, full, frozen, ..] = decisions;
                assert!(prefix.action != full.action || frozen.action != full.action);
                for (a, b) in [(full, prefix), (frozen, full)] {
                    let delta = t.regret(a.action)? - t.regret(b.action)?;
                    let expected = fields.next().ok_or("missing delta")?.parse::<f64>()?;
                    assert!((delta - expected).abs() <= 1e-9, "{row}");
                }
                assert!(fields.next().is_none());
            }
        }
        assert_eq!(count, expected, "{task:?}");
    }
    assert!(cases.next().is_none());
    Ok(())
}
