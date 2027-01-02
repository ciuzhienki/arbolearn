//! Synthetic fixtures for the host side of the protocol. No model or CUDA calls.

use super::*;

fn blocked() -> Othello {
    Othello {
        own: 1,
        opp: 1 << 63,
        to_move: 0,
        passes: 0,
    }
}

fn expansion(state: &Othello, action: Move, row: usize, visit: u32) -> Expansion<'_, Othello> {
    Expansion {
        state,
        action: usize::from(action),
        row,
        visit,
        rollout_seed: 0,
    }
}

#[test]
fn registered_slices_and_search() -> Result<()> {
    for mode in ["host", "eager", "capture", "queue"] {
        for slice in ["32 128 32 true", "128 255 1 false", "32 224 32 false"] {
            let line = format!("r {mode} {slice}");
            let req = request(&line)?;
            assert_eq!(req.mode, mode);
            let cfg = config(req.budget);
            assert!(matches!(
                cfg.root,
                Some(RootPolicy::Halving { candidates: 16 })
            ));
            assert!(matches!(cfg.transform, Transform::Standardized));
            assert!(matches!(cfg.rule, Rule::Tracking));
            assert_eq!((cfg.gumbel_scale, cfg.trace_decay), (0., 1.));
            assert!(!cfg.reconsider && !cfg.search_single_action);
            assert!(cfg.max_depth.is_none() && cfg.root_scale_limit.is_none());
        }
    }
    for line in [
        "r host 32 127 1 true",
        "r host 128 225 32 true",
        "r host 128 256 1 true",
        "r host 128 128 0 true",
        "r host 128 128 257 true",
        "r queue 16 128 32 true",
        "r bad 32 128 32 true",
        "r host 32 128 32 1",
        "r host 32 128 32 false extra",
    ] {
        assert!(request(line).is_err(), "{line}");
    }
    Ok(())
}

#[test]
fn sparse_batch_keeps_physical_slots_and_masks() -> Result<()> {
    let b = Othello::new();
    let a = b.move_mask().trailing_zeros() as Move;
    let (children, planes) = successors(2, &[expansion(&b, a, 1, 0)])?;
    assert_eq!(planes.len(), 2 * INPUT);
    assert_eq!(&planes[..INPUT], &[0.; INPUT]);
    let child = children[0];
    for j in 0..64 {
        assert_eq!(planes[INPUT + 2 * j], ((child.own >> j) & 1) as f32);
        assert_eq!(planes[INPUT + 2 * j + 1], ((child.opp >> j) & 1) as f32);
    }
    let mut row = [0.; OUTPUT];
    row[0] = f32::MAX;
    row[SLOTS] = 0.25;
    let p = decode(child, &row)?;
    assert_eq!(p.player, 1);
    assert_eq!(p.value, [-0.25, 0.25]);
    for (i, &prior) in p.priors.iter().take(64).enumerate() {
        let legal = child.move_mask() & (1 << i) != 0;
        assert_eq!(prior, legal.then_some(1.));
    }
    assert_eq!(p.priors[64], None);
    Ok(())
}

#[test]
fn pass_is_active_and_terminals_override_only_valid_scores() -> Result<()> {
    let mut b = blocked();
    let mut row = [0.; OUTPUT];
    row[SLOTS] = 0.75;
    for t in [0, 3] {
        assert_eq!(state(b)[2], t);
        let p = decode(b, &row)?;
        assert!(p.priors[..64].iter().all(Option::is_none));
        assert_eq!(p.priors[64], Some(1.));
        b.play(PASS);
    }
    assert_eq!(state(b)[2], 4);
    assert_eq!(decode(b, &row)?.value, [0., 0.]);
    let won = Othello {
        own: u64::MAX,
        opp: 0,
        to_move: 1,
        passes: 0,
    };
    let p = decode(won, &row)?;
    assert_eq!(p.value, [-1., 1.]);
    assert!(p.priors.iter().all(Option::is_none));
    for invalid in [f32::NAN, f32::INFINITY, 1.01, -1.01] {
        row[SLOTS] = invalid;
        assert!(decode(won, &row).is_err());
    }
    Ok(())
}

#[test]
fn audit_counts_roots_pass_and_terminal_once_and_all_padding() -> Result<()> {
    let req = request("r host 32 128 1 true")?;
    let mut trace = Trace::new(req)?;
    let b = blocked();
    let mut child = b;
    child.play(PASS);
    let mut terminal = child;
    terminal.play(PASS);
    trace.host(0, &[expansion(&b, PASS, 0, 0)], &[child])?;
    trace.host(1, &[expansion(&child, PASS, 0, 1)], &[terminal])?;
    let mut v = json!({});
    trace.report(&[b], &mut v)?;
    assert_eq!(v["logical"], 3);
    assert_eq!(v["terminal"], 1);
    assert_eq!(v["padding"], 30);
    assert_eq!(v["trace"][0][0], json!([0, 64, b.own, b.opp, 0, false]));
    assert_eq!(
        v["trace"][1][0],
        json!([1, 64, child.own, child.opp, 3, true])
    );
    assert_eq!(v["trace"][31], json!([null]));
    Ok(())
}

#[test]
fn audit_refuses_missing_duplicate_and_corrupt_events() -> Result<()> {
    let req = request("r host 32 128 1 true")?;
    let b = blocked();
    let mut after = b;
    after.play(PASS);
    let mut t = Trace::new(req)?;
    let active = [expansion(&b, PASS, 0, 0)];
    assert!(t.host(0, &active, &[]).is_err());
    assert!(t.host(32, &active, &[after]).is_err());
    assert!(t.host(0, &[expansion(&b, PASS, 1, 0)], &[after]).is_err());
    t.host(0, &active, &[after])?;
    assert!(t.host(0, &active, &[after]).is_err());
    t.host(1, &active, &[after])?;
    assert!(t.report(&[b], &mut json!({})).is_err());
    for (parent, child, action, visit) in [
        (b, b, PASS, 0),
        (b, after, PASS, 32),
        (b, after, 17, 0),
        (after, b, PASS, 0),
    ] {
        let mut t = Trace::new(req)?;
        t.host(0, &[expansion(&parent, action, 0, visit)], &[child])?;
        assert!(t.report(&[b], &mut json!({})).is_err());
    }
    Ok(())
}

#[test]
fn synthetic_cpu_tree_checks_full_readout() -> Result<()> {
    let b = Othello::new();
    let row = [0.; OUTPUT];
    let model = BatchedModel::new(vec![decode(b, &row)?])?.into_f32()?;
    let mut c = model.search_columns(
        &[Root::new(0)],
        config(32),
        |requests, out: &mut TransitionBatch<Othello>| -> Result<()> {
            let (children, _) = successors(1, requests)?;
            for child in children {
                out.push(Transition {
                    child: decode(child, &row)?,
                    reward: vec![0.; 2],
                    discount: 1.,
                });
            }
            Ok(())
        },
    )?;
    check(&c, &[b], 32)?;
    c.visits[0] = 1;
    assert!(check(&c, &[b], 32).is_err());
    c.visits[0] = 0;
    c.qvalues[0] = f64::NAN;
    assert!(check(&c, &[b], 32).is_err());
    Ok(())
}

#[test]
fn host_tail_counts_only_submitted_whole_waves() -> Result<()> {
    let mut work = Work::default();
    for _ in 0..31 {
        work.submitted(32);
    }
    let mut calls = 0;
    work.finish_host(32, 32, |x| {
        assert_eq!(x.len(), 32 * INPUT);
        assert!(x.iter().all(|&f| f == 0.));
        calls += 1;
        Ok(vec![0.; 32 * OUTPUT])
    })?;
    assert_eq!((calls, work.host_tail_waves), (2, 2));
    assert_eq!((work.waves, work.physical), (33, 1056));
    let mut full = Work::default();
    for _ in 0..33 {
        full.submitted(1);
    }
    full.finish_host(1, 32, |_| Err("unexpected padding".into()))?;
    assert_eq!((full.host_tail_ns, full.host_tail_waves), (0, 0));
    let mut failed = Work::default();
    failed.submitted(1);
    assert!(failed.finish_host(1, 32, |_| Ok(Vec::new())).is_err());
    assert_eq!((failed.waves, failed.host_tail_waves), (1, 0));
    Ok(())
}

#[test]
fn reply_checks_mover_sign_actor_discount_rewards_and_zero_mass_pass() -> Result<()> {
    let mut b = blocked();
    b.play(PASS);
    let mut row = [-1.; trace::FIELDS];
    row[..7].copy_from_slice(&[0.5, 1., 1., 0., 0., -0.5, 0.5]);
    row[7 + usize::from(PASS)] = 0.;
    trace::check_reply(Some(b), &row)?;
    for (slot, value) in [
        (0, f64::NAN),
        (0, -0.5),
        (1, 0.),
        (2, 0.),
        (3, 1.),
        (4, 1.),
        (5, 0.5),
        (6, -0.5),
        (7, 0.),
        (71, -1.),
        (71, f64::INFINITY),
    ] {
        let mut bad = row;
        bad[slot] = value;
        assert!(trace::check_reply(Some(b), &bad).is_err(), "slot {slot}");
    }
    row[5..7].copy_from_slice(&[0.5, -0.5]);
    assert!(trace::check_reply(Some(b), &row).is_err());
    Ok(())
}

#[test]
fn reply_checks_padding_and_terminal_overrides() -> Result<()> {
    let mut row = [-1.; trace::FIELDS];
    row[..7].copy_from_slice(&[-0., f64::from(u32::MAX), 0., 0., 0., 0., 0.]);
    trace::check_reply(None, &row)?;
    row[1] = 0.;
    assert!(trace::check_reply(None, &row).is_err());
    row[0] = 0.75;
    row[2] = 1.;
    let b = Othello {
        own: 0,
        opp: 1,
        to_move: 0,
        passes: 0,
    };
    row[5..7].copy_from_slice(&[-1., 1.]);
    trace::check_reply(Some(b), &row)?;
    row[5..7].copy_from_slice(&[0.75, -0.75]);
    assert!(trace::check_reply(Some(b), &row).is_err());
    let draw = Othello {
        passes: 2,
        ..blocked()
    };
    row[5..7].fill(0.);
    trace::check_reply(Some(draw), &row)?;
    row[71] = 0.;
    assert!(trace::check_reply(Some(draw), &row).is_err());
    Ok(())
}

#[test]
fn reply_preserves_underflowed_legal_placement() -> Result<()> {
    let b = Othello::new();
    let mut scores = [0.; OUTPUT];
    let first = b.move_mask().trailing_zeros() as usize;
    scores[first] = -1000.;
    scores[SLOTS] = 1.;
    let p = decode(b, &scores)?;
    assert_eq!(p.priors[first], Some(0.));
    let mut row = [-1.; trace::FIELDS];
    row[..7].copy_from_slice(&[1., 0., 1., 0., 0., 1., -1.]);
    for (slot, prior) in row[7..].iter_mut().zip(p.priors) {
        *slot = prior.unwrap_or(-1.);
    }
    trace::check_reply(Some(b), &row)?;
    row[7 + first] = -1.;
    assert!(trace::check_reply(Some(b), &row).is_err());
    Ok(())
}
